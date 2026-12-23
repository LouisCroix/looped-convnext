"""Frozen ConvNeXt or ViT DINO teacher linear probing, followed by ImageNet evaluation."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import uuid

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from torchvision import transforms as T

import imagenet_recurrent_cnn_dino as dino
from imagenet_data import NumericImageFolder

FORMAT = 'convnext_dino_linear_v1'
DEFAULT_LRS = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', help='DINO teacher checkpoint or exported teacher backbone')
    p.add_argument('--resume', help='Linear-probe latest checkpoint')
    p.add_argument('--loop-weighted', action='store_true',
                   help='Learn a softmax mixture of final-stage loop features per classifier')
    p.add_argument('--eval-only', action='store_true', help='Evaluate the selected head from --resume')
    p.add_argument('--data-root', default=os.environ.get("DATA_ROOT", "data/imagenet"))
    p.add_argument('--output-dir', default='outputs/dino_linear')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--lr-grid', type=float, nargs='+', default=DEFAULT_LRS)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--global-batch-size', type=int, default=1024)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--amp-dtype', choices=['float32', 'float16', 'bfloat16'], default='float32')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--smoke-test', action='store_true', help='Use 2 epochs, 2 classes, 8 images per split, 32px crops unless fixed by ViT')
    p.add_argument('--wandb-mode', choices=['disabled', 'offline', 'online'], default='disabled')
    p.add_argument('--wandb-entity', default='')
    a = p.parse_args(argv)
    if a.smoke_test:
        a.epochs, a.lr_grid, a.batch_size, a.global_batch_size = 2, [.001, .01], 2, 4 * int(os.environ.get('WORLD_SIZE', '1'))
        a.workers, a.amp_dtype = 0, 'float32'
    if min(a.epochs, a.batch_size, a.global_batch_size) <= 0 or a.workers < 0:
        p.error('Epochs and batch sizes must be positive; workers must be nonnegative')
    if not a.lr_grid or len(set(a.lr_grid)) != len(a.lr_grid) or any(not math.isfinite(x) or x <= 0 for x in a.lr_grid):
        p.error('Learning rates must be finite, positive and unique')
    if a.eval_only and not a.resume:
        p.error('--eval-only requires --resume')
    if bool(a.resume) == bool(a.checkpoint):
        p.error('Specify exactly one of --checkpoint or --resume')
    return a


def distributed():
    return dist.is_available() and dist.is_initialized()


def rank_world():
    return (dist.get_rank(), dist.get_world_size()) if distributed() else (0, 1)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def load_teacher(path):
    config, weights, source = dino.load_teacher_state(path)
    model = dino.build_backbone(config, teacher=True)
    model.load_state_dict(weights, strict=True)
    model.requires_grad_(False).eval()
    return model, vars(config), source


class LoopWeightedLinear(nn.Linear):
    def __init__(self, width, classes, loops):
        super().__init__(width, classes)
        self.loop_logits = nn.Parameter(torch.zeros(loops))

    def forward(self, features):
        # [batch, passes, width] -> [batch, width] before classification.
        return super().forward(self.loop_logits.softmax(0) @ features)


class LinearHeads(nn.Module):
    def __init__(self, width, classes, count, loops=None):
        super().__init__()
        initial = nn.Linear(width, classes) if loops is None else LoopWeightedLinear(width, classes, loops)
        nn.init.normal_(initial.weight, std=.01)
        nn.init.zeros_(initial.bias)
        self.heads = nn.ModuleList([copy.deepcopy(initial) for _ in range(count)])

    def forward(self, features):
        return [head(features) for head in self.heads]


def optimizer_for(heads, lrs, global_batch):
    return torch.optim.SGD([{'params': h.parameters(), 'lr': lr * global_batch / 256}
                            for h, lr in zip(heads.heads, lrs)], momentum=.9, weight_decay=0)


def datasets_for(a, fixed_size=None):
    size, resize = (32, 40) if a.smoke_test else (224, 256)
    if fixed_size is not None and fixed_size != size:
        if not a.smoke_test:
            raise ValueError('Full evaluation requires a ViT that accepts 224px inputs')
        size, resize = fixed_size, round(fixed_size * 256 / 224)
    normalize = T.Normalize((.485, .456, .406), (.229, .224, .225))
    transforms = [T.Compose([T.RandomResizedCrop(size), T.RandomHorizontalFlip(), T.ToTensor(), normalize]),
                  T.Compose([T.Resize(resize, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(size), T.ToTensor(), normalize])]
    datasets = [NumericImageFolder(Path(a.data_root) / split, transform) for split, transform in zip(('train', 'val'), transforms)]
    if datasets[0].class_to_idx != datasets[1].class_to_idx:
        raise ValueError('Train/validation class mappings differ')
    mapping = datasets[0].class_to_idx
    available_classes = len(mapping)
    classes = 2 if a.smoke_test else 1000
    if set(mapping.values()) != set(range(available_classes)) or available_classes < 2 or (not a.smoke_test and available_classes != 1000):
        raise ValueError('Expected contiguous labels and 1000 classes (at least 2 for smoke testing)')
    if not a.smoke_test and len(datasets[1]) != 50000:
        raise ValueError('Formal ImageNet-1K validation must contain exactly 50000 images')
    identity = hashlib.sha256()
    for split, ds in zip(('train', 'val'), datasets):
        for path, target in ds.samples:
            identity.update(f'{split}/{Path(path).relative_to(Path(a.data_root) / split)}\t{target}\n'.encode())
    if a.smoke_test:
        # A balanced tiny subset also works directly with an existing ImageNet root.
        subsets = []
        for ds in datasets:
            indices = []
            for label in (0, 1):
                indices.extend([i for i, y in enumerate(ds.targets) if y == label][:4])
            subsets.append(Subset(ds, indices))
        datasets = subsets
    return datasets, classes, identity.hexdigest()


def loader_for(dataset, a, rank, world, training):
    if training:
        sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=a.seed)
        local = dataset
    else:
        sampler = None
        local = Subset(dataset, range(rank, len(dataset), world))
    generator = torch.Generator()
    loader = DataLoader(local, sampler=sampler, shuffle=False, batch_size=a.batch_size,
                        num_workers=a.workers, pin_memory=a.device == 'cuda', drop_last=False,
                        worker_init_fn=dino.seed_worker, generator=generator)
    return loader, sampler, generator


def precision(a, device):
    return torch.autocast(device.type, dtype=getattr(torch, a.amp_dtype)) if a.amp_dtype != 'float32' else nullcontext()


def probe_features(backbone, images, a):
    if getattr(a, 'loop_weighted', False):
        return backbone.forward_features(images, return_loops=True)
    return dino.backbone_features(backbone, images)


def train_epoch(backbone, heads, optimizer, scaler, loader, a, device):
    backbone.eval()
    heads.train()
    rank, world = rank_world()
    accum = a.global_batch_size // (a.batch_size * world)
    local_samples = len(loader.sampler)
    totals = torch.zeros(len(a.lr_grid) + 1, dtype=torch.float64, device=device)
    iterator = iter(loader)
    for first in range(0, len(loader), accum):
        steps = min(accum, len(loader) - first)
        count = min(steps * a.batch_size, local_samples - first * a.batch_size)
        optimizer.zero_grad(set_to_none=True)
        for micro in range(steps):
            images, labels = next(iterator)
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.no_grad(), precision(a, device):
                features = probe_features(backbone, images, a)
            sync = heads.no_sync() if isinstance(heads, DDP) and micro < steps - 1 else nullcontext()
            with sync:
                losses = torch.stack([F.cross_entropy(out, labels, reduction='sum') for out in heads(features.float())])
                scaler.scale(losses.sum() / count).backward()
            totals[:-1] += losses.detach().double()
            totals[-1] += len(labels)
        scaler.step(optimizer)
        scaler.update()
    if distributed():
        dist.all_reduce(totals)
    return [float(x / totals[-1]) for x in totals[:-1]]


@torch.no_grad()
def evaluate(backbone, heads, loader, a, device):
    # Use the unwrapped heads so unequal validation shard sizes cannot hang DDP.
    backbone.eval()
    heads.eval()
    totals = torch.zeros(len(heads.heads), 4, device=device, dtype=torch.float64)
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with precision(a, device):
            features = probe_features(backbone, images, a)
        for i, logits in enumerate(heads(features.float())):
            predictions = logits.topk(min(5, logits.shape[1]), dim=1).indices
            totals[i, 0] += F.cross_entropy(logits, labels, reduction='sum').double()
            totals[i, 1] += (predictions[:, 0] == labels).sum()
            totals[i, 2] += (predictions == labels[:, None]).any(1).sum()
            totals[i, 3] += len(labels)
    if distributed():
        dist.all_reduce(totals)
    return [dict(loss=float(t[0] / t[3]), top1=float(100 * t[1] / t[3]), top5=float(100 * t[2] / t[3]),
                 samples=int(t[3])) for t in totals]


def checkpoint_payload(backbone, config, source, a, dataset_id, heads, optimizer, scheduler, epoch, best, rngs, world):
    return dict(format=FORMAT, backbone=backbone.state_dict(), backbone_config=config, source=source,
                args=vars(a).copy(), dataset_id=dataset_id, heads=heads.state_dict(), optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(), epoch=epoch, best=best, rng=rngs, world_size=world)


def run(a):
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    device = torch.device(a.device, int(os.environ.get('LOCAL_RANK', '0'))) if a.device == 'cuda' else torch.device('cpu')
    if a.device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; use --device cpu for smoke tests')
        torch.cuda.set_device(device)
    elif a.amp_dtype == 'float16':
        raise ValueError('CPU execution requires float32 or bfloat16')
    if world > 1 and not distributed():
        dist.init_process_group('nccl' if a.device == 'cuda' else 'gloo')
    if a.global_batch_size % (world * a.batch_size):
        raise ValueError('Global batch must be divisible by world_size * batch_size')
    seed_all(a.seed)
    saved = torch.load(a.resume, map_location='cpu', weights_only=False) if a.resume else None
    if saved:
        if saved.get('format') != FORMAT:
            raise ValueError('Not a linear-probe checkpoint')
        weighted = saved['args'].get('loop_weighted', False)
        if a.loop_weighted and not weighted:
            raise ValueError('Resume configuration mismatch: loop_weighted')
        a.loop_weighted = weighted
        if not a.eval_only:
            for key in ('epochs', 'lr_grid', 'batch_size', 'global_batch_size', 'seed', 'amp_dtype', 'smoke_test'):
                if getattr(a, key) != saved['args'][key]:
                    raise ValueError(f'Resume configuration mismatch: {key}')
            if world != saved['world_size']:
                raise ValueError('Resume world size differs')
        else:
            a.amp_dtype, a.smoke_test = saved['args']['amp_dtype'], saved['args']['smoke_test']
        config, source = saved['backbone_config'], saved['source']
        cfg = dino.normalize_model_config(argparse.Namespace(**config))
        backbone = dino.build_backbone(cfg, teacher=True)
        backbone.load_state_dict(saved['backbone'], strict=True)
    else:
        backbone, config, source = load_teacher(a.checkpoint)
    backbone = backbone.to(device).requires_grad_(False).eval()
    fixed_vit = config['model_type'] == 'vit' and not config['dynamic_input']
    datasets, classes, dataset_id = datasets_for(a, config['global_size'] if fixed_vit else None)
    if saved and dataset_id != saved['dataset_id']:
        raise ValueError('Dataset sample list or class mapping differs from saved probe')
    if config['model_type'] == 'vit':
        architecture = dino.architecture_config(argparse.Namespace(**config))
        architecture['vit_model'] = config['vit_model']
        size = 'tiny' if config['vit_model'] == 't' else 'small'
        project = dino.slug(f"dino-linear-vit5{size}-d{config['vit_depth']}-r{config['vit_repeats']}"
                            f"-mid{config['midloop']}-{config['itermode']}-{dino.fingerprint(architecture)}")
    else:
        architecture = {k: config[k] for k in ('convnext_version', 'conv_model', 'arr1', 'arr2')}
        project = dino.slug(f"dino-linear-cnV{config['convnext_version']}{config['conv_model']}"
                            f"-d{config['arr1']}-r{config['arr2']}-{dino.fingerprint(architecture)}")
    loops = None
    if a.loop_weighted:
        loops = backbone.repeats if config['model_type'] == 'vit' else len(backbone.features[-1].execution_groups)
        project += '-loop-weighted'
    training = dict(epochs=a.epochs, lr_grid=a.lr_grid, global_batch=a.global_batch_size, precision=a.amp_dtype, seed=a.seed,
                    source_sha256=source['sha256'])
    lr_label = '-'.join(f'{lr:g}' for lr in a.lr_grid)
    name = f"pre{source['pretraining_epoch']}-e{a.epochs}-b{a.global_batch_size}-lr{lr_label}-{a.amp_dtype}-s{a.seed}"
    name = name[:160] + '-' + dino.fingerprint(training)
    output = Path(saved['args']['output_dir']) if saved and not a.eval_only else Path(a.output_dir) / project / (name + '-' + uuid.uuid4().hex[:8])
    paths = [str(output)]
    if distributed():
        dist.broadcast_object_list(paths, src=0)
    output = Path(paths[0])
    a.output_dir = str(output)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        (output / 'config.json').write_text(json.dumps(dict(args=vars(a), architecture=architecture, source=source,
                    dataset_id=dataset_id, project=project, name=name), indent=2) + '\n')
    tracker = None
    if rank == 0 and a.wandb_mode != 'disabled':
        import wandb
        tracker = wandb.init(project=project, name=name, mode=a.wandb_mode, entity=a.wandb_entity or None,
                             config=dict(args=vars(a), source=source), dir=str(output))
    val_loader, _, val_generator = loader_for(datasets[1], a, rank, world, False)
    val_generator.manual_seed(a.seed)
    heads = LinearHeads(dino.feature_dim(backbone), classes, len(a.lr_grid), loops).to(device)
    if a.eval_only:
        selected = LinearHeads(dino.feature_dim(backbone), classes, 1, loops).to(device)
        selected.heads[0].load_state_dict(saved['best']['state_dict'])
        best = saved['best']
    else:
        optimizer = optimizer_for(heads, a.lr_grid, a.global_batch_size)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, a.epochs, eta_min=0)
        scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and a.amp_dtype == 'float16')
        start, best = 0, None
        if saved:
            heads.load_state_dict(saved['heads'])
            optimizer.load_state_dict(saved['optimizer'])
            scheduler.load_state_dict(saved['scheduler'])
            scaler.load_state_dict(saved['scaler'])
            start, best = saved['epoch'], saved['best']
            dino.restore_rng(saved['rng'][rank])
        wrapped = DDP(heads, device_ids=[device.index] if device.type == 'cuda' else None) if world > 1 else heads
        loader, sampler, generator = loader_for(datasets[0], a, rank, world, True)
        if rank == 0 and saved:
            metrics = output / 'metrics.jsonl'
            if metrics.exists():
                rows = [json.loads(l) for l in metrics.read_text().splitlines()]
                metrics.write_text(''.join(json.dumps(r) + '\n' for r in rows if r['epoch'] <= start))
        for epoch in range(start, a.epochs):
            sampler.set_epoch(epoch)
            seed_all(a.seed + epoch * world + rank)
            generator.manual_seed(a.seed + epoch * world + rank)
            train_loss = train_epoch(backbone, wrapped, optimizer, scaler, loader, a, device)
            val = evaluate(backbone, heads, val_loader, a, device)
            for i, metrics in enumerate(val):
                if best is None or metrics['top1'] > best['metrics']['top1']:
                    best = dict(epoch=epoch + 1, head_index=i, reference_lr=a.lr_grid[i], metrics=metrics,
                                state_dict=copy.deepcopy(heads.heads[i].state_dict()))
            record = dict(epoch=epoch + 1, train_loss=train_loss, validation=val,
                          learning_rates=[g['lr'] for g in optimizer.param_groups])
            scheduler.step()
            rngs = [None] * world
            if distributed():
                dist.all_gather_object(rngs, dino.rng_state())
            else:
                rngs[0] = dino.rng_state()
            if rank == 0:
                state = checkpoint_payload(backbone, config, source, a, dataset_id, heads, optimizer, scheduler,
                                           epoch + 1, best, rngs, world)
                state['scaler'] = scaler.state_dict()
                dino.atomic_save(state, output / 'checkpoint_latest.pth')
                # Include source, configuration and selected weights for standalone evaluation.
                dino.atomic_save(state, output / 'checkpoint_best.pth')
                with (output / 'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(record) + '\n')
                print(json.dumps(record), flush=True)
                if tracker:
                    tracker.log({f'head_{i}/val_top1': m['top1'] for i, m in enumerate(val)}, step=epoch + 1)
        if distributed():
            dist.barrier()
        chosen = torch.load(output / 'checkpoint_best.pth', map_location='cpu', weights_only=False)
        selected = LinearHeads(dino.feature_dim(backbone), classes, 1, loops).to(device)
        selected.heads[0].load_state_dict(chosen['best']['state_dict'])
        best = chosen['best']
    final = evaluate(backbone, selected, val_loader, a, device)[0]
    report = dict(source=source, architecture=architecture, selected_probe_epoch=best['epoch'], selected_reference_lr=best['reference_lr'],
                  best_validation=best['metrics'], final_validation=final, split='ImageNet-1K validation',
                  precision=a.amp_dtype, smoke_test=a.smoke_test, dataset_id=dataset_id)
    if a.loop_weighted:
        report['loop_weights'] = selected.heads[0].loop_logits.detach().softmax(0).tolist()
    if not a.eval_only:
        rows = (output / 'metrics.jsonl').read_text().splitlines()
        report['last_epoch_heads'] = json.loads(rows[-1])['validation']
    if rank == 0:
        (output / 'final_eval.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(dict(output_dir=str(output), **report)), flush=True)
        if tracker:
            tracker.finish()
    return report


if __name__ == '__main__':
    try:
        run(parse_args())
    finally:
        if distributed():
            dist.destroy_process_group()
