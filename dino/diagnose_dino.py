"""Compare ConvNeXt or Looped ViT DINO teachers on reproducible ImageNet samples."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import tempfile

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T

import imagenet_recurrent_cnn_dino as dino
from imagenet_data import NumericImageFolder


def balanced_indices(dataset, per_class, seed):
    if per_class < 0:
        raise ValueError('Per-class sample limits must be nonnegative; zero selects all')
    generator = torch.Generator().manual_seed(seed)
    groups = {}
    for i, target in enumerate(dataset.targets):
        groups.setdefault(target, []).append(i)
    indices = []
    for label in sorted(groups):
        group = groups[label]
        order = torch.randperm(len(group), generator=generator)[:per_class or len(group)].tolist()
        indices.extend(group[i] for i in order)
    return indices


def feature_statistics(features):
    if len(features) < 2 or not torch.isfinite(features).all():
        raise ValueError('Feature diagnostics require at least two finite samples')
    x = features.double()
    variance = x.var(0, unbiased=False)
    z = F.normalize(x, dim=1)
    centered = z - z.mean(0)
    eigenvalues = torch.linalg.eigvalsh(centered.T @ centered / len(z)).clamp_min(0)
    total = eigenvalues.sum()
    weights = eigenvalues / total.clamp_min(1e-30)
    rank = float((-(weights * weights.clamp_min(1e-30).log()).sum()).exp()) if total > 1e-20 else 0.
    # Exact mean over all distinct ordered pairs, without an N x N matrix.
    pair_cosine = ((z.sum(0).square().sum() - z.square().sum()) / (len(z) * (len(z) - 1))).item()
    return dict(raw_variance_mean=variance.mean().item(), raw_variance_min=variance.min().item(),
                normalized_variance_mean=z.var(0, unbiased=False).mean().item(),
                normalized_effective_rank=rank, feature_dimension=x.shape[1],
                mean_pairwise_cosine=pair_cosine, mean_feature_norm=x.norm(dim=1).mean().item())


class OutputStatistics:
    def __init__(self, dimensions):
        self.total = torch.zeros(dimensions, dtype=torch.float64)
        self.histogram = torch.zeros(dimensions, dtype=torch.int64)
        self.entropy = self.confidence = 0.
        self.count = 0

    def update(self, probabilities):
        p = probabilities.detach().double().cpu()
        if not torch.isfinite(p).all():
            raise FloatingPointError('Nonfinite teacher probabilities')
        self.total += p.sum(0)
        self.histogram += torch.bincount(p.argmax(1), minlength=p.shape[1])
        self.entropy += float(-(p * p.clamp_min(1e-30).log()).sum())
        self.confidence += float(p.max(1).values.sum())
        self.count += len(p)

    def result(self):
        marginal = self.total / self.count
        entropy = float(-(marginal * marginal.clamp_min(1e-30).log()).sum())
        conditional = self.entropy / self.count
        return dict(mean_image_entropy=conditional, marginal_entropy=entropy,
                    entropy_gap=entropy - conditional,
                    effective_prototypes=float(torch.tensor(entropy).exp()),
                    used_argmax_prototypes=int((self.histogram > 0).sum()),
                    largest_argmax_fraction=float(self.histogram.max()) / self.count,
                    mean_max_probability=self.confidence / self.count,
                    argmax_counts=self.histogram.tolist())


@torch.inference_mode()
def extract(model, loader, config, device, center=None, temperature=None):
    features, targets = [], []
    stats = OutputStatistics(config.out_dim) if center is not None else None
    for batch_index, (images, labels) in enumerate(loader):
        with dino.autocast(config, device):
            output = dino.backbone_features(model.backbone, images.to(device, non_blocking=True))
            logits = model.head(output) if stats is not None else None
        features.append(output.float().cpu())
        targets.append(labels)
        if stats is not None:
            stats.update(((logits.float() - center) / temperature).softmax(-1))
        if batch_index % 50 == 0:
            print(f'  batches {batch_index + 1}/{len(loader)}', flush=True)
    return torch.cat(features), torch.cat(targets), stats.result() if stats is not None else None


def plot_report(report, output):
    """Render saved measurements without loading checkpoints or requiring CUDA."""
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'dino-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    rows = sorted(report['results'], key=lambda r: r['epoch'])
    if not rows:
        raise ValueError('Report has no completed evaluations to plot')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    epochs = [r['epoch'] for r in rows]
    panels = [
        ('kNN accuracy', 'Accuracy (%)', [('knn', 'top1', 'Top-1'), ('knn', 'top5', 'Top-5')]),
        ('Teacher entropy', 'Entropy (nats)', [('outputs', 'mean_image_entropy', 'Per-image'),
            ('outputs', 'marginal_entropy', 'Marginal'), ('outputs', 'entropy_gap', 'Gap')]),
        ('Prototype diversity', 'Count', [('outputs', 'used_argmax_prototypes', 'Used argmax'),
            ('outputs', 'effective_prototypes', 'Effective')]),
        ('Normalized feature variance', 'Mean variance', [('features', 'normalized_variance_mean', 'Variance')]),
        ('Feature effective rank', 'Rank', [('features', 'normalized_effective_rank', 'Effective rank')]),
        ('Cross-image feature similarity', 'Mean cosine', [('features', 'mean_pairwise_cosine', 'Pair cosine')]),
    ]

    def draw(ax, panel):
        title, ylabel, curves = panel
        for group, key, label in curves:
            ax.plot(epochs, [r[group][key] for r in rows], marker='o', label=label)
        ax.set(title=title, xlabel='Completed epoch', ylabel=ylabel)
        ax.xaxis.set_major_locator(MultipleLocator(20))
        ax.grid(True, alpha=.3)
        ax.legend()
        if title == 'kNN accuracy':
            ax.set_ylim(0, 100)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    for ax, panel in zip(axes.flat, panels):
        draw(ax, panel)
    fig.suptitle(f"DINO diagnostics: {report['samples']['train']:,} bank / {report['samples']['val']:,} validation images")
    for suffix in ('png', 'pdf'):
        fig.savefig(output / f'diagnostics_metrics.{suffix}', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    draw(ax, panels[0])
    for suffix in ('png', 'pdf'):
        fig.savefig(output / f'knn_accuracy.{suffix}', dpi=180)
    plt.close(fig)


def resolve_checkpoints(a):
    """Use stored completed epochs for explicit files, never infer them from names."""
    if a.checkpoints:
        if a.epochs is not None:
            raise ValueError('--checkpoints and --epochs cannot be combined')
        selected = []
        for name in a.checkpoints:
            path = Path(name).resolve()
            state = dino.load_checkpoint(path)
            selected.append((state['epoch'], path))
            del state
    else:
        if a.epochs is None:
            a.epochs = sorted(int(p.stem.split('_')[-1]) for p in Path(a.run_dir).glob('checkpoint_*.pth')
                              if p.stem.split('_')[-1].isdigit()
                              and int(p.stem.split('_')[-1]) > 0
                              and int(p.stem.split('_')[-1]) % a.epoch_every == 0)
        selected = [(epoch, Path(a.run_dir) / f'checkpoint_{epoch:04d}.pth') for epoch in a.epochs]
    epochs = [epoch for epoch, _ in selected]
    if not epochs or any(not isinstance(e, int) or e <= 0 for e in epochs) or len(set(epochs)) != len(epochs):
        raise ValueError('Need unique positive checkpoint epochs; no matching checkpoints may be available')
    for _, path in selected:
        if not path.is_file():
            raise FileNotFoundError(path)
    a.epochs = sorted(epochs)
    return sorted(selected)


def diagnostic_teacher(state, a, device):
    """Reconstruct the exact training architecture and validate evaluation inputs."""
    config = dino.normalize_model_config(argparse.Namespace(**state['config']))
    if a.model_type != 'auto' and config.model_type != a.model_type:
        raise ValueError(f'Expected {a.model_type} checkpoint, found {config.model_type}')
    if config.model_type == 'vit':
        if a.crop_size < config.vit_patch_size or a.crop_size % config.vit_patch_size:
            raise ValueError('ViT evaluation crop size must be a positive multiple of patch size 16')
        if not config.dynamic_input and a.crop_size != config.global_size:
            raise ValueError('Fixed-input ViT crop size must equal the checkpoint global_size')
    signature = dino.architecture_config(config)
    config.amp_dtype = a.amp_dtype
    model = dino.MultiCropModel(config, teacher=True)
    model.load_state_dict(state['teacher'], strict=True)
    model = model.to(device).requires_grad_(False).eval()
    readout = dict(model_type=config.model_type, dimension=dino.feature_dim(model.backbone),
                   description='final normalized CLS' if config.model_type == 'vit' else 'backbone forward_features readout')
    return model, config, signature, readout


def run(a):
    if a.plot_report:
        source = Path(a.plot_report)
        report = json.loads(source.read_text())
        plot_report(report, a.output_dir or source.parent)
        return report
    if (not a.run_dir and not a.checkpoints) or not a.data_root or not a.output_dir:
        raise ValueError('Evaluation requires --run-dir or --checkpoints, plus --data-root and --output-dir')
    if a.epoch_every <= 0:
        raise ValueError('--epoch-every must be positive')
    checkpoints = resolve_checkpoints(a)
    print(f'Evaluating completed epochs: {a.epochs}', flush=True)
    if min(a.batch_size, a.k, a.crop_size, a.resize) <= 0 or min(a.train_per_class, a.val_per_class, a.workers) < 0:
        raise ValueError('Batch size, k and image sizes must be positive; sample limits and workers must be nonnegative')
    device = torch.device(a.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; use --device cpu for a small smoke test')
    if device.type == 'cpu' and a.amp_dtype == 'float16':
        raise ValueError('Use --amp-dtype float32 on CPU')
    output = Path(a.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    transform = T.Compose([T.Resize(a.resize, interpolation=T.InterpolationMode.BICUBIC),
                           T.CenterCrop(a.crop_size), T.ToTensor(),
                           T.Normalize((.485, .456, .406), (.229, .224, .225))])
    datasets = [NumericImageFolder(Path(a.data_root) / split, transform) for split in ('train', 'val')]
    if datasets[0].class_to_idx != datasets[1].class_to_idx:
        raise ValueError('train/val class mappings differ')
    manifest, loaders = {}, []
    for split, ds, count in zip(('train', 'val'), datasets, (a.train_per_class, a.val_per_class)):
        indices = balanced_indices(ds, count, a.seed)
        manifest[split] = [dict(path=str(Path(ds.samples[i][0]).relative_to(a.data_root)), label=ds.samples[i][1]) for i in indices]
        loaders.append(DataLoader(Subset(ds, indices), batch_size=a.batch_size, shuffle=False,
                                  num_workers=a.workers, pin_memory=device.type == 'cuda'))
    if len(manifest['train']) < a.k or len(manifest['val']) < 2:
        raise ValueError('Need at least k training images and two validation images')
    encoded = json.dumps(manifest, sort_keys=True)
    (output / 'subset.json').write_text(encoded + '\n')
    report = dict(settings=vars(a), subset_sha256=hashlib.sha256(encoded.encode()).hexdigest(),
                  samples={s: len(v) for s, v in manifest.items()}, results=[])
    architecture = None
    for epoch, path in checkpoints:
        state = dino.load_checkpoint(path)
        if state['epoch'] != epoch:
            raise ValueError(f'Checkpoint epoch mismatch or file changed since selection: {path}')
        model, config, signature, readout = diagnostic_teacher(state, a, device)
        if architecture is not None and signature != architecture:
            raise ValueError('Checkpoint architectures differ')
        architecture = signature
        report['architecture'] = signature
        center = state['criterion']['center'].to(device)
        temperature = dino.temperature(config, epoch - 1)
        del state
        start = time.monotonic()
        print(f'Epoch {epoch}: train feature bank', flush=True)
        bank, labels, _ = extract(model, loaders[0], config, device)
        print(f'Epoch {epoch}: validation features and teacher outputs', flush=True)
        queries, targets, outputs = extract(model, loaders[1], config, device, center, temperature)
        knn = dino.weighted_knn(F.normalize(bank, dim=1), labels, F.normalize(queries, dim=1), targets,
                                k=a.k, temperature=.07, query_chunk=128, bank_chunk=4096, device=device)
        result = dict(epoch=epoch, checkpoint=str(path.resolve()), teacher_temperature=temperature,
                      readout=readout, knn_config=dict(k=a.k, temperature=.07, similarity='cosine',
                                                     query_chunk=128, bank_chunk=4096),
                      knn=knn, features=feature_statistics(queries), outputs=outputs,
                      elapsed_seconds=time.monotonic() - start)
        report['results'].append(result)
        (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        plot_report(report, output)
        print(json.dumps({k: v for k, v in result.items() if k != 'outputs'}), flush=True)
        del model, bank, queries, center
    lines = ['| Epoch | kNN top1 | top5 | Mean image entropy | Marginal entropy | Entropy gap | Used prototypes | Max assignment | Feature variance | Effective rank | Pair cosine |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in report['results']:
        o, f = r['outputs'], r['features']
        values = [r['epoch'], r['knn']['top1'], r['knn']['top5'], o['mean_image_entropy'],
                  o['marginal_entropy'], o['entropy_gap'], o['used_argmax_prototypes'],
                  o['largest_argmax_fraction'], f['raw_variance_mean'], f['normalized_effective_rank'], f['mean_pairwise_cosine']]
        lines.append('| ' + ' | '.join(f'{x:.5g}' for x in values) + ' |')
    (output / 'comparison.md').write_text('\n'.join(lines) + '\n')
    return report


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir')
    p.add_argument('--data-root')
    p.add_argument('--output-dir', help='New evaluation directory; plot-only mode defaults to the report directory')
    p.add_argument('--plot-report', help='Only plot an existing report.json; no GPU required')
    p.add_argument('--epochs', nargs='+', type=int, help='Explicit completed checkpoint epochs')
    p.add_argument('--checkpoints', '--checkpoint', nargs='+',
                   help='Explicit checkpoint paths, including latest; stored epochs label the results')
    p.add_argument('--epoch-every', type=int, default=20, help='Discover existing checkpoints at this interval')
    p.add_argument('--model-type', choices=['auto', 'conv', 'vit'], default='auto',
                   help='Infer the saved architecture or require a specific model type')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--amp-dtype', choices=['float32', 'float16', 'bfloat16'], default='float32')
    for name, default in dict(train_per_class=50, val_per_class=10, seed=0, batch_size=64,
                              workers=8, k=20, resize=256, crop_size=224).items():
        p.add_argument('--' + name.replace('_', '-'), type=int, default=default,
                       help='Images per class; 0 selects all' if name.endswith('_per_class') else None)
    return p.parse_args(argv)


if __name__ == '__main__':
    run(parse_args())
