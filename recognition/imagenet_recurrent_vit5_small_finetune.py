"""Fine-tune the complete pretrained ViT-5 Small with weight-tied loops."""
from __future__ import annotations

import argparse
import hashlib
from contextlib import nullcontext
import json
import logging
import math
import os
from pathlib import Path
import signal
import time

import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms
from timm.data import Mixup, create_transform
from timm.utils import ModelEmaV3, init_distributed_device, is_primary, random_seed

from imagenet_data import NumericImageFolder
import imagenet_recurrent_convnextv2_atto_fcmae_finetune as shared
from recurrent_vit5 import RecurrentViT5Small, OFFICIAL_COMMIT
from third_party.vit5.augment import new_data_aug_generator
from third_party.vit5.samplers import RASampler

import tempfile
import sys
from collections.abc import Mapping
import imagenet_recurrent_vit5_small as scratch

LOG = logging.getLogger("vit5_small_finetune")
FAMILY = "recurrent_vit5_small_finetune"
DEFAULT_URL = "https://huggingface.co/FengWang3211/ViT-5/resolve/main/vit5_small_patch16_224.pth"
FINETUNE_RECIPE = dict(
    epochs=100, image_size=224, lr=3e-5, min_lr=1e-6, warmup_lr=1e-6,
    warmup_epochs=10, weight_decay=0.05, optimizer="adamw", opt_eps=1e-8,
    opt_betas=[0.9, 0.999], clip_grad=1.0, loss="ce", drop_path_rate=0.05,
    dropout=0.0, mixup=0.8, cutmix=1.0, smoothing=0.1, color_jitter=0.3,
    three_augment=False, repeated_aug=False, reprob=0.25, eval_crop_ratio=1.0,
    model_ema=True, ema_decay=0.99996, amp=True, amp_dtype="bfloat16",
    max_global_batch_size=256, aa="rand-m9-mstd0.5-inc1", batch_size=16,
    hflip=0.5, mixup_prob=1.0, mixup_switch_prob=0.5, mixup_mode="batch",
    remode="pixel", train_interpolation="bicubic", random_resized_crop=True,
    crop_scale=[0.08, 1.0], crop_ratio=[0.75, 4/3],
)
RESTORE_KEYS = tuple(FINETUNE_RECIPE) + (
    "depth", "repeats", "itermode", "midloop", "validation_batch_size",
    "grad_accum_steps", "seed", "workers", "data_root", "limit_train", "limit_val",
    "attention_backend", "grad_checkpointing", "save_every", "pretrained_checkpoint",
    "pretrained_url", "pretrained_weights", "cache_dir",
)
_STOP = False


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key, default in FINETUNE_RECIPE.items():
        option = "--" + key.replace("_", "-")
        if isinstance(default, bool):
            p.add_argument(option, action=argparse.BooleanOptionalAction, default=default)
        elif isinstance(default, list):
            p.add_argument(option, nargs=2, type=float, default=default)
        else:
            p.add_argument(option, type=type(default), default=default)
    for key, default in dict(repeats=2, midloop=0, workers=8, seed=42, save_every=25,
                             limit_train=0, limit_val=0).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    for key in ("validation_batch_size", "grad_accum_steps"):
        p.add_argument("--" + key.replace("_", "-"), type=int)
    for key, default in dict(
        data_root=os.environ.get("DATA_ROOT", "data/imagenet"),
        output_dir="", resume="", pretrained_checkpoint="", pretrained_url=DEFAULT_URL,
        cache_dir=str(Path(__file__).resolve().parents[1] / ".cache/vit5"),
        pretrained_weights="auto", itermode="blockwise", attention_backend="sdpa",
        device="cuda", dist_backend=None, dist_url="env://",
    ).items():
        p.add_argument("--" + key.replace("_", "-"), default=default)
    p.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction, default=False)
    for key in ("print_config", "download_only"):
        p.add_argument("--" + key.replace("_", "-"), action="store_true")
    for key, default in (("project", ""), ("entity", ""), ("name", ""),
                         ("group", ""), ("run-id", ""), ("dir", "wandb/vit5-finetune"),
                         ("mode", "disabled")):
        p.add_argument("--wandb-" + key, default=os.environ.get("WANDB_" + key.upper().replace("-", "_"), default))
    args = p.parse_args(argv)
    tokens = list(sys.argv[1:] if argv is None else argv)
    source_explicit = any(t.split("=")[0] in ("--pretrained-checkpoint", "--pretrained-url", "--pretrained-weights") for t in tokens)
    if args.resume and (source_explicit or args.download_only):
        p.error("--resume cannot be combined with explicit pretrained source options or --download-only")
    if args.pretrained_checkpoint and any(t.split("=")[0] == "--pretrained-url" for t in tokens):
        p.error("Choose a local checkpoint or URL, not both")
    args.depth, args.architecture, args.model_size = 12, "vit5", "small"
    args.qkv_bias, args.smoke = False, False
    return args


def validate_args(a):
    scratch.validate_args(a)
    if a.warmup_epochs >= a.epochs:
        raise ValueError("warmup-epochs must be less than epochs to leave cosine decay updates")
    for key, choices in dict(optimizer=("adamw", "lamb", "fusedlamb"), loss=("ce",),
        pretrained_weights=("auto", "ema", "raw"), attention_backend=("sdpa", "eager"),
        mixup_mode=("batch", "pair", "elem"), remode=("pixel", "rand", "const"),
        train_interpolation=("bicubic", "bilinear", "random"), amp_dtype=("bfloat16", "float16"),
        wandb_mode=("online", "offline", "disabled")).items():
        if getattr(a, key) not in choices:
            raise ValueError(f"Invalid {key}: {getattr(a, key)}; choose {choices}")
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in (a.hflip, a.mixup_prob, a.mixup_switch_prob)):
        raise ValueError("Augmentation probabilities must be in [0, 1]")
    if not math.isfinite(a.opt_eps):
        raise ValueError("opt-eps must be finite")
    if not 0 <= a.dropout < 1:
        raise ValueError("dropout must be in [0, 1)")
    for key in ("crop_scale", "crop_ratio"):
        low, high = getattr(a, key)
        if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
            raise ValueError(f"Invalid {key}")
    if a.crop_scale[1] > 1:
        raise ValueError("crop-scale must be <= 1")
    if a.three_augment and not a.random_resized_crop:
        raise ValueError("ThreeAugment requires random-resized-crop")


def resolve_pretrained(a):
    """Download once on rank zero and propagate failures before any barrier."""
    result = [None]
    if not dist.is_initialized() or dist.get_rank() == 0:
        try:
            if a.pretrained_checkpoint:
                path = Path(a.pretrained_checkpoint).expanduser().resolve()
                if not path.is_file():
                    raise FileNotFoundError(path)
            else:
                cache = Path(a.cache_dir).expanduser().resolve()
                cache.mkdir(parents=True, exist_ok=True)
                path = cache / (hashlib.sha256(a.pretrained_url.encode()).hexdigest()[:16] + "-vit5-small.pth")
                if not path.is_file():
                    fd, tmp = tempfile.mkstemp(prefix=".download-", dir=cache)
                    os.close(fd)
                    try:
                        torch.hub.download_url_to_file(a.pretrained_url, tmp, progress=True)
                        os.replace(tmp, path)
                    finally:
                        Path(tmp).unlink(missing_ok=True)
            result[0] = {"path": str(path)}
        except Exception as exc:
            result[0] = {"error": f"{type(exc).__name__}: {exc}"}
    if dist.is_initialized():
        dist.broadcast_object_list(result, src=0)
    if "error" in result[0]:
        raise RuntimeError("Pretrained acquisition failed: " + result[0]["error"] +
                           "; supply --pretrained-checkpoint with a local file")
    return Path(result[0]["path"])


def load_pretrained(model, path, selection="auto"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Checkpoint must be a mapping")
    key = "state_dict"
    if selection != "raw" and isinstance(checkpoint.get("model_ema"), Mapping):
        key, state = "model_ema", checkpoint["model_ema"]
    elif selection == "ema":
        raise ValueError("Explicit EMA selection requires model_ema")
    elif isinstance(checkpoint.get("model"), Mapping):
        key, state = "model", checkpoint["model"]
    else:
        state = checkpoint
    if not state or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()):
        raise ValueError("Selected weights are not a tensor state dict")
    normalized = {k.removeprefix("module."): v for k, v in state.items()}
    if len(normalized) != len(state):
        raise ValueError("Duplicate parameter names after module prefix removal")
    state = normalized
    if "pos_embed" in state and state["pos_embed"].shape != model.pos_embed.shape:
        pos = state["pos_embed"]
        if pos.ndim != 3 or pos.shape[0] != 1 or pos.shape[2] != model.embed_dim:
            raise ValueError("Invalid position embedding shape")
        size = math.isqrt(pos.shape[1])
        if size * size != pos.shape[1]:
            raise ValueError("Expected square patch-only position embeddings")
        target = model.patch_embed.grid_size
        pos = pos.reshape(1, size, size, model.embed_dim).permute(0, 3, 1, 2)
        state["pos_embed"] = nn.functional.interpolate(pos.float(), size=target, mode="bicubic", align_corners=False).to(pos.dtype).flatten(2).transpose(1, 2)
    model.load_state_dict(state, strict=True)
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    metadata = {k: checkpoint[k] for k in ("epoch", "model_family", "format_version")
                if isinstance(checkpoint.get(k), (str, int, float, bool))}
    return dict(path=str(path), sha256=digest.hexdigest(), weights_key=key, metadata=metadata)


class UpdateCosineScheduler:
    """Schedule successful updates, including exact first/last LR endpoints."""
    def __init__(self, a, optimizer, steps):
        self.optimizer = optimizer
        self.config = dict(total=a.epochs * steps, warmup=a.warmup_epochs * steps,
                           peak=a.lr, minimum=a.min_lr, initial=a.warmup_lr)
        self.update = 0

    def lr_at(self, update):
        c = self.config
        if c["warmup"] and update < c["warmup"]:
            return c["initial"] + (c["peak"] - c["initial"]) * update / max(1, c["warmup"] - 1)
        if update >= c["total"] - 1:
            return c["minimum"]
        progress = min(1., max(0., (update - c["warmup"]) / max(1, c["total"] - c["warmup"] - 1)))
        return c["minimum"] + (c["peak"] - c["minimum"]) * (1 + math.cos(math.pi * progress)) / 2

    def step_update(self, update):
        self.update = update
        for group in self.optimizer.param_groups:
            group["lr"] = self.lr_at(update)

    def state_dict(self):
        return dict(config=self.config, update=self.update)

    def load_state_dict(self, state):
        if state["config"] != self.config:
            raise ValueError("Resume scheduler configuration changed")
        self.step_update(state["update"])


def run_identity(a):
    project = f"vit5-small-finetune-d12-r{a.repeats}-{a.itermode}-midloop{a.midloop}-w384-h6-p16-reg4-img{a.image_size}"
    payload = {key: getattr(a, key) for key in RESTORE_KEYS}
    payload["world_size"] = a.world_size
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]
    name = (f"ft-ep{a.epochs}-{a.optimizer}-lr{a.lr:g}-wd{a.weight_decay:g}"
            f"-gbs{shared.effective_batch_size(a)}-mb{a.batch_size}-acc{a.grad_accum_steps}"
            f"-wu{a.warmup_epochs}-dp{a.drop_path_rate:g}-mx{a.mixup:g}-cm{a.cutmix:g}"
            f"-sm{a.smoothing:g}-ema{a.ema_decay if a.model_ema else 'off'}-seed{a.seed}-{fingerprint}")
    return dict(project=project, name=name, output_dir=f"outputs/{project}/{name}", fingerprint=fingerprint)


create_optimizer = scratch.create_optimizer
ClassificationLoss = scratch.ClassificationLoss


def create_loaders(a):
    if a.three_augment:
        train_transform = new_data_aug_generator(argparse.Namespace(
            input_size=a.image_size, src=False, color_jitter=a.color_jitter))
        if a.reprob:
            from timm.data.random_erasing import RandomErasing
            train_transform.transforms.append(RandomErasing(a.reprob, mode=a.remode, device="cpu"))
    else:
        train_transform = create_transform(input_size=a.image_size, is_training=True,
            color_jitter=a.color_jitter, auto_augment=a.aa or None,
            interpolation=a.train_interpolation, re_prob=a.reprob, re_mode=a.remode,
            hflip=a.hflip, scale=tuple(a.crop_scale), ratio=tuple(a.crop_ratio))
    if a.three_augment:
        from timm.data.transforms import RandomResizedCropAndInterpolation
        train_transform.transforms[0] = RandomResizedCropAndInterpolation(
            a.image_size, scale=tuple(a.crop_scale), ratio=tuple(a.crop_ratio),
            interpolation=a.train_interpolation)
        for transform in train_transform.transforms:
            if isinstance(transform, transforms.RandomHorizontalFlip):
                transform.p = a.hflip
    if not a.random_resized_crop:
        train_transform.transforms[0] = transforms.Resize((a.image_size, a.image_size),
            interpolation=transforms.InterpolationMode.BICUBIC if a.train_interpolation == "bicubic" else transforms.InterpolationMode.BILINEAR)
    a.resolved_train_transform = repr(train_transform)
    val_transform = transforms.Compose([
        transforms.Resize(int(a.image_size / a.eval_crop_ratio), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(a.image_size), transforms.ToTensor(),
        transforms.Normalize(shared.IMAGENET_MEAN, shared.IMAGENET_STD),
    ])
    train = NumericImageFolder(Path(a.data_root) / "train", transform=train_transform)
    val = NumericImageFolder(Path(a.data_root) / "val", transform=val_transform)
    if train.class_to_idx != val.class_to_idx:
        raise ValueError("train/val class mappings differ")
    num_classes = max(train.class_to_idx.values()) + 1
    if num_classes != 1000 and not a.smoke:
        raise ValueError(f"Expected 1000 ImageNet classes, got {num_classes}")
    if a.limit_train:
        train = Subset(train, range(min(len(train), a.limit_train)))
    if a.limit_val:
        val = Subset(val, range(min(len(val), a.limit_val)))
    if a.repeated_aug:
        sampler = RASampler(train, num_replicas=a.world_size, rank=a.rank)
        if not len(sampler):
            raise ValueError("official repeated augmentation requires at least 256 samples; use --no-repeated-aug for tiny datasets")
    else:
        sampler = DistributedSampler(train, num_replicas=a.world_size, rank=a.rank, seed=a.seed)
    val_sampler = shared.DistributedEvalSampler(val, a.rank, a.world_size)
    kwargs = dict(num_workers=a.workers, pin_memory=a.device.type == "cuda", persistent_workers=False)
    return (DataLoader(train, batch_size=a.batch_size, sampler=sampler, drop_last=True, **kwargs),
            DataLoader(val, batch_size=a.validation_batch_size or a.batch_size, sampler=val_sampler, **kwargs),
            sampler, num_classes, len(train), len(val))


def train_one_epoch(a, model, loader, optimizer, criterion, mixup, ema, scaler, updates, scheduler):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    steps = len(loader) // a.grad_accum_steps
    total_loss = samples = 0.0
    for index, (images, labels) in enumerate(loader):
        if index >= steps * a.grad_accum_steps:
            break
        images, labels = images.to(a.device, non_blocking=True), labels.to(a.device, non_blocking=True)
        if mixup is not None:
            images, labels = mixup(images, labels)
        update = (index + 1) % a.grad_accum_steps == 0
        context = model.no_sync() if isinstance(model, DDP) and not update else nullcontext()
        with context:
            with shared._autocast(a):
                loss = criterion(model(images), labels)
            finite = torch.isfinite(loss.detach()).to(torch.int32)
            if dist.is_initialized():
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError("Non-finite loss on at least one rank")
            scaled_loss = loss / a.grad_accum_steps
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            if update:
                scheduler.step_update(updates)
                if scaler is not None:
                    scaler.unscale_(optimizer)
                if a.optimizer == "adamw" and a.clip_grad:
                    nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad)
                if scaler is not None:
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    stepped = scaler.get_scale() >= old_scale
                else:
                    optimizer.step()
                    stepped = True
                if stepped:
                    updates += 1
                    if ema is not None:
                        ema.update(shared._unwrap(model), step=updates)
                optimizer.zero_grad(set_to_none=True)
        total_loss += loss.detach().item() * images.shape[0]
        samples += images.shape[0]
    total_loss, samples = shared._reduce_sums([total_loss, samples], a.device)
    return {"loss": total_loss / samples}, updates


def load_resume(path, a):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("model_family") != FAMILY or ckpt.get("format_version") != 1:
        raise ValueError("Incompatible fine-tune resume checkpoint")
    if ckpt["world_size"] != a.world_size:
        raise ValueError("Resume world size differs from checkpoint")
    for key in RESTORE_KEYS:
        if key not in ckpt["arguments"]:
            raise ValueError(f"Resume checkpoint is missing {key}")
        setattr(a, key, ckpt["arguments"][key])
    a.output_dir = str(Path(path).resolve().parent)
    return ckpt


def _request_stop(signum, _frame):
    global _STOP
    _STOP = True
    LOG.warning("Received signal %s; saving and exiting at epoch boundary", signum)


def stop_requested(a):
    flag = torch.tensor(int(_STOP), device=a.device)
    if dist.is_initialized():
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def run(a):
    global _STOP
    _STOP = False
    shared.setup_logging_once()
    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGUSR1, _request_stop)
    a.device = init_distributed_device(a)
    ckpt = load_resume(a.resume, a) if a.resume else None
    if a.device.type != "cuda":
        if ckpt and ckpt["arguments"]["amp"]:
            raise ValueError("Cannot exactly resume an AMP run on CPU")
        a.amp = False
    validate_args(a)
    shared.resolve_grad_accum_steps(a)
    random_seed(a.seed, a.rank)
    train, val, sampler, classes, train_size, val_size = create_loaders(a)
    steps_per_epoch = len(train) // a.grad_accum_steps
    if steps_per_epoch < 1:
        raise ValueError("Not enough training samples for one effective batch")
    model = RecurrentViT5Small(a.depth, a.repeats, a.image_size, classes,
                               a.drop_path_rate, a.attention_backend, a.grad_checkpointing,
                               a.architecture, a.model_size, a.qkv_bias,
                               itermode=a.itermode, midloop=a.midloop)
    model.dropout_rate = a.dropout
    if not ckpt:
        source = load_pretrained(model, resolve_pretrained(a), a.pretrained_weights)
        source["url"] = None if a.pretrained_checkpoint else a.pretrained_url
        LOG.info("Loaded pretrained weights: %s", source)
    else:
        source = ckpt["config"]["pretrained"]
    if ckpt:
        model.load_state_dict(ckpt["model"], strict=True)
        if ckpt["config"]["steps_per_epoch"] != steps_per_epoch:
            raise ValueError("Resume dataset/optimizer update count changed")
    model.to(a.device)
    identity = run_identity(a)
    run_name = identity["name"]
    a.output_dir = a.output_dir or identity["output_dir"]
    saved_wandb = ckpt.get("wandb", {}) if ckpt else {}
    a.wandb_name = saved_wandb.get("name") or a.wandb_name or run_name
    a.wandb_project = saved_wandb.get("project") or a.wandb_project or identity["project"]
    output = Path(a.output_dir)
    latest = output / "checkpoint_latest.pt"
    if latest.exists() and not ckpt:
        raise FileExistsError(f"{latest} exists; use --resume or a new output directory")
    config = dict(model_family=FAMILY, official_commit=OFFICIAL_COMMIT,
                  initialization="pretrained-finetune", pretrained=source,
                  recipe_defaults=FINETUNE_RECIPE, training=shared._plain_args(a),
                  run_identity=identity, effective_batch_size=shared.effective_batch_size(a),
                  steps_per_epoch=steps_per_epoch, train_size=train_size, val_size=val_size,
                  architecture=dict(depth=12, repeats=a.repeats, midloop=a.midloop,
                                    itermode=a.itermode, block_applications=model.block_applications,
                                    parameters=sum(p.numel() for p in model.parameters())))
    optimizer = create_optimizer(a, model)
    scheduler = UpdateCosineScheduler(a, optimizer, steps_per_epoch)
    if ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
    if a.distributed:
        model = DDP(model, device_ids=[a.device.index] if a.device.type == "cuda" else None)
    ema = ModelEmaV3(shared._unwrap(model), decay=a.ema_decay, use_warmup=False,
                    foreach=a.device.type == "cuda") if a.model_ema else None
    scaler = torch.amp.GradScaler("cuda") if a.amp and a.amp_dtype == "float16" else None
    start, updates, best_raw, best_ema = 0, 0, -1., -1.
    best_raw_epoch = best_ema_epoch = None
    if ckpt:
        if ema is not None:
            ema.module.load_state_dict(ckpt["model_ema"], strict=True)
        if scaler is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start, updates = ckpt["epoch"] + 1, ckpt["num_updates"]
        best_raw, best_ema = ckpt["best_raw_acc1"], ckpt["best_ema_acc1"]
        best_raw_epoch, best_ema_epoch = ckpt.get("best_raw_epoch"), ckpt.get("best_ema_epoch")
    mixup = Mixup(mixup_alpha=a.mixup, cutmix_alpha=a.cutmix, label_smoothing=a.smoothing,
                  num_classes=classes, prob=a.mixup_prob, switch_prob=a.mixup_switch_prob,
                  mode=a.mixup_mode) if a.mixup or a.cutmix else None
    criterion = ClassificationLoss(a.loss, a.smoothing)
    wandb_run = shared.init_wandb(a, config, ckpt)
    metrics_path = output / "metrics.jsonl"
    if is_primary(a):
        output.mkdir(parents=True, exist_ok=True)
        shared.atomic_json_save(config, output / "config.json")
        shared.prepare_metrics_file(metrics_path, start, bool(ckpt))
        LOG.info("%s; parameters=%d, expanded blocks=%d, accumulation=%d", run_name,
                 config["architecture"]["parameters"], config["architecture"]["block_applications"], a.grad_accum_steps)
    if ckpt:
        shared.restore_rng_state(a, ckpt)
    for epoch in range(start, a.epochs):
        started = time.time()
        sampler.set_epoch(epoch)
        train_metrics, updates = train_one_epoch(a, model, train, optimizer, criterion, mixup, ema, scaler, updates, scheduler)
        # Unequal validation shard lengths must not trigger DDP forward collectives.
        raw_metrics = shared.evaluate(a, shared._unwrap(model), val)
        ema_metrics = shared.evaluate(a, ema.module, val) if ema is not None else {"acc1": -1.}
        improved_raw, improved_ema = raw_metrics["acc1"] > best_raw, ema_metrics["acc1"] > best_ema
        if improved_raw:
            best_raw_epoch = epoch + 1
        if improved_ema:
            best_ema_epoch = epoch + 1
        best_raw, best_ema = max(best_raw, raw_metrics["acc1"]), max(best_ema, ema_metrics["acc1"])
        record = dict(epoch=epoch, num_updates=updates, train=train_metrics, raw=raw_metrics, ema=ema_metrics,
                      best_raw_acc1=best_raw, best_ema_acc1=best_ema, lr=optimizer.param_groups[0]["lr"],
                      best_raw_epoch=best_raw_epoch, best_ema_epoch=best_ema_epoch,
                      epoch_sec=time.time() - started)
        if ema is None:
            for key in ("ema", "best_ema_acc1", "best_ema_epoch"):
                record.pop(key, None)
        if is_primary(a):
            shared.append_metric(metrics_path, record)
            if wandb_run:
                wandb_run.log(record, step=epoch + 1)
                if hasattr(wandb_run, "summary"):
                    wandb_run.summary.update({k: v for k, v in record.items() if k.startswith("best_")})
        rng = shared.collect_rng_states(a)
        if is_primary(a):
            state = dict(format_version=1, model_family=FAMILY, epoch=epoch, num_updates=updates,
                         world_size=a.world_size, arguments=shared._plain_args(a), config=config,
                         model=shared._unwrap(model).state_dict(), model_ema=ema.module.state_dict() if ema is not None else None,
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         scaler=scaler.state_dict() if scaler else None, rng_by_rank=rng,
                         best_raw_acc1=best_raw, best_ema_acc1=best_ema,
                         best_raw_epoch=best_raw_epoch, best_ema_epoch=best_ema_epoch,
                         wandb=shared.wandb_metadata(wandb_run))
            shared.atomic_torch_save(state, latest)
            for save, filename in ((improved_raw, "checkpoint_best_raw.pt"),
                                   (improved_ema, "checkpoint_best_ema.pt"),
                                   (epoch + 1 == a.epochs, "checkpoint_final.pt"),
                                   (a.save_every and (epoch + 1) % a.save_every == 0, f"checkpoint_epoch_{epoch+1:04d}.pt")):
                if save:
                    shared.duplicate_checkpoint(latest, output / filename)
            best_metrics = dict(
                raw=dict(acc1=best_raw, epoch=best_raw_epoch, checkpoint="checkpoint_best_raw.pt", weights_key="model"),
                ema=dict(acc1=best_ema, epoch=best_ema_epoch, checkpoint="checkpoint_best_ema.pt", weights_key="model_ema"),
            )
            if ema is None:
                best_metrics.pop("ema")
            shared.atomic_json_save(best_metrics, output / "best_metrics.json")
            LOG.info("epoch=%d/%d loss=%.4f raw=%.3f ema=%.3f best_raw=%.3f best_ema=%.3f sec=%.1f",
                     epoch+1, a.epochs, train_metrics["loss"], raw_metrics["acc1"], ema_metrics["acc1"],
                     best_raw, best_ema, record["epoch_sec"])
        if stop_requested(a):
            break
    if wandb_run:
        wandb_run.finish()


def main(argv=None):
    try:
        a = parse_args(argv)
        if a.print_config or a.download_only:
            a.world_size = int(os.environ.get("WORLD_SIZE", "1"))
            if a.resume:
                load_resume(a.resume, a)
            validate_args(a)
            shared.resolve_grad_accum_steps(a)
            identity = run_identity(a)
            if a.print_config:
                print(json.dumps(dict(arguments=vars(a), identity=identity,
                    effective_batch_size=shared.effective_batch_size(a),
                    block_applications=2 + 10 * a.repeats if a.midloop else 12 * a.repeats,
                    pretrained_source=a.pretrained_checkpoint or a.pretrained_url), indent=2))
            else:
                print(resolve_pretrained(a))
            return
        run(a)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
