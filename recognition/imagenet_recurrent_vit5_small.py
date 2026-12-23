"""Train a weight-tied ViT-5-Small from scratch on ImageNet-1K.

Defaults: six unique blocks repeated six times, bViT's 300-epoch recipe.
The optional official ViT-5 Small recipe uses 800 epochs.
"""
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
from timm.optim import Lamb
from timm.scheduler import CosineLRScheduler
from timm.utils import ModelEmaV3, init_distributed_device, is_primary, random_seed

from imagenet_data import NumericImageFolder
import imagenet_recurrent_convnextv2_atto_fcmae_finetune as shared
from recurrent_vit5 import RecurrentViT5Small, OFFICIAL_COMMIT
from third_party.vit5.augment import new_data_aug_generator
from third_party.vit5.samplers import RASampler

LOG = logging.getLogger("recurrent_vit5_small")
FAMILY = "recurrent_vit5_small_scratch"
OFFICIAL_RECIPE = dict(
    epochs=800, image_size=224, lr=4e-3, min_lr=1e-5, warmup_lr=1e-6,
    warmup_epochs=5, weight_decay=0.05, optimizer="lamb", opt_eps=1e-8,
    opt_betas=[0.9, 0.999], clip_grad=1.0, loss="bce", drop_path_rate=0.05,
    mixup=0.8, cutmix=1.0, smoothing=0.0, color_jitter=0.3,
    three_augment=True, repeated_aug=True, reprob=0.0, eval_crop_ratio=1.0,
    ema_decay=0.99996, amp=True, amp_dtype="bfloat16",
    max_global_batch_size=2048, warmup_prefix=False,
    aa="rand-m9-mstd0.5-inc1",
)
BVIT_RECIPE = {**OFFICIAL_RECIPE, **dict(
    epochs=300, optimizer="adamw", lr=5e-4, min_lr=0.0, warmup_epochs=30,
    warmup_lr=5e-4 * 0.033, warmup_prefix=True, loss="ce", smoothing=0.1,
    drop_path_rate=0.0, max_global_batch_size=1024, ema_decay=0.99995,
    three_augment=False, repeated_aug=False, color_jitter=0.0, reprob=0.25,
    clip_grad=0.0,
)}
RECIPES = {"vit5": OFFICIAL_RECIPE, "bvit": BVIT_RECIPE}
BVIT_ASSUMPTIONS = [
    "bViT does not specify RandAugment magnitude or erasing probability: use rand-m9-mstd0.5-inc1 and reprob=0.25.",
    "Unspecified optimizer betas/epsilon use (0.9, 0.999)/1e-8; no extra color jitter, repeated augmentation or clipping.",
    "Evaluation crop ratio 1.0 and bf16 AMP are retained from the ViT-5 implementation; not specified by bViT.",
    "bViT LR 5e-4 is used directly without batch scaling; warmup LR defaults to 0.033 times the chosen LR.",
    "Only the training recipe is transferred: the model remains recurrent ViT-5-Small, not the bViT architecture.",
]
RESTORE_KEYS = tuple(OFFICIAL_RECIPE) + (
    "architecture", "model_size", "qkv_bias",
    "depth", "repeats", "itermode", "midloop", "batch_size", "validation_batch_size", "max_global_batch_size",
    "grad_accum_steps", "seed", "workers", "data_root", "limit_train", "limit_val",
    "attention_backend", "grad_checkpointing", "aa", "smoke", "save_every", "recipe",
)
_STOP = False


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipe", choices=tuple(RECIPES), default="bvit")
    p.add_argument("--architecture", choices=("vit5", "bvit"), default="vit5",
                   help="backbone preset, independent of training recipe")
    p.add_argument("--model-size", choices=("small", "base", "large"), default="small")
    p.add_argument("--qkv-bias", action=argparse.BooleanOptionalAction, default=None,
                   help="default: off for ViT-5, on for bViT (paper unspecified)")
    p.add_argument("--print-config", action="store_true", help="print resolved recipe and run identity, then exit")
    p.add_argument("--depth", "--num-blocks", type=int, default=6, help="number of unique blocks")
    p.add_argument("--repeats", type=int, default=6, help="applications of each shared block")
    p.add_argument("--midloop", type=int, choices=(0, 1), default=0,
                   help="1: run first/last blocks once and repeat only middle blocks")
    p.add_argument("--itermode", choices=("blockwise", "layerwise"), default="blockwise",
                   help="repeat the whole stack or repeat each layer before advancing")
    p.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "data/imagenet"))
    p.add_argument("--output-dir", default="")
    p.add_argument("--resume", default="")
    p.add_argument("--batch-size", type=int, default=32, help="per GPU micro-batch")
    p.add_argument("--validation-batch-size", type=int, default=None)
    p.add_argument("--max-global-batch-size", type=int, default=2048)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    for key in ("epochs", "image_size", "warmup_epochs"):
        p.add_argument("--" + key.replace("_", "-"), type=int,
                       default=OFFICIAL_RECIPE[key])
    for key in ("lr", "min_lr", "warmup_lr", "weight_decay", "opt_eps", "clip_grad",
                "drop_path_rate", "mixup", "cutmix", "smoothing", "color_jitter",
                "reprob", "eval_crop_ratio", "ema_decay"):
        p.add_argument("--" + key.replace("_", "-"), type=float, default=OFFICIAL_RECIPE[key])
    p.add_argument("--opt-betas", nargs=2, type=float, default=[0.9, 0.999])
    p.add_argument("--optimizer", choices=("lamb", "fusedlamb", "adamw"), default="lamb")
    p.add_argument("--loss", choices=("bce", "ce"), default="bce")
    for key in ("three_augment", "repeated_aug", "amp"):
        p.add_argument("--" + key.replace("_", "-"), action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--warmup-prefix", action=argparse.BooleanOptionalAction, default=False,
                   help="exclude warmup from the cosine decay duration (bViT)")
    p.add_argument("--aa", default="rand-m9-mstd0.5-inc1", help="used with --no-three-augment")
    p.add_argument("--amp-dtype", choices=("bfloat16", "float16"), default="bfloat16")
    p.add_argument("--attention-backend", choices=("sdpa", "eager"), default="sdpa")
    p.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dist-backend", default=None)
    p.add_argument("--dist-url", default="env://")
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--limit-val", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="CPU/synthetic-data check; random initialization as in real training")
    for key, default in (("project", ""), ("entity", ""), ("name", ""),
                         ("group", ""), ("run-id", ""), ("dir", "wandb/recurrent-vit5-small")):
        p.add_argument("--wandb-" + key, default=os.environ.get("WANDB_" + key.upper().replace("-", "_"), default))
    p.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default=os.environ.get("WANDB_MODE", "disabled"))
    selected, _ = p.parse_known_args(argv)
    p.set_defaults(**RECIPES[selected.recipe])
    p.set_defaults(warmup_lr=None)
    args = p.parse_args(argv)
    if args.qkv_bias is None:
        args.qkv_bias = args.architecture == "bvit"
    if args.warmup_lr is None:
        args.warmup_lr = 0.033 * args.lr if args.recipe == "bvit" else OFFICIAL_RECIPE["warmup_lr"]
    args.grad_accum_steps = None
    return args


def validate_args(a):
    if a.midloop not in (0, 1):
        raise ValueError("midloop must be 0 or 1")
    if a.itermode not in ("blockwise", "layerwise"):
        raise ValueError("itermode must be blockwise or layerwise")
    if a.architecture == "vit5" and a.model_size != "small":
        raise ValueError("ViT-5 preset supports Small only; use --architecture bvit for Base/Large")
    if min(a.depth, a.repeats, a.batch_size, a.max_global_batch_size, a.epochs) < 1:
        raise ValueError("depth, repeats, batch sizes and epochs must be positive")
    if a.image_size < 16 or a.image_size % 16:
        raise ValueError("image-size must be a positive multiple of 16")
    if not 0 <= a.warmup_epochs <= a.epochs:
        raise ValueError("warmup-epochs must be in [0, epochs]")
    if any(not math.isfinite(v) or v < 0 for v in
           (a.lr, a.min_lr, a.warmup_lr, a.weight_decay, a.clip_grad, a.mixup, a.cutmix, a.color_jitter)):
        raise ValueError("optimizer and augmentation values must be finite and non-negative")
    if not a.lr > 0 or not a.opt_eps > 0 or a.min_lr > a.lr or a.warmup_lr > a.lr:
        raise ValueError("invalid peak/min/warmup LR or optimizer epsilon")
    if not all(0 <= b < 1 for b in a.opt_betas):
        raise ValueError("optimizer betas must be in [0,1)")
    if not all(0 <= v < 1 for v in (a.drop_path_rate, a.smoothing, a.ema_decay)):
        raise ValueError("DropPath, smoothing and EMA decay must be in [0,1)")
    if not 0 <= a.reprob <= 1 or not 0 < a.eval_crop_ratio <= 1:
        raise ValueError("invalid erasing probability or evaluation crop ratio")
    if min(a.workers, a.limit_train, a.limit_val, a.save_every) < 0:
        raise ValueError("workers, sample limits and save-every cannot be negative")
    if a.validation_batch_size is not None and a.validation_batch_size < 1:
        raise ValueError("validation batch size must be positive")
    if (a.mixup > 0 or a.cutmix > 0) and a.batch_size % 2:
        raise ValueError("timm Mixup/CutMix requires an even per-GPU batch size")


def recipe_mismatches(a):
    differences = []
    for key, expected in RECIPES[a.recipe].items():
        if key == "max_global_batch_size":
            continue  # Compare actual effective batch instead of the requested cap.
        actual = getattr(a, key)
        if key == "optimizer" and actual == "fusedlamb" and expected == "lamb":
            continue
        if actual != expected:
            differences.append(f"{key}: official={expected!r}, actual={actual!r}")
    expected_batch = RECIPES[a.recipe]["max_global_batch_size"]
    if shared.effective_batch_size(a) != expected_batch:
        differences.append(f"effective_batch_size: recipe={expected_batch}, actual={shared.effective_batch_size(a)}; LR remains absolute")
    if a.recipe == "vit5" and (a.depth != 12 or a.repeats != 1):
        differences.append(f"architecture: official=12 blocks x 1, actual={a.depth} blocks x {a.repeats}")
    if a.recipe == "vit5" and (a.architecture != "vit5" or a.qkv_bias):
        differences.append("architecture differs from official ViT-5 Small preset")
    if a.limit_train or a.limit_val or a.smoke:
        differences.append("dataset: smoke or sample limits enabled")
    return differences


def run_identity(a):
    project = f"vit5-small-d{a.depth}-r{a.repeats}-w384-h6-p16-reg4-img{a.image_size}-rms-qkn-rope-ls1e-4"
    if a.architecture == "bvit":
        width, heads = {"small": (384, 6), "base": (768, 12), "large": (1024, 16)}[a.model_size]
        project = (f"bvit-{a.model_size}-d{a.depth}-r{a.repeats}-w{width}-h{heads}-p16-reg0"
                   f"-img{a.image_size}-rms-apecls-nols-qkvbias{int(a.qkv_bias)}")
    elif a.qkv_bias:
        project += "-qkvbias1"
    if a.itermode != "blockwise":
        project += f"-{a.itermode}"
    if a.midloop:
        project += "-midloop1"
    # Include all restored training settings plus world size in a stable fingerprint.
    payload = {key: getattr(a, key) for key in set(RESTORE_KEYS)}
    if not a.midloop:
        payload.pop("midloop")
    # Keep existing blockwise run identities stable.
    if a.itermode == "blockwise":
        payload.pop("itermode")
    payload["world_size"] = a.world_size
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]
    name = (f"{a.recipe}-ep{a.epochs}-{a.optimizer}-lr{a.lr:g}-wd{a.weight_decay:g}"
            f"-gbs{shared.effective_batch_size(a)}-mb{a.batch_size}-acc{a.grad_accum_steps}"
            f"-wu{a.warmup_epochs}-dp{a.drop_path_rate:g}-mx{a.mixup:g}-cm{a.cutmix:g}"
            f"-sm{a.smoothing:g}-{a.loss}-ema{a.ema_decay:g}-seed{a.seed}-{fingerprint}")
    return dict(project=project, name=name, output_dir=f"outputs/{project}/{name}", fingerprint=fingerprint)


def create_scheduler(a, optimizer):
    duration = a.epochs - a.warmup_epochs if a.warmup_prefix else a.epochs
    return CosineLRScheduler(optimizer, t_initial=max(1, duration), lr_min=a.min_lr,
                            warmup_t=a.warmup_epochs, warmup_lr_init=a.warmup_lr,
                            warmup_prefix=a.warmup_prefix, t_in_epochs=True)


def create_loaders(a):
    if a.three_augment:
        train_transform = new_data_aug_generator(argparse.Namespace(
            input_size=a.image_size, src=False, color_jitter=a.color_jitter))
        if a.reprob:
            from timm.data.random_erasing import RandomErasing
            train_transform.transforms.append(RandomErasing(a.reprob, mode="pixel", device="cpu"))
    else:
        train_transform = create_transform(input_size=a.image_size, is_training=True,
            color_jitter=a.color_jitter, auto_augment=a.aa or None,
            interpolation="bicubic", re_prob=a.reprob, re_mode="pixel")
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


def parameter_groups(model, weight_decay):
    exempt = model.no_weight_decay()
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        (no_decay if param.ndim == 1 or name.endswith(".bias") or name in exempt else decay).append(param)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def create_optimizer(a, model):
    kwargs = dict(lr=a.lr, betas=tuple(a.opt_betas), eps=a.opt_eps, weight_decay=0.0)
    params = parameter_groups(model, a.weight_decay)
    if a.optimizer == "lamb":
        # timm implements Apex's NvLAMB update in portable PyTorch.
        return Lamb(params, max_grad_norm=a.clip_grad or None, **kwargs)
    if a.optimizer == "fusedlamb":
        if a.device.type != "cuda":
            raise ValueError("fusedlamb requires CUDA; use lamb for CPU")
        from apex.optimizers import FusedLAMB
        return FusedLAMB(params, max_grad_norm=a.clip_grad or float("inf"), **kwargs)
    return torch.optim.AdamW(params, **kwargs)


class ClassificationLoss(nn.Module):
    def __init__(self, kind="bce", smoothing=0.0):
        super().__init__()
        self.kind, self.smoothing = kind, smoothing

    def forward(self, logits, target):
        if self.kind == "bce":
            if target.ndim == 1:
                target = nn.functional.one_hot(target, logits.shape[-1])
            # Exact official engine semantics: binary presence, not soft mixup weights.
            return nn.functional.binary_cross_entropy_with_logits(logits, (target > 0).to(logits.dtype))
        if target.ndim == 1:
            return nn.functional.cross_entropy(logits, target, label_smoothing=self.smoothing)
        return -(target * logits.log_softmax(-1)).sum(-1).mean()


def train_one_epoch(a, model, loader, optimizer, criterion, mixup, ema, scaler, updates):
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
                    ema.update(shared._unwrap(model), step=updates)
                optimizer.zero_grad(set_to_none=True)
        total_loss += loss.detach().item() * images.shape[0]
        samples += images.shape[0]
    total_loss, samples = shared._reduce_sums([total_loss, samples], a.device)
    return {"loss": total_loss / samples}, updates


def load_resume(path, a):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("model_family") != FAMILY or ckpt.get("format_version") != 1:
        raise ValueError("Incompatible ViT-5 resume checkpoint")
    if ckpt["world_size"] != a.world_size:
        raise ValueError("Resume world size differs from checkpoint")
    saved = dict(ckpt["arguments"])
    # Existing 400-epoch checkpoints used the ViT-5 optimizer and scheduler.
    saved.setdefault("recipe", "vit5")
    saved.setdefault("warmup_prefix", False)
    saved.setdefault("architecture", "vit5")
    saved.setdefault("model_size", "small")
    saved.setdefault("qkv_bias", False)
    saved.setdefault("itermode", "blockwise")
    saved.setdefault("midloop", 0)
    for key in RESTORE_KEYS:
        if key not in saved:
            raise ValueError(f"Resume checkpoint is missing {key}")
        setattr(a, key, saved[key])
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
    if a.resume and a.smoke:
        raise ValueError("--smoke and --resume are mutually exclusive")
    ckpt = load_resume(a.resume, a) if a.resume else None
    if a.smoke and not ckpt:
        a.epochs, a.warmup_epochs, a.image_size, a.workers = 1, 0, 32, 0
        a.batch_size = 2
        a.validation_batch_size = 2
        a.max_global_batch_size = 2 * a.world_size
        a.limit_train, a.limit_val = 4 * a.world_size, 2 * a.world_size
        a.repeated_aug = False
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
    config = dict(
        model_family=FAMILY, official_commit=OFFICIAL_COMMIT, initialization="random-from-scratch",
        recipe_sources=["https://arxiv.org/pdf/2602.08071#page=15",
                        f"https://github.com/wangf3014/ViT-5/tree/{OFFICIAL_COMMIT}",
                        "paper/bViT/bViT_latex/neurips_2026.tex (Model training)"],
        recipe=a.recipe, recipe_defaults=RECIPES[a.recipe], run_identity=identity,
        recipe_assumptions=((BVIT_ASSUMPTIONS if a.architecture == "vit5" else BVIT_ASSUMPTIONS[:-1])
                            if a.recipe == "bvit" else []),
        architecture_assumptions=(["bViT paper does not specify QKV bias, RMSNorm epsilon or initialization; "
                                  "use configurable QKV bias (default on), eps=1e-6, truncated normal std=0.02."]
                                 if a.architecture == "bvit" else []),
        architecture=dict(depth=a.depth, repeats=a.repeats, itermode=a.itermode, midloop=a.midloop,
                          block_applications=model.block_applications,
                          preset=a.architecture, model_size=a.model_size, qkv_bias=a.qkv_bias,
                          embed_dim=model.embed_dim, heads=model.blocks[0].attn.num_heads,
                          patch_size=16, registers=model.num_registers, weight_tied=True,
                          norm="rmsnorm", mlp_ratio=4, activation="gelu",
                          rope=a.architecture == "vit5", qk_norm=a.architecture == "vit5",
                          layer_scale=a.architecture == "vit5", cls_position=a.architecture == "bvit",
                          drop_path_schedule="constant_official", parameters=sum(p.numel() for p in model.parameters())),
        training=shared._plain_args(a), effective_batch_size=shared.effective_batch_size(a),
        steps_per_epoch=steps_per_epoch, train_size=train_size, val_size=val_size,
        recipe_mismatches=recipe_mismatches(a),
        implementation_notes=[
            "Official ViT-5 Small uses 800 epochs; the default transferred bViT recipe uses 300.",
            "Portable timm NvLAMB replaces Apex fused kernels when optimizer=lamb.",
            f"Cosine LR is evaluated at each epoch start; warmup_prefix={a.warmup_prefix}.",
            "Gradient accumulation steps optimizer/EMA only at update boundaries.",
            "Distributed validation uses disjoint samples and unwrapped models.",
        ],
    )
    optimizer = create_optimizer(a, model)
    scheduler = create_scheduler(a, optimizer)
    if ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
    if a.distributed:
        model = DDP(model, device_ids=[a.device.index] if a.device.type == "cuda" else None)
    ema = ModelEmaV3(shared._unwrap(model), decay=a.ema_decay, use_warmup=False,
                    foreach=a.device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if a.amp and a.amp_dtype == "float16" else None
    start, updates, best_raw, best_ema = 0, 0, -1., -1.
    best_raw_epoch = best_ema_epoch = None
    if ckpt:
        ema.module.load_state_dict(ckpt["model_ema"], strict=True)
        if scaler is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start, updates = ckpt["epoch"] + 1, ckpt["num_updates"]
        best_raw, best_ema = ckpt["best_raw_acc1"], ckpt["best_ema_acc1"]
        best_raw_epoch, best_ema_epoch = ckpt.get("best_raw_epoch"), ckpt.get("best_ema_epoch")
    mixup = Mixup(mixup_alpha=a.mixup, cutmix_alpha=a.cutmix, label_smoothing=a.smoothing,
                  num_classes=classes) if a.mixup or a.cutmix else None
    criterion = ClassificationLoss(a.loss, a.smoothing)
    wandb_run = shared.init_wandb(a, config, ckpt)
    metrics_path = output / "metrics.jsonl"
    if is_primary(a):
        output.mkdir(parents=True, exist_ok=True)
        shared.atomic_json_save(config, output / "config.json")
        shared.prepare_metrics_file(metrics_path, start, bool(ckpt))
        for item in config["recipe_mismatches"]:
            LOG.warning("Recipe override: %s", item)
        for item in config["recipe_assumptions"]:
            LOG.info("Recipe assumption: %s", item)
        for item in config["architecture_assumptions"]:
            LOG.info("Architecture assumption: %s", item)
        LOG.info("%s; parameters=%d, expanded blocks=%d, accumulation=%d", run_name,
                 config["architecture"]["parameters"], config["architecture"]["block_applications"], a.grad_accum_steps)
    if ckpt:
        shared.restore_rng_state(a, ckpt)
    for epoch in range(start, a.epochs):
        started = time.time()
        sampler.set_epoch(epoch)
        scheduler.step(epoch)
        train_metrics, updates = train_one_epoch(a, model, train, optimizer, criterion, mixup, ema, scaler, updates)
        # Unequal validation shard lengths must not trigger DDP forward collectives.
        raw_metrics = shared.evaluate(a, shared._unwrap(model), val)
        ema_metrics = shared.evaluate(a, ema.module, val)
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
        if is_primary(a):
            shared.append_metric(metrics_path, record)
            if wandb_run:
                wandb_run.log(record, step=epoch + 1)
                if hasattr(wandb_run, "summary"):
                    wandb_run.summary.update(dict(best_raw_acc1=best_raw, best_ema_acc1=best_ema,
                                                  best_raw_epoch=best_raw_epoch, best_ema_epoch=best_ema_epoch))
        rng = shared.collect_rng_states(a)
        if is_primary(a):
            state = dict(format_version=1, model_family=FAMILY, epoch=epoch, num_updates=updates,
                         world_size=a.world_size, arguments=shared._plain_args(a), config=config,
                         model=shared._unwrap(model).state_dict(), model_ema=ema.module.state_dict(),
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
            shared.atomic_json_save(dict(
                raw=dict(acc1=best_raw, epoch=best_raw_epoch, checkpoint="checkpoint_best_raw.pt", weights_key="model"),
                ema=dict(acc1=best_ema, epoch=best_ema_epoch, checkpoint="checkpoint_best_ema.pt", weights_key="model_ema"),
            ), output / "best_metrics.json")
            LOG.info("epoch=%d/%d loss=%.4f raw=%.3f ema=%.3f best_raw=%.3f best_ema=%.3f sec=%.1f",
                     epoch+1, a.epochs, train_metrics["loss"], raw_metrics["acc1"], ema_metrics["acc1"],
                     best_raw, best_ema, record["epoch_sec"])
        if stop_requested(a):
            break
    if wandb_run:
        wandb_run.finish()


def main(argv=None):
    try:
        args = parse_args(argv)
        if args.print_config:
            args.world_size = int(os.environ.get("WORLD_SIZE", "1"))
            if args.resume:
                load_resume(args.resume, args)
            validate_args(args)
            shared.resolve_grad_accum_steps(args)
            identity = run_identity(args)
            print(json.dumps(dict(arguments=vars(args), identity=identity), indent=2))
            return
        run(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
