"""Evaluate a classified Loop ViT checkpoint at repeats 1 through twice training T."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import time
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler, Subset
from torchvision import transforms
from timm.utils import init_distributed_device

from imagenet_data import NumericImageFolder
from recurrent_vit5 import MODEL_SIZES, VIT5_MODEL_SIZES, RecurrentViT5Small


LOG = logging.getLogger("recurrent_vit_loop_eval")
MODEL_FAMILIES = ("recurrent_vit5_small_scratch", "recurrent_vit5_small_finetune")
RESULT_JSON = "loop_sweep.json"
RESULT_CSV = "loop_sweep.csv"
RESULT_PNG = "loop_sweep.png"
RESULT_FIELDS = (
    "repeats", "block_applications", "val_acc1", "val_acc5", "val_loss",
    "samples", "elapsed_sec",
)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_MISSING = object()


@dataclass(frozen=True)
class CheckpointSpec:
    model_family: str
    architecture: str
    model_size: str
    depth: int
    training_repeats: int
    itermode: str
    midloop: int
    image_size: int
    num_classes: int
    qkv_bias: bool
    drop_path_rate: float
    dropout: float
    attention_backend: str
    eval_crop_ratio: float
    data_root: str | None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--weights", choices=("raw", "ema"), default="raw",
                        help="explicit weight selection; raw always uses model")
    parser.add_argument("--data-root", help="defaults to the checkpoint's ImageNet root")
    parser.add_argument("--output-dir", help="defaults to CHECKPOINT_DIR/loop_sweep_raw (or ema)")
    parser.add_argument("--batch-size", type=int, default=128, help="per-rank validation batch")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit-val", type=int, default=0, help="test-only limit; 0 uses all val samples")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dist-backend", default=None)
    parser.add_argument("--dist-url", default="env://")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp-dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--overwrite", action="store_true", help="restart this output's sweep")
    return parser.parse_args(argv)


def _mapping(value, name):
    if not isinstance(value, Mapping):
        raise ValueError(f"Checkpoint {name} must be a mapping")
    return value


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def selected_weights(checkpoint, weights="raw"):
    if weights not in ("raw", "ema"):
        raise ValueError("weights must be raw or ema")
    key = "model" if weights == "raw" else "model_ema"
    state = _mapping(checkpoint.get(key), f"{key} weights ({weights})")
    if not state:
        raise ValueError(f"Checkpoint has no {weights} weights at {key}")
    return state


def load_checkpoint(path, weights="raw"):
    checkpoint = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=False)
    _mapping(checkpoint, "root")
    if checkpoint.get("format_version") != 1:
        raise ValueError("Expected Loop ViT checkpoint format_version=1")
    if checkpoint.get("model_family") not in MODEL_FAMILIES:
        raise ValueError(
            f"Unsupported model_family={checkpoint.get('model_family')!r}; expected "
            f"{MODEL_FAMILIES}. DINO backbones require a separate classification probe."
        )
    selected_weights(checkpoint, weights)
    return checkpoint


def checkpoint_spec(checkpoint, weights="raw"):
    family = checkpoint.get("model_family")
    if family not in MODEL_FAMILIES or checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported Loop ViT model_family or format_version")
    config = _mapping(checkpoint.get("config"), "config")
    architecture = _mapping(config.get("architecture"), "config.architecture")
    training = _mapping(config.get("training", {}), "config.training")
    arguments = _mapping(checkpoint.get("arguments", {}), "arguments")
    if config.get("model_family", family) != family:
        raise ValueError("Checkpoint model_family conflicts with config")

    def resolve(name, default=_MISSING, arch_key=None):
        entries = []
        for source, key in ((arguments, name), (training, name),
                            (architecture, arch_key or name)):
            if key in source:
                entries.append(source[key])
        if entries and any(value != entries[0] for value in entries[1:]):
            raise ValueError(f"Checkpoint metadata conflicts for {name}: {entries}")
        if entries:
            return entries[0]
        if default is _MISSING:
            raise ValueError(f"Checkpoint metadata is missing {name}")
        return default

    preset = resolve("architecture", "vit5", arch_key="preset")
    size = resolve("model_size", "small")
    sizes = VIT5_MODEL_SIZES if preset == "vit5" else MODEL_SIZES
    if preset not in ("vit5", "bvit") or size not in sizes:
        raise ValueError(f"Unsupported architecture/model_size: {preset}/{size}")
    depth = _integer(resolve("depth"), "depth")
    repeats = _integer(resolve("repeats"), "repeats")
    image_size = _integer(resolve("image_size"), "image_size")
    midloop = _integer(resolve("midloop", 0), "midloop")
    itermode = resolve("itermode", "blockwise")
    if depth < 1 or repeats < 1:
        raise ValueError("depth and repeats must be positive")
    if midloop not in (0, 1) or itermode not in ("blockwise", "layerwise"):
        raise ValueError("Invalid midloop or itermode")
    if midloop and depth <= 2:
        raise ValueError("midloop=1 requires depth >= 3: there are no middle blocks to sweep")
    if image_size < 16 or image_size % 16:
        raise ValueError("image_size must be a positive multiple of 16")
    if family == MODEL_FAMILIES[1] and (preset, size, depth) != ("vit5", "small", 12):
        raise ValueError("Fine-tune checkpoints require ViT-5 Small with depth=12")

    qkv_bias = resolve("qkv_bias", preset == "bvit")
    if qkv_bias is None:
        qkv_bias = preset == "bvit"
    if not isinstance(qkv_bias, bool):
        raise ValueError("qkv_bias must be a boolean")
    drop_path_rate = float(resolve("drop_path_rate", 0.05))
    dropout = float(resolve("dropout", 0.0))
    crop_ratio = float(resolve("eval_crop_ratio", 1.0))
    if not 0 <= drop_path_rate < 1 or not 0 <= dropout < 1:
        raise ValueError("drop_path_rate and dropout must be in [0, 1)")
    if not 0 < crop_ratio <= 1:
        raise ValueError("eval_crop_ratio must be in (0, 1]")
    backend = resolve("attention_backend", "sdpa")
    if backend not in ("sdpa", "eager"):
        raise ValueError("attention_backend must be sdpa or eager")
    data_root = resolve("data_root", None)
    if data_root is not None and not isinstance(data_root, str):
        raise ValueError("data_root must be a string")

    state = selected_weights(checkpoint, weights)
    head = state.get("head.weight")
    if not isinstance(head, torch.Tensor) or head.ndim != 2 or head.shape[0] < 1:
        raise ValueError("Checkpoint requires a classification head.weight")
    classes = int(head.shape[0])
    width, heads = sizes[size]
    expected = dict(embed_dim=width, heads=heads, patch_size=16,
                    registers=4 if preset == "vit5" else 0, weight_tied=True,
                    norm="rmsnorm", mlp_ratio=4, activation="gelu",
                    rope=preset == "vit5", qk_norm=preset == "vit5",
                    layer_scale=preset == "vit5", cls_position=preset == "bvit",
                    drop_path_schedule="constant_official",
                    block_applications=effective_depth(depth, repeats, midloop))
    for name, value in expected.items():
        if name in architecture and architecture[name] != value:
            raise ValueError(f"Checkpoint architecture.{name} must be {value!r}")
    if head.shape[1] != width:
        raise ValueError("Checkpoint head width does not match its model_size")
    for source in (arguments, training, architecture, config.get("dataset", {})):
        source = _mapping(source, "class count metadata")
        if "num_classes" in source and source["num_classes"] != classes:
            raise ValueError("Checkpoint num_classes conflicts with classification head")
    return CheckpointSpec(family, preset, size, depth, repeats, itermode, midloop,
                          image_size, classes, qkv_bias, drop_path_rate, dropout,
                          backend, crop_ratio, data_root)


def effective_depth(depth, repeats, midloop):
    return min(depth, 2) + max(depth - 2, 0) * repeats if midloop else depth * repeats


def sweep_repeat_counts(training_repeats):
    if _integer(training_repeats, "training_repeats") < 1:
        raise ValueError("training_repeats must be positive")
    return list(range(1, 2 * training_repeats + 1))


def build_sweep_model(spec, weights):
    model = RecurrentViT5Small(
        depth=spec.depth, repeats=spec.training_repeats, image_size=spec.image_size,
        num_classes=spec.num_classes, drop_path_rate=spec.drop_path_rate,
        attention_backend=spec.attention_backend, grad_checkpointing=False,
        architecture=spec.architecture, model_size=spec.model_size,
        qkv_bias=spec.qkv_bias, itermode=spec.itermode, midloop=spec.midloop,
    )
    model.dropout_rate = spec.dropout
    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"Checkpoint weights do not match the saved architecture: {exc}") from exc
    return model.eval()


def set_eval_repeats(model, spec, repeats):
    if _integer(repeats, "repeats") not in range(1, 2 * spec.training_repeats + 1):
        raise ValueError(f"repeats must be in [1, {2 * spec.training_repeats}]")
    model.repeats = repeats
    model.block_applications = effective_depth(spec.depth, repeats, spec.midloop)


class DistributedEvalSampler(Sampler):
    """Disjoint validation shards, including empty shards when ranks > samples."""

    def __init__(self, dataset, rank, world_size):
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid rank/world_size")
        self.dataset, self.rank, self.world_size = dataset, rank, world_size

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self):
        return len(range(self.rank, len(self.dataset), self.world_size))


def create_validation_loader(args, spec):
    root_value = args.data_root or spec.data_root
    if not root_value:
        raise ValueError("--data-root is required because the checkpoint has no data_root")
    root = Path(root_value).expanduser().resolve()
    transform = transforms.Compose([
        transforms.Resize(int(spec.image_size / spec.eval_crop_ratio),
                          interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(spec.image_size), transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    full = NumericImageFolder(root / "val", transform=transform)
    if max(full.class_to_idx.values()) + 1 != spec.num_classes:
        raise ValueError("Validation class count does not match checkpoint head")
    size = min(args.limit_val, len(full)) if args.limit_val else len(full)
    if not size:
        raise ValueError("Validation dataset is empty")
    dataset = Subset(full, range(size)) if size < len(full) else full
    sampler = DistributedEvalSampler(dataset, args.rank, args.world_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler,
                        num_workers=args.workers, drop_last=False,
                        pin_memory=args.device.type == "cuda",
                        persistent_workers=args.workers > 0)
    digest = hashlib.sha256()
    for filename, label in full.samples[:size]:
        digest.update(f"{Path(filename).relative_to(root)}\0{label}\n".encode())
    dataset_metadata = dict(data_root=str(root), val_size=size,
                            image_size=spec.image_size, eval_crop_ratio=spec.eval_crop_ratio,
                            class_to_idx=full.class_to_idx, samples_sha256=digest.hexdigest())
    return loader, dataset_metadata


def _all_rank_call(function):
    """Propagate local setup/data failures before entering the next collective."""
    result, error = None, None
    try:
        result = function()
    except Exception as exc:
        if not dist.is_initialized():
            raise
        error = f"{type(exc).__name__}: {exc}"
    if dist.is_initialized():
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
        failures = [f"rank {rank}: {value}" for rank, value in enumerate(errors) if value]
        if failures:
            raise RuntimeError("Loop sweep failed: " + "; ".join(failures))
    return result


def _primary_call(args, function):
    """Broadcast rank-zero results or errors so file failures cannot strand peers."""
    payload = [None, None]
    if args.rank == 0:
        try:
            payload[0] = function()
        except Exception as exc:
            if not dist.is_initialized():
                raise
            payload[1] = f"{type(exc).__name__}: {exc}"
    if dist.is_initialized():
        dist.broadcast_object_list(payload, src=0)
    if payload[1]:
        raise RuntimeError("Rank 0 sweep output failed: " + payload[1])
    return payload[0]


@torch.inference_mode()
def evaluate_model(args, model, loader):
    model.eval()
    if args.device.type == "cuda":
        torch.cuda.synchronize(args.device)
    started = time.monotonic()

    def local_totals():
        totals = torch.zeros(4, device=args.device, dtype=torch.float64)
        for images, targets in loader:
            images = images.to(args.device, non_blocking=True)
            targets = targets.to(args.device, non_blocking=True)
            amp = (torch.autocast("cuda", dtype=getattr(torch, args.amp_dtype))
                   if args.amp else nullcontext())
            with amp:
                logits = model(images)
                loss = torch.nn.functional.cross_entropy(logits, targets, reduction="sum")
            totals[0] += loss.double()
            totals[1] += logits.argmax(1).eq(targets).sum()
            totals[2] += logits.topk(min(5, logits.shape[1]), dim=1).indices.eq(
                targets[:, None]).any(1).sum()
            totals[3] += targets.numel()
        return totals

    totals = _all_rank_call(local_totals)
    if dist.is_initialized():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    loss, correct1, correct5, samples = totals.tolist()
    if samples != len(loader.dataset):
        raise RuntimeError(f"Global samples={samples:g}, expected {len(loader.dataset)}")
    if samples <= 0 or not math.isfinite(loss):
        raise ValueError("Validation returned empty or non-finite metrics")
    elapsed = torch.tensor(time.monotonic() - started, device=args.device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    return dict(val_loss=loss / samples, val_acc1=100 * correct1 / samples,
                val_acc5=100 * correct5 / samples, samples=int(samples),
                elapsed_sec=elapsed.item())


def result_metadata(path, checkpoint, spec, dataset, args):
    stat = path.stat()
    architecture = asdict(spec)
    architecture.pop("data_root")
    return dict(
        format_version=1, model_family=spec.model_family,
        checkpoint=dict(path=str(path), size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                        epoch=checkpoint.get("epoch"), num_updates=checkpoint.get("num_updates"),
                        weight_key="model" if args.weights == "raw" else "model_ema"),
        architecture=architecture,
        sweep=dict(training_repeats=spec.training_repeats, minimum_repeats=1,
                   maximum_repeats=2 * spec.training_repeats,
                   repeat_counts=sweep_repeat_counts(spec.training_repeats)),
        dataset=dataset,
        evaluation=dict(weights=args.weights, loss="cross_entropy", amp=args.amp,
                        amp_dtype=args.amp_dtype if args.amp else None, device=args.device.type),
    )


def _atomic_write(path, writer):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer(handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def save_plot(records, training_repeats, path, weights="raw"):
    cache = path.parent / ".matplotlib"
    cache.mkdir(exist_ok=True)
    font_cache = path.parent / ".cache"
    font_cache.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    os.environ.setdefault("XDG_CACHE_HOME", str(font_cache))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    xs = [row["repeats"] for row in records]
    ys = [row["val_acc1"] for row in records]
    best = max(range(len(records)), key=ys.__getitem__)
    figure, axis = plt.subplots(figsize=(9, 5.5))
    try:
        axis.plot(xs, ys, marker="o", label=f"{weights.upper()} Val Top-1")
        axis.axvline(training_repeats, linestyle="--", color="#f59e0b",
                     label=f"Training repeats (T={training_repeats})")
        axis.scatter([xs[best]], [ys[best]], color="#dc2626", zorder=3,
                     label=f"Best {ys[best]:.3f}% at {xs[best]}")
        axis.annotate(f"{ys[best]:.3f}%", (xs[best], ys[best]),
                      xytext=(7, 7), textcoords="offset points")
        axis.set(title=f"Loop ViT Sweep ({weights.upper()} Weights)",
                 xlabel="Loop repeats", ylabel="Validation Top-1 accuracy (%)")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(True, alpha=0.25)
        axis.legend()
        figure.tight_layout()
        temporary = path.with_name(path.name + ".tmp")
        figure.savefig(temporary, format="png", dpi=160)
        os.replace(temporary, path)
    finally:
        plt.close(figure)


def save_artifacts(metadata, records, output):
    records = sorted(records, key=lambda row: row["repeats"])
    _atomic_write(output / RESULT_JSON, lambda handle: json.dump(
        {**metadata, "results": records}, handle, indent=2, sort_keys=True, allow_nan=False))

    def write_csv(handle):
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(records)

    _atomic_write(output / RESULT_CSV, write_csv)
    if records:
        save_plot(records, metadata["sweep"]["training_repeats"], output / RESULT_PNG,
                  metadata["evaluation"]["weights"])


def load_existing_results(output, metadata, overwrite=False):
    paths = [output / name for name in (RESULT_JSON, RESULT_CSV, RESULT_PNG)]
    if overwrite:
        for path in paths:
            path.unlink(missing_ok=True)
        return []
    if not paths[0].exists():
        if any(path.exists() for path in paths[1:]):
            raise ValueError("Sweep artifacts exist without JSON; use --overwrite")
        return []
    with paths[0].open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Existing sweep JSON must be an object")
    records = payload.pop("results", None)
    if payload != metadata:
        raise ValueError("Existing sweep metadata does not match; use --overwrite or another output")
    if not isinstance(records, list):
        raise ValueError("Existing sweep results must be a list")
    seen = set()
    arch = metadata["architecture"]
    for row in records:
        if not isinstance(row, dict) or set(row) != set(RESULT_FIELDS):
            raise ValueError("Malformed sweep result record")
        repeats = _integer(row["repeats"], "result repeats")
        if repeats not in metadata["sweep"]["repeat_counts"] or repeats in seen:
            raise ValueError("Invalid or duplicate result repeats")
        seen.add(repeats)
        if row["block_applications"] != effective_depth(arch["depth"], repeats, arch["midloop"]):
            raise ValueError("Result block_applications does not match sweep")
        if row["samples"] != metadata["dataset"]["val_size"]:
            raise ValueError("Result sample count does not match validation dataset")
        if any(not isinstance(row[key], (int, float)) or not math.isfinite(row[key])
               for key in RESULT_FIELDS):
            raise ValueError("Sweep result metrics must be finite numbers")
        if not 0 <= row["val_acc1"] <= row["val_acc5"] <= 100:
            raise ValueError("Invalid result accuracy")
        if row["val_loss"] < 0 or row["elapsed_sec"] < 0:
            raise ValueError("Invalid result loss or elapsed time")
    return sorted(records, key=lambda row: row["repeats"])


def run(args):
    if args.batch_size < 1 or args.workers < 0 or args.limit_val < 0:
        raise ValueError("batch-size must be positive; workers/limit-val must be non-negative")
    args.device = init_distributed_device(args)
    if args.device.type != "cuda" and args.amp:
        if args.rank == 0:
            LOG.warning("Disabling AMP on %s", args.device)
        args.amp = False
    path = Path(args.checkpoint).expanduser().resolve()
    checkpoint = _all_rank_call(lambda: load_checkpoint(path, args.weights))
    spec = _all_rank_call(lambda: checkpoint_spec(checkpoint, args.weights))
    # Strict loading also validates completed sweeps, before opening the dataset/output.
    model = _all_rank_call(lambda: build_sweep_model(
        spec, selected_weights(checkpoint, args.weights)).to(args.device))
    loader, dataset = _all_rank_call(lambda: create_validation_loader(args, spec))
    metadata = _all_rank_call(lambda: result_metadata(path, checkpoint, spec, dataset, args))
    del checkpoint
    output = (Path(args.output_dir).expanduser().resolve() if args.output_dir
              else path.parent / f"loop_sweep_{args.weights}")

    def prepare_output():
        output.mkdir(parents=True, exist_ok=True)
        return load_existing_results(output, metadata, args.overwrite)

    records = _primary_call(args, prepare_output)
    completed = {row["repeats"] for row in records}
    pending = [k for k in sweep_repeat_counts(spec.training_repeats) if k not in completed]
    if pending:
        _primary_call(args, lambda: save_artifacts(metadata, records, output))
    for repeats in pending:
        set_eval_repeats(model, spec, repeats)
        metrics = evaluate_model(args, model, loader)
        records.append(dict(repeats=repeats, block_applications=model.block_applications, **metrics))
        _primary_call(args, lambda: save_artifacts(metadata, records, output))
        if args.rank == 0:
            LOG.info("repeats=%d blocks=%d Top-1=%.3f Top-5=%.3f loss=%.4f samples=%d sec=%.1f",
                     repeats, model.block_applications, metrics["val_acc1"], metrics["val_acc5"],
                     metrics["val_loss"], metrics["samples"], metrics["elapsed_sec"])
    if not pending:
        # Repair missing/stale derived files from the authoritative JSON on resume.
        _primary_call(args, lambda: save_artifacts(metadata, records, output))
    if args.rank == 0:
        best = max(records, key=lambda row: row["val_acc1"])
        LOG.info("Sweep complete: best Top-1=%.3f%% at repeats=%d; output=%s",
                 best["val_acc1"], best["repeats"], output)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args(argv)
    try:
        run(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
