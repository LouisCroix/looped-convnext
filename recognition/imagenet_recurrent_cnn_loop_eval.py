"""Sweep stage 3 or all stages of an official recurrent ConvNeXt checkpoint.

The checkpoint's raw ``model`` weights and every architectural setting except
the selected stage repeat counts are held fixed. Validation is run for repeat
counts 1 through twice the value used during training. In all-stage mode every
active stage uses the same repeat count at each point.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader, Sampler, Subset

from timm.data import create_transform
from timm.utils import init_distributed_device

from imagenet_data import NumericImageFolder
from recurrent_cnn import (
    CONV_MODEL_STAGE_WIDTHS,
    RecurrentCNN,
    RepeatedStage,
    stage_execution_groups,
    validate_convnext_version,
    validate_conv_model,
    validate_stage_arrays,
)
from speedups import (
    add_speed_arguments,
    compile_or_fall_back,
    compiled_graphs,
    enable_fast_grn,
    resolve_speed_arguments,
    speed_settings,
)


LOG = logging.getLogger("recurrent_convnext_loop_eval")
CHECKPOINT_FORMAT_VERSION = 1
MODEL_FAMILY = "recurrent_cnn_official"
RESULT_FORMAT_VERSION = 1
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VALIDATION_CROP_PCT = 0.875
RESULT_JSON = "stage3_loop_sweep.json"
RESULT_CSV = "stage3_loop_sweep.csv"
RESULT_PNG = "stage3_loop_sweep.png"
ALL_RESULT_JSON = "all_stages_loop_sweep.json"
ALL_RESULT_CSV = "all_stages_loop_sweep.csv"
ALL_RESULT_PNG = "all_stages_loop_sweep.png"


@dataclass(frozen=True)
class LoopSpec:
    stage_depths: tuple[int, int, int, int]
    training_stage_repeats: tuple[int, int, int, int]

    @property
    def training_stage3_repeats(self) -> int:
        return self.training_stage_repeats[2]

    @property
    def maximum_stage3_repeats(self) -> int:
        return 2 * self.training_stage3_repeats

    @property
    def maximum_stage_repeats(self) -> tuple[int, int, int, int]:
        repeats = list(self.training_stage_repeats)
        repeats[2] = self.maximum_stage3_repeats
        return tuple(repeats)  # type: ignore[return-value]


@dataclass(frozen=True)
class CheckpointSpec(LoopSpec):
    convnext_version: int
    conv_model: str
    stage_widths: tuple[int, int, int, int]
    drop_path_rate: float
    num_classes: int
    image_size: int
    data_root: Optional[str]
    midloop: int = 0


class DistributedEvalSampler(Sampler[int]):
    """Shard validation samples across ranks without padding or duplication."""

    def __init__(self, dataset, rank: int, world_size: int):
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError(f"Invalid distributed sampler rank/world_size={rank}/{world_size}")
        self.dataset = dataset
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self):
        return max(
            0,
            (len(self.dataset) - self.rank + self.world_size - 1) // self.world_size,
        )


def parse_args(argv: Optional[list[str]] = None):
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate raw checkpoint accuracy while sweeping ConvNeXt stage-3 or all-stage "
            "repeats from 1 to twice the training value"
        )
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--sweep-mode", choices=("stage3", "all"), default="stage3",
        help="stage3: vary only stage 3; all: vary all active stages together",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="ImageNet root containing val/; defaults to the checkpoint setting",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="defaults to CHECKPOINT_DIR/{stage3|all_stages}_loop_sweep_raw",
    )
    parser.add_argument("--batch-size", type=int, default=256, help="per-rank validation batch")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--limit-val",
        type=int,
        default=0,
        help="limit validation samples for tests; zero evaluates the complete set",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dist-backend", default=None)
    parser.add_argument("--dist-url", default="env://")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp-dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace this sweep's existing JSON, CSV, and PNG instead of resuming",
    )
    add_speed_arguments(parser)
    return parser.parse_args(argv)


def _required_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Checkpoint {name} must be a mapping")
    return value


def load_official_checkpoint(path: str | Path) -> dict[str, Any]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint {checkpoint_path} is not a dictionary")
    if checkpoint.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Checkpoint {checkpoint_path} has incompatible format_version="
            f"{checkpoint.get('format_version')!r}; expected {CHECKPOINT_FORMAT_VERSION}"
        )
    if checkpoint.get("model_family") != MODEL_FAMILY:
        raise ValueError(
            f"Checkpoint {checkpoint_path} has model_family="
            f"{checkpoint.get('model_family')!r}; expected {MODEL_FAMILY!r}"
        )
    weights = checkpoint.get("model")
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError("Checkpoint has no valid raw model state dictionary")
    return checkpoint


def checkpoint_spec(checkpoint: Mapping[str, Any], sweep_mode="stage3") -> CheckpointSpec:
    """Parse common metadata; None omits checks specific to a repeat sweep."""
    if sweep_mode not in (None, "stage3", "all"):
        raise ValueError("sweep_mode must be None, stage3 or all")
    config = _required_mapping(checkpoint.get("config"), "config")
    architecture = _required_mapping(config.get("architecture"), "config.architecture")
    training = _required_mapping(config.get("training"), "config.training")
    dataset = _required_mapping(config.get("dataset"), "config.dataset")

    missing = [
        key
        for key in ("arr1", "arr2", "convnext_version")
        if key not in architecture
    ]
    if missing:
        raise ValueError(
            "Checkpoint architecture metadata is missing: " + ", ".join(missing)
        )
    depths, repeats = validate_stage_arrays(
        architecture["arr1"], architecture["arr2"]
    )
    if sweep_mode == "stage3" and (depths[2] == 0 or repeats[2] == 0):
        raise ValueError(
            "Stage 3 must be enabled in the checkpoint to run a stage-3 loop sweep"
        )
    convnext_version = validate_convnext_version(architecture["convnext_version"])
    conv_model = validate_conv_model(
        architecture.get("conv_model", "t"), convnext_version
    )
    expected_widths = CONV_MODEL_STAGE_WIDTHS[conv_model]
    try:
        stage_widths = tuple(
            int(width)
            for width in architecture.get("stage_widths", expected_widths)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Checkpoint stage_widths must contain four integers") from exc
    if stage_widths != expected_widths:
        raise ValueError(
            f"Checkpoint stage_widths={stage_widths} do not match "
            f"CONV_MODEL={conv_model}: expected {expected_widths}"
        )
    expected_last_width = expected_widths[sum(depth > 0 for depth in depths) - 1]
    try:
        last_width = int(architecture.get("last_width", expected_last_width))
    except (TypeError, ValueError) as exc:
        raise ValueError("Checkpoint last_width must be an integer") from exc
    if last_width != expected_last_width:
        raise ValueError("Checkpoint last_width does not match its active stages")

    weights = _required_mapping(checkpoint.get("model"), "raw model state dictionary")
    head_weight = weights.get("head.weight")
    inferred_classes = (
        int(head_weight.shape[0])
        if isinstance(head_weight, torch.Tensor) and head_weight.ndim == 2
        else None
    )
    configured_classes = dataset.get("num_classes", inferred_classes)
    if configured_classes is None:
        raise ValueError("Cannot determine the checkpoint class count")
    num_classes = int(configured_classes)
    if num_classes < 1:
        raise ValueError(f"Checkpoint num_classes must be positive, got {num_classes}")
    if inferred_classes is not None and inferred_classes != num_classes:
        raise ValueError(
            "Checkpoint dataset.num_classes does not match model head: "
            f"{num_classes} != {inferred_classes}"
        )

    image_size = int(training.get("image_size", 224))
    if image_size < 1:
        raise ValueError(f"Checkpoint image_size must be positive, got {image_size}")
    data_root = training.get("data_root")
    if data_root is not None and not isinstance(data_root, str):
        raise ValueError("Checkpoint training.data_root must be a string")

    arguments = _required_mapping(checkpoint.get("arguments", {}), "arguments")
    midloops = [source["midloop"] for source in (architecture, training, arguments)
                if "midloop" in source]
    if any(value not in (0, 1) for value in midloops) or len(set(midloops)) > 1:
        raise ValueError("Checkpoint midloop must be 0 or 1 and consistent across metadata")
    midloop = midloops[0] if midloops else 0
    if sweep_mode is not None and midloop and not any(
        depth > 2 for index, depth in enumerate(depths)
        if sweep_mode == "all" or index == 2
    ):
        raise ValueError("Selected stages have no middle blocks to sweep with midloop=1")
    if sweep_mode == "all" and len({r for d, r in zip(depths, repeats) if d}) != 1:
        raise ValueError("All-stage sweep requires equal training repeats in all active stages")

    return CheckpointSpec(
        stage_depths=depths,
        training_stage_repeats=repeats,
        convnext_version=convnext_version,
        conv_model=conv_model,
        stage_widths=stage_widths,
        drop_path_rate=float(architecture.get("drop_path_rate", 0.0)),
        num_classes=num_classes,
        image_size=image_size,
        data_root=data_root,
        midloop=midloop,
    )


def sweep_repeat_counts(training_repeats: int) -> list[int]:
    if training_repeats < 1:
        raise ValueError("The training repeat count must be positive")
    return list(range(1, 2 * training_repeats + 1))


def repeated_stages(model: RecurrentCNN) -> list[RepeatedStage]:
    return [module for module in model.features if isinstance(module, RepeatedStage)]


def training_sweep_repeats(spec: LoopSpec, sweep_mode="stage3") -> int:
    if sweep_mode == "stage3":
        return spec.training_stage3_repeats
    if sweep_mode != "all":
        raise ValueError("sweep_mode must be stage3 or all")
    active = {r for d, r in zip(spec.stage_depths, spec.training_stage_repeats) if d}
    if len(active) != 1:
        raise ValueError("All-stage sweep requires equal training repeats in all active stages")
    return active.pop()


def sweep_stage_repeats(spec: LoopSpec, repeats: int, sweep_mode="stage3"):
    maximum = 2 * training_sweep_repeats(spec, sweep_mode)
    if isinstance(repeats, bool) or not isinstance(repeats, int) or not 1 <= repeats <= maximum:
        raise ValueError(f"Sweep repeats must be in [1, {maximum}], got {repeats}")
    return tuple(
        repeats if depth and (sweep_mode == "all" or index == 2) else original
        for index, (depth, original) in enumerate(zip(spec.stage_depths, spec.training_stage_repeats))
    )


def _set_stage_repeats(stage: RepeatedStage, repeats: int) -> None:
    maximum = getattr(stage, "_loop_eval_max_repeats", stage.repeats)
    if isinstance(repeats, bool) or not isinstance(repeats, int) or not 1 <= repeats <= maximum:
        raise ValueError(f"Stage repeats must be in [1, {maximum}], got {repeats}")
    stage._loop_eval_max_repeats = maximum
    # RepeatedStage.forward uses cached execution_groups, not just stage.repeats.
    groups = stage_execution_groups(len(stage.stage), repeats, stage.midloop)
    stage.repeats = repeats
    stage.execution_groups = groups


def _update_loop_counters(model):
    stages = repeated_stages(model)
    model.stage_repeats = tuple(stage.repeats for stage in stages) + (0,) * (4 - len(stages))
    model.block_applications = sum(sum(map(len, stage.execution_groups)) for stage in stages)


def set_stage3_repeats(model: RecurrentCNN, repeats: int) -> None:
    stages = repeated_stages(model)
    if len(stages) < 3:
        raise ValueError("Model does not contain an active stage 3")
    _set_stage_repeats(stages[2], repeats)
    _update_loop_counters(model)


def set_sweep_repeats(model: RecurrentCNN, spec: LoopSpec, repeats: int,
                      sweep_mode="stage3") -> None:
    expected = sweep_stage_repeats(spec, repeats, sweep_mode)
    for stage, count in zip(repeated_stages(model), expected):
        _set_stage_repeats(stage, count)
    _update_loop_counters(model)
    if model.stage_repeats != expected:
        raise RuntimeError(f"Stage repeats {model.stage_repeats} do not match {expected}")


def current_stage_repeats(model: RecurrentCNN) -> tuple[int, ...]:
    return tuple(stage.repeats for stage in repeated_stages(model))


def build_sweep_model(spec: CheckpointSpec, weights: Mapping[str, Any],
                      sweep_mode="stage3") -> RecurrentCNN:
    model = RecurrentCNN(
        spec.stage_depths,
        sweep_stage_repeats(spec, 2 * training_sweep_repeats(spec, sweep_mode), sweep_mode),
        num_classes=spec.num_classes,
        convnext_version=spec.convnext_version,
        drop_path_rate=spec.drop_path_rate,
        conv_model=spec.conv_model,
        midloop=spec.midloop,
    )
    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"Raw checkpoint weights do not match the saved architecture: {exc}") from exc
    return model


def create_validation_loader(args, spec: CheckpointSpec):
    data_root_value = args.data_root or spec.data_root
    if not data_root_value:
        raise ValueError("--data-root is required because the checkpoint has no data_root")
    data_root = Path(data_root_value).expanduser().resolve()
    val_dir = data_root / "val"
    if not val_dir.is_dir():
        raise FileNotFoundError(f"Expected ImageNet validation directory: {val_dir}")

    transform = create_transform(
        input_size=(3, spec.image_size, spec.image_size),
        is_training=False,
        interpolation="bicubic",
        crop_pct=VALIDATION_CROP_PCT,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        use_prefetcher=False,
    )
    full_dataset = NumericImageFolder(val_dir, transform=transform)
    dataset_classes = max(full_dataset.class_to_idx.values()) + 1
    if dataset_classes != spec.num_classes:
        raise ValueError(
            f"Validation dataset has {dataset_classes} classes, checkpoint expects "
            f"{spec.num_classes}"
        )
    dataset = (
        Subset(full_dataset, range(min(args.limit_val, len(full_dataset))))
        if args.limit_val > 0
        else full_dataset
    )
    if len(dataset) == 0:
        raise ValueError("Validation dataset is empty")
    sampler = (
        DistributedEvalSampler(dataset, args.rank, args.world_size)
        if args.distributed
        else None
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=False,
        drop_last=False,
        num_workers=args.workers,
        pin_memory=args.device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    return loader, data_root, len(dataset)


def _autocast(args):
    if not args.amp:
        return nullcontext()
    dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
    return torch.autocast(device_type=args.device.type, dtype=dtype)


def _reduce_sums(values: list[float], device: torch.device) -> list[float]:
    totals = torch.tensor(values, device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    return totals.tolist()


@torch.inference_mode()
def evaluate_model(args, model: nn.Module, loader: DataLoader) -> dict[str, float | int]:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss_sum = correct1 = correct5 = samples = 0.0
    started = time.monotonic()
    for images, targets in loader:
        images = images.to(args.device, non_blocking=True)
        targets = targets.to(args.device, non_blocking=True)
        with _autocast(args):
            logits, _ = model(images)
            loss = criterion(logits, targets)
        loss_sum += loss.item()
        correct1 += logits.argmax(1).eq(targets).sum().item()
        correct5 += (
            logits.topk(min(5, logits.shape[1]), dim=1)
            .indices.eq(targets[:, None])
            .any(1)
            .sum()
            .item()
        )
        samples += targets.numel()
    loss_sum, correct1, correct5, samples = _reduce_sums(
        [loss_sum, correct1, correct5, samples], args.device
    )
    if samples <= 0:
        raise RuntimeError("No validation samples were evaluated")
    if not all(math.isfinite(value) for value in (loss_sum, correct1, correct5, samples)):
        raise RuntimeError("Validation returned non-finite metrics")
    if samples != len(loader.dataset):
        raise RuntimeError(f"Global validation samples={samples:g}, expected {len(loader.dataset)}")
    elapsed = torch.tensor(time.monotonic() - started, device=args.device)
    if dist.is_initialized():
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    return {
        "val_loss": loss_sum / samples,
        "val_acc1": 100.0 * correct1 / samples,
        "val_acc5": 100.0 * correct5 / samples,
        "samples": int(samples),
        "elapsed_sec": float(elapsed.item()),
    }


def checkpoint_identity(path: Path, checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "epoch": int(checkpoint.get("epoch", -1)),
        "num_updates": int(checkpoint.get("num_updates", -1)),
        "weight_key": "model",
    }


def speed_metadata(args) -> dict[str, bool]:
    """The switches that are on: sweeps of the original code keep their metadata, and one never mixes both."""
    return {key: True for key in ("compile", "fast_grn") if getattr(args, key, False)}


def recorded_speed_metadata(json_path: Path) -> Optional[dict[str, bool]]:
    """What speed_metadata() was for an existing result file."""
    if not json_path.exists():
        return None
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    evaluation = payload.get("evaluation") if isinstance(payload, dict) else None
    if not isinstance(evaluation, dict):
        return None
    return {key: evaluation[key] for key in ("compile", "fast_grn") if key in evaluation}


def result_metadata(
    checkpoint_path: Path,
    checkpoint: Mapping[str, Any],
    spec: CheckpointSpec,
    data_root: Path,
    val_size: int,
    args,
) -> dict[str, Any]:
    spec_dict = asdict(spec)
    spec_dict.pop("data_root")
    # Keep existing stage-3 result metadata resumable for the legacy full-loop mode.
    if spec_dict["midloop"] == 0:
        spec_dict.pop("midloop")
    mode = getattr(args, "sweep_mode", "stage3")
    training_repeats = training_sweep_repeats(spec, mode)
    for key in (
        "stage_depths",
        "training_stage_repeats",
        "stage_widths",
    ):
        spec_dict[key] = list(spec_dict[key])
    sweep = {
        "stage": 3,
        "minimum_repeats": 1,
        "training_repeats": training_repeats,
        "maximum_repeats": 2 * training_repeats,
        "repeat_counts": sweep_repeat_counts(training_repeats),
        "fixed_stage_repeats": list(spec.training_stage_repeats),
    }
    if mode == "all":
        sweep.pop("fixed_stage_repeats")
        sweep.update(mode="all", stage="all", stages=list(range(1, sum(d > 0 for d in spec.stage_depths) + 1)),
                     training_stage_repeats=list(spec.training_stage_repeats))
    return {
        "format_version": RESULT_FORMAT_VERSION,
        "model_family": MODEL_FAMILY,
        "checkpoint": checkpoint_identity(checkpoint_path, checkpoint),
        "architecture": spec_dict,
        "sweep": sweep,
        "dataset": {
            "data_root": str(data_root),
            "val_size": val_size,
            "image_size": spec.image_size,
            "crop_pct": VALIDATION_CROP_PCT,
        },
        "evaluation": {
            "weights": "raw",
            "amp": args.amp,
            "amp_dtype": args.amp_dtype if args.amp else None,
            **speed_metadata(args),
        },
    }


def atomic_json_save(value: Mapping[str, Any], path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _result_files(sweep_mode):
    if sweep_mode == "all":
        return ALL_RESULT_JSON, ALL_RESULT_CSV, ALL_RESULT_PNG
    return RESULT_JSON, RESULT_CSV, RESULT_PNG


def _record_key(sweep_mode):
    return "repeats" if sweep_mode == "all" else "stage3_repeats"


def atomic_csv_save(records: list[dict[str, Any]], path: Path, sweep_mode="stage3") -> None:
    fieldnames = (
        _record_key(sweep_mode),
        "val_acc1",
        "val_acc5",
        "val_loss",
        "samples",
        "elapsed_sec",
    )
    if sweep_mode == "all":
        fieldnames += tuple(f"stage{i}_repeats" for i in range(1, 5)) + ("block_applications",)
    write_csv(records, path, fieldnames)


def write_csv(records, path, fieldnames):
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def save_plot(records: list[dict[str, Any]], training_repeats: int, path: Path,
              sweep_mode="stage3", *, weights_label="Raw Weights", metric="val_acc1") -> None:
    if not records:
        path.unlink(missing_ok=True)
        return
    matplotlib_dir = path.parent / ".matplotlib"
    cache_dir = path.parent / ".cache"
    matplotlib_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_dir))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    key = "repeats" if sweep_mode == "vit" else _record_key(sweep_mode)
    ordered = sorted(records, key=lambda record: int(record[key]))
    xs = [int(record[key]) for record in ordered]
    ys = [float(record[metric]) for record in ordered]
    best_index = max(range(len(ys)), key=ys.__getitem__)

    figure, axis = plt.subplots(figsize=(9, 5.5))
    axis.plot(xs, ys, color="#2563eb", marker="o", linewidth=1.8, label="Validation Top-1")
    axis.axvline(
        training_repeats,
        color="#f59e0b",
        linestyle="--",
        linewidth=1.5,
        label=f"Training repeats (T={training_repeats})",
    )
    axis.scatter(
        [xs[best_index]],
        [ys[best_index]],
        color="#dc2626",
        zorder=3,
        label=f"Best {ys[best_index]:.3f}% at {xs[best_index]}",
    )
    axis.annotate(
        f"{ys[best_index]:.3f}%",
        (xs[best_index], ys[best_index]),
        xytext=(7, 7),
        textcoords="offset points",
    )
    title, xlabel = {
        "vit": ("Looped ViT", "Loop repeats"),
        "all": ("ConvNeXt All Stages", "Repeats per active stage"),
        "stage3": ("ConvNeXt Stage 3", "Stage 3 repeats"),
    }[sweep_mode]
    axis.set_title(f"{title} Loop Sweep ({weights_label})")
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Validation Top-1 accuracy (%)")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(True, alpha=0.25)
    axis.legend()
    figure.tight_layout()
    temporary = path.with_name(path.name + ".tmp")
    figure.savefig(temporary, format="png", dpi=160)
    plt.close(figure)
    os.replace(temporary, path)


def save_artifacts(
    metadata: Mapping[str, Any], records: list[dict[str, Any]], output_dir: Path
) -> None:
    mode = metadata["sweep"].get("mode", "stage3")
    key = _record_key(mode)
    json_name, csv_name, png_name = _result_files(mode)
    ordered = sorted(records, key=lambda record: int(record[key]))
    payload = dict(metadata)
    payload["results"] = ordered
    atomic_json_save(payload, output_dir / json_name)
    atomic_csv_save(ordered, output_dir / csv_name, mode)
    save_plot(
        ordered,
        int(metadata["sweep"]["training_repeats"]),
        output_dir / png_name,
        mode,
    )


def load_existing_results(
    output_dir: Path, expected_metadata: Mapping[str, Any], overwrite: bool
) -> list[dict[str, Any]]:
    mode = expected_metadata["sweep"].get("mode", "stage3")
    key = _record_key(mode)
    paths = [output_dir / name for name in _result_files(mode)]
    if overwrite:
        for path in paths:
            path.unlink(missing_ok=True)
        return []
    json_path = paths[0]
    if not json_path.exists():
        leftovers = [str(path) for path in paths[1:] if path.exists()]
        other_mode = "stage3" if mode == "all" else "all"
        leftovers.extend(str(output_dir / name) for name in _result_files(other_mode)
                         if (output_dir / name).exists())
        if leftovers:
            raise ValueError(
                "Found sweep artifacts without the authoritative JSON file; "
                "use --overwrite: " + ", ".join(leftovers)
            )
        return []
    with open(json_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Existing result file is not a JSON object: {json_path}")
    results = payload.pop("results", None)
    # Normalize older sweep metadata for ordinary ConvNeXt checkpoints.
    architecture = payload.get("architecture")
    if isinstance(architecture, dict) and architecture.get("reg_mode") == [0] * 4:
        if not architecture.get("delta_mode") and not architecture.get("reg_head"):
            for key in ("reg_mode", "n_reg", "delta_mode", "reg_head"):
                architecture.pop(key, None)
    if payload != dict(expected_metadata):
        message = (
            "Existing loop sweep metadata does not match this run; use "
            "--overwrite or select another --output-dir"
        )
        if any(expected_metadata["evaluation"].get(name) for name in ("compile", "fast_grn")):
            message += ", or --no-fast (FAST=0) to continue a sweep of the original code path"
        raise ValueError(message)
    if not isinstance(results, list):
        raise ValueError("Existing result JSON has no valid results list")
    allowed = set(expected_metadata["sweep"]["repeat_counts"])
    seen: set[int] = set()
    for record in results:
        if not isinstance(record, dict) or key not in record:
            raise ValueError("Existing result JSON contains a malformed record")
        repeats = int(record[key])
        if repeats not in allowed or repeats in seen:
            raise ValueError(
                f"Existing result JSON has invalid or duplicate {key}={repeats}"
            )
        if mode == "all":
            depths = expected_metadata["architecture"]["stage_depths"]
            midloop = expected_metadata["architecture"].get("midloop", 0)
            expected_counts = [repeats if depth else 0 for depth in depths]
            if any(record.get(f"stage{i}_repeats") != count
                   for i, count in enumerate(expected_counts, 1)):
                raise ValueError("Saved all-stage repeat counts do not match the sweep")
            blocks = sum(sum(map(len, stage_execution_groups(d, r, midloop)))
                         for d, r in zip(depths, expected_counts))
            if record.get("block_applications") != blocks:
                raise ValueError("Saved block_applications do not match the sweep")
            if record.get("samples") != expected_metadata["dataset"]["val_size"]:
                raise ValueError("Saved sample count does not match validation dataset")
            metric_keys = ("val_acc1", "val_acc5", "val_loss", "elapsed_sec")
            if any(not isinstance(record.get(name), (int, float))
                   or not math.isfinite(record[name]) for name in metric_keys):
                raise ValueError("Saved sweep metrics must be finite numbers")
        seen.add(repeats)
    return results


def _is_primary(args) -> bool:
    return args.rank == 0


def _primary_call(args, function):
    payload = [None, None]
    if _is_primary(args):
        try:
            payload[0] = function()
        except Exception as exc:
            if not dist.is_initialized():
                raise
            payload[1] = f"{type(exc).__name__}: {exc}"
    if dist.is_initialized():
        dist.broadcast_object_list(payload, src=0)
    if payload[1]:
        raise RuntimeError("Rank 0 loop sweep failed: " + payload[1])
    return payload[0]


def run(args) -> None:
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.workers < 0 or args.limit_val < 0:
        raise ValueError("--workers and --limit-val must be non-negative")

    args.device = init_distributed_device(args)
    if args.device.type != "cuda" and args.amp:
        if _is_primary(args):
            LOG.warning("Disabling AMP on non-CUDA device %s", args.device)
        args.amp = False
    checkpoint_path = Path(args.checkpoint)
    checkpoint = load_official_checkpoint(checkpoint_path)
    mode = args.sweep_mode
    spec = checkpoint_spec(checkpoint, mode)
    speed_fallback = resolve_speed_arguments(
        args, convnext_version=spec.convnext_version, cuda=args.device.type == "cuda"
    )
    training_repeats = training_sweep_repeats(spec, mode)
    key = _record_key(mode)
    loader, data_root, val_size = create_validation_loader(args, spec)
    weights = checkpoint["model"]

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else checkpoint_path.expanduser().resolve().parent / (
            "all_stages_loop_sweep_raw" if mode == "all" else "stage3_loop_sweep_raw")
    )
    metadata = result_metadata(
        checkpoint_path, checkpoint, spec, data_root, val_size, args
    )
    del checkpoint

    def use_original_code():
        vars(args).update(speed_fallback)
        for name in ("compile", "fast_grn"):
            metadata["evaluation"].pop(name, None)
        metadata["evaluation"].update(speed_metadata(args))

    def prepare_output():
        output_dir.mkdir(parents=True, exist_ok=True)
        # By default, a sweep that was made with the original code stays with it.
        original = (
            args.compile and speed_fallback is not None and not args.overwrite
            and recorded_speed_metadata(output_dir / _result_files(mode)[0])
            == speed_metadata(argparse.Namespace(**speed_fallback))
        )
        if original:
            use_original_code()
        records = load_existing_results(output_dir, metadata, args.overwrite)
        save_artifacts(metadata, records, output_dir)
        return records, original

    records, original = _primary_call(args, prepare_output)
    if original:
        use_original_code()  # on the other ranks too
        if _is_primary(args):
            LOG.info(
                "This sweep was made with the original code, so it continues with it; "
                "--overwrite or another --output-dir starts one with the fast path"
            )

    completed = {int(record[key]) for record in records}
    pending = [
        repeats
        for repeats in sweep_repeat_counts(training_repeats)
        if repeats not in completed
    ]
    if not pending:
        if _is_primary(args):
            best = max(records, key=lambda record: float(record["val_acc1"]))
            LOG.info(
                "Sweep already complete: best val_acc1=%.3f at "
                "%s=%d; output=%s",
                best["val_acc1"],
                key,
                best[key],
                output_dir,
            )
        return

    model = build_sweep_model(spec, weights, mode).to(args.device)
    model.eval()
    del weights
    if args.compile:
        compile_or_fall_back(
            args,
            speed_fallback,
            [model],
            loader,
            log=LOG,
            device=args.device,
            autocast=lambda: _autocast(args),
            image_size=spec.image_size,
            no_grad=torch.inference_mode,
        )
        graphs = compiled_graphs()
        if not args.compile:  # it fell back
            if records:
                raise RuntimeError(
                    "This sweep was started with the fast path, which could not be set up now; "
                    "use --no-fast with --overwrite or another --output-dir"
                )
            use_original_code()
            _primary_call(args, lambda: save_artifacts(metadata, records, output_dir))
    if args.fast_grn and not args.compile:
        enable_fast_grn(model)
    if _is_primary(args):
        LOG.info("speed switches: %s", speed_settings(args))
    for repeats in pending:
        set_sweep_repeats(model, spec, repeats, mode)
        metrics = evaluate_model(args, model, loader)
        record = {key: repeats, **metrics}
        if mode == "all":
            record.update({f"stage{i}_repeats": count
                           for i, count in enumerate(model.stage_repeats, 1)})
            record["block_applications"] = model.block_applications
        records.append(record)
        _primary_call(args, lambda: save_artifacts(metadata, records, output_dir))
        if _is_primary(args):
            LOG.info(
                "%s=%d stage_repeats=%s val_acc1=%.3f val_acc5=%.3f "
                "val_loss=%.4f samples=%d sec=%.1f",
                key,
                repeats,
                model.stage_repeats,
                metrics["val_acc1"],
                metrics["val_acc5"],
                metrics["val_loss"],
                metrics["samples"],
                metrics["elapsed_sec"],
            )

    if args.compile and compiled_graphs() > graphs:
        LOG.warning("Compiled %d more graphs during the sweep; expected none",
                    compiled_graphs() - graphs)
    if _is_primary(args):
        best = max(records, key=lambda record: float(record["val_acc1"]))
        LOG.info(
            "Sweep complete: best val_acc1=%.3f at %s=%d; output=%s",
            best["val_acc1"],
            key,
            best[key],
            output_dir,
        )


def main(argv: Optional[list[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    try:
        run(args)
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
