"""Run independent activation, unfolded-layer cosine, and full-validation CSI tasks."""
from __future__ import annotations

import time

PROCESS_STARTED = time.perf_counter()

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from contextlib import ExitStack, nullcontext
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from imagenet_recurrent_cnn_loop_eval import (
    IMAGENET_MEAN, IMAGENET_STD, VALIDATION_CROP_PCT,
    checkpoint_spec, create_validation_loader, load_official_checkpoint,
)
from recurrent_cnn import RecurrentCNN, RepeatedStage
from prepare_convnextv2_analysis_checkpoint import build_analysis_model

EPSILON = 1e-12
FEATURE_ANALYSIS_ROOT = Path(__file__).resolve().parents[1] / "outputs" / "feature_analysis"
TASKS = ("stage_activation", "stage3_activation", "cosine", "csi")
PAPER_VIS_IMAGES = (
    (562, "val_00037420.JPEG", "fountain"),
    (277, "val_00020456.JPEG", "red_fox"),
    (1, "val_00028049.JPEG", "goldfish"),
    (207, "val_00009135.JPEG", "golden_retriever"),
)
CSI_NOTE = (
    "Every executed residual block's C-channel output. "
    "Activity is spatial_mean(ReLU(output)); this nonnegative-activity convention "
    "is an explicit implementation choice not specified by ConvNeXt V2. "
    "CSI compares the largest class-conditional mean with the equally weighted "
    "mean over all other classes. Nonresponding channels have undefined CSI."
)
FEATURE_NOTE = (
    "Signed post-residual stage/pass outputs, paired "
    "with post-GELU and post-GRN expanded MLP features from the last executed block "
    "of the same stage and pass. First 64 channels are preserved without rectification."
)


def channel_cosine_distance(features):
    """Return per-image FP32 distance and invalid-channel count, in O(BCHW).

    All C^2 ordered pairs, including self-pairs, follow the paper's definition.
    Any near-zero channel makes that image's distance undefined (NaN).
    """
    if features.ndim != 4 or min(features.shape) < 1:
        raise ValueError("Expected nonempty NCHW features")
    x = features.detach().float().flatten(2)
    norms = x.norm(dim=-1)
    bad = (norms <= EPSILON) | ~torch.isfinite(norms)
    invalid_channels = bad.sum(dim=1)
    unit = x / norms.clamp_min(EPSILON).unsqueeze(-1)
    distance = .5 * (1 - unit.sum(dim=1).square().sum(dim=1) / x.shape[1] ** 2)
    # The ordered-pair average is in [0, .5]; remove only roundoff excursions.
    distance = distance.clamp(0, .5)
    distance = distance.masked_fill(invalid_channels > 0, float("nan"))
    return distance, invalid_channels


def balanced_sample_indices(targets, count, seed):
    """Seeded round-robin stratification, exactly count samples without replacement."""
    if not 1 <= count <= len(targets):
        raise ValueError(f"num-samples must be in [1, {len(targets)}]")
    generator = torch.Generator().manual_seed(seed)
    groups = {}
    for index, label in enumerate(targets):
        groups.setdefault(int(label), []).append(index)
    labels = sorted(groups)
    labels = [labels[i] for i in torch.randperm(len(labels), generator=generator).tolist()]
    pools = {
        label: [groups[label][i] for i in torch.randperm(len(groups[label]), generator=generator).tolist()]
        for label in labels
    }
    result, depth = [], 0
    while len(result) < count:
        for label in labels:
            if depth < len(pools[label]):
                result.append(pools[label][depth])
                if len(result) == count:
                    break
        depth += 1
    return result


def visualization_indices(indices, targets, count, seed):
    if count < 0:
        raise ValueError("num-vis must be nonnegative")
    order = torch.randperm(len(indices), generator=torch.Generator().manual_seed(seed + 1)).tolist()
    selected, labels = [], set()
    for position in order:
        label = targets[indices[position]]
        if label not in labels and len(selected) < count:
            selected.append(position)
            labels.add(label)
    if len(selected) != count:
        raise ValueError("num-vis exceeds the number of distinct sampled classes")
    return sorted(selected)


def visualization_samples(dataset, data_root, args, indices):
    """Paper images are independent of the statistical subset and random seed."""
    if args.vis_images == "sampled":
        selected = set(visualization_indices(indices, dataset.targets, args.num_vis, args.seed))
        return [dict(position=p, dataset_index=i, label=int(dataset.targets[i]),
                     relative_path=str(Path(dataset.samples[i][0]).relative_to(data_root / "val")),
                     visualize=p in selected) for p, i in enumerate(indices)]
    by_filename = {}
    for i, (path, _) in enumerate(dataset.samples):
        by_filename.setdefault(Path(path).name, []).append(i)
    result = []
    for position, (label, filename, name) in enumerate(PAPER_VIS_IMAGES):
        matches = [i for i in by_filename.get(filename, []) if int(dataset.targets[i]) == label]
        if len(matches) != 1:
            raise ValueError(f"Paper visualization requires exactly one validation image {filename} "
                             f"with label {label}; found {len(matches)}. Use --vis-images sampled for synthetic data.")
        index = matches[0]
        result.append(dict(position=position, dataset_index=index, label=label,
                           relative_path=str(Path(dataset.samples[index][0]).relative_to(data_root / "val")),
                           visualize=True, paper_example=name))
    return result


def describe_taps(model, include_stage3=True):
    stages = [module for module in model.features if isinstance(module, RepeatedStage)]
    if include_stage3 and len(stages) < 3:
        raise ValueError("Stage 3 must be enabled for feature analysis")
    taps = []
    for number, stage in enumerate(stages, 1):
        taps.append(dict(name=f"stage{number}_final", canonical=f"stage{number}_final",
                         stage=number, pass_index=len(stage.execution_groups), kind="stage_final"))
    for index in range(1, len(stages[2].execution_groups) + 1) if include_stage3 else ():
        canonical = f"stage3_loop{index}" if index < len(stages[2].execution_groups) else "stage3_final"
        taps.append(dict(name=f"stage3_loop{index}", canonical=canonical,
                         stage=3, pass_index=index, kind="stage3_loop"))
    for tap in taps:
        stage = stages[tap["stage"] - 1]
        tap["block_indices"] = [i + 1 for i in stage.execution_groups[tap["pass_index"] - 1]]
        tap["block_index"] = tap["block_indices"][-1]
        tap["feature_location"] = "block_output"
    return taps


def describe_activation_taps(model, include_stage3=True):
    original = describe_taps(model, include_stage3)
    stages = [m for m in model.features if isinstance(m, RepeatedStage)]
    locations = ["post_gelu"]
    if all(hasattr(block, "grn") for stage in stages for block in stage.stage):
        locations.append("post_grn")
    return original + [dict(tap, name=f"{tap['name']}_{location}",
                            canonical=f"{tap['canonical']}_{location}", feature_location=location)
                       for location in locations for tap in original]


def describe_cosine_taps(model):
    """Every executed block, including repeated calls and MIDLOOP boundaries."""
    taps = []
    for stage_index, stage in enumerate((m for m in model.features if isinstance(m, RepeatedStage)), 1):
        local_index = 0
        for pass_index, group in enumerate(stage.execution_groups, 1):
            for block_index in group:
                local_index += 1
                name = f"stage{stage_index}_loop{pass_index}_block{block_index + 1}"
                taps.append(dict(name=name, canonical=name, kind="block", stage=stage_index,
                                 pass_index=pass_index, block_index=block_index + 1,
                                 stage_layer_index=local_index, expanded_layer_index=len(taps) + 1))
    for tap in taps:
        tap["normalized_layer_index"] = tap["expanded_layer_index"] / len(taps)
    return taps


class LayerObserver:
    """Attach once per unique module; index each invocation in execution order."""

    def __init__(self, model, taps, location, callback):
        stages = [m for m in model.features if isinstance(m, RepeatedStage)]
        self.modules = {}
        for tap in taps:
            key = (tap["stage"], tap["block_index"])
            block = stages[key[0] - 1].stage[key[1] - 1]
            if location == "post_grn":
                if not hasattr(block, "grn"):
                    raise ValueError("post_grn cosine requires ConvNeXt V2 blocks with GRN")
                self.modules[key] = block.grn
            elif location == "post_gelu":
                self.modules[key] = getattr(block, "act", None) or block.block[4]
            else:
                self.modules[key] = block
        self.taps, self.location, self.callback = taps, location, callback
        self.enabled, self.cursor = False, 0
        self.handles = []

    def __enter__(self):
        for key, module in self.modules.items():
            def observe(module, inputs, output, key=key):
                if not self.enabled:
                    return
                if self.cursor >= len(self.taps):
                    raise RuntimeError("Unexpected extra block invocation")
                tap = self.taps[self.cursor]
                if (tap["stage"], tap["block_index"]) != key:
                    raise RuntimeError(f"Unexpected block execution order at {tap['name']}")
                self.cursor += 1
                feature = output.permute(0, 3, 1, 2) if self.location in ("post_gelu", "post_grn") else output
                self.callback(tap, feature)
            self.handles.append(module.register_forward_hook(observe))
        return self

    def reset(self):
        self.cursor, self.enabled = 0, True

    def finish(self):
        self.enabled = False
        if self.cursor != len(self.taps):
            raise RuntimeError(f"Observed {self.cursor}/{len(self.taps)} block applications")

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()


def class_selectivity(class_means, epsilon=EPSILON):
    """CSI per channel, from a finite nonnegative K-by-C activity matrix."""
    means = np.asarray(class_means, dtype=np.float64)
    if means.ndim != 2 or means.shape[0] < 2 or means.shape[1] < 1:
        raise ValueError("CSI requires at least two represented classes and one channel")
    if not np.isfinite(means).all() or (means < 0).any():
        raise ValueError("CSI class means must be finite and nonnegative")
    preferred = means.argmax(axis=0)
    maximum = means.max(axis=0)
    rest = np.maximum(0, (means.sum(axis=0) - maximum) / (len(means) - 1))
    denominator = maximum + rest
    valid = denominator > epsilon
    values = np.full(means.shape[1], np.nan)
    values[valid] = np.clip((maximum[valid] - rest[valid]) / denominator[valid], 0, 1)
    preferred[~valid] = -1
    return dict(csi=values, valid=valid, preferred_class=preferred, mu_max=maximum, mu_rest=rest)


class CSIAccumulator:
    """GPU class sums/counts; no per-image feature bank or spatial-map cache."""

    def __init__(self, taps, classes, device):
        self.taps = taps
        self.counts = torch.zeros(classes, dtype=torch.int64, device=device)
        self.sums, self.nonfinite = {}, {}
        self.targets = None

    def begin_batch(self, targets):
        self.targets = targets.to(self.counts.device, dtype=torch.int64)
        self.counts.index_add_(0, self.targets, torch.ones_like(self.targets))

    def observe(self, tap, features):
        name = tap["name"]
        tap["shape"] = list(features.shape[1:])
        activity = features.detach().float().clamp_min(0).mean(dim=(2, 3))
        if name not in self.sums:
            self.sums[name] = torch.zeros((len(self.counts), activity.shape[1]),
                                         dtype=torch.float32, device=activity.device)
            self.nonfinite[name] = torch.zeros((), dtype=torch.bool, device=activity.device)
        self.nonfinite[name].logical_or_(~torch.isfinite(features).all())
        self.sums[name].index_add_(0, self.targets, activity)

    def finish_batch(self):
        if self.nonfinite and torch.stack(list(self.nonfinite.values())).any().item():
            raise ValueError("Nonfinite block output encountered during CSI accumulation")

    def finalize(self):
        counts = self.counts.cpu().numpy()
        if len(counts) < 2 or (counts == 0).any():
            raise ValueError("CSI requires samples from every configured class (at least two classes)")
        arrays, rows, statistics = {"class_counts": counts}, [], []
        for tap in self.taps:
            name = tap["name"]
            means = self.sums[name].cpu().numpy().astype(np.float64) / counts[:, None]
            result = class_selectivity(means)
            arrays[f"{name}__class_mean"] = means.astype(np.float32)
            for key in ("csi", "valid", "preferred_class"):
                arrays[f"{name}__{key}"] = result[key]
            for channel in range(means.shape[1]):
                valid = bool(result["valid"][channel])
                rows.append(dict(tap=name, stage=tap["stage"], pass_index=tap["pass_index"],
                                 block_index=tap["block_index"], expanded_layer_index=tap["expanded_layer_index"],
                                 normalized_layer_index=tap["normalized_layer_index"], channel=channel,
                                 valid=valid, csi=float(result["csi"][channel]) if valid else None,
                                 preferred_class=int(result["preferred_class"][channel]) if valid else None,
                                 mu_max=float(result["mu_max"][channel]), mu_rest=float(result["mu_rest"][channel])))
            values = result["csi"][result["valid"]]
            statistics.append(dict(**tap, channels=means.shape[1], valid_channels=len(values),
                                   inactive_channels=means.shape[1] - len(values),
                                   mean=float(values.mean()) if len(values) else None,
                                   median=float(np.median(values)) if len(values) else None,
                                   std=float(values.std(ddof=1)) if len(values) > 1 else None,
                                   q25=float(np.quantile(values, .25)) if len(values) else None,
                                   q75=float(np.quantile(values, .75)) if len(values) else None))
        return arrays, rows, statistics


def summarize(rows, taps):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["tap"], []).append(row)
    result = []
    for tap in taps:
        selected = grouped.get(tap["name"], [])
        values = np.array([row["distance"] for row in selected if row["valid"]], dtype=np.float64)
        mean = float(values.mean()) if len(values) else None
        std = float(values.std(ddof=1)) if len(values) > 1 else None
        half = 1.96 * std / math.sqrt(len(values)) if std is not None else None
        result.append(dict(**tap, samples=len(selected), valid_samples=len(values),
                           invalid_samples=len(selected) - len(values), mean=mean, std=std,
                           ci95=[mean - half, mean + half] if half is not None else None,
                           invalid_channel_observations=sum(r["invalid_channels"] for r in selected)))
    return result


def activation_mosaic(features, mode, limit):
    """Rasterize an 8x8 mosaic, with labels, avoiding 64 Matplotlib axes."""
    from PIL import Image, ImageDraw
    from matplotlib import colormaps

    features = np.asarray(features, dtype=np.float32)
    tile, label_height, gap = 64, 14, 2
    canvas = Image.new("RGB", (8 * (tile + gap) + gap, 8 * (tile + label_height + gap) + gap), "#b0b0b0")
    draw = ImageDraw.Draw(canvas)
    for channel in range(min(64, features.shape[0])):
        values = features[channel]
        if mode == "per_channel":
            minimum, maximum = float(values.min()), float(values.max())
            scaled = (values - minimum) / (maximum - minimum) if maximum > minimum else np.zeros_like(values)
            rgb = colormaps["viridis"](scaled, bytes=True)[..., :3]
        else:
            rgb = colormaps["RdBu_r"]((values / limit + 1) / 2, bytes=True)[..., :3]
        image = Image.fromarray(rgb).resize((tile, tile), Image.Resampling.NEAREST)
        left = gap + (channel % 8) * (tile + gap)
        top = gap + (channel // 8) * (tile + label_height + gap)
        draw.text((left, top), str(channel), fill="black")
        canvas.paste(image, (left, top + label_height))
    return np.asarray(canvas)


def render_outputs(output_dir, taps, statistics, arrays, samples, *, task):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / f"convnext-features-mpl-{os.getuid()}"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    activation_dir = output_dir / "activations"
    if task in ("stage_activation", "stage3_activation"):
        activation_dir.mkdir(exist_ok=True)
    files = []

    def save(fig, stem):
        for extension in ("png", "pdf"):
            path = stem.with_suffix("." + extension)
            fig.savefig(path, dpi=200)
            files.append(str(path.relative_to(output_dir)))
        plt.close(fig)

    if task == "csi":
        columns = min(6, len(statistics))
        rows = math.ceil(len(statistics) / columns)
        fig, axes = plt.subplots(rows, columns, squeeze=False,
                                 figsize=(3 * columns, 2.5 * rows), layout="constrained")
        for ax in axes.flat:
            ax.set_visible(False)
        for ax, item in zip(axes.flat, statistics):
            ax.set_visible(True)
            values = arrays[f"{item['name']}__csi"]
            valid = arrays[f"{item['name']}__valid"]
            if valid.any():
                ax.hist(values[valid], bins=np.linspace(0, 1, 41), density=True,
                        histtype="stepfilled", alpha=.55)
            else:
                ax.text(.5, .5, "No responding channels", ha="center", transform=ax.transAxes)
            ax.set(xlim=(0, 1), xlabel="Class selectivity index", ylabel="Density",
                   title=f"S{item['stage']} / R{item['pass_index']} / B{item['block_index']}\n"
                         f"valid {item['valid_channels']}/{item['channels']}")
        fig.suptitle("CSI at every block output: spatial mean after ReLU")
        save(fig, output_dir / "csi_distributions")

        def value(item, key):
            return item[key] if item[key] is not None else np.nan

        x = [s["normalized_layer_index"] for s in statistics]
        fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
        ax.plot(x, [value(s, "mean") for s in statistics], "o-", markersize=3, label="Mean across channels")
        ax.plot(x, [value(s, "median") for s in statistics], "--", label="Median across channels")
        ax.fill_between(x, [value(s, "q25") for s in statistics], [value(s, "q75") for s in statistics],
                        alpha=.2, label="Channel interquartile range")
        stages = sorted({s["stage"] for s in statistics})
        for stage in stages:
            selected = [s for s in statistics if s["stage"] == stage]
            start = (selected[0]["expanded_layer_index"] - 1) / len(statistics)
            end = selected[-1]["normalized_layer_index"]
            if start:
                ax.axvline(start, color="gray", linestyle="--", linewidth=.7)
            ax.text((start + end) / 2, .98, f"Stage {stage}", transform=ax.get_xaxis_transform(),
                    ha="center", va="top")
        ax.set(xlabel="Normalized unfolded layer index", ylabel="CSI", xlim=(0, 1), ylim=(0, 1.05),
               title="Per-channel class selectivity at every block output")
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
        save(fig, output_dir / "csi_layers")
        fig, axes = plt.subplots(len(stages), 1, squeeze=False, figsize=(10, 3 * len(stages)), layout="constrained")
        for stage, ax in zip(stages, axes.flat):
            selected = [s for s in statistics if s["stage"] == stage]
            ax.plot([s["stage_layer_index"] for s in selected], [value(s, "mean") for s in selected], color="gray", linewidth=.8)
            for repeat in sorted({s["pass_index"] for s in selected}):
                group = [s for s in selected if s["pass_index"] == repeat]
                xx = [s["stage_layer_index"] for s in group]
                ax.plot(xx, [value(s, "mean") for s in group], "o-", label=f"Loop {repeat}")
                if xx[0] > 1:
                    ax.axvline(xx[0] - .5, color="gray", linestyle=":", linewidth=.7)
            if len(selected) <= 40:
                ax.set_xticks([s["stage_layer_index"] for s in selected],
                              [f"r{s['pass_index']}/b{s['block_index']}" for s in selected], rotation=60)
            ax.set(title=f"Stage {stage}: mean CSI across responding channels", ylabel="Mean CSI",
                   xlabel="Executed block index within stage", ylim=(0, 1))
            ax.legend(ncol=min(6, len({s['pass_index'] for s in selected})), fontsize=8)
            ax.grid(alpha=.2)
        save(fig, output_dir / "csi_by_stage")
        return files

    if task == "cosine":
        means = np.array([s["mean"] if s["mean"] is not None else np.nan for s in statistics])
        lower = np.array([s["ci95"][0] if s["ci95"] else v for s, v in zip(statistics, means)])
        upper = np.array([s["ci95"][1] if s["ci95"] else v for s, v in zip(statistics, means)])
        x = np.array([s["normalized_layer_index"] for s in statistics])
        fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
        ax.plot(x, means, marker="o", markersize=3)
        ax.fill_between(x, lower, upper, alpha=.2, label="95% CI across images")
        stages = sorted({s["stage"] for s in statistics})
        for stage in stages:
            selected = [s for s in statistics if s["stage"] == stage]
            start = (selected[0]["expanded_layer_index"] - 1) / len(statistics)
            end = selected[-1]["normalized_layer_index"]
            if start:
                ax.axvline(start, color="gray", linestyle="--", linewidth=.7)
            ax.text((start + end) / 2, .98, f"Stage {stage}", transform=ax.get_xaxis_transform(),
                    ha="center", va="top")
        location = statistics[0]["feature_location"]
        ax.set(xlabel="Normalized unfolded layer index", ylabel="Feature cosine distance", xlim=(0, 1),
               title=f"Every executed block: {location} (mean and 95% CI)")
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.grid(alpha=.2)
        save(fig, output_dir / "cosine_layers")
        fig, axes = plt.subplots(len(stages), 1, squeeze=False, figsize=(10, 3 * len(stages)), layout="constrained")
        for stage, ax in zip(stages, axes.flat):
            selected = [s for s in statistics if s["stage"] == stage]
            local = np.array([s["stage_layer_index"] for s in selected])
            values = [s["mean"] if s["mean"] is not None else np.nan for s in selected]
            ax.plot(local, values, color="gray", linewidth=.8)
            for repeat in sorted({s["pass_index"] for s in selected}):
                group = [s for s in selected if s["pass_index"] == repeat]
                xx = [s["stage_layer_index"] for s in group]
                yy = [s["mean"] if s["mean"] is not None else np.nan for s in group]
                ee = [(s["ci95"][1] - s["ci95"][0]) / 2 if s["ci95"] else 0 for s in group]
                ax.errorbar(xx, yy, yerr=ee, marker="o", capsize=2, label=f"Loop {repeat}")
                if xx[0] > 1:
                    ax.axvline(xx[0] - .5, color="gray", linestyle=":", linewidth=.7)
            ax.set(title=f"Stage {stage}: {location}", xlabel="Executed block index within stage",
                   ylabel="Cosine distance")
            if len(local) <= 40:
                ax.set_xticks(local, [f"r{s['pass_index']}/b{s['block_index']}" for s in selected], rotation=60)
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            ax.legend(ncol=min(6, len({s['pass_index'] for s in selected})), fontsize=8)
            ax.grid(alpha=.2)
        save(fig, output_dir / "cosine_by_stage")
        return files

    for sample in samples:
        if not sample["visualize"]:
            continue
        position = sample["position"]
        prefix = f"sample_{position:04d}"
        locations = list(dict.fromkeys(tap.get("feature_location", "block_output") for tap in taps))
        labels = {"block_output": "Residual output", "post_gelu": "Post-GELU / pre-GRN",
                  "post_grn": "Post-GRN / pre-projection"}
        limits = {}
        for location in locations:
            unique = {tap["canonical"] for tap in taps if tap.get("feature_location", "block_output") == location}
            limits[location] = max(EPSILON, max(float(np.abs(arrays[f"{prefix}__{name}"]).max()) for name in unique))
        for kind in ("stage_final", "stage3_loop"):
            if task == "stage_activation" and kind != "stage_final":
                continue
            if task == "stage3_activation" and kind != "stage3_loop":
                continue
            groups = [(location, [tap for tap in taps if tap["kind"] == kind
                                  and tap.get("feature_location", "block_output") == location])
                      for location in locations]
            groups = [(location, selected) for location, selected in groups if selected]
            if not groups:
                continue
            for mode in ("per_channel", "shared"):
                columns = min(1 + max(len(selected) for _, selected in groups), 5)
                row_counts = [math.ceil((1 + len(selected)) / columns) for _, selected in groups]
                fig, axes = plt.subplots(sum(row_counts), columns, squeeze=False,
                                         figsize=(3.2 * columns, 3.9 * sum(row_counts)), layout="constrained")
                for ax in axes.flat:
                    ax.axis("off")
                row_start = 0
                for (location, selected), row_count in zip(groups, row_counts):
                    panels = list(axes[row_start:row_start + row_count].flat)
                    row_start += row_count
                    panels[0].imshow(arrays[f"{prefix}__input"])
                    panels[0].set_title(f"{labels[location]}\nInput; class {sample['label']}")
                    for ax, tap in zip(panels[1:], selected):
                        feature = arrays[f"{prefix}__{tap['canonical']}"]
                        ax.imshow(activation_mosaic(feature, mode, limits[location]))
                        shape = tap["shape"]
                        ax.set_title(f"S{tap['stage']} / R{tap['pass_index']} / B{tap.get('block_index', '?')}\n"
                                     f"C,H,W={tuple(shape)}; shown={len(feature)}")
                    if mode == "shared":
                        fig.colorbar(ScalarMappable(norm=Normalize(-limits[location], limits[location]), cmap="RdBu_r"),
                                     ax=panels, shrink=.6, label=f"{labels[location]}: raw activation")
                    else:
                        fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap="viridis"),
                                     ax=panels, shrink=.6, label="Per-channel min-max")
                fig.suptitle(f"{sample['relative_path']} | {sample.get('paper_example', 'sampled')} | {mode}", fontsize=10)
                save(fig, activation_dir / f"{prefix}_{kind}_{mode}")
    return files


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tasks", nargs="+", choices=("all",) + TASKS, default=["all"])
    parser.add_argument("--cosine-tap", choices=("post_gelu", "post_grn", "block_output", "both"), default="post_gelu",
                        help="both runs independent post-GELU and post-GRN cosine tasks")
    parser.add_argument("--render-only", action="store_true", help="Replot selected task caches without inference")
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir", help="Override outputs/feature_analysis/<model-run>/<checkpoint-stem>-<path-hash>")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--csi-num-samples", type=int, default=0,
                        help="CSI only: 0 uses the entire validation set (default); positive values are balanced smoke subsets")
    parser.add_argument("--num-vis", type=int, default=8)
    parser.add_argument("--vis-images", choices=("paper", "sampled"), default="paper",
                        help="Activation tasks: fixed four ConvNeXt V2 figure images (default), or seeded --num-vis samples")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def clear_previous_plots(output_dir):
    """On explicit overwrite, remove only plots in our previous manifest."""
    previous = output_dir / "summary.json"
    if not previous.is_file():
        return
    manifest = json.loads(previous.read_text())
    for relative in manifest.get("plots", []):
        path = output_dir / relative
        if path.suffix not in (".png", ".pdf") or not path.resolve().is_relative_to(output_dir):
            raise ValueError(f"Unsafe previous plot path: {relative}")
        if path.is_file():
            path.unlink()


def selected_tasks(args):
    return list(TASKS) if "all" in args.tasks else list(dict.fromkeys(args.tasks))


def task_directory(root, task, location):
    return root / (f"cosine_{location}" if task == "cosine" else task)


def default_output_root(checkpoint):
    """Readable run/checkpoint grouping; canonical-path hash avoids collisions."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    digest = hashlib.sha256(str(checkpoint).encode()).hexdigest()[:10]
    return FEATURE_ANALYSIS_ROOT / checkpoint.parent.name[:160] / f"{checkpoint.stem[:80]}-{digest}"


def render_cached_tasks(args, root, tasks):
    """Replot task caches; activation tasks can also import the original v1 cache."""
    result = {}
    for task in tasks:
        target = task_directory(root, task, args.cosine_tap)
        source = target
        if not (source / "summary.json").is_file():
            if task in ("stage_activation", "stage3_activation") and (root / "summary.json").is_file():
                source = root
            else:
                raise FileNotFoundError(f"No cache for {task}: {target}; run this task's computation first")
        summary = json.loads((source / "summary.json").read_text())
        if task in ("cosine", "csi") and summary.get("task") != task:
            raise ValueError(f"Cache is not for {task}; recompute this task")
        taps = summary["taps"] if "taps" in summary else summary["statistics"]
        if task in ("stage_activation", "stage3_activation"):
            summary["statistics"] = []
            summary["analysis"] = [summary.get("feature_note", FEATURE_NOTE),
                                   "Activation figures re-rendered from cached features; no model inference."]
        samples = json.loads((source / "subset.json").read_text())["samples"]
        arrays = {}
        if task == "csi":
            with np.load(source / "class_statistics.npz") as saved:
                arrays = {key: saved[key] for key in saved.files}
        elif task != "cosine":
            with np.load(source / "visualization_features.npz") as saved:
                arrays = {key: saved[key] for key in saved.files}
        target.mkdir(parents=True, exist_ok=True)
        if source != target:
            for name in ("subset.json", "visualization_features.npz"):
                shutil.copyfile(source / name, target / name)
            summary["imported_cache"] = str(source)
        started = time.perf_counter()
        summary["plots"] = render_outputs(target, taps, summary["statistics"], arrays, samples, task=task)
        summary.update(format_version=2, task=task, status="complete", taps=taps)
        summary["last_render_sec"] = time.perf_counter() - started
        write_json(target / "summary.json", summary)
        result[task] = summary
        print(f"Replotted {task} from cache: {target}", flush=True)
    return dict(tasks=result)


@torch.inference_mode()
def run_feature_tasks(args):
    entered = time.perf_counter()
    tasks = selected_tasks(args)
    want_cosine = "cosine" in tasks
    want_activation = any(task != "cosine" for task in tasks)
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    root = Path(args.output_dir).expanduser().resolve() if args.output_dir else default_output_root(checkpoint_path)
    if args.render_only:
        return render_cached_tasks(args, root, tasks)
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("batch-size must be positive and workers nonnegative")
    if args.num_samples < 1 or (want_activation and args.vis_images == "sampled" and not 0 <= args.num_vis <= args.num_samples):
        raise ValueError("Require num-samples >= 1 and, for activation tasks, 0 <= num-vis <= num-samples")
    for task in tasks:
        target = task_directory(root, task, args.cosine_tap)
        if target.exists() and any(target.iterdir()) and not args.overwrite:
            raise FileExistsError(f"Task directory is not empty: {target}; use --overwrite for this task")
    checkpoint = load_official_checkpoint(checkpoint_path)
    checkpoint_metadata = dict(epoch=checkpoint.get("epoch"), num_updates=checkpoint.get("num_updates"),
                               path=str(checkpoint_path), weight_key="model",
                               size_bytes=checkpoint_path.stat().st_size,
                               mtime_ns=checkpoint_path.stat().st_mtime_ns)
    if 'analysis_source' in checkpoint:
        checkpoint_metadata['source'] = checkpoint['analysis_source']
    spec = checkpoint_spec(checkpoint, sweep_mode=None)
    if "stage3_activation" in tasks and spec.stage_depths[2] == 0:
        raise ValueError("Stage 3 must be enabled for stage3_activation")
    model = build_analysis_model(checkpoint, spec)
    del checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 is unsupported on this GPU; use --precision fp32")
    model.to(device).eval()
    activation_taps = describe_activation_taps(model, include_stage3=spec.stage_depths[2] > 0) if want_activation else []
    cosine_taps = describe_cosine_taps(model) if want_cosine else []
    for tap in cosine_taps:
        tap["feature_location"] = args.cosine_tap
    loader_args = argparse.Namespace(data_root=args.data_root, limit_val=0, distributed=False,
                                     batch_size=args.batch_size, workers=args.workers, device=device)
    full_loader, data_root, _ = create_validation_loader(loader_args, spec)
    dataset = full_loader.dataset
    indices = (balanced_sample_indices(dataset.targets, args.num_samples, args.seed)
               if want_cosine or args.vis_images == "sampled" else [])
    cosine_samples = [dict(position=position, dataset_index=index, label=int(dataset.targets[index]),
                    relative_path=str(Path(dataset.samples[index][0]).relative_to(data_root / "val")),
                    visualize=False)
               for position, index in enumerate(indices)]
    activation_samples = visualization_samples(dataset, data_root, args, indices) if want_activation else []
    visualized = {s["dataset_index"]: s for s in activation_samples if s["visualize"]}
    cosine_by_index = {s["dataset_index"]: s for s in cosine_samples}
    # A shared forward processes the union, but cosine still measures only its original subset.
    forward_indices = list(dict.fromkeys((indices if want_cosine else []) + list(visualized)))
    loader = DataLoader(Subset(dataset, forward_indices), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda",
                        persistent_workers=args.workers > 0)
    del full_loader
    timings = dict(startup_imports_sec=entered - PROCESS_STARTED,
                   loading_and_sampling_sec=time.perf_counter() - entered)
    arrays, records = {}, []
    canonical = {tap["canonical"] for tap in activation_taps}
    aliases = {key: [tap for tap in activation_taps if tap["canonical"] == key] for key in canonical}
    mlp_targets = {}
    for tap in activation_taps:
        if tap["feature_location"] != "block_output":
            key = (tap["feature_location"], tap["stage"], tap["pass_index"], tap["block_index"])
            mlp_targets[key] = tap["canonical"]
    offset, warmed, warmup_sec = 0, False, 0.

    def store_activation(key, feature):
        if key in seen:
            raise RuntimeError(f"Duplicate activation observation: {key}")
        seen.add(key)
        for tap in aliases[key]:
            tap["shape"] = list(feature.shape[1:])
        for index, position in local_vis:
            arrays[f"sample_{position:04d}__{key}"] = feature[index, :64].float().cpu().numpy().copy()

    def observe_mlp(location, tap, feature):
        if not local_vis:
            return
        key = mlp_targets.get((location, tap["stage"], tap["pass_index"], tap["block_index"]))
        if key is not None:
            store_activation(key, feature)

    def observe_layer(tap, feature):
        tap["shape"] = list(feature.shape[1:])
        distances, invalid = channel_cosine_distance(feature)
        for index, (distance, bad) in enumerate(zip(distances.cpu().tolist(), invalid.cpu().tolist())):
            sample = cosine_by_index.get(forward_indices[offset + index])
            if sample is None:
                continue
            valid = math.isfinite(distance) and bad == 0
            records.append(dict(position=sample["position"], relative_path=sample["relative_path"],
                                label=sample["label"], tap=tap["name"], stage=tap["stage"],
                                pass_index=tap["pass_index"], block_index=tap["block_index"],
                                expanded_layer_index=tap["expanded_layer_index"],
                                normalized_layer_index=tap["normalized_layer_index"],
                                distance=distance if valid else None, valid=valid, invalid_channels=bad))

    def autocast():
        return torch.autocast(device.type, dtype=torch.bfloat16) if args.precision == "bf16" else nullcontext()

    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with ExitStack() as stack:
        captures = []
        if want_cosine:
            captures.append(stack.enter_context(LayerObserver(model, cosine_taps, args.cosine_tap, observe_layer)))
        for location in dict.fromkeys(tap["feature_location"] for tap in activation_taps
                                      if tap["feature_location"] != "block_output"):
            captures.append(stack.enter_context(LayerObserver(
                model, describe_cosine_taps(model), location,
                lambda tap, feature, location=location: observe_mlp(location, tap, feature))))
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            local_vis = [(i, visualized[forward_indices[offset + i]]["position"]) for i in range(len(images))
                         if forward_indices[offset + i] in visualized]
            for index, position in local_vis:
                rgb = images[index].float().cpu().numpy().transpose(1, 2, 0)
                arrays[f"sample_{position:04d}__input"] = np.clip(
                    rgb * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN), 0, 1).astype(np.float32)
            seen = set()

            def observe_activation(stage, pass_index, final, feature):
                if stage != 3 and not final:
                    return
                key = f"stage{stage}_final" if final else f"stage3_loop{pass_index}"
                store_activation(key, feature)

            if not warmed:
                warm_started = time.perf_counter()
                with autocast():
                    for _ in range(2):
                        model.forward_spatial_features(images)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                warmup_sec, warmed = time.perf_counter() - warm_started, True
            for capture in captures:
                capture.reset()
            with autocast():
                model.forward_spatial_features(images, feature_observer=observe_activation if local_vis else None)
            for capture in captures:
                capture.finish()
            if local_vis and seen != canonical:
                raise RuntimeError(f"Missing activation taps: {canonical - seen}")
            offset += len(images)
            print(f"Analyzed {offset}/{len(forward_indices)} images; tasks={','.join(tasks)}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    if offset != len(forward_indices) or tuple(model.stage_repeats) != spec.training_stage_repeats:
        raise RuntimeError("Sample count or checkpoint repeat counts changed during analysis")
    timings["warmup_sec"] = warmup_sec
    timings["inference_statistics_and_input_io_sec"] = time.perf_counter() - started - warmup_sec
    statistics = summarize(records, cosine_taps) if want_cosine else []
    common = dict(format_version=2, checkpoint=checkpoint_metadata, architecture=asdict(spec),
                  execution_groups={f"stage{i}": [[j + 1 for j in group] for group in stage.execution_groups]
                                    for i, stage in enumerate((m for m in model.features if isinstance(m, RepeatedStage)), 1)},
                  preprocessing=dict(image_size=spec.image_size, crop_pct=VALIDATION_CROP_PCT,
                                     interpolation="bicubic", mean=IMAGENET_MEAN, std=IMAGENET_STD),
                  environment=dict(device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                                   torch_version=str(torch.__version__), slurm_job_id=os.environ.get("SLURM_JOB_ID")),
                  peak_gpu_memory_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else 0)
    result = {}
    for task in tasks:
        target = task_directory(root, task, args.cosine_tap)
        target.mkdir(parents=True, exist_ok=True)
        if args.overwrite:
            clear_previous_plots(target)
            (target / "summary.json").unlink(missing_ok=True)
        samples = cosine_samples if task == "cosine" else activation_samples
        write_json(target / "subset.json", dict(seed=args.seed,
                   visualization_source=args.vis_images if task != "cosine" else None, samples=samples))
        serialize_started = time.perf_counter()
        taps = cosine_taps if task == "cosine" else activation_taps
        task_stats = statistics if task == "cosine" else []
        if task == "cosine":
            with (target / "per_image.csv").open("w", newline="") as handle:
                fields = ("position", "relative_path", "label", "tap", "stage", "pass_index", "block_index",
                          "expanded_layer_index", "normalized_layer_index", "distance", "valid", "invalid_channels")
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(records)
            note = {
                "post_gelu": "Every executed block's post-GELU, pre-GRN 4C features. The paper studies expanded MLP features but does not explicitly specify before/after GRN.",
                "post_grn": "Every executed block's post-GRN, pre-projection 4C features. This is a comparison location; the paper does not explicitly specify before/after GRN.",
                "block_output": "Every executed block's signed post-residual C-channel output.",
            }[args.cosine_tap]
            analysis = [note, f"Computed {len(taps)} unfolded block applications over {len(indices)} images."]
            for stage in sorted({s["stage"] for s in task_stats}):
                valid = [s for s in task_stats if s["stage"] == stage and s["mean"] is not None]
                if valid:
                    low, high = min(valid, key=lambda s: s["mean"]), max(valid, key=lambda s: s["mean"])
                    analysis.append(f"Stage {stage}: distance range {low['mean']:.6f} ({low['name']}) to {high['mean']:.6f} ({high['name']}).")
            if any(s["invalid_samples"] for s in task_stats):
                analysis.append("Some image/layer distances are undefined; inspect valid_samples before interpreting the curve.")
            analysis.append("No distance threshold is used to diagnose feature collapse or task quality.")
        else:
            np.savez_compressed(target / "visualization_features.npz", **arrays)
            note = FEATURE_NOTE
            analysis = [note, f"Rendered {len(visualized)} {args.vis_images} images; no cosine computation was performed for this task."]
        task_timings = dict(timings, serialization_sec=time.perf_counter() - serialize_started)
        summary = dict(common, task=task, status="computed", feature_note=note, taps=taps, statistics=task_stats,
                       sampling=dict(seed=args.seed, samples=len(samples), visualizations=len(visualized) if task != "cosine" else 0,
                                     visualization_source=args.vis_images if task != "cosine" else None,
                                     inference_samples=len(forward_indices), subset_sha256=hashlib.sha256((target / "subset.json").read_bytes()).hexdigest()),
                       computation=dict(precision=args.precision, statistics_dtype="float32", epsilon=EPSILON,
                                        cosine_tap=args.cosine_tap if task == "cosine" else None,
                                        invalid_policy="exclude image/tap if any channel has near-zero or nonfinite norm",
                                        batch_size=args.batch_size, workers=args.workers),
                       analysis=analysis, timings=task_timings, timings_note="Inference is shared across tasks selected in this invocation.", plots=[])
        write_json(target / "summary.json", summary)
        render_started = time.perf_counter()
        summary["plots"] = render_outputs(target, taps, task_stats, arrays, samples, task=task)
        summary["timings"]["plotting_sec"] = time.perf_counter() - render_started
        summary["timings"]["end_to_end_sec"] = time.perf_counter() - PROCESS_STARTED
        summary["status"] = "complete"
        write_json(target / "summary.json", summary)
        result[task] = summary
        print(f"Complete {task}: {target}", flush=True)
        for message in analysis:
            print(message, flush=True)
    return dict(tasks=result)



@torch.inference_mode()
def run_csi(args):
    entered = time.perf_counter()
    if args.batch_size < 1 or args.workers < 0 or args.csi_num_samples < 0:
        raise ValueError("CSI requires positive batch-size, nonnegative workers and csi-num-samples")
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    root = Path(args.output_dir).expanduser().resolve() if args.output_dir else default_output_root(checkpoint_path)
    target = root / "csi"
    if target.exists() and any(target.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Task directory is not empty: {target}; use --overwrite for CSI")
    checkpoint = load_official_checkpoint(checkpoint_path)
    spec = checkpoint_spec(checkpoint, sweep_mode=None)
    model = build_analysis_model(checkpoint, spec)
    identity = dict(path=str(checkpoint_path), weight_key="model", epoch=checkpoint.get("epoch"),
                    num_updates=checkpoint.get("num_updates"), size_bytes=checkpoint_path.stat().st_size,
                    mtime_ns=checkpoint_path.stat().st_mtime_ns)
    if 'analysis_source' in checkpoint:
        identity['source'] = checkpoint['analysis_source']
    del checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 is unsupported on this GPU; use --precision fp32")
    model.to(device).eval()
    full_loader, data_root, available = create_validation_loader(
        argparse.Namespace(data_root=args.data_root, limit_val=0, distributed=False,
                           batch_size=args.batch_size, workers=args.workers, device=device), spec)
    dataset = full_loader.dataset
    if not args.csi_num_samples and spec.num_classes == 1000:
        available_counts = np.bincount(dataset.targets, minlength=spec.num_classes)
        if available != 50000 or not (available_counts == 50).all():
            raise ValueError("Full ImageNet-1K CSI requires 50,000 validation images, 50 per class")
    indices = (list(range(available)) if args.csi_num_samples == 0 else
               balanced_sample_indices(dataset.targets, args.csi_num_samples, args.seed))
    selected_counts = np.bincount([dataset.targets[i] for i in indices], minlength=spec.num_classes)
    if spec.num_classes < 2 or (selected_counts == 0).any():
        raise ValueError("CSI requires at least one image from every configured class, and at least two classes")
    samples = [dict(position=position, dataset_index=index, label=int(dataset.targets[index]),
                    relative_path=str(Path(dataset.samples[index][0]).relative_to(data_root / "val")), visualize=False)
               for position, index in enumerate(indices)]
    loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda",
                        persistent_workers=args.workers > 0)
    del full_loader
    taps = describe_cosine_taps(model)
    for tap in taps:
        tap["feature_location"] = "block_output"
    accumulator = CSIAccumulator(taps, spec.num_classes, device)
    timings = dict(loading_and_sampling_sec=time.perf_counter() - entered)
    offset, warmed, warmup = 0, False, 0.

    def autocast():
        return torch.autocast(device.type, dtype=torch.bfloat16) if args.precision == "bf16" else nullcontext()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with LayerObserver(model, taps, "block_output", accumulator.observe) as capture:
        for batch, (images, targets) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            if not warmed:
                warm_started = time.perf_counter()
                with autocast():
                    for _ in range(2):
                        model.forward_spatial_features(images)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                warmup, warmed = time.perf_counter() - warm_started, True
            accumulator.begin_batch(targets)
            capture.reset()
            with autocast():
                model.forward_spatial_features(images)
            capture.finish()
            accumulator.finish_batch()
            offset += len(images)
            if batch % 20 == 0 or offset == len(indices):
                print(f"CSI: analyzed {offset}/{len(indices)} images, {len(taps)} block positions", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    if offset != len(indices) or tuple(model.stage_repeats) != spec.training_stage_repeats:
        raise RuntimeError("CSI sample count or checkpoint repeat counts changed")
    timings.update(warmup_sec=warmup, inference_statistics_and_input_io_sec=time.perf_counter() - started - warmup)
    started = time.perf_counter()
    arrays, channel_rows, statistics = accumulator.finalize()
    if not np.array_equal(arrays["class_counts"], selected_counts):
        raise RuntimeError("CSI class counts do not match the selected validation set")
    timings["finalize_sec"] = time.perf_counter() - started
    target.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        clear_previous_plots(target)
        (target / "summary.json").unlink(missing_ok=True)
    started = time.perf_counter()
    write_json(target / "subset.json", dict(seed=args.seed, samples=samples))
    with (target / "per_channel.csv").open("w", newline="") as handle:
        fields = ("tap", "stage", "pass_index", "block_index", "expanded_layer_index", "normalized_layer_index",
                  "channel", "valid", "csi", "preferred_class", "mu_max", "mu_rest")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(channel_rows)
    np.savez_compressed(target / "class_statistics.npz", **arrays)
    timings["serialization_sec"] = time.perf_counter() - started
    analysis = [CSI_NOTE, f"CSI computed for {len(taps)} block positions and {len(channel_rows)} channels "
                f"using {len(indices)} images from {spec.num_classes} classes.",
                "Channels without measurable positive response are excluded from distributions, not labeled class-generic.",
                "Low/high CSI describes class preference; it does not establish representation quality or collapse."]
    summary = dict(format_version=2, task="csi", status="computed", checkpoint=identity,
                   architecture=asdict(spec), feature_note=CSI_NOTE, taps=taps, statistics=statistics,
                   execution_groups={f"stage{i}": [[j + 1 for j in group] for group in stage.execution_groups]
                                     for i, stage in enumerate((m for m in model.features if isinstance(m, RepeatedStage)), 1)},
                   preprocessing=dict(image_size=spec.image_size, crop_pct=VALIDATION_CROP_PCT,
                                      interpolation="bicubic", mean=IMAGENET_MEAN, std=IMAGENET_STD),
                   sampling=dict(seed=args.seed, samples=len(indices), available_samples=available,
                                 is_full_validation=len(indices) == available, requested_csi_num_samples=args.csi_num_samples,
                                 classes=spec.num_classes, min_samples_per_class=int(selected_counts.min()),
                                 max_samples_per_class=int(selected_counts.max()), visualizations=0,
                                 subset_sha256=hashlib.sha256((target / "subset.json").read_bytes()).hexdigest()),
                   computation=dict(precision=args.precision, accumulation_dtype="float32", final_statistics_dtype="float64",
                                    activity="spatial_mean(relu(block_output))", activity_convention_paper_specified=False,
                                    epsilon=EPSILON, invalid_policy="undefined CSI for mu_max + mu_rest <= epsilon; reject nonfinite features",
                                    formula="(mu_max - mu_rest) / (mu_max + mu_rest)",
                                    batch_size=args.batch_size, workers=args.workers),
                   environment=dict(device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                                    torch_version=str(torch.__version__), slurm_job_id=os.environ.get("SLURM_JOB_ID")),
                   peak_gpu_memory_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
                   analysis=analysis, timings=timings, plots=[])
    write_json(target / "summary.json", summary)
    started = time.perf_counter()
    summary["plots"] = render_outputs(target, taps, statistics, arrays, samples, task="csi")
    timings["plotting_sec"] = time.perf_counter() - started
    timings["task_sec"] = time.perf_counter() - entered
    summary["status"] = "complete"
    write_json(target / "summary.json", summary)
    for message in analysis:
        print(message, flush=True)
    print(f"Complete CSI: {target}; task time {timings['task_sec']:.2f}s", flush=True)
    return summary


def run(args):
    tasks = selected_tasks(args)
    if args.cosine_tap == 'both' and 'cosine' in tasks:
        result = {}
        for index, location in enumerate(('post_gelu', 'post_grn')):
            child = argparse.Namespace(**vars(args))
            child.cosine_tap = location
            child.tasks = tasks if index == 0 else ['cosine']
            for key, report in run(child)['tasks'].items():
                result[f'cosine_{location}' if key == 'cosine' else key] = report
        return dict(tasks=result)
    if args.render_only:
        return run_feature_tasks(args)
    result = {}
    feature_tasks = [task for task in tasks if task != "csi"]
    if feature_tasks:
        feature_args = argparse.Namespace(**vars(args))
        feature_args.tasks = feature_tasks
        result.update(run_feature_tasks(feature_args)["tasks"])
    if "csi" in tasks:
        result["csi"] = run_csi(args)
    return dict(tasks=result)


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
