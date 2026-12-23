"""Compare final DINO patch correspondences at different inference depths."""
import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import analyze_dino_final_features as final
import analyze_looped_dino_pca as spatial
import imagenet_recurrent_cnn_dino_loop_eval as sweep


# ImageNet val paths and the paper's foreground sign at training depth (Conv, ViT).
EXAMPLES = {
    "tshirt": ("610/val_00042641.JPEG", "610/val_00037834.JPEG", "+-"),
    "hummingbird": ("95/val_00021882.JPEG", "95/val_00020369.JPEG", "--"),
}
MODELS = {"conv": "Looped ConvNeXt", "vit": "Looped ViT-5"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for kind in MODELS:
        p.add_argument("--" + kind + "-checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("data/imagenet"))
    p.add_argument(
        "--example",
        choices=EXAMPLES,
        action="append",
        help="Repeat to select paper examples. Defaults to both if no input is given.",
    )
    p.add_argument(
        "--pair",
        nargs=2,
        type=Path,
        action="append",
        metavar=("SOURCE", "TARGET"),
        help="Two local files. Repeat for multiple custom pairs.",
    )
    p.add_argument(
        "--reference-signs",
        choices=["++", "+-", "-+", "--"],
        default="++",
        help="Custom pairs only, Conv then ViT. Use --reference-signs=-- for two negatives.",
    )
    p.add_argument(
        "--iou-manifest",
        type=Path,
        help="Compute bilateral mask IoU only for subset.json pairs, without plotting",
    )
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--passes", type=int, nargs="+")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--nms-radius", type=float, default=2.0)
    p.add_argument("--max-matches", type=int, default=20)
    p.add_argument("--display-matches", type=int, default=2)
    args = p.parse_args(argv)
    if args.iou_manifest:
        if args.pair or args.example:
            p.error("--iou-manifest cannot be combined with --pair or --example")
        args.passes = args.passes or [6, 8]
        if len(args.passes) != 2 or args.batch_size < 1 or args.workers < 0:
            p.error("IoU mode requires two depths, positive batch size and nonnegative workers")
    args.passes = args.passes or [1, 3, 6, 8]
    if min(args.passes) < 1 or len(set(args.passes)) != len(args.passes):
        p.error("passes must be distinct positive integers")
    if not 0 <= args.nms_radius < np.inf or not 1 <= args.display_matches <= args.max_matches:
        p.error("require a nonnegative finite radius and 1 <= display-matches <= max-matches")
    args.foreground_side = "both"
    args.tasks = ["patch_matching"]
    return args


def inputs(args):
    examples = args.example or ([] if args.pair else list(EXAMPLES))
    for name in dict.fromkeys(examples):
        a, b, signs = EXAMPLES[name]
        yield name, [args.data_root / "val" / a, args.data_root / "val" / b], signs
    for i, paths in enumerate(args.pair or []):
        yield f"pair{i:03d}", paths, args.reference_signs


def aligned_side(component, reference, sign):
    # Only the orientation of the feature axis is aligned. Never reuse a spatial mask.
    dot = float(component @ reference)
    return ("positive" if (dot >= 0) == (sign == "+") else "negative"), dot


def matches(arrays, side, selected=True):
    links = np.column_stack([arrays[f"{side}_{e}_indices"] for e in ("source", "target")])
    return links[arrays[side + "_selected"]] if selected else links


def masks(arrays, side):
    return np.stack([arrays[f"{side}_{e}_mask"] for e in ("source", "target")])


def consistency(arrays, side, reference, ref_side):
    a, b = masks(arrays, side), masks(reference, ref_side)
    links = set(map(tuple, matches(arrays, side, False)))
    baseline = set(map(tuple, matches(reference, ref_side, False)))
    union = int((a | b).sum())
    return dict(
        mask_iou=float((a & b).sum() / union) if union else None,
        exact_matches_retained=len(links & baseline),
        reference_matches=len(baseline),
        retained_fraction=len(links & baseline) / len(baseline) if baseline else None,
    )


@torch.inference_mode()
def evaluate(kind, images, sign, model, spec, args, folder):
    vit = kind == "vit"
    training = spec.training_repeats if vit else sweep.loop.training_sweep_repeats(spec, "all")
    if max(args.passes) > 2 * training:
        raise ValueError(f"{kind}: supported range is 1 to {2*training}")
    results = {}
    records = {}
    for r in dict.fromkeys([training, *args.passes]):
        set_depth(kind, model, spec, r)
        _, features = final.final_features(model, kind, images, True)
        arrays, info = final.pair_analysis(*features.cpu().numpy(), args)
        if r == training:
            reference = arrays
            ref_side = "positive" if sign == "+" else "negative"
        side, dot = aligned_side(arrays["pc1_component"], reference["pc1_component"], sign)
        records[r] = dict(
            side=side,
            pc1_dot=dot,
            grid=list(features.shape[1:3]),
            sides=info["sides"],
            **consistency(arrays, side, reference, ref_side),
        )
        results[r] = arrays, side
        np.savez_compressed(folder / f"{kind}_pass{r}.npz", **arrays)
        print(folder.name, kind, r, side, len(matches(arrays, side)), "matches", flush=True)
    return results, dict(training_passes=training, reference_side=ref_side, passes=records)


def draw(ax, pixels, arrays, side, cap, plt):
    import matplotlib.patheffects as pe

    mask = masks(arrays, side)
    n = mask.shape[1]
    visible = np.stack(
        [np.asarray(Image.fromarray(m).resize((224, 224), Image.Resampling.NEAREST)) for m in mask]
    )
    pair = (pixels * np.where(visible[..., None], 1.0, 0.20)).astype(np.uint8)
    ax.imshow(np.hstack(pair), extent=(0, 2, 1, 0))
    ax.axvline(1, color="white", lw=1)
    links = matches(arrays, side)[:cap]
    for k, (u, v) in enumerate(links):
        color = ["#00EEFF", "#FFCF25", "#FF6CB9", "#B2FF61"][k] if k < 4 else plt.cm.tab20(k % 20)
        ax.plot(
            [(u % n + 0.5) / n, 1 + (v % n + 0.5) / n],
            [(u // n + 0.5) / n, (v // n + 0.5) / n],
            "-o",
            color=color,
            lw=1.25,
            ms=4,
            mec="white",
            mew=0.6,
            path_effects=[pe.Stroke(linewidth=2.1, foreground="#101820"), pe.Normal()],
        )
    if not len(links):
        ax.text(1, 0.5, "No matches", ha="center", color="white", backgroundcolor="black")
    ax.axis("off")


def render(folder, pixels, results, args, both):
    plt = spatial.pyplot()
    rows = [(kind, flip) for kind in MODELS for flip in range(2 if both else 1)]
    fig, axes = plt.subplots(
        len(rows),
        len(args.passes),
        squeeze=False,
        figsize=(3.6 * len(args.passes), 1.85 * len(rows)),
    )
    for row, (kind, flip) in enumerate(rows):
        for col, r in enumerate(args.passes):
            arrays, side = results[kind][r]
            if flip:
                side = "negative" if side == "positive" else "positive"
            ax = axes[row, col]
            draw(ax, pixels, arrays, side, args.max_matches if both else args.display_matches, plt)
            if not row:
                ax.set_title(f"Pass {r}", weight="bold")
            if not col:
                label = MODELS[kind] + (("\nOpposite" if flip else "\nAligned") if both else "")
                ax.text(
                    -0.03,
                    0.5,
                    label,
                    ha="right",
                    va="center",
                    weight="bold",
                    transform=ax.transAxes,
                    color="#0072B2" if kind == "conv" else "#D34C40",
                )
    fig.subplots_adjust(wspace=0.035, hspace=0.04, left=0.01, right=0.99, top=0.98, bottom=0.01)
    spatial.save_figure(fig, folder / ("both_sides" if both else "matches"), plt)


class ManifestImages(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.transform = spatial.transform(224)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as im:
            return self.transform(im.convert("RGB"))


def manifest_pairs(path, root):
    entries = json.loads(path.read_text())["pairs"]
    if not entries:
        raise ValueError("Empty pair manifest")
    indices = {}
    pairs = []
    for entry in entries:
        pair = []
        for end in ("source", "target"):
            image = root / "val" / entry[end]["path"]
            pair.append(indices.setdefault(image, len(indices)))
        pairs.append(pair)
    return list(indices), pairs


def bilateral_iou(reference, current):
    """Pool pixels across the pair, then average the two sign-specific IoUs."""
    ref_axis, ref_scores = reference
    axis, scores = current
    dot = float(ref_axis @ axis)
    if dot < 0:
        scores = -scores
    sides = []
    for sign in (1, -1):
        a, b = sign * ref_scores > 0, sign * scores > 0
        union = int((a | b).sum())
        if not union:
            raise ValueError("Undefined IoU for empty PC1 side")
        sides.append(float((a & b).sum() / union))
    return dict(pc1_dot=dot, positive=sides[0], negative=sides[1], miou=sum(sides) / 2)


def pair_pc1(features):
    pca = spatial.fit_pca(features)
    if not pca["rank"]:
        raise ValueError("Cannot compute PC1 for constant features")
    return pca["components"][:, 0], spatial.project(features, pca)[..., 0]


def set_depth(kind, model, spec, r):
    if kind == "vit":
        sweep.vit_loop.set_eval_repeats(model, spec, r)
    else:
        sweep.loop.set_sweep_repeats(model, spec, r, "all")


@torch.inference_mode()
def collect_maps(kind, model, spec, loader, args):
    # Keep just one backbone's two sets of spatial maps in host RAM.
    maps = {}
    offset = 0
    for batch in loader:
        images = batch.to(args.device, non_blocking=True)
        for r in args.passes:
            set_depth(kind, model, spec, r)
            _, features = final.final_features(model, kind, images, True)
            if r not in maps:
                maps[r] = np.empty((len(loader.dataset), *features.shape[1:]), np.float32)
            maps[r][offset : offset + len(batch)] = features.cpu().numpy()
        offset += len(batch)
        print(f"{kind}: {offset}/{len(loader.dataset)} images", flush=True)
    return list(maps.values())


def run_iou(args, models, metadata, paths, pairs):
    loader = torch.utils.data.DataLoader(
        ManifestImages(paths),
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=torch.device(args.device).type == "cuda",
    )
    rows = [
        dict(pair=f"pair{i:03d}", source=str(paths[a]), target=str(paths[b]))
        for i, (a, b) in enumerate(pairs)
    ]
    scores = {}
    for kind, (model, spec) in models.items():
        first, second = collect_maps(kind, model, spec, loader, args)
        for row, indices in zip(rows, pairs):
            result = bilateral_iou(pair_pc1(first[indices]), pair_pc1(second[indices]))
            row.update({f"{kind}_{key}": value for key, value in result.items()})
        del first, second
        scores[kind] = np.array([row[kind + "_miou"] for row in rows])
    diff = scores["conv"] - scores["vit"]
    for row, gap in zip(rows, diff):
        row["conv_minus_vit"] = float(gap)
    with (args.output_dir / "pairs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for kind, values in scores.items():
        wins = diff > 1e-12 if kind == "conv" else diff < -1e-12
        summary[kind] = dict(
            mean=float(values.mean()),
            median=float(np.median(values)),
            std=float(values.std()),
            fraction_gt_0_8=float((values > 0.8).mean()),
            wins=int(wins.sum()),
            win_rate=float(wins.mean()),
        )
    summary["ties"] = int((abs(diff) <= 1e-12).sum())
    summary["mean_conv_minus_vit"] = float(diff.mean())
    report = dict(
        models=metadata,
        passes=args.passes,
        device=args.device,
        manifest=str(args.iou_manifest.resolve()),
        images=len(paths),
        pairs=len(pairs),
        metric="Mean of positive and negative IoUs per pair, PC1 dot-product alignment",
        summary=summary,
    )
    spatial.write_json(args.output_dir / "report.json", report)
    print(json.dumps(summary, indent=2))
    print("Saved", args.output_dir.resolve())


def main(argv=None):
    args = parse_args(argv)
    if args.iou_manifest:
        paths, pairs = manifest_pairs(args.iou_manifest, args.data_root)
    else:
        pairs = list(inputs(args))
        paths = [path for _, files, _ in pairs for path in files]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    models = {}
    metadata = {}
    for kind in MODELS:
        teacher, spec, source, _ = sweep.build_teacher(
            getattr(args, kind + "_checkpoint"), "vit" if kind == "vit" else "all"
        )
        models[kind] = teacher.backbone.to(args.device), spec
        metadata[kind] = dict(source=source, spec=asdict(spec))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    if args.iou_manifest:
        return run_iou(args, models, metadata, paths, pairs)
    transform = spatial.transform(224)
    report = dict(
        models=metadata,
        passes=args.passes,
        device=args.device,
        nms_radius=args.nms_radius,
        max_matches=args.max_matches,
        display_matches=args.display_matches,
        pairs={},
    )
    for name, paths, signs in pairs:
        folder = out / name
        folder.mkdir()
        tensors = []
        for path in paths:
            with Image.open(path) as im:
                tensors.append(transform(im.convert("RGB")))
        batch = torch.stack(tensors)
        pixels = (
            np.rint(255 * (batch.permute(0, 2, 3, 1).numpy() * spatial.STD + spatial.MEAN))
            .clip(0, 255)
            .astype("uint8")
        )
        np.save(folder / "inputs.npy", pixels)
        results = {}
        record = dict(paths=[str(p.resolve()) for p in paths])
        for kind, sign in zip(MODELS, signs):
            results[kind], record[kind] = evaluate(
                kind, batch.to(args.device), sign, *models[kind], args, folder
            )
        for both in [False, True]:
            render(folder, pixels, results, args, both)
        report["pairs"][name] = record
    spatial.write_json(out / "report.json", report)
    print("Saved", out.resolve())


if __name__ == "__main__":
    main()
