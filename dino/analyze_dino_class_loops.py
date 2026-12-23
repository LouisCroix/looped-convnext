"""Class-wise ImageNet kNN and bilateral PC1 stability for frozen DINO teachers."""
import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from torchvision.models import ResNet50_Weights

import analyze_dino_loop_matches as match
import analyze_looped_dino_pca as spatial
import imagenet_recurrent_cnn_dino as dino


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("conv-checkpoint", "vit-checkpoint", "data-root", "output-dir"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--passes", type=int, nargs="+", default=[1, 3, 6, 8])
    p.add_argument("--batch-size", dest="eval_batch_size", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--amp-dtype", choices=["float32", "bfloat16"], default="float32")
    p.add_argument("--knn-k", type=int, default=20)
    p.add_argument("--knn-train-limit", type=int, default=0)
    p.add_argument(
        "--reuse-iou", type=Path, help="Load validated IoU caches. Never recompute masks."
    )
    p.add_argument(
        "--export-loop-sweep",
        action="store_true",
        help="Write Loop Eval files from the same predictions",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--query-chunk", type=int, default=256)
    p.add_argument("--bank-chunk", type=int, default=16384)
    p.set_defaults(world_size=1, knn_val_limit=0, knn_temperature=0.07)
    a = p.parse_args(argv)
    if not {6, 8}.issubset(a.passes) or min(a.passes) < 1 or len(set(a.passes)) != len(a.passes):
        p.error("Use distinct positive depths including 6 and 8")
    if (
        min(a.eval_batch_size, a.knn_k, a.query_chunk, a.bank_chunk) < 1
        or min(a.workers, a.seed, a.knn_train_limit) < 0
    ):
        p.error("Invalid batch size, k, seed, train limit or worker count")
    if a.device == "cpu":
        a.amp_dtype = "float32"
    return a


def make_pairs(labels, seed):
    rng = np.random.default_rng(seed)
    pairs = []
    for label in np.unique(labels):
        ids = rng.permutation(np.flatnonzero(labels == label))
        if len(ids) % 2:
            raise ValueError(f"Class {label} has an odd number of images")
        pairs.extend(ids.reshape(-1, 2))
    return np.array(pairs)


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def cached(path, fn):
    if not path.exists():
        values = fn()
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, values)
        tmp.replace(path)
    return np.load(path, allow_pickle=False)


def compute_iou(a, kind, model, spec, paths, pairs):
    # Bound host memory, preserving the same FP32 pairwise PCA as the manifest sweep.
    cfg = argparse.Namespace(
        passes=[6, 8], device=a.device, workers=a.workers, batch_size=min(64, a.eval_batch_size)
    )
    results = []
    for start in range(0, len(pairs), 1024):
        ids = pairs[start : start + 1024].ravel()
        first, second = match.collect_maps(
            kind,
            model,
            spec,
            torch.utils.data.DataLoader(
                match.ManifestImages([paths[i] for i in ids]),
                batch_size=cfg.batch_size,
                num_workers=cfg.workers,
                pin_memory=a.device == "cuda",
            ),
            cfg,
        )
        for i in range(0, len(ids), 2):
            result = match.bilateral_iou(
                match.pair_pc1(first[i : i + 2]), match.pair_pc1(second[i : i + 2])
            )
            results.append([result[k] for k in ("positive", "negative", "miou", "pc1_dot")])
        del first, second
        print(f"{kind} IoU {len(results)}/{len(pairs)}", flush=True)
    return np.array(results)


def correlations(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return dict(pearson=None, spearman=None)
    return dict(pearson=float(pearsonr(x, y)[0]), spearman=float(spearmanr(x, y)[0]))


def summarize(rows, kind, passes):
    def column(field):
        return np.array([r[f"{kind}_{field}"] for r in rows])

    result = {}
    for r in passes:
        result[str(r)] = {k: float(column(f"{k}_{r}").mean()) for k in ("top1", "top5")}
    for end in passes:
        if end == 6:
            continue
        a, b = sorted([6, end])
        delta = column(f"delta_{a}_{b}")
        order = np.argsort(delta)

        def rank(indices):
            return [
                dict(id=rows[i]["id"], name=rows[i]["name"], delta_pp=float(delta[i]))
                for i in indices
            ]

        result[f"{a}_to_{b}"] = dict(
            improved=int(sum(delta > 0)),
            declined=int(sum(delta < 0)),
            unchanged=int(sum(delta == 0)),
            mean_delta_pp=float(delta.mean()),
            largest_drops=rank([i for i in order if delta[i] < 0][:20]),
            largest_gains=rank([i for i in order[::-1] if delta[i] > 0][:20]),
        )
    iou = column("miou")
    delta = column("delta_6_8")
    result["class_stability"] = dict(
        mean=float(iou.mean()),
        median=float(np.median(iou)),
        correlation_with_delta=correlations(iou, delta),
        correlation_with_abs_delta=correlations(iou, abs(delta)),
    )
    return result


# Explicit subsets in torchvision's zero-based ImageNet order.
GROUPS = dict(
    dogs=range(151, 269),
    birds=[*range(7, 25), *range(80, 101), *range(127, 147)],
    primates=range(365, 385),
    cats=range(281, 294),
    snakes=range(52, 69),
    vehicles=[407, 436, 468, 511, 555, 569, 609, 627, 656, 661, 705, 717, 751, 779, 817],
    clothing=[399, 411, 433, 457, 474, 501, 578, 617, 655, 735, 834, 841, 906],
)


def aggregate(a, labels, names, paths, pairs, predictions, masks):
    out = a.output_dir
    rows = []
    pair_labels = labels[pairs[:, 0]]
    for label in np.unique(labels):
        select = labels == label
        row = dict(id=int(label), name=names[label], images=int(select.sum()))
        for kind, preds in predictions.items():
            for r, pred in preds.items():
                correct = pred[select] == label
                row[f"{kind}_top1_{r}"] = 100 * float(correct[:, 0].mean())
                row[f"{kind}_top5_{r}"] = 100 * float(correct.any(1).mean())
            for r in a.passes:
                if r != 6:
                    u, v = sorted([6, r])
                    row[f"{kind}_delta_{u}_{v}"] = row[f"{kind}_top1_{v}"] - row[f"{kind}_top1_{u}"]
            row[f"{kind}_miou"] = float(masks[kind][pair_labels == label, 2].mean())
        row["conv_minus_vit_miou"] = row["conv_miou"] - row["vit_miou"]
        row["conv_minus_vit_delta_pp"] = row["conv_delta_6_8"] - row["vit_delta_6_8"]
        rows.append(row)
    write_csv(out / "classes.csv", rows)
    summary = {k: summarize(rows, k, a.passes) for k in predictions}
    for kind, values in masks.items():
        x = values[:, 2]
        summary[kind]["pair_stability"] = dict(
            mean=float(x.mean()),
            median=float(np.median(x)),
            std=float(x.std()),
            fraction_gt_0_8=float((x > 0.8).mean()),
        )
    for unit, gaps in [
        ("pairs", masks["conv"][:, 2] - masks["vit"][:, 2]),
        ("classes", np.array([r["conv_minus_vit_miou"] for r in rows])),
    ]:
        summary[unit] = dict(
            count=len(gaps),
            conv_wins=int(sum(gaps > 1e-12)),
            vit_wins=int(sum(gaps < -1e-12)),
            ties=int(sum(abs(gaps) <= 1e-12)),
        )
    if len(rows) == 1000:
        groups = []
        for group, ids in GROUPS.items():
            selected = [r for r in rows if r["id"] in ids]
            groups.append(
                dict(
                    group=group,
                    classes=len(selected),
                    **{
                        field: float(np.mean([r[field] for r in selected]))
                        for field in rows[0]
                        if field not in ("id", "name", "images")
                    },
                )
            )
        write_csv(out / "groups.csv", groups)
    pair_rows = []
    for i, (u, v) in enumerate(pairs):
        entry = dict(id=int(labels[u]), source=paths[u], target=paths[v])
        for kind, values in masks.items():
            entry.update(
                {
                    kind + "_" + key: value
                    for key, value in zip(("positive", "negative", "miou", "pc1_dot"), values[i])
                }
            )
        pair_rows.append(entry)
    write_csv(out / "pairs.csv", pair_rows)
    spatial.write_json(out / "report.json", summary)


def reuse_iou(folder, cfg, labels, pairs):
    old = json.loads((folder / "config.json").read_text())
    for key in ("seed", "paths", "checkpoints"):
        if old[key] != cfg[key]:
            raise ValueError(f"IoU cache mismatch: {key}")
    if not np.array_equal(np.load(folder / "targets.npy"), labels):
        raise ValueError("IoU cache mismatch: validation labels")
    with (folder / "pairs.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(pairs) or any(
        (row["source"], row["target"]) != (cfg["paths"][i], cfg["paths"][j])
        for row, (i, j) in zip(rows, pairs)
    ):
        raise ValueError("IoU cache mismatch: pair order")
    masks = {}
    for kind in ("conv", "vit"):
        values = np.load(folder / f"{kind}_iou.npy")
        if (
            values.shape != (len(pairs), 4)
            or not np.isfinite(values).all()
            or not np.array_equal(values[:, 2], [float(row[kind + "_miou"]) for row in rows])
        ):
            raise ValueError(f"Invalid {kind} IoU cache")
        masks[kind] = values
    print(f"Reusing {len(pairs)} pairs from {folder}", flush=True)
    return masks


def export_sweep(a, kind, spec, source, records):
    sweep = match.sweep
    if kind == "conv":
        mode = "all"
        training = sweep.loop.training_sweep_repeats(spec, mode)
        architecture = dict(training_stage_repeats=list(spec.training_stage_repeats))
        fields = tuple(f"stage{i}_repeats" for i in range(1, 5))
    else:
        mode, training, architecture, fields = "vit", spec.training_repeats, asdict(spec), ()
    metadata = sweep.sweep_metadata(a, source, mode, architecture, sorted(a.passes))
    sweep.save_sweep(
        a.output_dir / f"{mode}_knn_loop_sweep", records, metadata, training, mode, fields
    )


def main(argv=None):
    a = parse_args(argv)
    datasets = dino.knn_datasets(a)
    val = datasets[1]
    paths = [p for p, _ in val.samples]
    labels = np.asarray(val.targets)
    pairs = make_pairs(labels, a.seed)
    names = {i: n for n, i in val.class_to_idx.items()}
    if len(names) == 1000:
        if sorted(names) != list(range(1000)) or not np.all(np.bincount(labels) == 50):
            raise ValueError("Expected 50 validation images per ImageNet class")
        names = dict(enumerate(ResNet50_Weights.DEFAULT.meta["categories"]))
    out = a.output_dir
    cfg = {k: str(v) for k, v in vars(a).items() if k != "resume"}
    cfg.update(
        val_images=len(paths),
        train_images=len(datasets[0]),
        paths=paths,
        checkpoints=[spatial.sha256(p) for p in (a.conv_checkpoint, a.vit_checkpoint)],
    )
    masks = reuse_iou(a.reuse_iou, cfg, labels, pairs) if a.reuse_iou else {}
    out.mkdir(parents=True, exist_ok=a.resume)
    config = out / "config.json"
    if config.exists():
        if json.loads(config.read_text()) != cfg:
            raise ValueError("Resume settings differ. Use a fresh output directory.")
    elif any(out.iterdir()):
        raise ValueError("Missing config.json in nonempty output directory")
    else:
        spatial.write_json(config, cfg)
    np.save(out / "targets.npy", labels)
    predictions = {}
    device = torch.device(a.device)
    for kind in ("conv", "vit"):
        teacher, spec, source, _ = match.sweep.build_teacher(
            getattr(a, kind + "_checkpoint"), "vit" if kind == "vit" else "all"
        )
        teacher.to(device)
        predictions[kind] = {}
        records = []
        for r in a.passes:
            match.set_depth(kind, teacher.backbone, spec, r)
            print(f"{kind} kNN pass {r}", flush=True)

            def predict():
                start = time.monotonic()
                metrics = dino.evaluate_knn(
                    a, teacher, device, 0, datasets, return_predictions=True
                )
                pred = metrics.pop("predictions")
                if a.export_loop_sweep:
                    stage_counts = {}
                    if kind == "conv":
                        stage_counts = {
                            f"stage{i}_repeats": n
                            for i, n in enumerate(teacher.backbone.stage_repeats, 1)
                        }
                    spatial.write_json(
                        out / f"{kind}_metrics_{r}.json",
                        dict(
                            repeats=r,
                            **stage_counts,
                            block_applications=teacher.backbone.block_applications,
                            **metrics,
                            elapsed_sec=time.monotonic() - start,
                        ),
                    )
                print(metrics, flush=True)
                return pred.numpy()

            predictions[kind][r] = cached(out / f"{kind}_top5_{r}.npy", predict)
            if a.export_loop_sweep:
                records.append(json.loads((out / f"{kind}_metrics_{r}.json").read_text()))
        if a.export_loop_sweep:
            export_sweep(a, kind, spec, source, records)
        if a.reuse_iou:
            np.save(out / f"{kind}_iou.npy", masks[kind])
        else:
            masks[kind] = cached(
                out / f"{kind}_iou.npy",
                lambda: compute_iou(a, kind, teacher.backbone, spec, paths, pairs),
            )
        del teacher
    aggregate(a, labels, names, paths, pairs, predictions, masks)
    print("Saved", out.resolve(), flush=True)


if __name__ == "__main__":
    main()
