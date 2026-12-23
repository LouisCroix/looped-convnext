#!/usr/bin/env python
"""Turn the result files of measure_recognition.py and measure_generator.py into tables and pictures.

    python summarise.py results                # reads results/*.npz, writes the files below into results/

    recognition.csv                    one row per model, feature map and read-out: every statistic of erf/stats.py
    recognition__<model>.png           the maps, one row per stage and one column per pass; the outlined centred square
                                       holds half of the gradient mass
    generator.csv                      one row per model, noise level, target and read-out, with 95% bootstrap intervals
    generator_contrasts.csv            paired contrasts: A50 of pass k over pass 1, A50 of a k-pass output over the full
                                       output, and output A50 at each noise level minus the lowest one
    generator__<model>__t<t>.png       maps of the probe nearest to the middle, one column per target

Areas are percentages of the image (or of the 32 x 32 latent grid); a uniform field gives 50%.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from erf import heatmap, stats, storage


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()})
    print(f"{path}: {len(rows)} rows")


def recognition(files, out, tile):
    table = []
    for f in files:
        meta, maps, _ = storage.load(f)
        size, rows = meta["image_size"], {}
        for key, e in meta["maps"].items():
            c = (stats.cell_centre(e["grid"] // 2, size, e["grid"]),) * 2
            d = stats.describe(maps[key], c, size // e["grid"])
            row = dict(model=meta["model"], tap=e["tap"], stage=e["stage"], pass_index=e["pass_index"], readout=e["readout"],
                       grid=e["grid"], n=meta["n"])
            row.update({k if k.startswith("sigma") else k + "_pct": v if k.startswith("sigma") else 100 * v
                        for k, v in d.items()})
            table.append(row)
            if e["readout"] == "sum":
                sq = d["centred_square_50"]
                area = 100 * d["smallest_share_50"]
                digits = 1 if area >= 1 else 2
                text = f"half mass: area {area:.{digits}f}%, square {100 * sq:.{digits}f}%"
                label = f"stage {e['stage']}" if e["stage"] else "patch tokens"
                rows.setdefault(label, []).append((f"pass {e['pass_index']}", heatmap.tile(maps[key], tile, c, sq), text))
        if rows:
            path = out / f"recognition__{meta['model']}.png"
            heatmap.sheet(list(rows.items()), path, size=tile)
            print(path)
    write_csv(out / "recognition.csv", table)


def generator(files, out, tile):
    table, store = [], {}
    for f in files:
        meta, maps, draws = storage.load(f)
        shown = []
        for key, e in meta["maps"].items():
            row = dict(model=meta["model"], step=meta["step"], t=meta["t"], target=e["target"], readout=e["readout"],
                       passes=e["passes"], target_cells=e["target_cells"], n=meta["n"], probes=len(e["centres"]))
            for s in stats.FIELD_STATS:
                name, unit = (s, 1.0) if s == "sigma" else (s + "_pct", 100.0)
                lo, hi = stats.interval(draws[key][s])
                row.update({name: unit * e["point"][s], name + "_lo": unit * lo, name + "_hi": unit * hi})
            table.append(row)
            store[(meta["model"], e["readout"], meta["t"], e["target"])] = (e["point"], draws[key], meta["inputs_id"])
            if e["readout"] == "sum":
                c = np.array(e["centres"])
                p = int(np.argmin(((c - maps[key].shape[-1] / 2) ** 2).sum(1)))
                shown.append((e["target"], heatmap.tile(maps[key][p], tile), f"A50 {row['A50_pct']:.1f}% (all probes)"))
        if shown:
            path = out / f"{Path(f).stem}.png"
            heatmap.sheet([(f"t = {meta['t']:g}", shown)], path, size=tile)
            print(path)
    write_csv(out / "generator.csv", table)

    contrasts, unpaired = [], set()

    def contrast(model, readout, stat, a, b, how):
        (pa, da, ia), (pb, db, ib) = store[(model, readout) + a], store[(model, readout) + b]
        if len(da[stat]) != len(db[stat]) or ia != ib:
            unpaired.add((model, a, b))                  # not measured on the same inputs: no paired contrast
            return
        ratio = how == "ratio"
        value = pa[stat] / pb[stat] if ratio else 100 * (pa[stat] - pb[stat])
        lo, hi = stats.interval(da[stat] / db[stat] if ratio else 100 * (da[stat] - db[stat]))
        contrasts.append(dict(model=model, readout=readout, statistic=stat, how=how if ratio else "difference, points",
                              t=a[0], target=a[1], reference_t=b[0], reference_target=b[1], value=value, lo=lo, hi=hi))

    for model, readout, t, target in store:
        for stat in ("A50", "A50_without_own_cell"):
            if target.startswith("pass") and target != "pass1" and (model, readout, t, "pass1") in store:
                contrast(model, readout, stat, (t, target), (t, "pass1"), "ratio")
            if target.startswith("output") and target != "output" and (model, readout, t, "output") in store:
                contrast(model, readout, stat, (t, target), (t, "output"), "ratio")
            if target == "output":
                low = min(k[2] for k in store if k[0] == model and k[1] == readout and k[3] == "output")
                if t != low:
                    contrast(model, readout, stat, (t, target), (low, target), "difference")
    for model, a, b in sorted(unpaired):
        print(f"no contrast for {model}: {a[1]} at t = {a[0]:g} and {b[1]} at t = {b[0]:g} used different images, noise or "
              f"bootstrap draws")
    write_csv(out / "generator_contrasts.csv", contrasts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="?", default="results", help="folder with the .npz files")
    p.add_argument("--out", default=None, help="where to write (default: the same folder)")
    p.add_argument("--tile", type=int, default=224, help="side of a heat map in the PNG files")
    a = p.parse_args()
    src, out = Path(a.results), Path(a.out or a.results)
    rec, gen = sorted(src.glob("recognition__*.npz")), sorted(src.glob("generator__*.npz"))
    if not rec and not gen:
        raise SystemExit(f"no result files in {src}")
    out.mkdir(parents=True, exist_ok=True)
    if rec:
        recognition(rec, out, a.tile)
    if gen:
        generator(gen, out, a.tile)


if __name__ == "__main__":
    main()
