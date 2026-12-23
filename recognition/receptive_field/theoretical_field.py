#!/usr/bin/env python
"""Theoretical receptive field per loop pass: how many cells or pixels can reach the centre cell at all. No weights needed.

    python theoretical_field.py --depths 2 2 6 2 --passes 6        # self-supervised ConvNeXt of the paper
    python theoretical_field.py --depths 3 3 3 1 --passes 5        # supervised ConvNeXt
    python theoretical_field.py --vit --depths 8 --passes 6        # looped ViT, 14 x 14 patches

Only the convolution path is followed (see erf/theory.py for what that leaves out).
"""
import argparse
import csv
from pathlib import Path

from erf import heatmap, theory


def table(depths, passes, vit=False, image_size=224):
    """-> rows (dicts), {(stage, pass): mask in pixels}"""
    rows, masks = [], {}
    for stage in ([0] if vit else range(1, len(depths) + 1)):
        for p in range(1, passes + 1):
            stride = 16 if vit else 4 * 2 ** (stage - 1)
            grid = image_size // stride
            m = theory.expand(theory.vit_support(depths[0] * p, grid), stride) if vit else \
                theory.convnext_support(depths, passes, stage, p, image_size)
            masks[(stage, p)] = m
            cells = theory.side(m) // stride
            rows.append(dict(stage=stage, pass_index=p, grid=grid, cells_per_side=cells, image_pct=100 * float(m.mean())))
    return rows, masks


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--depths", type=int, nargs="+", default=[2, 2, 6, 2], help="blocks per stage (one number with --vit)")
    p.add_argument("--passes", type=int, default=6)
    p.add_argument("--vit", action="store_true")
    p.add_argument("--out", default=None, help="folder for theoretical.csv and theoretical.png (default: print only)")
    a = p.parse_args()
    rows, masks = table(a.depths, a.passes, a.vit)
    for r in rows:
        print(f"{'stage ' + str(r['stage']) if r['stage'] else 'ViT'}  pass {r['pass_index']}: {r['cells_per_side']:3d} of "
              f"{r['grid']} cells a side, {r['image_pct']:6.2f}% of the image")
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "theoretical.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        sheet = {}
        for r in rows:
            sheet.setdefault(f"stage {r['stage']}" if r["stage"] else "ViT", []).append(
                (f"pass {r['pass_index']}", heatmap.tile(masks[(r["stage"], r["pass_index"])], 112, power=1.0),
                 f"{r['cells_per_side']} of {r['grid']} cells"))
        heatmap.sheet(list(sheet.items()), out / "theoretical.png", size=112)
        print("wrote", out / "theoretical.csv", "and", out / "theoretical.png")


if __name__ == "__main__":
    main()
