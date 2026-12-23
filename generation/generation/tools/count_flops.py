"""Parameters and GFLOPs per network call of the models, as printed in the paper's generation table.

    python tools/count_flops.py                                 # every model of models.json, checked against that file
    python tools/count_flops.py --model HC-H-3x4 --loops 1 2 3 4  # cost of stopping the loop early

GFLOPs are multiply-accumulate operations / 1e9 for one 32x32x4 latent without guidance (guidance doubles them); see
looped_gen/utils.py. Needs no weights and runs on the CPU. Writes a CSV with --csv.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from looped_gen import CHECKPOINTS, CONFIGS, build_model, count_macs, count_params  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", nargs="+", default=list(CONFIGS), choices=CHECKPOINTS, metavar="NAME")
    p.add_argument("--loops", type=int, nargs="+", default=[None], help="numbers of passes (default: as trained)")
    p.add_argument("--csv", help="also write the rows to this file")
    a = p.parse_args()
    table = json.loads((ROOT / "models.json").read_text())
    rows = []
    print(f"{'model':14s} {'passes':>6s} {'parameters':>12s} {'GFLOPs':>8s}")
    for name in a.model:
        model = build_model(name)
        for loops in a.loops:
            row = dict(model=name, passes=loops or model.loops, parameters=count_params(model),
                       gflops=round(count_macs(model, loops) / 1e9, 3))
            rows.append(row)
            print(f"{name:14s} {row['passes']:6d} {row['parameters']:12d} {row['gflops']:8.3f}", flush=True)
            if loops is None:
                ref = table[name]
                assert ref["params"] == row["parameters"] and abs(ref["gflops"] - row["gflops"]) < 0.006, (name, ref["gflops"])
    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
