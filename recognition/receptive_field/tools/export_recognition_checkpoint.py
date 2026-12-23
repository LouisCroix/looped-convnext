#!/usr/bin/env python
"""Turn a checkpoint of a looped recognition model into a small file that holds only the network.

    python tools/export_recognition_checkpoint.py TRAINING_CHECKPOINT --out convnext_t_3331_x5.pt

Training checkpoints store every option of the run: folders, user names, experiment-tracker fields. They also hold the
optimiser and random-number states. The new file is a dictionary with

    format         name of this layout
    kind           "classifier" or "dino"
    architecture   the entries that define the network (list in erf/checkpoints.py), nothing else
    model          the weights: EMA weights of a classifier, teacher backbone of a DINO run

It opens with PyTorch's safe loader and is read by measure_recognition.py. Everything in the new file except the weight
values is printed, so that you can check it before you share it. The recognition model code is not needed for this step.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from erf import checkpoints  # noqa: E402


def export(src, dst, trust=False):
    """-> the slim dictionary, as read back from dst."""
    kind, architecture, weights = checkpoints.unpack(checkpoints.read(src, trust), src)
    state = {k: v.detach().clone() for k, v in weights.items()}
    slim = dict(format=checkpoints.SLIM_FORMAT, kind=kind, architecture=checkpoints.clean_architecture(kind, architecture),
                model=state)
    dst = Path(dst)
    if dst.exists() and dst.samefile(src):
        raise SystemExit("--out is the input file")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:                          # given a path, PyTorch would store the file name in the file
        torch.save(slim, f)
    back = torch.load(dst, map_location="cpu", weights_only=True)
    if back["architecture"] != slim["architecture"] or set(back["model"]) != set(weights) \
            or not all(torch.equal(back["model"][k], v) for k, v in weights.items()):
        raise SystemExit(f"{dst} does not read back as written")
    return back


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", help="supervised training checkpoint, DINO training checkpoint or DINO teacher backbone")
    p.add_argument("--out", required=True, help="file to write")
    p.add_argument("--list_weights", action="store_true", help="also print the name and shape of every weight")
    p.add_argument("--trust_checkpoint", action="store_true",
                   help="unpickle the input file if the safe loader refuses it; this can run code stored in the file")
    a = p.parse_args()
    slim = export(a.checkpoint, a.out, a.trust_checkpoint)
    print(f"{a.out}: {Path(a.out).stat().st_size / 1e6:.0f} MB")
    print(f"format        {slim['format']}\nkind          {slim['kind']}")
    for k, v in slim["architecture"].items():
        print(f"architecture  {k} = {v!r}")
    print(f"model         {len(slim['model'])} tensors, {sum(v.numel() for v in slim['model'].values())} values")
    if a.list_weights:
        for k, v in slim["model"].items():
            print(f"  {k}  {tuple(v.shape)}  {v.dtype}")


if __name__ == "__main__":
    main()
