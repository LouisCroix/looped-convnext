"""Write a checkpoint for sharing: a small inference file, or a full training checkpoint without private entries.

    python tools/export_checkpoint.py runs/HC-H-3x4/checkpoints/step_0800000.pt --out my_checkpoints/HC-H-3x4.pt
    python tools/export_checkpoint.py runs/HC-H-3x4/checkpoints/step_0400000.pt --name HC-H-3x4-400K \\
        --out my_checkpoints/HC-H-3x4-400K.pt
    python tools/export_checkpoint.py OLD.pt --name HC-H-3x4 --out my_checkpoints/HC-H-3x4.pt
    python tools/export_checkpoint.py runs/HC-H-3x4/checkpoints/step_0800000.pt --full --out HC-H-3x4_full.pt

The input is a checkpoint of train.py (or any dictionary with "step", "ema" and "model" state dicts of the same
architecture; then --name says which model it is). The weights must fit the named model exactly.

Default output: a plain dictionary {name, config, step, weights, state_dict} with the EMA weights, about a quarter of the
size of the input.

--full: everything train.py needs to continue the run or to start the exit-loss fine-tune (raw weights, EMA, optimiser,
step, random states). train.py stores its command line, paths included, in every checkpoint. --full keeps only the options
that describe the training recipe (RECIPE below) and drops all others, and it drops any other entry it does not know.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from looped_gen import CHECKPOINTS, CONFIGS, SNAPSHOTS, base_name, build_from_config, count_params  # noqa: E402

RECIPE = ("iters", "batch", "lr", "wd", "grad_clip", "ema", "label_drop", "seed", "compile", "grad_ckpt")  # numbers and switches


def read(src, name=None):
    """(checkpoint, public name, model configuration), checked against each other."""
    ck = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
    if "model" not in ck and "state_dict" in ck:
        raise SystemExit(f"{src} is an exported inference file already; this program needs the training checkpoint")
    stored, step = ck.get("name"), int(ck["step"])
    if name is None:
        name = stored
        if name is None:
            raise SystemExit(f"{src} does not name its model: pass --name")
    elif stored is not None and base_name(stored) != base_name(name):
        raise SystemExit(f"{src} says it is {stored}, not {name}")
    if name in SNAPSHOTS and SNAPSHOTS[name][1] != step:
        raise SystemExit(f"{name} is the checkpoint at step {SNAPSHOTS[name][1]}, but {src} is at step {step}")
    config = ck.get("config") or CONFIGS[base_name(name)]
    return ck, name, dict(config), step


def save(out, dst, text):
    dst = Path(dst)
    if dst.exists():  # never replace a file silently: checkpoints/ of the release holds the paper's weights
        raise SystemExit(f"{dst} exists already; choose another --out or remove the file first")
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)
    print(f"{dst}: {text}, {dst.stat().st_size / 1e6:.0f} MB")


def export(src, dst, name=None, weights="ema"):
    ck, name, config, step = read(src, name)
    model = build_from_config(config)
    model.load_state_dict(ck[weights], strict=True)
    state = {k: v.clone() for k, v in ck[weights].items()}
    save(dict(name=name, config=config, step=step, weights=weights, state_dict=state), dst,
         f"{name}, step {step}, {weights} weights, {count_params(model)} parameters")


def export_full(src, dst, name=None):
    ck, name, config, step = read(src, name)
    name = base_name(name)  # train.py knows models, not checkpoint names
    model = build_from_config(config)
    for weights in ("model", "ema"):
        model.load_state_dict(ck[weights], strict=True)
    if "opt" not in ck:
        raise SystemExit(f"{src} has no optimiser state")
    args = {k: ck["args"][k] for k in RECIPE if isinstance(ck.get("args", {}).get(k), (bool, int, float))}
    out = dict(name=name, config=config, step=step, args=args, model=ck["model"], ema=ck["ema"],
               opt={k: ck["opt"][k] for k in ("state", "param_groups")}, rng_cpu=ck["rng_cpu"], rng_cuda=ck["rng_cuda"])
    save(out, dst, f"{name}, step {step}, full training state")
    print("kept arguments:   ", args)
    print("dropped arguments:", ", ".join(sorted(set(ck.get("args", {})) - set(args))) or "none")
    print("dropped entries:  ", ", ".join(sorted(set(ck) - set(out))) or "none")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--out", required=True)
    p.add_argument("--name", choices=CHECKPOINTS, metavar="NAME",
                   help="public name, if the checkpoint has none or for a checkpoint of another training length")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--raw", action="store_true", help="export the raw instead of the EMA weights")
    g.add_argument("--full", action="store_true", help="a full training checkpoint without paths and other private arguments")
    a = p.parse_args()
    if a.full:
        export_full(a.checkpoint, a.out, a.name)
    else:
        export(a.checkpoint, a.out, a.name, "model" if a.raw else "ema")


if __name__ == "__main__":
    main()
