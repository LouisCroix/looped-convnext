#!/usr/bin/env python
r"""Width of the gradient field inside a looped generator: per loop pass, per noise level, and per number of passes run.

Input: x_t = (1 - t) x0 + t eps (t = 1 is noise), on the 32 x 32 latent grid. Three kinds of target are measured:

    pass<k>      one cell of the loop's feature map after pass k of the normal forward pass
    output       one latent cell of the network output (the velocity)
    output<k>    the same when only k passes are run

The channels of the target cell are summed and differentiated with respect to x_t; the map is the absolute gradient summed
over the 4 latent channels. Nine cells are probed (a 3 x 3 grid). The result file holds the image-averaged map of every
probe and the bootstrap draws of the statistics; summarise.py turns the files into CSV and PNG.

    python measure_generator.py --ckpt HC-H-3x4.pt --name HC-H-3x4 --latents latents.npz \
        --t 0.1 0.3 0.5 0.7 0.9 --out results
    python summarise.py results
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from gen_erf import generators, latents
from erf import gradients, stats, storage

PROBES = {"grid9": [(y, x) for y in (8, 16, 24) for x in (8, 16, 24)], "centre": [(16, 16)]}


def level_text(t):
    """Noise level in file names: at least two decimals, more if needed, so that 0.12 and 0.125 stay apart."""
    return f"{t:.2f}" if abs(t - round(t, 2)) < 1e-9 else f"{t:g}"


def probe(feature_map, x_t, probes, readout, tag):
    """-> (B, P, 32, 32) float64 on the CPU, and the (P, 2) centres of the probed cells in latent coordinates. A latent
    position is mapped to the loop-grid cell that contains it."""
    size = x_t.shape[-1]
    stride = size // feature_map.shape[-1]
    cells = [(y // stride, x // stride) for y, x in probes]
    centres = np.array([[(c + 0.5) * stride for c in cell] for cell in cells])
    maps = [gradients.cell_gradient(feature_map, c, x_t, readout, tag).cpu() for c in cells]
    return torch.stack(maps, 1).numpy(), centres


def measure(model, name, t, x0, eps, labels, probes, device, batch=8, readouts=("sum",), targets=("passes", "output")):
    """-> {key: (n images, P, 32, 32) maps}, {key: centres of the probed cells}, {key: passes run up to the target},
    {key: latent cells covered by one target cell}, with key = "<target>/<readout>"."""
    taps = generators.LoopedDenoiserTaps(model)
    maps, centres, passes, cells = {}, {}, {}, {}

    def add(target, feature_map, x_t, k, tag):
        for r in readouts:
            m, c = probe(feature_map, x_t, probes, r, tag)
            key = f"{target}/{r}"
            maps.setdefault(key, []).append(m)
            centres[key], passes[key], cells[key] = c, k, (x_t.shape[-1] // feature_map.shape[-1]) ** 2

    for i in range(0, len(x0), batch):
        x_t = ((1 - t) * x0[i:i + batch] + t * eps[i:i + batch]).to(device).requires_grad_(True)
        y = labels[i:i + batch].to(device)
        tt = torch.full((len(y),), float(t), device=device)
        if "passes" in targets or "output" in targets:
            out, feats = taps.forward(x_t, tt, y)
            if "output" in targets:
                add("output", out, x_t, taps.loops, f"{name}|out")
            if "passes" in targets:
                for k, f in enumerate(feats, 1):
                    add(f"pass{k}", f, x_t, k, f"{name}|loop")
            del out, feats
        if "exits" in targets:
            for k in range(1, taps.loops):
                out, _ = taps.forward(x_t, tt, y, loops=k)
                add(f"output{k}", out, x_t, k, f"{name}|out")
                del out
    return {k: np.concatenate(v) for k, v in maps.items()}, centres, passes, cells


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", "--checkpoint", dest="ckpt", required=True, help="checkpoint of a looped generator")
    p.add_argument("--arch", default=None, help="public model name, needed if the checkpoint does not say what it is")
    p.add_argument("--name", default=None, help="name in the results (default: checkpoint file name); an earlier "
                   "result with the same name and noise level is replaced")
    p.add_argument("--code", default=None,
                   help="folder that contains looped_gen (default: $GENERATION_CODE or ../generation)")
    p.add_argument("--latents", default=os.environ.get("LATENTS", "latents.npz"),
                   help=".npz of prepare_latents.py, or a folder with val_moments.npy and val_labels.npy")
    p.add_argument("--t", type=float, nargs="+", default=[0.5], help="noise levels, 1 = noise")
    p.add_argument("--targets", nargs="+", default=["passes", "output"], choices=["passes", "output", "exits"],
                   help="passes: loop features after each pass; output: network output; exits: output of 1, 2, ... passes")
    p.add_argument("--n", type=int, default=128, help="number of images (paper: 128)")
    p.add_argument("--probes", default="grid9", choices=sorted(PROBES))
    p.add_argument("--readouts", nargs="+", default=["sum"], choices=gradients.READOUTS)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--boot", type=int, default=1000, help="bootstrap draws over the images")
    p.add_argument("--seed", type=int, default=0, help="seed of the noise and of the bootstrap")
    p.add_argument("--out", default="results")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--trust_checkpoint", action="store_true",
                   help="unpickle the file if the safe loader refuses it; this can run code stored in the file")
    a = p.parse_args()

    name = a.name or Path(a.ckpt).stem
    model, step = generators.load_generator(a.ckpt, a.code, a.arch, a.device, a.trust_checkpoint)
    gradients.reference_numerics()
    rows, x0, eps, labels = latents.load_latents(a.latents, a.n, a.seed)
    weights = stats.bootstrap_weights(a.n, a.boot, a.seed)
    for t in a.t:
        t0 = time.time()
        maps, centres, passes, cells = measure(model, name, t, x0, eps, labels, PROBES[a.probes], a.device, a.batch,
                                               a.readouts, a.targets)
        mean, draws, entries = {}, {}, {}
        for k, m in maps.items():
            mean[k], point, draws[k] = stats.summarise_images(m, centres[k], weights)
            target, readout = k.split("/")
            entries[k] = dict(target=target, readout=readout, passes=passes[k], target_cells=cells[k], point=point,
                              centres=centres[k].tolist())
        meta = dict(kind="generator", model=name, step=step, t=t, n=a.n, seed=a.seed, probes=PROBES[a.probes],
                    boot=a.boot, inputs_id=latents.fingerprint(rows, x0, eps, labels), maps=entries)
        path = storage.save(Path(a.out) / f"generator__{name}__t{level_text(t)}.npz", meta, mean, draws)
        print(f"{path}: {a.n} images, {time.time() - t0:.0f} s")
        for k, e in entries.items():
            lo, hi = stats.interval(draws[k]["A50"])
            print(f"  t {level_text(t)}  {k:<14} A50 {100 * e['point']['A50']:6.2f}%  [{100 * lo:.2f}, {100 * hi:.2f}]")


if __name__ == "__main__":
    main()
