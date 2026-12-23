#!/usr/bin/env python
r"""Effective receptive field of a looped recognition model after every loop pass, with respect to the input image.

For every feature map (each stage and pass of a looped ConvNeXt, each pass of a looped ViT) the channels of the centre cell
are summed, the sum is differentiated with respect to the 224 x 224 input, and the absolute gradient, summed over RGB, is
averaged over images. The mean maps go to one .npz; summarise.py turns it into numbers and pictures.

    python measure_recognition.py --code MODEL_CODE --ckpt dino_convnext.pth --name dino_convnext \
        --val_dir imagenet/val --n 100 --out results
    python summarise.py results
"""
import argparse
import os
import time
from pathlib import Path

import torch

from erf import adapters, gradients, images, stats, storage


def measure(adapter, paths, device, readouts=("sum",), taps=None, size=224, tag=None):
    """-> {"<tap>/<readout>": (size, size) float64 mean map}, {tap name: grid size}. One image at a time.
    tag(tap name) names the random vector of the "random" read-out (default: model name | tap name)."""
    tag = tag or (lambda t: f"{adapter.name}|{t}")
    names = [t.name for t in adapter.taps]
    unknown = [t for t in taps or [] if t not in names]
    if unknown:
        raise SystemExit(f"no such feature map: {unknown}; this model has {names}")
    wanted = [t for t in adapter.taps if taps is None or t.name in taps]
    total, grids = {}, {}
    for path in paths:
        x = images.load_image(path, size).to(device).requires_grad_(True)
        with gradients.plain_attention():
            maps = adapter.feature_maps(x)
            for t in wanted:
                f = maps[t.name]
                grids[t.name] = f.shape[-1]
                centre = (f.shape[-2] // 2, f.shape[-1] // 2)
                for r in readouts:
                    g = gradients.cell_gradient(f, centre, x, r, tag(t.name))[0]
                    key = f"{t.name}/{r}"
                    total[key] = total[key] + g if key in total else g
        del maps, x
    return {k: (v / len(paths)).cpu().numpy() for k, v in total.items()}, grids


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", "--checkpoint", dest="ckpt", required=True,
                   help="checkpoint of a looped ConvNeXt or looped ViT")
    p.add_argument("--code", default=None, help="folder with the recognition model code (default: $RECOGNITION_CODE or local dino/ or recognition/)")
    p.add_argument("--name", default=None, help="name of the model in the results (default: checkpoint file name); "
                   "an earlier result with the same name is replaced")
    p.add_argument("--val_dir", default=os.environ.get("IMAGENET_VAL", "imagenet/val"),
                   help="ImageNet validation folder with one sub-folder per class (default: $IMAGENET_VAL or imagenet/val)")
    p.add_argument("--images", default=None, help="use the first --n images of this flat folder instead of --val_dir")
    p.add_argument("--n", type=int, default=100, help="number of images (paper: 100, one per class)")
    p.add_argument("--seed", type=int, default=0, help="which classes and images are drawn")
    p.add_argument("--taps", nargs="+", default=None, help="only these feature maps, e.g. stage4_pass1 pass6 (default: all)")
    p.add_argument("--readouts", nargs="+", default=["sum"], choices=gradients.READOUTS,
                   help="sum = sum of channels (the paper's figures); random = random projection (control)")
    p.add_argument("--out", default="results")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--trust_checkpoint", action="store_true",
                   help="unpickle the file if the safe loader refuses it; this can run code stored in the file")
    a = p.parse_args()

    adapter = adapters.load_recognition_model(a.ckpt, a.code, a.name, a.device, a.trust_checkpoint)
    gradients.reference_numerics()
    paths = images.folder_images(a.images, a.n) if a.images else images.select_validation_images(a.val_dir, a.n, a.seed)
    t0 = time.time()
    maps, grids = measure(adapter, paths, a.device, a.readouts, a.taps)
    entries = {f"{t.name}/{r}": dict(tap=t.name, stage=t.stage, pass_index=t.pass_index, readout=r, grid=grids[t.name])
               for t in adapter.taps if t.name in grids for r in a.readouts}
    meta = dict(kind="recognition", model=adapter.name, layout=adapters.layout(adapter), image_size=224, n=a.n, seed=a.seed,
                images=[f"{Path(q).parent.name}/{Path(q).name}" for q in paths], images_id=images.fingerprint(paths),
                maps=entries)
    path = storage.save(Path(a.out) / f"recognition__{adapter.name}.npz", meta, maps)
    print(f"{path}: {len(maps)} maps from {a.n} images in {time.time() - t0:.0f} s")
    for k, e in entries.items():
        c = (stats.cell_centre(e["grid"] // 2, 224, e["grid"]),) * 2
        print(f"  {k:<22} half-mass area {100 * stats.smallest_share(maps[k]):6.2f}%   centred square "
              f"{100 * stats.centred_square_share(maps[k], c):6.2f}%   sigma {stats.sigma(maps[k], c):5.1f} px")


if __name__ == "__main__":
    main()
