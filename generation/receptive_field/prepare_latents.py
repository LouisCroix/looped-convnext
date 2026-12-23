#!/usr/bin/env python
"""Encode the ImageNet validation images that measure_generator.py uses into one small .npz.

Needs the diffusers package; the autoencoder stabilityai/sd-vae-ft-ema is downloaded by it on first use (or pass --vae
with a local folder). Preparation of an image: RGB, halved with a box filter while its short side is at least 512, resized
to a short side of 256 (bicubic), centre crop 256 x 256, scaled to [-1, 1]. This is the usual preparation for latent
diffusion models on ImageNet; centre_crop is derived from center_crop_arr of openai/guided-diffusion (MIT licence,
Copyright (c) 2021 OpenAI; see THIRD_PARTY_NOTICES.txt). Stored: the posterior mean (not yet multiplied by 0.18215), the
class and the row number, i.e. the position of the file in the list sorted by class folder and file name.

    python prepare_latents.py --val_dir imagenet/val --n 128 --out latents.npz
"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gen_erf.latents import validation_rows
from erf.images import SUFFIXES


def centre_crop(im, size=256):
    im = im.convert("RGB")
    while min(im.size) >= 2 * size:
        im = im.resize((im.size[0] // 2, im.size[1] // 2), Image.BOX)
    scale = size / min(im.size)
    im = im.resize((round(im.size[0] * scale), round(im.size[1] * scale)), Image.BICUBIC)
    left, top = (im.size[0] - size) // 2, (im.size[1] - size) // 2
    return im.crop((left, top, left + size, top + size))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val_dir", default=os.environ.get("IMAGENET_VAL", "imagenet/val"),
                   help="ImageNet validation folder with 1000 class sub-folders")
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--out", default="latents.npz")
    p.add_argument("--vae", default="stabilityai/sd-vae-ft-ema")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    classes = sorted(d for d in os.listdir(a.val_dir) if (Path(a.val_dir) / d).is_dir())
    files = [(c, f) for c in classes for f in sorted(os.listdir(Path(a.val_dir) / c)) if f.lower().endswith(SUFFIXES)]
    if len(classes) != 1000 or len(files) != 50000:
        print(f"warning: {len(classes)} classes and {len(files)} images; the paper's selection needs 1000 and 50000")
    rows = validation_rows(len(files), a.n)

    from diffusers.models import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(a.vae).to(a.device).eval()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    means = []
    with torch.no_grad():
        for i in range(0, len(rows), a.batch):
            crops = [np.asarray(centre_crop(Image.open(Path(a.val_dir, *files[r])))) for r in rows[i:i + a.batch]]
            x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 127.5 - 1
            means.append(vae.encode(x.to(a.device)).latent_dist.mean.float().cpu().numpy())
    label = np.array([classes.index(files[r][0]) for r in rows], dtype=np.int64)
    np.savez(a.out, mean=np.concatenate(means), label=label, row=np.asarray(rows, dtype=np.int64))
    print(f"{a.out}: {len(rows)} latents")


if __name__ == "__main__":
    main()
