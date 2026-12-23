"""Inputs of the latent denoisers: x_t = (1 - t) x0 + t eps, where t = 0 is data and t = 1 is noise.

x0 is the posterior mean of the Stable Diffusion autoencoder (stabilityai/sd-vae-ft-ema) for an ImageNet validation
crop, times 0.18215; the class label is the true one and no guidance is used. eps is one Gaussian draw per image, fixed
by (seed, row number of the image), so every model and every noise level sees the same noise.

Two sources are read:
  * an .npz written by prepare_latents.py (mean, label, row);
  * a folder with val_moments.npy (N, 2, 8, 32, 32; second axis original / flipped, channels 0-3 the posterior mean) and
    val_labels.npy (N,), the cache format of a full encoded validation set.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch

SCALE = 0.18215


def validation_rows(total, n):
    """The n images used: a fixed permutation of the validation set, so a smaller n is a prefix of a larger one."""
    return np.random.default_rng(1234).permutation(total)[:n]


def noise(rows, seed=0, shape=(4, 32, 32)):
    return torch.stack([torch.randn(*shape, generator=torch.Generator().manual_seed(1000003 * seed + int(r)))
                        for r in rows])


def load_latents(source, n, seed=0):
    """-> rows (n,), x0 (n, 4, 32, 32) scaled, eps (n, 4, 32, 32), labels (n,)."""
    source = Path(source)
    if source.is_dir():
        labels = np.load(source / "val_labels.npy").astype(np.int64)
        rows = validation_rows(len(labels), n)
        moments = np.load(source / "val_moments.npy", mmap_mode="r")
        mean = np.stack([np.asarray(moments[r, 0, :4], dtype=np.float32) for r in rows])
        labels = labels[rows]
    else:
        z = np.load(source)
        if len(z["row"]) < n:
            raise SystemExit(f"{source} holds {len(z['row'])} latents, asked for {n}")
        rows, mean, labels = z["row"][:n], z["mean"][:n].astype(np.float32), z["label"][:n].astype(np.int64)
    return rows, torch.from_numpy(mean) * SCALE, noise(rows, seed), torch.from_numpy(labels)


def fingerprint(rows, x0, eps, labels):
    h = hashlib.sha1()
    for a in (np.asarray(rows, dtype=np.int64), x0.numpy(), eps.numpy(), labels.numpy()):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]
