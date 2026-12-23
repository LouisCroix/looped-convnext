"""Dense feature maps and the channel statistics they are standardised with.

SHIFTED WINDOWS (convolutional network). A stage with stride s gives one feature per s x s pixels. The same photo is fed
to the network many times, shifted by a few pixels each time (the photo is reflected at its border by half of the largest
stride so that shifted windows exist). Each shifted run gives the features of a shifted grid; interleaving them gives a
grid with one cell every `step` pixels. Cell (i, j) of the result is centred at pixel (i step, j step) of the photo, i.e.
at the fraction (i / rows, j / columns) of its height and width. No feature is interpolated.
    base shape 224 x 288, step 2 px  -> 112 x 144 cells;   twice the base shape, 448 x 576, step 4 px -> the same cells.
The photo and its mirror image are both used (not in the two plain readouts). In the mirror image, cell j of the photo is
found at column n - j; column 0 has no partner and takes the last one.

LOOPED ViT. Its positions are learned on a square grid, so the photo is resized to squares of five sizes; the token maps are
interpolated bilinearly at the same cells.

Every channel is standardised (minus mean, divided by standard deviation) per tap and per input size with statistics of
ImageNet training images, and the standardised maps are averaged over input sizes and mirror images."""
import json

import numpy as np
import torch
import torch.nn.functional as F

from . import models
from .images import load_rgb, short_side_crop, to_tensor
from .readouts import tag

STORE = torch.float16            # precision in which the raw maps are held before standardisation, as for the paper's figures


def shifts(stride, step):
    """Window shifts (px) that turn a map of this stride into one with a cell every `step` px"""
    if stride % (2 * step):
        raise ValueError(f"stride {stride} cannot be sampled every {step} px: it must be a multiple of {2 * step}")
    return list(range(-stride // 2, stride // 2, step))


def unmirror(m):
    """map of the mirrored photo -> cells of the photo (cell j sits at column n - j)"""
    return torch.cat([m[..., -1:], m[..., 1:].flip(-1)], -1)


@torch.no_grad()
def shifted_maps(model, x, routes, step, mirror=False, batch=32, device="cuda", framed=False):
    """x: normalised photo (3, H, W). -> {route: raw map (C, H / step, W / step)}
    framed: x already carries the extra border (half of the largest stride on every side); otherwise it is reflected."""
    stride = {r: model.strides[len(r) - 1] for r in routes}
    grid = {r: shifts(s, step) for r, s in stride.items()}
    pad = max(stride.values()) // 2
    x = x.flip(-1) if mirror else x
    x = (x if framed else F.pad(x[None], (pad,) * 4, mode="reflect")[0]).to(device)
    H, W = (n - 2 * pad for n in x.shape[-2:])
    todo = [(a, b) for a in shifts(2 * pad, step) for b in shifts(2 * pad, step)]
    out = {}
    for k in range(0, len(todo), batch):
        part = todo[k:k + batch]
        xb = torch.stack([x[:, pad + a:pad + a + H, pad + b:pad + b + W] for a, b in part])
        for r, f in models.read(model, xb, routes).items():
            g, n = grid[r], len(grid[r])
            if r not in out:
                out[r] = torch.zeros(f.shape[1], f.shape[2] * n, f.shape[3] * n, dtype=STORE, device=device)
            for j, (a, b) in enumerate(part):
                if a in g and b in g:
                    out[r][:, g.index(a)::n, g.index(b)::n] = f[j].to(STORE)
    return {r: unmirror(m) if mirror else m for r, m in out.items()}


def at_cells(m, grid):
    """token map (B, C, g, g) covering the photo -> bilinear values at the cells (i / rows, j / columns)"""
    y, x = (torch.arange(n, device=m.device) / n * 2 - 1 for n in grid)
    p = torch.stack(torch.meshgrid(y, x, indexing="ij")[::-1], -1)[None].expand(m.shape[0], -1, -1, -1)
    return F.grid_sample(m.float(), p.float(), mode="bilinear", padding_mode="border", align_corners=False)


@torch.no_grad()
def dense_features(model, photo, readout, stats, device="cuda", batch=32):
    """-> {"mask": (C, rows, columns), "colour": ...}: standardised maps, mean over input sizes and mirror images.
    "mask" is None for a readout without a mask."""
    h, w = photo.shape
    grid, views, z = (h // readout.cell, w // readout.cell), (1 + readout.mirror) * len(readout.scales), {}
    frame = max(model.strides[len(r) - 1] for r in readout.routes) // 2 if readout.surround and photo.crop == "imagenet" else 0

    def add(route, m, size):
        mu, sd = stats.get(readout.statistics, route, size, device)
        lost = readout.drop.get(len(route), ())
        keep = torch.tensor([c for c in range(m.shape[0]) if c not in lost], device=device)
        m = (m.float()[keep] - mu[keep, None, None]) / sd[keep, None, None]
        if tuple(m.shape[1:]) != grid:
            m = at_cells(m[None], grid)[0]
        z[route] = z.get(route, 0) + m / views

    copy = photo.working_copy(int(max(readout.scales) * h)) if readout.sampling == "bilinear" else None
    for s in readout.scales:
        size = int(s * h)
        x = to_tensor(copy, (size, size)) if copy else photo.scaled((size, int(s * w)), *([frame] if frame else []))
        for mirror in (False, True)[:1 + readout.mirror]:
            if readout.sampling == "shifted":
                maps = shifted_maps(model, x, readout.routes, size // grid[0], mirror, batch, device, frame > 0)
            else:
                xb = x[None].to(device)
                maps = {r: (f.flip(-1) if mirror else f)[0]
                        for r, f in models.read(model, xb.flip(-1) if mirror else xb, readout.routes).items()}
            for r in readout.routes:
                add(r, maps[r], size)

    def join(routes):
        return z[routes[0]] if len(routes) == 1 else torch.cat([z[r] / z[r].shape[0] ** .5 for r in routes])
    return {"mask": join(readout.mask) if readout.mask else None, "colour": join(readout.colour)}


# ------------------------------------------------------------------------------------------------------ channel statistics
class Stats:
    """Channel means and standard deviations, one pair per (kind, route, input size). File: .npz with a JSON header."""

    def __init__(self, info=None):
        self.info, self.data = dict(info or {}), {}

    @staticmethod
    def key(kind, route, size):
        return f"{kind}|{tag(route)}|{size}"

    def get(self, kind, route, size, device="cpu"):
        k = self.key(kind, route, size)
        if k not in self.data:
            raise SystemExit(f"the statistics file has no entry {k}; run compute_stats.py for this readout "
                             "and input height (--height)")
        return tuple(t.to(device) for t in self.data[k])

    def save(self, path):
        d = {f"{k}|{n}": t.cpu().numpy() for k, v in self.data.items() for n, t in zip(("mean", "sd"), v)}
        np.savez(path, info=json.dumps(self.info), **d)

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            s = cls(json.loads(str(f["info"])))
            for k in f.files:
                if k.endswith("|mean"):
                    s.data[k[:-5]] = (torch.from_numpy(f[k]), torch.from_numpy(f[k[:-4] + "sd"]))
        return s


@torch.no_grad()
def channel_stats(model, paths, routes, size, kind="centre", batch=32, device="cuda"):
    """Mean and standard deviation of every channel over all cells of all images -> {route: (mean, sd)}.
    kind "centre": the evaluation crop at `size`. kind "shifted": the same crop at all shifts from -8 px up to
    (not including) 8 px in both directions, every 2 px at input size 224 and every 4 px at 448."""
    total = {}

    def add(xb):
        for r, f in models.read(model, xb.to(device), routes).items():
            f = f.double()
            n, a, b = total.get(r, (0, 0, 0))
            total[r] = (n + f[:, 0].numel(), a + f.sum((0, 2, 3)), b + (f * f).sum((0, 2, 3)))

    if kind == "centre":
        for k in range(0, len(paths), batch):
            add(torch.stack([to_tensor(short_side_crop(load_rgb(p), size), (size, size)) for p in paths[k:k + batch]]))
    elif kind == "shifted":
        s, offs = size * 8 // 7, list(range(-8, 8, 2 * size // 224))
        for p in paths:
            im = load_rgb(p)
            w, h = im.size
            hw = (int(s * h / w), s) if w <= h else (s, int(s * w / h))
            x = to_tensor(im, hw)
            top, left = int(round((hw[0] - size) / 2.)), int(round((hw[1] - size) / 2.))
            xs = torch.stack([x[:, top + a:top + a + size, left + b:left + b + size] for a in offs for b in offs])
            for k in range(0, len(xs), batch):
                add(xs[k:k + batch])
    else:
        raise ValueError(kind)
    return {r: ((a / n).float().cpu(), (b / n - (a / n) ** 2).clamp_min(1e-12).sqrt().float().cpu())
            for r, (n, a, b) in total.items()}
