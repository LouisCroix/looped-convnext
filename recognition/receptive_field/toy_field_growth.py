#!/usr/bin/env python
"""How the gradient field grows when random, shared blocks are applied again and again. CPU, a few seconds, no weights.

    python toy_field_growth.py                    # the table of THEORY.md
    python toy_field_growth.py --fresh_weights    # new blocks in every pass instead of shared ones

A stage of B blocks is applied T times. The sum over channels of the centre output cell is differentiated with respect to
the input of the stage; |gradient| is summed over channels and over 4 random inputs and 6 random weight draws. Printed:

    width    root mean squared distance from the centre, per axis, in cells
    area     smallest number of cells that holds half of the gradient mass
    growth   slope of log(width) or log(area) against log(T): 0.5 and 1 for a pure diffusion

Networks:

    plain      7 x 7 convolution, positive random kernel that sums to one, one channel, no skip, linear
    convnext   x + MLP(LayerNorm(depthwise 7 x 7 convolution(x))), PyTorch's default random weights, 24 channels
    attention  one self-attention block with skips (default random weights, no position code) on random tokens
"""
import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PASSES = (1, 2, 3, 4, 6, 8)


class Plain(nn.Module):
    def __init__(self, dim):
        super().__init__()
        w = torch.rand(1, 1, 7, 7)
        self.weight = nn.Parameter(w / w.sum())

    def forward(self, x):
        return F.conv2d(x, self.weight, padding=3)


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv, self.norm = nn.Conv2d(dim, dim, 7, padding=3, groups=dim), nn.LayerNorm(dim)
        self.up, self.down = nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim)

    def forward(self, x):
        h = self.dwconv(x).permute(0, 2, 3, 1)
        return x + self.down(F.gelu(self.up(self.norm(h)))).permute(0, 3, 1, 2)


class AttentionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1, self.attention = nn.LayerNorm(dim), nn.MultiheadAttention(dim, 4, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        t = x.flatten(2).transpose(1, 2)
        h = self.norm1(t)
        t = t + self.attention(h, h, h, need_weights=False)[0]
        t = t + self.mlp(self.norm2(t))
        return t.transpose(1, 2).reshape(x.shape)


# name: block, side of the grid, channels, blocks per pass
SETUPS = {"plain": (Plain, 127, 1, 1), "convnext": (ConvNeXtBlock, 95, 24, 2),
          "convnext, 14 x 14": (ConvNeXtBlock, 14, 24, 2), "attention, 14 x 14": (AttentionBlock, 14, 24, 1)}


def field(block, grid, dim, per_pass, passes, fresh=False, draws=6, images=4):
    """-> (grid, grid) gradient map of the centre cell after `passes` passes, summed over weight draws and inputs."""
    total = torch.zeros(grid, grid)
    for d in range(draws):
        torch.manual_seed(100 + d)
        blocks = [block(dim) for _ in range(per_pass * (passes if fresh else 1))]
        x = torch.randn(images, dim, grid, grid, requires_grad=True)
        h = x
        for i in range(per_pass * passes):
            h = blocks[i % len(blocks)](h)
        (g,) = torch.autograd.grad(h[:, :, grid // 2, grid // 2].sum(), x)
        total += g.abs().sum((0, 1))
    return total


def width_and_area(m):
    n = m.shape[0]
    d2 = (torch.arange(n) - n // 2) ** 2
    p = m / m.sum()
    half = torch.sort(p.flatten(), descending=True)[0].cumsum(0)
    return math.sqrt(float((p * (d2[:, None] + d2)).sum()) / 2), int((half < 0.5).sum()) + 1


def growth(passes, values):
    x, y = [math.log(v) for v in passes], [math.log(v) for v in values]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)


def measure(name, fresh=False, passes=PASSES):
    """-> widths, areas, growth of the width, growth of the area"""
    widths, areas = zip(*(width_and_area(field(*SETUPS[name], t, fresh)) for t in passes))
    return widths, areas, growth(passes, widths), growth(passes, areas)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fresh_weights", action="store_true", help="new random blocks in every pass (no sharing)")
    a = p.parse_args()
    for name, (_, grid, _, per_pass) in SETUPS.items():
        widths, areas, gw, ga = measure(name, a.fresh_weights)
        print(f"{name}: grid {grid} x {grid}, {per_pass} block(s) per pass")
        print("  passes " + "".join(f"{t:8d}" for t in PASSES) + "   growth")
        print("  width  " + "".join(f"{w:8.2f}" for w in widths) + f"   {gw:6.2f}")
        print("  area   " + "".join(f"{n:8d}" for n in areas) + f"   {ga:6.2f}", flush=True)


if __name__ == "__main__":
    main()
