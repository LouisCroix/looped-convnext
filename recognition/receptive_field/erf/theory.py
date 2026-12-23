"""Theoretical field: which cells or pixels can influence the centre cell at all.

It is found by walking backwards through the layers with a yes / no mask: a k x k convolution reaches (k - 1) / 2 cells
further on every side, a strided s x s layer turns each cell into its s x s input cells, and one attention layer without a
mask makes every token reachable. Only the convolution path of a ConvNeXt is followed. ConvNeXt V2 blocks also contain
global response normalisation, which uses one number per channel computed over the whole map; strictly speaking that
already links every position to every other.
"""
import numpy as np


def dilate(mask, kernel):
    """Cells that a kernel x kernel convolution (zero padding) reads to compute the cells in `mask`."""
    r = (kernel - 1) // 2
    out = np.zeros_like(mask)
    H, W = mask.shape
    for off_y in range(-r, r + 1):
        for off_x in range(-r, r + 1):
            out[max(0, off_y):H + min(0, off_y), max(0, off_x):W + min(0, off_x)] |= \
                mask[max(0, -off_y):H + min(0, -off_y), max(0, -off_x):W + min(0, -off_x)]
    return out


def expand(mask, stride):
    """Cells that a stride x stride layer with the same stride reads to compute the cells in `mask`."""
    return np.kron(mask, np.ones((stride, stride), bool)).astype(bool)


def centre_mask(n):
    m = np.zeros((n, n), bool)
    m[n // 2, n // 2] = True
    return m


def convnext_support(depths, passes, stage, pass_index, image_size=224, kernel=7, stem=4):
    """Input pixels that can reach the centre cell of `stage` (1-based) after `pass_index` passes of that stage, in a
    ConvNeXt with `depths[i]` blocks applied `passes` times in every stage. -> (image_size, image_size) bool."""
    m = centre_mask(image_size // (stem * 2 ** (stage - 1)))
    for s in range(stage, 0, -1):
        for _ in range(depths[s - 1] * (pass_index if s == stage else passes)):
            m = dilate(m, kernel)
        m = expand(m, stem if s == 1 else 2)
    return m


def vit_support(blocks, grid=14, extra_tokens=5):
    """Patch cells that can reach the centre patch token after `blocks` attention blocks. -> (grid, grid) bool."""
    n = grid * grid
    attention = np.ones((n + extra_tokens, n + extra_tokens), bool)       # no mask: every token reads every token
    s = np.concatenate([centre_mask(grid).ravel(), np.zeros(extra_tokens, bool)])
    for _ in range(blocks):
        s = s | (attention.T @ s.astype(np.int64) > 0)                    # residual path + attention
    return s[:n].reshape(grid, grid)


def side(mask):
    """Side length of the (square) support, in cells of the mask."""
    return int(mask.any(axis=1).sum())
