"""From dense maps of a set of similar images to one object mask and one colour picture per image.

The two-PCA procedure follows the visualisation described in the DINOv2 paper (arXiv 2304.07193); no code was taken from it.
All directions (both PCAs, the object-minus-background direction, the colour range) come from the first `fit` images; the
other images are only projected.

SIGNS. An eigenvector is defined up to its sign. Here the entry with the largest absolute value is made positive, so the
result does not depend on the linear-algebra library (unless two entries tie). For the mask the sign does not matter: the
object is the side of the first component that touches the image border less. For the colours a flipped sign would turn a
channel into its negative; the rule fixes it. (The two plain readouts used another rule, "skew": the sum of the cubed
scores is made positive.) Which hue a part gets is still arbitrary: compare colours only within one
set and one readout."""
import torch
import torch.nn.functional as F

MIN_CELLS = 10


def principal_axes(X, k, signs="largest"):
    """X (cells, channels) -> mean, axes (channels, k), share of the variance per axis.
    signs "largest": the entry of an axis with the largest absolute value is positive; "skew": the scores are skewed to the
    positive side."""
    mu = X.mean(0)
    Y = X - mu
    ev, V = torch.linalg.eigh((Y.T @ Y).double() / len(X))
    ev, V = ev.flip(0).clamp_min(0), V.flip(1)[:, :k].float()
    if signs == "skew":
        sign = torch.where(((Y @ V).double() ** 3).sum(0) >= 0, 1., -1.)
    else:
        sign = torch.sign(V.gather(0, V.abs().argmax(0, keepdim=True)))
    return mu, V * sign, (ev[:k] / ev.sum()).float()


def border(h, w, device):
    b = torch.zeros(h, w, dtype=torch.bool, device=device)
    b[0] = b[-1] = b[:, 0] = b[:, -1] = True
    return b


def object_side(positive):
    """positive: bool (images, h, w), one side of a cut. -> +1 or -1: the side with the smaller share of its cells on the
    outermost ring of the images; and these two shares, smaller first"""
    ring = border(*positive.shape[1:], positive.device)
    a, b = (float(p[:, ring].sum() / p.sum().clamp_min(1)) for p in (positive, ~positive))
    return (-1 if a > b else 1), min(a, b), max(a, b)


def object_mask(maps, fit):
    """maps: list of (C, h, w). First component of all cells of the first `fit` images, cut at 0; the object is the side
    with the smaller share of its cells on the outermost ring of the images. -> bool (n, h, w), info"""
    h, w = maps[0].shape[1:]
    mu, V, share = principal_axes(torch.cat([m.flatten(1).T for m in maps[:fit]]).float(), 1)
    s = torch.stack([(m.flatten(1).T.float() - mu) @ V[:, 0] for m in maps])
    s = s.reshape(len(maps), h, w)
    side, a, b = object_side(s[:fit] > 0)
    return side * s > 0, dict(share_of_variance=float(share[0]), object_cells_on_border=a, background_cells_on_border=b)


def normalise(maps, mask, fit, steps=("axis", "centre", "unit")):
    """Up to three steps before the colour PCA, always in this order:
    axis    remove one direction per set: mean of the object cells minus mean of the background cells (fitted images)
    centre  subtract from each image its own mean over its object cells
    unit    scale the feature of every cell to length 1 (without "centre", after subtracting the fitted object mean)"""
    if set(steps) - {"axis", "centre", "unit"}:
        raise ValueError(f"unknown steps {steps}")
    Z = [m.float() for m in maps]
    if "axis" in steps and any(bool(m.any()) for m in mask[:fit]) and all(bool((~m).any()) for m in mask[:fit]):
        a = (torch.cat([z[:, m] for z, m in zip(Z[:fit], mask)], 1).mean(1)
             - torch.cat([z[:, ~m] for z, m in zip(Z[:fit], mask)], 1).mean(1))
        a = F.normalize(a, dim=0)
        Z = [z - a[:, None, None] * torch.einsum("chw,c->hw", z, a) for z in Z]
    if "centre" in steps:
        Z = [z - z[:, m].mean(1)[:, None, None] if m.any() else z for z, m in zip(Z, mask)]
    if "unit" in steps:
        mu = 0
        if "centre" not in steps:
            mu = torch.cat([z[:, m] for z, m in zip(Z[:fit], mask)], 1).mean(1)[:, None, None]
        Z = [F.normalize(z - mu, dim=0) for z in Z]
    return Z


def stretch(S, mask, fit):
    """S (n, 3, h, w): each component from its 1st to its 99th percentile over the object cells of the fitted images -> [0, 1]"""
    v = S[:fit].permute(0, 2, 3, 1)[mask[:fit]]
    lo, hi = torch.quantile(v, .01, 0), torch.quantile(v, .99, 0)
    return ((S - lo[None, :, None, None]) / (hi - lo).clamp_min(1e-6)[None, :, None, None]).clamp(0, 1)


def part_colours(maps, mask, fit, signs="largest"):
    """PCA of the object cells of the fitted images; three components as red, green, blue (see `stretch`).
    -> (n, 3, h, w) in [0, 1] (not yet masked), shares of variance"""
    X = torch.cat([m.flatten(1).T[k.flatten()] for m, k in zip(maps[:fit], mask)]).float()
    if len(X) < MIN_CELLS or X.shape[1] < 3:
        return torch.zeros(len(maps), 3, *maps[0].shape[1:], device=maps[0].device), [float("nan")] * 3
    mu, V, share = principal_axes(X, 3, signs)
    S = torch.stack([((m.flatten(1).T.float() - mu) @ V).T.reshape(3, *m.shape[1:]) for m in maps])
    return stretch(S, mask, fit), share.tolist()


def to_bytes(colour, mask):
    return ((colour * mask[:, None]) * 255).round().byte().permute(0, 2, 3, 1)


def pictures(mask_maps, colour_maps, fit, steps, signs="largest"):
    """-> bool masks (n, h, w), uint8 pictures (n, h, w, 3) that are black outside the mask, info
    mask_maps None: no mask; the colour PCA uses all cells of the fitted images"""
    if not 1 <= fit <= len(colour_maps):
        raise ValueError(f"cannot fit on {fit} of {len(colour_maps)} images")
    if mask_maps is None:
        m = colour_maps[0]
        mask, info = torch.ones(len(colour_maps), *m.shape[1:], dtype=torch.bool, device=m.device), None
    else:
        mask, info = object_mask(mask_maps, fit)
    colour, shares = part_colours(normalise(colour_maps, mask, fit, steps), mask, fit, signs)
    rgb = to_bytes(colour, mask)
    info = dict(mask=info, colour=dict(share_of_variance=shares), object_share=mask.float().mean((1, 2)).tolist())
    return mask.cpu().numpy(), rgb.cpu().numpy(), info
