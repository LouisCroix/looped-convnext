"""Numbers that describe one gradient map, and a bootstrap over images.

A map M (H, W) is non-negative and is first divided by its sum. Coordinates are continuous: pixel (i, j) covers
[i, i + 1) x [j, j + 1), so its centre is (i + 0.5, j + 0.5). `centre` is the centre of the probed feature-map cell in
these coordinates (see `cell_centre`).

    smallest_share       A50 (for p = 0.5): the smallest share of the pixels that holds the share p of the mass, pixels
                         taken largest first. A uniform map gives p. It measures concentration, not reach: shuffling the
                         pixels does not change it.
    centred_square_share area of the centred square that holds the share p of the mass, as a share of the image. The
                         nested squares grow by one pixel per side; between two of them the area is interpolated
                         linearly in mass. A uniform map gives p. It measures spread around the probe.
    sigma                sqrt(sum M r^2), r = distance of the pixel centre from `centre`, in pixels.
    outside_half_box     mass outside the centred box with half the side of the image (25% of the area; uniform: 0.75).
    outside_cell         mass outside the probed cell's own pixels.
    mass_beyond          mass further than a radius from `centre`.

All shares are returned as fractions (0..1); the CSV writers convert them to percent.
"""
import numpy as np

PERCENTS = (20, 50, 80, 95)


def cell_centre(index, image_size, grid_size):
    """Continuous image coordinate of the centre of cell `index` of a grid_size-wide feature map."""
    stride = image_size // grid_size
    return index * stride + stride / 2


def _normalise(M):
    M = np.asarray(M, dtype=np.float64)
    total = M.sum()
    return M / total if total > 0 else np.full_like(M, 1.0 / M.size)


def _offsets(shape, centre):
    H, W = shape
    off_y = (np.arange(H, dtype=np.float64) + 0.5 - centre[0])[:, None] * np.ones((1, W))
    off_x = np.ones((H, 1)) * (np.arange(W, dtype=np.float64) + 0.5 - centre[1])[None, :]
    return off_y, off_x


def sigma(M, centre):
    P = _normalise(M)
    off_y, off_x = _offsets(P.shape, centre)
    return float(np.sqrt((P * (off_y ** 2 + off_x ** 2)).sum()))


def smallest_share(M, p=0.5):
    P = np.asarray(M, dtype=np.float64).ravel()
    P = P / P.sum()
    c = np.cumsum(np.sort(P)[::-1])
    k = int(np.searchsorted(c, p * (1 - 1e-9), side="left")) + 1
    return min(k, P.size) / P.size


def centred_square_share(M, centre, p=0.5):
    P = _normalise(M)
    off_y, off_x = _offsets(P.shape, centre)
    ring = np.round(np.maximum(np.abs(off_y), np.abs(off_x)).ravel(), 9)      # Chebyshev distance = nested squares
    levels, inv = np.unique(ring, return_inverse=True)
    mass = np.cumsum(np.bincount(inv, weights=P.ravel(), minlength=levels.size))
    area = np.cumsum(np.bincount(inv, minlength=levels.size)).astype(np.float64)
    k = min(int(np.searchsorted(mass, p * (1 - 1e-12), side="left")), levels.size - 1)
    m0, a0 = (mass[k - 1], area[k - 1]) if k > 0 else (0.0, 0.0)
    f = 1.0 if mass[k] <= m0 else min(max((p - m0) / (mass[k] - m0), 0.0), 1.0)
    return float(a0 + f * (area[k] - a0)) / ring.size


def _box_overlap(shape, centre, half_h, half_w):
    """Share of every pixel's area that lies inside the box of the given half sizes around `centre`."""
    i, j = (np.arange(n, dtype=np.float64) for n in shape)
    oy = np.clip(np.minimum(i + 1, centre[0] + half_h) - np.maximum(i, centre[0] - half_h), 0, 1)
    ox = np.clip(np.minimum(j + 1, centre[1] + half_w) - np.maximum(j, centre[1] - half_w), 0, 1)
    return oy[:, None] * ox[None, :]


def outside_half_box(M, centre):
    P = _normalise(M)
    H, W = P.shape
    return float(1.0 - (P * _box_overlap(P.shape, centre, H / 4, W / 4)).sum())


def outside_cell(M, centre, cell):
    P = _normalise(M)
    return float(1.0 - (P * _box_overlap(P.shape, centre, cell / 2, cell / 2)).sum())


def describe(M, centre, cell):
    """Every number above for one map; `cell` = image pixels per feature-map cell."""
    s = sigma(M, centre)
    out = {"sigma_px": s, "sigma_frac": s / np.shape(M)[1]}
    out.update({f"smallest_share_{p}": smallest_share(M, p / 100) for p in PERCENTS})
    out.update({f"centred_square_{p}": centred_square_share(M, centre, p / 100) for p in PERCENTS})
    out["outside_half_box"] = outside_half_box(M, centre)
    out["outside_cell"] = outside_cell(M, centre, cell)
    return out


# ------------------------------------------------------------------- many probes at once, and the bootstrap over images
FIELD_STATS = ("A50", "A50_without_own_cell", "sigma", "mass_beyond_8", "mass_beyond_16")


def _a50(P):
    """P (..., H, W), each map normalised -> smallest share of the cells holding half the mass."""
    H, W = P.shape[-2:]
    c = np.cumsum(-np.sort(-P.reshape(*P.shape[:-2], H * W), axis=-1), axis=-1)
    k = (c < 0.5 * (1 - 1e-9)).sum(axis=-1) + 1
    return np.minimum(k, H * W) / (H * W)


def field_stats(M, centres):
    """M (..., P, H, W), one map per probe; centres (P, 2) -> {name: (..., P)}.

    A50_without_own_cell sets the pixel under the probe to zero first. For the output of a flow-matching denoiser this
    makes the number independent of what the network is trained to predict: the velocity, the clean latent and the noise
    are the same up to a multiple of x_t, which only touches that one pixel."""
    M = np.asarray(M, dtype=np.float64)
    H, W = M.shape[-2:]
    tot = M.sum(axis=(-2, -1), keepdims=True)
    P = np.where(tot > 0, M / np.where(tot > 0, tot, 1), 1.0 / (H * W))
    c = np.asarray(centres, dtype=np.float64)
    off_y = (np.arange(H) + 0.5)[None, :] - c[:, 0:1]
    off_x = (np.arange(W) + 0.5)[None, :] - c[:, 1:2]
    r2 = off_y[:, :, None] ** 2 + off_x[:, None, :] ** 2
    keep = np.ones((len(c), H, W))
    keep[np.arange(len(c)), np.floor(c[:, 0]).astype(int), np.floor(c[:, 1]).astype(int)] = 0.0
    Q = P * keep
    qt = Q.sum(axis=(-2, -1), keepdims=True)
    return {"A50": _a50(P),
            "A50_without_own_cell": _a50(np.where(qt > 0, Q / np.where(qt > 0, qt, 1), 1.0 / (H * W))),
            "sigma": np.sqrt((P * r2).sum(axis=(-2, -1))),
            "mass_beyond_8": (P * (r2 > 64.0)).sum(axis=(-2, -1)),
            "mass_beyond_16": (P * (r2 > 256.0)).sum(axis=(-2, -1))}


def bootstrap_weights(n, draws, seed=0):
    """(draws, n) weights of a bootstrap over n images. They depend only on (n, draws, seed), so the same resampled
    images are used for every pass, noise level and model: ratios of two stored draws are paired."""
    idx = np.random.default_rng([seed, n, draws]).integers(0, n, size=(draws, n))
    C = np.zeros((draws, n), dtype=np.float64)
    np.add.at(C, (np.arange(draws)[:, None], idx), 1.0)
    return C / n


def summarise_images(maps, centres, weights):
    """maps (n images, P probes, H, W) -> (mean map (P, H, W), {stat: value}, {stat: (draws,)}).

    A statistic is computed per probe on the image-averaged map and then averaged over the probes."""
    n, Pn, H, W = maps.shape
    mean = maps.mean(0)
    point = {k: float(v.mean()) for k, v in field_stats(mean[None], centres).items()}
    flat = maps.reshape(n, -1)
    draws = {k: np.empty(len(weights)) for k in FIELD_STATS}
    step = max(1, int(2e7 // flat.shape[1]))
    for i in range(0, len(weights), step):
        for k, v in field_stats((weights[i:i + step] @ flat).reshape(-1, Pn, H, W), centres).items():
            draws[k][i:i + step] = v.mean(-1)
    return mean, point, draws


def interval(draws, level=95):
    """Percentile interval."""
    a = (100 - level) / 2
    return float(np.percentile(draws, a)), float(np.percentile(draws, 100 - a))
