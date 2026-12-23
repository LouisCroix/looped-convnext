"""Heat maps as PNG, with Pillow only."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

POWER = 0.35                                   # colour = (map / its maximum) ** POWER, so weak values stay visible
_STOPS = [(255, 255, 255), (198, 219, 239), (107, 174, 214), (33, 113, 181), (8, 48, 107)]


def colour(t):
    """t in [0, 1] -> uint8 RGB, white to dark blue."""
    x = np.clip(np.asarray(t, np.float64), 0, 1) * (len(_STOPS) - 1)
    i = np.minimum(x.astype(int), len(_STOPS) - 2)
    s = np.array(_STOPS, np.float64)
    return np.round(s[i] + (x - i)[..., None] * (s[i + 1] - s[i])).astype(np.uint8)


def tile(M, size, centre=None, square=None, power=POWER):
    """One map as a size x size image. square: share of the area of a centred square to outline (e.g. the one that holds
    half the mass)."""
    M = np.asarray(M, np.float64)
    H, W = M.shape
    im = Image.fromarray(colour((M / max(M.max(), 1e-300)) ** power)).resize((size, size), Image.NEAREST)
    if square is not None:
        half = 0.5 * W * square ** 0.5
        s = size / W
        box = [(centre[1] - half) * s, (centre[0] - half) * s, (centre[1] + half) * s, (centre[0] + half) * s]
        ImageDraw.Draw(im).rectangle([round(v) for v in box], outline=(200, 60, 20), width=2)
    return im


def sheet(rows, path, size=224, gap=8, left=110, top=24):
    """rows: [(row label, [(column label, tile image, text under the tile), ...]), ...]"""
    font = ImageFont.load_default()
    cols = max(len(r[1]) for r in rows)
    out = Image.new("RGB", (left + cols * (size + gap), top + len(rows) * (size + gap + 16)), "white")
    d = ImageDraw.Draw(out)
    for i, (label, tiles) in enumerate(rows):
        y = top + i * (size + gap + 16)
        d.text((6, y + size // 2), label, fill="black", font=font)
        for j, (head, im, text) in enumerate(tiles):
            x = left + j * (size + gap)
            if i == 0:
                d.text((x, 6), head, fill="black", font=font)
            out.paste(im, (x, y))
            d.rectangle([x, y, x + size - 1, y + size - 1], outline=(150, 150, 150))
            d.text((x, y + size + 2), text, fill="black", font=font)
    out.save(path)
