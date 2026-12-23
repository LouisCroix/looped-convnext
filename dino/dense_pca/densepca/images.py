"""Reading images: lists with optional crop boxes, the two ways of cutting a picture to shape, and normalisation."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}


def load_rgb(path):
    """First frame, RGB; transparent pictures are put on white."""
    im = Image.open(path)
    im.seek(0)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
    return im.convert("RGB")


def centred_window(width, height, shape):
    """Largest centred window with the aspect ratio of shape = (h, w) -> (x0, y0, w, h)"""
    w = min(width, height * shape[1] // shape[0])
    h = min(round(w * shape[0] / shape[1]), height)
    return (width - w) // 2, (height - h) // 2, w, h


def cut(im, box):
    """Window (x0, y0, w, h) in pixels of the picture. It may reach over the border: each missing side is filled with the
    median colour of the 8-pixel strip along that border."""
    x0, y0, w, h = box
    a = np.asarray(im)
    H, W = a.shape[:2]

    def median(strip):
        return np.median(strip.reshape(-1, 3), 0).round().astype(np.uint8)
    out = np.zeros((h, w, 3), np.uint8)
    xa, xb, ya, yb = max(0, -x0), min(w, W - x0), max(0, -y0), min(h, H - y0)
    X0, X1, Y0, Y1 = max(x0, 0), min(x0 + w, W), max(y0, 0), min(y0 + h, H)
    if X0 >= X1 or Y0 >= Y1:
        raise ValueError(f"crop box {box} lies outside the picture ({W} x {H})")
    out[:ya], out[yb:] = median(a[:8, X0:X1]), median(a[-8:, X0:X1])
    out[ya:yb, :xa], out[ya:yb, xb:] = median(a[Y0:Y1, :8]), median(a[Y0:Y1, -8:])
    out[ya:yb, xa:xb] = a[Y0:Y1, X0:X1]
    return Image.fromarray(out)


def short_side_crop(im, size, margin=0):
    """The usual ImageNet evaluation crop at any size: short side to size * 8 / 7 (bicubic), then the centre square.
    margin: pixels of the resized picture to keep around that square, at most size / 14."""
    if margin > size // 14:
        raise ValueError(f"the resized picture has only {size // 14} px around the crop, {margin} asked")
    s, (w, h) = size * 8 // 7, im.size
    im = im.resize((s, int(s * h / w)) if w <= h else (int(s * w / h), s), Image.BICUBIC)
    x, y = int(round((im.width - size) / 2.)), int(round((im.height - size) / 2.))
    return im.crop((x - margin, y - margin, x + size + margin, y + size + margin))


def to_tensor(im, hw):
    """-> normalised (3, h, w); bicubic resize when the size differs"""
    a = np.array(im.resize((hw[1], hw[0]), Image.BICUBIC))
    return (torch.from_numpy(a).permute(2, 0, 1).float().div(255) - MEAN) / STD


@dataclass
class Photo:
    """One picture of the set. crop "window": `box`, or the largest centred window of the base shape; crop "imagenet":
    the evaluation crop above (square shapes only)."""
    path: Path
    name: str
    shape: tuple = (224, 288)
    crop: str = "window"
    box: tuple = None
    role: str = None

    def _window(self):
        im = load_rgb(self.path)
        return cut(im, self.box or centred_window(*im.size, self.shape))

    def scaled(self, hw, margin=0):
        """The picture at input size hw, resized straight from the original resolution. margin (crop "imagenet" only):
        also return that many pixels of the picture around the crop."""
        if self.crop == "imagenet":
            return to_tensor(short_side_crop(load_rgb(self.path), hw[0], margin), (hw[0] + 2 * margin, hw[1] + 2 * margin))
        return to_tensor(self._window(), hw)

    def working_copy(self, largest):
        """One copy from which all square inputs of the ViT are resized: four times the base shape (crop "window") or
        the evaluation crop at the largest input size."""
        if self.crop == "imagenet":
            return short_side_crop(load_rgb(self.path), largest)
        return self.preview(4)

    def preview(self, k=1):
        if self.crop == "imagenet":
            return short_side_crop(load_rgb(self.path), k * self.shape[0])
        return self._window().resize((k * self.shape[1], k * self.shape[0]), Image.LANCZOS)


def find_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in SUFFIXES)


def read_list(source, shape=(224, 288), crop="window", root=None, name=None):
    """source: a folder (all pictures in it, by name), a text file (one path per line, optionally followed by a tab and a
    crop box "x0,y0,w,h"), or a JSON file ([{"path": ..., "id": ..., "box": [x0, y0, w, h]}, ...]; id and box optional).
    A JSON file may also hold several named lists, {"sets": {name: list}}; `name` picks one. Relative paths are relative to
    `root`, or to the folder of the list file. The order matters: the PCA is fitted on the first images."""
    source = Path(source).expanduser()
    if source.is_dir():
        rows = [dict(path=p) for p in sorted(source.iterdir()) if p.suffix.lower() in SUFFIXES]
    elif source.suffix.lower() == ".json":
        rows = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(rows, dict):
            if name not in rows["sets"]:
                raise SystemExit(f"{source} holds several sets; pick one with --set: {', '.join(rows['sets'])}")
            rows, name = rows["sets"][name], None
    elif source.is_file():
        rows = []
        for line in source.read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                p, _, b = line.partition("\t")
                rows.append(dict(path=p.strip(), box=[int(v) for v in b.split(",")] if b.strip() else None))
    else:
        raise SystemExit(f"no such file or folder: {source}")
    if name:
        raise SystemExit(f"--set {name}: {source} does not hold several sets")
    if not rows:
        raise SystemExit(f"no pictures found in {source}")
    out, seen, folder = [], set(), Path(root).expanduser() if root else source.parent if source.is_file() else Path()
    for r in rows:
        if "path" not in r:
            raise SystemExit(f"{source}: entry {r.get('id')} has no path. For the paper's photos run tools/fetch_images.py first; "
                             "it writes the lists for this program.")
        p = Path(r["path"]).expanduser()
        name = str(r.get("id") or p.stem)
        if name in seen:
            name = f"{name}_{len(out) + 1}"
        seen.add(name)
        out.append(Photo(folder / p, name, tuple(shape), crop, tuple(r["box"]) if r.get("box") else None, r.get("role")))
    return out
