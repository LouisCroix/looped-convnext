"""Images for the recognition models: which ones, and how they are prepared (Pillow only)."""
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SUFFIXES = (".jpeg", ".jpg", ".png")


def select_validation_images(val_dir, n, seed=0):
    """One image from each of n classes of an ImageNet validation folder with one sub-folder per class: the first n
    classes of a seeded permutation, and one seeded choice inside each class. The first k images are the same for every
    n >= k."""
    val_dir = Path(val_dir)
    classes = sorted(d for d in os.listdir(val_dir) if (val_dir / d).is_dir())
    if len(classes) < n:
        raise SystemExit(f"{val_dir} has {len(classes)} class folders, need at least {n}")
    out = []
    for c in np.random.default_rng(seed).permutation(len(classes))[:n]:
        files = sorted(f for f in os.listdir(val_dir / classes[c]) if f.lower().endswith(SUFFIXES))
        out.append(val_dir / classes[c] / files[int(np.random.default_rng([seed, int(c)]).integers(len(files)))])
    return out


def folder_images(folder, n):
    """The first n image files of a folder, by name."""
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in SUFFIXES)[:n]
    if len(files) < n:
        raise SystemExit(f"{folder} has only {len(files)} images, asked for {n}")
    return files


def load_image(path, size=224):
    """(1, 3, size, size): short side resized to size * 256 / 224 (bicubic), centre crop, ImageNet mean / std. The
    arithmetic follows torchvision's Resize, CenterCrop, ToTensor and Normalize on a Pillow image."""
    im = Image.open(path).convert("RGB")
    short = int(size * 256 / 224)
    w, h = im.size
    if w <= h:
        new = (short, int(short * h / w))
    else:
        new = (int(short * w / h), short)
    if new != (w, h):
        im = im.resize(new, Image.BICUBIC)
    left, top = int(round((im.size[0] - size) / 2.0)), int(round((im.size[1] - size) / 2.0))
    im = im.crop((left, top, left + size, top + size))
    x = torch.from_numpy(np.array(im)).permute(2, 0, 1).contiguous().float().div(255)
    x.sub_(torch.tensor(MEAN)[:, None, None]).div_(torch.tensor(STD)[:, None, None])
    return x[None]


def fingerprint(paths):
    """Short hash of the class folder and file name of every image, to tell whether two runs used the same images."""
    return hashlib.sha1("\n".join(f"{Path(p).parent.name}/{Path(p).name}" for p in paths).encode()).hexdigest()[:16]
