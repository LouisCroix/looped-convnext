"""Theoretical fields quoted in the paper, image preparation and selection. CPU, no weights."""
import _path  # noqa: F401
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from erf import images, theory
from gen_erf import latents


def test_stage1_reach():
    def cells(depths, passes):
        return [theory.side(theory.convnext_support(depths, passes, 1, p)) // 4 for p in range(1, passes + 1)]
    assert cells((2, 2, 6, 2), 6) == [13, 25, 37, 49, 56, 56]
    assert cells((3, 3, 3, 1), 5) == [19, 37, 55, 56, 56]


def test_late_stages_and_vit_are_global_from_pass_1():
    for depths, passes in (((2, 2, 6, 2), 6), ((3, 3, 3, 1), 5)):
        assert theory.convnext_support(depths, passes, 3, 1).all() and theory.convnext_support(depths, passes, 4, 1).all()
    assert theory.vit_support(1).all()


def test_image_preparation():
    with tempfile.TemporaryDirectory() as d:
        Image.new("RGB", (300, 400), (255, 128, 0)).save(Path(d) / "a.png")
        x = images.load_image(Path(d) / "a.png")
        assert x.shape == (1, 3, 224, 224)
        expect = [(v - m) / s for v, m, s in zip((1, 128 / 255, 0), images.MEAN, images.STD)]
        assert torch.allclose(x, torch.tensor(expect).view(1, 3, 1, 1).expand_as(x), atol=1e-6)
        ramp = np.tile(np.arange(256, dtype=np.uint8)[None, :, None], (256, 1, 3))      # already 256: only cropped
        Image.fromarray(ramp).save(Path(d) / "b.png")
        x = images.load_image(Path(d) / "b.png")
        assert abs(float(x[0, 0, 0, 0]) - (16 / 255 - images.MEAN[0]) / images.STD[0]) < 1e-6
        assert images.folder_images(d, 2)[1].name == "b.png"


def test_selection():
    with tempfile.TemporaryDirectory() as d:
        for c in range(12):
            (Path(d) / f"n{c:03d}").mkdir()
            for i in range(5):
                (Path(d) / f"n{c:03d}" / f"{i}.JPEG").touch()
        a, b = images.select_validation_images(d, 4), images.select_validation_images(d, 9)
        assert a == b[:4] and len({p.parent for p in b}) == 9 and images.fingerprint(a) != images.fingerprint(b)
    assert np.array_equal(latents.validation_rows(1000, 5), latents.validation_rows(1000, 50)[:5])
    e = latents.noise([7, 3])
    assert torch.equal(e[1], latents.noise([3])[0]) and e.shape == (2, 4, 32, 32)


def test_latents():
    """Both sources give row r of the cache, original view, posterior mean, scaled."""
    rng = np.random.default_rng(0)
    moments, labels = rng.normal(size=(20, 2, 8, 32, 32)).astype(np.float32), rng.integers(0, 1000, 20)
    with tempfile.TemporaryDirectory() as d:
        np.save(Path(d) / "val_moments.npy", moments)
        np.save(Path(d) / "val_labels.npy", labels)
        rows, x0, eps, y = latents.load_latents(d, 6)
        np.savez(Path(d) / "l.npz", mean=moments[rows, 0, :4], label=labels[rows], row=rows)
        same = latents.load_latents(Path(d) / "l.npz", 6)
    assert np.allclose(x0.numpy(), 0.18215 * moments[rows, 0, :4]) and np.array_equal(y.numpy(), labels[rows])
    assert latents.fingerprint(rows, x0, eps, y) == latents.fingerprint(*same)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
