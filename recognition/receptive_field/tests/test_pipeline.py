"""The measuring scripts end to end on tiny looped networks with random weights. CPU, no downloads.

If the generator package of this release is found (../generation, or $GENERATION_CODE), a small denoiser built from it is
measured as well; its field has a known support because global response normalisation is the identity before training."""
import _path  # noqa: F401
import csv
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

import measure_generator
import measure_recognition
import summarise
from gen_erf import generators, latents
from erf import gradients, stats, storage
from erf.adapters import Tap


class ToyLoop(nn.Module):
    """Patch embedding and one residual 3 x 3 convolution applied three times. Also shows how to write an adapter."""
    name = "toy"
    taps = [Tap(f"pass{p}", 0, p) for p in (1, 2, 3)]

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 4, 16, 16)
        self.block = nn.Conv2d(4, 4, 3, padding=1)
        for p in self.parameters():
            nn.init.constant_(p, 0.1)

    def forward(self, x):
        h = self.stem(x)
        for _ in range(3):
            h = self.block(h)
        return h.mean((2, 3))

    def feature_maps(self, x):
        with gradients.CallRecorder(self.block) as rec:
            self(x)
        return {t.name: m for t, m in zip(self.taps, rec.outputs)}


class ToyDenoiser(nn.Module):
    loops = 3

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Conv2d(4, 4, 3, padding=1), nn.Conv2d(4, 4, 3, padding=1)])
        for p in self.parameters():
            nn.init.constant_(p, 0.1)

    def forward(self, x, t, y, loops=None):
        for _ in range(loops or self.loops):
            for b in self.blocks:
                x = b(x)
        return x


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def width(M):
    return int((M > 0).any(0).sum())


def test_recognition(tmp):
    rng = np.random.default_rng(0)
    paths = []
    for i in range(2):
        paths.append(tmp / f"{i}.png")
        Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)).save(paths[-1])
    toy = gradients.freeze(ToyLoop())
    maps, grids = measure_recognition.measure(toy, paths, "cpu", readouts=("sum", "random"))
    assert [width(maps[f"pass{p}/sum"]) for p in (1, 2, 3)] == [48, 80, 112]       # 3, 5, 7 cells of 16 pixels
    one, _ = measure_recognition.measure(toy, paths[:1], "cpu")                    # linear model: every image has this map
    assert np.allclose(maps["pass3/sum"], one["pass3/sum"], rtol=1e-5)
    meta = dict(kind="recognition", model="toy", image_size=224, n=2, maps={
        f"{t.name}/{r}": dict(tap=t.name, stage=0, pass_index=t.pass_index, readout=r, grid=grids[t.name])
        for t in toy.taps for r in ("sum", "random")})
    storage.save(tmp / "recognition__toy.npz", meta, maps)
    summarise.recognition([tmp / "recognition__toy.npz"], tmp, 112)
    assert (tmp / "recognition__toy.png").exists()
    r = read(tmp / "recognition.csv")[0]                                           # pass 1: a uniform 48 x 48 block
    assert abs(float(r["sigma_px"]) - (2 * (48 ** 2 - 1) / 12) ** 0.5) < 1e-3
    assert abs(float(r["centred_square_50_pct"]) - 50 * (48 / 224) ** 2) < 1e-3


def run_generator(model, tmp, name, n=3):
    rows = np.arange(n)
    x0, eps, y = torch.randn(n, 4, 32, 32), latents.noise(rows), torch.arange(n)
    w = stats.bootstrap_weights(n, 20)
    files, first = [], None
    for t in (0.1, 0.5):
        maps, centres, passes, cells = measure_generator.measure(
            model, name, t, x0, eps, y, measure_generator.PROBES["grid9"], "cpu", batch=2,
            targets=("passes", "output", "exits"))
        first = first or maps
        mean, draws, entries = {}, {}, {}
        for k, m in maps.items():
            mean[k], point, draws[k] = stats.summarise_images(m, centres[k], w)
            entries[k] = dict(target=k.split("/")[0], readout="sum", passes=passes[k], target_cells=cells[k], point=point,
                              centres=centres[k].tolist())
        files.append(storage.save(tmp / f"generator__{name}__t{t:.2f}.npz", dict(
            kind="generator", model=name, step=0, t=t, n=n, inputs_id="x", maps=entries), mean, draws))
    summarise.generator(files, tmp, 64)
    a50 = {(r["t"], r["target"]): float(r["A50_pct"]) for r in read(tmp / "generator.csv")}
    ratio = [r for r in read(tmp / "generator_contrasts.csv") if r["how"] == "ratio" and r["statistic"] == "A50"]
    assert ratio and all(abs(float(r["value"]) - a50[r["t"], r["target"]] / a50[r["reference_t"], r["reference_target"]])
                         < 1e-4 for r in ratio)
    return first


def test_generator(tmp):
    maps = run_generator(gradients.freeze(ToyDenoiser()), tmp, "toy")
    assert maps["output/sum"].shape == (3, 9, 32, 32)
    for p in (1, 2, 3):                                               # two 3 x 3 convolutions per pass, probe (16, 16)
        assert width(maps[f"pass{p}/sum"][0, 4]) == 4 * p + 1
    assert np.array_equal(maps["output1/sum"], maps["pass1/sum"]) and np.array_equal(maps["output/sum"], maps["pass3/sum"])


def test_noisy_input_and_probes(tmp):
    """The network sees x_t = (1 - t) x0 + t eps at time t, and distances are taken from the centre of the target cell."""
    seen = []

    class Spy(ToyDenoiser):
        def forward(self, x, t, y, loops=None):
            seen.append((x.detach().clone(), t))
            return super().forward(x, t, y, loops)

    x0, eps = torch.randn(1, 4, 32, 32), torch.randn(1, 4, 32, 32)
    measure_generator.measure(gradients.freeze(Spy()), "spy", 0.25, x0, eps, torch.zeros(1).long(), [(16, 16)], "cpu")
    assert torch.allclose(seen[0][0], 0.75 * x0 + 0.25 * eps, atol=1e-6) and float(seen[0][1]) == 0.25
    x = x0.requires_grad_(True)
    m, c = measure_generator.probe(nn.functional.avg_pool2d(x, 4), x, [(8, 24)], "sum", "")
    assert c.tolist() == [[10.0, 26.0]] and m[0, 0, 8:12, 24:28].min() > 0 and np.count_nonzero(m) == 16
    assert [measure_generator.level_text(t) for t in (0.1, 0.5, 0.125)] == ["0.10", "0.50", "0.125"]


def test_released_denoiser(tmp):
    folder = Path(os.environ.get("GENERATION_CODE") or generators.DEFAULT_CODE)
    if not (folder / "looped_gen" / "__init__.py").is_file():
        print("skipped: looped_gen not found")
        return
    lg = generators.import_generator_code()
    torch.manual_seed(0)
    dim = 16
    model = lg.build_model("C-S-3x4", dim=dim, depth=1, loops=2)
    with torch.no_grad():
        for b in model.blocks:
            b.ada.bias[2 * dim:] = 1.0                                # open the residual gates, closed before training
        nn.init.xavier_uniform_(model.final_linear.weight)
    maps = run_generator(gradients.freeze(model).to(memory_format=torch.channels_last), tmp, "denoiser", n=2)
    # 2 x 2 patches; every pass adds 3 patches on each side
    assert width(maps["pass1/sum"][0, 4]) == 14 and width(maps["pass2/sum"][0, 4]) == 26
    assert width(maps["output1/sum"][0, 4]) == 14


if __name__ == "__main__":
    torch.manual_seed(0)
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            with tempfile.TemporaryDirectory() as d:
                f(Path(d))
            print("ok", name)
