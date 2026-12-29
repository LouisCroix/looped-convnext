"""Checks of sample.py --compile on narrow models with random weights (no checkpoints, no data).

    python tests/test_compile.py

Runs on a GPU if there is one, else on the CPU, where torch.compile needs a C++ compiler. Takes a few minutes with an empty
compile cache.
"""
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cpu import ROOT, TINY, raises, sample, tiny  # noqa: E402
from looped_gen import CONFIGS  # noqa: E402

DEVICE = sample.default_device()
LIMIT = 2e-3 if DEVICE == "cpu" else 5e-2  # relative L2 of a batch of samples: fp32 on a CPU, bfloat16 on a GPU


def graphs():
    """Number of graphs compiled so far."""
    return torch._dynamo.utils.counters["stats"].get("unique_graphs", 0)


def model_on_device(name):
    model = tiny(name).to(DEVICE).requires_grad_(False)
    return model.to(memory_format=torch.channels_last) if model.channels_last else model


def distance(a, b):
    return ((a - b).norm() / b.norm()).item()


def test_compiled_samples_equal_eager_samples():
    """Every family, sampler and pass count; the weights keep their names; no compilation after compile_sampler."""
    for name in TINY:
        torch._dynamo.reset()  # PyTorch keeps at most 8 graphs per function and then runs without compilation
        model, compiled = model_on_device(name), model_on_device(name)
        before = {k: v.clone() for k, v in compiled.state_dict().items()}
        for loops in (None, 2):
            n = graphs() + 2  # one graph per batch size
            sample.compile_sampler(compiled, None, [2, 3], cfg=1.75, loops=loops)
            assert graphs() == n, (name, "a graph is missing or cut in pieces")
            for sampler in ("euler", "heun", "sde"):
                kw = dict(sampler=sampler, steps=4, cfg=1.75, seed=3, batch=3, loops=loops)
                z, ref = (sample.generate(m, None, [1, 2, 3, 4, 5], **kw)[1] for m in (compiled, model))
                assert distance(z, ref) < LIMIT, (name, loops, sampler, distance(z, ref))
                assert torch.equal(z, sample.generate(compiled, None, [1, 2, 3, 4, 5], **kw)[1]), (name, "not repeatable")
            assert graphs() == n, (name, "compiled again during sampling")
        after = compiled.state_dict()
        assert list(after) == list(before) and all(torch.equal(after[k], v) for k, v in before.items()), name
        model_on_device(name).load_state_dict(after, strict=True)


def test_compiled_decoder():
    """The decoder is compiled in place too (a small stand-in for the VAE)."""
    torch._dynamo.reset()
    torch.manual_seed(0)
    decoder = nn.Sequential(nn.Conv2d(4, 8, 3, padding=1), nn.GroupNorm(2, 8), nn.SiLU(), nn.Upsample(scale_factor=8),
                            nn.Conv2d(8, 3, 3, padding=1)).to(DEVICE)
    vae = SimpleNamespace(decoder=decoder, decode=lambda z: SimpleNamespace(sample=decoder(z)))
    model = model_on_device("HC-H-3x4")
    kw = dict(steps=2, batch=30, seed=1)
    before = sample.generate(model, vae, range(35), **kw)
    n = graphs() + 4  # network: 5 and 30; decoder, in chunks of 25: 5 and 25
    sample.compile_sampler(model, vae, [5, 30])
    after = sample.generate(model, vae, range(35), **kw)
    assert graphs() == n and before[0].shape == after[0].shape == (35, 256, 256, 3)
    assert abs(before[0].astype(int) - after[0]).max() <= 8 and list(decoder.state_dict())[0] == "0.weight"


def test_a_compiler_error_stops_the_program():
    torch._dynamo.reset()
    model = model_on_device("C-S-3x4")

    def broken(*args, **kw):
        raise RuntimeError("no compiler here")

    saved, model.compile = model.compile, lambda **kw: nn.Module.compile(model, backend=broken, **kw)
    try:
        raises(Exception, "no compiler here", sample.compile_sampler, model, None, [2])
    finally:
        model.compile = saved


def test_command_line():
    """A job with a shorter last batch: one process equals two processes and --merge. Grid mode refuses the option."""
    with tempfile.TemporaryDirectory() as d:
        torch.save(dict(name="HC-H-3x4", config=dict(CONFIGS["HC-H-3x4"], **TINY["HC-H-3x4"]), step=1, weights="ema",
                        state_dict=tiny("HC-H-3x4").state_dict()), f"{d}/HC-H-3x4.pt")

        def run(*args, code=0):
            r = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "sample.py"), "--model", "HC-H-3x4", "--ckpt_dir", d,
                                *map(str, args)], capture_output=True, text=True)
            assert r.returncode == code, r.stdout + r.stderr
            return r.stdout + r.stderr

        def job(out, *args):
            return run("--latents", f"{d}/{out}.npz", "--n", 11, "--batch", 4, "--steps", 3, "--cfg", 1.75, "--sampler", "sde", *args)

        assert "compiled" not in job("eager")
        assert "compiled for batch sizes [3, 4]" in job("whole", "--compile")
        for more in (("--rank", 0), ("--rank", 1), ("--merge",)):
            job("split", "--compile", "--world", 2, *more)
        z = {}
        for name in ("eager", "whole", "split"):
            with np.load(f"{d}/{name}.npz") as f:
                z[name] = torch.from_numpy(f["latents"])
                assert f["labels"].tolist() == list(range(11))
        assert torch.equal(z["whole"], z["split"]) and distance(z["whole"], z["eager"]) < LIMIT
        assert "bulk mode" in run("--out", f"{d}/grid.png", "--compile", code=2)


if __name__ == "__main__":
    import time
    print("device:", DEVICE)
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            start = time.time()
            test()
            print(f"ok  {name}  ({time.time() - start:.1f} s)", flush=True)
    print("all tests passed")
