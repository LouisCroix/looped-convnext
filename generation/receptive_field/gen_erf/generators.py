"""Looped denoisers: loading, and the feature map of the loop after every pass.

INTERFACE. `LoopedDenoiserTaps` works with any denoiser that has
    model.loops                         trained number of passes
    model(x_t, t, y)                    output (B, C, H, W); model(x_t, t, y, loops=k) runs only k passes
    model.mid.blocks or model.blocks    the shared blocks, in order (mid: the looped middle stage of an hourglass model)
which holds for the generator package of this release (folder generation/, module looped_gen).
"""
import importlib
import os
import sys
from pathlib import Path

import torch

from erf import checkpoints
from erf.gradients import CallRecorder, freeze, tokens_to_map

DEFAULT_CODE = Path(__file__).resolve().parents[2] / "generation"


def import_generator_code(folder=None):
    folder = Path(folder or os.environ.get("GENERATION_CODE") or DEFAULT_CODE).expanduser().resolve()
    if not (folder / "looped_gen" / "__init__.py").is_file():
        raise SystemExit(f"no looped_gen package in {folder}: pass --code or set GENERATION_CODE to the generation folder")
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    return importlib.import_module("looped_gen")


def load_generator(checkpoint, code=None, arch=None, device="cpu", trust=False):
    """-> (model in evaluation mode with averaged (EMA) weights, training step or None).

    Two layouts are read: an exported checkpoint (weights under state_dict) and a training checkpoint (under ema). `arch`,
    a public model name, is needed only if the file holds neither a config nor a name."""
    lg = import_generator_code(code)
    st = checkpoints.read(checkpoint, trust)
    weights = st["state_dict"] if "state_dict" in st else st.get("ema")
    if weights is None:
        raise SystemExit(f"{checkpoint}: unknown layout, keys {sorted(st)[:12]}")
    if arch is None and "config" in st:
        model = lg.build_from_config(st["config"])
    elif arch or "name" in st:
        model = lg.build_model(arch or st["name"])
    else:
        raise SystemExit(f"{checkpoint} does not say which model it is: add --arch, e.g. --arch HC-H-3x4")
    model.load_state_dict(weights, strict=True)
    model = freeze(model).to(device)
    if getattr(model, "kind", None) == "C":
        model = model.to(memory_format=torch.channels_last)
    return model, st.get("step")


class LoopedDenoiserTaps:
    def __init__(self, model):
        self.model, self.loops = model, model.loops
        blocks = model.mid.blocks if hasattr(model, "mid") else model.blocks
        self.last_block = blocks[-1]                  # its output is the state of the loop at the end of a pass

    def forward(self, x_t, t, y, loops=None):
        """-> output, [feature map after pass 1, 2, ...], all attached to the autograd graph of x_t."""
        with CallRecorder(self.last_block) as rec:
            out = self.model(x_t, t, y) if loops is None else self.model(x_t, t, y, loops=loops)
        assert len(rec.outputs) == (loops or self.loops)
        return out, [tokens_to_map(m, int(round(m.shape[1] ** 0.5))) if m.dim() == 3 else m for m in rec.outputs]
