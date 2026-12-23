"""Model adapters: what the rest of the code needs to know about a looped network, and how to load the two of the paper.

THE INTERFACE. A looped network is a chain of stages; each stage applies one group of shared blocks several times
(one application = one "pass"). An adapter offers

    strides                   input pixels per cell of each stage's map, e.g. (4, 8, 16, 32)
    passes                    number of passes each stage was trained with, e.g. (6, 6, 6, 6)
    enter(x)                  images (B, 3, H, W) -> state entering stage 1
    one_pass(stage, state)    run the shared blocks of `stage` (counted from 1) once
    leave(stage, state)       hand the state over to the next stage (norm + strided convolution)
    to_map(stage, state)      state -> feature map (B, C, H / stride, W / stride)

A ROUTE names a tap point: the number of passes run in each stage up to the one that is read. In a four-stage network
    (6, 6, 6, 3)   stages 1-3 in full, then three passes of stage 4
    (6, 6, 4, 1)   stage 3 is left after four of its six passes, then one pass of stage 4 ("early exit")
    (6, 6, 6)      the last pass of stage 3
`read` computes several routes in one go and shares their common part. To use another network, write such a class and
pass the object to `densepca.features`; the ConvNeXt adapter below is about ten lines.

The default model code lives in dino/. Use --code or RECOGNITION_CODE to select another checkout."""
import hashlib
import importlib
import os
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import compat

CODE_ENV = "RECOGNITION_CODE"          # the same folder and variable as in the receptive_field package
CHECKPOINT_ENV = {"convnext": "LOOPED_CONVNEXT_DINO", "vit": "LOOPED_VIT_DINO"}


class LoopedConvNeXt:
    """Four stages. `net` needs: stem, features = [stage 1, downsample, stage 2, downsample, stage 3, downsample,
    stage 4], where features[2 s - 2].stage is the group of shared blocks of stage s."""

    def __init__(self, net, strides=(4, 8, 16, 32), passes=(6, 6, 6, 6)):
        self.net, self.strides, self.passes = net, tuple(strides), tuple(passes)

    def enter(self, x):
        return self.net.stem(x)

    def one_pass(self, stage, h):
        return self.net.features[2 * stage - 2].stage(h)

    def leave(self, stage, h):
        return self.net.features[2 * stage - 1](h)

    def to_map(self, stage, h):
        return h


class LoopedViT:
    """One stage of tokens at stride 16. `net` needs: patch_embed, pos_embed (without class token), cls_token,
    reg_token, num_registers, blocks. The learned position grid is square and is interpolated (bicubic) for other input
    sizes, as in the model's own code for changing input sizes; inputs must be square."""

    def __init__(self, net, strides=(16,), passes=(6,)):
        self.net, self.strides, self.passes = net, tuple(strides), tuple(passes)
        net.patch_embed.strict_img_size = False

    def enter(self, x):
        v = self.net
        t = v.patch_embed(x)
        g, pos = x.shape[-1] // self.strides[0], v.pos_embed
        if t.shape[1] != pos.shape[1]:
            g0 = round(pos.shape[1] ** .5)
            pos = pos.float().reshape(1, g0, g0, -1).permute(0, 3, 1, 2)
            pos = F.interpolate(pos, size=(g, g), mode="bicubic", align_corners=False)
            pos = pos.flatten(2).transpose(1, 2).to(t.dtype)
        n = t.shape[0]
        return torch.cat((v.cls_token.expand(n, -1, -1), t + pos, v.reg_token.expand(n, -1, -1)), 1)

    def one_pass(self, stage, h):
        for block in self.net.blocks:
            h = block(h)
        return h

    def leave(self, stage, h):
        raise ValueError("the looped ViT has one stage only")

    def to_map(self, stage, h):
        t = h[:, 1:h.shape[1] - self.net.num_registers]
        g = round(t.shape[1] ** .5)
        return t.transpose(1, 2).reshape(t.shape[0], -1, g, g)


@torch.no_grad()
def read(model, x, routes):
    """-> {route: raw feature map (B, C, h, w)}. Routes may ask for more passes than the network was trained with."""
    routes, out = [tuple(r) for r in routes], {}
    if not routes or any(not 1 <= len(r) <= len(model.strides) or min(r) < 1 for r in routes):
        raise ValueError(f"bad routes {routes} for a network with {len(model.strides)} stage(s)")

    def walk(h, stage, todo):
        for p in range(1, max(r[stage - 1] for r in todo) + 1):
            h = model.one_pass(stage, h)
            here = [r for r in todo if r[stage - 1] == p]
            if any(len(r) == stage for r in here):
                out[next(r for r in here if len(r) == stage)] = model.to_map(stage, h)
            further = [r for r in here if len(r) > stage]
            if further:
                walk(model.leave(stage, h), stage + 1, further)

    walk(model.enter(x), 1, routes)
    return out


# ------------------------------------------------------------------------------------------- loading the paper's networks
def _model_code(folder):
    folder = folder or os.environ.get(CODE_ENV) or Path(__file__).resolve().parents[2]
    folder = Path(folder).expanduser().resolve()
    if not (folder / "imagenet_recurrent_cnn_dino.py").exists():
        raise SystemExit(f"{folder} does not contain imagenet_recurrent_cnn_dino.py")
    compat.install()
    old, sys.dont_write_bytecode = sys.dont_write_bytecode, True            # leave the user's folder untouched
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    try:
        return importlib.import_module("imagenet_recurrent_cnn_dino")
    finally:
        sys.dont_write_bytecode = old


def _read_checkpoint(path):
    """-> (architecture dict, backbone state dict). Two layouts are understood: the exported teacher backbone
    {"architecture", "model"} and the full training checkpoint {"config", "teacher": {"backbone.*": ...}}."""
    # weights_only: nothing in the file is executed. The full checkpoint also holds numpy arrays (random-number states).
    harmless = [np._core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype("uint32"))]
    with torch.serialization.safe_globals(harmless):
        s = torch.load(path, map_location="cpu", weights_only=True)
    if "architecture" in s and "model" in s:
        return dict(s["architecture"]), s["model"]
    if "config" in s and "teacher" in s:
        return dict(s["config"]), {k[9:]: v for k, v in s["teacher"].items() if k.startswith("backbone.")}
    raise SystemExit(f"{path}: neither an exported teacher backbone nor a full training checkpoint (keys: {sorted(s)[:12]})")


def fingerprint(net):
    """Short hash of all weights and buffers. Channel statistics belong to one set of weights and store this value."""
    h = hashlib.sha256()
    for k, v in sorted(net.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def load(name, checkpoint=None, code=None, device="cuda", random_init=None):
    """name: "convnext" or "vit". The teacher backbone of the DINO run, strict loading, evaluation mode.
    random_init: a seed; keeps the freshly initialised weights (the architecture is still read from the checkpoint)."""
    checkpoint = checkpoint or os.environ.get(CHECKPOINT_ENV[name])
    if not checkpoint:
        raise SystemExit(f"Give the {name} checkpoint: --checkpoint FILE or environment variable {CHECKPOINT_ENV[name]}")
    arch, weights = _read_checkpoint(Path(checkpoint).expanduser())
    kind = {"conv": "convnext", "vit": "vit"}[arch.get("model_type", "conv")]
    if kind != name:
        raise SystemExit(f"{checkpoint} holds a {kind}, not a {name}")
    code = _model_code(code)
    arch = code.normalize_model_config(Namespace(**arch))
    if random_init is not None:
        torch.manual_seed(random_init)
    net = code.build_backbone(arch, teacher=True)
    if random_init is None:
        net.load_state_dict(weights, strict=True)
    net = net.eval().requires_grad_(False)
    if name == "convnext":
        if net.midloop:
            raise SystemExit("this checkpoint uses another loop order; the adapter does not cover it")
        model = LoopedConvNeXt(net, passes=net.stage_repeats)
    else:
        if net.itermode != "blockwise" or net.midloop:
            raise SystemExit("this checkpoint uses another loop order; the adapter does not cover it")
        model = LoopedViT(net, passes=(net.repeats,))
    model.name, model.fingerprint = name, fingerprint(net)
    model.parameters = sum(p.numel() for p in net.parameters())
    net.to(device)
    return model
