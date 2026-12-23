"""Recognition models: the interface the measurement needs, and adapters for the two looped families of the paper.

INTERFACE. Any looped model can be measured if it is wrapped in an object with

    name                 text, used in file names
    taps                 list of Tap(name, stage, pass_index): one entry per feature map to measure, in forward order
    feature_maps(x)      runs the model on images x (B, 3, H, W) and returns {tap name: (B, C, h, w) feature map}; the maps
                         must still be attached to the autograd graph of x

Token models return the patch tokens arranged as a map (`gradients.tokens_to_map`), without class or register tokens.
The easiest way to write feature_maps is to record every call of the shared block or stage during the model's own forward
pass, as `LoopedConvNeXt` and `LoopedViT` do below with `CallRecorder`; nothing in the model has to change.

Model code defaults to the repository's dino or recognition directory according to checkpoint kind.
Use --code or RECOGNITION_CODE to select another checkout.
"""
import importlib
import inspect
import os
import sys
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path

from . import checkpoints, fallbacks
from .gradients import CallRecorder, freeze, tokens_to_map


@dataclass(frozen=True)
class Tap:
    name: str
    stage: int          # 1-based stage of a hierarchical model; 0 for a single-stage model
    pass_index: int     # 1-based


class LoopedConvNeXt:
    """Four-stage looped ConvNeXt: the feature map of every stage after every pass of that stage."""

    def __init__(self, model, name="convnext"):
        self.model, self.name = model, name
        self.stages = [model.features[i] for i in model.stage_feature_indices]
        for s in self.stages:
            if s.midloop:
                raise ValueError("this adapter covers plain looping only: every block of a stage in every pass")
        self.taps = [Tap(f"stage{k}_pass{p}", k, p) for k, s in enumerate(self.stages, 1) for p in range(1, s.repeats + 1)]

    def feature_maps(self, x):
        recorders = [CallRecorder(s.stage) for s in self.stages]
        for r in recorders:
            r.__enter__()
        try:
            self.model.forward_features(x)
        finally:
            for r in recorders:
                r.__exit__()
        maps = [m for r in recorders for m in r.outputs]
        assert len(maps) == len(self.taps)
        return {t.name: m for t, m in zip(self.taps, maps)}


class LoopedViT:
    """Looped ViT: the patch tokens after every pass (all blocks once), before the final normalisation. The class token
    (first) and the register tokens (last) take part in the forward pass but are not probed."""

    def __init__(self, model, name="vit"):
        if model.itermode != "blockwise" or model.midloop:
            raise ValueError("this adapter covers plain looping only: all blocks in order, repeated")
        self.model, self.name = model, name
        self.registers = model.num_registers
        self.taps = [Tap(f"pass{p}", 0, p) for p in range(1, model.repeats + 1)]

    def feature_maps(self, x):
        with CallRecorder(self.model.blocks[-1]) as rec:
            self.model.forward_features(x)
        assert len(rec.outputs) == len(self.taps)
        out = {}
        for t, h in zip(self.taps, rec.outputs):
            patches = h[:, 1:h.shape[1] - self.registers]
            grid = int(round(patches.shape[1] ** 0.5))
            out[t.name] = tokens_to_map(patches, grid)
        return out


# --------------------------------------------------------------------------------------- loading the paper's models
def import_model_code(folder=None, kind="dino"):
    root = Path(__file__).resolve().parents[3]
    folder = folder or os.environ.get("RECOGNITION_CODE") or root / ("dino" if kind == "dino" else "recognition")
    folder = Path(folder).expanduser().resolve()
    if not (folder / "recurrent_cnn.py").is_file():
        raise SystemExit(f"{folder} does not contain recurrent_cnn.py")
    fallbacks.install()
    # An external model directory can supply its own "recurrent_cnn".
    # Scope that name to this import so both backbones can run in one process.
    previous = sys.modules.pop("recurrent_cnn", None)
    sys.path.insert(0, str(folder))
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True       # leave the user's folder as it is
    try:
        names = ["recurrent_cnn", "recurrent_vit5"]
        if kind == "dino":
            names.append("imagenet_recurrent_cnn_dino")
        return {n: importlib.import_module(n) for n in names}
    finally:
        sys.dont_write_bytecode = keep
        sys.path.remove(str(folder))
        sys.modules.pop("recurrent_cnn", None)
        if previous is not None:
            sys.modules["recurrent_cnn"] = previous


def _backbone(dino, architecture, weights):
    a = Namespace(**architecture)
    dino.normalize_model_config(a)
    a.drop_path_rate = 0.0
    model = dino.build_backbone(a, teacher=True)
    model.load_state_dict(weights, strict=True)
    return model


def _classifier(code, a, weights):
    """Supervised classifier: averaged (EMA) weights, loaded strictly into the constructor the run used."""
    classes = weights["head.weight"].shape[0]
    if "arr1" in a:
        model = code["recurrent_cnn"].RecurrentCNN(
            a["arr1"], a["arr2"], num_classes=classes, convnext_version=a["convnext_version"],
            drop_path_rate=a["drop_path_rate"], conv_model=a["conv_model"], midloop=a.get("midloop", 0),
            **({"kernel_size": a["kernel_size"]} if "kernel_size" in a else {}))
    else:
        vit = code["recurrent_vit5"].RecurrentViT5Small
        default = {k: p.default for k, p in inspect.signature(vit).parameters.items()}
        optional = {k: a.get(k, default[k]) for k in ("architecture", "model_size", "qkv_bias", "itermode", "midloop")}
        model = vit(depth=a["depth"], repeats=a["repeats"], image_size=a["image_size"], num_classes=classes,
                    drop_path_rate=a["drop_path_rate"], attention_backend=a["attention_backend"],
                    grad_checkpointing=a["grad_checkpointing"], **optional)
    model.load_state_dict(weights, strict=True)
    return model


def load_recognition_model(checkpoint, code=None, name=None, device="cpu", trust=False):
    """Checkpoint of a looped ConvNeXt or looped ViT -> adapter. The layouts are listed in erf/checkpoints.py: slim files,
    DINO teacher backbones, and full DINO or supervised training checkpoints. trust: see checkpoints.read."""
    kind, architecture, weights = checkpoints.unpack(checkpoints.read(checkpoint, trust), checkpoint)
    modules = import_model_code(code, kind)
    if kind == "dino":
        model = _backbone(modules["imagenet_recurrent_cnn_dino"], architecture, weights)
    else:
        model = _classifier(modules, architecture, weights)
    model = freeze(model).to(device)
    adapter = LoopedConvNeXt if hasattr(model, "stage_feature_indices") else LoopedViT
    return adapter(model, name or Path(checkpoint).stem)


def layout(adapter):
    """Blocks per pass and passes, for the result file."""
    m = adapter.model
    if isinstance(adapter, LoopedConvNeXt):
        return {"kind": "convnext", "depths": [int(d) for d in m.stage_depths], "passes": [int(r) for r in m.stage_repeats]}
    if isinstance(adapter, LoopedViT):
        return {"kind": "vit", "depths": [int(m.depth)], "passes": [int(m.repeats)]}
    return {"kind": type(adapter).__name__}
