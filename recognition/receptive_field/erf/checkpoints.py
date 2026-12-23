"""Reading checkpoint files, and the layouts of the recognition checkpoints.

SAFE LOADING. Files are opened with torch.load(weights_only=True), which runs no code stored in the file. Full training
checkpoints of the recognition models also hold NumPy arrays (random-number states), so the few NumPy names needed to
rebuild an array are allowed as well. Anything else in a file is refused unless the caller asks for full unpickling.

LAYOUTS of a recognition checkpoint, all dictionaries:

    slim                 format = SLIM_FORMAT, kind, architecture, model; written by tools/export_recognition_checkpoint.py
    DINO backbone        architecture, model
    DINO training        config, teacher (names start with "backbone."), and more
    supervised training  arguments, model_ema, and more

`unpack` reduces all of them to (kind, architecture, weights). kind is "dino" or "classifier"; the weights are the DINO
teacher backbone or the averaged (EMA) weights of the classifier. A training checkpoint keeps all options of its run in
that dictionary, paths and tracker names included; `clean_architecture` picks the entries that define the network.
"""
import pickle
import re

import numpy as np
import torch

SLIM_FORMAT = "looped-recognition-slim-1"

# (needed, optional) entries of the architecture description, per kind of checkpoint and family
_CONVNEXT = ("convnext_version", "conv_model", "arr1", "arr2")
ARCHITECTURE_KEYS = {
    ("dino", "convnext"): (_CONVNEXT, ("model_type",)),
    ("dino", "vit"): (("model_type", "vit_depth", "vit_repeats", "global_size", "midloop", "itermode"),
                      ("vit_model", "dynamic_input", "attention_backend", "grad_checkpointing")),   # no vit_model: tiny
    ("classifier", "convnext"): (_CONVNEXT + ("drop_path_rate",), ("midloop", "kernel_size")),
    ("classifier", "vit"): (("depth", "repeats", "image_size", "drop_path_rate", "attention_backend", "grad_checkpointing"),
                            ("architecture", "model_size", "qkv_bias", "itermode", "midloop")),
}


def _numpy_names():
    core = getattr(np, "_core", None) or np.core
    return [core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype("uint32"))]


def read(path, trust=False):
    """trust=True unpickles files that the safe loader refuses. That can run code stored in the file."""
    try:
        with torch.serialization.safe_globals(_numpy_names()):
            return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        if not trust:
            raise SystemExit(f"{path}: the safe loader refused this file. If you trust its source, add --trust_checkpoint. "
                             "A damaged or incomplete file is refused too.")
    return torch.load(path, map_location="cpu", weights_only=False)


def unpack(st, source="checkpoint"):
    """-> kind, architecture (every entry the file has), weights."""
    if st.get("format") == SLIM_FORMAT:
        return st["kind"], dict(st["architecture"]), st["model"]
    if "architecture" in st and "model" in st:
        return "dino", dict(st["architecture"]), st["model"]
    if "teacher" in st and "config" in st:
        return "dino", dict(st["config"]), {k[len("backbone."):]: v for k, v in st["teacher"].items()
                                            if k.startswith("backbone.")}
    if "model_ema" in st and "arguments" in st:
        return "classifier", dict(st["arguments"]), st["model_ema"]
    raise SystemExit(f"{source}: unknown layout, keys {sorted(st)[:12]}")


def family(kind, architecture):
    if kind == "dino":
        return {"conv": "convnext", "vit": "vit"}[architecture.get("model_type", "conv")]
    return "convnext" if "arr1" in architecture else "vit"


def clean_architecture(kind, architecture):
    """Only the entries that define the network, each a number, a flag, None, or a short plain word or list."""
    needed, optional = ARCHITECTURE_KEYS[kind, family(kind, architecture)]
    missing = [k for k in needed if k not in architecture]
    if missing:
        raise SystemExit(f"the checkpoint does not describe its network: {missing} missing")
    out = {k: architecture[k] for k in needed + optional if k in architecture}
    for k, v in out.items():
        for x in v if isinstance(v, (list, tuple)) else [v]:
            plain_word = isinstance(x, str) and re.fullmatch(r"[\w,.-]{0,32}", x)
            if not (x is None or isinstance(x, (bool, int, float)) or plain_word):
                raise SystemExit(f"unexpected value in the architecture description: {k} = {v!r}")
    return out
