"""Paths and helpers shared by the tests in this folder."""
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

RECOGNITION = Path(__file__).resolve().parents[1]
REPO = RECOGNITION.parent
REFERENCE_REPO = os.environ.get("REFERENCE_REPO", "")
DEVICE = os.environ.get("SPEED_TEST_DEVICE", "cpu")
HAS_COMPILER = shutil.which(os.environ.get("CXX") or "g++") is not None
sys.path.insert(0, str(RECOGNITION))


def relative(actual, expected):
    """Relative L2 distance; absolute if the expected tensor is zero."""
    actual, expected = actual.detach().double(), expected.detach().double()
    scale = expected.norm()
    return ((actual - expected).norm() / (scale if scale > 0 else 1)).item()


def differences(a, b, path="", *, skip=(), tensors=torch.equal):
    """Paths at which two nested values differ. skip: keys to leave out."""
    if isinstance(a, torch.Tensor):
        same = isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and tensors(a, b)
        return [] if same else [path]
    if isinstance(a, np.ndarray):
        return [] if np.array_equal(a, b) else [path]
    if isinstance(a, dict):
        keys_a, keys_b = [k for k in a if k not in skip], [k for k in b if k not in skip]
        if keys_a != keys_b:
            return [f"{path}: keys {sorted(map(str, set(keys_a) ^ set(keys_b)))} (or their order)"]
        return [d for k in keys_a for d in differences(a[k], b[k], f"{path}/{k}", skip=skip, tensors=tensors)]
    if isinstance(a, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            return [path]
        return [d for i, (x, y) in enumerate(zip(a, b))
                for d in differences(x, y, f"{path}/{i}", skip=skip, tensors=tensors)]
    return [] if type(a) is type(b) and a == b else [path]


def run_tests(namespace):
    """All tests of a file, or those named on the command line."""
    for name, test in list(namespace.items()):
        if name.startswith("test_") and name in (sys.argv[1:] or [name]):
            print(f"{name}: {test() or 'ok'}", flush=True)
