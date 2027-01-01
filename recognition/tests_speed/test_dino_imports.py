"""The scripts in dino/ share files with recognition/ through symlinks; each must still find everything it imports."""
import importlib
import importlib.util
import sys
import types

from _common import RECOGNITION, REPO

DINO = REPO / "dino"


def test_dino_scripts_start():
    sys.path[:] = [str(DINO)] + [path for path in sys.path if path != str(RECOGNITION)]
    if importlib.util.find_spec("einops") is None:  # used by the ViT-5 code only, and not at import time
        sys.modules["einops"] = types.SimpleNamespace(rearrange=None, repeat=None)
    names = [path.stem for path in sorted(DINO.glob("*.py"))]
    for name in names:
        module = importlib.import_module(name)
        assert module.__file__ == str(DINO / f"{name}.py"), module.__file__
    return f"ok, {len(names)} files"


if __name__ == "__main__":
    from _common import run_tests
    run_tests(globals())
