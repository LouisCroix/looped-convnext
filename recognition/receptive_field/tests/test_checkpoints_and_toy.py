"""Slim recognition checkpoints, safe loading, the checkpoint options and the toy script. CPU, no weights.

The recognition model code is not part of this package, so a folder with tiny stand-ins of the same interface is written to
a temporary directory. The checkpoints imitate training files: private-looking options, NumPy random-number states."""
import _path  # noqa: F401
import contextlib
import io
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

import measure_generator
import measure_recognition
import toy_field_growth
from erf import adapters, checkpoints, gradients
from gen_erf import generators
from tools import export_recognition_checkpoint as exporter

CNN = '''
import torch.nn as nn
class Stage(nn.Module):
    midloop = 0
    def __init__(self, c, repeats):
        super().__init__()
        self.stage, self.repeats = nn.Conv2d(c, c, 3, padding=1), repeats
    def forward(self, x):
        for _ in range(self.repeats):
            x = self.stage(x)
        return x
class RecurrentCNN(nn.Module):
    def __init__(self, stage_depths, stage_repeats, num_classes=10, convnext_version=1, drop_path_rate=0.,
                 conv_model="t", midloop=0):
        super().__init__()
        self.stage_depths = [int(v) for v in stage_depths.split(",")]
        self.stage_repeats = [int(v) for v in stage_repeats.split(",")]
        self.stage_feature_indices = [2 * i for i in range(len(self.stage_repeats))]
        layers = [Stage(4, r) for r in self.stage_repeats]
        self.stem = nn.Conv2d(3, 4, 16, 16)
        self.features = nn.ModuleList([m for s in layers for m in (s, nn.Identity())][:-1])
        self.head = nn.Linear(4, num_classes)
    def forward_features(self, x):
        x = self.stem(x)
        for f in self.features:
            x = f(x)
        return x
'''
VIT = '''
import torch, torch.nn as nn
class RecurrentViT5Small(nn.Module):
    def __init__(self, depth=6, repeats=6, image_size=224, num_classes=10, drop_path_rate=0., attention_backend="sdpa",
                 grad_checkpointing=False, architecture="vit5", model_size="small", qkv_bias=None, itermode="blockwise",
                 midloop=0, dynamic_input=False):
        super().__init__()
        self.depth, self.repeats, self.itermode, self.midloop, self.num_registers = depth, repeats, itermode, midloop, 2
        self.patch = nn.Conv2d(3, 8, 16, 16)
        self.extra = nn.Parameter(torch.randn(1, 3, 8))
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(8, 2, 16, 0., batch_first=True, norm_first=True)
                                     for _ in range(depth)])
        self.head = nn.Linear(8, num_classes) if num_classes else nn.Identity()
    def forward_features(self, x):
        t = self.patch(x).flatten(2).transpose(1, 2)
        e = self.extra.expand(len(t), -1, -1)
        t = torch.cat([e[:, :1], t, e[:, 1:]], 1)
        for _ in range(self.repeats):
            for b in self.blocks:
                t = b(t)
        return t
'''
DINO = '''
import torch.nn as nn
from recurrent_cnn import RecurrentCNN
from recurrent_vit5 import RecurrentViT5Small
def normalize_model_config(a):
    a.model_type = getattr(a, "model_type", "conv")
    return a
def build_backbone(a, teacher=False):
    if a.model_type == "vit":
        return RecurrentViT5Small(a.vit_depth, a.vit_repeats, a.global_size, 0, itermode=a.itermode, midloop=a.midloop)
    m = RecurrentCNN(a.arr1, a.arr2)
    m.head = nn.Identity()
    return m
'''
PRIVATE = {"data_root": "/private/someone/imagenet", "output_dir": "outputs/secret-run", "tracker_name": "secret-run",
           "tracker_entity": "someone", "resume": "/private/someone/latest.pt", "seed": 12345}
CONV = dict(convnext_version=2, conv_model="t", arr1="1,1", arr2="2,3", drop_path_rate=0.1, midloop=0)
SUP_VIT = dict(depth=2, repeats=3, image_size=224, drop_path_rate=0.0, attention_backend="sdpa", grad_checkpointing=False,
               architecture="vit5", model_size="small", qkv_bias=None, itermode="blockwise", midloop=0)
DINO_VIT = dict(model_type="vit", vit_model="t", vit_depth=2, vit_repeats=2, global_size=224, midloop=0,
                itermode="blockwise")
DINO_CONV = dict(convnext_version=2, conv_model="t", arr1="1,1", arr2="2,3")
# what a slim file keeps
ARCHITECTURE = {"sup_cnn": CONV, "sup_vit": SUP_VIT, "dino_cnn": DINO_CONV, "dino_vit": DINO_VIT}


def training_files(code, tmp):
    """-> four imitation training checkpoints: supervised and DINO, of both families"""
    m = adapters.import_model_code(code)
    cnn, vit = m["recurrent_cnn"].RecurrentCNN, m["recurrent_vit5"].RecurrentViT5Small
    models = {"sup_cnn": (CONV, cnn("1,1", "2,3")), "sup_vit": (SUP_VIT, vit(2, 3)),
              "dino_cnn": (DINO_CONV, cnn("1,1", "2,3")), "dino_vit": (dict(CONV, **DINO_VIT), vit(2, 2, num_classes=0))}
    files = {}
    for name, (options, model) in models.items():
        options, weights = dict(options, **PRIVATE), model.state_dict()
        raw = OrderedDict((k, v + 1) for k, v in weights.items())
        rest = dict(rng=np.random.RandomState(0).get_state(), optimizer={"note": "/private/someone"})
        if name.startswith("sup"):
            st = dict(arguments=options, model=raw, model_ema=weights, tracker={"id": "secret-run"}, **rest)
        else:
            teacher = {"backbone." + k: v for k, v in weights.items() if not k.startswith("head.")}
            st = dict(config=options, student=raw, teacher=dict(teacher, **{"head.w": torch.ones(2)}), **rest)
        files[name] = tmp / f"{name}.pt"
        torch.save(st, files[name])
    return files


def maps(path, code, **kw):
    adapter = adapters.load_recognition_model(path, code, "x", **kw)
    x = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(0)).requires_grad_(True)
    with gradients.plain_attention():
        f = adapter.feature_maps(x)
        return {t.name: gradients.cell_gradient(f[t.name], (7, 7), x)[0] for t in adapter.taps}


def test_slim_checkpoints(tmp):
    code = tmp / "code"
    code.mkdir()
    for name, text in (("recurrent_cnn", CNN), ("recurrent_vit5", VIT), ("imagenet_recurrent_cnn_dino", DINO)):
        (code / f"{name}.py").write_text(text)
    for name, src in training_files(code, tmp).items():
        out = tmp / "slim" / f"{name}.pt"
        sys.argv, printed = ["export", str(src), "--out", str(out), "--list_weights"], io.StringIO()
        with contextlib.redirect_stdout(printed):
            exporter.main()
        st = torch.load(out, weights_only=True)                                # PyTorch's own safe loader, no allow-list
        assert set(st) == {"format", "kind", "architecture", "model"} and st["architecture"] == ARCHITECTURE[name]
        assert st["kind"] == ("classifier" if name.startswith("sup") else "dino")
        for text in (out.read_bytes(), printed.getvalue().encode()):
            assert not any(word in text for word in (b"private", b"someone", b"secret", b"tracker", b"12345"))
        assert name.encode() not in out.read_bytes()                               # nor the name the file was written under
        assert all(f"{k} = {v!r}" in printed.getvalue() for k, v in st["architecture"].items())
        assert all(f"  {k}  " in printed.getvalue() for k in st["model"])
        full = checkpoints.read(src)                                           # EMA or teacher weights, not the raw ones
        right = full["model_ema"] if name.startswith("sup") else {
            k[len("backbone."):]: v for k, v in full["teacher"].items() if k.startswith("backbone.")}
        assert set(right) == set(st["model"]) and all(torch.equal(v, st["model"][k]) for k, v in right.items())
        a, b = maps(src, code), maps(out, code)                                    # the training file needs no trust either
        assert list(a) == list(b) and len(a) == {"sup_cnn": 5, "sup_vit": 3, "dino_cnn": 5, "dino_vit": 2}[name]
        assert all(torch.equal(a[k], b[k]) and a[k].sum() > 0 for k in a)
    before = src.read_bytes()
    assert "input file" in refuses(exporter.export, src, src) and src.read_bytes() == before
    st = dict(st, kind="classifier", architecture=dict(SUP_VIT, itermode="layerwise"),
              model={"head.weight": torch.ones(10, 8)})
    keep, torch.nn.Module.load_state_dict = torch.nn.Module.load_state_dict, lambda *a, **k: None
    try:                                                                       # the stored loop order reaches the model
        torch.save(st, tmp / "layerwise.pt")
        adapters.load_recognition_model(tmp / "layerwise.pt", code)
        raise AssertionError("a layerwise ViT was accepted")
    except ValueError as e:
        assert "plain looping" in str(e)
    finally:
        torch.nn.Module.load_state_dict = keep


def refuses(f, *args, **kw):
    try:
        f(*args, **kw)
    except SystemExit as e:
        return str(e)
    raise AssertionError("no SystemExit")


def test_refusals(tmp):
    torch.save({"x": Path("a")}, tmp / "odd.pt")                                   # an object outside the allow-list
    assert "--trust_checkpoint" in refuses(checkpoints.read, tmp / "odd.pt")
    assert checkpoints.read(tmp / "odd.pt", trust=True)["x"] == Path("a")
    assert "unknown layout" in refuses(checkpoints.unpack, {"weights": {}})
    assert "arr1" in refuses(checkpoints.clean_architecture, "classifier", dict(CONV, arr1="/private/path"))
    assert "arr2" in refuses(checkpoints.clean_architecture, "dino", {k: v for k, v in DINO_CONV.items() if k != "arr2"})
    older = {k: v for k, v in DINO_VIT.items() if k != "vit_model"}                # tiny is the default of the model code
    assert checkpoints.clean_architecture("dino", older) == older


def test_generator_layouts(tmp):
    """Exported and training files of a generator: averaged weights, and which entry names the model."""
    (tmp / "gen" / "looped_gen").mkdir(parents=True)
    (tmp / "gen" / "looped_gen" / "__init__.py").write_text(
        "import torch.nn as nn\n"
        "def make(source, name):\n    m = nn.Linear(2, 1)\n    m.made_from = (source, name)\n    return m\n"
        "def build_model(name): return make('name', name)\n"
        "def build_from_config(config): return make('config', config['x'])\n")
    raw, ema = [{"weight": torch.full((1, 2), v), "bias": torch.zeros(1)} for v in (1.0, 2.0)]
    exported = dict(name="A", config={"x": "B"}, step=7, state_dict=ema)
    for st, arch, made_from in ((exported, None, ("config", "B")), (exported, "C", ("name", "C")),
                                (dict(name="A", model=raw, ema=ema, step=7), None, ("name", "A")),
                                (dict(model=raw, ema=ema, step=7), "C", ("name", "C"))):
        torch.save(st, tmp / "g.pt")
        model, step = generators.load_generator(tmp / "g.pt", tmp / "gen", arch)
        assert model.made_from == made_from and step == 7 and torch.equal(model.weight, ema["weight"])
    torch.save(dict(model=raw, ema=ema), tmp / "g.pt")
    assert "--arch" in refuses(generators.load_generator, tmp / "g.pt", tmp / "gen")


def test_checkpoint_options(tmp):
    """--checkpoint and --ckpt are the same option of both scripts, and --trust_checkpoint reaches the loader."""
    seen = []

    def stop(path, *args):
        seen.append((path, args[-1]))
        raise SystemExit

    keep = adapters.load_recognition_model, measure_generator.generators.load_generator, sys.argv
    try:
        adapters.load_recognition_model = measure_generator.generators.load_generator = stop
        for script in (measure_recognition, measure_generator):
            for option in ("--ckpt", "--checkpoint"):
                for trust in ([], ["--trust_checkpoint"]):
                    sys.argv = ["measure", option, "file.pt"] + trust
                    refuses(script.main)
    finally:
        adapters.load_recognition_model, measure_generator.generators.load_generator, sys.argv = keep
    assert seen == [("file.pt", False), ("file.pt", True)] * 4


def test_toy_growth(tmp):
    """The table of THEORY.md: growth exponents within a tolerance, and the first three passes on the large grid."""
    table = {"plain": (0.51, 0.99, 0.03), "convnext, 14 x 14": (0.24, 0.56, 0.05)}
    for name, (width, area, tolerance) in table.items():
        widths, areas, gw, ga = toy_field_growth.measure(name)
        assert abs(gw - width) < tolerance and abs(ga - area) < tolerance, (name, gw, ga)
        assert list(areas) == sorted(set(areas))
        assert abs(widths[0] - 2) < 0.2                       # one flat 7 x 7 kernel: variance (7^2 - 1) / 12 = 4 per axis
    _, fresh, _, _ = toy_field_growth.measure("convnext, 14 x 14", fresh=True)     # sharing does not narrow the field
    assert fresh[0] == areas[0] and all(a > b for a, b in zip(areas[1:], fresh[1:])), (areas, fresh)
    _, areas, _, _ = toy_field_growth.measure("convnext", passes=(1, 2, 3))
    assert all(abs(a - b) <= 2 for a, b in zip(areas, (13, 23, 29))), areas
    _, areas, _, _ = toy_field_growth.measure("attention, 14 x 14", passes=(1, 8))
    assert areas[0] == 1 and areas[1] > 20


if __name__ == "__main__":
    torch.manual_seed(0)
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            with tempfile.TemporaryDirectory() as d:
                f(Path(d))
            print("ok", name)
