"""Model-side switches against the original code, on random weights. CPU by default, no data."""
import copy
import importlib.util
import os
import subprocess
import sys
import tempfile
from argparse import ArgumentParser, BooleanOptionalAction
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from _common import DEVICE, HAS_COMPILER, REFERENCE_REPO, RECOGNITION, differences, relative
import speedups
from recurrent_cnn import RecurrentCNN

MODELS = [
    dict(stage_depths="3,1,2,1", stage_repeats="2,2,3,2", convnext_version=2, conv_model="a"),
    dict(stage_depths="3,3,1,0", stage_repeats="2,3,2,0", convnext_version=2, conv_model="a", midloop=1, kernel_size=3),
    dict(stage_depths="1,2,1,1", stage_repeats="2,1,3,1", convnext_version=1),
    dict(stage_depths="1,1,1,0", stage_repeats="1,2,2,0", convnext_version=2, conv_model="a", kernel_size=4),
]
TINY = dict(stage_depths="1,1,0,0", stage_repeats="1,2,0,0", convnext_version=2, conv_model="a")


def build(config, cls=RecurrentCNN, dtype=torch.float32):
    torch.manual_seed(0)
    model = cls(num_classes=10, drop_path_rate=0.5, **config).to(DEVICE, dtype)
    for name, parameter in model.named_parameters():
        if ".grn." in name or name.endswith("layer_scale"):  # (nearly) zero at initialization
            torch.nn.init.normal_(parameter, std=0.3)
    return model


def generator_state():
    return torch.cuda.get_rng_state() if DEVICE == "cuda" else torch.get_rng_state()


def step(model, images, amp=None):
    """One training step and one evaluation, as nested values. amp: None or the autocast dtype."""
    context = torch.autocast(DEVICE, amp) if amp else nullcontext()
    torch.manual_seed(5)
    model.train().zero_grad(set_to_none=True)
    with context:
        train = model(images)[0]
    train.float().logsumexp(1).sum().backward() if amp else train.logsumexp(1).sum().backward()
    result = {"train": train.detach(), "generator": generator_state(),
              "gradients": {name: p.grad for name, p in model.named_parameters()}}
    model.eval()
    with torch.no_grad(), context:
        result["eval"], result["residuals"] = model(images, log_residuals=True)
    return result


def images(dtype=torch.float32):
    return torch.randn(6, 3, 64, 64, device=DEVICE, dtype=dtype, generator=torch.Generator(DEVICE).manual_seed(1))


def reference_class():
    path = Path(REFERENCE_REPO) / "recognition" / "recurrent_cnn.py"
    spec = importlib.util.spec_from_file_location("reference_recurrent_cnn", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RecurrentCNN


def test_default_is_identical_to_reference():
    if not REFERENCE_REPO:
        return "skipped, set REFERENCE_REPO"
    # Without this, cuDNN and scatter kernels need not repeat themselves on a GPU.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    try:
        for config in MODELS:
            mine, reference = build(config), build(config, reference_class())
            assert not differences(dict(reference.state_dict()), dict(mine.state_dict()))
            assert [n for n, _ in mine.named_modules()] == [n for n, _ in reference.named_modules()]
            for amp in (None, torch.bfloat16):
                found = differences(step(reference, images(), amp), step(mine, images(), amp))
                assert not found, (config, amp, found[:5])
    finally:
        torch.use_deterministic_algorithms(False)


def check_switches(dtype, amp, limit, *, backend, fast_grn, compiled, models=MODELS):
    worst = 0.0
    for config in models:
        original = build(config, dtype=dtype)
        fast = copy.deepcopy(original)
        if fast_grn and config["convnext_version"] == 2:
            speedups.enable_fast_grn(fast)
        if compiled:
            speedups.compile_model(fast, backend)
        assert list(fast.state_dict()) == list(original.state_dict())
        expected, actual = step(original, images(dtype), amp), step(fast, images(dtype), amp)
        # Equal logits at drop rates up to 0.5 also mean equal DropPath masks.
        assert torch.equal(expected["generator"], actual["generator"])
        for key in ("train", "eval"):
            worst = max(worst, relative(actual[key], expected[key]))
        for name, gradient in expected["gradients"].items():
            mine = actual["gradients"][name]
            assert mine.dtype == gradient.dtype and mine.is_contiguous(), name
            worst = max(worst, relative(mine, gradient))
        assert worst < limit, (config, worst)
    return f"ok, largest relative difference {worst:.1e}"


def test_fast_grn_float64():
    return check_switches(torch.float64, None, 1e-11, backend="", fast_grn=True, compiled=False)


def test_fast_grn_float32():
    return check_switches(torch.float32, None, 1e-3, backend="", fast_grn=True, compiled=False)


def test_fast_grn_of_a_zero_channel():
    x = torch.randn(2, 4, 4, 3, dtype=torch.float64)
    x[..., 1] = 0
    gamma, beta = torch.randn(2, 1, 1, 1, 3, dtype=torch.float64)
    inputs = [t.requires_grad_() for t in (x, gamma, beta)]
    assert torch.autograd.gradcheck(lambda x: speedups.FastGRN.apply(x, gamma, beta, 1e-6),
                                    torch.randn(2, 3, 3, 4, dtype=torch.float64)[..., :3].requires_grad_())
    layer = speedups.GlobalResponseNorm(3).double()
    layer.gamma.data, layer.beta.data = gamma.data, beta.data
    weight = torch.randn_like(x)
    mine = torch.autograd.grad((speedups.FastGRN.apply(*inputs, 1e-6) * weight).sum(), inputs)
    theirs = torch.autograd.grad((layer(x) * weight).sum(), [x, layer.gamma, layer.beta])
    assert max(relative(a, b) for a, b in zip(mine, theirs)) < 1e-12


def test_compiled_structure_float64():
    """The compiled block without code generation (backend aot_eager): needs no compiler."""
    return check_switches(torch.float64, None, 1e-11, backend="aot_eager", fast_grn=False, compiled=True)


def test_compile_float64():
    if not HAS_COMPILER:
        return "skipped, no C++ compiler"
    return check_switches(torch.float64, None, 1e-11, backend="inductor", fast_grn=False, compiled=True, models=MODELS[:1])


def test_all_switches_float32():
    if not HAS_COMPILER:
        return "skipped, no C++ compiler"
    models = MODELS if DEVICE == "cuda" else [MODELS[0], MODELS[2]]  # compiling for a CPU is slow
    return check_switches(torch.float32, None, 1e-3, backend="inductor", fast_grn=True, compiled=True, models=models)


def test_all_switches_autocast():
    if DEVICE != "cuda" or not HAS_COMPILER:
        return "skipped, needs SPEED_TEST_DEVICE=cuda and a C++ compiler"
    return "; ".join(
        f"{dtype} " + check_switches(torch.float32, dtype, 0.2, backend="inductor", fast_grn=True, compiled=True, models=models)
        for dtype, models in ((torch.bfloat16, MODELS), (torch.float16, MODELS[:1])))


def test_copy_of_a_compiled_model_uses_its_own_weights():
    """ModelEmaV3 copies the model; a compiled copy must not evaluate the weights of the original."""
    model = build(TINY)
    speedups.enable_fast_grn(model)
    speedups.compile_model(model, "aot_eager")
    clone, original = copy.deepcopy(model), build(TINY)
    with torch.no_grad():
        for parameter in [*clone.parameters(), *original.parameters()]:
            parameter.mul_(1.1)
    assert relative(step(clone, images())["eval"], step(original, images())["eval"]) < 1e-4
    speedups.compile_model(clone, "aot_eager")
    assert relative(step(clone, images())["eval"], step(original, images())["eval"]) < 1e-4


def preflight(models, **options):
    loader = torch.utils.data.DataLoader(range(7), batch_size=4)
    return speedups.compile_with_preflight(
        models, loader, device=torch.device(DEVICE), autocast=nullcontext, image_size=32,
        train_batch_size=6, backend="aot_eager", **options)


def test_preflight_leaves_no_trace_and_compiles_everything():
    model, ema = build(TINY).train(), build(TINY).eval()
    weights = copy.deepcopy(model.state_dict())
    before = torch.get_rng_state(), generator_state()
    summary = preflight([model, ema], fast_grn=True)
    assert not differences(before, (torch.get_rng_state(), generator_state()))
    assert not differences(dict(weights), dict(model.state_dict()))
    assert model.training and not ema.training and all(p.grad is None for p in model.parameters())
    graphs = speedups.compiled_graphs()
    x = torch.randn(6, 3, 32, 32, device=DEVICE)
    model.train()(x)[0].sum().backward()
    with torch.no_grad():
        for m in (model, ema):
            m.eval()(x[:4]), m(x[:3])
    assert speedups.compiled_graphs() == graphs, "recompiled after the pre-flight"
    preflight([build(TINY)], fast_grn=True)
    assert speedups.compiled_graphs() == graphs, "a second model of the same shape reuses the graphs"
    return "ok, " + summary.split(";")[0]


def expect_error(text, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except Exception as exc:
        assert text in str(exc), str(exc)
        return
    raise AssertionError(f"no error containing {text!r}")


def test_failures_are_loud():
    saved = os.environ.get("CXX")
    os.environ["CXX"] = "no-such-compiler"
    try:
        expect_error("needs a C++ compiler", preflight, [build(TINY)])
    finally:
        os.environ.pop("CXX") if saved is None else os.environ.update(CXX=saved)
    if not HAS_COMPILER:
        return "partly skipped, no C++ compiler"
    for variable in ("TORCH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE"):
        disabled = subprocess.run(
            [sys.executable, "-c", "from test_model import *; preflight([build(TINY)])"], cwd=Path(__file__).parent,
            env={**os.environ, variable: "1"}, capture_output=True, text=True)
        assert disabled.returncode and "--compile failed" in disabled.stderr, disabled.stderr[-2000:]
    broken = build(TINY)
    with torch.no_grad():
        broken.head.bias.fill_(float("nan"))
    expect_error("logits differ", preflight, [broken])
    # A changed formula must not pass as rounding.
    original = speedups._v2_branch
    speedups._v2_branch = lambda block, inputs: 1.5 * original(block, inputs)
    try:
        expect_error("logits differ", preflight, [build(TINY)])
    finally:
        speedups._v2_branch = original
    # Beyond the recompile limit PyTorch would by default continue uncompiled.
    speedups.configure_compiler()
    limit, torch._dynamo.config.recompile_limit = torch._dynamo.config.recompile_limit, 1
    try:
        double = torch.compile(lambda x: 2 * x, backend="aot_eager", dynamic=False)
        expect_error("recompile_limit_hit", lambda: [double(torch.ones(n)) for n in range(2, 6)])
    finally:
        torch._dynamo.config.recompile_limit = limit


def test_which_switches_are_on():
    parser = ArgumentParser()
    speedups.add_speed_arguments(parser).add_argument("--joint-validation", action=BooleanOptionalAction)
    nothing = dict(compile=False, fast_grn=False, joint_validation=False)
    everything = dict(compile=True, fast_grn=True, joint_validation=True)
    cases = [  # options, switches with a CUDA device, without one, and what to fall back to with a CUDA device
        ("", everything, nothing, nothing),
        ("--fast", everything, everything, None),
        ("--no-fast", nothing, nothing, None),
        ("--no-compile", {**everything, "compile": False}, nothing, None),
        ("--no-fast-grn", {**everything, "fast_grn": False}, nothing, nothing),
        ("--joint-validation", everything, {**nothing, "joint_validation": True}, {**nothing, "joint_validation": True}),
        ("--compile", everything, {**nothing, "compile": True}, None),
        ("--no-fast --compile", {**nothing, "compile": True}, {**nothing, "compile": True}, None),
        ("--fast --no-compile", {**everything, "compile": False}, {**everything, "compile": False}, None),
    ]
    for options, on_cuda, elsewhere, expected_fallback in cases:
        for cuda, expected in ((True, on_cuda), (False, elsewhere)):
            args = parser.parse_args(options.split())
            fallback = speedups.resolve_speed_arguments(args, convnext_version=2, cuda=cuda)
            fast = "--fast" in options.split() or cuda and "--no-fast" not in options.split()
            assert speedups.speed_settings(args) == {"fast": fast, **expected}, (options, cuda, args)
            if cuda and args.compile:
                assert fallback == (expected_fallback and {"fast": False, **expected_fallback}), (options, fallback)
    args = parser.parse_args([])
    speedups.resolve_speed_arguments(args, convnext_version=1, cuda=True)
    assert args.compile and args.joint_validation and not args.fast_grn, "ConvNeXt V1 has no GRN"
    expect_error("needs ConvNeXt V2", speedups.resolve_speed_arguments, parser.parse_args(["--fast-grn"]),
                 convnext_version=1, cuda=True)


def test_fall_back_restores_the_original_code():
    """The check fails after everything was compiled; the model must then behave as if nothing had happened."""
    class Log:
        def __init__(self):
            self.warnings = []

        def info(self, *_):
            pass

        def warning(self, message, *values):
            self.warnings.append(message % values)

    def attempt(model, fallback, log):
        args = SimpleNamespace(fast=True, compile=True, fast_grn=True, rank=0)
        loader = torch.utils.data.DataLoader(range(7), batch_size=4)
        speedups.compile_or_fall_back(
            args, fallback, [model], loader, log=log, device=torch.device(DEVICE), autocast=nullcontext,
            image_size=32, train_batch_size=6, backend="aot_eager")
        return args

    limits, fallback = dict(speedups.MAX_LOGIT_DIFFERENCE), dict(fast=False, compile=False, fast_grn=False)
    speedups.MAX_LOGIT_DIFFERENCE.update({True: 0, False: 0})
    try:
        for config in (TINY, dict(TINY, convnext_version=1, conv_model="t")):
            model, log = build(config), Log()
            args = attempt(model, fallback, log)
            assert vars(args) == {**fallback, "rank": 0}
            assert len(log.warnings) == 1 and "logits differ" in log.warnings[0], log.warnings
            for module, untouched in zip(model.modules(), build(config).modules(), strict=True):
                assert vars(module).keys() - vars(untouched).keys() <= {"_drop_path_prob"}  # set by every forward pass
            graphs = speedups.compiled_graphs()
            if DEVICE == "cpu":
                assert not differences(step(build(config), images()), step(model, images()))
            assert speedups.compiled_graphs() == graphs, "still compiled"
        expect_error("logits differ", attempt, build(TINY), None, Log())
    finally:
        speedups.MAX_LOGIT_DIFFERENCE.update(limits)


def _failing_rank(rank, address):
    dist.init_process_group("gloo", init_method=address, rank=rank, world_size=2, timeout=timedelta(seconds=120))
    if rank == 1:
        os.environ["CXX"] = "no-such-compiler"
    expect_error("rank 1: RuntimeError: --compile needs a C++ compiler", preflight, [build(TINY)])
    dist.destroy_process_group()


def test_failure_on_one_rank_stops_all():
    if not HAS_COMPILER:
        return "skipped, no C++ compiler"
    with tempfile.TemporaryDirectory() as folder:
        mp.spawn(_failing_rank, args=(f"file://{folder}/store",), nprocs=2)


if __name__ == "__main__":
    from _common import run_tests
    speedups.configure_compiler() if HAS_COMPILER else None
    run_tests(globals())
