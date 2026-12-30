"""The training and loop-evaluation command lines on the CPU, with a small made-up image folder."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from _common import HAS_COMPILER, REFERENCE_REPO, REPO, differences, relative

TRAINER = "recognition/imagenet_recurrent_cnn_official.py"
LOOP_EVAL = "recognition/imagenet_recurrent_cnn_loop_eval.py"
OPTIONS = {"fast", "compile", "fast_grn", "joint_validation"}
# Paths, times and (after a resume) the tracker name differ between runs. New options appear among the arguments only.
RUN_KEYS = {"output_dir", "resume", "wandb_dir", "wandb_project", "epoch_sec", "elapsed_sec", *OPTIONS}
FOLDER = Path(tempfile.mkdtemp(prefix="looped_convnext_test_"))
RUNS = {}
# Runs a script on the CPU with the default switches of a CUDA device. FAILING_RANK finds no C++ compiler.
AS_ON_CUDA = """import os, runpy, sys
import speedups
if __name__ == "__main__":
    resolve = speedups.resolve_speed_arguments
    speedups.resolve_speed_arguments = lambda args, **options: resolve(args, **{**options, "cuda": True})
    if os.environ.get("RANK", "0") == os.environ.get("FAILING_RANK"):
        os.environ["CXX"] = "no-such-compiler"
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
"""
FALL_BACK = "Running the original, slower code"


def make_images():
    (FOLDER / "as_on_cuda.py").write_text(AS_ON_CUDA)
    generator = np.random.default_rng(0)
    for split, count in (("train", 5), ("val", 3)):
        for label in range(10):
            folder = FOLDER / "data" / split / f"{label:02d}"
            folder.mkdir(parents=True)
            for index in range(count):
                pixels = generator.integers(0, 256, (6, 6, 3), dtype=np.uint8)
                Image.fromarray(pixels).resize((48, 48), Image.BICUBIC).save(folder / f"{index}.png")


def launch(repo, script, ranks, *arguments, as_on_cuda=False, failing_rank=None, error=None):
    """Returns the output. error: text of the failure that is expected."""
    command = [sys.executable]
    if ranks > 1:
        command += ["-m", "torch.distributed.run", "--standalone", "--local_addr=127.0.0.1", f"--nproc_per_node={ranks}"]
    command += [str(FOLDER / "as_on_cuda.py")] if as_on_cuda else []
    command += [script, *map(str, arguments), "--data-root", str(FOLDER / "data"), "--device", "cpu", "--no-amp"]
    environment = {**os.environ, "PYTHONPATH": f"{Path(repo) / 'recognition'}:{os.environ.get('PYTHONPATH', '')}"}
    if failing_rank is not None:
        environment["FAILING_RANK"] = str(failing_rank)
    done = subprocess.run(command, cwd=repo, capture_output=True, text=True, env=environment)
    output = done.stdout + done.stderr
    assert (done.returncode == 0) if error is None else (done.returncode and error in output), output[-9000:]
    return output


def train(name, *options, repo=REPO, ranks=2, resume=None, **launch_options):
    """Two epochs, or the second one only if resume names a finished run. Returns the output folder."""
    if name in RUNS:
        return RUNS[name]
    # The trainer appends the architecture to the folder it is given.
    folder = FOLDER / f"{name}_convnextV2A_ARR1-1-2-0-0_ARR2-2-2-0-0_REG-0-0-0-0"
    if resume is not None:
        folder.mkdir()
        for file in ("checkpoint_epoch_0001.pt", "metrics.jsonl"):
            shutil.copy2(resume / file, folder)
        options += ("--resume", folder / "checkpoint_epoch_0001.pt")
    # 30 validation images on two ranks in batches of 4: the last batch is shorter.
    log = launch(
        repo, TRAINER, ranks, "--output-dir", FOLDER / name, "--conv-model", "a", "--arr1", "1,2,0,0", "--arr2", "2,2,0,0",
        "--image-size", 32, "--drop-path-rate", 0.3, "--batch-size", 6, "--validation-batch-size", 4, "--grad-accum-steps", 2,
        "--epochs", 2, "--warmup-epochs", 1, "--ema-decay", 0.9, "--save-every", 1, "--workers", 1, "--no-strict-official-recipe",
        "--wandb-mode", "disabled", *options, **launch_options)
    if "error" in launch_options:
        return None
    assert "more graphs during" not in log, log[-3000:]
    assert log.count(FALL_BACK) == (launch_options.get("failing_rank") is not None), log[-3000:]
    RUNS[name] = folder
    return folder


def contents(folder):
    files = {path.name: torch.load(path, map_location="cpu", weights_only=False) for path in sorted(folder.glob("*.pt"))}
    files["metrics"] = [json.loads(line) for line in open(folder / "metrics.jsonl")]
    files["config"] = json.load(open(folder / "config.json"))
    return files


def assert_identical(a, b, resumed=False):
    a, b = contents(a), contents(b)
    if resumed:  # the first epoch may have been the best one, and its file stays in the first folder
        a = {name: value for name, value in a.items() if name in b}
        assert "checkpoint_final.pt" in b
    found = differences(a, b, skip=RUN_KEYS)
    assert not found, found[:10]


def assert_close(a, b, limit=2e-3):
    """Same keys, random streams and formats; equal up to rounding, which training amplifies a little."""
    a, b = contents(a), contents(b)
    worst = 0.0
    for name in ("checkpoint_epoch_0002.pt", "checkpoint_final.pt"):
        x, y = a[name], b[name]
        assert list(x) == list(y)
        assert not differences(x["rng_by_rank"], y["rng_by_rank"])
        assert not differences(x["optimizer"]["param_groups"], y["optimizer"]["param_groups"])

        def close(left, right):
            nonlocal worst
            assert right.is_contiguous()
            if not left.is_floating_point():
                return torch.equal(left, right)
            worst = max(worst, relative(right, left))
            return True
        for part in ("model", "model_ema", "optimizer"):
            assert not differences(x[part], y[part], part, tensors=close)
    for x, y in zip(a["metrics"], b["metrics"], strict=True):
        for part in ("train", "raw", "ema"):
            assert x[part].keys() == y[part].keys()
            assert abs(x[part]["loss"] - y[part]["loss"]) < limit * x[part]["loss"], (x, y)
    assert worst < limit, worst
    return f"ok, largest relative difference {worst:.1e}"


def loop_eval(name, checkpoint, *options, repo=REPO, ranks=1, **launch_options):
    output = FOLDER / f"eval_{name}"
    log = launch(repo, LOOP_EVAL, ranks, "--checkpoint", checkpoint, "--sweep-mode", "all", "--batch-size", 8, "--workers", 0,
                 "--output-dir", output, *options, **launch_options)
    if "error" in launch_options:
        return None
    assert "more graphs during" not in log, log[-3000:]
    assert log.count(FALL_BACK) == (launch_options.get("failing_rank") is not None), log[-3000:]
    return json.load(open(output / "all_stages_loop_sweep.json"))


def recorded_switches(folder):
    """The switches in config.json and in the last checkpoint."""
    state = torch.load(folder / "checkpoint_final.pt", map_location="cpu", weights_only=False)
    records = [json.load(open(folder / "config.json"))["training"], state["config"]["training"], state["arguments"]]
    switches = [{key: record[key] for key in OPTIONS} for record in records]
    assert switches[0] == switches[1] == switches[2], switches
    assert len(set(switches[0].values())) == 1, switches
    return switches[0]["fast"]


def test_no_fast_is_identical_to_reference():
    if not REFERENCE_REPO:
        return "skipped, set REFERENCE_REPO"
    for ranks in (1, 2):
        suffix = "" if ranks == 2 else "_1"
        assert_identical(train(f"reference{suffix}", repo=REFERENCE_REPO, ranks=ranks),
                         train(f"no_fast{suffix}", "--no-fast", ranks=ranks))
    checkpoint = RUNS["reference"] / "checkpoint_final.pt"
    reference = loop_eval("reference", checkpoint, repo=REFERENCE_REPO)
    found = differences(reference, loop_eval("no_fast", checkpoint, "--no-fast"), skip=RUN_KEYS)
    assert not found, found


def test_default_without_cuda_is_no_fast():
    assert_identical(train("no_fast", "--no-fast"), train("default"))
    assert not recorded_switches(RUNS["default"])
    checkpoint = RUNS["no_fast"] / "checkpoint_final.pt"
    found = differences(loop_eval("no_fast_again", checkpoint, "--no-fast"), loop_eval("default", checkpoint), skip=RUN_KEYS)
    assert not found, found


def test_default_with_cuda_is_fast():
    if not HAS_COMPILER:
        return "skipped, no C++ compiler"
    assert_identical(train("fast", "--fast"), train("automatic", as_on_cuda=True))
    assert recorded_switches(RUNS["automatic"])


def test_default_with_cuda_falls_back():
    """One rank finds no compiler: both continue with the original code. The same with --fast stops."""
    assert_identical(train("no_fast", "--no-fast"), train("fallen_back", as_on_cuda=True, failing_rank=1))
    assert not recorded_switches(RUNS["fallen_back"])
    train("stopped", "--fast", as_on_cuda=True, failing_rank=1, error="rank 1: RuntimeError: --compile needs a C++ compiler")
    checkpoint = RUNS["no_fast"] / "checkpoint_final.pt"
    expected = loop_eval("expected", checkpoint, "--no-fast")
    found = differences(expected, loop_eval("fallen_back", checkpoint, as_on_cuda=True, failing_rank=0), skip=RUN_KEYS)
    assert not found, found
    loop_eval("stopped", checkpoint, "--fast", as_on_cuda=True, failing_rank=0, error="--compile needs a C++ compiler")
    # A sweep never mixes both. By default, one of the original code stays with it, finished or not, on every rank.
    loop_eval("expected", checkpoint, "--fast", as_on_cuda=True, error="to continue a sweep of the original code path")
    assert loop_eval("expected", checkpoint, as_on_cuda=True) == expected
    results = FOLDER / "eval_fallen_back" / "all_stages_loop_sweep.json"
    for ranks in (1, 2):
        sweep = json.loads(results.read_text())
        sweep["results"].pop()
        results.write_text(json.dumps(sweep))
        repeated = loop_eval("fallen_back", checkpoint, ranks=ranks, as_on_cuda=True)
        assert repeated["results"][:-1] == sweep["results"]
        # Two ranks add up the loss in another order.
        found = differences(expected, repeated, skip=RUN_KEYS if ranks == 1 else {*RUN_KEYS, "val_loss"})
        assert not found, found
    results = FOLDER / "eval_expected" / "all_stages_loop_sweep.json"
    sweep = json.load(open(results))
    sweep["evaluation"].update(compile=True, fast_grn=True)
    sweep["results"].pop()
    results.write_text(json.dumps(sweep))
    loop_eval("expected", checkpoint, as_on_cuda=True, failing_rank=0, error="This sweep was started with the fast path")
    loop_eval("expected", checkpoint, "--no-fast", error="--overwrite or select another --output-dir\n")


def test_launchers_pass_the_option():
    checkpoint = FOLDER / "empty.pt"
    checkpoint.touch()
    environment = {**os.environ, "DRY_RUN": "1", "PYTHON_BIN": sys.executable, "DATA_ROOT": str(FOLDER / "data"),
                   "CHECKPOINT": str(checkpoint), "TRITON_CACHE_DIR": str(FOLDER / "triton")}
    environment.pop("FAST", None)
    for name in ("run_imagenet_recurrent_cnn_official.sh", "run_imagenet_recurrent_cnn_loop_eval.sh"):
        for value, expected in ((None, []), ("", []), ("1", ["--fast"]), ("0", ["--no-fast"]), ("2", None)):
            done = subprocess.run(["bash", str(REPO / "recognition" / "script" / name)], capture_output=True, text=True,
                                  env=environment if value is None else {**environment, "FAST": value})
            if expected is None:
                assert done.returncode and "FAST must be 0 or 1" in done.stderr, done.stderr
            else:
                assert done.returncode == 0, done.stderr
                command = done.stdout.splitlines()[-1].split()
                assert [word for word in command if "fast" in word.replace(str(FOLDER), "")] == expected, command


def test_joint_validation_is_identical():
    assert_identical(train("default"), train("joint", "--joint-validation"))


def test_fast_training():
    if not HAS_COMPILER:
        return "skipped, no C++ compiler"
    return assert_close(train("default"), train("fast", "--fast"))


def test_resume_between_settings():
    default = train("default")
    assert_identical(default, train("default_resumed", resume=default), resumed=True)
    if not HAS_COMPILER:
        return "partly skipped, no C++ compiler"
    results = [assert_close(default, train("default_then_fast", "--fast", resume=default)),
               assert_close(default, train("fast_then_default", resume=train("fast", "--fast"),
                                           repo=REFERENCE_REPO or REPO))]
    return "; ".join(results)


def test_fast_loop_eval():
    if not HAS_COMPILER:
        return "skipped, no C++ compiler"
    # A checkpoint written by a compiled run, read by the original code if that is available.
    checkpoint = train("fast", "--fast") / "checkpoint_final.pt"
    expected = loop_eval("eager", checkpoint, repo=REFERENCE_REPO or REPO)["results"]
    actual = loop_eval("fast", checkpoint, "--fast")["results"]
    assert len(expected) == 4  # one to twice the two passes used in training
    for x, y in zip(expected, actual, strict=True):
        assert x["repeats"] == y["repeats"] and abs(x["val_loss"] - y["val_loss"]) < 1e-4 * x["val_loss"], (x, y)


if __name__ == "__main__":
    from _common import run_tests
    try:
        make_images()
        run_tests(globals())
    finally:
        shutil.rmtree(FOLDER)
