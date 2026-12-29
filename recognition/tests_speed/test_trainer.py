"""The training and loop-evaluation command lines on the CPU, with a small made-up image folder."""
import json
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


def make_images():
    generator = np.random.default_rng(0)
    for split, count in (("train", 5), ("val", 3)):
        for label in range(10):
            folder = FOLDER / "data" / split / f"{label:02d}"
            folder.mkdir(parents=True)
            for index in range(count):
                pixels = generator.integers(0, 256, (6, 6, 3), dtype=np.uint8)
                Image.fromarray(pixels).resize((48, 48), Image.BICUBIC).save(folder / f"{index}.png")


def launch(repo, script, ranks, *arguments):
    command = [sys.executable]
    if ranks > 1:
        command += ["-m", "torch.distributed.run", "--standalone", "--local_addr=127.0.0.1", f"--nproc_per_node={ranks}"]
    command += [script, *map(str, arguments), "--data-root", str(FOLDER / "data"), "--device", "cpu", "--no-amp"]
    done = subprocess.run(command, cwd=repo, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-6000:]
    return done.stdout + done.stderr


def train(name, *options, repo=REPO, ranks=2, resume=None):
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
        "--wandb-mode", "disabled", *options)
    assert "more graphs during" not in log, log[-3000:]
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


def loop_eval(name, checkpoint, *options, repo=REPO):
    output = FOLDER / f"eval_{name}"
    log = launch(repo, LOOP_EVAL, 1, "--checkpoint", checkpoint, "--sweep-mode", "all", "--batch-size", 8, "--workers", 0,
                 "--output-dir", output, *options)
    assert "more graphs during" not in log, log[-3000:]
    return json.load(open(output / "all_stages_loop_sweep.json"))


def test_default_is_identical_to_reference():
    if not REFERENCE_REPO:
        return "skipped, set REFERENCE_REPO"
    for ranks in (1, 2):
        suffix = "" if ranks == 2 else "_1"
        assert_identical(train(f"reference{suffix}", repo=REFERENCE_REPO, ranks=ranks), train(f"default{suffix}", ranks=ranks))
    checkpoint = RUNS["reference"] / "checkpoint_final.pt"
    found = differences(loop_eval("reference", checkpoint, repo=REFERENCE_REPO), loop_eval("default", checkpoint), skip=RUN_KEYS)
    assert not found, found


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
