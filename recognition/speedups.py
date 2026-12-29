"""Opt-in speed switches for ImageNet training and evaluation of RecurrentCNN.

Nothing here runs unless a switch is given. The switches change neither parameter
names and shapes, nor precision, nor the random streams; see SPEED_NOTES.md for
measurements.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import subprocess
import time
from types import MethodType
from typing import Any, Callable, Iterable

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torchvision.ops import stochastic_depth

from recurrent_cnn import (
    ConvNeXtV2Block,
    GlobalResponseNorm,
    RecurrentCNN,
    RepeatedStage,
    ScheduledCNBlock,
)

# Without this option Inductor keeps backward graphs in NCHW, which costs about 10%.
INDUCTOR_OPTIONS = {"force_layout_optimization": True}
# Relative difference of compiled and original logits that stops the pre-flight check.
# Rounding gives 0.01 to 0.04 with autocast for most trained models, 0.08 for one of them,
# and below 0.001 without autocast.
MAX_LOGIT_DIFFERENCE = {True: 0.1, False: 0.01}


def add_speed_arguments(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("speed switches (with bfloat16 and float32, results differ only by rounding)")
    group.add_argument("--fast", action="store_true",
                       help="turn on every speed switch; --fast --no-compile leaves one out")
    group.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None,
                       help="compile the blocks with torch.compile; needs a C++ compiler")
    group.add_argument("--fast-grn", action=argparse.BooleanOptionalAction, default=None,
                       help="compute GRN and its gradient in one step (ConvNeXt V2)")
    return group


def resolve_speed_arguments(args, *, convnext_version: int) -> None:
    """Turn unset switches into the value that --fast implies."""
    if args.compile is None:
        args.compile = args.fast
    if args.fast_grn is None:
        args.fast_grn = args.fast and convnext_version == 2
    if args.fast_grn and convnext_version != 2:
        raise ValueError("--fast-grn needs ConvNeXt V2 blocks")


def enable_fast_grn(model: RecurrentCNN) -> None:
    """Replace the arithmetic of every GRN layer. Hooks on the layers keep working."""
    for module in model.modules():
        if isinstance(module, GlobalResponseNorm):
            module.forward = MethodType(_fast_grn_forward, module)


def _fast_grn_forward(self, inputs):
    return FastGRN.apply(inputs, self.gamma, self.beta, self.eps)


class FastGRN(torch.autograd.Function):
    """GlobalResponseNorm with a hand-written gradient; first derivatives only.

    With g = ||x||_2 over H, W and n = g / (mean(g) + eps), y = x * (gamma * n + 1) + beta.
    Autocast runs the original expression in float32 as many separate steps, each of
    which stores its result for the backward pass. This keeps x and per-channel values.
    """

    @staticmethod
    def forward(ctx, x, gamma, beta, eps):
        response = torch.linalg.vector_norm(_at_least_float32(x), dim=(1, 2), keepdim=True)
        denominator = response.mean(dim=-1, keepdim=True) + eps
        normalized = response / denominator
        ctx.save_for_backward(x, gamma, response, denominator, normalized)
        return torch.addcmul(beta, x, gamma * normalized + 1).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        x, gamma, response, denominator, normalized = ctx.saved_tensors
        grad = _at_least_float32(grad)
        projection = (grad * x).sum((1, 2), keepdim=True)
        grad_gamma = (projection * normalized).sum(0, keepdim=True)
        grad_beta = grad.sum((0, 1, 2), keepdim=True)
        grad_normalized = projection * gamma
        mean_term = (grad_normalized * normalized).sum(-1, keepdim=True) / response.shape[-1]
        grad_response = (grad_normalized - mean_term) / denominator
        # A channel that is zero everywhere has no direction; torch.norm uses zero there too.
        scale = torch.where(response > 0, grad_response / response, 0)
        grad_x = grad * (gamma * normalized + 1) + x * scale
        return grad_x.to(x.dtype), grad_gamma, grad_beta, None


def _at_least_float32(tensor):
    return tensor if tensor.dtype == torch.float64 else tensor.float()


def compile_model(model: RecurrentCNN, backend: str = "inductor") -> None:
    """Compile every block and the layers between the stages, in place.

    The loop over passes stays in Python, so the graphs do not depend on the number
    of blocks or passes. Compilation happens at the first calls with a given shape.
    """
    options = {"options": INDUCTOR_OPTIONS} if backend == "inductor" else {"backend": backend}
    options.update(dynamic=False, fullgraph=True)
    for module in model.modules():
        if isinstance(module, (ConvNeXtV2Block, ScheduledCNBlock)):
            branch = _v2_branch if isinstance(module, ConvNeXtV2Block) else _v1_branch
            module._compiled_step = _compiled_step(branch, options)
            # A bound method follows copy.deepcopy; a closure over the block would not.
            module.forward = MethodType(_compiled_block_forward, module)
    for module in [model.stem, *model.features]:
        if not isinstance(module, RepeatedStage):
            module.compile(**options)


def _v2_branch(block, inputs):
    outputs = block.dwconv(inputs).permute(0, 2, 3, 1)
    outputs = block.grn(block.act(block.pwconv1(block.norm(outputs))))
    return block.pwconv2(outputs).permute(0, 3, 1, 2)


def _v1_branch(block, inputs):
    return block.layer_scale * block.block(inputs)


def _compiled_step(branch, options):
    def step(block, inputs, mask):
        outputs = branch(block, inputs)
        return inputs + (outputs if mask is None else outputs * mask)

    return torch.compile(step, **options)


def _compiled_block_forward(self, inputs, stochastic_depth_prob=None):
    """The block's forward, with the DropPath mask drawn outside the compiled part.

    The drop probability changes at every application. Inside, each value would
    compile its own graph, and the masks would not match the original ones.
    """
    if stochastic_depth_prob is None:
        stochastic_depth_prob = getattr(self, "_drop_path_prob", 0.0)
    mask = None
    if self.training and stochastic_depth_prob > 0.0:
        dtype = inputs.dtype
        if isinstance(self, ScheduledCNBlock):
            dtype = self.layer_scale.dtype
        elif torch.is_autocast_enabled(inputs.device.type):
            dtype = torch.get_autocast_dtype(inputs.device.type)
        ones = torch.ones((inputs.shape[0], 1, 1, 1), dtype=dtype, device=inputs.device)
        mask = stochastic_depth(ones, float(stochastic_depth_prob), "row", True)
    return self._compiled_step(self, inputs, mask)


def configure_compiler() -> str:
    """Set the compile policy of this process and return the C++ compiler in use."""
    name = os.environ.get("CXX") or "g++"
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(
            f"--compile needs a C++ compiler, but {name!r} was not found; "
            "install g++, set CXX, or leave out --compile"
        )
    try:
        subprocess.run([path, "--version"], check=True, capture_output=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"--compile: the C++ compiler {path} does not run: {exc}") from exc
    try:
        config = torch._dynamo.config
        # Blocks share one code object and therefore one recompile budget. Reaching the
        # limit must stop the run: by default PyTorch warns once and continues uncompiled.
        config.recompile_limit = max(128, config.recompile_limit)
        config.accumulated_recompile_limit = max(1024, config.accumulated_recompile_limit)
        config.fail_on_recompile_limit_hit = True
        config.suppress_errors = False
        config.optimize_ddp = False
        # The trainer calls backward() outside autocast.
        torch._functorch.config.backward_pass_autocast = "off"
    except AttributeError as exc:
        raise RuntimeError(
            f"--compile does not support PyTorch {torch.__version__} ({exc}); it was tested with 2.14"
        ) from exc
    return path


def compiled_graphs() -> int:
    """Number of graphs this process has compiled so far."""
    return int(torch._dynamo.utils.counters["stats"]["unique_graphs"])


def compile_with_preflight(
    models: Iterable[RecurrentCNN],
    eval_loader: DataLoader,
    *,
    device: torch.device,
    autocast: Callable[[], Any],
    image_size: int,
    train_batch_size: int = 0,
    fast_grn: bool = False,
    no_grad: Callable[[], Any] = torch.no_grad,
    backend: str = "inductor",
) -> str:
    """Compile all graphs of a run on random images, before the first real batch.

    models[0] is the one being trained. Weights, gradients, train/eval modes and random
    generators are left as they were. If compilation fails on any rank, or if compiled
    and original logits disagree, every rank raises. Returns a summary for the log.
    """
    # The last validation batch of a rank is usually shorter and needs graphs of its own.
    samples, batch_size = len(eval_loader.sampler), eval_loader.batch_size
    eval_batch_sizes = sorted({min(samples, batch_size), samples % batch_size} - {0}) or [1]
    summary, error = "", None
    numpy_state, python_state = np.random.get_state(), random.getstate()
    try:
        with torch.random.fork_rng([device] if device.type == "cuda" else []):
            summary = _preflight(
                list(models), device, autocast, image_size, eval_batch_sizes,
                train_batch_size, fast_grn, no_grad, backend,
            )
    except Exception as exc:
        error = exc
    np.random.set_state(numpy_state)
    random.setstate(python_state)

    messages = [None if error is None else f"{type(error).__name__}: {error}"]
    if dist.is_available() and dist.is_initialized():
        messages *= dist.get_world_size()
        dist.all_gather_object(messages, messages[0])
    failed = [f"rank {rank}: {message}" for rank, message in enumerate(messages) if message]
    if failed:
        raise RuntimeError("--compile failed before training or evaluation started\n"
                           + "\n".join(failed)) from error
    return summary


def _preflight(models, device, autocast, image_size, eval_batch_sizes, train_batch_size,
               fast_grn, no_grad, backend):
    if device.type not in ("cuda", "cpu"):
        raise RuntimeError(f"--compile supports CUDA and CPU devices, not {device.type}")
    compiler = configure_compiler()
    modes = [model.training for model in models]
    with no_grad():  # tensors made in inference mode need graphs of their own
        images = torch.randn(max([*eval_batch_sizes, train_batch_size]), 3,
                             image_size, image_size, device=device)

    def logits(model, batch_size):
        model.eval()
        with no_grad(), autocast():
            return model(images[:batch_size])[0].float()

    with autocast():
        limit = MAX_LOGIT_DIFFERENCE[torch.is_autocast_enabled(device.type)]
    started, graphs = time.perf_counter(), compiled_graphs()
    expected = [logits(model, max(eval_batch_sizes)) for model in models]
    difference = 0.0
    try:
        for model in models:
            if fast_grn:
                enable_fast_grn(model)
            compile_model(model, backend)
        if train_batch_size:
            models[0].train()
            with autocast():
                loss = models[0](images[:train_batch_size])[0].logsumexp(1).mean()
            loss.backward()
        for model, reference in zip(models, expected):
            for batch_size in eval_batch_sizes:  # ascending, so the last one is the full batch
                actual = logits(model, batch_size)
            deviation = ((actual - reference).norm() / reference.norm()).item()
            if not deviation < limit:  # also catches NaN
                raise RuntimeError(f"compiled and original logits differ by {deviation:.2g}")
            difference = max(difference, deviation)
    finally:
        models[0].zero_grad(set_to_none=True)
        for model, mode in zip(models, modes):
            model.train(mode)
    if compiled_graphs() == 0:  # a second model of the same shape adds none
        raise RuntimeError("nothing was compiled; is TORCH_COMPILE_DISABLE or "
                           "TORCHDYNAMO_DISABLE set?")
    return (
        f"Compiled {compiled_graphs() - graphs} graphs in {time.perf_counter() - started:.0f} s; "
        f"relative logit difference from the original {difference:.1e}; compiler={compiler} "
        f"cache={os.environ.get('TORCHINDUCTOR_CACHE_DIR')}"  # set by Inductor if unset
    )
