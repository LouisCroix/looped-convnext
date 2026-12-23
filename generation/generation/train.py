"""Train a looped denoiser with flow matching on cached Stable Diffusion VAE latents of ImageNet 256x256.

    python train.py --model HC-H-3x4 --data_dir data/latents --output_dir runs/HC-H-3x4 --iters 800000 --compile
    torchrun --nproc_per_node 2 train.py --model HC-H-3x4 --data_dir data/latents --output_dir runs/HC-H-3x4 --iters 800000

    # exit loss: continue the 800K checkpoint of the plain model for 50K steps
    python train.py --model HC-H-3x4-exit --resume_from runs/HC-H-3x4/checkpoints/step_0800000.pt \\
        --data_dir data/latents --output_dir runs/HC-H-3x4-exit --iters 850000
    # the paper's second fine-tune starts at 400K steps: step_0400000.pt and --iters 450000

The defaults are the paper's recipe: AdamW with a constant learning rate of 1e-4, no weight decay and no warm-up,
gradient clipping at 1.0, total batch 256, label dropout 0.1, EMA decay 0.9999, uniform timesteps, bfloat16.

Data: see looped_gen/data.py for the format and tools/prepare_latents.py for the script that writes it.

Output, in --output_dir:
    config.json              model configuration, parameter count, GFLOPs, arguments
    log.jsonl                one line every --log_every steps ("loss" is the full-depth loss, averaged since the last
                             line; "exit_loss" are the running means of the exit loss after pass 1, 2, ..) and one line
                             per held-out evaluation (raw and EMA weights)
    checkpoints/latest.pt    written every --ckpt_every steps, overwritten
    checkpoints/step_N.pt    kept every --keep_every steps
Every checkpoint holds the full state (weights, EMA, optimiser, random states). Starting the same command again
continues from latest.pt, with the data order and random numbers of an uninterrupted run. A changed --seed or --batch
changes the data order; train.py then prints a warning. Checkpoints also store the command line, paths included; use
tools/export_checkpoint.py --full before you share one.

Several GPUs: start with torchrun. Every process takes its part of each batch, so --batch stays the total batch and a
step means the same as on one GPU. Process 0 keeps the EMA, logs, evaluates and writes checkpoints. A run can move from
one GPU to several and back.
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from looped_gen import CONFIGS, build_from_config, count_macs, count_params
from looped_gen.data import HeldOut, LatentLoader, sample_latent
from looped_gen.exit_loss import ExitLossMeter, ExitPasses
from looped_gen.flow import flow_matching_loss
from looped_gen.utils import autocast_bf16


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(CONFIGS), metavar="NAME", help=", ".join(CONFIGS))
    p.add_argument("--output_dir", required=True)
    p.add_argument("--data_dir", default="data/latents", help="folder with train_moments.npy etc.")
    p.add_argument("--synthetic", action="store_true", help="random latents instead of data (tests and timing only)")
    p.add_argument("--iters", type=int, default=400_000, help="last training step")
    p.add_argument("--max_hours", type=float, default=None, help="write a checkpoint and stop after this wall time")
    p.add_argument("--batch", type=int, default=256, help="total batch over all GPUs")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema", type=float, default=0.9999)
    p.add_argument("--label_drop", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model_kw", type=json.loads, default={}, metavar="JSON",
                   help="replace entries of the model's configuration, e.g. '{\"dim\": 128}'")
    p.add_argument("--resume_from", default=None, metavar="CKPT",
                   help="full checkpoint of train.py to start from when --output_dir has no latest.pt yet. Weights, EMA, "
                        "optimiser state, step and random states are taken over; --lr and --wd come from the command line")
    p.add_argument("--compile", action="store_true", help="torch.compile the training step (faster; used for the paper)")
    p.add_argument("--grad_ckpt", action="store_true", help="recompute activations block by block: less memory, slower")
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--eval_every", type=int, default=10_000, help="held-out loss every N steps; 0 = never")
    p.add_argument("--eval_n", type=int, default=10_000, help="held-out latents")
    p.add_argument("--eval_batch", type=int, default=500)
    p.add_argument("--ckpt_every", type=int, default=25_000)
    p.add_argument("--keep_every", type=int, default=50_000)
    p.add_argument("--device", default="cuda", help="one-process runs: cuda, cuda:1 or cpu (cpu is for tests)")
    p.add_argument("--dist_backend", default="nccl", choices=["nccl", "gloo"], help="several GPUs")
    return p.parse_args(argv)


def save_checkpoint(args, config, out, step, model, ema, opt):
    folder = out / "checkpoints"
    folder.mkdir(parents=True, exist_ok=True)
    state = {"name": args.model, "config": config, "step": step, "args": vars(args), "model": model.state_dict(),
             "ema": ema.state_dict(), "opt": opt.state_dict(), "rng_cpu": torch.get_rng_state(),
             "rng_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}
    names = ["latest.pt"] + ([f"step_{step:07d}.pt"] if args.keep_every and step % args.keep_every == 0 else [])
    for name in names:
        tmp = folder / (name + ".tmp")
        torch.save(state, tmp)
        os.replace(tmp, folder / name)  # never leaves a half-written checkpoint


def main(args):
    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    lead = rank == 0
    if world > 1:
        import torch.distributed as dist
        if args.batch % world:
            sys.exit("--batch must be divisible by the number of processes")
        dist.init_process_group(args.dist_backend)
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
        torch.cuda.set_device(device)
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and device.index is not None:
            torch.cuda.set_device(device)
    on_gpu = device.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    def log(show=True, **record):
        if lead:
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(dict(record, time=round(time.time(), 1))) + "\n")
            if show:
                print(json.dumps(record), flush=True)

    # model, EMA, optimiser
    torch.manual_seed(args.seed)
    config = dict(CONFIGS[args.model], **args.model_kw)
    model = build_from_config(config).to(device)
    if model.channels_last:
        model = model.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.999))

    step = 0
    source = out / "checkpoints" / "latest.pt"
    if not source.exists() and args.resume_from:
        source = Path(args.resume_from)
        if not source.exists():
            sys.exit(f"--resume_from {source} does not exist")
    if source.exists():
        state = torch.load(source, map_location="cpu", weights_only=True)
        if "opt" not in state:
            sys.exit(f"{source} is not a full training checkpoint (exported files have no raw weights and optimiser state)")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        for group in opt.param_groups:  # load_state_dict brings back the old values; the command line decides
            for key, value in (("lr", args.lr), ("weight_decay", args.wd)):
                if lead and group[key] != value:
                    print(f"{key} changes from {group[key]} (checkpoint) to {value} (command line)", flush=True)
                group[key] = value
        for key in ("seed", "batch"):
            old = state.get("args", {}).get(key)
            if lead and old is not None and old != getattr(args, key):
                print(f"WARNING: --{key} is {getattr(args, key)}, but the checkpoint was trained with {old}. The data order "
                      "depends on it, so this run does not continue the checkpoint's sequence of batches", flush=True)
        step = state["step"]
        torch.set_rng_state(state["rng_cpu"])
        if on_gpu and state["rng_cuda"] is not None:
            torch.cuda.set_rng_state(state["rng_cuda"])
        del state
    if lead and not (out / "config.json").exists():
        info = {"model": args.model, "config": config, "params": count_params(model),
                "gflops": round(count_macs(copy.deepcopy(model).float().cpu()) / 1e9, 3), "args": vars(args)}
        (out / "config.json").write_text(json.dumps(info, indent=1))
        print(json.dumps(info), flush=True)
    if step >= args.iters:
        print(f"nothing to do: the checkpoint is at step {step}, --iters is {args.iters}")
        return
    if step:
        # log lines before this marker may include later steps of an abandoned continuation
        log(event="resume", step=step, source=str(source), processes=world)
    if rank:  # process 0 continues the checkpoint's random stream; the others need streams of their own
        torch.manual_seed(args.seed * 1_000_003 + 7919 * rank + step)

    if args.grad_ckpt:
        from torch.utils.checkpoint import checkpoint
        for block in model.blocks:
            block.forward = (lambda f: lambda *a: checkpoint(f, *a, use_reentrant=False))(block.forward)
    if args.compile and model.exit_weight:
        from torch import _dynamo
        _dynamo.config.cache_size_limit = max(_dynamo.config.cache_size_limit, 64)  # one compiled graph per exit pass
    train_model = torch.compile(model) if args.compile else model
    if world > 1:
        train_model = torch.nn.parallel.DistributedDataParallel(train_model, device_ids=[device.index], bucket_cap_mb=512)

    loader = LatentLoader(args.data_dir, "train", args.batch, args.seed, step, device, args.synthetic, shard=(rank, world))
    heldout = HeldOut(args.data_dir, args.eval_n, device, args.synthetic) if args.eval_every and lead else None
    exit_passes = ExitPasses(model.loops) if model.exit_weight else None
    meter = ExitLossMeter(model.loops) if model.exit_weight else None
    params, ema_params = list(model.parameters()), list(ema.parameters())
    if lead:
        print(f"training {args.model} from step {step} to {args.iters} "
              f"({loader.steps_per_epoch} steps per epoch, {world} process(es))", flush=True)

    if heldout is not None and step == 0:
        loss, per_bin = heldout(model, args.eval_batch)
        expected = heldout.loss_of_zero_output()
        log(event="heldout", step=0, loss=round(loss, 5), expected_loss=round(expected, 5), loss_per_t=per_bin)
        if abs(loss - expected) > 0.02 * expected:
            sys.exit("the held-out loss of the new model is not that of a zero output: check the latents")

    model.train()
    start = t0 = time.time()
    acc, n_acc = 0.0, 0
    timed_out = False
    if on_gpu:
        torch.cuda.reset_peak_memory_stats(device)
    while step < args.iters and not timed_out:
        moments, y = next(loader)
        x0 = sample_latent(moments)
        k = exit_passes(step) if exit_passes else None
        with autocast_bf16(device):
            flow, _, exit_loss = flow_matching_loss(train_model, x0, y, label_drop=args.label_drop, exit_pass=k)
            loss = flow if k is None else flow + model.exit_weight * exit_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        opt.step()
        if lead:
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, params, 1.0 - args.ema)
        step += 1
        acc, n_acc = acc + flow.detach(), n_acc + 1
        if k is not None:
            meter.update(k, exit_loss)

        if args.max_hours and step % args.log_every == 0:
            timed_out = (time.time() - start) / 3600 > args.max_hours
            if world > 1:  # all processes must stop at the same step
                flag = torch.tensor([float(timed_out)], device=device)
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                timed_out = bool(flag.item())
        last = step == args.iters or timed_out

        if lead and (step % args.log_every == 0 or last):
            mean = float(acc / n_acc)
            record = dict(step=step, loss=round(mean, 5), grad_norm=round(float(grad_norm), 4),
                          img_per_s=round(n_acc * args.batch / (time.time() - t0), 1))
            if meter is not None:
                record["exit_loss"] = meter.values()
            if on_gpu:
                record["peak_gb"] = round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2)
            log(**record)
            if not np.isfinite(mean):
                sys.exit(f"step {step}: the loss is not finite, stopping")
            t0, acc, n_acc = time.time(), 0.0, 0
        if heldout is not None and (step % args.eval_every == 0 or last):
            (raw, raw_t), (avg, avg_t) = heldout(model, args.eval_batch), heldout(ema, args.eval_batch)
            log(event="heldout", step=step, loss=round(raw, 5), ema_loss=round(avg, 5), loss_per_t=raw_t,
                ema_loss_per_t=avg_t)
            t0 = time.time()
        if lead and (step % args.ckpt_every == 0 or (args.keep_every and step % args.keep_every == 0) or last):
            save_checkpoint(args, config, out, step, model, ema, opt)
            t0 = time.time()
    loader.close()
    log(event="stopped" if timed_out else "done", step=step)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(get_args())
