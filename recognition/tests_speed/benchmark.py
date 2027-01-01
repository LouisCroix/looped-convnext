#!/usr/bin/env python
"""Training and validation speed of the speed switches, on random images.

    python recognition/tests_speed/benchmark.py --arr1 3,3,3,1 --arr2 4,4,4,4 --batch-size 64 --grad-accum-steps 8

Every option that is not listed below goes to the trainer. Each setting runs the
trainer's own train_one_epoch() and evaluate(), so mixup, the copies to the GPU, the
metrics, AdamW and the weight average are included; image loading is not. Settings take
turns in one process, in reversed order every other round. "again" repeats a setting: its
distance from x1.000 shows the noise. Run it on idle GPUs only. Under
torch.distributed.run it measures DDP training and prints images/s per GPU.
"""
import argparse
import gc
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import imagenet_recurrent_cnn_official as trainer
import speedups

SETTINGS = {
    "original": ["--no-fast"],
    "original again": ["--no-fast"],
    "fast-grn": ["--no-fast", "--fast-grn"],
    "compile": ["--no-fast", "--compile"],
    "fast": ["--fast"],
    "fast again": ["--fast"],
}
GIB = 2 ** 30


def allocated(device):
    return torch.cuda.memory_allocated(device) if device.type == "cuda" else 0


def used_by_others(device):
    if device.type != "cuda":
        return 0.0
    free, total = torch.cuda.mem_get_info(device)
    return (total - free - torch.cuda.memory_reserved(device)) / GIB


class Setting:
    """A model with its optimizer and weight average, set up as in the trainer."""

    def __init__(self, options, device_args, updates, validation_batches):
        args = trainer.parse_args(options)
        vars(args).update(device_args)
        args.amp = args.amp and args.device.type == "cuda"
        speedups.resolve_speed_arguments(
            args, convnext_version=args.convnext_version, cuda=args.device.type == "cuda")
        self.args, self.updates, self.done = args, updates, 0
        before = allocated(args.device)
        torch.manual_seed(0)
        self.model = trainer.RecurrentCNN(
            args.arr1, args.arr2, num_classes=1000, convnext_version=args.convnext_version,
            drop_path_rate=args.drop_path_rate, conv_model=args.conv_model, midloop=args.midloop,
            kernel_size=args.kernel_size).to(args.device)
        self.optimizer = trainer.create_optimizer(args, self.model)
        self.scheduler = trainer.create_update_scheduler(args, self.optimizer, 1000)
        self.ema = trainer.ModelEmaV3(self.model, decay=args.ema_decay, foreach=args.device.type == "cuda")
        self.mixup, self.criterion = trainer.create_mixup(args, 1000), trainer.create_train_criterion(args)

        def batches(count):
            images = torch.randn(args.batch_size, 3, args.image_size, args.image_size)
            labels = torch.randint(1000, (args.batch_size,))
            if args.device.type == "cuda":
                images, labels = images.pin_memory(), labels.pin_memory()
            return [(images, labels)] * count

        self.train_batches, self.val_batches = batches(updates * args.grad_accum_steps), batches(validation_batches)
        self.note = ""
        if args.compile:
            self.note = speedups.compile_with_preflight(
                [self.model], SimpleNamespace(sampler=range(args.batch_size), batch_size=args.batch_size), device=args.device,
                autocast=lambda: trainer._autocast(args), image_size=args.image_size, train_batch_size=args.batch_size,
                fast_grn=args.fast_grn).split(";")[0]
        elif args.fast_grn:
            speedups.enable_fast_grn(self.model)
        if args.distributed:
            self.model = DDP(self.model, device_ids=[args.device.index] if args.device.type == "cuda" else None)
        self.train()
        # Weights, moments and averages stay allocated; what other settings hold is not counted as this one's.
        self.held = allocated(args.device) - before

    def train(self):
        _, self.done = trainer.train_one_epoch(
            self.args, self.model, self.train_batches, self.optimizer, self.scheduler, self.criterion, self.mixup,
            self.ema, None, self.updates, self.done)
        return len(self.train_batches) * self.args.batch_size

    def validate(self):
        trainer.evaluate(self.args, self.model, self.val_batches)
        return len(self.val_batches) * self.args.batch_size


def measure(run, device, held):
    """Images per second and GiB of one run. Both runs end by reading their metrics from the device."""
    before = allocated(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    images = run()
    seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    return images / seconds, (peak - before + held) / GIB


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", default=",".join(SETTINGS), help="comma-separated; the first one is the reference")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--updates", type=int, default=2, help="optimizer updates per timed run")
    parser.add_argument("--validation-batches", type=int, default=16)
    own, options = parser.parse_known_args()
    names = own.settings.split(",")

    base = trainer.parse_args(options)
    base.device = device = trainer.init_distributed_device(base)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    device_args = {key: getattr(base, key) for key in ("device", "distributed", "world_size", "rank", "local_rank")}
    primary = base.rank == 0

    settings, others = {}, used_by_others(device)
    for name in names:
        try:
            settings[name] = Setting([*options, *SETTINGS[name]], device_args, own.updates, own.validation_batches)
        except torch.OutOfMemoryError:
            if base.distributed:
                raise  # the other ranks would wait forever
            print(f"{name}: out of GPU memory", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    names = list(settings)
    speeds, peaks = {}, {}
    for part in ("train", "validate"):
        for repeat in range(own.repeats):
            for name in names if repeat % 2 == 0 else reversed(names):
                speed, peak = measure(getattr(settings[name], part), device, settings[name].held)
                speeds.setdefault((part, name), []).append(speed)
                peaks[part, name] = max(peak, peaks.get((part, name), 0))
                others = max(others, used_by_others(device))
    if primary:
        print(f"ARR1={base.arr1} ARR2={base.arr2} V={base.convnext_version} CONV_MODEL={base.conv_model} "
              f"KERNEL_SIZE={base.kernel_size} image_size={base.image_size} batch_per_gpu={base.batch_size} "
              f"grad_accum_steps={base.grad_accum_steps} gpus={base.world_size} amp={settings[names[0]].args.amp}")
        print(f"{torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}, PyTorch {torch.__version__}, "
              f"{own.repeats} repeats, median [min, max]; GPU memory used by other processes: at most {others:.1f} GiB")
        print("| part | setting | images/s per GPU | speed-up | peak GiB | |\n|---|---|---|---|---|---|")
        for (part, name), values in speeds.items():
            ratios = [a / b for a, b in zip(values, speeds[part, names[0]])]
            note = settings[name].note if part == "train" else ""
            print(f"| {part} | {name} | {statistics.median(values):.1f} [{min(values):.1f}, {max(values):.1f}] "
                  f"| x{statistics.median(ratios):.3f} [{min(ratios):.3f}, {max(ratios):.3f}] | {peaks[part, name]:.1f} | {note} |")
    if base.distributed:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
