"""Cached Stable Diffusion VAE latents of ImageNet: the training loader and the fixed held-out set.

Files (written by tools/prepare_latents.py), for split = train and val:
    {split}_moments.npy  float16 (N, 2, 8, 32, 32). Axis 1: [image, horizontal flip]. Channels 0-3: mean of the VAE
                         posterior; channels 4-7: its standard deviation. Not scaled.
    {split}_labels.npy   integer (N,), class ids 0 .. 999 in the order of the sorted ImageNet folder names
A training latent is (mean + std * randn) * 0.18215 of a random flip.
"""
import os
import queue
import threading

import numpy as np
import torch

from looped_gen.flow import flow_matching_loss
from looped_gen.utils import autocast_bf16

VAE_SCALE = 0.18215


def sample_latent(moments):
    mean, std = moments.float().chunk(2, dim=1)
    return (mean + std * torch.randn_like(mean)) * VAE_SCALE


class LatentLoader:
    """Yields (moments (B, 8, 32, 32) fp16, labels (B,)) on `device` for steps start_step, start_step + 1, ...

    The data order is a function of (seed, step): epoch e uses the permutation of default_rng([seed, e]) and the flips
    of default_rng([seed, e, 1]), and incomplete batches are dropped. A resumed run therefore sees the batches it would
    have seen. With several processes, `batch` is the total batch and process r takes rows r::world of it. A background
    thread reads the memory-mapped file into pinned memory.

    synthetic=True replaces the files by random latents (tests and speed measurements only)."""

    def __init__(self, data_dir, split, batch, seed, start_step, device, synthetic=False, prefetch=6, shard=(0, 1)):
        self.batch, self.seed, self.device, self.synthetic = batch, seed, device, synthetic
        self.rank, self.world = shard
        if synthetic:
            self.N = 1_281_167
        else:
            self.moments = np.load(os.path.join(data_dir, f"{split}_moments.npy"), mmap_mode="r")
            self.labels = np.load(os.path.join(data_dir, f"{split}_labels.npy")).astype(np.int64)
            self.N = len(self.labels)
            assert self.moments.shape == (self.N, 2, 8, 32, 32), self.moments.shape
        self.steps_per_epoch = self.N // batch
        assert self.steps_per_epoch > 0, f"{self.N} latents are fewer than one batch of {batch}"
        self.pin = torch.device(device).type == "cuda"
        self.epoch = None
        self.queue = queue.Queue(maxsize=prefetch)
        self.stop, self.error = threading.Event(), None
        threading.Thread(target=self._run, args=(start_step,), daemon=True).start()

    def indices(self, step):
        """(rows, flips) of this process's part of the batch of `step`; rows are sorted for the disk."""
        epoch, b = divmod(step, self.steps_per_epoch)
        if self.epoch != epoch:
            self.epoch = epoch
            self.perm = np.random.default_rng([self.seed, epoch]).permutation(self.N)
            self.flip = np.random.default_rng([self.seed, epoch, 1]).integers(0, 2, self.N)
        rows = np.sort(self.perm[b * self.batch:(b + 1) * self.batch][self.rank::self.world])
        return rows, self.flip[rows]

    def _fetch(self, step):
        if self.synthetic:
            g = torch.Generator().manual_seed(step * self.world + self.rank)
            m = torch.randn(self.batch // self.world, 8, 32, 32, generator=g).half()
            m[:, 4:] = 0.1
            return m, torch.randint(0, 1000, (self.batch // self.world,), generator=g)
        rows, flip = self.indices(step)
        return torch.from_numpy(np.ascontiguousarray(self.moments[rows, flip])), torch.from_numpy(self.labels[rows])

    def _run(self, step):
        try:
            while not self.stop.is_set():
                item = self._fetch(step)
                if self.pin:
                    item = tuple(v.pin_memory() for v in item)
                while not self.stop.is_set():
                    try:
                        self.queue.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        pass
                step += 1
        except BaseException as e:  # reported by the training thread, which would otherwise wait for ever
            self.error = e

    def __next__(self):
        while True:
            try:
                item = self.queue.get(timeout=1.0)
                return tuple(v.to(self.device, non_blocking=True) for v in item)
            except queue.Empty:
                if self.error is not None:
                    raise RuntimeError("the latent loader failed") from self.error

    def close(self):
        self.stop.set()


class HeldOut:
    """Flow-matching loss on fixed validation latents (posterior means), with fixed timesteps and fixed noise.

    The timesteps are the centres of 8 equal bins, so losses are comparable between checkpoints and between models."""

    BINS = 8

    def __init__(self, data_dir, n, device, synthetic=False):
        if synthetic:
            g = torch.Generator().manual_seed(1234)
            self.x0 = torch.randn(n, 4, 32, 32, generator=g)
            self.y = torch.randint(0, 1000, (n,), generator=g)
        else:
            moments = np.load(os.path.join(data_dir, "val_moments.npy"), mmap_mode="r")
            labels = np.load(os.path.join(data_dir, "val_labels.npy")).astype(np.int64)
            rows = np.sort(np.random.default_rng(1234).permutation(len(labels))[:n])
            self.x0 = torch.from_numpy(np.asarray(moments[rows, 0, :4])).float() * VAE_SCALE
            self.y = torch.from_numpy(labels[rows])
        self.noise = torch.randn(self.x0.shape, generator=torch.Generator().manual_seed(4321))
        self.bin = torch.arange(len(self.y)) % self.BINS
        self.t = (self.bin.float() + 0.5) / self.BINS
        self.device = device

    def loss_of_zero_output(self):
        """E|eps - x0|^2: what a newly initialised model must score, because its output is exactly zero."""
        return 1.0 + float(self.x0.pow(2).mean())

    @torch.no_grad()
    def __call__(self, model, batch=500):
        """Returns (mean loss, [loss of every timestep bin])."""
        was_training = model.training
        model.eval()
        total = torch.zeros(self.BINS, dtype=torch.float64)
        for i in range(0, len(self.y), batch):
            x0, noise, t, y = (v[i:i + batch].to(self.device) for v in (self.x0, self.noise, self.t, self.y))
            with autocast_bf16(self.device):
                _, per_sample, _ = flow_matching_loss(model, x0, y, label_drop=0.0, t=t, noise=noise)
            total.index_add_(0, self.bin[i:i + batch], per_sample.double().cpu())
        model.train(was_training)
        per_bin = (total / torch.bincount(self.bin, minlength=self.BINS)).tolist()
        return sum(per_bin) / self.BINS, [round(v, 5) for v in per_bin]
