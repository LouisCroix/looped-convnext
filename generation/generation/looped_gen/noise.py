"""The random numbers of torch.randn on a given type of GPU, computed on any device.

torch.randn with a CUDA generator splits a large tensor over the threads of the GPU, so the values depend on the number of
threads and therefore on the GPU type: with the same seed, two GPU types agree on the first elements only. For the 4x32x32
latents of this package the first 24 samples of a batch agree on an RTX A5000 and an L40S, and later samples (and, for
batches above 96 samples, all later draws of the generator) do not. The stored samples of the paper were made on these two
types. noise_stream() returns their random numbers wherever it runs, which is what lets tools/paper_samples.py and
tools/visualise.py write the same images on other hardware.

The generator is Philox 4x32-10 followed by the Box-Muller transform, as in PyTorch's CUDA kernel. The values computed here
differ from those of the real GPU by at most a few 1e-6, because log, sin and cos are rounded differently. If the device
already has the wanted number of threads, its own torch.randn is used and the values are exact.
"""
import math

import torch

# thread blocks (of 256 threads) of the random-number kernel: multiprocessors * threads per multiprocessor / 256
GPU_BLOCKS = {"RTX A5000": 64 * 6, "L40S": 142 * 6}
_MASK = 0xFFFFFFFF


def device_blocks(device):
    """The number of thread blocks of this device, or None (a CPU, or a PyTorch version that does not report it)."""
    device = torch.device(device)
    if device.type != "cuda":
        return None
    prop = torch.cuda.get_device_properties(device)
    threads = getattr(prop, "max_threads_per_multi_processor", None)
    return prop.multi_processor_count * (threads // 256) if threads else None


def _multiply(a, b):
    """High and low 32 bits of a * b; a: int below 2^32, b: int64 tensor with values below 2^32."""
    a0, a1, b0, b1 = a & 0xFFFF, a >> 16, b & 0xFFFF, b >> 16
    low, m1, m2 = a0 * b0, a0 * b1, a1 * b0
    mid = (low >> 16) + (m1 & 0xFFFF) + (m2 & 0xFFFF)
    return a1 * b1 + (m1 >> 16) + (m2 >> 16) + (mid >> 16), ((mid & 0xFFFF) << 16) | (low & 0xFFFF)


def _philox(seed, stream, counter):
    """Philox 4x32 with 10 rounds: four 32-bit integers for every (stream, counter)."""
    x, y, z, w = counter & _MASK, counter >> 32, stream & _MASK, stream >> 32
    k0, k1 = seed & _MASK, (seed >> 32) & _MASK
    for _ in range(10):
        h0, l0 = _multiply(0xD2511F53, x)
        h1, l1 = _multiply(0xCD9E8D57, z)
        x, y, z, w = h1 ^ y ^ k0, l1, h0 ^ w ^ k1, l0
        k0, k1 = (k0 + 0x9E3779B9) & _MASK, (k1 + 0xBB67AE85) & _MASK
    return x, y, z, w


def _box_muller(a, b):
    unit = 2.3283064e-10  # 2^-32
    u, angle = a.float() * unit + unit / 2, (b.float() * unit + unit / 2) * (2 * math.pi)
    radius = torch.sqrt(-2 * torch.log(u))
    return torch.sin(angle) * radius, torch.cos(angle) * radius


class CudaNoise:
    """The successive results of torch.randn(shape, generator=torch.Generator("cuda").manual_seed(seed)) on a GPU with
    `blocks` thread blocks. With rows, only these rows (first axis) are computed; the stream advances as for all rows."""

    def __init__(self, seed, blocks, device="cpu", rows=None):
        self.seed, self.blocks, self.device, self.rows, self.offset = int(seed), blocks, device, rows, 0

    def __call__(self, *shape):
        n, per_row = math.prod(shape), math.prod(shape[1:])
        threads = 256 * min(self.blocks, (n + 255) // 256)
        rows = range(shape[0]) if self.rows is None else self.rows
        index = (torch.as_tensor(list(rows), device=self.device)[:, None] * per_row
                 + torch.arange(per_row, device=self.device)).flatten()
        stream, turn = index % threads, index // threads  # a thread uses its four normals one after the other
        a, b, c, d = _philox(self.seed, stream, self.offset // 4 + turn // 4)
        four = torch.stack([*_box_muller(a, b), *_box_muller(c, d)])
        self.offset += ((n - 1) // (4 * threads) + 1) * 4
        return four.gather(0, (turn % 4)[None])[0].view(len(rows), *shape[1:])


def noise_stream(seed, gpu=None, device="cuda", rows=None):
    """A function (*shape) -> normal random numbers (only `rows` of them) for successive draws of one generator.

    gpu: a key of GPU_BLOCKS, or None for the device's own generator."""
    if gpu is not None and gpu not in GPU_BLOCKS:
        raise ValueError(f"unknown GPU type '{gpu}'. Known: {', '.join(GPU_BLOCKS)}")
    if gpu is not None and device_blocks(device) != GPU_BLOCKS[gpu]:
        return CudaNoise(seed, GPU_BLOCKS[gpu], device, rows)
    generator = torch.Generator(device=device).manual_seed(int(seed))

    def draw(*shape):
        x = torch.randn(shape, device=device, generator=generator)
        return x if rows is None else x[torch.as_tensor(list(rows), device=device)]

    return draw
