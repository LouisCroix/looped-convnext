"""Encode ImageNet into the Stable Diffusion VAE latents that train.py reads.

    python tools/prepare_latents.py --data /path/to/imagenet --out data/latents --splits val train

--data holds train/<class folder>/*.JPEG and val/<class folder>/*.JPEG; the class id is the index of the folder name in
sorted order. Uses every visible GPU (set CUDA_VISIBLE_DEVICES to choose). Needs the diffusers package for the VAE.

Written for every split (see looped_gen/data.py for how it is used):
    {split}_moments.npy  float16 (N, 2, 8, 32, 32): [image, horizontal flip], posterior mean (4) and std (4), not scaled.
                         1,281,167 training images take 42 GB, the 50,000 validation images 1.6 GB
    {split}_labels.npy   int16 (N,)
    {split}_files.txt    source file of every row, relative to --data

Preprocessing is the ADM / DiT centre crop: halve with a box filter while the short side is at least 512, resize the short
side to 256 (bicubic), crop the centre 256x256, scale to [-1, 1]. The encoder runs in fp16, as for the paper's latents.

An interrupted run continues when the same command is started again: rows are written in chunks, and finished chunks are
listed in {split}_progress/.

center_crop_arr is taken from openai/guided-diffusion (MIT licence, Copyright (c) 2021 OpenAI).
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

VAE_ID = "stabilityai/sd-vae-ft-ema"
ROW = (2, 8, 32, 32)
CHUNK = 4096  # rows per restartable chunk


def center_crop_arr(pil_image, image_size=256):
    """Centre crop of ADM; the version of openai/guided-diffusion, reformatted."""
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return arr[crop_y:crop_y + image_size, crop_x:crop_x + image_size]


class Crops(torch.utils.data.Dataset):
    def __init__(self, root, files):
        self.root, self.files = root, files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(os.path.join(self.root, self.files[i])) as im:
            return i, torch.from_numpy(center_crop_arr(im.convert("RGB"))).permute(2, 0, 1).contiguous()


def list_images(data, split):
    root = Path(data, split)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    files, labels = [], []
    for label, c in enumerate(classes):
        names = sorted(f.name for f in (root / c).iterdir() if f.suffix.lower() in (".jpeg", ".jpg", ".png"))
        files += [f"{split}/{c}/{n}" for n in names]
        labels += [label] * len(names)
    if not files:
        raise SystemExit(f"no images under {root}/<class folder>/")
    return files, np.asarray(labels, dtype=np.int16), len(classes)


@torch.inference_mode()
def encode(vae, images, dtype):
    """uint8 (B, 3, 256, 256) -> (B, 2, 8, 32, 32): mean and std of the posterior for the image and its flip."""
    x = images.float().div_(127.5).sub_(1.0)
    x = torch.cat([x, x.flip(3)]).to(dtype).contiguous()
    mean, logvar = vae.quant_conv(vae.encoder(x)).float().chunk(2, dim=1)
    out = torch.cat([mean, torch.exp(0.5 * logvar.clamp(-30.0, 20.0))], dim=1)
    return torch.stack(out.chunk(2), dim=1)


def finished_chunks(progress):
    return {int(line) for f in progress.glob("rank*.txt") for line in f.read_text().split()}


def worker(rank, world, a, split, files, todo):
    from diffusers.models import AutoencoderKL
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dtype = {"fp16": torch.float16, "fp32": torch.float32}[a.dtype]
    vae = AutoencoderKL.from_pretrained(a.vae, low_cpu_mem_usage=False).to(device, dtype).eval()
    rows = np.lib.format.open_memmap(Path(a.out, f"{split}_moments.partial.npy"), mode="r+")
    batches, last_of_chunk = [], {}
    for c in todo[rank::world]:
        end = min(len(files), (c + 1) * CHUNK)
        batches += [list(range(i, min(end, i + a.batch))) for i in range(c * CHUNK, end, a.batch)]
        last_of_chunk[end - 1] = c
    loader = torch.utils.data.DataLoader(Crops(a.data, files), batch_sampler=batches, num_workers=a.workers, pin_memory=True)
    start = done = 0
    with open(Path(a.out, f"{split}_progress", f"rank{rank}.txt"), "a") as progress:
        for idx, images in loader:
            start = start or time.time()
            moments = encode(vae, images.to(device, non_blocking=True), dtype)
            if not torch.isfinite(moments).all():
                raise FloatingPointError(f"non-finite latents in rows {int(idx[0])} .. {int(idx[-1])}")
            rows[int(idx[0]):int(idx[-1]) + 1] = moments.half().cpu().numpy()
            done += len(idx)
            if int(idx[-1]) in last_of_chunk:
                rows.flush()
                progress.write(f"{last_of_chunk[int(idx[-1])]}\n")
                progress.flush()
                print(f"[{split}, GPU {rank}] {done} images, {done / max(time.time() - start, 1e-9):.0f} per second", flush=True)


def run_split(a, split):
    out = Path(a.out)
    final, partial = out / f"{split}_moments.npy", out / f"{split}_moments.partial.npy"
    if final.exists():
        print(f"[{split}] {final} exists, nothing to do")
        return
    files, labels, n_classes = list_images(a.data, split)
    listing = out / f"{split}_files.txt"
    if partial.exists():
        if listing.read_text().splitlines() != files:
            raise SystemExit(f"{partial} was started with other images; delete it to start again")
    else:
        listing.write_text("\n".join(files) + "\n")
        np.save(out / f"{split}_labels.npy", labels)
        np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16, shape=(len(files), *ROW)).flush()
    progress = out / f"{split}_progress"
    progress.mkdir(exist_ok=True)
    chunks = set(range(-(-len(files) // CHUNK)))
    todo = sorted(chunks - finished_chunks(progress))
    world = min(torch.cuda.device_count(), max(len(todo), 1))
    if world == 0:
        raise SystemExit("no GPU is visible")
    print(f"[{split}] {len(files)} images, {n_classes} classes, {len(todo)} of {len(chunks)} chunks to do, {world} GPU(s)")
    torch.multiprocessing.spawn(worker, args=(world, a, split, files, todo), nprocs=world)
    if finished_chunks(progress) != chunks:
        raise SystemExit(f"[{split}] some chunks are missing; start the command again")
    os.replace(partial, final)
    print(f"[{split}] wrote {final}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="data/latents")
    p.add_argument("--splits", nargs="+", default=["val", "train"])
    p.add_argument("--vae", default=VAE_ID, help="Hugging Face id or local folder")
    p.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    p.add_argument("--batch", type=int, default=64, help="images per batch (encoded with their flips)")
    p.add_argument("--workers", type=int, default=8, help="image-loading processes per GPU")
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for split in a.splits:
        run_split(a, split)


if __name__ == "__main__":
    main()
