"""Sample ImageNet 256x256 images from the looped denoisers.

    python sample.py --list
    python sample.py --model HC-H-3x4 --out out/hc.png
    python sample.py --model HT-H-6x4 HC-H-3x4 --cfg 3.0 --classes 207 360 88 291 --rows 3 --out out/pair.png
    python sample.py --model HC-H-3x4-exit --loops 2 --cfg 1.75 --out out/two_passes.png
    python sample.py --model HC-H-3x4 --npz out/hc.npz --n 50000 --sampler sde --steps 250 --cfg 1.75    # for FID-50K

--model takes a public name (the file <ckpt_dir>/<name>.pt written by tools/export_checkpoint.py) or the path of a
checkpoint: an exported file, or a full training checkpoint of train.py, whose EMA weights are used.

Grid mode (--out): columns are classes and rows are noise seeds. Every model of one call gets the same classes and the
same noise, so grids can be compared cell by cell.

Bulk mode (--npz): the input format of the ADM evaluator, arr_0 uint8 (N, 256, 256, 3) and labels int64 (N,); sample i
has class i % 1000. Batch b draws its noise from a generator seeded with (seed, b), so the result does not depend on
how the work is split, only on --batch and on the type of GPU (looped_gen/noise.py says why). To use several GPUs, start
one process per GPU with --world W --rank r, then run the same command once with --world W --merge. On a CUDA device,
bulk mode compiles the network and the VAE decoder first. --no-compile runs the original code, which also saves the time of
the compilation in a short job; the samples of the two differ by rounding.

--latents FILE.npz writes the final latents (N, 4, 32, 32) instead of images and does not need the VAE.

The samples of the paper's figures: tools/paper_samples.py. Animations: tools/visualise.py.
"""
import argparse
import gc
import json
import os
import textwrap
import time
from pathlib import Path

import numpy as np
import torch

from looped_gen import CHECKPOINTS, build_from_config, count_params
from looped_gen.data import VAE_SCALE
from looped_gen.flow import make_velocity_fn, sample_ode, sample_sde
from looped_gen.noise import noise_stream
from looped_gen.utils import autocast_bf16

ROOT = Path(__file__).resolve().parent
CKPT_DIR = os.environ.get("LOOPED_GEN_CKPTS", str(ROOT / "checkpoints"))
VAE_ID = "stabilityai/sd-vae-ft-ema"  # the Stable Diffusion VAE whose latents the models are trained on
# golden retriever, otter, red panda, macaw, arctic fox, lion, cheeseburger, balloon
DEFAULT_CLASSES = [207, 360, 387, 88, 279, 291, 933, 417]


def model_table():
    return json.loads((ROOT / "models.json").read_text())


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(name_or_path, device=None, ckpt_dir=CKPT_DIR, raw=False):
    """The model in eval mode with its EMA weights (raw=True: the raw weights of a full training checkpoint)."""
    device = torch.device(device or default_device())
    path = Path(name_or_path)
    if name_or_path in CHECKPOINTS:
        path = Path(ckpt_dir) / f"{name_or_path}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"no checkpoint at {path} (public names: {', '.join(CHECKPOINTS)})")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if "config" not in ck:
        raise ValueError(f"{path} has no model configuration; convert it with tools/export_checkpoint.py")
    if "layout" not in ck["config"]:
        raise ValueError(f"{path} was written by an older export of these models and cannot be read by this code. Older files "
                         "have the same names, and some hold weights of another training length. Replace it with the file of "
                         "the current release, or export the full training checkpoint again with tools/export_checkpoint.py")
    if raw and "model" not in ck:
        raise ValueError(f"{path} holds EMA weights only")
    model = build_from_config(ck["config"])
    model.load_state_dict(ck["model"] if raw else ck.get("ema", ck.get("state_dict")), strict=True)
    model.name, model.train_steps = ck["name"], ck["step"]
    model = model.to(device).eval().requires_grad_(False)
    if model.channels_last:
        model = model.to(memory_format=torch.channels_last)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return model


def load_vae(vae=VAE_ID, device=None):
    """vae: a Hugging Face id (downloaded on first use, about 335 MB) or a local folder in the diffusers format."""
    from diffusers.models import AutoencoderKL
    return AutoencoderKL.from_pretrained(vae, low_cpu_mem_usage=False).to(device or default_device()).eval()


@torch.no_grad()
def decode(vae, z, bf16=False, chunk=25):
    """Latents (B, 4, 32, 32) -> uint8 images (B, 256, 256, 3)."""
    out = []
    for i in range(0, len(z), chunk):
        with torch.autocast(z.device.type, dtype=torch.bfloat16, enabled=bf16):
            img = vae.decode(z[i:i + chunk] / VAE_SCALE).sample
        img = ((img.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
        out.append(img.permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def generate(model, vae, labels, *, sampler="euler", steps=50, cfg=1.0, seed=0, batch=None, first_batch=0, loops=None,
             vae_bf16=False, progress=False):
    """Samples for the class ids in `labels`: (uint8 images (N, 256, 256, 3) or None without a VAE, latents (N, 4, 32, 32)).

    sampler      "euler" (1 network call per step), "heun" (2 calls) or "sde" (1 call; the paper's FID-50K: 250 steps)
    cfg          classifier-free guidance scale w; 1.0 = no guidance (half the cost)
    batch        chunk size (default: all labels at once). Chunk b draws its noise from a generator seeded with
                 (seed, first_batch + b), so the result depends on it
    loops        number of passes over the shared blocks (default: as trained)
    """
    device = next(model.parameters()).device
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if len(labels) == 0 or labels.min() < 0 or labels.max() >= model.num_classes:
        raise ValueError(f"labels must be class ids in 0 .. {model.num_classes - 1}")
    if steps < (2 if sampler == "sde" else 1) or (loops is not None and loops < 1):
        raise ValueError("steps must be at least 1 (2 for the sde sampler) and loops at least 1")
    batch = batch or len(labels)
    images, latents = [], []

    def network(x, t, y):
        with autocast_bf16(device):
            return model(x, t, y, loops=loops)

    start = time.time()
    for b, i in enumerate(range(0, len(labels), batch)):
        y = torch.as_tensor(labels[i:i + batch], device=device)
        g = torch.Generator(device=device).manual_seed(seed * 1_000_003 + first_batch + b)
        noise = torch.randn(len(y), model.in_ch, model.input_size, model.input_size, device=device, generator=g)
        v = make_velocity_fn(network, y, cfg_scale=cfg, null_class=model.num_classes)
        if sampler == "sde":
            z = sample_sde(v, noise, steps=steps, generator=g)
        else:
            z = sample_ode(v, noise, steps=steps, method=sampler)
        latents.append(z.cpu())
        if vae is not None:
            images.append(decode(vae, z, vae_bf16))
        if progress:
            done, secs = i + len(y), time.time() - start
            print(f"  {done}/{len(labels)} samples, {secs / 60:.1f} min, "
                  f"about {secs / done * (len(labels) - done) / 60:.1f} min left", flush=True)
    return np.concatenate(images) if images else None, torch.cat(latents)


@torch.no_grad()
def replay(model, labels, rows, *, seed=0, batch_index=0, gpu=None, cfg=1.0, steps=250, loops=None, whole_batch=True,
           on_step=None):
    """Some samples of one batch of the SDE sampler, with the random numbers the batch had: latents (len(rows), 4, 32, 32).

    The result equals generate(model, vae, labels, sampler="sde", seed=seed, first_batch=batch_index)[1][rows] on a GPU of
    type `gpu` (see looped_gen/noise.py; None: this device). whole_batch=False runs the network on the wanted rows only. This
    is faster for a large batch, but bfloat16 rounding depends on the batch size, so fine detail can change.
    on_step(i, t, x, velocity) receives the wanted rows at every network call."""
    device = next(model.parameters()).device
    y = torch.as_tensor(np.asarray(labels, dtype=np.int64), device=device)
    rows = [int(r) for r in rows]
    if not rows or min(rows) < 0 or max(rows) >= len(y):
        raise ValueError(f"rows must be sample numbers in 0 .. {len(y) - 1}")
    shape = (len(y), model.in_ch, model.input_size, model.input_size)
    stream = noise_stream(seed * 1_000_003 + batch_index, gpu, device, None if whole_batch else rows)
    keep = torch.as_tensor(rows if whole_batch else range(len(rows)), device=device)

    def network(x, t, y):
        with autocast_bf16(device):
            return model(x, t, y, loops=loops)

    v = make_velocity_fn(network, y if whole_batch else y[rows], cfg_scale=cfg, null_class=model.num_classes)
    record = None if on_step is None else lambda i, t, x, vel: on_step(i, t, x[keep], vel[keep])
    return sample_sde(v, stream(*shape), steps=steps, draw=lambda: stream(*shape), on_step=record)[keep]


def compile_by_default(device):
    """Whether bulk mode compiles if neither --compile nor --no-compile is given."""
    return torch.device(device).type == "cuda"


def compile_sampler(model, vae, batch_sizes, *, cfg=1.0, loops=None, vae_bf16=False):
    """torch.compile for the network and the VAE decoder, in place: the weights and their names stay the same.

    Runs one sampling step at every batch size of the job. All compilation, and any error in it, therefore comes before the
    sampling. dynamic=False builds one graph per size, so a full batch does not depend on which sizes were compiled."""
    model.compile(dynamic=False)
    if vae is not None:
        vae.decoder.compile(dynamic=False)
    for n in batch_sizes:
        generate(model, vae, [0] * n, steps=1, cfg=cfg, loops=loops, vae_bf16=vae_bf16)
    if not torch._dynamo.utils.counters["stats"]["unique_graphs"]:
        raise RuntimeError("nothing was compiled; is TORCH_COMPILE_DISABLE or TORCHDYNAMO_DISABLE set?")


def prepare_sampler(model, vae, batch_sizes, *, fall_back, **options):
    """compile_sampler with a message; with fall_back, a failure restores the original code instead of stopping."""
    start = time.time()
    try:
        compile_sampler(model, vae, batch_sizes, **options)
    except Exception as error:
        if not fall_back:
            raise
        reason = textwrap.shorten(f"{type(error).__name__}: {error}", 1000)
    else:
        print(f"compiled for batch sizes {batch_sizes} in {time.time() - start:.0f} s", flush=True)
        return
    for module in (model, vae and vae.decoder):
        if module is not None:
            module._compiled_call_impl = None  # what module.compile() sets
    gc.collect()  # the failed attempt may still hold GPU memory
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    print("WARNING: running the original, slower code, because torch.compile could not be set up (--no-compile skips the "
          f"attempt, --compile stops instead): {reason}", flush=True)


def write_grid(path, strips, rows, cols):
    """strips: [(text, images (rows * cols, 256, 256, 3))], drawn below each other."""
    from PIL import Image, ImageDraw
    parts = []
    for text, imgs in strips:
        h, w = imgs.shape[1:3]
        bar = Image.new("RGB", (cols * w, 28), "white")
        ImageDraw.Draw(bar).text((8, 8), text, fill="black")
        parts += [np.asarray(bar), imgs.reshape(rows, cols, h, w, 3).transpose(0, 2, 1, 3, 4).reshape(rows * h, cols * w, 3)]
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(parts)).save(path)
    print("wrote", path)


def default_guidance(name, table=None):
    """The guidance scale of grid mode for a checkpoint name (models.json)."""
    return (table or model_table()).get(name, {}).get("default_guidance", 1.75)


def print_table():
    print(f"{'name':18s} {'blocks x passes':>15s} {'params':>9s} {'GFLOPs':>7s} {'steps':>6s} {'FID':>6s} {'FID guided (w)':>15s}")
    table = model_table()
    for name, row in table.items():
        head = f"{name:18s} {row['blocks']:>11d} x {row['passes']} {row['params_M']:8.2f}M {row['gflops']:7.2f}"
        rows = [r for r in table[row.get("same_model_as", name)]["results"] if r["checkpoint"] == name]
        for r in rows or [None]:
            if r is None:
                print(f"{head} {row['train_steps'] // 1000:5d}K {'-':>6s} {'-':>15s}")
            else:
                print(f"{head} {r['train_steps'] // 1000:5d}K {r['fid']:6.2f} "
                      f"{r['guided_fid']:8.2f} ({r['guidance_scale']:.2f})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="print the models of the paper and exit")
    p.add_argument("--model", nargs="+", help="public names or checkpoint files")
    p.add_argument("--ckpt_dir", default=CKPT_DIR, help="folder with <name>.pt (default: $LOOPED_GEN_CKPTS or checkpoints/)")
    p.add_argument("--raw", action="store_true", help="raw instead of EMA weights (full training checkpoints only)")
    p.add_argument("--vae", default=VAE_ID, help="Hugging Face id or local folder of the VAE")
    p.add_argument("--device", default=None, help="cuda, cuda:1 or cpu (default: cuda if available)")
    p.add_argument("--sampler", default="euler", choices=["euler", "heun", "sde"])
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--cfg", type=float, default=None,
                   help="guidance scale, 1.0 = none. Grid mode default: default_guidance of models.json; bulk mode: required")
    p.add_argument("--loops", type=int, default=None, help="passes over the shared blocks (default: as trained)")
    p.add_argument("--seed", type=int, default=0)
    g = p.add_argument_group("grid mode")
    g.add_argument("--out", help="output PNG")
    g.add_argument("--classes", type=int, nargs="+", default=DEFAULT_CLASSES, help="ImageNet class ids, 0-999")
    g.add_argument("--rows", type=int, default=2, help="noise seeds per class")
    g = p.add_argument_group("bulk mode")
    g.add_argument("--npz", help="output npz with images")
    g.add_argument("--latents", help="output npz with latents")
    g.add_argument("--n", type=int, default=50_000)
    g.add_argument("--batch", type=int, default=250)
    g.add_argument("--vae_bf16", action="store_true", help="decode in bfloat16 (used for the paper's FID-10K curves)")
    g.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None,
                   help="torch.compile the network and the VAE decoder: faster steps and less memory, but the start takes "
                        "longer (on a CPU it also needs a C++ compiler). Default: on for a CUDA device, falling back to the "
                        "original code with a warning if it fails; with --compile, a failure stops")
    g.add_argument("--rank", type=int, default=0)
    g.add_argument("--world", type=int, default=1)
    g.add_argument("--merge", action="store_true", help="join the --world part files into the output file")
    a = p.parse_args()

    if a.list:
        return print_table()
    if sum(bool(v) for v in (a.out, a.npz, a.latents)) != 1:
        p.error("give exactly one of --out, --npz and --latents")
    bulk = a.npz or a.latents
    if bulk:
        path = Path(bulk if bulk.endswith(".npz") else bulk + ".npz")  # a name like "cfg1.75" keeps its last digits
        part = lambda r: path.with_name(f"{path.stem}.part{r}of{a.world}.npz")  # noqa: E731
        if a.merge:
            parts = [np.load(part(r)) for r in range(a.world)]
            np.savez(path, **{k: np.concatenate([q[k] for q in parts]) for k in parts[0].files})
            print(f"merged {a.world} parts into {path}")
            return
    if not a.model:
        p.error("give --model (see --list)")
    device = a.device or default_device()
    if a.compile and not bulk:
        p.error("--compile is for bulk mode (--npz or --latents); a grid takes less time than the compilation")

    if bulk:
        if len(a.model) != 1 or a.cfg is None:
            p.error("bulk mode takes one model and needs --cfg (1.0 = no guidance)")
        n_batches = -(-a.n // a.batch)
        first, stop = a.rank * n_batches // a.world, (a.rank + 1) * n_batches // a.world
        if first == stop:
            p.error("more processes than batches")
        labels = (np.arange(a.n) % 1000)[first * a.batch:stop * a.batch]
        model = load_model(a.model[0], device, a.ckpt_dir, a.raw)
        vae = load_vae(a.vae, device) if a.npz else None
        print(f"{model.name} ({count_params(model) / 1e6:.2f}M, step {model.train_steps}): {len(labels)} samples, {a.sampler} "
              f"{a.steps} steps, guidance {a.cfg}, {a.loops or model.loops} passes; written at the end", flush=True)
        if compile_by_default(device) if a.compile is None else a.compile:
            sizes = {min(a.batch, len(labels)), len(labels) % a.batch} - {0}  # full batches and a shorter last one
            prepare_sampler(model, vae, sorted(sizes), fall_back=a.compile is None, cfg=a.cfg, loops=a.loops, vae_bf16=a.vae_bf16)
        else:
            print("torch.compile is off", flush=True)
        images, latents = generate(model, vae, labels, sampler=a.sampler, steps=a.steps, cfg=a.cfg, seed=a.seed,
                                   batch=a.batch, first_batch=first, loops=a.loops, vae_bf16=a.vae_bf16, progress=True)
        target = path if a.world == 1 else part(a.rank)
        target.parent.mkdir(parents=True, exist_ok=True)
        if a.npz:
            np.savez(target, arr_0=images, labels=labels)
        else:
            np.savez(target, latents=latents.numpy(), labels=labels)
        print("wrote", target)
        return

    table, vae = model_table(), load_vae(a.vae, device)
    labels = np.tile(np.array(a.classes), a.rows)
    strips = []
    for name in a.model:
        model = load_model(name, device, a.ckpt_dir, a.raw)
        cfg = a.cfg if a.cfg is not None else default_guidance(model.name, table)
        text = (f"{model.name}  {a.loops or model.loops} passes  {model.train_steps // 1000}K steps  guidance {cfg}  "
                f"{a.sampler} {a.steps}  seed {a.seed}")
        print(text, flush=True)
        images, _ = generate(model, vae, labels, sampler=a.sampler, steps=a.steps, cfg=cfg, seed=a.seed, loops=a.loops)
        strips.append((text, images))
        del model
    write_grid(Path(a.out), strips, a.rows, len(a.classes))


if __name__ == "__main__":
    main()
