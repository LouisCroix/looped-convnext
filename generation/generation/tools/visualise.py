"""Animations of the generators: denoising, the estimate after every pass of the loop, and interpolation. GIF and PNG.

    python tools/visualise.py trajectory --model HT-H-6x4 HC-H-3x4 --pick 207:20 291:7 --out out/visuals
    python tools/visualise.py interpolate --model HT-H-6x4 HC-H-3x4 --pair 207:20-263:27 --out out/visuals

A pick class:index is sample `index` of a batch of --batch samples of one class, as in paper_samples.json: with the default
settings the final image of pick 207:20 is the one in the paper's figure of selected samples.

trajectory   follows the SDE sampler (250 steps, guidance 3.0, seed 7) and records every 5th step:
    passes_<class>_<index>.gif        the clean-image estimate x_0 = x_t - t v that the model would give after 1, 2, .. passes
                                      at the current noisy state x_t. Rows are models, columns are passes. The trajectory
                                      itself always uses the trained number of passes. Skip these with --passes 0.
    denoise_noisy.gif                 the decoded noisy state x_t: plain denoising. Rows are models, columns are picks.
    denoise_estimate.gif              the clean-image estimate of the full model at the same steps. Both end with the sample.
    <model>_passes_<class>_<index>.png, <model>_denoise.png    still versions with a few of the recorded steps
interpolate  mixes two (class, noise) pairs in 49 steps: spherical interpolation of the starting noise, linear interpolation
             of the class embedding, then the deterministic Heun sampler with 100 steps, so a frame depends on the weight only:
    interpolate_<class>_<index>__<class>_<index>.gif and .png   there and back; one row per model in the PNG

Only the estimates of the exit-loss models after fewer passes were trained for. For all other models they show what the
loop has computed so far, not an image the model was trained to give. The noise is that of an RTX A5000 on every device (see
looped_gen/noise.py; --noise_gpu native uses the device's own). --save_arrays also writes the frames as npz files.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from looped_gen.flow import make_velocity_fn, sample_ode  # noqa: E402
from looped_gen.noise import noise_stream  # noqa: E402
from looped_gen.utils import autocast_bf16  # noqa: E402
from paper_samples import parse_pick  # noqa: E402
from sample import CKPT_DIR, VAE_ID, decode, load_model, load_vae, replay  # noqa: E402

GAP = 4


# ---------------------------------------------------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def trajectory(model, to_images, c, indices, *, passes=(1, 2, 3, 4), cfg=3.0, steps=250, every=5, seed=7, batch=32, gpu=None):
    """Records samples `indices` of class c. to_images maps latents to uint8 images (N, H, W, 3).

    Returns {"t": (T,), "final": (S, H, W, 3), "xt", "x0", "p1", "p2", ..: (T, S, H, W, 3)}; T records, S samples."""
    y = torch.full((len(indices),), c, device=next(model.parameters()).device)
    times, latents = [], {"xt": [], "x0": [], **{f"p{k}": [] for k in passes}}

    def network(k):
        def call(x, t, y):
            with autocast_bf16(x.device):
                return model(x, t, y, loops=k)
        return make_velocity_fn(call, y, cfg_scale=cfg, null_class=model.num_classes)

    after = {k: network(k) for k in passes}

    def record(i, t, x, velocity):
        if i % every and i != steps - 1:
            return
        times.append(t)
        latents["xt"].append(x.cpu())
        latents["x0"].append((x - t * velocity).cpu())
        for k, v in after.items():
            latents[f"p{k}"].append((x - t * v(x, t)).cpu())

    final = replay(model, np.full(batch, c), indices, seed=seed, batch_index=c, gpu=gpu, cfg=cfg, steps=steps, on_step=record)
    out = {"t": np.array(times, np.float32), "final": to_images(final)}
    for key, value in latents.items():
        images = to_images(torch.cat(value).to(final.device))
        out[key] = images.reshape(len(times), len(indices), *images.shape[1:])
    return out


def slerp(a, b, weights):
    """Spherical interpolation of two noise tensors: one row per weight."""
    x, y, w = a.flatten().double(), b.flatten().double(), weights.double().view(-1, 1)
    angle = torch.acos((x @ y / (x.norm() * y.norm())).clamp(-1, 1))
    if angle < 1e-6:  # the same noise twice
        return torch.lerp(x, y, w).view(len(w), *a.shape).float()
    return ((torch.sin((1 - w) * angle) * x + torch.sin(w * angle) * y) / torch.sin(angle)).view(len(w), *a.shape).float()


@torch.no_grad()
def interpolate(model, to_images, start, end, *, frames=49, cfg=3.0, steps=100, sampler="heun", seed=7, batch=32, gpu=None):
    """Images between two picks (class, index): (frames, H, W, 3)."""
    device = next(model.parameters()).device
    shape = (batch, model.in_ch, model.input_size, model.input_size)
    a, b = (noise_stream(seed * 1_000_003 + c, gpu, device, [j])(*shape)[0] for c, j in (start, end))
    weights = torch.linspace(0, 1, frames, device=device)
    table = model.y_embed.weight

    def mix(module, inputs, out):  # the embedding of the class; "no class" (guidance) stays as it is
        conditional = inputs[0] != model.num_classes
        if start[0] == end[0] or not conditional.any():
            return out
        out = out.clone()
        out[conditional] = torch.lerp(table[start[0]].float(), table[end[0]].float(), weights[:, None]).to(out.dtype)
        return out

    def network(x, t, y):
        with autocast_bf16(device):
            return model(x, t, y)

    hook = model.y_embed.register_forward_hook(mix)
    try:
        y = torch.full((frames,), start[0], device=device)
        v = make_velocity_fn(network, y, cfg_scale=cfg, null_class=model.num_classes)
        z = sample_ode(v, slerp(a, b, weights), steps=steps, method=sampler)
    finally:
        hook.remove()
    return to_images(z)


# ---------------------------------------------------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------------------------------------------------
def draw(rows, size, title="", columns=None, names=None):
    """A labelled grid. rows: lists of images; columns: text above every column; names: text left of every row."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(14)
    except TypeError:  # Pillow before 10.1 has one size only
        font = ImageFont.load_default()
    left = 0 if names is None else 12 + int(max(font.getlength(n) for n in names))
    top = (22 if title else 0) + (22 if columns else 0)
    w = left + len(rows[0]) * (size + GAP) - GAP
    image = Image.new("RGB", (w, top + len(rows) * (size + GAP) - GAP), "white")
    pen = ImageDraw.Draw(image)
    pen.text((left + 2, 3), title, fill="black", font=font)
    for i, row in enumerate(rows):
        y = top + i * (size + GAP)
        if names is not None:
            pen.text((4, y + size // 2 - 8), names[i], fill="black", font=font)
        for j, tile in enumerate(row):
            x = left + j * (size + GAP)
            image.paste(Image.fromarray(tile).resize((size, size), Image.LANCZOS), (x, y))
            if columns and i == 0:
                pen.text((x + (size - font.getlength(columns[j])) / 2, top - 19), columns[j], fill="black", font=font)
    return image


def save_gif(frames, path, ms=80, hold=1500):
    """hold: how long the last frame stays."""
    from PIL import Image
    frames = [f.convert("P", palette=Image.ADAPTIVE, colors=255, dither=Image.NONE) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[ms] * (len(frames) - 1) + [hold], loop=0,
                   optimize=False, disposal=1)
    print(f"wrote {path} ({len(frames)} frames)", flush=True)


def some(n, count=7):
    """`count` evenly spaced positions of 0 .. n - 1, both ends included."""
    return sorted({round(v) for v in np.linspace(0, n - 1, count)})


def write_trajectory(out, records, picks, passes, size=160):
    """records[model][(class, index)] = {"t", "final", "xt", "x0", "p1", ..} of one sample."""
    models = list(records)
    times = records[models[0]][picks[0]]["t"]
    label = [f"t = {t:.2f}" for t in times]
    for pick in picks if passes else []:
        name = f"passes_{pick[0]}_{pick[1]}"
        columns = [f"{k} pass{'es' if k > 1 else ''}" for k in passes]
        save_gif([draw([[records[m][pick][f"p{k}"][r] for k in passes] for m in models], size,
                       f"clean-image estimate, {label[r]}", columns, models) for r in range(len(times))], out / f"{name}.gif")
        for m in models:
            show = some(len(times))
            draw([[records[m][pick][f"p{k}"][r] for r in show] for k in passes], size, m, [label[r] for r in show],
                 columns).save(out / f"{m}_{name}.png")
    for key, name, text in (("xt", "denoise_noisy", "noisy state"), ("x0", "denoise_estimate", "clean-image estimate")):
        columns = [f"{c}:{j}" for c, j in picks]
        frames = [draw([[records[m][p][key][r] for p in picks] for m in models], size, f"{text}, {label[r]}", columns, models)
                  for r in range(len(times))]
        frames.append(draw([[records[m][p]["final"] for p in picks] for m in models], size, "final sample", columns, models))
        save_gif(frames, out / f"{name}.gif")
    for m in models:
        show = some(len(times), 6)
        rows, names = [], []
        for p in picks:
            for key, text in (("xt", "noisy"), ("x0", "estimate")):
                rows.append([records[m][p][key][r] for r in show] + [records[m][p]["final"]])
                names.append(f"{p[0]}:{p[1]} {text}")
        draw(rows, size, m, [label[r] for r in show] + ["sample"], names).save(out / f"{m}_denoise.png")


def write_interpolation(out, images, start, end, size=192):
    """images[model] = (frames, H, W, 3)."""
    models = list(images)
    n = len(images[models[0]])
    name = f"interpolate_{start[0]}_{start[1]}__{end[0]}_{end[1]}"
    order = [*range(n), *range(n - 2, 0, -1)]  # there and back
    save_gif([draw([[images[m][i] for m in models]], size, f"weight {i / max(n - 1, 1):.2f}", models) for i in order],
             out / f"{name}.gif", hold=80)
    show = some(n, 9)
    draw([[images[m][i] for i in show] for m in models], size, "", [f"{i / max(n - 1, 1):.2f}" for i in show],
         models).save(out / f"{name}.png")


# ---------------------------------------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["trajectory", "interpolate"])
    p.add_argument("--model", nargs="+", default=["HT-H-6x4", "HC-H-3x4"], help="public names or checkpoint files")
    p.add_argument("--out", default="out/visuals")
    p.add_argument("--cfg", type=float, default=3.0, help="guidance scale")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--batch", type=int, default=32, help="samples of a class drawn together; an index is below this number")
    p.add_argument("--size", type=int, default=None, help="edge of a tile in pixels (default 160 and 192)")
    p.add_argument("--steps", type=int, default=None, help="sampler steps (default: 250 SDE steps, 100 Heun steps)")
    p.add_argument("--noise_gpu", default="RTX A5000", help="GPU type whose random numbers are used, or native")
    p.add_argument("--save_arrays", action="store_true", help="also write the decoded frames as npz")
    p.add_argument("--ckpt_dir", default=CKPT_DIR)
    p.add_argument("--vae", default=VAE_ID, help="Hugging Face id or local folder of the VAE")
    p.add_argument("--device", default=None)
    g = p.add_argument_group("trajectory")
    g.add_argument("--pick", nargs="+", default=["207:20", "291:7"], metavar="CLASS:INDEX")
    g.add_argument("--passes", type=int, nargs="+", default=None,
                   help="numbers of passes to show (default: 1 up to the trained number of the first model; 0: none)")
    g.add_argument("--every", type=int, default=5, help="record every N-th step (and the last one)")
    g = p.add_argument_group("interpolate")
    g.add_argument("--pair", nargs="+", default=["207:20-263:27"], metavar="CLASS:INDEX-CLASS:INDEX")
    g.add_argument("--frames", type=int, default=49, help="number of interpolation weights from 0 to 1")
    g.add_argument("--sampler", default="heun", choices=["heun", "euler"])
    a = p.parse_args()
    try:
        picks = [parse_pick(v) for v in a.pick]
        pairs = [tuple(parse_pick(v) for v in pair.split("-")) for pair in a.pair]
        assert all(len(pair) == 2 for pair in pairs)
        assert all(j < a.batch for _, j in (picks if a.mode == "trajectory" else sum(pairs, ())))
    except (ValueError, AssertionError) as e:
        p.error(str(e) or "a pair is written class:index-class:index, and every index must be below --batch")
    gpu = None if a.noise_gpu == "native" else a.noise_gpu
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vae = load_vae(a.vae, a.device)
    common = dict(cfg=a.cfg, seed=a.seed, batch=a.batch, gpu=gpu)
    results, passes = {}, a.passes
    for name in a.model:
        model = load_model(name, a.device, a.ckpt_dir)
        key = Path(name).stem if Path(name).is_file() else name
        print(f"{key}: {model.name}, {model.train_steps} training steps, {model.loops} passes", flush=True)
        results[key] = {}
        if a.mode == "trajectory":
            passes = list(range(1, model.loops + 1)) if passes is None else [k for k in passes if k > 0]
            if max(passes, default=0) > model.loops:
                print(f"note: {key} was trained with {model.loops} passes; more passes give poor estimates (see --passes)")
            for c in dict.fromkeys(c for c, _ in picks):  # the picks of one class come from one batch
                js = [j for q, j in picks if q == c]
                record = trajectory(model, lambda z: decode(vae, z), c, js, passes=passes, steps=a.steps or 250,
                                    every=a.every, **common)
                if a.save_arrays:
                    np.savez(out / f"trajectory_{key}_{c}.npz", index=np.array(js), **record)
                for s, j in enumerate(js):
                    results[key][c, j] = {k: v if k == "t" else v[s] if k == "final" else v[:, s] for k, v in record.items()}
        else:
            for pair in pairs:
                images = interpolate(model, lambda z: decode(vae, z), *pair, frames=a.frames, steps=a.steps or 100,
                                     sampler=a.sampler, **common)
                results[key][pair] = images
                if a.save_arrays:
                    (c1, j1), (c2, j2) = pair
                    np.savez(out / f"interpolate_{key}_{c1}_{j1}__{c2}_{j2}.npz", images=images)
        del model
    if a.mode == "trajectory":
        write_trajectory(out, results, picks, passes, a.size or 160)
    else:
        for pair in pairs:
            write_interpolation(out, {m: results[m][pair] for m in results}, *pair, a.size or 192)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
