"""PCA picture of dense features for a set of images of similar objects.

    python run_pca.py --images FOLDER --fit 6 --model convnext --code MODEL_CODE --checkpoint teacher.pth --out OUT

Writes per image  <name>_map.png   part colours, black outside the object mask (one pixel per cell, 112 x 144)
                  <name>_mask.png  the object mask (not for the readouts without a mask)
and once per run  contact_sheet.png  input, mask and map of every image; images outside the PCA fit are marked
                  summary.json       settings, share of variance, object share per image
See ConvNets Beat Transformers in Parameter-Matched Looped Vision Models
and the docstrings of densepca/features.py and densepca/pca.py for the method."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from densepca import features, graph, images, models, pca
from densepca.readouts import ALL_STEPS, DEFAULT, READOUTS

HERE = Path(__file__).resolve().parent


def stats_file(model, random_init=None):
    return HERE / "stats" / (f"{model}_dino.npz" if random_init is None else f"{model}_random{random_init}.npz")


def pick_device(name):
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("no CUDA device; use --device cpu (slow: a minute or more per image for the ConvNeXt)")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False      # full single precision
    return name


def contact_sheet(photos, masks, maps, fit):
    """rows: input, mask (unless masks is None), map; one column per image"""
    h, w = photos[0].shape
    gap, top, n = 6, 18, 2 if masks is None else 3
    sheet = Image.new("RGB", (len(photos) * (w + gap) - gap, top + n * (h + gap) - gap), "white")
    d = ImageDraw.Draw(sheet)
    for k, p in enumerate(photos):
        x = k * (w + gap)
        d.text((x + 2, 3), f"{p.name}  ({'in PCA fit' if k < fit else 'held out'})", "black")
        rows = [p.preview(), Image.fromarray(maps[k])]
        if masks is not None:
            rows.insert(1, Image.fromarray(masks[k].astype("uint8") * 255).convert("RGB"))
        for r, im in enumerate(rows):
            sheet.paste(im.resize((w, h), Image.LANCZOS if r == 0 else Image.NEAREST), (x, top + r * (h + gap)))
    return sheet


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder, text list or JSON list (formats: densepca/images.py); order matters")
    ap.add_argument("--set", help="name of the set, for a JSON file that holds several")
    ap.add_argument("--root", help="folder that the relative paths in the list refer to (default: the folder of the list)")
    ap.add_argument("--fit", type=int, default=6, help="fit both PCAs on the first FIT images, only project the others (default 6)")
    ap.add_argument("--model", choices=sorted(READOUTS), default="convnext")
    ap.add_argument("--readout", help="which passes are read; convnext: " + ", ".join(READOUTS["convnext"])
                    + "; vit: " + ", ".join(READOUTS["vit"]) + " (first = default)")
    ap.add_argument("--steps", help="override the normalisation before the colour PCA: comma list of axis, centre, unit; or none")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--code", help=f"DINO code directory (default: ${models.CODE_ENV} or repository dino/)")
    ap.add_argument("--checkpoint", "--ckpt", help="DINO checkpoint (or environment variable "
                    + " / ".join(models.CHECKPOINT_ENV.values()) + ")")
    ap.add_argument("--stats", help="channel statistics from compute_stats.py (default: the file in stats/ for this model)")
    ap.add_argument("--random-init", type=int, metavar="SEED", help="control: untrained weights from this seed")
    ap.add_argument("--shape", default="224x288", help="base input height x width in px, multiples of 32 (default 224x288)")
    ap.add_argument("--crop", choices=("window", "imagenet"), default="window", help="window: crop box of the list, or the "
                    "largest centred window of the base shape; imagenet: short side to 8/7 of the size, centre square")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=32, help="shifted windows per forward pass (default 32)")
    a = ap.parse_args(argv)

    shape = tuple(int(v) for v in a.shape.lower().split("x"))
    if len(shape) != 2 or any(v < 32 or v % 32 for v in shape):
        ap.error("--shape: HEIGHTxWIDTH, both multiples of 32")
    if a.crop == "imagenet" and shape[0] != shape[1]:
        ap.error("--crop imagenet needs a square --shape, e.g. 224x224")
    name = a.readout or DEFAULT[a.model]
    if name not in READOUTS[a.model]:
        ap.error(f"--readout for {a.model}: {', '.join(READOUTS[a.model])}")
    readout = READOUTS[a.model][name]
    steps = readout.steps if a.steps is None else tuple(s for s in ALL_STEPS if s in a.steps.split(","))
    if a.steps is not None and a.steps != "none" and (not a.steps or set(a.steps.split(",")) - set(ALL_STEPS)):
        ap.error(f"--steps: comma list of {', '.join(ALL_STEPS)}; or none")
    if readout.method == "graph" and steps:
        ap.error("--steps does not apply to this readout")
    photos = images.read_list(a.images, shape, a.crop, a.root, a.set)
    if not 1 <= a.fit <= len(photos):
        ap.error(f"--fit {a.fit}, but there are {len(photos)} images")
    if any(p.role for p in photos) and [p.role == "fitted" for p in photos] != [k < a.fit for k in range(len(photos))]:
        print(f"note: --fit {a.fit} does not match the roles given in the list")
    if a.crop == "imagenet" and any(p.box for p in photos):
        ap.error("--crop imagenet does not use the crop boxes of the list")

    device = pick_device(a.device)
    path = Path(a.stats) if a.stats else stats_file(a.model, a.random_init)
    if not path.exists():
        raise SystemExit(f"no channel statistics {path}; make them with compute_stats.py")
    stats = features.Stats.load(path)
    model = models.load(a.model, a.checkpoint, a.code, device, a.random_init)
    if stats.info.get("weights") != model.fingerprint:
        raise SystemExit(f"{path} belongs to other weights ({stats.info.get('weights')}, this network: {model.fingerprint}); "
                         "run compute_stats.py for this checkpoint and pass the result with --stats")
    print(f"{a.model}: {model.parameters / 1e6:.2f} M parameters; readout {name}: {readout.about}")

    maps = []
    for k, p in enumerate(photos):
        maps.append(features.dense_features(model, p, readout, stats, device, a.batch))
        print(f"  {k + 1}/{len(photos)} {p.name}{'' if k < a.fit else '  (held out)'}", flush=True)
    colour_maps = [m["colour"] for m in maps]
    if readout.method == "graph":
        mask, rgb, info = graph.pictures(colour_maps, a.fit)
    else:
        mask, rgb, info = pca.pictures([m["mask"] for m in maps] if readout.mask else None, colour_maps, a.fit, steps, readout.signs)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p, m, c in zip(photos, mask, rgb):
        Image.fromarray(c).save(out / f"{p.name}_map.png")
        if readout.mask:
            Image.fromarray(m.astype("uint8") * 255).save(out / f"{p.name}_mask.png")
    contact_sheet(photos, mask if readout.mask else None, rgb, a.fit).save(out / "contact_sheet.png")
    info["object_share"] = {p.name: round(v, 4) for p, v in zip(photos, info["object_share"])}
    summary = dict(model=a.model, random_init=a.random_init, weights=model.fingerprint, readout=name, steps=steps,
                   mask_routes=readout.mask, colour_routes=readout.colour, input_scales=readout.scales, shape=shape,
                   crop=a.crop, fitted=[p.name for p in photos[:a.fit]], held_out=[p.name for p in photos[a.fit:]],
                   statistics=path.name, **info)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("written:", out)


if __name__ == "__main__":
    main()
