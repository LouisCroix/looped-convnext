"""Write the samples shown in the paper's figures as PNG files.

    python tools/paper_samples.py --list
    python tools/paper_samples.py --figure samples_pair --out out/paper
    python tools/paper_samples.py --figure exit_loss --model HC-H-3x4-exit --pick 388:3 --passes 1 2 --out out/paper
    python tools/paper_samples.py --figure uncurated --out out/paper

paper_samples.json says which samples every figure shows and how they were drawn. The output is <out>/<figure>/ with one
256x256 PNG per sample, named <model>_w<guidance>[_<k>pass]_<class>_<index>.png, and one sheet per guidance scale (rows:
models and passes, columns: picks). The noise is that of the GPU type the paper's samples were made on, also if this
program runs on another device (looped_gen/noise.py), so the images are the same up to rounding.

Speed: by default the network runs on whole batches where a batch has at most 32 samples; this is closest to the stored
images. The uncurated samples come from batches of 250, and the network then runs on the shown samples only.
--whole_batch and --no-whole_batch override this.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sample import CKPT_DIR, VAE_ID, decode, load_model, load_vae, replay  # noqa: E402

PICKS = ROOT / "paper_samples.json"


def read_figures(path=PICKS):
    return json.loads(Path(path).read_text())["figures"]


def parse_pick(text):
    try:
        c, index = (int(v) for v in text.split(":"))
    except ValueError:
        raise ValueError(f"a pick is written class:index, for example 207:20, not '{text}'") from None
    if not 0 <= c < 1000 or index < 0:
        raise ValueError(f"no such pick: {text}")
    return c, index


def locate(figure, c, index):
    """Where a pick was drawn: (batch number, row in the batch, class ids of the whole batch)."""
    batch = figure["batch"]
    if figure["source"] == "class batches":
        if index >= batch:
            raise ValueError(f"pick {c}:{index}: a class has only {batch} samples here")
        return c, index, np.full(batch, c)
    b, row = divmod(c + 1000 * index, batch)  # sample i of the 50K set has class i % 1000
    return b, row, np.arange(b * batch, (b + 1) * batch) % 1000


def figure_jobs(figure, models=None, picks=None, passes=None):
    """The network runs behind a figure: one dictionary per (panel, model, passes, batch)."""
    jobs = {}
    for p, panel in enumerate(figure["panels"]):
        for model in panel["models"]:
            for k in panel.get("passes", [None]):
                for pick in panel["picks"]:
                    if (models and model not in models) or (picks and pick not in picks) or (passes and k not in passes):
                        continue
                    batch_index, row, labels = locate(figure, *parse_pick(pick))
                    gpu = panel.get("gpu", {}).get(model) or figure["gpu"]
                    job = jobs.setdefault((p, model, k, batch_index), dict(
                        panel=p, model=model, passes=k, guidance=panel["guidance"], batch_index=batch_index, labels=labels,
                        gpu=gpu, seed=figure["seed"], steps=figure["steps"], rows=[], picks=[]))
                    job["rows"].append(row)
                    job["picks"].append(pick)
    return list(jobs.values())


def file_name(job, pick):
    k = f"_{job['passes']}pass" if job["passes"] else ""
    return f"{job['model']}_w{job['guidance']}{k}_{pick.replace(':', '_')}.png"


def main():
    from PIL import Image
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="print the figures and their picks and exit")
    p.add_argument("--figure", nargs="+", help="names of --list, or all")
    p.add_argument("--out", default="out/paper_samples")
    p.add_argument("--model", nargs="+", help="only these models of the figure")
    p.add_argument("--pick", nargs="+", metavar="CLASS:INDEX", help="only these picks of the figure")
    p.add_argument("--passes", type=int, nargs="+", help="only these numbers of passes (exit-loss figures)")
    p.add_argument("--whole_batch", action=argparse.BooleanOptionalAction, default=None,
                   help="run the network on whole batches (default: if a batch has at most 32 samples)")
    p.add_argument("--ckpt_dir", default=CKPT_DIR)
    p.add_argument("--vae", default=VAE_ID, help="Hugging Face id or local folder of the VAE")
    p.add_argument("--device", default=None)
    a = p.parse_args()
    figures = read_figures()
    if a.list:
        for name, fig in figures.items():
            print(f"{name}: {fig['figure']} ({fig['label']})")
            for panel in fig["panels"]:
                k = f", passes {' '.join(map(str, panel['passes']))}" if "passes" in panel else ""
                print(f"    guidance {panel['guidance']}{k}: {', '.join(panel['models'])}\n        {' '.join(panel['picks'])}")
        return
    if not a.figure:
        p.error("give --figure (see --list)")
    names = list(figures) if a.figure == ["all"] else a.figure
    if set(names) - set(figures):
        p.error(f"unknown figure {sorted(set(names) - set(figures))}; figures: {', '.join(figures)}")
    todo = [(name, figure_jobs(figures[name], a.model, a.pick, a.passes)) for name in names]
    if not any(jobs for _, jobs in todo):
        p.error("no sample of the figure matches --model, --pick and --passes")
    vae, model, loaded = load_vae(a.vae, a.device), None, None
    for name, jobs in todo:
        out = Path(a.out) / name
        out.mkdir(parents=True, exist_ok=True)
        sheets = {}
        for job in jobs:
            if loaded != job["model"]:
                model = None
                model, loaded = load_model(job["model"], a.device, a.ckpt_dir), job["model"]
            whole = len(job["labels"]) <= 32 if a.whole_batch is None else a.whole_batch
            z = replay(model, job["labels"], job["rows"], seed=job["seed"], batch_index=job["batch_index"], gpu=job["gpu"],
                       cfg=job["guidance"], steps=job["steps"], loops=job["passes"], whole_batch=whole)
            for pick, img in zip(job["picks"], decode(vae, z)):
                Image.fromarray(img).save(out / file_name(job, pick))
                sheets.setdefault(job["panel"], {}).setdefault((job["model"], job["passes"]), {})[pick] = img
            print(f"{name}: {job['model']} guidance {job['guidance']} "
                  f"{job['passes'] or model.loops} passes: {' '.join(job['picks'])}", flush=True)
        for panel, rows in sheets.items():
            order = [q for q in figures[name]["panels"][panel]["picks"] if any(q in r for r in rows.values())]
            sheet = np.concatenate([np.concatenate([r[q] for q in order], 1) for r in rows.values()])
            Image.fromarray(sheet).save(out / f"sheet_w{figures[name]['panels'][panel]['guidance']}.png")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
