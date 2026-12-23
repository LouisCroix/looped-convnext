"""Mean and standard deviation of every feature channel over a folder of training images -> one .npz file for run_pca.py.

    python compute_stats.py --model convnext --code MODEL_CODE --checkpoint teacher.pth \\
        --images IMAGENET/train --list data/imagenet_train_256.txt --out stats/convnext_dino.npz

No labels are used. The statistics belong to one set of weights: the file stores a hash of them, and run_pca.py refuses a
file that was made for another checkpoint. The files in stats/ were made with the command above."""
import argparse
import hashlib
import random
import time
from pathlib import Path

from densepca import features, images, models
from densepca.readouts import READOUTS
from run_pca import pick_device


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder with training images (searched recursively without --list)")
    ap.add_argument("--list", help="text file with paths relative to --images, one per line")
    ap.add_argument("--n", type=int, default=256, help="without --list: number of images drawn at random (default 256)")
    ap.add_argument("--seed", type=int, default=0, help="seed of that draw")
    ap.add_argument("--model", choices=sorted(READOUTS), default="convnext")
    ap.add_argument("--readouts", help="comma list of the readouts to serve (default: all of the model)")
    ap.add_argument("--height", type=int, default=224, help="base input height (default 224); must match --shape of run_pca.py")
    ap.add_argument("--code", help=f"DINO code directory (default: ${models.CODE_ENV} or repository dino/)")
    ap.add_argument("--checkpoint", "--ckpt", help="DINO checkpoint (or environment variable "
                    + " / ".join(models.CHECKPOINT_ENV.values()) + ")")
    ap.add_argument("--random-init", type=int, metavar="SEED", help="untrained weights from this seed")
    ap.add_argument("--out", required=True, help="output .npz file")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args(argv)
    names = a.readouts.split(",") if a.readouts else list(READOUTS[a.model])
    if set(names) - set(READOUTS[a.model]):
        ap.error(f"--readouts for {a.model}: {', '.join(READOUTS[a.model])}")
    if a.list:
        rel = [s.strip() for s in Path(a.list).read_text().splitlines() if s.strip() and not s.startswith("#")]
        paths = [Path(a.images) / r for r in rel]
    else:
        paths = images.find_images(a.images)
        if len(paths) > a.n:
            paths = sorted(random.Random(a.seed).sample(paths, a.n))
        rel = [p.relative_to(a.images).as_posix() for p in paths]
    if not paths:
        raise SystemExit(f"no images in {a.images}")
    model = models.load(a.model, a.checkpoint, a.code, pick_device(a.device), a.random_init)
    jobs = {}
    for n in names:
        r = READOUTS[a.model][n]
        for s in r.scales:
            jobs.setdefault((r.statistics, int(s * a.height)), dict()).update(dict.fromkeys(r.routes))
    st = features.Stats(dict(model=a.model, weights=model.fingerprint, random_init=a.random_init, images=len(paths),
                             image_list=hashlib.sha256("\n".join(rel).encode()).hexdigest()[:16], readouts=names))
    for (kind, size), routes in jobs.items():
        t = time.time()
        for r, v in features.channel_stats(model, paths, list(routes), size, kind, a.batch, a.device).items():
            st.data[st.key(kind, r, size)] = v
        print(f"{kind} windows, input {size}: {len(routes)} tap(s), {time.time() - t:.0f} s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    st.save(a.out)
    print("written:", a.out)


if __name__ == "__main__":
    main()
