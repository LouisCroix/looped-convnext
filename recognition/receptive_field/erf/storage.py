"""Result files: one .npz per model (recognition) or per model and noise level (generators).

    meta                 JSON text: kind ("recognition" / "generator"), model, inputs, settings, one entry per map
    map/<key>            mean gradient map; (H, W) for recognition, (probes, H, W) for generators
    boot/<key>/<stat>    generators only: the bootstrap draws of a statistic
"""
import json
import os
from pathlib import Path

import numpy as np


def save(path, meta, maps, draws=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"meta": np.array(json.dumps(meta))}
    arrays.update({f"map/{k}": v for k, v in maps.items()})
    arrays.update({f"boot/{k}/{s}": v for k, d in (draws or {}).items() for s, v in d.items()})
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return path


def load(path):
    """-> meta, {key: map}, {key: {stat: draws}}"""
    z = np.load(path)
    meta, maps, draws = json.loads(str(z["meta"])), {}, {}
    for f in z.files:
        kind, _, rest = f.partition("/")
        if kind == "map":
            maps[rest] = z[f]
        elif kind == "boot":
            key, _, stat = rest.rpartition("/")
            draws.setdefault(key, {})[stat] = z[f]
    return meta, maps, draws
