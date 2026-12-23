"""CPU tests on tiny stand-in networks and synthetic data with known answers. No checkpoint, no GPU, about ten seconds.

    python tests/test_cpu.py

1  geometry: a network whose features are pixel coordinates must return, in cell (i, j), the position (i step, j step),
   for the photo and for its mirror image, at all strides
2  routes: a network that counts its passes returns exactly the numbers named by the route
3  shifted windows: with a random-weight looped ConvNet, every cell equals a separate run on the shifted photo
4  mask and colours: planted object, planted parts, planted offsets per image, two images outside the fit
5  signs: the result does not depend on the sign or the scale of the features' basis vectors
6  the ViT adapter, the bilinear cells and the whole chain from picture files to statistics and maps
7  only the first `fit` images determine the result
8  known values: crops, colour normalisation, token order, stage order, channel statistics, standardised and averaged maps
9  the table of readouts names the passes that the README describes
10 the readouts without a mask: real surroundings of the crop, sign rule, one PCA of the whole picture
11 the graph readout: eigenvectors against a full decomposition, planted object and parts
12 the lists in data/: roles, crop boxes, licences, addresses; CREDITS.md belongs to the list
13 the download tool, on local files only: checks, repeats, broken files, entries without a source
14 the command line with a stand-in network: named sets, --root, --ckpt, outputs with and without a mask"""
import contextlib
import hashlib
import http.client
import io
import json
import re
import sys
import tempfile
import urllib.error
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "tools")]
import compute_stats  # noqa: E402
import fetch_images  # noqa: E402
import run_pca  # noqa: E402
from densepca import features, graph, images, models, pca  # noqa: E402
from densepca.readouts import READOUTS, Readout  # noqa: E402


class Coordinates:
    """Stand-in network: averages over its cells and, in one extra channel per stage, the number of passes run there."""
    strides, passes = (4, 8, 16, 32), (6, 6, 6, 6)

    def enter(self, x):
        return torch.cat([F.avg_pool2d(x, 4), torch.zeros(len(x), 4, x.shape[2] // 4, x.shape[3] // 4)], 1)

    def one_pass(self, stage, h):
        h = h.clone()
        h[:, 3 + stage - 1] += 1
        return h

    def leave(self, stage, h):
        return F.avg_pool2d(h, 2)

    def to_map(self, stage, h):
        return h


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv, self.mix = nn.Conv2d(c, c, 7, padding=3, groups=c), nn.Conv2d(c, c, 1)

    def forward(self, x):
        return x + self.mix(F.gelu(self.conv(x)))


class Stage(nn.Module):
    def __init__(self, c, n):
        super().__init__()
        self.stage = nn.Sequential(*[Block(c) for _ in range(n)])


def tiny_convnet(widths=(4, 6, 40, 8)):
    net, f = nn.Module(), []
    net.stem = nn.Conv2d(3, widths[0], 4, 4)
    for k, w in enumerate(widths):
        f.append(Stage(w, 1))
        if k < 3:
            f.append(nn.Conv2d(w, widths[k + 1], 2, 2))
    net.features = nn.ModuleList(f)
    return models.LoopedConvNeXt(net.eval())


class TinyViT(nn.Module):
    def __init__(self, c=12, g=14, registers=4):
        super().__init__()
        from densepca.compat import PatchEmbed
        self.patch_embed, self.num_registers = PatchEmbed(16 * g, 16, 3, c), registers
        self.pos_embed = nn.Parameter(torch.randn(1, g * g, c) * .1)
        self.cls_token, self.reg_token = nn.Parameter(torch.randn(1, 1, c)), nn.Parameter(torch.randn(1, registers, c))
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(c, 2, 24, 0., batch_first=True) for _ in range(2)])


def ramp(H, W):
    y, x = torch.meshgrid(torch.arange(H) + .5, torch.arange(W) + .5, indexing="ij")
    return torch.stack([y, x, torch.zeros(H, W)])


def test_geometry():
    H, W, step, routes = 64, 96, 2, [(1, 2), (1, 2, 3), (6, 6, 4, 1)]
    for mirror in (False, True):
        out = features.shifted_maps(Coordinates(), ramp(H, W), routes, step, mirror, batch=7, device="cpu")
        for r, m in out.items():
            assert m.shape == (7, H // step, W // step), m.shape
            s = Coordinates.strides[len(r) - 1]
            k = s // 2 // step + 1                                       # cells whose window does not touch the reflected border
            i, j = torch.meshgrid(torch.arange(H // step), torch.arange(W // step), indexing="ij")
            inner = (slice(k, H // step - k), slice(k, W // step - k))
            assert (m[0] - step * i)[inner].abs().max() == 0, (r, mirror, "rows")
            assert (m[1] - step * j)[inner].abs().max() == 0, (r, mirror, "columns")
    for bad in ((4, 4), (8, 8)):
        try:
            features.shifts(*bad)
        except ValueError:
            continue
        raise AssertionError(f"stride {bad[0]} at step {bad[1]} must be refused")


def test_routes():
    routes = [(6, 6, 4, 1), (6, 6, 6, 3), (6, 6, 6), (6, 6, 6, 6), (6, 6)]
    out = models.read(Coordinates(), torch.zeros(1, 3, 64, 64), routes)
    assert set(out) == set(routes)
    for r, m in out.items():
        assert m.shape[-1] == 64 // Coordinates.strides[len(r) - 1]
        assert m[0, 3:, 0, 0].tolist() == list(r) + [0] * (4 - len(r)), r


def test_shifted_windows():
    torch.manual_seed(0)
    net, x, step, r = tiny_convnet(), torch.randn(3, 64, 96), 2, (2, 1, 3, 2)
    m = features.shifted_maps(net, x, [r], step, device="cpu")[r]
    padded = F.pad(x[None], (16,) * 4, mode="reflect")[0]
    for i, j in ((0, 0), (5, 11), (16, 7), (31, 47), (20, 32)):
        (a, ci), (b, cj) = ((step * (v % 16) - 16, v // 16) for v in (i, j))
        one = padded[:, 16 + a:16 + a + 64, 16 + b:16 + b + 96]
        ref = models.read(net, one[None], [r])[r][0, :, ci, cj]
        assert torch.allclose(m[:, i, j].float(), ref, rtol=2e-3, atol=1e-4), (i, j)
    centre = models.read(net, x[None], [r])[r][0]                      # shift 0 is the plain run
    assert torch.allclose(m[:, 8::16, 8::16].float(), centre, rtol=2e-3, atol=1e-4)


def planted(n=8, h=28, w=36, c=32, seed=0):
    """object = box away from the border, three vertical bands as parts; every image has its own offset on the object"""
    g = torch.Generator().manual_seed(seed)
    B = torch.linalg.qr(torch.randn(c, c, generator=g))[0]
    maps, masks, parts = [], [], []
    for _ in range(n):
        y, x = int(torch.randint(4, 8, (1,), generator=g)), int(torch.randint(4, 9, (1,), generator=g))
        m, p = torch.zeros(h, w, dtype=torch.bool), torch.full((h, w), -1)
        m[y:y + 15, x:x + 21] = True
        for q in range(3):
            p[y:y + 15, x + 7 * q:x + 7 * (q + 1)] = q
        z = .02 * torch.randn(c, h, w, generator=g)
        z += torch.where(m, 5., -5.) * B[0][:, None, None]             # object against background
        for q in range(3):
            z += (p == q) * B[1 + q][:, None, None]                    # part codes
        z += m * (2 * B[4 + int(torch.randint(0, 6, (1,), generator=g))])[:, None, None]     # offset of this image
        maps.append(z), masks.append(m), parts.append(p)
    return maps, torch.stack(masks), torch.stack(parts)


def test_pca():
    maps, truth, parts = planted()
    mask, rgb, info = pca.pictures(maps, maps, 6, ("axis", "centre", "unit"))
    assert (mask == truth.numpy()).all(), "the mask must equal the planted object, in held-out images too"
    assert (rgb[~mask] == 0).all()
    mean = np.array([[rgb[k][(parts[k] == q).numpy()].mean(0) for q in range(3)] for k in range(8)])       # (8, 3, 3)
    same = np.abs(mean - mean[0]).max()
    diff = min(np.abs(mean[:, a] - mean[:, b]).max(-1).min() for a in range(3) for b in range(a))
    assert same < 12 and diff > 100, (same, diff)
    # without per-image centring the planted offsets of the images show up as different colours for one part
    _, plain, _ = pca.pictures(maps, maps, 6, ())
    worst = max(np.ptp([plain[k][(parts[k] == q).numpy()].mean(0) for k in range(8)], axis=0).max() for q in range(3))
    assert worst > 60, worst
    # the three steps, one by one
    fit, t = 6, truth
    a = F.normalize(torch.cat([m[:, k] for m, k in zip(maps[:fit], t)], 1).mean(1)
                    - torch.cat([m[:, ~k] for m, k in zip(maps[:fit], t)], 1).mean(1), dim=0)
    Z = pca.normalise(maps, t, fit, ("axis",))
    assert max(float(torch.einsum("chw,c->hw", z, a).abs().max()) for z in Z) < 1e-5
    Z = pca.normalise(maps, t, fit, ("centre",))
    assert max(float(z[:, k].mean(1).abs().max()) for z, k in zip(Z, t)) < 1e-5
    Z = pca.normalise(maps, t, fit)
    assert max(float((z.norm(dim=0) - 1).abs().max()) for z in Z) < 1e-5


def test_signs():
    maps, truth, _ = planted(seed=3)
    m0, c0, _ = pca.pictures(maps, maps, 6, ("axis", "centre", "unit"))
    m1, _, _ = pca.pictures([-m for m in maps], maps, 6, ())
    assert (m0 == m1).all(), "the object side must not depend on the sign of the first component"
    X = torch.cat([m.flatten(1).T for m in maps])
    mu, V, share = pca.principal_axes(X, 3)
    U, S, _ = torch.linalg.svd((X - mu).T.double(), full_matrices=False)
    assert torch.allclose((V.double() * U[:, :3]).sum(0).abs(), torch.ones(3, dtype=torch.float64), atol=1e-4)
    assert torch.allclose(share.double(), (S ** 2 / (S ** 2).sum())[:3], atol=1e-5)
    assert all(V[V[:, k].abs().argmax(), k] > 0 for k in range(3))


def test_files_to_maps():
    torch.manual_seed(1)
    vit = models.LoopedViT(TinyViT().eval().requires_grad_(False))
    v = features.at_cells(ramp(14, 14)[None, :2], (28, 36))[0]          # token centres (i + .5) -> cells i / 28 * 14
    i, j = torch.arange(28) * .5, torch.arange(36) * 14 / 36
    assert torch.allclose(v[0, 1:-1, 5], i[1:-1], atol=1e-5) and torch.allclose(v[1, 5, 2:-1], j[2:-1], atol=1e-5)
    with tempfile.TemporaryDirectory() as d:
        d, g = Path(d), np.random.default_rng(0)
        for k in range(3):
            a = np.full((150 + 10 * k, 220, 3), 60, np.uint8)
            a[40:110, 60:160] = g.integers(120, 255, (70, 100, 3))
            Image.fromarray(a).save(d / f"p{k}.png")
        (d / "list.txt").write_text("p2.png\t-10,0,180,140\np0.png\n")
        lst = images.read_list(d / "list.txt")
        assert [p.name for p in lst] == ["p2", "p0"] and lst[0]._window().size == (180, 140) and lst[1]._window().size == (192, 149)
        photos, paths = images.read_list(d), images.find_images(d)
        assert [p.name for p in photos] == ["p0", "p1", "p2"] and len(paths) == 3
        two = READOUTS["convnext"]
        small = Readout(((1, 1, 1, 1),), ((1, 1, 2, 1),), scales=(1,))
        cat = Readout(((1, 1), (1, 1, 1)), ((1, 1), (1, 1, 1)), steps=(), scales=(1,), drop={3: (28,)})
        assert two["two-readouts"].routes == ((6, 6, 4, 1), (6, 6, 6, 3))
        token = Readout(((2,),), ((2,),), sampling="bilinear", scales=(1, 1.5))
        for net, ro, c in ((tiny_convnet(), small, 8), (tiny_convnet(), cat, 6 + 39), (vit, token, 12)):
            st = features.Stats(dict(weights="none"))
            for s in ro.scales:
                for r, v in features.channel_stats(net, paths, list(ro.routes), int(224 * s), device="cpu").items():
                    st.data[st.key("centre", r, int(224 * s))] = v
            st.save(d / "s.npz")
            st = features.Stats.load(d / "s.npz")
            fe = [features.dense_features(net, p, ro, st, "cpu") for p in photos]
            assert all(f["mask"].shape == (c, 112, 144) and torch.isfinite(f["colour"]).all() for f in fe)
            mask, rgb, _ = pca.pictures([f["mask"] for f in fe], [f["colour"] for f in fe], 2, ro.steps)
            assert mask.shape == (3, 112, 144) and rgb.shape == (3, 112, 144, 3) and rgb.dtype == np.uint8


def test_fit_only():
    maps, _, _ = planted(seed=5)
    g = torch.Generator().manual_seed(9)
    other = maps[:6] + [3 * torch.randn(m.shape, generator=g) + 2 for m in maps[6:]]
    a, b = (pca.pictures(m, m, 6, ("axis", "centre", "unit")) for m in (maps, other))
    assert (a[0][:6] == b[0][:6]).all() and (a[1][:6] == b[1][:6]).all(), "held-out images must not change the fit"


def test_known_values():
    g = np.random.default_rng(1)
    a = g.integers(0, 256, (256, 300, 3), np.uint8)
    im = Image.fromarray(a)
    red = images.to_tensor(Image.new("RGB", (4, 4), (255, 0, 0)), (4, 4))[:, 0, 0]
    assert torch.allclose(red, torch.tensor([(1 - .485) / .229, -.456 / .224, -.406 / .225]))
    assert (np.asarray(images.short_side_crop(im, 224)) == a[16:240, 38:262]).all()          # short side is 256 already
    c = np.asarray(images.cut(im, (-10, 5, 100, 80)))
    assert (c[:, 10:] == a[5:85, :90]).all() and (c[:, :10] == np.median(a[5:85, :8].reshape(-1, 3), 0).round()).all()

    vit = models.LoopedViT(TinyViT().eval())
    h = torch.arange(1 + 196 + 4.)[None, :, None].expand(1, -1, 12)                           # class token, 14 x 14, registers
    assert (vit.to_map(1, h)[0, 0] == torch.arange(1, 197.).reshape(14, 14)).all()
    net, x = tiny_convnet(), torch.randn(1, 3, 64, 64)
    f, h = net.net.features, net.net.stem(x)
    for k, n in ((0, 2), (2, 1), (4, 3)):
        for _ in range(n):
            h = f[k].stage(h)
        h = f[k + 1](h)
    assert torch.equal(models.read(net, x, [(2, 1, 3, 1)])[2, 1, 3, 1], f[6].stage(h))

    # statistics: the stand-in network returns 8-px averages of the picture, so mean and sd can be computed directly
    with tempfile.TemporaryDirectory() as d:
        small = [im, Image.fromarray(a[:, ::-1] // 2)]
        for k, p in enumerate(small):
            p.save(f"{d}/{k}.png")
        x = [images.to_tensor(p, (256, 300))[None] for p in small]
        for kind, offs in (("centre", [0]), ("shifted", range(-8, 8, 2))):
            v = torch.cat([F.avg_pool2d(p[..., 16 + i:240 + i, 38 + j:262 + j], 8) for p in x for i in offs for j in offs]).double()
            mu, sd = features.channel_stats(Coordinates(), sorted(Path(d).iterdir()), [(1, 1)], 224, kind, 5, "cpu")[1, 1]
            assert torch.allclose(mu[:3].double(), v.mean((0, 2, 3)), atol=1e-5), kind
            assert torch.allclose(sd[:3].double(), v.transpose(0, 1).flatten(1).std(1, unbiased=False), atol=1e-5), kind

    # maps: features = pixel coordinates, statistics mean 3 and sd 2 -> cell (i, j) must hold (position - 3) / 2
    class Ramp:
        shape = (64, 96)

        def scaled(self, hw):
            return ramp(*hw) * 64 / hw[0]                                                     # in pixels of the base size

        def working_copy(self, largest):
            return Image.new("RGB", (8, 8), (90, 90, 90))
    st = features.Stats()
    for r in ((1, 1), (1, 1, 1), (1,)):
        for s in (64, 128):
            st.data[st.key("centre", r, s)] = (torch.full((7,), 3.), torch.full((7,), 2.))
    both = Readout(((1, 1), (1, 1, 1)), ((1, 1, 1),))
    out = features.dense_features(Coordinates(), Ramp(), both, st, "cpu")
    i, j = torch.meshgrid(torch.arange(32) * 2., torch.arange(48) * 2., indexing="ij")
    want, inner = torch.stack([(i - 3) / 2, (j - 3) / 2]), (slice(None), slice(9, -9), slice(9, -9))
    assert torch.allclose(out["colour"][:2][inner], want[inner], atol=.02)
    assert torch.allclose(out["mask"][7:9][inner] * 7 ** .5, want[inner], atol=.05)           # blocks divided by sqrt(channels)

    class Tokens:                                                                             # one stage, stride 16
        strides, passes = (16,), (1,)
        enter = staticmethod(lambda x: F.avg_pool2d(x, 16))
        one_pass = to_map = staticmethod(lambda stage, h: h)
    real = features.to_tensor
    features.to_tensor = lambda im, hw: ramp(*hw) * torch.tensor([64 / hw[0], 96 / hw[1], 1])[:, None, None]
    try:
        for s in (64, 128):
            st.data[st.key("centre", (1,), s)] = (torch.full((3,), 3.), torch.full((3,), 2.))
        out = features.dense_features(Tokens(), Ramp(), Readout(((1,),), ((1,),), sampling="bilinear"), st, "cpu")
    finally:
        features.to_tensor = real
    assert torch.allclose(out["mask"][:2][inner], want[inner], atol=1e-4)


def test_readouts():
    t = {(m, n): (r.mask, r.colour, r.steps, r.scales) for m, d in READOUTS.items() for n, r in d.items()}
    c = READOUTS["convnext"]
    assert {n for n, r in c.items() if r.drop == {3: (28,)}} == {"stage3", "stages-2-3-4", "spectral-graph", "plain-stage3", "plain-stage4"}
    assert all(r.mirror and r.cell == 2 and not r.surround and r.signs == "largest" for n, r in c.items() if "plain" not in n)
    assert [n for n, r in c.items() if r.method == "graph"] == ["spectral-graph"]
    assert [(c[n].mirror, c[n].cell, c[n].surround, c[n].signs) for n in ("plain-stage3", "plain-stage4")] == [
        (False, 2, True, "skew"), (False, 4, True, "skew")]
    assert {n: r.statistics for n, r in c.items()} == {n: "centre" if n in ("two-readouts", "no-early-exit", "last-pass") else "shifted"
                                                        for n in c} and READOUTS["vit"]["pass5"].statistics == "centre"
    three, last = ("axis", "centre", "unit"), ((6, 6), (6, 6, 6), (6, 6, 6, 6))
    assert t == {
        ("convnext", "two-readouts"): (((6, 6, 4, 1),), ((6, 6, 6, 3),), three, (1, 2)),
        ("convnext", "no-early-exit"): (((6, 6, 6, 1),), ((6, 6, 6, 3),), three, (1, 2)),
        ("convnext", "last-pass"): (last[2:], last[2:], three, (1, 2)),
        ("convnext", "stage3"): (last[1:2], last[1:2], ("centre",), (1, 2)),
        ("convnext", "stages-2-3-4"): (last, last, (), (1, 2)),
        ("convnext", "spectral-graph"): (last, last, (), (1, 2)),
        ("convnext", "plain-stage3"): ((), last[1:2], (), (1,)),
        ("convnext", "plain-stage4"): ((), last[2:], (), (1,)),
        ("vit", "pass5"): (((5,),), ((5,),), three, (1, 1.5, 2, 2.5, 3))}


def test_plain():
    # framed input: every cell holds its exact position, also at the border of the crop
    p, routes = 16, [(1, 1, 1, 1), (1, 1, 1)]
    out = features.shifted_maps(Coordinates(), ramp(64 + 2 * p, 96 + 2 * p) - p, routes, 4, device="cpu", framed=True)
    for r in routes:
        i, j = torch.meshgrid(torch.arange(16) * 4., torch.arange(24) * 4., indexing="ij")
        assert torch.equal(out[r][0].float(), i) and torch.equal(out[r][1].float(), j), r

    class Framed:                                                      # a readout without mirror image: one view, no average
        shape, crop = (64, 96), "imagenet"

        def scaled(self, hw, margin=0):
            return ramp(hw[0] + 2 * margin, hw[1] + 2 * margin) - margin
    st, r = features.Stats(), Readout(colour=((1, 1, 1, 1),), mask=(), scales=(1,), mirror=False, cell=4, surround=True)
    st.data[st.key("centre", (1, 1, 1, 1), 64)] = (torch.full((7,), 3.), torch.full((7,), 2.))
    both = features.dense_features(Coordinates(), Framed(), r, st, "cpu")
    assert both["mask"] is None and torch.equal(both["colour"][0], (i - 3) / 2) and torch.equal(both["colour"][1], (j - 3) / 2)
    a = np.random.default_rng(2).integers(0, 256, (300, 256, 3), np.uint8)
    im = Image.fromarray(a)
    assert (np.asarray(images.short_side_crop(im, 224, 16)) == a[22:278]).all()                # short side is 256 already
    assert (np.asarray(images.short_side_crop(im, 224, 16))[16:-16, 16:-16] == np.asarray(images.short_side_crop(im, 224))).all()
    maps, _, _ = planted(seed=1)
    mask, rgb, info = pca.pictures(None, maps, 6, (), "skew")
    assert mask.all() and info["mask"] is None and rgb.shape == (8, 28, 36, 3)
    X = torch.cat([m.flatten(1).T for m in maps[:6]])
    mu, V, _ = pca.principal_axes(X, 3, "skew")
    s = (X - mu) @ V
    assert ((s.double() ** 3).sum(0) > 0).all()
    lo, hi = torch.quantile(s, .01, 0), torch.quantile(s, .99, 0)
    want = (((maps[7].flatten(1).T - mu) @ V - lo) / (hi - lo)).clamp(0, 1).reshape(28, 36, 3) * 255
    assert np.abs(rgb[7] - want.numpy()).max() < .51


def test_graph():
    g = torch.Generator().manual_seed(0)
    X = F.normalize(torch.randn(240, 6, generator=g) + 2 * torch.eye(6)[torch.arange(240) % 3], dim=1)
    G = graph.Graph(X, torch.arange(240) // 40, 3)
    j, w = G.nearest(X, True)
    assert j.shape == (240, 20) and (j != torch.arange(240)[:, None]).all()
    assert (torch.stack([(j // 40 == k).sum(1) for k in range(6)], 1) == torch.tensor([4, 4, 3, 3, 3, 3])).all()
    W = torch.zeros(240, 240, dtype=torch.float64).scatter_(1, j, w)
    W = (W + W.T) / 2 + graph.FLOOR
    d = W.sum(1)
    ev, U = torch.linalg.eigh(W / (d[:, None] * d[None]).sqrt())
    assert torch.allclose(G.value, 1 - ev.flip(0)[1:4], atol=1e-9)
    assert torch.allclose(d[:, None] * G.x * (1 - G.value), W @ G.x, atol=1e-7)           # W x = (1 - lambda) D x
    slope = (G.extend(X) * G.x).sum(0) / (G.x ** 2).sum(0)                                     # on the nodes: about the same values
    assert ((slope - 1).abs() < .1).all(), slope
    for seed in range(3):                                                                  # sign: the largest entry is positive
        x = graph.Graph(F.normalize(X + .3 * seed * torch.randn(X.shape, generator=g), dim=1), torch.arange(240) // 40, 3).x
        assert (x.gather(0, x.abs().argmax(0, keepdim=True)) > 0).all()
    pos = torch.stack(torch.meshgrid(torch.arange(28.), torch.arange(42.), indexing="ij"))[None]   # nodes sit at (k + .5) 3.5
    coarse, want = graph.to_nodes(pos)[0], [(torch.arange(n) + .5) * 3.5 for n in (8, 12)]
    assert coarse.shape == (2, 8, 12) and torch.allclose(coarse[0, 1:-1, 5], want[0][1:-1], atol=.01)
    assert torch.allclose(coarse[1, 4, 1:-1], want[1][1:-1], atol=.01)
    maps, truth, parts = planted()
    big = [F.interpolate(m[None], scale_factor=3)[0] for m in maps]
    other = big[:6] + [3 * torch.randn(m.shape, generator=g) + 2 for m in big[6:]]
    a, b = graph.pictures(big, 6), graph.pictures(other, 6)
    assert (a[0][:6] == b[0][:6]).all() and (a[1][:6] == b[1][:6]).all(), "held-out images must not change the fit"

    class First:                                                       # solutions = first channels: cut at the mean, nodes of the 2nd graph
        seen = []

        def __init__(self, nodes, image, k):
            First.seen.append(len(nodes))
            self.x, self.value, self.extend = nodes[:, :k].double(), torch.zeros(k), lambda cells: cells[:, :k].double()
    real, graph.Graph = graph.Graph, First
    try:
        m = torch.randn(4, 5, 35, 35, generator=g).cumsum(2).cumsum(3)
        m[:, 0, :10] += 60
        mask, _, _ = graph.pictures(list(m), 3)
    finally:
        graph.Graph = real
    mu = m[:3].transpose(0, 1).flatten(1).mean(1)[:, None, None]
    cut = F.normalize(graph.to_nodes(m[:3]) - mu, dim=1)[:, 0].mean()
    above = (F.normalize(m - mu, dim=1)[:, 0] > cut).numpy()
    assert (mask == above).all() or (mask == ~above).all()
    assert abs(float(cut)) > .02 and First.seen == [300, int((graph.to_nodes(torch.from_numpy(mask[:3])[:, None]) > .5).sum())]
    mask, rgb, _ = graph.pictures([F.interpolate(m[None], scale_factor=3)[0] for m in maps], 6)
    truth, parts = (t.repeat_interleave(3, 1).repeat_interleave(3, 2).numpy() for t in (truth, parts))
    assert ((mask & truth).sum((1, 2)) / (mask | truth).sum((1, 2))).min() > .95 and (rgb[~mask] == 0).all()
    mean = np.array([[rgb[k][(parts[k] == q) & mask[k]].mean(0) for q in range(3)] for k in range(8)])
    between = min(np.abs(mean[:, a].mean(0) - mean[:, b].mean(0)).max() for a in range(3) for b in range(a))
    assert between > 60, between


def lists(name):
    return json.loads((HERE / "data" / name).read_text(encoding="utf-8"))["sets"]


KNOWN = ["f7f71f6d60cbbf51", "50a8cb944aea241a", "b0482eca6cc69414"]


def test_data_files():
    roles = ["fitted"] * 6 + ["held out"] * 2
    inet = lists("imagenet_figure.json")
    assert list(inet) == ["golden_retriever", "robin", "airliner", "sports_car"]
    for name, rows in inet.items():
        assert [r["role"] for r in rows] == roles and [r["shown"] for r in rows] == [k in (0, 1, 7) for k in range(8)]
        assert all(re.fullmatch(r"n\d{8}/ILSVRC2012_val_\d{8}\.JPEG", r["path"]) for r in rows)
        assert len({r["path"].split("/")[0] for r in rows}) == 1
        assert [p.role for p in images.read_list(HERE / "data/imagenet_figure.json", (224, 224), "imagenet", "/x", name)] == roles
    paper = lists("paper_images.json")
    assert list(paper) == ["birds_and_airplanes", "elephants", "horses", "vehicles"]
    for letter, rows in zip("ABCD", paper.values()):
        assert [r["role"] for r in rows] == roles and [r["id"] for r in rows] == [f"{letter}0{k}" for k in range(1, 9)]
        assert [r["figure"] for r in rows] == ["main", "remaining images"] * 4
        for r in rows:
            x, y, w, h = r["box"]
            assert h == round(w * 7 / 9) and x < r["width"] and y < r["height"] and x + w > 0 and y + h > 0
            assert re.fullmatch(r"[0-9a-f]{32}", r["md5"]) and r["title"] and r["author"]
            assert re.fullmatch(r"https://(upload|thumb)\.wikimedia\.org/wikipedia/commons/[^?]+", r["url"])
            assert r["page"].startswith("https://commons.wikimedia.org/wiki/File:")
            assert re.fullmatch(r"CC BY(-SA)? [234]\.0( at)?|CC0|Public domain", r["licence"])
            assert r["licence_url"] or r["licence"] == "Public domain"
    every = [r for rows in [*paper.values()] for r in rows]
    assert len(every) == 32 == len({r["md5"] for r in every}) == len({r["url"] for r in every})
    assert (HERE / "CREDITS.md").read_text(encoding="utf-8") == fetch_images.credits(paper), "write CREDITS.md again"
    train = (HERE / "data/imagenet_train_256.txt").read_text().split()
    assert len(train) == len(set(train)) == 256
    # the lists belong to the paper's figures: a changed file name, crop box or MD5 sum must not go unnoticed
    known = [[r["path"] for rows in inet.values() for r in rows], [[r["id"], r["box"], r["md5"], r["url"]] for r in every], train]
    assert [hashlib.sha256(json.dumps(v).encode()).hexdigest()[:16] for v in known] == KNOWN


def test_fetch():
    data = {}
    for k in range(4):
        b = io.BytesIO()
        Image.new("RGB", (40 + k, 30), (60 * k, 0, 0)).save(b, "PNG")
        data[f"https://upload.wikimedia.org/{k}.png"] = b.getvalue()
    sets = {"one": [dict(id=f"X{k}", role="fitted" if k < 3 else "held out", box=[0, 0, 36, 28], width=40 + k, height=30, url=u,
                         md5=hashlib.md5(v).hexdigest(), file=f"X{k}.png", page="p") for k, (u, v) in enumerate(data.items())]}
    calls = []

    def opener(request, timeout):
        calls.append(request.full_url)
        assert request.get_header("User-agent") == fetch_images.AGENT
        return io.BytesIO(data[request.full_url])
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
        d, slept, real = Path(d), [], fetch_images.time
        fetch_images.time = type("Clock", (), {"sleep": slept.append})
        try:
            assert fetch_images.fetch(sets, d, opener, 7) == [] and len(calls) == 4 and slept == [7] * 3, "wait between two requests"
            assert fetch_images.fetch(sets, d, opener, 7) == [] and len(slept) == 3, "no request, no waiting"
        finally:
            fetch_images.time = real
        got = images.read_list(d / "one.json")
        assert [(p.name, p.box, p.role) for p in got] == [(e["id"], (0, 0, 36, 28), e["role"]) for e in sets["one"]]
        assert all(p._window().size == (36, 28) for p in got)
        assert fetch_images.fetch(sets, d, opener, 0) == [] and len(calls) == 4, "good files must not be fetched again"
        (d / "X1.png").write_bytes(b"broken")
        assert fetch_images.fetch(sets, d, opener, 0) == [] and len(calls) == 5
        # another encoding of the right size; another size; no source; not a Wikimedia address; server error
        e = [dict(x) for x in sets["one"]] + [dict(id="X9", role="held out"), dict(sets["one"][0], id="Y", file="Y.png", url="https://example.org/1.png")]
        e[0]["md5"], e[1]["width"] = "0" * 32, 99
        wrong = fetch_images.fetch({"one": e}, d, opener, 0)
        assert [w.split(":")[0] for w in wrong] == ["X0", "X1", "X9", "Y"] and not (d / "X1.png").exists() and "supply your own" in wrong[2]
        assert [r["id"] for r in json.loads((d / "one.json").read_text())] == ["X2", "X3"]
        assert [w.split(":")[0] for w in fetch_images.fetch({"one": e[:4]}, d, opener, 0, any_encoding=True)] == ["X1"]

        def busy(request, timeout):
            calls.append("busy")
            if calls.count("busy") == 1:
                raise urllib.error.HTTPError(request.full_url, 429, "slow down", {"Retry-After": "0"}, None)
            raise urllib.error.HTTPError(request.full_url, 404, "gone", {}, None)
        assert "404" in fetch_images.fetch({"one": e[1:2]}, d, busy, 0)[0] and calls.count("busy") == 2

        class Cut(io.BytesIO):
            def read(self, *a):
                raise http.client.IncompleteRead(b"x", 9)
        (d / "X2.png").unlink()
        wrong = fetch_images.fetch(sets, d, lambda request, timeout: Cut() if "2.png" in request.full_url else opener(request, timeout), 0)
        assert [w.split(":")[0] for w in wrong] == ["X2"] and not (d / "X2.png").exists(), "a transfer that breaks off is reported"
    assert "contact" not in fetch_images.AGENT and "@" not in fetch_images.AGENT


def test_command_line():
    torch.manual_seed(2)
    net = tiny_convnet()
    net.fingerprint, net.parameters = "tiny", 1
    st = features.Stats(dict(weights="tiny"))
    for n, w in ((2, 6), (3, 40), (4, 8)):
        for size in (224, 448):
            st.data[st.key("shifted", (6,) * n, size)] = (torch.zeros(w), torch.ones(w))
        for size in (64, 128):
            st.data[st.key("shifted", (6,) * n, size)] = (torch.zeros(w), torch.ones(w))
    real = models.load
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
        d, g = Path(d), np.random.default_rng(3)
        (d / "photos").mkdir()
        rows = []
        for k in range(3):
            a = np.full((70, 90, 3), 60, np.uint8)
            a[20:50, 25:65] = g.integers(120, 255, (30, 40, 3))
            Image.fromarray(a).save(d / f"photos/{k}.png")
            rows.append(dict(id=f"i{k}", path=f"{k}.png", role="fitted" if k < 2 else "held out"))
        (d / "l.json").write_text(json.dumps(dict(sets=dict(a=rows[:1], b=rows))))
        st.save(d / "s.npz")
        run = ["--images", str(d / "l.json"), "--root", str(d / "photos"), "--stats", str(d / "s.npz"), "--device", "cpu", "--fit", "2"]
        models.load, differ = lambda *a, **k: net, []
        try:
            for readout, masks, cells in (("plain-stage4", 0, (56, 56)), ("plain-stage3", 0, (112, 112))):
                run_pca.main(run + ["--set", "b", "--readout", readout, "--shape", "224x224", "--crop", "imagenet", "--out", str(d / readout)])
                s = json.loads((d / readout / "summary.json").read_text())
                assert s["fitted"] == ["i0", "i1"] and s["held_out"] == ["i2"] and s["readout"] == readout
                assert len(list((d / readout).glob("*_mask.png"))) == masks and Image.open(d / readout / "i2_map.png").size == cells
                assert (d / readout / "contact_sheet.png").exists()
                photos = images.read_list(d / "l.json", (224, 224), "imagenet", d / "photos", "b")
                f = [features.dense_features(net, p, READOUTS["convnext"][readout], st, "cpu")["colour"] for p in photos]
                skew, largest = (pca.pictures(None, f, 2, (), s)[1][2] for s in ("skew", "largest"))
                assert (np.asarray(Image.open(d / readout / "i2_map.png")) == skew).all()
                differ.append((skew != largest).any())
            assert any(differ), "the two sign rules must give different pictures here"
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                run_pca.main(run + ["--set", "b", "--readout", "spectral-graph", "--shape", "64x96", "--out", str(d / "g")])
            assert "does not match the roles" not in said.getvalue()
            s = json.loads((d / "g/summary.json").read_text())
            assert "eigenvalue" in s["mask"] and Image.open(d / "g/i2_map.png").size == (48, 32) == Image.open(d / "g/i2_mask.png").size
            with contextlib.redirect_stdout(said):
                run_pca.main(run + ["--set", "b", "--fit", "1", "--readout", "spectral-graph", "--shape", "64x96", "--out", str(d / "g")])
            assert "does not match the roles" in said.getvalue()
        finally:
            models.load = real
        with contextlib.redirect_stderr(io.StringIO()) as said:
            try:
                run_pca.main(run + ["--set", "b", "--readout", "spectral-graph", "--steps", "centre", "--out", str(d / "x")])
            except SystemExit:
                assert "--steps does not apply" in said.getvalue()
            else:
                raise AssertionError("--steps must be refused for the graph readout")
        (d / "plain.json").write_text(json.dumps(rows))
        for bad, words in ((["--set", "c"], "a, b"), ([], "a, b"), (["--set", "b", "--images", str(d / "plain.json")], "does not hold several")):
            try:
                run_pca.main(run + bad + ["--out", str(d / "x")])
            except SystemExit as e:
                assert words in str(e)
                continue
            raise AssertionError("an unknown set must be refused")
        for program, more in ((run_pca, run + ["--set", "b", "--readout", "stage3", "--out", str(d / "x")]),
                              (compute_stats, ["--images", str(d / "photos"), "--device", "cpu", "--out", str(d / "x.npz")])):
            for option in ("--ckpt", "--checkpoint"):
                try:
                    program.main(more + [option, str(d / "no_such_file.pth")])
                except FileNotFoundError as e:
                    assert "no_such_file.pth" in str(e)
                    continue
                raise AssertionError(option)


if __name__ == "__main__":
    torch.set_num_threads(min(8, torch.get_num_threads()))
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            with torch.no_grad():
                f()
            print("ok ", name)
    print("all tests passed")
