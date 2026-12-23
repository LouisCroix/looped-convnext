"""Checks that need no GPU, no weights and no data (under a minute on a CPU).

    python tests/test_cpu.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import export_checkpoint  # noqa: E402
import paper_samples  # noqa: E402
import sample  # noqa: E402
import visualise  # noqa: E402
from looped_gen import CHECKPOINTS, CONFIGS, SNAPSHOTS, base_name, build_model, count_macs, count_params  # noqa: E402
from looped_gen.data import VAE_SCALE, LatentLoader, sample_latent  # noqa: E402
from looped_gen.exit_loss import ExitPasses  # noqa: E402
from looped_gen.hourglass import StateCBlock  # noqa: E402
from looped_gen.flow import flow_matching_loss, make_velocity_fn, sample_ode, sample_sde  # noqa: E402
from looped_gen.noise import GPU_BLOCKS, CudaNoise, noise_stream  # noqa: E402

TABLE = json.loads((ROOT / "models.json").read_text())
TINY = {"T-S-3x4": dict(dim=32, heads=2), "C-S-3x4": dict(dim=32), "HC-H-3x4": dict(dim=8, state_dim=8),
        "HC-H-3x4-exit": dict(dim=8, state_dim=8), "HT-H-3x4": dict(dim=16)}

# torch.randn(250, 4, 32, 32) on an RTX A5000, element [row, 3, 31, 31] of rows 0, 23, 24 and 200: (seed, number of the draw, values)
GPU_REFERENCE = [(12345, 0, [0.506838, 0.502033, 0.752272, 0.900456]), (12345, 2, [0.011267, -0.53723, -0.109484, -0.407179]),
                 (7_000_228, 1, [-0.084286, 0.802813, -0.438515, -1.23086])]


def tiny(name, randomize=True, **kw):
    """A narrow version of a model. New models output zero, so every weight gets some noise unless randomize=False."""
    torch.manual_seed(0)
    model = build_model(name, **dict(TINY[name], **kw))
    if randomize:
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.05 * torch.randn_like(p))
    return model.eval()


def batch(B=3):
    g = torch.Generator().manual_seed(1)
    return torch.randn(B, 4, 32, 32, generator=g), torch.rand(B, generator=g), torch.tensor([3, 1000, 999][:B])


def test_table_matches_the_models():
    assert set(TABLE) == set(CHECKPOINTS)
    for name, row in TABLE.items():
        model = base_name(name)
        assert row["config"] == CONFIGS[model], name
        if name in SNAPSHOTS:
            assert (row["same_model_as"], row["train_steps"]) == SNAPSHOTS[name], name
        for r in row.get("results", []):  # every row of the paper's table names its checkpoint
            assert base_name(r["checkpoint"]) == name and TABLE[r["checkpoint"]]["train_steps"] == r["train_steps"], name
        with torch.device("meta"):  # shapes only
            n = count_params(build_model(name))
        assert n == row["params"] and round(n / 1e6, 2) == row["params_M"], (name, n)
        assert (row["blocks"], row["passes"]) == (CONFIGS[model]["depth"], CONFIGS[model]["loops"])


def test_compute_matches_the_table():
    for name in ("T-S-3x4", "C-S-3x4", "HC-B-3x4"):
        assert abs(count_macs(build_model(name)) / 1e9 - TABLE[name]["gflops"]) < 0.006, name


def test_shapes_and_zero_output_at_init():
    x, t, y = batch()
    for name in TINY:
        out = tiny(name, randomize=False)(x, t, y)
        assert out.shape == x.shape and out.abs().max() == 0, name


def test_loop_is_an_unrolled_network_with_copied_blocks():
    """An isotropic 3x4 model equals a 12x1 model whose blocks are copies. The pass embedding must be constant for this."""
    x, t, y = batch()
    for name in ("T-S-3x4", "C-S-3x4"):
        looped, flat = tiny(name), tiny(name, depth=12, loops=1)
        with torch.no_grad():
            looped.loop_embed[:] = looped.loop_embed[0].clone()
        sd = looped.state_dict()
        new = {k: v for k, v in sd.items() if not k.startswith("blocks.")}
        new["loop_embed"] = sd["loop_embed"][:1]
        for i in range(12):
            new.update({f"blocks.{i}.{k.split('.', 2)[2]}": v for k, v in sd.items() if k.startswith(f"blocks.{i % 3}.")})
        flat.load_state_dict(new)
        with torch.no_grad():
            assert torch.allclose(looped(x, t, y), flat(x, t, y), atol=1e-5), name


def test_number_of_passes():
    x, t, y = batch()
    with torch.no_grad():
        for name in TINY:
            model = tiny(name)
            out = model(x, t, y)
            assert torch.equal(out, model(x, t, y, loops=4)), name
            for k in (1, 3, 6):
                assert not torch.allclose(out, model(x, t, y, loops=k)), (name, k)


def test_every_pass_reads_its_own_embedding():
    x, t, y = batch()
    with torch.no_grad():
        for name in TINY:
            model = tiny(name)
            table = model.loop_embed if name in ("T-S-3x4", "C-S-3x4") else model.mid.loop_embed
            before = [model(x, t, y, loops=k) for k in (1, 2, 3, 4)]
            for i in range(4):  # changing row i must change exactly the runs with more than i passes
                table[i] += 1.0
                changed = [not torch.equal(b, model(x, t, y, loops=k + 1)) for k, b in enumerate(before)]
                table[i] -= 1.0
                before = [model(x, t, y, loops=k) for k in (1, 2, 3, 4)]  # the subtraction is not exact
                assert changed == [k >= i for k in range(4)], (name, i, changed)


def test_state_gate():
    """An open gate keeps the vector of the earlier passes, a closed gate replaces it, and the first pass sets it."""
    torch.manual_seed(0)
    block = StateCBlock(8, 8, 4)
    x, c, z = torch.randn(2, 8, 8, 8), torch.randn(2, 8), torch.randn(2, 4)
    with torch.no_grad():
        block.z_mod.weight.zero_()
        block.z_mod.bias.zero_()  # z has no influence on the features, so both calls below see the same map
        block.z_gate.weight.zero_()
        first = block(x, c)[1]
        for bias, expected in ((50.0, z), (-50.0, first), (0.0, 0.5 * (z + first))):
            block.z_gate.bias.fill_(bias)
            assert torch.allclose(block(x, c, z)[1], expected, atol=1e-5), bias


def test_exit_at_pass_k_is_the_k_pass_model():
    x, t, y = batch()
    model = tiny("HC-H-3x4-exit")
    with torch.no_grad():
        for k in (1, 2, 3):
            full, early = model(x, t, y, exit_pass=k)
            assert torch.equal(full, model(x, t, y)) and torch.equal(early, model(x, t, y, loops=k))


def test_exit_loss_and_pass_sequence():
    model = tiny("HC-H-3x4-exit").train()
    x0 = torch.randn(2, 4, 32, 32)
    y, t, noise = torch.tensor([1, 2]), torch.tensor([0.3, 0.8]), torch.randn_like(x0)
    loss, per_sample, exit_loss = flow_matching_loss(model, x0, y, label_drop=0.0, t=t, noise=noise, exit_pass=2)
    x_t = 0.7 * x0[:1] + 0.3 * noise[:1]
    v = model(x_t, t[:1], y[:1])
    assert torch.allclose(per_sample[0], (v - (noise[:1] - x0[:1])).pow(2).mean(), rtol=1e-4)
    assert torch.allclose(loss, per_sample.mean()) and exit_loss.item() != loss.item()
    straight = ExitPasses(4)
    ks = [straight(s) for s in range(300)]
    assert set(ks) == {1, 2, 3}
    resumed = ExitPasses(4)
    assert [resumed(s) for s in range(120, 300)] == ks[120:]


def test_samplers_on_a_gaussian():
    """For Gaussian data N(m, s^2) the exact velocity is known, and both samplers must return that distribution."""
    m, s = 0.5, 0.3

    def v(x, t):
        var = (1 - t) ** 2 * s ** 2 + t ** 2
        z = (x - (1 - t) * m) / var
        return t * z - (m + (1 - t) * s ** 2 * z)

    g = torch.Generator().manual_seed(0)
    noise = torch.randn(200_000, generator=g)
    for out in (sample_ode(v, noise, 200, "euler"), sample_ode(v, noise, 50, "heun"), sample_sde(v, noise, 250, generator=g)):
        assert abs(out.mean() - m) < 0.01 and abs(out.std() - s) < 0.01, (out.mean(), out.std())


def test_guidance():
    x, _, y = batch()
    y = torch.tensor([3, 7, 999])
    model = tiny("C-S-3x4")
    with torch.no_grad():
        t = torch.full((3,), 0.4)
        cond, uncond = model(x, t, y), model(x, t, torch.full_like(y, 1000))
        assert torch.allclose(make_velocity_fn(model, y, 2.5)(x, 0.4), uncond + 2.5 * (cond - uncond), atol=1e-5)
        assert torch.equal(make_velocity_fn(model, y, 1.0)(x, 0.4), cond)


def test_two_step_sample():
    for name in TINY:
        model = tiny(name)
        for sampler in ("euler", "heun", "sde"):
            _, z = sample.generate(model, None, [1, 2, 3], sampler=sampler, steps=2, cfg=2.0, loops=2)
            assert z.shape == (3, 4, 32, 32) and torch.isfinite(z).all(), (name, sampler)
    _, whole = sample.generate(model, None, [1, 2, 3, 4], steps=2, batch=2, seed=5)
    _, second = sample.generate(model, None, [3, 4], steps=2, batch=2, seed=5, first_batch=1)
    assert torch.equal(whole[2:], second)  # splitting the work does not change the samples


def test_loader_order():
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(0)
        np.save(f"{d}/train_moments.npy", rng.normal(size=(50, 2, 8, 32, 32)).astype(np.float16))
        np.save(f"{d}/train_labels.npy", np.arange(50, dtype=np.int16))

        def first(n, start=0, shard=(0, 1)):
            loader = LatentLoader(d, "train", 8, 0, start, "cpu", shard=shard)
            out = [next(loader) for _ in range(n)]
            loader.close()
            return out

        whole = first(9)  # 6 batches per epoch, so this crosses an epoch
        for (m, y), (m2, y2) in zip(whole[4:], first(5, start=4)):
            assert torch.equal(m, m2) and torch.equal(y, y2)
        for (_, y), (_, a), (_, b) in zip(whole, first(9, shard=(0, 2)), first(9, shard=(1, 2))):
            assert sorted(y.tolist()) == sorted(a.tolist() + b.tolist())
        assert len({int(v) for _, y in whole[:6] for v in y}) == 48
        assert any(whole[i][1].tolist() != whole[6 + i][1].tolist() for i in range(3))  # a new order every epoch
        moments = whole[0][0].clone()
        moments[:, 4:] = 0  # zero standard deviation: the latent is the scaled mean
        assert torch.allclose(sample_latent(moments), 0.18215 * moments[:, :4].float()) and VAE_SCALE == 0.18215


def raises(kind, text, f, *args, **kw):
    try:
        f(*args, **kw)
    except kind as e:
        assert text in str(e), e
    else:
        raise AssertionError(f"no {kind.__name__}: {text}")


def test_expected_values():
    """The data file is complete, names existing checkpoints and agrees with the README."""
    data = json.loads((ROOT / "expected_values.json").read_text())
    readme = (ROOT / "README.md").read_text()
    parts = ("monitor_table", "exit_loss_table", "curve_end_points", "caption_values")
    assert [len(data[p]["rows"]) for p in parts] == [18, 32, 5, 4]
    for row in (r for p in parts for r in data[p]["rows"]):
        name = row["checkpoint"]
        assert name is None or TABLE[name]["train_steps"] == row["train_steps"], row
        assert row["source"] in ("table", "caption", "curve") and base_name(name or row["model"]) in CONFIGS
        assert (f"{row['fid10k']:.2f}" if "fid10k" in row else str(row["fid50k"])) in readme, row
    # whole table rows of the README, built from the two files
    keys = ("precision", "recall")
    for name, r in ((n, r) for n in TABLE for r in TABLE[TABLE[n].get("same_model_as", n)]["results"] if r["checkpoint"] == n):
        t = TABLE[name]
        line = (f"| `{name}` | {t['blocks']} x {t['passes']} | {t['params_M']:.2f}M | {t['gflops']:.2f} | {t['train_steps'] // 1000}K | "
                f"{r['fid']:.2f} | {r['sfid']:.2f} | {r['inception_score']:.1f} | {' | '.join(f'{r[k]:.3f}' for k in keys)} | "
                f"{r['guidance_scale']} | {r['guided_fid']:.2f} | {r['guided_inception_score']:.1f} |")
        assert line in readme, line
    pairs = {}
    for r in data["monitor_table"]["rows"] + data["curve_end_points"]["rows"]:
        pairs.setdefault(r["model"], {})[r["train_steps"]] = f"{r['fid10k']:.2f} / {r['inception_score']:.1f}"
    for name, r in pairs.items():
        assert f"| `{name}` | {r[400_000]} | {r.get(800_000, '-')} |" in readme, name
    cells = {}
    for r in data["exit_loss_table"]["rows"]:
        cells.setdefault((r["checkpoint"], r["guidance"]), {})[r["passes"]] = f"{r['fid10k']:.2f} ({r['inception_score']:.1f})"
    for (name, w), r in cells.items():
        assert f"| `{name}` | {w} | {' | '.join(r[k] for k in (1, 2, 3, 4))} |" in readme, (name, w)


def test_checkpoint_names_and_old_exports():
    assert base_name("HC-H-3x4-exit-450K") == "HC-H-3x4-exit" and base_name("T-S-3x4") == "T-S-3x4"
    raises(ValueError, "unknown model", base_name, "HC-H-3x4-500K")
    with torch.device("meta"):
        assert count_params(build_model("HC-H-3x4-400K")) == TABLE["HC-H-3x4"]["params"]
    with tempfile.TemporaryDirectory() as d:
        model = tiny("C-S-3x4")
        good = dict(name="C-H-3x4-400K", config=dict(CONFIGS["C-S-3x4"], dim=32), step=400_000, weights="ema", state_dict=model.state_dict())
        torch.save(good, f"{d}/C-H-3x4-400K.pt")
        loaded = sample.load_model("C-H-3x4-400K", "cpu", d)
        assert (loaded.name, loaded.train_steps) == ("C-H-3x4-400K", 400_000)
        assert sample.default_guidance(loaded.name) == 2.0
        torch.save(dict(good, config={k: v for k, v in good["config"].items() if k != "layout"}), f"{d}/C-H-3x4.pt")
        raises(ValueError, "older export", sample.load_model, "C-H-3x4", "cpu", d)
        raises(FileNotFoundError, "HC-H-3x4-450K", sample.load_model, "T-H-3x4", "cpu", d)


def test_gpu_noise():
    """The emulated random numbers against values of a real card, and their independence of the chosen rows."""
    for seed, draw, values in GPU_REFERENCE:
        noise = CudaNoise(seed, GPU_BLOCKS["RTX A5000"], rows=[0, 23, 24, 200])
        for _ in range(draw + 1):
            x = noise(250, 4, 32, 32)
        assert torch.allclose(x[:, 3, 31, 31], torch.tensor(values), atol=1e-5), x[:, 3, 31, 31]
    assert GPU_BLOCKS == {"RTX A5000": 384, "L40S": 852}  # with these numbers the stored samples of the paper are reproduced
    a, b = (noise_stream(5, gpu, "cpu") for gpu in ("RTX A5000", "L40S"))
    x, y = a(32, 4, 32, 32), b(32, 4, 32, 32)
    assert torch.equal(x[:24], y[:24]) and not torch.equal(x[24:], y[24:])
    assert abs(x.mean()) < 0.02 and abs(x.std() - 1) < 0.02
    part = noise_stream(5, "L40S", "cpu", rows=[30, 2])
    assert torch.equal(part(32, 4, 32, 32), y[[30, 2]]) and torch.equal(part(32, 4, 32, 32), b(32, 4, 32, 32)[[30, 2]])
    raises(ValueError, "unknown GPU", noise_stream, 5, "GPU", "cpu")


def test_paper_samples():
    figures = paper_samples.read_figures()
    assert set(figures) == {"samples_pair", "selected", "exit_loss", "exit_loss_both", "uncurated", "uncurated_more"}
    count = {}
    for name, fig in figures.items():
        jobs = paper_samples.figure_jobs(fig)
        files = [paper_samples.file_name(j, p) for j in jobs for p in j["picks"]]
        assert len(files) == len(set(files))
        count[name] = len(files)
        for job in jobs:
            l40s = fig["source"] == "50K set" and (job["model"], job["guidance"]) != ("HC-H-3x4", 1.75)
            assert job["gpu"] == ("L40S" if l40s else "RTX A5000"), (name, job["model"])
            assert job["model"] in CHECKPOINTS and len(job["rows"]) == len(job["picks"])
            for row, pick in zip(job["rows"], job["picks"]):
                assert job["labels"][row] == int(pick.split(":")[0]), (name, pick)
    assert count == dict(samples_pair=16, selected=32, exit_loss=16, exit_loss_both=32, uncurated=48, uncurated_more=144)
    pair, bulk = figures["samples_pair"], figures["uncurated_more"]
    assert "207:20" in pair["panels"][0]["picks"] and paper_samples.locate(pair, 207, 20)[:2] == (207, 20)
    assert paper_samples.locate(bulk, 949, 3)[:2] == (3949 // 250, 3949 % 250)
    assert len(paper_samples.figure_jobs(figures["exit_loss"], ["HC-H-3x4-exit"], ["388:3"], [1, 2])) == 2
    raises(ValueError, "class:index", paper_samples.parse_pick, "207")
    raises(ValueError, "only 32 samples", paper_samples.locate, pair, 207, 32)


def test_paper_samples_program():
    """The program hands every setting of a job to the sampler and names the files after it (sampler and decoder are replaced)."""
    calls, names = [], ("load_model", "load_vae", "replay", "decode")
    saved, argv = {n: getattr(paper_samples, n) for n in names}, sys.argv

    def fake_replay(model, labels, rows, **kw):
        calls.append((model.name, labels[rows[0]], rows, kw))
        return rows

    paper_samples.load_model = lambda name, *_: SimpleNamespace(name=name, loops=4)
    paper_samples.load_vae, paper_samples.replay = lambda *_: None, fake_replay
    paper_samples.decode = lambda vae, z: np.zeros((len(z), 8, 8, 3), np.uint8)
    try:
        with tempfile.TemporaryDirectory() as d:
            sys.argv = ["paper_samples.py", "--figure", "exit_loss", "uncurated", "--pick", "388:3", "949:0", "--out", d]
            paper_samples.main()
            files = {p.name for p in Path(d).glob("*/*.png")}
    finally:
        sys.argv = argv
        for n in names:
            setattr(paper_samples, n, saved[n])
    want = [(m, 388, [3], dict(steps=250, seed=7, batch_index=388, gpu="RTX A5000", cfg=3.0, loops=k, whole_batch=True))
            for m in ("HC-H-3x4", "HC-H-3x4-exit") for k in (1, 2, 3, 4)]
    want += [(m, 949, [199], dict(steps=250, seed=0, batch_index=3, gpu=g, cfg=w, loops=None, whole_batch=False)) for m, w, g in
             (("T-H-3x4", 1.0, "L40S"), ("HC-H-3x4", 1.0, "L40S"), ("T-H-3x4", 1.75, "L40S"), ("HC-H-3x4", 1.75, "RTX A5000"))]
    assert calls == want, calls
    assert len(files) == 8 + 4 + 3 and {"HC-H-3x4-exit_w3.0_2pass_388_3.png", "T-H-3x4_w1.75_949_0.png", "sheet_w1.0.png"} <= files


def test_replay_repeats_generate():
    for name in ("HC-H-3x4", "T-S-3x4"):
        model = tiny(name)
        labels, kw = [5, 6, 7, 8], dict(cfg=2.0, steps=3, loops=2, seed=7)
        _, whole = sample.generate(model, None, labels, sampler="sde", first_batch=5, **kw)
        assert torch.equal(sample.replay(model, labels, [3, 1], batch_index=5, **kw), whole[[3, 1]])
        assert torch.allclose(sample.replay(model, labels, [3, 1], batch_index=5, whole_batch=False, **kw), whole[[3, 1]], atol=1e-4)
    raises(ValueError, "rows", sample.replay, model, labels, [4])


def test_visualise():
    """Trajectory and interpolation of a tiny model, with a fake decoder that shows the first three latent channels."""
    def to_images(z):
        return ((z[:, :3].clamp(-2, 2) + 2) * 63).to(torch.uint8).permute(0, 2, 3, 1).numpy()

    model = tiny("HC-H-3x4")
    kw = dict(cfg=2.0, seed=7, batch=4, gpu="RTX A5000")
    rec = visualise.trajectory(model, to_images, 5, [2, 0], passes=(1, 2, 4), steps=8, every=3, **kw)
    assert np.allclose(rec["t"], np.linspace(1, 0.04, 8)[[0, 3, 6, 7]]) and rec["p1"].shape == (4, 2, 32, 32, 3)
    assert abs(rec["p4"].astype(int) - rec["x0"]).max() <= 1 and (rec["p1"] != rec["p4"]).any()  # 4 passes = the full model
    z = sample.replay(model, [5] * 4, [2, 0], seed=7, batch_index=5, gpu="RTX A5000", cfg=2.0, steps=8)
    assert (rec["final"] == to_images(z)).all()
    a, b = torch.randn(4, 32, 32), torch.randn(4, 32, 32)
    mix = visualise.slerp(a, b, torch.tensor([0.0, 0.5, 1.0]))
    assert torch.allclose(mix[0], a, atol=1e-5) and torch.allclose(mix[2], b, atol=1e-5) and 0.9 < mix[1].std() < 1.1
    images = visualise.interpolate(model, to_images, (5, 2), (9, 1), frames=3, steps=4, **kw)
    for i, (c, j) in ((0, (5, 2)), (2, (9, 1))):  # the ends are the ordinary samples of the two picks
        x = noise_stream(7 * 1_000_003 + c, "RTX A5000", "cpu", [j])(4, 4, 32, 32)
        end = sample_ode(make_velocity_fn(model, torch.tensor([c]), 2.0), x, 4, "heun")
        assert abs(images[i].astype(int) - to_images(end)[0]).max() <= 1
    assert not model.y_embed._forward_hooks
    from PIL import Image
    with tempfile.TemporaryDirectory() as d:
        one = {(5, j): {k: v if k == "t" else v[s] if k == "final" else v[:, s] for k, v in rec.items()} for s, j in enumerate([2, 0])}
        visualise.write_trajectory(Path(d), {"A": one, "B": one}, [(5, 2), (5, 0)], [1, 2, 4], 32)
        visualise.write_interpolation(Path(d), {"A": images}, (5, 2), (9, 1), 32)
        assert len(list(Path(d).glob("*.gif"))) == 5 and len(list(Path(d).glob("*.png"))) == 7
        for name, frames in (("passes_5_2", 4), ("denoise_noisy", 5), ("interpolate_5_2__9_1", 4)):
            with Image.open(f"{d}/{name}.gif") as g:
                assert g.n_frames == frames, name


def test_export_checks_the_name():
    with tempfile.TemporaryDirectory() as d:
        state = tiny("HC-H-3x4").state_dict()
        ck = dict(name="HC-H-3x4", config=dict(CONFIGS["HC-H-3x4"], **TINY["HC-H-3x4"]), step=400_000, model=state, ema=state, args={},
                  opt=dict(state={}, param_groups=[]), rng_cpu=torch.get_rng_state(), rng_cuda=None)
        torch.save(ck, f"{d}/a.pt")
        raises(SystemExit, "step 450000", export_checkpoint.export, f"{d}/a.pt", f"{d}/b.pt", "HC-H-3x4-450K")
        raises(SystemExit, "says it is HC-H-3x4", export_checkpoint.export, f"{d}/a.pt", f"{d}/b.pt", "HC-H-3x4-exit")
        assert not Path(f"{d}/b.pt").exists()
        export_checkpoint.export(f"{d}/a.pt", f"{d}/b.pt", "HC-H-3x4-400K")
        assert torch.load(f"{d}/b.pt", weights_only=True)["name"] == "HC-H-3x4-400K"
        export_checkpoint.export_full(f"{d}/a.pt", f"{d}/c.pt", "HC-H-3x4-400K")
        assert torch.load(f"{d}/c.pt", weights_only=True)["name"] == "HC-H-3x4"  # train.py knows models, not checkpoints


def test_train_resume_export_sample():
    """train.py on random latents: 4 steps in one go equal 2 + 2 steps; then export the EMA weights and sample."""
    with tempfile.TemporaryDirectory() as d:
        def run(script, *args):  # returns what the program printed
            r = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / script), *map(str, args)], capture_output=True, text=True,
                               cwd=d)
            assert r.returncode == 0, r.stdout + r.stderr
            return r.stdout

        def train(out, iters, name="HC-H-3x4-exit", *more):
            run("train.py", "--model", name, "--model_kw", json.dumps(TINY[name]), "--synthetic", "--device", "cpu", "--batch", 4,
                "--eval_n", 16, "--log_every", 1, "--iters", iters, "--output_dir", f"{d}/{out}", *more)
            return torch.load(f"{d}/{out}/checkpoints/latest.pt", weights_only=True)

        a = train("a", 4)
        train("b", 2)
        b = train("b", 4)
        for part in ("model", "ema"):
            assert all(torch.equal(a[part][k], b[part][k]) for k in a[part])

        # one step of the plain model from the same start: EMA = 0.75 start + 0.25 new weights. All gates of a new model are
        # zero, so the exit repeats the full prediction and the exit loss multiplies the first gradient by 1 + 0.5
        plain = train("plain", 1, "HC-H-3x4", "--ema", 0.75)
        torch.manual_seed(0)
        start = build_model("HC-H-3x4", **TINY["HC-H-3x4"]).state_dict()
        assert all(torch.allclose(plain["ema"][k], 0.75 * start[k] + 0.25 * v, atol=1e-7) for k, v in plain["model"].items())
        norm = [next(r["grad_norm"] for r in map(json.loads, open(f"{d}/{o}/log.jsonl")) if "grad_norm" in r) for o in ("plain", "a")]
        assert abs(norm[1] / norm[0] - 1.5) < 1e-3, norm

        # a full checkpoint for sharing: no argument that is a string, and training goes on as from the original
        run("tools/export_checkpoint.py", f"{d}/a/checkpoints/latest.pt", "--full", "--out", f"{d}/shared.pt")
        shared = torch.load(f"{d}/shared.pt", weights_only=True)
        assert "output_dir" in a["args"] and set(shared) == set(a) and d.encode() not in Path(f"{d}/shared.pt").read_bytes()
        assert shared["args"]["batch"] == 4 and not any(isinstance(v, str) for v in shared["args"].values())
        c1 = train("c1", 5, "HC-H-3x4-exit", "--resume_from", f"{d}/a/checkpoints/latest.pt")
        c2 = train("c2", 5, "HC-H-3x4-exit", "--resume_from", f"{d}/shared.pt")
        assert all(torch.equal(c1[part][k], c2[part][k]) for part in ("model", "ema") for k in c1[part])
        # warnings when the data order changes
        text = run("train.py", "--model", "HC-H-3x4-exit", "--model_kw", json.dumps(TINY["HC-H-3x4-exit"]), "--synthetic", "--device", "cpu",
                   "--batch", 2, "--seed", 1, "--eval_every", 0, "--iters", 5, "--output_dir", f"{d}/c3", "--resume_from", f"{d}/shared.pt")
        assert "WARNING: --seed is 1" in text and "WARNING: --batch is 2" in text

        run("tools/export_checkpoint.py", f"{d}/a/checkpoints/latest.pt", "--out", f"{d}/HC-H-3x4-exit.pt")
        full, slim = (sample.load_model(p, "cpu") for p in (f"{d}/a/checkpoints/latest.pt", f"{d}/HC-H-3x4-exit.pt"))
        assert slim.train_steps == 4 and all(torch.equal(p, q) for p, q in zip(full.parameters(), slim.parameters()))
        run("sample.py", "--model", "HC-H-3x4-exit", "--ckpt_dir", d, "--device", "cpu", "--latents", f"{d}/z1.5", "--n", 3, "--steps", 2,
            "--cfg", 1.5, "--loops", 3)
        with np.load(f"{d}/z1.5.npz") as z:
            assert z["latents"].shape == (3, 4, 32, 32) and z["labels"].tolist() == [0, 1, 2]


if __name__ == "__main__":
    import time
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            start = time.time()
            test()
            print(f"ok  {name}  ({time.time() - start:.1f} s)", flush=True)
    print("all tests passed")
