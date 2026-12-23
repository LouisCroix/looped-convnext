"""Gradient maps of small networks whose field is known in closed form. CPU, no weights."""
import _path  # noqa: F401
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from erf import gradients, stats, theory


def test_identity():
    x = torch.randn(2, 4, 32, 32, requires_grad=True)
    signs = torch.tensor([1.0, -1.0, 1.0, -1.0]).view(1, 4, 1, 1)       # absolute value first, then the sum over channels
    m = gradients.cell_gradient(x * signs, (16, 8), x)
    expect = torch.zeros(2, 32, 32, dtype=torch.float64)
    expect[:, 16, 8] = 4.0
    assert torch.equal(m, expect)


def test_looped_box_convolution():
    """A 3 x 3 box filter applied k times: support 2k + 1 a side; the field is the k-fold self-convolution of the box, whose
    variance adds up, 2/3 per axis and pass, so sigma = sqrt(4 k / 3)."""
    conv = nn.Conv2d(1, 1, 3, padding=1, bias=False, dtype=torch.float64)
    nn.init.constant_(conv.weight, 1 / 9)
    x = torch.randn(1, 1, 41, 41, dtype=torch.float64, requires_grad=True)
    with gradients.CallRecorder(conv) as rec:              # one module called five times = five passes
        h = x
        for _ in range(5):
            h = conv(h)
    assert len(rec.outputs) == 5
    for k, f in enumerate(rec.outputs, 1):
        M = gradients.cell_gradient(f, (20, 20), x)[0].numpy()
        ys, xs = np.nonzero(M)
        assert ys.min() == xs.min() == 20 - k and ys.max() == xs.max() == 20 + k
        assert abs(M.sum() - 1) < 1e-12
        assert abs(stats.sigma(M, (20.5, 20.5)) - (4 * k / 3) ** 0.5) < 1e-12


def test_uniform_attention():
    """One attention layer with equal attention weights: a flat field, so half of the mass needs half of the cells."""
    x = torch.randn(1, 6, 14, 14, dtype=torch.float64, requires_grad=True)
    tok = x.flatten(2).transpose(1, 2)[:, None]
    q = torch.zeros_like(tok)
    out = gradients.tokens_to_map(F.scaled_dot_product_attention(q, q, tok)[:, 0], 14)
    M = gradients.cell_gradient(out, (7, 7), x)[0].numpy()
    assert np.allclose(M, 6 / 196)
    assert abs(stats.smallest_share(M) - 0.5) < 1e-12 and abs(stats.outside_half_box(M, (7.0, 7.0)) - 0.75) < 1e-12


def test_support_equals_theory():
    """ConvNeXt-like stack with positive weights: the non-zero pixels are exactly the theoretical field."""
    depths, passes = (1, 1), 2
    stem, down = nn.Conv2d(3, 2, 4, 4), nn.Conv2d(2, 2, 2, 2)
    stages = [nn.Conv2d(2, 2, 7, padding=3, groups=2) for _ in depths]
    for m in [stem, down, *stages]:
        nn.init.constant_(m.weight, 0.1)
    x = torch.randn(1, 3, 224, 224, requires_grad=True)
    recs = []
    h = stem(x)
    for i, s in enumerate(stages):
        if i:
            h = down(h)
        with gradients.CallRecorder(s) as rec:
            for _ in range(passes):
                h = s(h)
        recs.append(rec.outputs)
    for stage in (1, 2):
        for p in (1, 2):
            f = recs[stage - 1][p - 1]
            M = gradients.cell_gradient(f, (f.shape[-2] // 2, f.shape[-1] // 2), x)[0].numpy()
            assert np.array_equal(M > 0, theory.convnext_support(depths, passes, stage, p))


def test_batch_and_random_readout():
    net = nn.Sequential(nn.Conv2d(3, 8, 5, padding=2), nn.GELU(), nn.Conv2d(8, 8, 5, padding=2)).double()
    gradients.freeze(net)
    x = torch.randn(3, 3, 24, 24, dtype=torch.float64, requires_grad=True)
    for readout in gradients.READOUTS:
        # the random vector is float32, hence the tolerance
        both = gradients.cell_gradient(net(x), (12, 12), x, readout, "a")
        one = torch.cat([gradients.cell_gradient(net(x[i:i + 1]), (12, 12), x, readout, "a")[i:i + 1] for i in range(3)])
        assert torch.allclose(both, one, rtol=1e-9)
    u = gradients.random_unit_vector("a", 8, "cpu")
    assert torch.equal(u, gradients.random_unit_vector("a", 8, "cpu")) and abs(float(u.norm()) - 1) < 1e-6
    assert not torch.equal(u, gradients.random_unit_vector("b", 8, "cpu"))


if __name__ == "__main__":
    torch.manual_seed(0)
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
