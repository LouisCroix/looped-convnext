"""Statistics on maps with known answers. CPU, no weights."""
import _path  # noqa: F401
import numpy as np

from erf import stats


def test_uniform():
    M = np.ones((224, 224))
    c = (112.0, 112.0)
    for p in (0.2, 0.5, 0.8, 0.95):
        assert abs(stats.smallest_share(M, p) - p) < 1e-4
        assert abs(stats.centred_square_share(M, c, p) - p) < 1e-9
    assert abs(stats.outside_half_box(M, c) - 0.75) < 1e-12
    assert abs(stats.outside_cell(M, c, 32) - (1 - (32 / 224) ** 2)) < 1e-12
    assert abs(stats.sigma(M, c) - np.sqrt(2 * (224 ** 2 - 1) / 12)) < 1e-9


def test_point():
    M = np.zeros((32, 32))
    M[16, 16] = 3.0
    c = (16.5, 16.5)
    assert stats.smallest_share(M) == 1 / 1024 and stats.sigma(M, c) == 0.0
    assert abs(stats.outside_cell(M, c, 1)) < 1e-12 and abs(stats.outside_half_box(M, c)) < 1e-12


def test_square_block():
    """A uniform 7 x 7 block: half the mass needs 25 of 49 pixels; sigma = sqrt(2 * 4) = sqrt(8)."""
    M = np.zeros((33, 33))
    M[13:20, 13:20] = 1.0
    c = (16.5, 16.5)
    assert stats.smallest_share(M) == 25 / 33 ** 2
    assert abs(stats.centred_square_share(M, c) - 24.5 / 33 ** 2) < 1e-12
    assert abs(stats.sigma(M, c) - np.sqrt(8)) < 1e-12


def test_concentration_is_not_spread():
    """Shuffling the pixels leaves the smallest share alone and changes the centred square."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[:65, :65]
    M = np.exp(-((y - 32) ** 2 + (x - 32) ** 2) / 50.0)
    S = rng.permutation(M.ravel()).reshape(M.shape)
    c = (32.5, 32.5)
    assert abs(stats.smallest_share(M) - stats.smallest_share(S)) < 1e-12
    assert stats.centred_square_share(S, c) > 5 * stats.centred_square_share(M, c)


def test_scale_invariance():
    M = np.random.default_rng(1).random((40, 40)) ** 4
    a, b = stats.describe(M, (20.5, 20.5), 1), stats.describe(1e6 * M, (20.5, 20.5), 1)
    assert all(abs(a[k] - b[k]) < 1e-9 for k in a)


def test_cell_centre():
    assert [stats.cell_centre(g // 2, 224, g) for g in (56, 28, 14, 7)] == [114.0, 116.0, 120.0, 112.0]


def test_field_stats_match_single_map_functions():
    rng = np.random.default_rng(2)
    M = rng.random((3, 32, 32)) ** 5
    c = np.array([[16.5, 16.5], [8.5, 24.5], [18.0, 10.0]])
    f = stats.field_stats(M, c)
    for p in range(3):
        assert abs(f["A50"][p] - stats.smallest_share(M[p])) < 1e-12
        assert abs(f["sigma"][p] - stats.sigma(M[p], c[p])) < 1e-9
        Q = M[p].copy()
        Q[int(c[p, 0]), int(c[p, 1])] = 0
        assert abs(f["A50_without_own_cell"][p] - stats.smallest_share(Q)) < 1e-12


def test_mass_beyond():
    """Five equal points at distance 0, 8, 9, 16 and 17 from the probe: 3 lie further than 8, 1 further than 16."""
    M = np.zeros((1, 32, 32))
    M[0, 8, [8, 16, 17, 24, 25]] = 1.0
    f = stats.field_stats(M, np.array([[8.5, 8.5]]))
    assert abs(f["mass_beyond_8"][0] - 0.6) < 1e-12 and abs(f["mass_beyond_16"][0] - 0.2) < 1e-12


def test_bootstrap():
    w = stats.bootstrap_weights(12, 50)
    assert w.shape == (50, 12) and np.allclose(w.sum(1), 1) and np.array_equal(w, stats.bootstrap_weights(12, 50))
    one = np.random.default_rng(3).random((1, 2, 16, 16))
    c = np.array([[8.5, 8.5], [4.5, 4.5]])
    mean, point, draws = stats.summarise_images(np.repeat(one, 12, 0), c, w)     # identical images: no spread
    assert np.allclose(mean, one[0])
    assert all(np.allclose(draws[k], point[k]) for k in point)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
