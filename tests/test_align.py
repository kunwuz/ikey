"""Fast checks on synthetic clouds: `pytest` (about a minute on a laptop)."""
import numpy as np
import pytest
import torch

from identifiable_key import Alignment, align, shared_space
from identifiable_key.shared_space import through

D, N = 48, 45_000


def concepts(n, seed):
    """Sparse, one-sided concepts that fire together by topic. Two calls with different seeds share no sample."""
    world, rng = np.random.default_rng(0), np.random.default_rng(seed)
    chance, share = world.beta(0.25, 2.5, size=(24, D)), world.dirichlet(np.full(24, 2.0))
    topic = rng.choice(24, n, p=share)
    return (rng.random((n, D)) < chance[topic]) * rng.exponential(size=(n, D)) * world.uniform(0.7, 1.6, D)


def model(seed):
    """A 'model': a random rotation, scale and shift of the concepts."""
    rng = np.random.default_rng(seed)
    q = np.linalg.qr(rng.standard_normal((D, D)))[0]
    s, c = rng.uniform(0.5, 2), rng.standard_normal(D)
    return lambda x: (s * x @ q.T + c).astype(np.float32)


def error(m, f, g):
    """Relative error on the same, fresh inputs. The fit never sees a pair; only this check does."""
    x = concepts(2000, 99)
    return float(np.linalg.norm(m(f(x)) - g(x)) / np.linalg.norm(g(x) - g(x).mean(0)))


@pytest.fixture(scope="module")
def three():
    f = {n: model(10 + i) for i, n in enumerate("abc")}
    x = {n: f[n](concepts(N, 1 + i)) for i, n in enumerate("abc")}          # every model sees its own inputs
    return f, {(m, n): align(x[m], x[n], verbose=False) for m, n in (("a", "b"), ("b", "c"), ("a", "c"))}


def test_unpaired_alignment_recovers_the_map(three):
    f, maps = three
    for (m, n), fit in maps.items():
        assert error(fit, f[m], f[n]) < 0.1
        assert fit.trusted


def test_shapeless_clouds_cannot_be_aligned():
    rng = np.random.default_rng(0)
    fit = align(rng.standard_normal((30_000, 32)), rng.standard_normal((30_000, 32)), verbose=False)
    assert not fit.trusted


def test_inverse_and_save(three, tmp_path):
    fit = three[1]["a", "b"]
    x = np.random.default_rng(0).standard_normal((5, D)).astype(np.float32)
    assert np.allclose(fit.inverse()(fit(x)), x, atol=1e-3)
    fit.save(tmp_path / "m.npz")
    again = Alignment.load(tmp_path / "m.npz")
    assert np.allclose(again(x), fit(x), atol=2e-2) and again.score == fit.score
    assert torch.allclose(fit(torch.tensor(x)), torch.tensor(fit(x)).float(), atol=1e-3)


def test_shared_space_connects_pairs(three):
    f, maps = three
    U = shared_space(maps)
    for (m, n), fit in maps.items():
        assert error(through(U, m, n, fit), f[m], f[n]) < 0.1


def test_too_little_data():
    with pytest.raises(ValueError):
        align(np.zeros((1000, 8)), np.zeros((1000, 8)), verbose=False)
