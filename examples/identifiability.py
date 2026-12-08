"""Why pairs aren't needed: identifiability, in about a minute on a laptop. No GPU, no downloads.

Two made-up models see the same world through different rotations, each on its own inputs. We look for the rotation between them, with
pairs and without, in two worlds:

    a world with structure    concepts fire rarely, and some fire together
    a shapeless world         a round cloud, the same in every direction

With pairs, both worlds are easy. Without pairs, only the world with structure can be aligned, because only there does a single rotation
fit. Run: python examples/identifiability.py
"""
import numpy as np

from identifiable_key import align

D = 32


def structured(n, rng, world=np.random.default_rng(0)):
    if not hasattr(structured, "rule"):   # which concepts go together is a fact about the world, so both models get the same rule
        structured.rule = world.beta(0.25, 2.5, size=(24, D)), world.dirichlet(np.full(24, 2.0)), world.uniform(0.7, 1.6, D)
    chance, share, size = structured.rule
    return (rng.random((n, D)) < chance[rng.choice(24, n, p=share)]) * rng.exponential(size=(n, D)) * size


def shapeless(n, rng):
    return rng.standard_normal((n, D))


def model(rng):
    """A model is a rotation of the world."""
    q = np.linalg.qr(rng.standard_normal((D, D)))[0]
    return lambda x: (x @ q.T).astype(np.float32)


print(f"{'':24s}{'error, with pairs':>20s}{'error, no pairs':>20s}{'score':>10s}")
for name, world in (("a world with structure", structured), ("a shapeless world", shapeless)):
    a, b = model(np.random.default_rng(1)), model(np.random.default_rng(2))
    x, y = a(world(50_000, np.random.default_rng(3))), b(world(50_000, np.random.default_rng(4)))   # different inputs: nothing is paired
    ikey = align(x, y, verbose=False)

    s, t = world(2_000, np.random.default_rng(5)), world(2_000, np.random.default_rng(6))           # s: the pairs. t: for checking only
    u, _, v = np.linalg.svd((b(s) - b(s).mean(0)).T @ (a(s) - a(s).mean(0)))
    paired = lambda z: (z - a(s).mean(0)) @ (u @ v).T + b(s).mean(0)
    error = lambda f: np.linalg.norm(f(a(t)) - b(t)) / np.linalg.norm(b(t) - b(t).mean(0))
    print(f"{name:24s}{error(paired):20.2f}{error(ikey):20.2f}{ikey.score:10.2f}  {'(trusted)' if ikey.trusted else '(not trusted)'}")
