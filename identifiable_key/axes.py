"""Steps 1 and 2: each model's own axes, and which axis of one model is which axis of the other.

Every function that takes one set of states uses that model alone. Only `match_axes` and `rough_rotations` see both models, and
neither is told that any state of one model corresponds to any state of the other.
"""
import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment, quadratic_assignment
from scipy.stats import kurtosis, skew

# The axis search needs float64, which Apple's MPS does not have, so it runs on CUDA or on the CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_STAT = 100_000


@dataclass
class Whitener:
    mean: np.ndarray       # (d,)
    weights: np.ndarray    # (d, k): z = (x - mean) @ weights has identity covariance


@dataclass
class Axes:
    """One model's own axes: the directions along which its whitened states are least Gaussian."""
    rotation: np.ndarray   # (k, k): activations = z @ rotation.T
    signature: np.ndarray  # (k, 27): skewness, kurtosis and quantiles of each axis
    skewness: np.ndarray   # (k,)
    energy: np.ndarray     # (k, k): which axes are active together (correlation of squared activations)
    magnitude: np.ndarray  # (k, k): the same for absolute activations
    cross: np.ndarray      # (k, k): E[a_i^2 a_j]
    n: int

    def graph(self):
        """The co-activation graph: three views of which axes fire together, each scaled to unit norm."""
        return sum(m / (np.linalg.norm(m) + 1e-12) for m in (self.energy, self.magnitude, self.cross))


def fit_whitener(x, k):
    x = torch.as_tensor(x, dtype=torch.float64, device=DEVICE)
    mean = x.mean(0)
    x = x - mean
    lam, v = torch.linalg.eigh(x.T @ x / (len(x) - 1))
    lam, v = lam.flip(0).clamp_min(1e-12)[:k], v.flip(1)[:, :k]
    return Whitener(*(t.cpu().numpy().astype(np.float32) for t in (mean, v / lam.sqrt())))


def least_gaussian_rotation(z, seed, max_iter=400, tol=1e-6):
    """The rotation of whitened states whose coordinates are least Gaussian, each pointing to its skewed side.

    This is the symmetric FastICA iteration with a log-cosh contrast. It is used as a search for non-Gaussian directions; nothing
    here assumes that the directions are independent (see lean/ for why that is not needed).
    """
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((z.shape[1],) * 2))
    w = torch.as_tensor((q * np.sign(np.diag(r))).astype(np.float32).astype(np.float64), device=DEVICE)
    z = torch.as_tensor(z, dtype=torch.float64, device=DEVICE)
    for _ in range(max_iter):
        g = torch.tanh(z @ w.T)
        u, _, vt = torch.linalg.svd(g.T @ z / len(z) - (1 - g**2).mean(0)[:, None] * w, full_matrices=False)
        new = u @ vt
        change = float(((new * w).sum(1).abs() - 1).abs().max())
        w = new
        if change < tol:
            break
    s = skew((z @ w.T).cpu().numpy(), axis=0)
    return (w.cpu().numpy() * np.where(s < 0, -1, 1)[:, None]).astype(np.float32)


def find_axes(x, whitener, seed):
    """Find one model's own axes and describe them. `x` is (n, d), from that model only."""
    z = ((np.asarray(x, np.float32) - whitener.mean) @ whitener.weights).astype(np.float32)
    rotation = least_gaussian_rotation(z, seed)
    rows = np.random.default_rng(seed + 11).choice(len(z), min(N_STAT, len(z)), replace=False)
    a = (z[rows] @ rotation.T).astype(np.float64)
    a = (a - a.mean(0)) / a.std(0)

    def off_diagonal(m):
        np.fill_diagonal(m, 0)
        return m

    sk = skew(a, axis=0)
    return Axes(
        rotation=rotation, skewness=sk, n=len(a),
        signature=np.c_[sk, kurtosis(a, axis=0), np.quantile(a, np.linspace(0.02, 0.98, 25), axis=0).T],
        energy=off_diagonal(np.corrcoef((a**2).T)),
        magnitude=off_diagonal(np.corrcoef(np.abs(a).T)),
        cross=off_diagonal((a**2).T @ a / len(a)),
    )


def match_axes(a, b, restarts=20, seeded_rounds=3, seed_share=0.25):
    """Match two models' axes by their co-activation graphs alone.

    Returns (map, agreement): the k x k map from A's whitened states to B's, and how well the two graphs agree under the match.
    """
    ga, gb = a.graph(), b.graph()
    k = len(ga)
    scale = np.concatenate([a.signature, b.signature]).std(0) + 1e-12
    cost = (((a.signature / scale)[:, None] - (b.signature / scale)[None]) ** 2).sum(-1)
    start = linear_sum_assignment(cost)[1]

    def objective(p):
        return float(np.sum(ga * gb[np.ix_(p, p)]))

    def row_agreement(p):
        gp = gb[np.ix_(p, p)]
        return np.array([np.corrcoef(ga[i], gp[i])[0, 1] for i in range(k)])

    perm, best = start, objective(start)
    for s in range(restarts):
        p = quadratic_assignment(-ga, gb, method="faq", options=dict(P0=np.eye(k)[start] if s == 0 else "randomized", rng=s)).col_ind
        if objective(p) > best:
            perm, best = p, objective(p)
    for _ in range(seeded_rounds):  # keep the best-agreeing matches and solve again for the rest
        keep = np.argsort(-row_agreement(perm))[: int(seed_share * k)]
        tries = [quadratic_assignment(-ga, gb, method="faq", options=dict(
            partial_match=np.c_[keep, perm[keep]], P0="barycenter" if s == 0 else "randomized", rng=100 + s)).col_ind for s in range(5)]
        p = max(tries, key=objective)
        if objective(p) > best:
            perm, best = p, objective(p)

    # Signs: both models' axes already point to their skewed side. Nearly symmetric axes use the cross moments instead.
    cross_b = b.cross[np.ix_(perm, perm)]
    evidence = np.sum(a.cross * cross_b, axis=0)
    noise = np.sqrt(np.sum(cross_b**2, 0) * (15.0 / min(a.n, b.n)))
    unsure = (np.abs(a.skewness) < 0.2) | (np.abs(b.skewness[perm]) < 0.2)
    sign = np.where((np.abs(evidence) > 3 * noise) & unsure, np.sign(evidence), 1).astype(int)

    p = np.zeros((k, k), dtype=np.float32)
    p[perm, np.arange(k)] = sign
    return (b.rotation.T @ p @ a.rotation).astype(np.float32), float(np.mean(row_agreement(perm)))


# ---------------------------------------------------------------------------------------------- from matched axes to a rotation
def _unit(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-9)


def _polar(m, rtol=1e-7):
    """The closest (partial) isometry to m."""
    m = m.double()
    if m.shape[0] <= m.shape[1]:
        w, u = torch.linalg.eigh(m @ m.T)
        s = w.clamp_min(0).sqrt()
        keep = s > rtol * s.max()
        return ((u[:, keep] / s[keep]) @ (u[:, keep].T @ m)).float()
    w, v = torch.linalg.eigh(m.T @ m)
    s = w.clamp_min(0).sqrt()
    keep = s > rtol * s.max()
    return ((m @ v[:, keep] / s[keep]) @ v[:, keep].T).float()


def _mutual_nearest(p, q):
    s = _unit(p) @ _unit(q).T
    j = s.argmax(1)
    i = torch.arange(len(p), device=p.device)
    keep = s.argmax(0)[j] == i
    return i[keep], j[keep]


def _kmeans(x, k, seed, max_iter=200, tol=1e-4, chunk=8192):
    gen = torch.Generator(device=x.device).manual_seed(seed)
    n, sq = len(x), (x * x).sum(1)
    first = torch.randint(n, (1,), generator=gen, device=x.device)[0]
    chosen, d2 = [first], (sq - 2 * x @ x[first] + sq[first]).clamp_min(0)
    total = d2.sum()
    for _ in range(1, k):  # greedy k-means++
        r = torch.rand(2 + int(math.log(k)), generator=gen, device=x.device) * total
        cand = torch.searchsorted(torch.cumsum(d2, 0), r).clamp_max(n - 1)
        new = torch.minimum(d2[None], (sq[None] - 2 * x[cand] @ x.T + sq[cand][:, None]).clamp_min(0))
        totals = new.sum(1)
        b = totals.argmin()
        d2, total = new[b], totals[b]
        chosen.append(cand[b])
    centres, stop = x[torch.stack(chosen)].clone(), tol * x.var(0).mean()

    def assign():
        c2 = (centres * centres).sum(1)
        return torch.cat([(c2[None] - 2 * x[s:s + chunk] @ centres.T).argmin(1) for s in range(0, n, chunk)])

    for _ in range(max_iter):
        label = assign()
        count = torch.bincount(label, minlength=k).float()
        new = torch.zeros_like(centres).index_add_(0, label, x) / count.clamp_min(1)[:, None]
        new[count == 0] = centres[count == 0]
        shift = ((new - centres) ** 2).sum()
        centres = new
        if shift <= stop:
            break
    return assign()


def rough_rotations(xa, xb, seeds=(20, 21, 22), k=128):
    """A first rotation from A to B for each seed: own axes, matched by co-activation, carried to the full space through centroids.

    Returns {seed: (rotation (d_b, d_a), agreement)}. Each model's centroids are its own; nothing is paired.
    """
    wa, wb = fit_whitener(xa, k), fit_whitener(xb, k)
    matches = {s: match_axes(find_axes(xa, wa, s), find_axes(xb, wb, 100 + s)) for s in seeds}

    centroids = {}
    for side, x, w, offset in (("a", xa, wa, 0), ("b", xb, wb, 1000)):
        x = torch.as_tensor(x, dtype=torch.float32, device=DEVICE)
        white = (x - torch.as_tensor(w.mean, device=DEVICE)) @ torch.as_tensor(w.weights, device=DEVICE)
        raw = _unit(x - x.mean(0))
        for c in (200, 1000):
            label = _kmeans(white, c, offset)
            count = torch.bincount(label, minlength=c).float().clamp_min(1)[:, None]
            centroids[side, c] = [(torch.zeros(c, v.shape[1], dtype=torch.float64, device=DEVICE).index_add_(0, label, v.double()) / count).float()
                                  for v in (white, raw)]

    out = {}
    for s, (m, agreement) in matches.items():
        r = torch.as_tensor(m, device=DEVICE).T
        for c in (200, 1000):
            for _ in range(10):
                i, j = _mutual_nearest(centroids["a", c][0] @ r, centroids["b", c][0])
                if len(i) < 16:
                    break
                r = _polar(centroids["b", c][0][j].double().T @ centroids["a", c][0][i].double()).T
        i, j = _mutual_nearest(centroids["a", 1000][0] @ r, centroids["b", 1000][0])
        out[s] = (_polar(centroids["b", 1000][1][j].double().T @ centroids["a", 1000][1][i].double(), rtol=1e-6).cpu(), agreement)
    return out
