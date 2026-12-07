"""Step 3: sharpen a rough rotation using the two unpaired clouds.

Map the first cloud with the current rotation, let states that find each other vote (as whole clusters first, then one by one),
solve for the rotation in closed form, and repeat. Progress is measured on held-out states, with no labels and no pairs.

A map is y = centre_b + scale * R (x - centre_a), with R of shape (d_b, d_a).
"""
from typing import NamedTuple

import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
LINALG = "cuda" if DEVICE == "cuda" else "cpu"                    # float64 work
STORE = torch.float16 if DEVICE == "cuda" else torch.float32      # how large clouds are kept in memory
CHUNK = 32768
FINE = (4096, 16384)                                              # clusters, then single states
COARSE = (4, 16, 64, 256, 1024)
RECOVERABLE = (RuntimeError, FloatingPointError, ValueError, IndexError)


class State(NamedTuple):
    R: torch.Tensor
    centre_a: torch.Tensor
    centre_b: torch.Tensor
    scale: float
    dirs: torch.Tensor   # (d_a, r): the directions trusted so far


class Clouds:
    """The two clouds being aligned (x*) and the held-out states that measure progress (held_*)."""

    def __init__(self, xa, xb, held_a, held_b):
        self.xa, self.xb, self.held_a, self.held_b = xa, xb, held_a, held_b
        self.na, self.nb, self.da, self.db = len(xa), len(xb), xa.shape[1], xb.shape[1]
        self.weight = torch.cat([torch.full((n,), 0.5 / n, device=DEVICE) for n in (self.na, self.nb)])


def unit(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-9)


def chunks(x):
    return (x[c:c + CHUNK].float() for c in range(0, len(x), CHUNK))


def mean(x):
    return (sum(y.to(LINALG).double().sum(0) for y in chunks(x)) / len(x)).float().to(DEVICE)


def centred_norms(x, m):
    return torch.cat([(y - m).norm(dim=1) for y in chunks(x)])


def top_axes(x, m, r):
    cov = torch.zeros((x.shape[1],) * 2, dtype=torch.float64, device=LINALG)
    for y in chunks(x):
        y = (y - m).to(LINALG).double()
        cov += y.T @ y
    return torch.linalg.eigh(cov / (len(x) - 1))[1].flip(1)[:, :r].float().to(DEVICE)


def project(x, centre, m):
    return torch.cat([(y - centre) @ m for y in chunks(x)])


def typical_norm(x, c=3.0):
    """A robust centre and typical distance from it. States at `c` times that distance or more are treated as outliers."""
    m = mean(x)
    norms = centred_norms(x, m)
    keep = norms < c * norms.median()
    m = mean(x[keep])
    return m, float(centred_norms(x, m)[keep].median())


# ------------------------------------------------------------------------------------------------------ mutual nearest neighbours
def _mutual_cosine(y, h):
    """For each row of y: is it mutually nearest (by cosine) with a row of h, and how close is its nearest?"""
    value = torch.empty(len(y), device=DEVICE)
    arg = torch.empty(len(y), dtype=torch.long, device=DEVICE)
    col_v = torch.full((len(h),), -2.0, device=DEVICE)
    col_i = torch.zeros(len(h), dtype=torch.long, device=DEVICE)
    for c in range(0, len(y), 2000):
        s = y[c:c + 2000] @ h.T
        value[c:c + 2000], arg[c:c + 2000] = s.max(1)
        v, i = s.max(0)
        up = v > col_v
        col_v[up], col_i[up] = v[up], i[up] + c
    return col_i[arg] == torch.arange(len(y), device=DEVICE), value


def found_rate(p, R, centre_a, centre_b):
    """Share of held-out states that find, and are found by, a held-out state of the other model."""
    return float(_mutual_cosine(unit((p.held_a - centre_a) @ R.T), unit(p.held_b - centre_b))[0].float().mean())


def confidence(p, R, centre_a, centre_b, quantile=0.999):
    """The score reported to the user: `found_rate`, counting only matches closer than a random rotation produces by chance."""
    h, d, chance = unit(p.held_b - centre_b), max(p.da, p.db), []
    for s in range(3):
        q, r = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(900 + s), dtype=torch.float64))
        q = (q * torch.sign(torch.diagonal(r)))[:p.db, :p.da].float().to(DEVICE)
        m, v = _mutual_cosine(unit((p.held_a - centre_a) @ q.T), h)
        chance.append(v[m])
    m, v = _mutual_cosine(unit((p.held_a - centre_a) @ R.T), h)
    return float((m & (v > torch.cat(chance).quantile(quantile))).float().mean())


def _mutual_pairs(za, zb):
    step = max(64, min(4096, int(1.5e9 // (4 * len(zb)))))
    sq, nearest = (zb * zb).sum(1), torch.empty(len(za), dtype=torch.long, device=DEVICE)
    col_v = torch.full((len(zb),), float("inf"), device=DEVICE)
    col_i = torch.zeros(len(zb), dtype=torch.long, device=DEVICE)
    for c in range(0, len(za), step):
        dist = sq[None] - 2 * za[c:c + step] @ zb.T + (za[c:c + step] ** 2).sum(1)[:, None]
        nearest[c:c + step] = dist.argmin(1)
        v, i = dist.min(0)
        up = v < col_v
        col_v[up], col_i[up] = v[up], i[up] + c
    i = torch.arange(len(za), device=DEVICE)
    keep = col_i[nearest] == i
    return i[keep], nearest[keep]


# ---------------------------------------------------------------------------------------------------------- closed-form rotations
def procrustes(a, b, w=None):
    """Best rotation, centres and scale taking rows of a to rows of b. Also how well each direction agrees, best first."""
    w = torch.ones(len(a), device=DEVICE) if w is None else w
    w = w / w.sum()
    ca, cb = (w[:, None] * a).sum(0), (w[:, None] * b).sum(0)
    da = ((a - ca) * w.sqrt()[:, None]).to(LINALG).double()
    db = ((b - cb) * w.sqrt()[:, None]).to(LINALG).double()
    if len(da) < 2000:
        qa, ra = torch.linalg.qr(da.T)
        qb, rb = torch.linalg.qr(db.T)
        u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
        u, vh = qb @ u, vh @ qa.T
    else:
        u, s, vh = torch.linalg.svd(db.T @ da, full_matrices=False)
    keep = s > 1e-6 * s[0]
    u, s, vh = u[:, keep], s[keep], vh[keep]
    agree = s / ((da @ vh.T).norm(dim=0) * (db @ u).norm(dim=0)).clamp_min(1e-30)
    scale = float((db**2).sum().sqrt() / (da**2).sum().sqrt())
    return (u @ vh).float().to(DEVICE), ca, cb, scale, agree.float().to(DEVICE), vh.T.float().to(DEVICE)


def _procrustes_rows(p, i, j, step=16384):
    """`procrustes` on rows i of cloud A and j of cloud B, without holding them all in memory."""
    if len(i) < min(p.da, p.db) // 2:
        return procrustes(p.xa[i].float(), p.xb[j].float())

    def zeros(*shape):
        return torch.zeros(shape, dtype=torch.float64, device=LINALG)

    sa, sb, aa, bb, ba, n = zeros(p.da), zeros(p.db), zeros(p.da, p.da), zeros(p.db, p.db), zeros(p.db, p.da), float(len(i))
    for c in range(0, len(i), step):
        a = p.xa[i[c:c + step]].float().to(LINALG).double()
        b = p.xb[j[c:c + step]].float().to(LINALG).double()
        sa += a.sum(0); sb += b.sum(0); aa += a.T @ a; bb += b.T @ b; ba += b.T @ a
    ca, cb = sa / n, sb / n
    aa, bb, ba = aa / n - torch.outer(ca, ca), bb / n - torch.outer(cb, cb), ba / n - torch.outer(cb, ca)
    u, s, vh = torch.linalg.svd(ba, full_matrices=False)
    keep = s > 1e-6 * s[0]
    u, s, vh = u[:, keep], s[keep], vh[keep]
    spread = ((vh @ aa) * vh).sum(1).clamp_min(0).sqrt() * ((u.T @ bb) * u.T).sum(1).clamp_min(0).sqrt()
    scale = float((torch.trace(bb) / torch.trace(aa)).sqrt())
    to = lambda t: t.float().to(DEVICE)
    return to(u @ vh), to(ca), to(cb), scale, to(s / spread.clamp_min(1e-30)), to(vh.T)


def _trusted(agree, v, n_pairs, r_in, floor=0.8):
    """The directions on which the current pairs agree; never fewer than before, if there are enough pairs."""
    if v.shape[1] == 0 or not bool(torch.isfinite(agree).all()):
        raise FloatingPointError("degenerate fit")
    cap = max(1, min(int(0.5 * n_pairs), len(agree)))
    sel = torch.where(agree >= floor)[0][:cap]
    if len(sel) < min(r_in, cap):
        sel = torch.sort(torch.argsort(agree, descending=True)[: min(r_in, cap)])[0]
    return v[:, sel]


# ------------------------------------------------------------------------------------------------------------- one round, and many
def _kmeans(z, w, k, seed, iters=15):
    gen, n = torch.Generator().manual_seed(seed), len(z)
    wc = w.detach().cpu().double()
    if not bool(torch.isfinite(z).all()) or k > n:
        raise ValueError("cannot cluster")
    if k <= 2048:
        sq, c = (z * z).sum(1), torch.empty((k, z.shape[1]), device=DEVICE)
        c[0] = z[int(torch.multinomial(wc, 1, generator=gen)[0])]
        near = (sq - 2 * z @ c[0] + c[0] @ c[0]).clamp_min(0)
        for m in range(1, k):
            prob = (w * near).detach().cpu().double()
            prob = prob if float(prob.sum()) > 0 else wc.clone()
            c[m] = z[int(torch.multinomial(prob / prob.sum(), 1, generator=gen)[0])]
            near = torch.minimum(near, (sq - 2 * z @ c[m] + c[m] @ c[m]).clamp_min(0))
    else:
        c = z[torch.multinomial(wc, k, replacement=False, generator=gen).to(DEVICE)].clone()

    def assign():
        sq = (c * c).sum(1)
        return torch.cat([(sq[None] - 2 * z[s:s + 8192] @ c.T).argmin(1) for s in range(0, n, 8192)])

    for _ in range(iters):
        label = assign()
        mass = torch.zeros(k, device=DEVICE).index_add_(0, label, w)
        total = torch.zeros((k, z.shape[1]), device=DEVICE).index_add_(0, label, z * w[:, None])
        c[mass > 0] = total[mass > 0] / mass[mass > 0, None]
    return assign()


def _cluster_sums(x, label, k):
    out = torch.zeros((k, x.shape[1]), device=DEVICE)
    for c in range(0, len(x), CHUNK):
        out.index_add_(0, label[c:c + CHUNK], x[c:c + CHUNK].float())
    return out


def refine_once(p, st, clusters, seed):
    """One round. With `clusters`, clusters of the joint cloud are paired; with None, states that are each other's nearest."""
    za, zb = project(p.xa, st.centre_a, st.scale * st.dirs), project(p.xb, st.centre_b, st.R @ st.dirs)
    if clusters:
        label = _kmeans(torch.cat([za, zb]), p.weight, clusters, seed)
        la, lb = label[:p.na], label[p.na:]
        na, nb = (torch.bincount(l, minlength=clusters).float() for l in (la, lb))
        keep = (na >= 2) & (nb >= 2)
        n_pairs = int(keep.sum())
        if n_pairs < 3:
            raise ValueError("too few shared clusters")
        fit = procrustes(_cluster_sums(p.xa, la, clusters)[keep] / na[keep, None], _cluster_sums(p.xb, lb, clusters)[keep] / nb[keep, None],
                         torch.minimum(na[keep] / p.na, nb[keep] / p.nb))
    else:
        i, j = _mutual_pairs(za, zb)
        n_pairs = len(i)
        fit = _procrustes_rows(p, i, j)
    R, ca, cb, scale, agree, v = fit
    new = State(R, ca, cb, scale, _trusted(agree, v, n_pairs, za.shape[1]))
    rate = round(found_rate(p, R, ca, cb), 4)
    if not (bool(torch.isfinite(R).all()) and np.isfinite(scale) and np.isfinite(rate)):
        raise FloatingPointError("non-finite map")
    return new, rate


def refine(p, st, clusters, max_rounds=40, patience=4, log=lambda *_: None):
    """Cluster rounds, then nearest-neighbour rounds until the held-out rate stops climbing. Returns (best rate, best state)."""
    best, history, n = (-1.0, None), [], 0
    for k in list(clusters) + [None] * max_rounds:
        try:
            st, rate = refine_once(p, st, k, 100 + n)
        except RECOVERABLE as e:
            log(f"  round {n} stopped: {str(e)[:80]}")
            break
        n += 1
        history.append(rate)
        if rate > best[0]:
            best = (rate, st)
        if k is None:
            rounds = n - len(clusters)
            if rounds >= patience and history[-1] <= history[-1 - patience] + 1e-3:
                break
    return best


def restart(p, R, ca, cb, scale):
    """A fresh start from a rough rotation: one round of mutual nearest neighbours, keeping only its 16 surest directions."""
    if p.na * p.da <= 5e8:
        za, zb = project(p.xa, ca, scale * torch.eye(p.da, device=DEVICE)), project(p.xb, cb, R)
    else:
        v = top_axes(p.xa, ca, 512)
        za, zb = project(p.xa, ca, scale * v), project(p.xb, cb, R @ v)
    R, a, b, s, agree, v = _procrustes_rows(p, *_mutual_pairs(za, zb))
    sel = torch.where(agree >= 0.8)[0][:16]
    return State(R, a, b, s, v[:, sel if len(sel) else torch.arange(1, device=DEVICE)])
