"""Align two models' hidden states with no paired data."""
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from . import refine as rf
from .axes import rough_rotations
from .refine import COARSE, DEVICE, FINE, RECOVERABLE, Clouds, State

TRUST = 0.25   # a map whose held-out rate reaches this is accepted without trying another route


@dataclass
class Alignment:
    """y = centre_b + scale * R (x - centre_a) takes model A's states to model B's."""
    R: np.ndarray
    centre_a: np.ndarray
    centre_b: np.ndarray
    scale: float
    score: float = float("nan")
    info: dict = field(default_factory=dict)

    def __call__(self, x):
        """Map states of model A, (..., d_a), into model B's space. Takes and returns NumPy arrays or torch tensors."""
        if isinstance(x, torch.Tensor):
            R, a, b = (torch.as_tensor(v, dtype=torch.float32, device=x.device) for v in (self.R, self.centre_a, self.centre_b))
            return (b + self.scale * (x.float() - a) @ R.T).to(x.dtype)
        return self.centre_b + self.scale * (x - self.centre_a) @ self.R.T

    def direction(self, v):
        """Rotate a direction (a feature, a steering vector) from model A into model B. Length is kept up to the scale."""
        return self.scale * v @ (torch.as_tensor(self.R, dtype=v.dtype, device=v.device).T if isinstance(v, torch.Tensor) else self.R.T)

    @property
    def trusted(self):
        """Whether the score reaches the pass line. It is calibrated on name states; see the README for other kinds."""
        return self.score >= TRUST

    def inverse(self):
        return Alignment(self.R.T, self.centre_b, self.centre_a, 1 / self.scale, self.score, dict(self.info, inverted=True))

    def save(self, path):
        np.savez(path, R=self.R.astype(np.float16), muA=self.centre_a, muB=self.centre_b, s=self.scale, score=self.score)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["R"].astype(np.float32), z["muA"], z["muB"], float(z["s"]), float(z["score"]) if "score" in z else float("nan"))


def _load(x, start, stop):
    x = np.load(x, mmap_mode="r") if isinstance(x, (str, bytes)) or hasattr(x, "__fspath__") else x
    out = torch.empty((stop - start, x.shape[1]), dtype=rf.STORE, device=DEVICE)
    for c in range(start, stop, 65536):
        e = min(c + 65536, stop)
        out[c - start:e - start] = torch.as_tensor(np.asarray(x[c:e], dtype=np.float32), device=DEVICE).to(rf.STORE)
    if not bool(torch.isfinite(out.sum(1, dtype=torch.float32)).all()):
        raise ValueError("some hidden states are not finite numbers; in half precision a model's states can overflow")
    return out


def _find_map(p, ca, cb, scale, seeds, log):
    """Rough rotation from the two models' own axes, then sharpen. Other starts are tried only if the first is not good enough."""
    n = min(100_000, p.na, p.nb)
    rough = rough_rotations(p.xa[:n].float().cpu().numpy(), p.xb[:n].float().cpu().numpy(), seeds)
    order = sorted(rough, key=lambda s: -rough[s][1])
    first = max(rough, key=lambda s: round(rough[s][1], 4))
    R0, va = rough[first][0].to(DEVICE), rf.top_axes(p.xa, ca, min(256, p.da))
    start = State(R0, ca, cb, scale, va)
    best, route = (round(rf.found_rate(p, R0, ca, cb), 4), start), "axes"
    log(f"own axes matched: {best[0]:.1%} of held-out states find each other")

    def attempt(name, st, clusters):
        nonlocal best, route
        got = rf.refine(p, st, clusters, log=log)
        log(f"{name}: {max(got[0], 0):.1%}")
        if got[0] > best[0]:
            best, route = got, name

    attempt("sharpened", start, FINE)
    for s in order:
        if best[0] >= TRUST:
            return best, route
        try:
            attempt(f"restart {s}", rf.restart(p, rough[s][0].to(DEVICE), ca, cb, scale), COARSE + FINE)
        except RECOVERABLE as e:
            log(f"restart {s} failed: {str(e)[:80]}")
    if best[0] < TRUST:   # last resort: principal axes in order of variance, signs from skewness
        try:
            k = min(128, p.da, p.db)
            u, v = va[:, :k], rf.top_axes(p.xb, cb, k)
            third = lambda x, c, m: sum((((y - c) @ m) ** 3).sum(0) for y in rf.chunks(x))
            R = (v * (torch.sign(third(p.xa, ca, u)) * torch.sign(third(p.xb, cb, v)))) @ u.T
            attempt("principal axes", rf.restart(p, R, ca, cb, scale), COARSE + FINE)
        except RECOVERABLE as e:
            log(f"principal axes failed: {str(e)[:80]}")
    return best, route


def align(a, b, n_fit=None, seeds=(20, 21, 22), verbose=True):
    """Find the map from model A's hidden states to model B's, with no paired data.

    a, b: (n, d) arrays, memory maps or paths to .npy files. One row per hidden state, each from that model's own inputs. Rows of
        `a` and `b` need not correspond, and nothing is assumed about which inputs, if any, the two models share. Rows should be in
        random order. About 100,000 states per model is a good amount.
    n_fit: states per model used for fitting. 20,000 more are held out to measure progress. Default: all that are available.

    Returns an `Alignment`. Its `score` is a label-free confidence between 0 and 1; `trusted` says whether it passes.
    """
    t0, log = time.time(), (lambda *x: print(f"[{time.time() - t0:4.0f}s]", *x, flush=True)) if verbose else (lambda *_: None)
    length = lambda x: len(np.load(x, mmap_mode="r")) if isinstance(x, (str, bytes)) or hasattr(x, "__fspath__") else len(x)
    la, lb = length(a), length(b)
    n_fit = n_fit or min(la, lb) - 20_000
    if n_fit < 5_000 or min(la, lb) < n_fit + 20_000:
        raise ValueError(f"need n_fit >= 5,000 and 20,000 more states per model to hold out; got {la:,} and {lb:,} with n_fit = {n_fit:,}")

    # A few models emit a small share of giant states that would distort any fit, so each model's outliers are dropped first.
    fit_a, fit_b = _load(a, 0, n_fit), _load(b, 0, n_fit)
    (ma, ta), (mb, tb) = rf.typical_norm(fit_a), rf.typical_norm(fit_b)
    held = lambda x, m, t, n: (lambda h: h[(h - m).norm(dim=1) < 3 * t])(_load(x, n_fit, n_fit + n).float())
    xa, xb = fit_a[rf.centred_norms(fit_a, ma) < 3 * ta], fit_b[rf.centred_norms(fit_b, mb) < 3 * tb]
    del fit_a, fit_b
    full = Clouds(xa, xb, held(a, ma, ta, 10_000), held(b, mb, tb, 20_000))
    ca, cb = rf.mean(full.xa), rf.mean(full.xb)
    rms = lambda x, c: float((rf.centred_norms(x, c) ** 2).mean().sqrt())
    scale = rms(full.xb, cb) / rms(full.xa, ca)
    log(f"aligning {full.na:,} states of width {full.da} with {full.nb:,} of width {full.db}")

    # The search runs on at most 100,000 states per model; the result is then sharpened on all of them.
    p = full if max(full.na, full.nb) <= 100_000 else Clouds(full.xa[:100_000], full.xb[:100_000], full.held_a, full.held_b)
    best, route = _find_map(p, ca, cb, scale, seeds, log)

    if best[0] < TRUST:   # convergence is not symmetric: try B to A, and turn the result around
        held_a = held(a, ma, ta, 20_000)
        if len(held_a) >= 12_000:
            log("trying the opposite direction")
            back, _ = _find_map(Clouds(p.xb, p.xa, p.held_b[:10_000], held_a), cb, ca, 1 / scale, seeds, log)
            st = back[1]
            turned = State(st.R.T.contiguous(), st.centre_b, st.centre_a, 1 / st.scale, rf.top_axes(p.xa, ca, min(256, p.da)))
            for got in ((round(rf.found_rate(p, *turned[:3]), 4), turned), rf.refine(p, turned, FINE, log=log)):
                if got[0] > best[0]:
                    best, route = got, "opposite direction"
    if p is not full:
        got = rf.refine(full, best[1], FINE, max_rounds=10, patience=2, log=log)
        if got[0] > best[0]:
            best = got

    st = best[1]
    score = round(rf.confidence(full, *st[:3]), 4)
    cpu = lambda t: t.cpu().numpy()
    out = Alignment(cpu(st.R), cpu(st.centre_a), cpu(st.centre_b), st.scale, score,
                    dict(route=route, found_rate=best[0], n_fit=n_fit, kept=(full.na, full.nb), seconds=round(time.time() - t0)))
    log(f"done: score {score:.3f} ({'passes' if out.trusted else 'below'} the line of {TRUST})")
    return out
