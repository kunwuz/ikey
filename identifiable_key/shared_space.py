"""One rotation per model, into a space shared by all of them, from pairwise alignments that were themselves found without pairs."""
import numpy as np
import torch

from .align import TRUST, Alignment

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _polar(m):
    u, _, vh = torch.linalg.svd(m.double(), full_matrices=False)
    return (u @ vh).float()


def shared_space(maps, rounds=10):
    """maps: {(a, b): Alignment} for ordered pairs of model names. Returns {model: U}, U of shape (d_model, k), U U^T = I.

    U_b U_a^T approximates every trusted rotation from a to b. Alignments below the pass line are ignored, which is why a pair
    whose direct fit failed can still be connected, through the other models.
    """
    R = {k: torch.as_tensor(m.R, dtype=torch.float32, device=DEVICE) for k, m in maps.items()}
    ok = {k for k, m in maps.items() if m.score >= TRUST}
    names = sorted({n for k in maps for n in k})
    dim = {}
    for (a, b), r in R.items():
        dim[b], dim[a] = r.shape
    k = max(dim.values())
    mean_score = {n: np.mean([m.score for key, m in maps.items() if n in key]) for n in names}
    hub = max((n for n in names if dim[n] == k), key=lambda n: mean_score[n])

    U = {hub: torch.eye(k, device=DEVICE)}
    gen = torch.Generator().manual_seed(0)
    for n in names:
        if n != hub:
            U[n] = R[hub, n].clone() if (hub, n) in ok else R[n, hub].T.clone() if (n, hub) in ok else _polar(torch.randn(dim[n], k, generator=gen)).to(DEVICE)
    for _ in range(rounds):
        for n in names:
            m = sum((R[o, n] @ U[o] for o in names if (o, n) in ok), torch.zeros(dim[n], k, device=DEVICE))
            m = m + sum((R[n, o].T @ U[o] for o in names if (n, o) in ok), torch.zeros_like(m))
            if bool(m.any()):
                U[n] = _polar(m)
    return {n: u.cpu().numpy() for n, u in U.items()}


def through(U, a, b, direct):
    """The map from a to b through the shared space. Centres and scale are those of `direct`."""
    R = _polar(torch.as_tensor(U[b]) @ torch.as_tensor(U[a]).T).numpy()
    return Alignment(R, direct.centre_a, direct.centre_b, direct.scale, info=dict(route="shared space"))
