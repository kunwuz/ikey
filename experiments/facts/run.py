"""Every model into every other, with no paired data. See README.md.

    python run.py names  MODEL                 the model writes its own names, and reads them
    python run.py facts  MODEL                 what the model knows (for scoring only)
    python run.py fit    RECIPIENT             align every other model with this one
    python run.py shared                       one rotation per model, from the fitted maps
    python run.py score  RECIPIENT [--maps shared]
    python run.py disjoint A B                 align A with B after removing every name that both wrote
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

from identifiable_key import Alignment, align, names, shared_space
from identifiable_key.models import MODELS, load
from identifiable_key.shared_space import through

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import facts as ft  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("do", choices=["names", "facts", "fit", "shared", "score", "disjoint"])
ap.add_argument("models", nargs="*")
ap.add_argument("--data", default="data"); ap.add_argument("--maps", default="maps"); ap.add_argument("--out", default="out")
ap.add_argument("--n-fit", type=int, default=360_000); ap.add_argument("--seed", type=int, default=0, help="seed of the name lists")
ap.add_argument("--only", nargs="*", default=list(MODELS), help="use these models instead of all ten")
a = ap.parse_args()


def folder(m):
    return f"{a.data}/{m}"


def states(m):
    return f"{folder(m)}/names.npy"


def others(m):
    return [o for o in a.only if o != m]


if a.do == "names":
    import torch
    for m in a.models:
        os.makedirs(folder(m), exist_ok=True)
        tok, model = load(m, torch.bfloat16)
        written = names.write_names(tok, model, exclude=[f["subject"] for f in ft.load_facts(f"{a.data}/counterfact.json")], seed=a.seed)
        del model
        written = [written[i] for i in np.random.default_rng(22 + a.seed).permutation(len(written))]
        open(f"{folder(m)}/names.txt", "w", encoding="utf-8").write("\n".join(written) + "\n")
        tok, model = load(m)
        names.read_names(tok, model, written, MODELS[m].layer, states(m))

elif a.do == "facts":
    for m in a.models:
        ft.prepare(m, MODELS[m].layer, folder(m))

elif a.do == "fit":
    os.makedirs(a.maps, exist_ok=True)
    for b in a.models:
        for o in others(b):
            if not os.path.exists(f"{a.maps}/{o}_to_{b}.npz"):
                align(states(o), states(b), a.n_fit).save(f"{a.maps}/{o}_to_{b}.npz")

elif a.do == "shared":
    maps = {tuple(os.path.basename(f)[:-4].split("_to_")): Alignment.load(f) for f in glob.glob(f"{a.maps}/*_to_*.npz")}
    U = shared_space(maps)
    os.makedirs("shared", exist_ok=True)
    for (m, n), direct in maps.items():
        through(U, m, n, direct).save(f"shared/{m}_to_{n}.npz")
    np.savez("shared/rotations.npz", **U)

elif a.do == "score":
    os.makedirs(a.out, exist_ok=True)
    for b in a.models:
        tok, model = load(b)
        with open(f"{a.out}/{os.path.basename(a.maps)}_into_{b}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["donor", "recipient", "ours", "with_pairs", "random", "ratio", "score"])
            for o in others(b):
                path = f"{a.maps}/{o}_to_{b}.npz"
                if not os.path.exists(path):
                    continue
                pair, ours = ft.Pair(folder(o), folder(b)), Alignment.load(path)
                ref = ft.paired_reference(pair, states(o), states(b))
                t = ft.transfer(tok, model, MODELS[b].layer, pair, dict(ours=ours, with_pairs=ref, random=ft.random_reference(ref)))
                row = [o, b, *(f"{t[k]:.4f}" for k in ("ours", "with_pairs", "random")), f"{t['ours'] / t['with_pairs']:.3f}", f"{ours.score:.4f}"]
                w.writerow(row); f.flush()
                print(*row)
        del model

elif a.do == "disjoint":
    m, n = a.models
    lists = [[" ".join(s.casefold().split()) for s in open(f"{folder(x)}/names.txt", encoding="utf-8").read().splitlines()] for x in (m, n)]
    both = set(lists[0]) & set(lists[1])
    x = [np.load(states(k), mmap_mode="r")[[i for i, s in enumerate(l[: len(np.load(states(k), mmap_mode='r'))]) if s not in both]]
         for k, l in zip((m, n), lists)]
    print(f"removed {len(both):,} names that both models wrote")
    os.makedirs("disjoint", exist_ok=True)
    align(*x, n_fit=min(a.n_fit, 250_000)).save(f"disjoint/{m}_to_{n}.npz")
