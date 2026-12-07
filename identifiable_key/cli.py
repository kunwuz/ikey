"""identifiable-key a.npy b.npy --out a_to_b.npz"""
import argparse

from . import align


def main():
    ap = argparse.ArgumentParser(description="Align two models' hidden states (.npy, one row per state) with no paired data.")
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--out", required=True, help=".npz file for the map from a to b")
    ap.add_argument("--n-fit", type=int, help="states per model to fit on (default: all but the 20,000 held out)")
    args = ap.parse_args()
    align(args.a, args.b, args.n_fit).save(args.out)
