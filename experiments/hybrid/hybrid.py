"""One language model made of two: the first blocks of model A, a rotation found without pairs, the last blocks of model B.

    python hybrid.py qwen7 mistral7 --map qwen7_to_mistral7.npz --test texts/test.jsonl      # next-token accuracy
    python hybrid.py qwen7 mistral7 --map qwen7_to_mistral7.npz --prompt "The capital of France is"

A reads the text in its own tokens. Its state at every token is mapped and written into B after block lb; B's blocks above lb and its
output layer predict the next token, in B's vocabulary. B itself never reads the text. Nothing is trained.

The two models cut text into different tokens, so the hybrid is scored where both have a token boundary at the same character. The target
there is B's next token, and B alone, reading its own tokens, is scored at the same places on the same targets.
"""
import argparse
import json
from typing import NamedTuple

import numpy as np
import torch
from texts import read_texts

from identifiable_key import Alignment
from identifiable_key.models import MODELS, capture, edit, load, start_token
from identifiable_key.refine import procrustes


class Hybrid:
    def __init__(self, front, back, layers=None, dtype=torch.float32):
        """`front`, `back`: names of models A and B. `layers`: (la, lb); A runs up to block la and B from block lb + 1."""
        self.la, self.lb = layers or (MODELS[front].layer, MODELS[back].layer)
        self.tok_a, self.a = load(front, dtype)
        self.a.model.layers = self.a.model.layers[:self.la]   # the rest of A is never used
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.tok_b, self.b = load(back, dtype)
        self.start_a, self.start_b = start_token(self.tok_a), start_token(self.tok_b)

    def front_states(self, ids):
        """A's states after block la."""
        with capture(self.a, self.la) as box:
            self.a.model(input_ids=ids, use_cache=False)
        return box["h"]

    def logits(self, ids, mapping):
        """B's predictions after each of A's tokens `ids` (batch, length; the first is A's start token)."""
        new = mapping(self.front_states(ids))

        def replace(h):
            h[:, 1:] = new[:, 1:].to(h.dtype)   # the first position keeps B's own state for its start token, a constant

        # B's lower blocks run on meaningless tokens: everything they compute, except at the first position, is overwritten.
        with edit(self.b, self.lb, replace):
            return self.b(input_ids=torch.full_like(ids, self.start_b), use_cache=False).logits

    @torch.no_grad()
    def generate(self, prompt, mapping, n=24):
        """Greedy continuation of `prompt`. After every new token of B the text so far is read again, in A's tokens."""
        ids_b = self.tok_b(prompt, add_special_tokens=False)["input_ids"]
        text = prompt
        for _ in range(n):
            ids_a = [self.start_a] + self.tok_a(text, add_special_tokens=False)["input_ids"]
            ids_b.append(int(self.logits(torch.tensor([ids_a], device=self.a.device), mapping)[0, -1].argmax()))
            text = self.tok_b.decode(ids_b)
        return text


# ---------------------------------------------------------------------------------------------- passages and where they are scored
class Passage(NamedTuple):
    a: list        # A's token ids, start token first
    b: list        # B's token ids, start token first
    shared: list   # (i, j): A's tokens up to position i and B's tokens up to position j end at the same character


def boundaries(tok, ids, text):
    """The number of characters after each token, or None if the tokens do not spell out `text` piece by piece."""
    out = []
    for i in range(1, len(ids) + 1):
        prefix = tok.decode(ids[:i])
        if not text.startswith(prefix):
            return None
        out.append(len(prefix))
    return out if out and out[-1] == len(text) else None


def read_passages(h, texts, n, tokens=48):
    """The first `n` plain-ASCII passages, cut to `tokens` of A's tokens (start token included), minus the few that B cannot spell out."""
    out, tried = [], 0
    for text in texts:
        a = h.tok_a(text, add_special_tokens=False)["input_ids"][: tokens - 1] if text.isascii() else []
        text = h.tok_a.decode(a)
        if len(a) < tokens - 1 or h.tok_a(text, add_special_tokens=False)["input_ids"] != a or boundaries(h.tok_a, a, text) is None:
            continue
        tried += 1
        b = h.tok_b(text, add_special_tokens=False)["input_ids"]
        ends_b = boundaries(h.tok_b, b, text)
        if ends_b is not None:
            j_of = {end: j for j, end in enumerate(ends_b, 1)}
            shared = [(i, j_of[end]) for i, end in enumerate(boundaries(h.tok_a, a, text), 1) if end in j_of]
            out.append(Passage([h.start_a] + a, [h.start_b] + b, shared))
        if tried == n:
            break
    return out


def targets(p):
    """(i, j, B's next token) for every place that is scored. The last token of the passage may be cut short, so it is never a target."""
    return [(i, j, p.b[j + 1]) for i, j in p.shared if j + 1 < len(p.b) - 1]


# ---------------------------------------------------------------------------------------------------------------------------- scoring
@torch.no_grad()
def hybrid_hits(h, passages, mapping, batch=16):
    """Correct predictions of the hybrid in each passage."""
    hits = []
    for c in range(0, len(passages), batch):
        group = passages[c:c + batch]
        top = h.logits(torch.tensor([p.a for p in group], device=h.a.device), mapping).argmax(-1).cpu()
        hits += [sum(int(row[i]) == t for i, _, t in targets(p)) for row, p in zip(top, group)]
    return np.array(hits)


@torch.no_grad()
def back_hits(h, passages):
    """Correct predictions of B alone, at the same places."""
    hits = []
    for p in passages:
        top = h.b(input_ids=torch.tensor([p.b], device=h.b.device), use_cache=False).logits[0].argmax(-1).cpu()
        hits.append(sum(int(top[j]) == t for _, j, t in targets(p)))
    return np.array(hits)


def random_rotation(m):
    """The same map with a random rotation."""
    d = max(m.R.shape)
    q, r = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(0), dtype=torch.float64))
    q = q * torch.sign(torch.diagonal(r))
    return Alignment(q[: m.R.shape[0], : m.R.shape[1]].float().numpy(), m.centre_a, m.centre_b, m.scale)


@torch.no_grad()
def paired_rotation(h, passages):
    """REFERENCE ONLY, this uses pairs: the best rotation given both models' states at the same places of the same texts."""
    xa, xb = [], []
    for p in passages:
        with capture(h.b, h.lb) as box:
            h.b.model(input_ids=torch.tensor([p.b], device=h.b.device), use_cache=False)
        xa.append(h.front_states(torch.tensor([p.a], device=h.a.device))[0, [i for i, _ in p.shared]])
        xb.append(box["h"][0, [j for _, j in p.shared]])
    R, ca, cb, scale, *_ = procrustes(torch.cat(xa), torch.cat(xb))
    return Alignment(*(v.cpu().numpy() for v in (R, ca, cb)), scale)


def interval(hits, counts, draws=1000):
    """95% bootstrap interval over passages."""
    rows = np.random.default_rng(0).integers(0, len(hits), (draws, len(hits)))
    return np.percentile(hits[rows].sum(1) / counts[rows].sum(1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("front", help="model A")
    ap.add_argument("back", help="model B")
    ap.add_argument("--map", required=True, help="pair-free map from A's states to B's (.npz)")
    ap.add_argument("--layers", type=int, nargs=2, metavar=("LA", "LB"), help="default: a third of the way up each model")
    ap.add_argument("--test", help="passages to score on (.txt or .jsonl)")
    ap.add_argument("--n", type=int, default=400, help="passages to score on")
    ap.add_argument("--paired", help="other passages, to fit the reference rotation that uses pairs")
    ap.add_argument("--out", help="write the accuracies to this .json file")
    ap.add_argument("--prompt", nargs="+", help="print the hybrid's continuations instead")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32", help="bfloat16 needs half the memory")
    a = ap.parse_args()
    if not (a.test or a.prompt):
        ap.error("give --test or --prompt")

    ours = Alignment.load(a.map)
    h = Hybrid(a.front, a.back, a.layers, getattr(torch, a.dtype))
    print(f"{a.front}, blocks 1 to {h.la} -> {a.back}, blocks {h.lb + 1} to {len(h.b.model.layers)}")
    for prompt in a.prompt or ():
        print(h.generate(prompt, ours))
    if not a.test:
        return

    passages = read_passages(h, read_texts(a.test), a.n)
    counts = np.array([len(targets(p)) for p in passages])
    hits = {f"{a.back} alone": back_hits(h, passages), "hybrid": hybrid_hits(h, passages, ours)}
    if a.paired:
        mapping = paired_rotation(h, read_passages(h, read_texts(a.paired), 400))
        hits["hybrid, rotation fitted with pairs"] = hybrid_hits(h, passages, mapping)
    hits["hybrid, random rotation"] = hybrid_hits(h, passages, random_rotation(ours))

    print(f"next-token accuracy at {counts.sum():,} places in {len(passages)} passages (95% interval)")
    result = dict(front=a.front, back=a.back, layers=[h.la, h.lb], passages=len(passages), places=int(counts.sum()), accuracy={})
    for name, x in hits.items():
        low, high = interval(x, counts)
        result["accuracy"][name] = [float(v) for v in (x.sum() / counts.sum(), low, high)]
        print(f"  {name:36s} {x.sum() / counts.sum():.3f}  [{low:.3f}, {high:.3f}]")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
