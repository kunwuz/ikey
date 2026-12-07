"""Hidden states of one model at random token positions of its own text: what `identifiable_key.align` needs.

    python states.py qwen7 texts/qwen7.jsonl --out qwen7.npy

The first position is never used: whatever the text, it holds the model's state for its start token.
"""
import argparse

import numpy as np
import torch
from texts import read_texts

from identifiable_key.models import MODELS, capture, load, start_token


@torch.no_grad()
def token_states(tok, model, layer, texts, n=20_000, per_passage=7, tokens=48, batch=64):
    """(n * per_passage, d) float16 states after block `layer`, in random order. Each passage is cut to `tokens` tokens, start token
    included; shorter ones are skipped."""
    model.model.layers = model.model.layers[:layer]   # the blocks above are not needed
    seqs = []
    for text in texts:
        ids = [start_token(tok)] + tok(text, add_special_tokens=False)["input_ids"][: tokens - 1]
        if len(ids) == tokens:
            seqs.append(ids)
        if len(seqs) == n:
            break
    gen, out = torch.Generator().manual_seed(0), []
    with capture(model, layer) as box:
        for c in range(0, len(seqs), batch):
            ids = torch.tensor(seqs[c:c + batch], device=model.device)
            model.model(input_ids=ids, use_cache=False)
            for h in box["h"]:
                out.append(h[(torch.randperm(tokens - 1, generator=gen)[:per_passage] + 1).to(h.device)].cpu().numpy().astype(np.float16))
    out = np.concatenate(out)
    return out[torch.randperm(len(out), generator=gen).numpy()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help=f"one of {', '.join(MODELS)}, or a Hugging Face id")
    ap.add_argument("texts", help=".txt (a passage per line) or .jsonl. Give every model different texts")
    ap.add_argument("--out", required=True, help=".npy")
    ap.add_argument("--layer", type=int, help="states after this block (default: a third of the way up)")
    ap.add_argument("--n", type=int, default=20_000, help="passages")
    ap.add_argument("--per-passage", type=int, default=7, help="states per passage")
    a = ap.parse_args()
    tok, model = load(a.model)
    layer = a.layer or (MODELS[a.model].layer if a.model in MODELS else round(len(model.model.layers) / 3))
    x = token_states(tok, model, layer, read_texts(a.texts), a.n, a.per_passage)
    np.save(a.out, x)
    print(f"{a.out}: {len(x):,} states after block {layer}, width {x.shape[1]}")


if __name__ == "__main__":
    main()
