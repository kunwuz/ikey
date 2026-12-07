"""Align two small models on your own machine, then swap a fact. About an hour on one GPU, most of it spent writing names.

    pip install -e ".[models]"
    python examples/quickstart.py
"""
import os

import torch

from identifiable_key import Alignment, align, names
from identifiable_key.models import MODELS, capture, edit, encode_name, load

A, B, N = "qwen15", "qwen7", 120_000
os.makedirs("data", exist_ok=True)

# 1. Each model writes its own names and reads them. Neither sees the other's.
for m in (A, B):
    if not os.path.exists(f"data/{m}.npy"):
        tok, model = load(m, torch.bfloat16)
        names.read_names(tok, model, names.write_names(tok, model, N), MODELS[m].layer, f"data/{m}.npy")
        del model

# 2. Align them. No pairs, no training.
if not os.path.exists("data/map.npz"):
    align(f"data/{A}.npy", f"data/{B}.npy").save("data/map.npz")
to_b = Alignment.load("data/map.npz")
print(f"score {to_b.score:.2f}")

# 3. Give B what A thinks of as France.
sentence = "The capital of {} is the city of"
end = lambda s: sentence.index("{}") + len(s)
tok, model = load(A)
ids, pos = encode_name(tok, sentence.format("France"), end("France"))
with torch.no_grad(), capture(model, MODELS[A].layer) as box:
    model(torch.tensor([ids], device=model.device))
france = box["h"][0, pos]
del model

tok, model = load(B)
ids, pos = encode_name(tok, sentence.format("Germany"), end("Germany"))
ids = torch.tensor([ids], device=model.device)


def put(h):
    h[0, pos] = to_b(france).to(h.dtype)


with torch.no_grad():
    print("before:", tok.decode(model(ids).logits[0, -1].argmax()))
    with edit(model, MODELS[B].layer, put):
        print("after: ", tok.decode(model(ids).logits[0, -1].argmax()))
