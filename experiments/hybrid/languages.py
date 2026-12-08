"""Can a model read a language it barely knows, if it is given the lower layers of a model that knows it?

    python languages.py qwen7 mistral7 --map qwen7_to_mistral7.npz

The models see five examples such as "ฝรั่งเศส = Paris", then the name of another country, and have to write its capital in English. The
names, in ten languages that do not use the Latin alphabet, are in languages.json (from Unicode's CLDR). The map is the one that hybrid.py
uses: it was fitted without pairs, on English text.
"""
import argparse
import json
import os
import random

import torch
from hybrid import Hybrid, random_rotation

from identifiable_key import Alignment


@torch.no_grad()
def right(next_token, tok, answers, n=6):
    """Does the greedy continuation start with one of `answers`? next_token(tokens so far) gives the next token."""
    new = []
    for _ in range(n):
        new.append(next_token(new))
        text = tok.decode(new).strip().lower()
        if any(text.startswith(a.lower()) for a in answers):
            return True
        if text and not any(a.lower().startswith(text) for a in answers):
            return False
    return False


def alone(model, tok, start, prompt):
    ids = [start] + tok(prompt, add_special_tokens=False)["input_ids"]
    return lambda new: int(model(torch.tensor([ids + new], device=model.device), use_cache=False).logits[0, -1].argmax())


def joined(h, mapping, prompt):
    def next_token(new):
        text = prompt + (" " + h.tok_b.decode(new).strip() if new else "")
        ids = [h.start_a] + h.tok_a(text, add_special_tokens=False)["input_ids"]
        return int(h.logits(torch.tensor([ids], device=h.a.device), mapping)[0, -1].argmax())
    return next_token


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("front", help="the model whose lower layers are used")
    ap.add_argument("back", help="the model whose upper layers are used")
    ap.add_argument("--map", required=True)
    ap.add_argument("--layers", type=int, nargs=2, metavar=("LA", "LB"))
    ap.add_argument("--language", nargs="+", help="default: all ten")
    ap.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    a = ap.parse_args()

    ours = Alignment.load(a.map)
    fake = random_rotation(ours)
    h = Hybrid(a.front, a.back, a.layers, getattr(torch, a.dtype))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "languages.json"), encoding="utf-8") as f:
        data = json.load(f)
    print(f"{'capitals right':16s}{a.back + ' alone':>18s}{'joined':>10s}{'random':>10s}")
    for language in a.language or data:
        items, rng, hits = data[language], random.Random(1), []
        for i, (country, _, answers) in enumerate(items):
            examples = rng.sample(items[:i] + items[i + 1:], 5)
            prompt = "\n".join(f"{c} = {capital}" for c, capital, _ in examples) + f"\n{country} ="
            hits.append([right(step, h.tok_b, answers) for step in (
                alone(h.b, h.tok_b, h.start_b, prompt), joined(h, ours, prompt), joined(h, fake, prompt))])
        print(f"{language:16s}" + "".join(f"{sum(x) / len(x):>{w}.0%}" for x, w in zip(zip(*hits), (18, 10, 10))), flush=True)


if __name__ == "__main__":
    main()
