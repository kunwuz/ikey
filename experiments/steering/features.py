"""Choose the features to steer with, looking at Mistral-7B alone. No other model is involved.

    python features.py texts/mistral7.jsonl --out features.json

The dictionary is a public sparse autoencoder of Mistral-7B's states after block 8 (65,536 features). A feature qualifies if it stands for
a word: it is active on at least 50 tokens but at most 1% of them, and among the words at its 50 strongest activations, the three most
frequent account for 20 or more, the first of them not a function word. 64 of the features that qualify are drawn at random (seed 0).
The result of our run is features.json in this folder.
"""
import argparse
import json
from collections import Counter

import torch

from identifiable_key.models import capture, load, start_token

LAYER = 8
TOP = 50

FUNCTION_WORDS = set("""the and that with from this which were was have has had been their they there than then them these those also such
when where while what who whom whose would could should about after before into over under between through during other some many most more
much very only just not but for are his her its our your you she him all any each both few own same too can will may might must shall did
does doing being because however although though upon within without against among per via one two three first second new time year years
made make used use well said like known called became become including""".split())


def dictionary_file():
    """Download the dictionary (2.1 GB, MIT licence) on first use. Returns its path."""
    from huggingface_hub import hf_hub_download
    return hf_hub_download("JoshEngels/Mistral-7B-Residual-Stream-SAEs", "mistral_7b_layer_8/sae_weights.safetensors",
                           revision="d2d2a64135d2a2c8e7cdfe18c07297af251c744b")


def read_texts(path):
    """Passages from a .txt file (one per line) or a .jsonl file (one {"text": ...} per line)."""
    with open(path, encoding="utf-8") as f:
        lines = [line for line in f.read().split("\n") if line.strip()]
    return [json.loads(line)["text"] for line in lines] if path.endswith(".jsonl") else lines


@torch.no_grad()
def read(tok, model, texts, tokens=48, batch=64):
    """Mistral's states after block 8 at every token but the start token, and the (text, start, end) of each token."""
    model.model.layers = model.model.layers[:LAYER]
    seqs, spans, states = [], [], []
    for text in texts:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        if len(enc["input_ids"]) >= tokens - 1:
            seqs.append([start_token(tok)] + enc["input_ids"][: tokens - 1])
            spans += [(text, *span) for span in enc["offset_mapping"][: tokens - 1]]
    with capture(model, LAYER) as box:
        for c in range(0, len(seqs), batch):
            model.model(input_ids=torch.tensor(seqs[c:c + batch], device=model.device), use_cache=False)
            states.append(box["h"][:, 1:].flatten(0, 1).half())
    return torch.cat(states), spans


@torch.no_grad()
def strongest(x, scale, w_enc, b_enc, chunk=4096):
    """For every feature: on how many rows of x it is active, its TOP strongest activations, and their rows."""
    m = len(b_enc)
    count = torch.zeros(m, device=x.device)
    value = torch.zeros(TOP, m, device=x.device)
    row = torch.zeros(TOP, m, dtype=torch.long, device=x.device)
    for c in range(0, len(x), chunk):
        act = torch.relu(x[c:c + chunk].float() * scale @ w_enc + b_enc)
        count += (act > 0).sum(0)
        v, i = act.topk(min(TOP, len(act)), dim=0)
        value, keep = torch.cat([value, v]).topk(TOP, dim=0)
        row = torch.cat([row, i + c]).gather(0, keep)
    return count, value, row


def word_at(text, start, end):
    """The whole word that a token is part of, in lower case."""
    while start > 0 and text[start - 1].isalpha():
        start -= 1
    while end < len(text) and text[end].isalpha():
        end += 1
    return text[start:end].strip().lower()


def recurring_words(values, rows, spans):
    """[(word, times)] for words of four letters or more that occur at least three times at a feature's strongest activations."""
    words = [word_at(*spans[r]) for v, r in zip(values, rows) if v > 0]
    return [(w, n) for w, n in Counter(w for w in words if w.isalpha() and len(w) >= 4).most_common() if n >= 3][:6]


def choose(x, spans, weights, n=64):
    # The dictionary expects states scaled to a mean norm of sqrt(d).
    norms = x.float().norm(dim=1)
    scale = float(x.shape[1] ** 0.5 / norms[norms < 10 * norms.median()].mean())
    count, value, row = strongest(x, scale, weights["W_enc"].to(x.device).float(), weights["b_enc"].to(x.device).float())
    size = value.mean(0) * weights["W_dec"].to(x.device).float().norm(dim=1) / scale   # how far a strong activation moves the state
    candidates = []
    for f in ((count >= TOP) & (count <= 0.01 * len(x))).nonzero()[:, 0].tolist():
        words = recurring_words(value[:, f].tolist(), row[:, f].tolist(), spans)
        if words and words[0][0] not in FUNCTION_WORDS and sum(k for _, k in words[:3]) >= 20:
            candidates.append(dict(feature=f, words=[w for w, _ in words], size=float(size[f])))
    print(f"{int((count >= TOP).sum()):,} features active on {TOP} tokens or more; {len(candidates)} stand for words")
    return [candidates[i] for i in torch.randperm(len(candidates), generator=torch.Generator().manual_seed(0))[:n].tolist()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("texts", help="passages for Mistral to read (.txt, one per line, or .jsonl); we used 8,000")
    ap.add_argument("--out", required=True, help=".json")
    ap.add_argument("--dictionary", help="path of the dictionary, if it is already on this machine")
    a = ap.parse_args()
    from safetensors.torch import load_file
    tok, model = load("mistral7")
    x, spans = read(tok, model, read_texts(a.texts))
    chosen = choose(x, spans, load_file(a.dictionary or dictionary_file()))
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("[\n" + ",\n".join(json.dumps(c) for c in chosen) + "\n]\n")


if __name__ == "__main__":
    main()
