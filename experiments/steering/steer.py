"""Steer a model with features of another model's dictionary.

    python steer.py olmo7 --map olmo7_to_mistral7.npz                                # how many of the 64 features steer OLMo-7B?
    python steer.py mistral7                                                         # the same for Mistral-7B itself, as a yardstick
    python steer.py olmo7 --map olmo7_to_mistral7.npz --feature england --prompt "Yesterday, I"      # before and after, for one feature

The features belong to a public dictionary of Mistral-7B (see features.py). Each is a direction in Mistral's states after block 8. The map,
found without pairs, rotates it into the other model, where it is added to the state at a quarter of the depth while the model writes.

A feature steers if it makes the model at least three times as likely to write the feature's words as it is unsteered, and as it is with a
random direction of the same length. Strength 1 is the length of the feature at its typical strong activation in Mistral.
"""
import argparse
import json
import os
import re

import torch
from features import LAYER as MISTRAL_LAYER
from features import dictionary_file

from identifiable_key import Alignment
from identifiable_key.models import MODELS, edit, load, start_token

PROMPTS = ["I think that", "The following is a short text.", "Today I want to talk about", "Here is what I know:", "My favourite thing is",
           "Let me tell you something.", "In my opinion,", "Yesterday, I", "People often say that", "It is well known that",
           "Once upon a time,", "The most important thing is"]
EPS = 1e-5   # added to probabilities before taking their ratio


def unit(v):
    return v / v.norm(dim=1, keepdim=True)


def steering_vectors(features, recipient_to_mistral, dictionary, device):
    """One row per feature, at strength 1: the features' directions as they are in Mistral, or rotated into the recipient."""
    from safetensors import safe_open
    with safe_open(dictionary, "pt") as f:
        directions = f.get_tensor("W_dec")[[x["feature"] for x in features]].float().to(device)
    size = torch.tensor([x["size"] for x in features], device=device)[:, None]
    if recipient_to_mistral is None:
        return unit(directions) * size
    m = recipient_to_mistral.inverse()
    return unit(m.direction(directions)) * size * m.scale   # the two models' states differ in scale


@torch.no_grad()
def write(tok, model, layer, vectors, prompt, n=24):
    """Greedy continuations of `prompt`, one for each vector, with the vector added to the state after block `layer` at every position but
    the first. Returns the texts and each token's probability, averaged over the continuation: (vectors, vocabulary)."""
    ids = [start_token(tok)] + tok(prompt, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([ids] * len(vectors), device=model.device)

    def add(h):
        h[:, 1 if h.shape[1] > 1 else 0:] += vectors[:, None].to(h.dtype)   # one position at a time after the prompt

    with edit(model, layer, add):
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, min_new_tokens=n, do_sample=False,
                             output_scores=True, return_dict_in_generate=True, pad_token_id=tok.eos_token_id)
    probability = sum(s.float().softmax(-1) for s in out.scores) / len(out.scores)
    return tok.batch_decode(out.sequences[:, ids.shape[1]:], skip_special_tokens=True), probability


def word_tokens(tok, features, vocabulary, device):
    """(features, vocabulary): 1 at the first token of each of a feature's words, with and without a space and a capital letter."""
    mask = torch.zeros(len(features), vocabulary, device=device)
    for row, f in zip(mask, features):
        for word in f["words"]:
            for form in (word, " " + word, word.capitalize(), " " + word.capitalize()):
                ids = tok(form, add_special_tokens=False)["input_ids"]
                row[next(i for i in ids if tok.decode([i]).strip())] = 1
    return mask


def measure(tok, model, layer, vectors, features):
    """For each feature, over the 12 prompts: the probability of its words, and the share of continuations that contain one of them."""
    mask = word_tokens(tok, features, model.get_output_embeddings().weight.shape[0], model.device)
    patterns = [re.compile(r"\b(" + "|".join(map(re.escape, f["words"])) + ")", re.I) for f in features]
    probability, written = torch.zeros(len(features), device=model.device), torch.zeros(len(features))
    for prompt in PROMPTS:
        texts, p = write(tok, model, layer, vectors, prompt)
        texts = texts * len(features) if len(texts) == 1 else texts   # the unsteered model writes one text, judged for every feature
        probability += (p * mask).sum(1) / len(PROMPTS)
        written += torch.tensor([bool(r.search(t)) for r, t in zip(patterns, texts)]) / len(PROMPTS)
    return probability.cpu(), written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="the model to steer")
    ap.add_argument("--map", help="pair-free map from that model's states to Mistral's (.npz); not needed for mistral7 itself")
    ap.add_argument("--layer", type=int, help="block after which to steer (default: a quarter of the way up)")
    ap.add_argument("--strength", type=float, nargs="+", default=[4, 8])
    ap.add_argument("--features", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "features.json"))
    ap.add_argument("--dictionary", help="path of the dictionary, if it is already on this machine")
    ap.add_argument("--feature", help="try one feature, given by its number or by one of its words")
    ap.add_argument("--prompt", nargs="+", default=PROMPTS[:3], help="prompts to try it on")
    ap.add_argument("--out", help="write the results to this .json file")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32", help="bfloat16 needs half the memory")
    a = ap.parse_args()
    if not a.map and a.model != "mistral7":
        ap.error("--map is needed for every model but mistral7")

    with open(a.features, encoding="utf-8") as f:
        features = json.load(f)
    if a.feature:
        features = [f for f in features if a.feature.lower() in (str(f["feature"]), *f["words"])][:1]
        if not features:
            ap.error(f"no feature {a.feature} in {a.features}")
    tok, model = load(a.model, getattr(torch, a.dtype))
    layer = a.layer or (MISTRAL_LAYER if a.model == "mistral7" else round(MODELS[a.model].blocks / 4))
    mapping = Alignment.load(a.map) if a.map else None
    vectors = steering_vectors(features, mapping, a.dictionary or dictionary_file(), model.device)
    unsteered = torch.zeros(1, vectors.shape[1], device=model.device)

    if a.feature:
        print(f"feature {features[0]['feature']}: {', '.join(features[0]['words'])}")
        for prompt in a.prompt:
            print(f"\n{prompt} ...")
            for name, v in [("unsteered", unsteered)] + [(f"strength {s:g}", s * vectors) for s in a.strength]:
                print(f"  {name:12s}", write(tok, model, layer, v, prompt)[0][0].replace("\n", " ").strip())
        return

    noise = torch.randn(vectors.shape, generator=torch.Generator().manual_seed(2)).to(model.device)
    noise = unit(noise) * vectors.norm(dim=1, keepdim=True)
    base, base_written = measure(tok, model, layer, unsteered, features)
    print(f"{a.model}, block {layer}: unsteered, {base_written.mean():.1%} of the texts contain one of the feature's words")
    result = dict(model=a.model, layer=layer, features=len(features), unsteered_written=float(base_written.mean()), strength={})
    for s in a.strength:
        p, written = measure(tok, model, layer, s * vectors, features)
        q, random_written = measure(tok, model, layer, s * noise, features)
        steers = ((p + EPS) / (base + EPS) >= 3) & ((p + EPS) / (q + EPS) >= 3)
        result["strength"][f"{s:g}"] = dict(
            steer=int(steers.sum()), written=float(written.mean()), random_written=float(random_written.mean()),
            which=[f["feature"] for f, yes in zip(features, steers) if yes])
        print(f"  strength {s:g}: {int(steers.sum())} of {len(features)} features steer; {written.mean():.1%} of the texts contain one of "
              f"the feature's words ({random_written.mean():.1%} with a random direction)")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
