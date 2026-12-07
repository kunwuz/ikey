"""A model's own data: names it writes itself, and its hidden states on reading them.

    python -m identifiable_key.names write qwen7 --out qwen7.txt          # about 25 minutes for 400,000 names on one GPU
    python -m identifiable_key.names read  qwen7 qwen7.txt --out qwen7.npy

Every model is given the same request and nothing else. It never sees another model's names.
"""
import argparse
import re
import zlib

import numpy as np
import torch

from .models import MODELS, encode_name, left_pad, load, start_token

REQUEST = ("Below is a list of English Wikipedia article titles in random order (people, places, organizations, works, events "
           "and other topics), as wiki links, one per line.\n\n* [[")

# A name is read after one of these phrases, chosen by a hash of the name. They are the openings of CounterFact's training
# templates that end where the subject goes, so that names are read the way the fact test will present them.
PHRASES = ["", "In ", "The capital city of ", "The capital of ", "The domain of activity of ", "The domain of work of ", "The expertise of ",
           "The genre played by ", "The headquarter of ", "The headquarters of ", "The language of ", "The language used by ", "The law in ",
           "The location of ", "The mother tongue of ", "The music label representing ", "The music label that is representing ",
           "The native language of ", "The occupation of ", "The official language of ", "The official religion of ",
           "The original language of ", "The profession of ", "The twin city of ", "What does ", "What is the twin city of ",
           "What sport does ", "Where is ", "Which position does "]

_LINK = re.compile(r"\[\[([^\[\]\n]{1,80}?)\]\]")
_BULLET = re.compile(r"^\s*(?:\d{1,4}[\.\):]\s+|[-*•·]\s+|#+\s+)")
_MARKUP = re.compile(r"https?:|www\.|[|=<>{}\[\]\\@#_~^]")
_PAGE = re.compile(r"^(file|user|category|special|template|wikipedia|wp|help|portal|talk|image|draft|module|mediawiki|book|timedtext|"
                   r"hidden category|media|project|wiktionary|commons|w|en)( talk)?\s*:", re.I)
_FURNITURE = {"main page", "special:random", "name", "link", "title", "example", "article", "list of articles"}


def _clean(s):
    s = re.sub(r"\s+", " ", _BULLET.sub("", s).strip().strip('"').strip())
    bad = (not 2 <= len(s) <= 60 or _MARKUP.search(s) or len(s.split()) > 8 or not re.match(r"[A-Z0-9À-Þ]", s)
           or s.endswith((":", ",", ";")) or _PAGE.search(s) or s.lower() in _FURNITURE or "Ã" in s or "Â" in s)
    return None if bad else s


@torch.no_grad()
def write_names(tok, model, n=400_000, exclude=(), seed=0, batch=384, log=print):
    """Let a model write `n` distinct names. `exclude` (here, the subjects of the fact test) are dropped, never added."""
    device, exclude = model.device, {e.strip().lower() for e in exclude}
    request = [start_token(tok)] + tok(REQUEST, add_special_tokens=False)["input_ids"]
    p = torch.softmax(model(torch.tensor([request], device=device)).logits[0, -1].float(), -1).cpu().numpy()
    first = [int(t) for t in np.argsort(-p)[:50_000] if re.match(r"[A-Z0-9]", tok.decode([int(t)]).strip()) and "\n" not in tok.decode([int(t)])][:4000]
    weight = p[first] ** 0.5   # spread the first letters out a little
    weight, request = weight / weight.sum(), torch.tensor(request, device=device)
    names, seen, step, stale = [], set(), 0, 0
    while len(names) < n and stale < 20:
        torch.manual_seed(seed * 1_000_003 + step)
        start = torch.tensor([first[i] for i in np.random.default_rng(seed * 1_000_003 + step).choice(len(first), batch, p=weight)], device=device)
        ids = torch.cat([request[None].expand(batch, -1), start[:, None]], 1)
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=1.0, top_p=0.95, top_k=0,
                             max_new_tokens=48, pad_token_id=tok.eos_token_id or start_token(tok), eos_token_id=None)
        before = len(names)
        for row in out[:, len(request):].tolist():
            for link in _LINK.finditer("[[" + tok.decode(row, skip_special_tokens=True)):
                s = _clean(link.group(1).split("|")[0])
                if s and s.lower() not in seen and s.lower() not in exclude:
                    seen.add(s.lower())
                    names.append(s)
        step, stale = step + 1, stale + 1 if len(names) == before else 0
        if step % 20 == 0:
            log(f"{len(names):,} names")
    return names[:n]


@torch.no_grad()
def read_names(tok, model, names, layer, out, batch=128, log=print):
    """Write the hidden state after block `layer` at the last token of each name to `out` (.npy, float16), one row per name."""
    model.model.layers = model.model.layers[: layer + 1]
    x = np.lib.format.open_memmap(out, mode="w+", dtype=np.float16, shape=(len(names), model.config.hidden_size))
    for c in range(0, len(names), 20_000):
        seqs = []
        for name in names[c:c + 20_000]:
            phrase = PHRASES[zlib.crc32(name.encode()) % len(PHRASES)]
            ids, pos = encode_name(tok, phrase + name, len(phrase) + len(name))
            seqs.append(ids[: pos + 1])
        order = np.argsort([len(s) for s in seqs])
        for b in range(0, len(order), batch):
            rows = order[b:b + batch]
            ids, mask, _ = left_pad(tok, [seqs[i] for i in rows], model.device)
            h = model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False).hidden_states[layer]
            x[c + rows] = h[:, -1].float().cpu().numpy().astype(np.float16)
        log(f"read {min(c + 20_000, len(names)):,} of {len(names):,}")
    x.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    w = sub.add_parser("write"); w.add_argument("model"); w.add_argument("--out", required=True); w.add_argument("--n", type=int, default=400_000)
    w.add_argument("--seed", type=int, default=0); w.add_argument("--exclude", help="text file of names to leave out, one per line")
    r = sub.add_parser("read"); r.add_argument("model"); r.add_argument("names"); r.add_argument("--out", required=True)
    r.add_argument("--layer", type=int); r.add_argument("--n", type=int, default=400_000); r.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.do == "write":
        tok, model = load(a.model, torch.bfloat16)
        names = write_names(tok, model, a.n, open(a.exclude, encoding="utf-8").read().splitlines() if a.exclude else (), a.seed)
        open(a.out, "w", encoding="utf-8").write("\n".join(names) + "\n")
    else:
        names = open(a.names, encoding="utf-8").read().splitlines()
        names = [names[i] for i in np.random.default_rng(22 + a.seed).permutation(len(names))[: a.n]]
        tok, model = load(a.model)
        read_names(tok, model, names, a.layer or MODELS[a.model].layer, a.out)
        open(a.out + ".names.txt", "w", encoding="utf-8").write("\n".join(names) + "\n")


if __name__ == "__main__":
    main()
