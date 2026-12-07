"""The fact test of Plato's Key: move model A's state for one subject into model B, and see whether B now gives A's fact.

Paired facts are used to score a map, and to fit the reference it is compared with. They never enter one of our maps.
"""
import json
import os
import random
import urllib.request
import zlib

import numpy as np
import torch

from identifiable_key import Alignment
from identifiable_key import refine as rf
from identifiable_key.models import edit, encode_name, left_pad, load

URL = "https://rome.baulab.info/data/dsets/counterfact.json"


def load_facts(path="data/counterfact.json"):
    """CounterFact prompts, one per subject, in a fixed order."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    records = sorted(json.load(open(path)), key=lambda r: r["case_id"])
    random.Random(0).shuffle(records)
    facts, seen = [], set()
    for r in records:
        rw = r["requested_rewrite"]
        template, subject = rw["prompt"], rw["subject"]
        if template.count("{}") != 1 or template.endswith("{}") or subject in seen:
            continue
        seen.add(subject)
        facts.append(dict(id=r["case_id"], prompt=template.replace("{}", subject), subject=subject, relation=rw["relation_id"],
                          end=template.index("{}") + len(subject), answer=rw["target_true"]["str"]))
    return facts


def split(case_id):
    h = zlib.crc32(str(case_id).encode()) % 100
    return "train" if h < 70 else "val" if h < 80 else "test"


@torch.no_grad()
def prepare(name, layer, folder, batch=32):
    """Which facts does this model know, and what is its state at each subject? Writes facts.json and facts.npy."""
    tok, model = load(name)
    rows = []
    for f in load_facts():
        ids, pos = encode_name(tok, f["prompt"], f["end"])
        plain = tok(f["prompt"], add_special_tokens=False)["input_ids"]
        full = tok(f["prompt"] + " " + f["answer"], add_special_tokens=False)["input_ids"]
        first = full[len(plain)] if len(full) > len(plain) and full[: len(plain)] == plain else -1
        if 1 <= pos < len(ids) - 1 and first >= 0:
            rows.append(dict(id=f["id"], relation=f["relation"], ids=ids, pos=pos, first=first))
    states = np.empty((len(rows), model.config.hidden_size), np.float16)
    order = np.argsort([len(r["ids"]) for r in rows], kind="stable")
    for c in range(0, len(order), batch):
        sel = order[c:c + batch]
        ids, mask, pad = left_pad(tok, [rows[i]["ids"] for i in sel], model.device)
        out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        top = out.logits[:, -1].argmax(-1).tolist()
        for k, i in enumerate(sel):
            rows[i]["known"] = top[k] == rows[i]["first"]
            states[i] = out.hidden_states[layer][k, rows[i]["pos"] + pad[k]].float().cpu().numpy()
    os.makedirs(folder, exist_ok=True)
    json.dump(rows, open(f"{folder}/facts.json", "w"))
    np.save(f"{folder}/facts.npy", states)
    print(f"{name}: knows {np.mean([r['known'] for r in rows]):.1%} of {len(rows):,} facts")


class Pair:
    """The facts that both models know."""

    def __init__(self, folder_a, folder_b):
        read = lambda d: (json.load(open(f"{d}/facts.json")), np.load(f"{d}/facts.npy", mmap_mode="r"))
        (ra, self.xa), (self.rows_b, self.xb) = read(folder_a), read(folder_b)
        self.ia = {r["id"]: i for i, r in enumerate(ra) if r["known"]}
        self.ib = {r["id"]: i for i, r in enumerate(self.rows_b) if r["known"] and r["id"] in self.ia}

    def ids(self, part):
        return [c for c in self.ib if split(c) == part]

    def a(self, ids):
        return torch.tensor(np.stack([self.xa[self.ia[c]] for c in ids]).astype(np.float32), device=rf.DEVICE)

    def b(self, ids):
        return torch.tensor(np.stack([self.xb[self.ib[c]] for c in ids]).astype(np.float32), device=rf.DEVICE)

    def test_swaps(self, n=1000):
        """(donor fact, recipient fact): same relation, different answer."""
        rng, row, by_relation, swaps = random.Random(2), lambda c: self.rows_b[self.ib[c]], {}, []
        for c in self.ids("test"):
            by_relation.setdefault(row(c)["relation"], []).append(c)
        for c in self.ids("test"):
            others = [d for d in by_relation[row(c)["relation"]] if row(d)["first"] != row(c)["first"]]
            if others:
                swaps.append((rng.choice(others), c))
        rng.shuffle(swaps)
        return swaps[:n]


def paired_reference(pair, names_a, names_b):
    """What you get with paired data: a rotation fitted on every training fact both models know (about 2,200)."""
    ids = pair.ids("train")
    xa, xb = pair.a(ids), pair.b(ids)
    keep = torch.ones(len(ids), dtype=torch.bool, device=rf.DEVICE)
    for x, path in ((xa, names_a), (xb, names_b)):   # the same outlier rule as ours
        m, t = rf.typical_norm(torch.tensor(np.load(path, mmap_mode="r")[:100_000].astype(np.float32), device=rf.DEVICE))
        keep &= (x - m).norm(dim=1) < 3 * t
    R, ca, cb, s, *_ = rf.procrustes(xa[keep], xb[keep])
    return Alignment(*(t.cpu().numpy() for t in (R, ca, cb)), s)


def random_reference(like, seed=0):
    da, db = like.R.shape[1], like.R.shape[0]
    q, r = torch.linalg.qr(torch.randn(max(da, db), max(da, db), generator=torch.Generator().manual_seed(seed), dtype=torch.float64))
    return Alignment((q * torch.sign(torch.diagonal(r)))[:db, :da].float().numpy(), like.centre_a, like.centre_b, like.scale)


@torch.no_grad()
def transfer(tok, model, layer, pair, maps, batch=96):
    """For each map from A to the loaded model B: the share of swaps after which B gives A's answer."""
    swaps = pair.test_swaps()
    rows = [pair.rows_b[pair.ib[b]] for _, b in swaps]
    want = torch.tensor([pair.rows_b[pair.ib[a]]["first"] for a, _ in swaps])
    donor, out = pair.a([a for a, _ in swaps]), {}
    for name, m in maps.items():
        new, hits = m(donor), []
        for c in range(0, len(rows), batch):
            part = rows[c:c + batch]
            ids, mask, pad = left_pad(tok, [r["ids"] for r in part], model.device)
            pos = torch.tensor([r["pos"] + p for r, p in zip(part, pad)], device=model.device)

            def put(h):
                h[torch.arange(len(part), device=h.device), pos] = new[c:c + batch].to(h.device, h.dtype)

            with edit(model, layer, put):
                hits.append(model(input_ids=ids, attention_mask=mask).logits[:, -1].argmax(-1).cpu() == want[c:c + batch])
        out[name] = float(torch.cat(hits).float().mean())
    return out
