"""One model reads a note. Another, which never sees the note, answers questions about it from the first one's hidden states.

    python relay.py qwen7 mistral7 --map qwen7_to_mistral7.npz                       # 60 notes, 360 questions
    python relay.py qwen7 mistral7 --map qwen7_to_mistral7.npz --note "Daniel is a pilot from Lisbon." --ask "Daniel works as a"

Model A reads the note up to block la. Its hidden states are mapped by iKey (no pairs, no training) and written into model B after block lb,
as if B had read the note. B then reads the question in its own tokens. Below block lb, B is kept from looking at the note's positions, which
hold nothing there.
"""
import argparse
import os
import random
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hybrid"))
from hybrid import Hybrid, random_rotation  # noqa: E402
from languages import alone, right  # noqa: E402

from identifiable_key import Alignment  # noqa: E402
from identifiable_key.models import edit  # noqa: E402

NAMES = "Anna Victor Maria Peter Sofia Daniel Laura Martin Elena Thomas".split()
CITIES = "Lisbon Vienna Dublin Oslo Madrid Berlin Prague Seoul Cairo Rome".split()
JOBS = "nurse teacher lawyer pilot farmer painter baker engineer singer dentist".split()
FRUITS = "mango banana cherry lemon peach grape melon orange apple pear".split()
COLOURS = "green yellow purple blue orange black white red pink brown".split()
PETS = "horse rabbit parrot cat dog turtle snake goat duck hamster".split()


def make_notes(n, seed=1):
    """[(note, [(question, answer), ...]), ...]: six random facts about a made-up person."""
    rng, out = random.Random(seed), []
    for _ in range(n):
        p, friend = rng.sample(NAMES, 2)
        city, job, fruit, colour, pet = (rng.choice(x) for x in (CITIES, JOBS, FRUITS, COLOURS, PETS))
        facts = [f"{p} lives in the city of {city}.", f"{p} works as a {job}.", f"{p}'s favourite fruit is the {fruit}.",
                 f"{p} drives a {colour} car.", f"{p} has a pet {pet}.", f"{p}'s best friend is called {friend}."]
        rng.shuffle(facts)
        out.append((" ".join(facts), [
            (f"{p} lives in the city of", city), (f"{p} works as a", job), (f"{p}'s favourite fruit is the", fruit),
            (f"The colour of {p}'s car is", colour), (f"{p} has a pet", pet), (f"{p}'s best friend is called", friend)]))
    return out


@torch.no_grad()
def thoughts(h, mapping, note):
    """A's hidden states on the note, in B's space."""
    ids = [h.start_a] + h.tok_a(note, add_special_tokens=False)["input_ids"]
    return mapping(h.front_states(torch.tensor([ids], device=h.a.device)))[0, 1:]


def answer(h, states, question):
    """B's next token, given the mapped states of a note and B's own tokens of a question."""
    tail, n = h.tok_b(question, add_special_tokens=False)["input_ids"], len(states)

    def next_token(new):
        ids = torch.tensor([[h.start_b] * (n + 1) + tail + new], device=h.b.device)
        dtype, size = h.b.dtype, ids.shape[1]
        above = torch.triu(torch.full((size, size), torch.finfo(dtype).min, dtype=dtype, device=h.b.device), 1)
        below = above.clone()
        below[n + 1:, 1:n + 1] = torch.finfo(dtype).min
        hooks = [block.register_forward_pre_hook(lambda m, args, kw, mask=(below if i < h.lb else above)[None, None]:
                                                 (args, {**kw, "attention_mask": mask}), with_kwargs=True)
                 for i, block in enumerate(h.b.model.layers)]

        def write(x):
            x[0, 1:n + 1] = states.to(x.dtype)
        try:
            with edit(h.b, h.lb, write):
                return int(h.b(ids, use_cache=False).logits[0, -1].argmax())
        finally:
            for hook in hooks:
                hook.remove()
    return next_token


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reader", help="model A, which reads the note")
    ap.add_argument("answerer", help="model B, which answers")
    ap.add_argument("--map", required=True, help="pair-free map from A's states to B's (see ../hybrid)")
    ap.add_argument("--layers", type=int, nargs=2, metavar=("LA", "LB"))
    ap.add_argument("--notes", type=int, default=60)
    ap.add_argument("--note", help="try a note of your own")
    ap.add_argument("--ask", nargs="+", default=[], help="beginnings of sentences for B to complete")
    ap.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    a = ap.parse_args()

    ours = Alignment.load(a.map)
    maps = {"iKey": ours, "random rotation": random_rotation(ours)}
    h = Hybrid(a.reader, a.answerer, a.layers, getattr(torch, a.dtype))
    if a.note:
        for question in a.ask:
            with torch.no_grad():
                new, step = [], answer(h, thoughts(h, ours, a.note), "\n" + question)
                for _ in range(6):
                    new.append(step(new))
            print(question, "...", h.tok_b.decode(new).split("\n")[0].strip())
        return

    hits = {k: [] for k in ("reads the note itself", *maps, "no note")}
    for note, questions in make_notes(a.notes):
        states = {k: thoughts(h, m, note) for k, m in maps.items()}
        for question, word in questions:
            hits["reads the note itself"].append(right(alone(h.b, h.tok_b, h.start_b, note + "\n" + question), h.tok_b, [word]))
            hits["no note"].append(right(alone(h.b, h.tok_b, h.start_b, question), h.tok_b, [word]))
            for k in maps:
                hits[k].append(right(answer(h, states[k], "\n" + question), h.tok_b, [word]))
    for k, x in hits.items():
        print(f"{k:24s}{sum(x) / len(x):6.1%}")


if __name__ == "__main__":
    main()
