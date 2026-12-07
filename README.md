# 🗝️ Identifiable Key

**Align two language models with no paired data.** No shared examples, no training. You give it hidden states from each model, on
whatever each model happened to read, and it finds the rotation that takes one model's thoughts to the other's.

[![The opening video](demo/blog/videos/0_opening_light.jpg)](demo/blog/videos/0_opening_light.mp4)

```python
from identifiable_key import align

to_mistral = align("qwen.npy", "mistral.npy")   # one row per hidden state; the rows do not correspond
to_mistral(x)                                   # Qwen's states, in Mistral's space
to_mistral.score                                # how sure it is, with no labels
```

## What it can do

| | |
|---|---|
| **Move facts between models** | [88 of 90 pairs](experiments/facts) among ten LLMs from seven labs, as well as with paired data |
| **Join two models into one** | [The bottom of one lab's model, the top of another's](experiments/hybrid), one rotation, no training |
| **Borrow features** | [Features others found in Mistral](experiments/steering) steer five other models |
| **One rotation per model** | [A space shared by all ten](experiments/facts): 90 of 90 pairs |

## How it works

[Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) showed that different LLMs store what they know in almost the same way, up to a
rotation, and found that rotation by showing both models thousands of the same facts. We find it without showing them anything in common.

1. **Each model reveals its own axes.** Concepts fire rarely and strongly, so a model's hidden states are not a shapeless cloud: they
   stick out along certain directions. You can find those by looking at one model alone.
2. **The axes are matched by which ones fire together.** Concepts that go together in the world go together in every model. The
   pattern is the same, only scrambled. Unscramble it, and you know which axis is which.
3. **The rotation is sharpened.** States that find each other across the two models vote, and the best rotation is solved for in
   closed form. Repeat.

Why can this work at all? [We prove](lean) that under three conditions, only one rotation fits. The proof is checked in Lean.

## Install

```bash
git clone <this repository>
cd identifiable-key
pip install -e .              # the method
pip install -e ".[models]"    # and what the experiments need
```

Then try [`examples/quickstart.py`](examples/quickstart.py), or align states you already have:

```bash
identifiable-key qwen.npy mistral.npy --out qwen_to_mistral.npz
```

## Good to know

- **How much data:** about 100,000 hidden states per model. 20,000 of them are held out to measure progress.
- **What kind:** the same kind for both models (names, or ordinary text), from one layer of each, about a third of the way up. Shuffle the rows.
- **How long:** around 7 minutes on one GPU.
- **The score:** 0.25 or more passes. The line was set on hidden states of names; on other kinds, treat it as a guide.

## What's here

| | |
|---|---|
| [`identifiable_key/`](identifiable_key) | The method: `axes.py` (steps 1 and 2), `refine.py` (step 3), `align.py` (all of it) |
| [`experiments/`](experiments) | Code for every result above |
| [`results/`](results) | The numbers behind every table |
| [`lean/`](lean) | The proofs |
| [`demo/`](demo) | The blog, with its interactive demos: `python demo/server.py` |

## Credits

Built on the finding and the fact test of Plato's Key. That structure makes unpaired alignment identifiable in general is due to
Syrota et al., [Identifiable alignment of unpaired representations](https://arxiv.org/abs/2611.11460). Facts are from CounterFact
([Meng et al.](https://rome.baulab.info)).

MIT license.
