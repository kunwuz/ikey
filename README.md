<h1 align="center">🗝️ Identifiable Key</h1>

<p align="center"><b>Align language models with no paired data.</b><br>No pairs, no shared data, no training.</p>

<p align="center"><a href="https://yjzheng.com/">Yujia Zheng</a> &nbsp;·&nbsp; <a href="https://yjzheng.com/ikey">Blog</a> &nbsp;·&nbsp; <a href="#try-it">Try it</a> &nbsp;·&nbsp; <a href="experiments">Experiments</a> &nbsp;·&nbsp; <a href="lean">Proofs</a></p>

<p align="center"><img src="docs/images/hero.svg" width="820" alt="Two graphs of concepts, one from Qwen and one from Mistral. Mistral's is rearranged until 32 of its 40 links match Qwen's."></p>

<p align="center"><sub>Which concepts fire together in Qwen and in Mistral. It's nearly the same graph, just scrambled. iKey unscrambles it.</sub></p>

Language models from different companies store what they know in almost the same way, just rotated.
[Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) found that rotation by showing two models thousands of the
same examples. **Identifiable Key (iKey) finds it without showing them a single one.** The key was inside each model all along.

```python
from identifiable_key import align

to_mistral = align("qwen.npy", "mistral.npy")   # hidden states of each model, unpaired
to_mistral(x)                                   # Qwen's states, in Mistral's space
to_mistral.score                                # how sure it is, with no labels
```

## What iKey can do

| | |
|---|---|
| **[Move facts](experiments/facts)** | Slip Qwen's "France" into Mistral, and Mistral answers for France. It works for **88 of 90 model combinations**. |
| **[Join two models into one](experiments/hybrid)** | Mistral barely reads Thai. Give it Qwen's lower layers, and it does: **from 17% to 84%** on a quiz of capitals, with no training. |
| **[Let agents share thoughts](experiments/agents)** | Qwen reads a note. Mistral, which never sees it, answers **75%** of questions about it. |
| **[Borrow a thought](experiments/steering)** | Rotate the "tiger" that others found in Mistral into Qwen: *"If I could be anything, I would be **a tiger**."* Such features steer **five models**. |

And it's as good as having pairs:

| Method | Paired data | Facts moved, relative to using paired data |
|---|---|---:|
| Plato's Key | 2,200 paired facts | 100% |
| **Identifiable Key** | **None** | **97%**; with more names, **107%** |
| mini-vec2vec | None | 23% |
| Wasserstein Procrustes | None | 6% |
| Random rotation | None | 5% |

<sub>Medians over 14 model combinations, with 100,000 names per model (more names: 360,000). All methods run on the same models and
layers: [`results/methods.csv`](results/methods.csv).</sub>

## Why it works: identifiability

> **If two models learned the same world, they should have the same shape.**

A coin fits its outline any way you turn it. A key fits only one way. Models are like keys: some concepts stick out, some go together, and
that gives each model a shape that fits in only one way. So you don't need pairs to find it.

- **With pairs**, you know the rotation is right because the examples say so.
- **With identifiability**, you know the rotation is right because nothing else fits.

[It's a theorem](lean), with a proof checked in Lean. You can also see it for yourself, in under a minute on a laptop:

```console
$ python examples/identifiability.py
                           error, with pairs     error, no pairs     score
a world with structure                  0.00                0.01      0.44  (trusted)
a shapeless world                       0.00                1.40      0.00  (not trusted)
```

## How it works

1. **Find each model's concepts.** Any one concept is about only a few names, so those names stick out from the crowd in one direction.
   You can find these directions in one model alone. ([`axes.py`](identifiable_key/axes.py))
2. **Match them by what fires together.** Link the concepts that fire on the same names, and each model becomes a graph. A concept's links
   are its fingerprint, so the right match is the one that makes the most links line up. ([`axes.py`](identifiable_key/axes.py))
3. **Sharpen the rotation.** Matched concepts give a rough rotation. States that find each other across the two models then refine it, in
   closed form, round after round. ([`refine.py`](identifiable_key/refine.py))

**[The blog](https://yjzheng.com/ikey)** has the full story, with videos and interactive demos.

## Try it

```bash
git clone https://github.com/kunwuz/ikey.git
cd ikey
pip install -e .                       # the method
python examples/identifiability.py     # the idea, in under a minute

pip install -e ".[models]"             # what the experiments need
python examples/quickstart.py          # two real models, and a swapped fact: about an hour on one GPU
```

Or align states that you already have:

```bash
identifiable-key qwen.npy mistral.npy --out qwen_to_mistral.npz
```

- **How much data:** about 100,000 hidden states per model. 20,000 of them are held out to measure progress.
- **What kind:** the same kind for both models (names, or ordinary text), from one layer of each, about a third of the way through. Shuffle the rows.
- **How long:** about 7 minutes on one GPU.
- **The score:** 0.25 or more passes. That line was set on hidden states of names; for other kinds, treat it as a guide.

## What's here

| | |
|---|---|
| [`identifiable_key/`](identifiable_key) | The method, in about 900 lines |
| [`examples/`](examples) | Two scripts to start from |
| [`experiments/`](experiments) | Moving facts, joining models, sharing and borrowing thoughts |
| [`results/`](results) | The numbers behind every table |
| [`lean/`](lean) | The proofs |
| [`docs/`](docs) | The blog. `python demo/server.py` serves it on your machine |

## Citation

```bibtex
@misc{zheng2026identifiablekey,
  title  = {Identifiable Key: Aligning Language Models with No Paired Data},
  author = {Zheng, Yujia},
  year   = {2026}
}
```

Facts are from CounterFact ([Meng et al.](https://rome.baulab.info)). MIT license.
