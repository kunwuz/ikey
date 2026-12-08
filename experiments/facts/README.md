# Moving facts between models

Can a fact move from one model to another through a rotation found with no paired data? The test is the one from
[Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key): let model B read "The capital of Germany is", replace its hidden state at
"Germany" by model A's hidden state at "France", mapped into B, and see whether B answers Paris.

| Ten models, 90 combinations | combinations that work | facts moved, relative to using paired data (median) |
|---|---|---|
| iKey | **88** | **108%** |
| iKey, repeated on new names | **89** | **107%** |
| iKey, through the shared space (one rotation per model) | **90** | **109%** |

The baseline is the rotation of Plato's Key, fitted on about 2,200 paired facts, at the same layers. A combination works if iKey moves at
least 70% as many facts (in the median, iKey moves 36% of the test facts and the baseline 34%). The bar, the models and the layers were fixed before the test was run. All 90 are in
[`results/all_pairs.csv`](../../results/all_pairs.csv).

**No names in common.** The two models' lists overlap by 7 to 15%, although the method is never told where. With every shared name
removed, it works on all six combinations we tried ([`results/disjoint.csv`](../../results/disjoint.csv)).

## What the two models share

Each model writes its own names from one fixed request, and reads them back after one of 29 short phrases ("The capital of ", ...).
The request and the phrases are the same for every model; they are in [`names.py`](../../identifiable_key/names.py). The phrases come
from the training templates of the fact test, and its subjects are left out of the lists. Nothing else is shared.

## Run it

One GPU with 48 GB is enough for the 7B models; the 13B and 14B models need 80 GB. Start small:

```bash
cd experiments/facts
export PYTHONPATH=../..
python run.py names qwen7 mistral7                     # half an hour or so per model
python run.py facts qwen7 mistral7
python run.py fit   mistral7 --only qwen7 mistral7     # about 7 minutes
python run.py score mistral7 --only qwen7 mistral7
```

For everything, repeat with all ten models, then `python run.py shared` and `python run.py score MODEL --maps shared`.
