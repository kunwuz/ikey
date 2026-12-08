# Results

| File | What it holds |
|---|---|
| `all_pairs.csv` | Every model into every other (90 combinations), on two sets of name lists |
| `methods.csv` | iKey against Plato's Key, which uses pairs, and methods that do not (14 combinations) |
| `disjoint.csv` | Six combinations of models, after removing every name that both models wrote |
| `hybrid/hybrid.csv` | Hybrids of two models from different labs (12 combinations) |
| `hybrid/languages.csv` | Capitals of countries named in ten languages, for models given Qwen's lower layers |
| `agents/relay.csv` | One model reads a note, another answers (12 combinations) |
| `steering/steering.csv` | Features found in Mistral 7B, steering other models |

In `all_pairs.csv`, `ours` is the share of test facts that move with iKey, `with_pairs` the share with a rotation fitted on paired facts
(Plato's Key), and `ratio` is the first over the second, so 1 means as good as having the pairs. `score` is the map's label-free confidence,
and `shared` goes through the shared space (one rotation per model). Columns ending in `_fresh` repeat the test on new names.
