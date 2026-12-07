# The proofs

Why can two models be aligned when they share nothing? Because, under three conditions, only one rotation fits. This folder proves
it in [Lean 4](https://lean-lang.org), so the proof is checked by computer.

## The theorem, in words

Suppose two models are rotated views of the same hidden concepts, and you see each model only on its own inputs. If

1. **every concept is sparse**: its own spikiness outweighs how much it fires together with any one other concept;
2. **no concepts can trade places** without changing the pattern of which ones fire together;
3. **every concept is lopsided**: it has an "on" side,

then exactly one rotation turns the first model's cloud of states into the second's. Concepts are allowed to depend on each other.
In fact they must: which concepts fire together is what tells them apart.

## The theorem, in Lean

[`IdentifiableKey/Premises.lean`](IdentifiableKey/Premises.lean):

```lean
theorem rotation_identified_of_premises (μ : Measure (k → ℝ)) (QA QB R : Matrix k k ℝ)
    (hA : QA ∈ Matrix.orthogonalGroup k ℝ) (hB : QB ∈ Matrix.orthogonalGroup k ℝ)
    (hR : R ∈ Matrix.orthogonalGroup k ℝ)
    (hint : ∀ a b c d, Integrable (fun x : k → ℝ => x a * x b * x c * x d) μ)
    (henergy : ∀ a b c d, ¬ NoOddIndex a b c d → ∫ x, x a * x b * x c * x d ∂μ = 0)
    (hP1 : ∀ i j, i ≠ j → 3 * (momentGraph μ).c i j < (momentGraph μ).kappa i)      -- sparse
    (hP2 : (momentGraph μ).Rigid)                                                   -- no trading places
    (hP3 : ∀ i, (momentGraph μ).gamma i ≠ 0) :                                      -- lopsided
    ((μ.map (fun x => QA *ᵥ x)).map (fun x => R *ᵥ x) = μ.map (fun x => QB *ᵥ x))
      ↔ R = QB * QAᵀ
```

`μ` is the distribution of the concepts; model A sees `QA x` and model B sees `QB x`. The conclusion says that `R` carries A's
distribution onto B's if and only if it is the true rotation. `hint` and `henergy` say that fourth moments exist and that concepts
share when they are active, not their sign. The theorem is about exact distributions in this linear setting.

| File | What it proves |
|---|---|
| `Symmetry.lean` | Unpaired data fix the rotation up to the symmetries of the concepts |
| `KurtosisForm.lean` | The spikiness of any direction, as a quadratic form |
| `Step1.lean` | A symmetry must send spikiest directions to spikiest directions |
| `SignedPerm.lean` | So it only reorders and flips axes, and the pattern rules that out |
| `Main.lean`, `Premises.lean` | The theorem |

## Check it yourself

[Install Lean](https://lean-lang.org/install/), then:

```bash
cd lean
lake exe cache get   # downloads a prebuilt Mathlib, several GB
lake build
lake env lean Axioms.lean   # lists what each theorem depends on: only Lean's three standard axioms
```
