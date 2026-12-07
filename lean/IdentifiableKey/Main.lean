import Mathlib
import IdentifiableKey.SignedPerm
import IdentifiableKey.Symmetry

/-!
Lean 4 (leanprover/lean4:v4.37.0-rc2) with Mathlib v4.37.0-rc2. Compiled with `lake build`; every proof is complete.

In words: the main theorem, Step 3 and the conclusion.

* `momentGraph μ` : the labelled co-activation graph of the law `μ`:
  `c i j = ∫ x_i² x_j² - 1`, `kappa i = ∫ x_i⁴ - 3`, `gamma i = ∫ x_i³`.
* `moments_of_signedPerm` : (H2) a law-preserving signed permutation preserves `c` and `kappa` and
  maps `gamma` with its sign.
* `symSet_trivial` : `Sym(P) = {1}` under (H1) `haxes`, (P2) `hrigid`, (P3) `hskew`.
* `rotation_identified` : then `R z_A =d z_B` iff `R = Q_B Q_Aᵀ`.
-/

set_option linter.unusedSectionVars false

namespace IdentifiableKey

open Matrix MeasureTheory

variable {k : Type*} [Fintype k] [DecidableEq k]

theorem signedPerm_mulVec_apply (π : Equiv.Perm k) (ε : k → ℝ) (x : k → ℝ) (i : k) :
    (signedPerm π ε *ᵥ x) (π i) = ε i * x i := by
  simp [signedPerm, Matrix.mulVec, dotProduct, π.injective.eq_iff, Finset.sum_ite_eq]

/-- The labelled co-activation graph of a law `μ` (the law of `s`). -/
noncomputable def momentGraph (μ : Measure (k → ℝ)) : AxisGraph k where
  c i j := ∫ x, (x i) ^ 2 * (x j) ^ 2 ∂μ - 1
  kappa i := ∫ x, (x i) ^ 4 ∂μ - 3
  gamma i := ∫ x, (x i) ^ 3 ∂μ

/-- (H2) discharged: a law-preserving signed permutation preserves the moments. -/
theorem moments_of_signedPerm (μ : Measure (k → ℝ)) (π : Equiv.Perm k) (ε : k → ℝ)
    (hε : ∀ i, ε i = 1 ∨ ε i = -1)
    (hG : μ.map (fun x => signedPerm π ε *ᵥ x) = μ) :
    (∀ i j, i ≠ j → (momentGraph μ).c (π i) (π j) = (momentGraph μ).c i j) ∧
    (∀ i, (momentGraph μ).kappa (π i) = (momentGraph μ).kappa i) ∧
    (∀ i, (momentGraph μ).gamma (π i) = ε i * (momentGraph μ).gamma i) := by
  have hsq : ∀ i, ε i ^ 2 = 1 := fun i => by rcases hε i with h | h <;> rw [h] <;> norm_num
  refine ⟨fun i j _ => ?_, fun i => ?_, fun i => ?_⟩
  · have h := integral_comp_of_sym μ _ hG (fun x => (x (π i)) ^ 2 * (x (π j)) ^ 2)
      (by fun_prop : Continuous fun x : k → ℝ => (x (π i)) ^ 2 * (x (π j)) ^ 2).aestronglyMeasurable
    simp only [signedPerm_mulVec_apply] at h
    have e : (fun x : k → ℝ => (ε i * x i) ^ 2 * (ε j * x j) ^ 2) = fun x => (x i) ^ 2 * (x j) ^ 2 := by
      funext x; rw [mul_pow, mul_pow, hsq, hsq]; ring
    rw [e] at h
    simp only [momentGraph]
    rw [h]
  · have h := integral_comp_of_sym μ _ hG (fun x => (x (π i)) ^ 4)
      (by fun_prop : Continuous fun x : k → ℝ => (x (π i)) ^ 4).aestronglyMeasurable
    simp only [signedPerm_mulVec_apply] at h
    have e : (fun x : k → ℝ => (ε i * x i) ^ 4) = fun x => (x i) ^ 4 := by
      funext x
      have : ε i ^ 4 = 1 := by rcases hε i with h | h <;> rw [h] <;> norm_num
      rw [mul_pow, this]; ring
    rw [e] at h
    simp only [momentGraph]
    rw [h]
  · have h := integral_comp_of_sym μ _ hG (fun x => (x (π i)) ^ 3)
      (by fun_prop : Continuous fun x : k → ℝ => (x (π i)) ^ 3).aestronglyMeasurable
    simp only [signedPerm_mulVec_apply] at h
    have e : (fun x : k → ℝ => (ε i * x i) ^ 3) = fun x => ε i * (x i) ^ 3 := by
      funext x
      have : ε i ^ 3 = ε i := by rcases hε i with h | h <;> rw [h] <;> norm_num
      rw [mul_pow, this]
    rw [e, integral_const_mul] at h
    simp only [momentGraph]
    rw [h]

/-- the main theorem, with (H1) as the explicit hypothesis `haxes`: every law-preserving orthogonal
matrix maps each basis vector to plus or minus a basis vector. (P2) is `hrigid`, (P3) is `hskew`. -/
theorem symSet_trivial (μ : Measure (k → ℝ))
    (haxes : ∀ G ∈ SymSet μ, ∀ i, ∃ j, ∃ e : ℝ, (e = 1 ∨ e = -1) ∧
      G *ᵥ (Pi.single i (1 : ℝ)) = e • Pi.single j (1 : ℝ))
    (hrigid : (momentGraph μ).Rigid) (hskew : ∀ i, (momentGraph μ).gamma i ≠ 0) :
    SymSet μ = {1} := by
  ext G
  constructor
  · rintro ⟨hGo, hGμ⟩
    refine eq_one_of_premises (momentGraph μ) G hGo (haxes G ⟨hGo, hGμ⟩) ?_ hrigid hskew
    intro π ε hε hGeq
    rw [hGeq] at hGμ
    exact moments_of_signedPerm μ π ε hε hGμ
  · intro hG
    rw [Set.mem_singleton_iff] at hG
    subst hG
    exact ⟨one_mem _, map_one_mulVec μ⟩

/-- The main theorem: under (H1), (P2), (P3), the only orthogonal `R` that maps
the law of `z_A = Q_A s` onto the law of `z_B = Q_B s` is `Q_B Q_Aᵀ`. -/
theorem rotation_identified (μ : Measure (k → ℝ)) (QA QB R : Matrix k k ℝ)
    (hA : QA ∈ Matrix.orthogonalGroup k ℝ) (hB : QB ∈ Matrix.orthogonalGroup k ℝ)
    (hR : R ∈ Matrix.orthogonalGroup k ℝ)
    (haxes : ∀ G ∈ SymSet μ, ∀ i, ∃ j, ∃ e : ℝ, (e = 1 ∨ e = -1) ∧
      G *ᵥ (Pi.single i (1 : ℝ)) = e • Pi.single j (1 : ℝ))
    (hrigid : (momentGraph μ).Rigid) (hskew : ∀ i, (momentGraph μ).gamma i ≠ 0) :
    ((μ.map (fun x => QA *ᵥ x)).map (fun x => R *ᵥ x) = μ.map (fun x => QB *ᵥ x))
      ↔ R = QB * QAᵀ :=
  aligned_unique_iff μ QA QB R hA hB hR (symSet_trivial μ haxes hrigid hskew)

end IdentifiableKey
