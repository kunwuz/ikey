import Mathlib

/-!
Lean 4 (leanprover/lean4:v4.37.0-rc2) with Mathlib v4.37.0-rc2. Compiled with `lake build`; every proof is complete.

In words: Theorem "What two unpaired clouds determine".
The law of `s` is a measure `μ` on `k → ℝ`, the law of `Q s` is the pushforward `μ.map (Q *ᵥ ·)`, and
equality in law is equality of measures. Nothing is assumed in place of a measure-theoretic fact.

* `aligned_iff` : `R z_A =d z_B` iff `Q_Bᵀ R Q_A` preserves the law of `s`.
* `aligned_unique_iff` : if `Sym(P) = 1`, then `R z_A =d z_B` iff `R = Q_B Q_Aᵀ`.
* `integral_comp_of_sym` : a law-preserving `G` preserves every integral (equal laws, equal moments).
-/


namespace IdentifiableKey

open Matrix MeasureTheory

variable {k : Type*} [Fintype k] [DecidableEq k]

theorem measurable_mulVec (G : Matrix k k ℝ) : Measurable (fun x : k → ℝ => G *ᵥ x) := by
  -- a linear map between finite-dimensional real spaces is continuous, hence measurable
  have h : Continuous (fun x : k → ℝ => G *ᵥ x) :=
    (LinearMap.continuous_of_finiteDimensional (Matrix.mulVecLin G))
  exact h.measurable

theorem map_mulVec_map_mulVec (μ : Measure (k → ℝ)) (A B : Matrix k k ℝ) :
    (μ.map (fun x => B *ᵥ x)).map (fun x => A *ᵥ x) = μ.map (fun x => (A * B) *ᵥ x) := by
  rw [Measure.map_map (measurable_mulVec A) (measurable_mulVec B)]
  congr 1
  funext x
  simp [Function.comp, Matrix.mulVec_mulVec]

theorem map_one_mulVec (μ : Measure (k → ℝ)) : μ.map (fun x => (1 : Matrix k k ℝ) *ᵥ x) = μ := by
  simp [Matrix.one_mulVec, Measure.map_id']

/-- Sym(P): orthogonal matrices that preserve the law. -/
def SymSet (μ : Measure (k → ℝ)) : Set (Matrix k k ℝ) :=
  {G | G ∈ Matrix.orthogonalGroup k ℝ ∧ μ.map (fun x => G *ᵥ x) = μ}

/-- R z_A =d z_B  iff  G = Q_Bᵀ R Q_A preserves the law of s. (Orthogonality of G is separate.) -/
theorem aligned_iff (μ : Measure (k → ℝ)) (QA QB R : Matrix k k ℝ)
    (hB : QB ∈ Matrix.orthogonalGroup k ℝ) :
    ((μ.map (fun x => QA *ᵥ x)).map (fun x => R *ᵥ x) = μ.map (fun x => QB *ᵥ x))
      ↔ μ.map (fun x => (QBᵀ * R * QA) *ᵥ x) = μ := by
  have hBtB : QBᵀ * QB = 1 := by
    simpa using (Matrix.mem_orthogonalGroup_iff' k ℝ).mp hB
  have hBBt : QB * QBᵀ = 1 := by
    simpa using (Matrix.mem_orthogonalGroup_iff k ℝ).mp hB
  rw [map_mulVec_map_mulVec]
  constructor
  · intro h
    -- push both sides forward by Q_Bᵀ
    have h' := congrArg (fun ν : Measure (k → ℝ) => ν.map (fun x => QBᵀ *ᵥ x)) h
    simp only [map_mulVec_map_mulVec] at h'
    rw [hBtB, map_one_mulVec, ← Matrix.mul_assoc] at h'
    exact h'
  · intro h
    -- push both sides forward by Q_B
    have h' := congrArg (fun ν : Measure (k → ℝ) => ν.map (fun x => QB *ᵥ x)) h
    simp only [map_mulVec_map_mulVec] at h'
    -- QB * (QBᵀ * R * QA) = R * QA
    have e : QB * (QBᵀ * R * QA) = R * QA := by
      rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, hBBt, Matrix.one_mul]
    rw [e] at h'
    exact h'

/-- If Sym(P) is trivial, the only orthogonal R with R z_A =d z_B is Q_B Q_Aᵀ. -/
theorem aligned_unique_iff (μ : Measure (k → ℝ)) (QA QB R : Matrix k k ℝ)
    (hA : QA ∈ Matrix.orthogonalGroup k ℝ) (hB : QB ∈ Matrix.orthogonalGroup k ℝ)
    (hR : R ∈ Matrix.orthogonalGroup k ℝ) (htriv : SymSet μ = {1}) :
    ((μ.map (fun x => QA *ᵥ x)).map (fun x => R *ᵥ x) = μ.map (fun x => QB *ᵥ x))
      ↔ R = QB * QAᵀ := by
  have hAAt : QA * QAᵀ = 1 := by simpa using (Matrix.mem_orthogonalGroup_iff k ℝ).mp hA
  have hAtA : QAᵀ * QA = 1 := by simpa using (Matrix.mem_orthogonalGroup_iff' k ℝ).mp hA
  have hBBt : QB * QBᵀ = 1 := by simpa using (Matrix.mem_orthogonalGroup_iff k ℝ).mp hB
  have hBtB : QBᵀ * QB = 1 := by simpa using (Matrix.mem_orthogonalGroup_iff' k ℝ).mp hB
  rw [aligned_iff μ QA QB R hB]
  constructor
  · intro h
    -- G = Q_Bᵀ R Q_A is orthogonal (a product of orthogonal matrices) and preserves the law, so G = 1
    have hBt : QBᵀ ∈ Matrix.orthogonalGroup k ℝ := by
      rw [Matrix.mem_orthogonalGroup_iff]
      simp [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial, hBtB]
    have hGorth : QBᵀ * R * QA ∈ Matrix.orthogonalGroup k ℝ := mul_mem (mul_mem hBt hR) hA
    have hG : QBᵀ * R * QA ∈ SymSet μ := ⟨hGorth, h⟩
    rw [htriv, Set.mem_singleton_iff] at hG
    -- R = Q_B (Q_Bᵀ R Q_A) Q_Aᵀ = Q_B Q_Aᵀ
    calc R = QB * QBᵀ * R * (QA * QAᵀ) := by rw [hBBt, hAAt, Matrix.one_mul, Matrix.mul_one]
      _ = QB * (QBᵀ * R * QA) * QAᵀ := by simp only [Matrix.mul_assoc]
      _ = QB * QAᵀ := by rw [hG, Matrix.mul_one]
  · intro h
    subst h
    have e : QBᵀ * (QB * QAᵀ) * QA = 1 := by
      rw [← Matrix.mul_assoc, hBtB, Matrix.one_mul, hAtA]
    rw [e, map_one_mulVec]

/-- Equal laws have equal integrals: the bridge to hypothesis (H2) of SignedPerm.lean.
Take `φ x = (x i)^2 * (x j)^2`, `(x i)^4`, `(x i)^3` to get the statements about c, kappa, gamma. -/
theorem integral_comp_of_sym (μ : Measure (k → ℝ)) (G : Matrix k k ℝ)
    (hG : μ.map (fun x => G *ᵥ x) = μ) (φ : (k → ℝ) → ℝ) (hφ : AEStronglyMeasurable φ μ) :
    ∫ x, φ (G *ᵥ x) ∂μ = ∫ x, φ x ∂μ := by
  have hφ' : AEStronglyMeasurable φ (μ.map (fun x => G *ᵥ x)) := by rw [hG]; exact hφ
  have h := integral_map (measurable_mulVec G).aemeasurable hφ'
  rw [hG] at h
  exact h.symm

end IdentifiableKey
