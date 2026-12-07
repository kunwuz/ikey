import Mathlib
import IdentifiableKey.Main

/-!
Lean 4 (leanprover/lean4:v4.37.0-rc2) with Mathlib v4.37.0-rc2. Compiled with `lake build`; every proof is complete.

In words: the main theorem, Step 1.

* `kurt_mulVec` : a law-preserving orthogonal `G` preserves the kurtosis of projections.
* `isLocalMaxOn_mulVec` : such a `G` maps local maximisers on the unit sphere to local maximisers.
* `maps_axes_of_maximisers` : (H1) follows from the statement of the proposition on axes (d),
  "the local maximisers of the kurtosis on the unit sphere are exactly the signed basis vectors".
* `rotation_identified_of_maximisers` : The main theorem with that statement (`hmax`,
  quantified over the points of the unit sphere), (P2) and (P3) as hypotheses. `hmax` is proved from
  (P1) in `Premises.lean`.
-/

set_option linter.unusedSectionVars false

namespace IdentifiableKey

open Matrix MeasureTheory Topology

variable {k : Type*} [Fintype k] [DecidableEq k]

/-- Excess kurtosis of the projection of the law `μ` on `w` (for unit `w` and identity covariance). -/
noncomputable def kurt (μ : Measure (k → ℝ)) (w : k → ℝ) : ℝ := ∫ x, (w ⬝ᵥ x) ^ 4 ∂μ - 3

/-- The unit sphere. -/
def sphere (k : Type*) [Fintype k] : Set (k → ℝ) := {w | ∑ a, w a ^ 2 = 1}

theorem dot_mulVec_transpose (G : Matrix k k ℝ) (w x : k → ℝ) :
    w ⬝ᵥ (Gᵀ *ᵥ x) = (G *ᵥ w) ⬝ᵥ x := by
  rw [Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]

/-- Step 1 of the main theorem: a law-preserving orthogonal `G` preserves the kurtosis. -/
theorem kurt_mulVec (μ : Measure (k → ℝ)) (G : Matrix k k ℝ) (hG : G ∈ SymSet μ) (w : k → ℝ) :
    kurt μ (G *ᵥ w) = kurt μ w := by
  obtain ⟨hGo, hGμ⟩ := hG
  have hGtG : Gᵀ * G = 1 := by simpa using (Matrix.mem_orthogonalGroup_iff' k ℝ).mp hGo
  have h := integral_comp_of_sym μ G hGμ (fun x => (w ⬝ᵥ (Gᵀ *ᵥ x)) ^ 4)
    (by fun_prop : Continuous fun x : k → ℝ => (w ⬝ᵥ (Gᵀ *ᵥ x)) ^ 4).aestronglyMeasurable
  simp only [Matrix.mulVec_mulVec, hGtG, Matrix.one_mulVec, dot_mulVec_transpose] at h
  simp only [kurt]
  rw [h]

theorem sphere_mulVec (G : Matrix k k ℝ) (hGo : G ∈ Matrix.orthogonalGroup k ℝ) (w : k → ℝ)
    (hw : w ∈ sphere k) : G *ᵥ w ∈ sphere k := by
  have hGtG : Gᵀ * G = 1 := by simpa using (Matrix.mem_orthogonalGroup_iff' k ℝ).mp hGo
  have e : ∀ v : k → ℝ, ∑ a, v a ^ 2 = v ⬝ᵥ v := fun v => by simp [dotProduct, sq]
  show ∑ a, (G *ᵥ w) a ^ 2 = 1
  have hw' : ∑ a, w a ^ 2 = 1 := hw
  rw [e, ← dot_mulVec_transpose, Matrix.mulVec_mulVec, hGtG, Matrix.one_mulVec, ← e, hw']

theorem single_mem_sphere (i : k) : (Pi.single i (1 : ℝ) : k → ℝ) ∈ sphere k := by
  show ∑ a, (Pi.single i (1 : ℝ) : k → ℝ) a ^ 2 = 1
  have e : ∀ a, (Pi.single i (1 : ℝ) : k → ℝ) a ^ 2 = (Pi.single i (1 : ℝ) : k → ℝ) a := by
    intro a
    by_cases ha : a = i
    · subst ha; simp
    · simp [ha]
  simp only [e]
  simp

/-- A map that preserves `f` and the sphere sends local maximisers on the sphere to local maximisers. -/
theorem isLocalMaxOn_mulVec (f : (k → ℝ) → ℝ) (G : Matrix k k ℝ)
    (hGo : G ∈ Matrix.orthogonalGroup k ℝ) (hf : ∀ w, f (G *ᵥ w) = f w) (w0 : k → ℝ)
    (h : IsLocalMaxOn f (sphere k) w0) : IsLocalMaxOn f (sphere k) (G *ᵥ w0) := by
  have hGtG : Gᵀ * G = 1 := by simpa using (Matrix.mem_orthogonalGroup_iff' k ℝ).mp hGo
  have hGGt : G * Gᵀ = 1 := by simpa using (Matrix.mem_orthogonalGroup_iff k ℝ).mp hGo
  have hGt : Gᵀ ∈ Matrix.orthogonalGroup k ℝ := by
    rw [Matrix.mem_orthogonalGroup_iff]
    simp [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial, hGtG]
  have hcont : ContinuousWithinAt (fun x : k → ℝ => Gᵀ *ᵥ x) (sphere k) (G *ᵥ w0) :=
    (by fun_prop : Continuous fun x : k → ℝ => Gᵀ *ᵥ x).continuousWithinAt
  have hmaps : Set.MapsTo (fun x : k → ℝ => Gᵀ *ᵥ x) (sphere k) (sphere k) :=
    fun x hx => sphere_mulVec Gᵀ hGt x hx
  have htend := hcont.tendsto_nhdsWithin hmaps
  have hback : Gᵀ *ᵥ (G *ᵥ w0) = w0 := by rw [Matrix.mulVec_mulVec, hGtG, Matrix.one_mulVec]
  simp only [hback] at htend
  have hinv : ∀ x, f (Gᵀ *ᵥ x) = f x := fun x => by
    have := hf (Gᵀ *ᵥ x)
    rw [Matrix.mulVec_mulVec, hGGt, Matrix.one_mulVec] at this
    exact this.symm
  refine (htend.eventually h).mono fun x hx => ?_
  rw [hinv x] at hx
  rw [hf w0]
  exact hx

/-- (H1) reduced to the proposition on axes (d): if the local maximisers of the kurtosis on the unit
sphere are exactly the signed basis vectors, every law-preserving orthogonal `G` maps each basis
vector to plus or minus a basis vector. -/
theorem maps_axes_of_maximisers (μ : Measure (k → ℝ))
    (hmax : ∀ w ∈ sphere k, (IsLocalMaxOn (kurt μ) (sphere k) w ↔
      ∃ j, ∃ e : ℝ, (e = 1 ∨ e = -1) ∧ w = e • Pi.single j (1 : ℝ))) :
    ∀ G ∈ SymSet μ, ∀ i, ∃ j, ∃ e : ℝ, (e = 1 ∨ e = -1) ∧
      G *ᵥ (Pi.single i (1 : ℝ)) = e • Pi.single j (1 : ℝ) := by
  intro G hG i
  have hmem : (Pi.single i (1 : ℝ) : k → ℝ) ∈ sphere k := single_mem_sphere i
  have h0 : IsLocalMaxOn (kurt μ) (sphere k) (Pi.single i (1 : ℝ)) :=
    (hmax _ hmem).mpr ⟨i, 1, Or.inl rfl, by simp⟩
  exact (hmax _ (sphere_mulVec G hG.1 _ hmem)).mp
    (isLocalMaxOn_mulVec (kurt μ) G hG.1 (kurt_mulVec μ G hG) _ h0)

/-- The main theorem, with the proposition on axes (d) as the hypothesis `hmax`. -/
theorem rotation_identified_of_maximisers (μ : Measure (k → ℝ)) (QA QB R : Matrix k k ℝ)
    (hA : QA ∈ Matrix.orthogonalGroup k ℝ) (hB : QB ∈ Matrix.orthogonalGroup k ℝ)
    (hR : R ∈ Matrix.orthogonalGroup k ℝ)
    (hmax : ∀ w ∈ sphere k, (IsLocalMaxOn (kurt μ) (sphere k) w ↔
      ∃ j, ∃ e : ℝ, (e = 1 ∨ e = -1) ∧ w = e • Pi.single j (1 : ℝ)))
    (hrigid : (momentGraph μ).Rigid) (hskew : ∀ i, (momentGraph μ).gamma i ≠ 0) :
    ((μ.map (fun x => QA *ᵥ x)).map (fun x => R *ᵥ x) = μ.map (fun x => QB *ᵥ x))
      ↔ R = QB * QAᵀ :=
  rotation_identified μ QA QB R hA hB hR (maps_axes_of_maximisers μ hmax) hrigid hskew

end IdentifiableKey
