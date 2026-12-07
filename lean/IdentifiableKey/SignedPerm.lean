import Mathlib

/-!
Lean 4 (leanprover/lean4:v4.37.0-rc2) with Mathlib v4.37.0-rc2. Compiled with `lake build`; every proof is complete.

In words: Theorem "The rotation is identified without pairs", Steps 2 to 4 of its proof. No measure theory in this file.

* `exists_signedPerm_of_maps_axes` : an orthogonal matrix that sends every basis vector to plus or
  minus a basis vector is a signed permutation matrix (Step 2).
* `signedPerm_data_trivial` : a signed permutation whose permutation preserves the labelled
  co-activation graph and whose signs satisfy `gamma (π i) = ε i * gamma i` is trivial, if the graph
  has no non-trivial automorphism (P2) and no skewness is zero (P3) (Steps 3 and 4).
* `eq_one_of_premises` : the two together, `G = 1`. Its hypotheses `haxes` (H1) and `hmom` (H2) are
  discharged in `Step1.lean` and `Main.lean`.
-/


namespace IdentifiableKey

open Matrix

variable {k : Type*}

/-- The labelled co-activation graph: edge weights `c i j` (used only for `i ≠ j`),
node labels `kappa i` (excess kurtosis) and `gamma i` (skewness). -/
structure AxisGraph (k : Type*) where
  c : k → k → ℝ
  kappa : k → ℝ
  gamma : k → ℝ

/-- `π` preserves edge weights, kurtosis and absolute skewness. This is the condition in (P2). -/
def AxisGraph.IsAut (Γ : AxisGraph k) (π : Equiv.Perm k) : Prop :=
  (∀ i j, i ≠ j → Γ.c (π i) (π j) = Γ.c i j) ∧
  (∀ i, Γ.kappa (π i) = Γ.kappa i) ∧
  (∀ i, |Γ.gamma (π i)| = |Γ.gamma i|)

/-- (P2): the graph has no non-trivial automorphism. -/
def AxisGraph.Rigid (Γ : AxisGraph k) : Prop :=
  ∀ π : Equiv.Perm k, Γ.IsAut π → π = 1

variable [Fintype k] [DecidableEq k]

/-- The matrix `G` with `G e_i = ε i • e_{π i}`. -/
def signedPerm (π : Equiv.Perm k) (ε : k → ℝ) : Matrix k k ℝ :=
  Matrix.of fun a i => if a = π i then ε i else 0

theorem signedPerm_one : signedPerm (1 : Equiv.Perm k) (fun _ => (1 : ℝ)) = 1 := by
  ext a i
  by_cases h : a = i <;> simp [signedPerm, Matrix.one_apply, h]

/-- Steps 3 and 4. -/
theorem signedPerm_data_trivial (Γ : AxisGraph k) (π : Equiv.Perm k) (ε : k → ℝ)
    (hε : ∀ i, ε i = 1 ∨ ε i = -1)
    (hc : ∀ i j, i ≠ j → Γ.c (π i) (π j) = Γ.c i j)
    (hκ : ∀ i, Γ.kappa (π i) = Γ.kappa i)
    (hγ : ∀ i, Γ.gamma (π i) = ε i * Γ.gamma i)
    (hrigid : Γ.Rigid) (hskew : ∀ i, Γ.gamma i ≠ 0) :
    π = 1 ∧ ∀ i, ε i = 1 := by
  have hπ : π = 1 := by
    apply hrigid
    refine ⟨hc, hκ, fun i => ?_⟩
    rw [hγ i, abs_mul]
    rcases hε i with h | h <;> simp [h]
  refine ⟨hπ, fun i => ?_⟩
  have h := hγ i
  rw [hπ] at h
  simp only [Equiv.Perm.coe_one, id_eq] at h
  rcases hε i with h1 | h1
  · exact h1
  · exfalso
    rw [h1] at h
    exact hskew i (by linarith)

/-- An orthogonal matrix is injective as a map on vectors. -/
theorem mulVec_injective_of_orthogonal (G : Matrix k k ℝ)
    (hG : G ∈ Matrix.orthogonalGroup k ℝ) : Function.Injective (fun v : k → ℝ => G *ᵥ v) := by
  have hGG : star G * G = 1 := (Matrix.mem_orthogonalGroup_iff' k ℝ).mp hG
  intro v w hvw
  have h1 : star G *ᵥ (G *ᵥ v) = star G *ᵥ (G *ᵥ w) := by
    simpa using congrArg (fun x => star G *ᵥ x) hvw
  simpa [Matrix.mulVec_mulVec, hGG] using h1

/-- Step 2. -/
theorem exists_signedPerm_of_maps_axes (G : Matrix k k ℝ)
    (hG : G ∈ Matrix.orthogonalGroup k ℝ)
    (haxes : ∀ i, ∃ j, ∃ e : ℝ, (e = 1 ∨ e = -1) ∧
      G *ᵥ (Pi.single i (1 : ℝ)) = e • Pi.single j (1 : ℝ)) :
    ∃ (π : Equiv.Perm k) (ε : k → ℝ), (∀ i, ε i = 1 ∨ ε i = -1) ∧ G = signedPerm π ε := by
  choose f ε hε hf using haxes
  have hinj := mulVec_injective_of_orthogonal G hG
  -- f is injective: otherwise G (ε j • e_i) = G (ε i • e_j) for some i ≠ j
  have hfinj : Function.Injective f := by
    intro i j hij
    by_contra hne
    have h1 : G *ᵥ (ε j • Pi.single i (1 : ℝ)) = G *ᵥ (ε i • Pi.single j (1 : ℝ)) := by
      rw [Matrix.mulVec_smul, Matrix.mulVec_smul, hf i, hf j, hij, smul_smul, smul_smul, mul_comm]
    have h2 : ε j • Pi.single i (1 : ℝ) = ε i • Pi.single j (1 : ℝ) := hinj h1
    have h3 := congrFun h2 i
    have hji : j ≠ i := fun h => hne h.symm
    simp [hji] at h3
    -- h3 : ε j = 0, impossible
    rcases hε j with h | h <;> simp [h] at h3
  let π : Equiv.Perm k := Equiv.ofBijective f (Finite.injective_iff_bijective.mp hfinj)
  refine ⟨π, ε, hε, ?_⟩
  ext a i
  have h := congrFun (hf i) a
  -- (G *ᵥ Pi.single i 1) a = G a i   (Mathlib: `Matrix.mulVec_single_one` or `Matrix.mulVec_single`)
  simpa [signedPerm, π, Matrix.mulVec_single, Pi.single_apply, eq_comm] using h

/-- Steps 2 to 4 of the main theorem: under (H1), (H2), (P2), (P3), `G = 1`. -/
theorem eq_one_of_premises (Γ : AxisGraph k) (G : Matrix k k ℝ)
    (hG : G ∈ Matrix.orthogonalGroup k ℝ)
    (haxes : ∀ i, ∃ j, ∃ e : ℝ, (e = 1 ∨ e = -1) ∧
      G *ᵥ (Pi.single i (1 : ℝ)) = e • Pi.single j (1 : ℝ))
    (hmom : ∀ (π : Equiv.Perm k) (ε : k → ℝ), (∀ i, ε i = 1 ∨ ε i = -1) → G = signedPerm π ε →
      (∀ i j, i ≠ j → Γ.c (π i) (π j) = Γ.c i j) ∧
      (∀ i, Γ.kappa (π i) = Γ.kappa i) ∧
      (∀ i, Γ.gamma (π i) = ε i * Γ.gamma i))
    (hrigid : Γ.Rigid) (hskew : ∀ i, Γ.gamma i ≠ 0) : G = 1 := by
  obtain ⟨π, ε, hε, hGeq⟩ := exists_signedPerm_of_maps_axes G hG haxes
  obtain ⟨hc, hκ, hγ⟩ := hmom π ε hε hGeq
  obtain ⟨hπ, hε1⟩ := signedPerm_data_trivial Γ π ε hε hc hκ hγ hrigid hskew
  have hfun : ε = fun _ => (1 : ℝ) := funext hε1
  rw [hGeq, hπ, hfun]
  exact signedPerm_one

end IdentifiableKey
