import Mathlib

/-!
Lean 4 (leanprover/lean4:v4.37.0-rc2) with Mathlib v4.37.0-rc2. Compiled with `lake build`; every proof is complete.

In words: Proposition "Each model's sparse axes survive dependence". This file checks its algebra. `qf M u` is q(u) = uᵀ M u.

  (a)  `fourth_moment_identity` : for a 4-tensor `T` of energy type (it vanishes unless the four indices
       pair up) the fourth moment of `wᵀ s` is `3 ΣΣ w_i² w_j² m_ij - 2 Σ w_i⁴ m_ii`.
       `kurtosis_eq_qf`         : with `|w| = 1`, excess kurtosis = uᵀ M u, `u_i = w_i²`,
                                  `M_ii = m_ii - 3 = κ_i`, `M_ij = 3 (m_ij - 1) = 3 c_ij`.
  (b)  `vertex_strict_max`      : if `M i j < M i i` for all `j ≠ i`, the vertex `e_i` is a strict local
                                  maximiser of `q` on the simplex.
       `vertex_not_max`         : if `M i j > M i i` for some `j`, points of the simplex arbitrarily
                                  close to `e_i` (on the edge to `e_j`, `mem_simplex_edge`) have a larger value.
  (c)  `nonvertex_not_max`      : a point of the simplex with two positive coordinates `i ≠ j` is not a
                                  local maximiser when `M i i + M j j > 2 M i j`.

The passage between the unit sphere and the simplex is in `Premises.lean`.
The tensor `T a b c d` stands for the moment E[s_a s_b s_c s_d]; that it comes from a law is not used.
"Local" is stated with explicit boxes or radii, not with Mathlib's `IsLocalMaxOn`.
-/


set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false

namespace IdentifiableKey

open Matrix BigOperators

variable {k : Type*} [Fintype k] [DecidableEq k]


def qf (M : Matrix k k ℝ) (u : k → ℝ) : ℝ := u ⬝ᵥ (M *ᵥ u)

theorem qf_eq_sum (M : Matrix k k ℝ) (u : k → ℝ) : qf M u = ∑ a, ∑ b, u a * M a b * u b := by
  simp only [qf, dotProduct, Matrix.mulVec, Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring


/-! ### (a) the fourth-moment identity -/


def Paired (a b c d : k) : Prop := (a = b ∧ c = d) ∨ (a = c ∧ b = d) ∨ (a = d ∧ b = c)

theorem fourth_moment_pointwise (T : k → k → k → k → ℝ) (m : k → k → ℝ)
    (hodd : ∀ a b c d, ¬ Paired a b c d → T a b c d = 0)
    (h1 : ∀ i j, T i i j j = m i j) (h2 : ∀ i j, T i j i j = m i j) (h3 : ∀ i j, T i j j i = m i j)
    (w : k → ℝ) (a b c d : k) :
    w a * w b * w c * w d * T a b c d =
      (if a = b then (if c = d then w a ^ 2 * w c ^ 2 * m a c else 0) else 0)
      + (if a = c then (if b = d then w a ^ 2 * w b ^ 2 * m a b else 0) else 0)
      + (if a = d then (if b = c then w a ^ 2 * w b ^ 2 * m a b else 0) else 0)
      - 2 * (if a = b then (if a = c then (if a = d then w a ^ 4 * m a a else 0) else 0) else 0) := by
  by_cases hab : a = b
  · subst hab
    by_cases hcd : c = d
    · subst hcd
      by_cases hac : a = c
      · subst hac; simp only [↓reduceIte, h1]; ring
      · simp only [↓reduceIte, hac, h1]; ring
    · by_cases hac : a = c
      · subst hac
        have hP : ¬ Paired a a a d := by
          rintro (⟨-, h⟩ | ⟨-, h⟩ | ⟨h, -⟩)
          · exact hcd h
          · exact hcd h
          · exact hcd h
        simp only [↓reduceIte, hcd, hodd _ _ _ _ hP]; ring
      · have hP : ¬ Paired a a c d := by
          rintro (⟨-, h⟩ | ⟨h, -⟩ | ⟨-, h⟩)
          · exact hcd h
          · exact hac h
          · exact hac h
        simp [hcd, hac, hodd _ _ _ _ hP]
  · by_cases hac : a = c
    · subst hac
      by_cases hbd : b = d
      · subst hbd; simp only [↓reduceIte, hab, h2]; ring
      · have hP : ¬ Paired a b a d := by
          rintro (⟨h, -⟩ | ⟨-, h⟩ | ⟨h, h'⟩)
          · exact hab h
          · exact hbd h
          · exact hab h'.symm
        have hba : ¬ b = a := fun h => hab h.symm
        simp [hab, hba, hbd, hodd _ _ _ _ hP]
    · by_cases had : a = d
      · subst had
        by_cases hbc : b = c
        · subst hbc; simp only [↓reduceIte, hab, h3]; ring
        · have hP : ¬ Paired a b c a := by
            rintro (⟨h, -⟩ | ⟨h, -⟩ | ⟨-, h⟩)
            · exact hab h
            · exact hac h
            · exact hbc h
          simp only [↓reduceIte, hab, hac, hbc, hodd _ _ _ _ hP]; ring
      · have hP : ¬ Paired a b c d := by
          rintro (⟨h, -⟩ | ⟨h, -⟩ | ⟨h, -⟩)
          · exact hab h
          · exact hac h
          · exact had h
        simp only [↓reduceIte, hab, hac, had, hodd _ _ _ _ hP]; ring

theorem fourth_moment_identity (T : k → k → k → k → ℝ) (m : k → k → ℝ)
    (hodd : ∀ a b c d, ¬ Paired a b c d → T a b c d = 0)
    (h1 : ∀ i j, T i i j j = m i j) (h2 : ∀ i j, T i j i j = m i j) (h3 : ∀ i j, T i j j i = m i j)
    (w : k → ℝ) :
    ∑ a, ∑ b, ∑ c, ∑ d, w a * w b * w c * w d * T a b c d
      = 3 * ∑ i, ∑ j, w i ^ 2 * w j ^ 2 * m i j - 2 * ∑ i, w i ^ 4 * m i i := by
  simp only [fourth_moment_pointwise T m hodd h1 h2 h3 w]
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  simp [Finset.sum_ite_eq, Finset.sum_ite_eq']
  ring
def kurtMatrix (m : k → k → ℝ) : Matrix k k ℝ :=
  Matrix.of fun i j => if i = j then m i i - 3 else 3 * (m i j - 1)

theorem kurtosis_eq_qf (m : k → k → ℝ) (w : k → ℝ) (hw : ∑ i, w i ^ 2 = 1) :
    (3 * ∑ i, ∑ j, w i ^ 2 * w j ^ 2 * m i j - 2 * ∑ i, w i ^ 4 * m i i) - 3
      = qf (kurtMatrix m) (fun i => w i ^ 2) := by
  have hterm : ∀ i j, w i ^ 2 * kurtMatrix m i j * w j ^ 2 =
      3 * (w i ^ 2 * w j ^ 2 * m i j) - 3 * (w i ^ 2 * w j ^ 2)
        + (if i = j then -2 * (w i ^ 4 * m i i) else 0) := by
    intro i j
    by_cases h : i = j
    · subst h; simp only [kurtMatrix, Matrix.of_apply, ↓reduceIte]; ring
    · simp only [kurtMatrix, Matrix.of_apply, h, ↓reduceIte]; ring
  have hsq' : ∑ i, ∑ j, w i ^ 2 * w j ^ 2 = 1 := by
    rw [← Finset.sum_mul_sum, hw]; ring
  rw [qf_eq_sum]
  have e : ∑ x, w x ^ 2 * ∑ x, w x ^ 2 = 1 := by
    rw [← Finset.sum_mul, hw]; norm_num
  simp only [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
    Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
  linarith [e]


/-! ### (c) no local maximiser away from the vertices -/

theorem qf_second_difference (M : Matrix k k ℝ) (u d : k → ℝ) :
    qf M (u + d) + qf M (u - d) - 2 * qf M u = 2 * qf M d := by
  simp only [qf, Matrix.mulVec_add, Matrix.mulVec_sub, dotProduct_add, add_dotProduct,
    dotProduct_sub, sub_dotProduct]
  ring

theorem qf_smul (M : Matrix k k ℝ) (η : ℝ) (d : k → ℝ) : qf M (η • d) = η ^ 2 * qf M d := by
  simp only [qf, Matrix.mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]
  ring

/-- `dᵀ M d` for `d = e_i - e_j`. -/
theorem qf_edge (M : Matrix k k ℝ) (hM : M.IsSymm) (i j : k) :
    qf M (Pi.single i (1 : ℝ) - Pi.single j (1 : ℝ)) = M i i + M j j - 2 * M i j := by
  have hji : M j i = M i j := hM.apply i j
  simp only [qf, Matrix.mulVec_sub, dotProduct_sub, sub_dotProduct, Matrix.mulVec_single,
    single_dotProduct, Pi.sub_apply, mul_one, one_mul]
  simp [hji]
  ring

/-- If `M i i + M j j > 2 M i j`, then for every step `η > 0` one of `u ± η (e_i - e_j)` has a
larger value of `q` than `u`. -/
theorem exists_larger_near (M : Matrix k k ℝ) (hM : M.IsSymm) (u : k → ℝ) (i j : k)
    (hpos : 0 < M i i + M j j - 2 * M i j) (η : ℝ) (hη : 0 < η) :
    qf M u < qf M (u + η • (Pi.single i (1 : ℝ) - Pi.single j (1 : ℝ))) ∨
    qf M u < qf M (u - η • (Pi.single i (1 : ℝ) - Pi.single j (1 : ℝ))) := by
  have h := qf_second_difference M u (η • (Pi.single i (1 : ℝ) - Pi.single j (1 : ℝ)))
  rw [qf_smul, qf_edge M hM i j] at h
  have h3 : 0 < η ^ 2 * (M i i + M j j - 2 * M i j) := by positivity
  by_contra hcon
  rw [not_or, not_lt, not_lt] at hcon
  linarith [hcon.1, hcon.2]

/-- The probability simplex. -/
def simplex (k : Type*) [Fintype k] : Set (k → ℝ) := {u | (∀ a, 0 ≤ u a) ∧ ∑ a, u a = 1}

/-- The two comparison points stay in the simplex when `η ≤ min (u i) (u j)`. -/
theorem mem_simplex_move (u : k → ℝ) (hu : u ∈ simplex k) (i j : k) (hij : i ≠ j)
    (η : ℝ) (hη : 0 ≤ η) (hi : η ≤ u i) (hj : η ≤ u j) :
    u + η • (Pi.single i (1 : ℝ) - Pi.single j (1 : ℝ)) ∈ simplex k ∧
    u - η • (Pi.single i (1 : ℝ) - Pi.single j (1 : ℝ)) ∈ simplex k := by
  obtain ⟨hnn, hsum⟩ := hu
  have hji : j ≠ i := fun h => hij h.symm
  constructor
  · refine ⟨fun a => ?_, ?_⟩
    · have := hnn a
      by_cases hai : a = i
      · subst hai; simp [hij]; linarith
      · by_cases haj : a = j
        · subst haj; simp [hji]; linarith
        · simp [hai, haj]; linarith
    · simp [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_sub_distrib, hsum]
  · refine ⟨fun a => ?_, ?_⟩
    · have := hnn a
      by_cases hai : a = i
      · subst hai; simp [hij]; linarith
      · by_cases haj : a = j
        · subst haj; simp [hji]; linarith
        · simp [hai, haj]; linarith
    · simp [Finset.sum_sub_distrib, ← Finset.mul_sum, hsum]

/-- the proposition on axes (c), on the simplex: a point with two positive coordinates `i ≠ j` is not a
local maximiser of `q` when `M i i + M j j > 2 M i j`. Every neighbourhood (here: every box of
half-width `ε`) contains a point of the simplex with a larger value. -/
theorem nonvertex_not_max (M : Matrix k k ℝ) (hM : M.IsSymm) (u : k → ℝ) (hu : u ∈ simplex k)
    (i j : k) (hij : i ≠ j) (hi : 0 < u i) (hj : 0 < u j)
    (hpos : 0 < M i i + M j j - 2 * M i j) :
    ∀ ε : ℝ, ε > 0 → ∃ u' ∈ simplex k, (∀ a, |u' a - u a| ≤ ε) ∧ qf M u < qf M u' := by
  intro ε hε
  obtain ⟨η, hηdef⟩ : ∃ η : ℝ, η = min ε (min (u i) (u j)) := ⟨_, rfl⟩
  have hηpos : 0 < η := by rw [hηdef]; exact lt_min hε (lt_min hi hj)
  have h1 : η ≤ u i := by rw [hηdef]; exact le_trans (min_le_right _ _) (min_le_left _ _)
  have h2 : η ≤ u j := by rw [hηdef]; exact le_trans (min_le_right _ _) (min_le_right _ _)
  have hηε : η ≤ ε := by rw [hηdef]; exact min_le_left _ _
  obtain ⟨hp, hm⟩ := mem_simplex_move u hu i j hij η hηpos.le h1 h2
  have hji : j ≠ i := fun h => hij h.symm
  have hclose : ∀ a, |η * ((Pi.single i (1 : ℝ) : k → ℝ) a - (Pi.single j (1 : ℝ) : k → ℝ) a)| ≤ ε := by
    intro a
    by_cases hai : a = i
    · subst hai; simp [hij, abs_of_pos hηpos, hηε]
    · by_cases haj : a = j
      · subst haj; simp [hji, abs_of_pos hηpos, hηε]
      · simp [hai, haj, hε.le]
  rcases exists_larger_near M hM u i j hpos η hηpos with h | h
  · exact ⟨_, hp, fun a => by simpa using hclose a, h⟩
  · refine ⟨_, hm, fun a => ?_, h⟩
    have := hclose a
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, sub_sub_cancel_left, abs_neg]
    exact this

/-! ### (b) the vertices -/

theorem qf_single (M : Matrix k k ℝ) (i : k) : qf M (Pi.single i (1 : ℝ)) = M i i := by
  simp [qf, Matrix.mulVec_single, single_dotProduct]

theorem qf_vertex_expand (M : Matrix k k ℝ) (hM : M.IsSymm) (i : k) (d : k → ℝ) :
    qf M (Pi.single i (1 : ℝ) + d) = M i i + 2 * (M *ᵥ d) i + qf M d := by
  have hsym : d ⬝ᵥ (M *ᵥ Pi.single i (1 : ℝ)) = (M *ᵥ d) i := by
    have e1 : M *ᵥ Pi.single i (1 : ℝ) = fun a => M a i := by
      ext a; simp [Matrix.mulVec_single]
    rw [e1]
    simp only [dotProduct, Matrix.mulVec]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [hM.apply a i]; ring
  have h0 : Pi.single i (1 : ℝ) ⬝ᵥ (M *ᵥ Pi.single i (1 : ℝ)) = M i i := qf_single M i
  have h1 : Pi.single i (1 : ℝ) ⬝ᵥ (M *ᵥ d) = (M *ᵥ d) i := by
    simp [single_dotProduct]
  simp only [qf, Matrix.mulVec_add, dotProduct_add, add_dotProduct, h0, h1, hsym]
  ring

/-- The edge from the vertex `e_i` towards `e_j` stays in the simplex. -/
theorem mem_simplex_edge (i j : k) (t : ℝ) (h0 : 0 ≤ t) (h1 : t ≤ 1) :
    Pi.single i (1 : ℝ) + t • (Pi.single j (1 : ℝ) - Pi.single i (1 : ℝ)) ∈ simplex k := by
  refine ⟨fun a => ?_, ?_⟩
  · by_cases hai : a = i
    · subst hai
      by_cases haj : a = j
      · subst haj; simp
      · have hz : (Pi.single j (1 : ℝ) : k → ℝ) a = 0 := Pi.single_eq_of_ne haj _
        simp [hz]; linarith
    · have hz : (Pi.single i (1 : ℝ) : k → ℝ) a = 0 := Pi.single_eq_of_ne hai _
      by_cases haj : a = j
      · subst haj; simp [hz]; linarith
      · have hz' : (Pi.single j (1 : ℝ) : k → ℝ) a = 0 := Pi.single_eq_of_ne haj _
        simp [hz, hz']
  · simp [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]

theorem vertex_not_max (M : Matrix k k ℝ) (hM : M.IsSymm) (i j : k)
    (h : M i i < M i j) :
    ∀ r : ℝ, r > 0 → ∃ t : ℝ, 0 < t ∧ t < r ∧ t ≤ 1 ∧
      qf M (Pi.single i (1 : ℝ)) < qf M (Pi.single i (1 : ℝ) + t • (Pi.single j (1 : ℝ) - Pi.single i (1 : ℝ))) := by
  intro r hr
  set a := M i j - M i i with ha
  set b := M i i + M j j - 2 * M i j with hb
  have hapos : 0 < a := by rw [ha]; linarith
  have hden : 0 < |b| + 1 := by positivity
  set t := min (min (r / 2) 1) (a / (|b| + 1)) with ht
  have htpos : 0 < t := by
    rw [ht]; exact lt_min (lt_min (by linarith) one_pos) (div_pos hapos hden)
  have ht1 : t ≤ a / (|b| + 1) := min_le_right _ _
  have ht2 : t * (|b| + 1) ≤ a := (le_div_iff₀ hden).mp ht1
  refine ⟨t, htpos, ?_, ?_, ?_⟩
  · exact lt_of_le_of_lt (le_trans (min_le_left _ _) (min_le_left _ _)) (by linarith)
  · exact le_trans (min_le_left _ _) (min_le_right _ _)
  · rw [qf_vertex_expand M hM, qf_single]
    have hji : M j i = M i j := hM.apply i j
    have hA : (M *ᵥ (t • (Pi.single j (1 : ℝ) - Pi.single i (1 : ℝ)))) i = t * a := by
      simp [Matrix.mulVec_smul, Matrix.mulVec_sub, Matrix.mulVec_single, ha]
    have hQ : qf M (t • (Pi.single j (1 : ℝ) - Pi.single i (1 : ℝ))) = t ^ 2 * b := by
      simp only [qf, Matrix.mulVec_smul, Matrix.mulVec_sub, dotProduct_smul, smul_dotProduct,
        dotProduct_sub, sub_dotProduct, Matrix.mulVec_single, single_dotProduct, smul_eq_mul]
      simp [hji, hb]; ring
    rw [hA, hQ]
    have hbabs : -|b| ≤ b := neg_abs_le b
    nlinarith [mul_pos htpos hapos, mul_nonneg (sq_nonneg t) (by linarith : (0:ℝ) ≤ b + |b|),
      mul_le_mul_of_nonneg_left ht2 htpos.le, sq_nonneg t, mul_pos htpos htpos]

theorem qf_le_abs (M : Matrix k k ℝ) (B : ℝ) (hB : ∀ a b, |M a b| ≤ B) (d : k → ℝ) :
    qf M d ≤ B * (∑ a, |d a|) ^ 2 := by
  rw [qf_eq_sum]
  calc ∑ a, ∑ b, d a * M a b * d b ≤ ∑ a, ∑ b, |d a| * B * |d b| := by
        refine Finset.sum_le_sum fun a _ => Finset.sum_le_sum fun b _ => ?_
        calc d a * M a b * d b ≤ |d a * M a b * d b| := le_abs_self _
          _ = |d a| * |M a b| * |d b| := by rw [abs_mul, abs_mul]
          _ ≤ |d a| * B * |d b| :=
              mul_le_mul_of_nonneg_right
                (mul_le_mul_of_nonneg_left (hB a b) (abs_nonneg _)) (abs_nonneg _)
    _ = B * (∑ a, |d a|) ^ 2 := by
        rw [sq, Finset.sum_mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun b _ => by ring


theorem vertex_strict_max (M : Matrix k k ℝ) (hM : M.IsSymm) (i : k)
    (hi : ∀ j, j ≠ i → M i j < M i i) :
    ∃ r : ℝ, r > 0 ∧ ∀ u ∈ simplex k, u ≠ Pi.single i (1 : ℝ) → 1 - u i < r →
      qf M u < qf M (Pi.single i (1 : ℝ)) := by
  obtain ⟨δ, hδ, hδj⟩ : ∃ δ : ℝ, δ > 0 ∧ ∀ j, j ≠ i → M i j - M i i ≤ -δ := by
    by_cases hne : (Finset.univ.erase i).Nonempty
    · obtain ⟨j0, hj0, hmax⟩ := Finset.exists_max_image (Finset.univ.erase i) (fun j => M i j) hne
      refine ⟨M i i - M i j0, ?_, fun j hj => ?_⟩
      · have := hi j0 (Finset.ne_of_mem_erase hj0); linarith
      · have := hmax j (Finset.mem_erase.mpr ⟨hj, Finset.mem_univ j⟩); linarith
    · refine ⟨1, one_pos, fun j hj => ?_⟩
      exact absurd ⟨j, Finset.mem_erase.mpr ⟨hj, Finset.mem_univ j⟩⟩ hne
  obtain ⟨B, hB, hBab⟩ : ∃ B : ℝ, B > 0 ∧ ∀ a b, |M a b| ≤ B := by
    refine ⟨1 + ∑ a, ∑ b, |M a b|, by positivity, fun a b => ?_⟩
    have h1 : |M a b| ≤ ∑ b, |M a b| :=
      Finset.single_le_sum (f := fun b => |M a b|) (fun b _ => abs_nonneg (M a b)) (Finset.mem_univ b)
    have h2 : ∑ b, |M a b| ≤ ∑ a, ∑ b, |M a b| :=
      Finset.single_le_sum (f := fun a => ∑ b, |M a b|)
        (fun a _ => Finset.sum_nonneg fun b _ => abs_nonneg _) (Finset.mem_univ a)
    linarith
  refine ⟨δ / (2 * B), by positivity, fun u hu hne ht => ?_⟩
  obtain ⟨hnn, hsum⟩ := hu
  have hui : u i ≤ 1 := by
    rw [← hsum]; exact Finset.single_le_sum (fun a _ => hnn a) (Finset.mem_univ i)
  have htpos : 0 < 1 - u i := by
    rcases (sub_nonneg.mpr hui).lt_or_eq with h | h
    · exact h
    · exfalso; apply hne
      have hui1 : u i = 1 := by linarith
      have hrest : ∑ b ∈ Finset.univ.erase i, u b = 0 := by
        have := Finset.add_sum_erase Finset.univ u (Finset.mem_univ i)
        linarith
      funext a
      by_cases ha : a = i
      · subst ha; simp [hui1]
      · have hz := (Finset.sum_eq_zero_iff_of_nonneg (fun b _ => hnn b)).mp hrest a
          (Finset.mem_erase.mpr ⟨ha, Finset.mem_univ a⟩)
        simp [ha, hz]
  have hsingle : ∑ a, (Pi.single i (1 : ℝ) : k → ℝ) a = 1 := by simp
  obtain ⟨d, hd⟩ : ∃ d : k → ℝ, d = u - Pi.single i (1 : ℝ) := ⟨_, rfl⟩
  have hda : ∀ a, d a = u a - (Pi.single i (1 : ℝ) : k → ℝ) a := fun a => by rw [hd]; rfl
  have hu_eq : Pi.single i (1 : ℝ) + d = u := by rw [hd]; simp
  have habs : ∀ a, |d a| =
      (u a - u i * (Pi.single i (1 : ℝ) : k → ℝ) a) + (1 - u i) * (Pi.single i (1 : ℝ) : k → ℝ) a := by
    intro a
    rw [hda]
    by_cases ha : a = i
    · subst ha
      simp only [Pi.single_eq_same, mul_one, sub_self, zero_add]
      rw [abs_of_nonpos (by linarith)]; ring
    · simp [ha, abs_of_nonneg (hnn a)]
  have hsumabs : ∑ a, |d a| = 2 * (1 - u i) := by
    simp only [habs, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hsum, hsingle]
    ring
  have hsumd : ∑ a, d a = 0 := by
    simp only [hda, Finset.sum_sub_distrib, hsum, hsingle]; ring
  have hA : (M *ᵥ d) i ≤ -δ * (1 - u i) := by
    have e : (M *ᵥ d) i = ∑ b, (M i b - M i i) * d b := by
      simp only [Matrix.mulVec, dotProduct, sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum, hsumd]
      ring
    rw [e]
    have hterm : ∀ b, (M i b - M i i) * d b ≤ -δ * (u b - u i * (Pi.single i (1 : ℝ) : k → ℝ) b) := by
      intro b
      rw [hda]
      by_cases hb : b = i
      · subst hb; simp
      · have h1 := hδj b hb
        have h2 := hnn b
        simp only [Pi.single_apply, hb, ↓reduceIte, sub_zero, mul_zero]
        nlinarith
    calc ∑ b, (M i b - M i i) * d b
        ≤ ∑ b, -δ * (u b - u i * (Pi.single i (1 : ℝ) : k → ℝ) b) := Finset.sum_le_sum fun b _ => hterm b
      _ = -δ * (1 - u i) := by
          simp only [← Finset.mul_sum, Finset.sum_sub_distrib, hsum, hsingle]; ring
  have hQ : qf M d ≤ B * (2 * (1 - u i)) ^ 2 := by
    rw [← hsumabs]; exact qf_le_abs M B hBab d
  have h2B : 0 < 2 * B := by positivity
  have hlt : (1 - u i) * (2 * B) < δ := (lt_div_iff₀ h2B).mp ht
  have hexp := qf_vertex_expand M hM i d
  rw [hu_eq] at hexp
  rw [hexp, qf_single]
  nlinarith [mul_pos htpos (sub_pos.mpr hlt)]

end IdentifiableKey
