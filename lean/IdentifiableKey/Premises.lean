import Mathlib
import IdentifiableKey.KurtosisForm
import IdentifiableKey.Step1

/-!
Lean 4 (leanprover/lean4:v4.37.0-rc2) with Mathlib v4.37.0-rc2. Compiled with `lake build`; every proof is complete.

In words: the proposition on axes (a) to (d) for a law, and the end-to-end
statement of the main theorem from the premises (P1), (P2), (P3).

* `kurt_eq_qf` : for a law with integrable fourth-order monomials and fourth moments of energy type,
  the kurtosis on the unit sphere is `uᵀ M u` with `u_i = w_i²` (part a, for the law itself).
* `isLocalMaxOn_axis`, `not_isLocalMaxOn_of_two` : the passage between the unit sphere and the simplex,
  in both directions (a signed axis is a local maximiser on the sphere; a point with two non-zero
  coordinates is not).
* `maximisers_of_P1` : under (P1) the local maximisers of the kurtosis on the unit sphere are exactly
  the signed basis vectors (part d).
* `paired_iff_noOddIndex` : "the four indices pair up" is the same as "no index occurs an odd number
  of times".
* `rotation_identified_of_premises` : the main theorem, end to end, from (P1), (P2), (P3).
-/

set_option linter.unusedSectionVars false

namespace IdentifiableKey

open Matrix MeasureTheory Topology BigOperators Filter

variable {k : Type*} [Fintype k] [DecidableEq k]

/-- `m i j = E[s_i² s_j²]`. -/
noncomputable def mom2 (μ : Measure (k → ℝ)) (i j : k) : ℝ := ∫ x, (x i) ^ 2 * (x j) ^ 2 ∂μ

theorem kurtMatrix_isSymm (m : k → k → ℝ) (hm : ∀ i j, m i j = m j i) : (kurtMatrix m).IsSymm := by
  ext i j
  by_cases h : i = j
  · subst h; rfl
  · have h' : ¬ j = i := fun e => h e.symm
    simp [kurtMatrix, Matrix.transpose_apply, h, h', hm j i]

theorem dot_pow_four (w x : k → ℝ) :
    (w ⬝ᵥ x) ^ 4 = ∑ a, ∑ b, ∑ c, ∑ d, w a * w b * w c * w d * (x a * x b * x c * x d) := by
  have h : (w ⬝ᵥ x) ^ 4 = ((w ⬝ᵥ x) * (w ⬝ᵥ x)) * ((w ⬝ᵥ x) * (w ⬝ᵥ x)) := by ring
  rw [h]
  simp only [dotProduct, Finset.sum_mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun c _ =>
    Finset.sum_congr rfl fun d _ => by ring

theorem integral_dot_pow_four (μ : Measure (k → ℝ))
    (hint : ∀ a b c d, Integrable (fun x : k → ℝ => x a * x b * x c * x d) μ) (w : k → ℝ) :
    ∫ x, (w ⬝ᵥ x) ^ 4 ∂μ
      = ∑ a, ∑ b, ∑ c, ∑ d, w a * w b * w c * w d * ∫ x, x a * x b * x c * x d ∂μ := by
  simp only [dot_pow_four]
  have hI : ∀ a b c d,
      Integrable (fun x : k → ℝ => w a * w b * w c * w d * (x a * x b * x c * x d)) μ :=
    fun a b c d => (hint a b c d).const_mul _
  rw [integral_finsetSum _ (fun a _ => integrable_finsetSum _ fun b _ =>
    integrable_finsetSum _ fun c _ => integrable_finsetSum _ fun d _ => hI a b c d)]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [integral_finsetSum _ (fun b _ => integrable_finsetSum _ fun c _ =>
    integrable_finsetSum _ fun d _ => hI a b c d)]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [integral_finsetSum _ (fun c _ => integrable_finsetSum _ fun d _ => hI a b c d)]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [integral_finsetSum _ (fun d _ => hI a b c d)]
  refine Finset.sum_congr rfl fun d _ => ?_
  rw [integral_const_mul]

/-- the proposition on axes (a) for a law: on the unit sphere the kurtosis is `uᵀ M u`, `u_i = w_i²`. -/
theorem kurt_eq_qf (μ : Measure (k → ℝ))
    (hint : ∀ a b c d, Integrable (fun x : k → ℝ => x a * x b * x c * x d) μ)
    (henergy : ∀ a b c d, ¬ Paired a b c d → ∫ x, x a * x b * x c * x d ∂μ = 0)
    (w : k → ℝ) (hw : w ∈ sphere k) :
    kurt μ w = qf (kurtMatrix (mom2 μ)) (fun a => w a ^ 2) := by
  have hw' : ∑ a, w a ^ 2 = 1 := hw
  have h1 : ∀ i j, (∫ x : k → ℝ, x i * x i * x j * x j ∂μ) = mom2 μ i j := fun i j => by
    simp only [mom2]; congr 1; funext x; ring
  have h2 : ∀ i j, (∫ x : k → ℝ, x i * x j * x i * x j ∂μ) = mom2 μ i j := fun i j => by
    simp only [mom2]; congr 1; funext x; ring
  have h3 : ∀ i j, (∫ x : k → ℝ, x i * x j * x j * x i ∂μ) = mom2 μ i j := fun i j => by
    simp only [mom2]; congr 1; funext x; ring
  have key := fourth_moment_identity (fun a b c d => ∫ x : k → ℝ, x a * x b * x c * x d ∂μ)
    (mom2 μ) henergy h1 h2 h3 w
  beta_reduce at key
  rw [kurt, integral_dot_pow_four μ hint w, key, kurtosis_eq_qf (mom2 μ) w hw']

theorem sq_mem_simplex (w : k → ℝ) (hw : w ∈ sphere k) : (fun a => w a ^ 2) ∈ simplex k :=
  ⟨fun a => sq_nonneg _, hw⟩

/-- A signed axis is a local maximiser on the sphere when its vertex is a strict maximiser on the
simplex. -/
theorem isLocalMaxOn_axis (f : (k → ℝ) → ℝ) (M : Matrix k k ℝ) (hM : M.IsSymm)
    (hf : ∀ w ∈ sphere k, f w = qf M (fun a => w a ^ 2))
    (j : k) (hj : ∀ i, i ≠ j → M j i < M j j) (e : ℝ) (he : e = 1 ∨ e = -1) :
    IsLocalMaxOn f (sphere k) (e • Pi.single j (1 : ℝ)) := by
  obtain ⟨r, hr, hmaxr⟩ := vertex_strict_max M hM j hj
  obtain ⟨w0, hw0def⟩ : ∃ w0 : k → ℝ, w0 = e • Pi.single j (1 : ℝ) := ⟨_, rfl⟩
  rw [← hw0def]
  have hw0j : w0 j = e := by rw [hw0def]; simp
  have hw0a : ∀ a, a ≠ j → w0 a = 0 := fun a ha => by rw [hw0def]; simp [ha]
  have he2 : e ^ 2 = 1 := by rcases he with h | h <;> rw [h] <;> norm_num
  have hsq0 : (fun a => w0 a ^ 2) = Pi.single j (1 : ℝ) := by
    funext a
    by_cases ha : a = j
    · subst ha; simp [hw0j, he2]
    · simp [hw0a a ha, ha]
  have hw0 : w0 ∈ sphere k := by
    show ∑ a, w0 a ^ 2 = 1
    have : ∑ a, w0 a ^ 2 = ∑ a, (Pi.single j (1 : ℝ) : k → ℝ) a :=
      Finset.sum_congr rfl fun a _ => congrFun hsq0 a
    rw [this]; simp
  have hcont : Tendsto (fun x : k → ℝ => 1 - x j ^ 2) (𝓝 w0) (𝓝 (1 - w0 j ^ 2)) :=
    (by fun_prop : Continuous fun x : k → ℝ => 1 - x j ^ 2).continuousAt
  have h0 : 1 - w0 j ^ 2 < r := by rw [hw0j, he2]; simpa using hr
  have hev := hcont.eventually (gt_mem_nhds h0)
  show ∀ᶠ x in 𝓝[sphere k] w0, f x ≤ f w0
  rw [eventually_nhdsWithin_iff]
  filter_upwards [hev] with x hx hxs
  rw [hf x hxs, hf _ hw0, hsq0]
  by_cases hxe : (fun a => x a ^ 2) = Pi.single j (1 : ℝ)
  · rw [hxe]
  · exact (hmaxr _ (sq_mem_simplex x hxs) hxe hx).le

/-- A point of the sphere with two non-zero coordinates is not a local maximiser when
`M i i + M j j > 2 M i j`. The path moves mass between the two coordinates. -/
theorem not_isLocalMaxOn_of_two (f : (k → ℝ) → ℝ) (M : Matrix k k ℝ) (hM : M.IsSymm)
    (hf : ∀ w ∈ sphere k, f w = qf M (fun a => w a ^ 2))
    (w : k → ℝ) (hw : w ∈ sphere k) (i j : k) (hij : i ≠ j) (hwi : w i ≠ 0) (hwj : w j ≠ 0)
    (hpos : 0 < M i i + M j j - 2 * M i j) : ¬ IsLocalMaxOn f (sphere k) w := by
  intro h
  have hji : j ≠ i := fun e => hij e.symm
  have hi2 : 0 < w i ^ 2 := by positivity
  have hj2 : 0 < w j ^ 2 := by positivity
  obtain ⟨γ, hγdef⟩ : ∃ γ : ℝ → (k → ℝ), γ = fun η a =>
      if a = i then w i * Real.sqrt (1 + η / w i ^ 2)
      else if a = j then w j * Real.sqrt (1 - η / w j ^ 2) else w a := ⟨_, rfl⟩
  have hγi : ∀ η, γ η i = w i * Real.sqrt (1 + η / w i ^ 2) := fun η => by rw [hγdef]; simp
  have hγj : ∀ η, γ η j = w j * Real.sqrt (1 - η / w j ^ 2) := fun η => by rw [hγdef]; simp [hji]
  have hγa : ∀ η a, a ≠ i → a ≠ j → γ η a = w a := fun η a h1 h2 => by rw [hγdef]; simp [h1, h2]
  have hγ0 : γ 0 = w := by
    funext a
    by_cases h1 : a = i
    · subst h1; rw [hγi]; simp
    · by_cases h2 : a = j
      · subst h2; rw [hγj]; simp
      · exact hγa 0 a h1 h2
  have hγc : Continuous γ := by
    refine continuous_pi fun a => ?_
    by_cases h1 : a = i
    · subst h1; simp only [hγi]; fun_prop
    · by_cases h2 : a = j
      · subst h2; simp only [hγj]; fun_prop
      · simp only [hγa _ a h1 h2]; fun_prop
  have hsqγ : ∀ η : ℝ, |η| ≤ w i ^ 2 → |η| ≤ w j ^ 2 →
      (fun a => γ η a ^ 2)
        = (fun a => w a ^ 2) + η • (Pi.single i (1 : ℝ) - Pi.single j (1 : ℝ)) := by
    intro η h1 h2
    have hηi := abs_le.mp h1
    have hηj := abs_le.mp h2
    funext a
    by_cases ha : a = i
    · subst ha
      have hnn : 0 ≤ 1 + η / w a ^ 2 := by
        have : -1 ≤ η / w a ^ 2 := by rw [le_div_iff₀ hi2]; linarith
        linarith
      have hz : (Pi.single j (1 : ℝ) : k → ℝ) a = 0 := Pi.single_eq_of_ne hij _
      simp only [hγi, Pi.add_apply, Pi.smul_apply, Pi.sub_apply, Pi.single_eq_same, smul_eq_mul, hz]
      rw [mul_pow, Real.sq_sqrt hnn]
      field_simp
      ring
    · by_cases hb : a = j
      · subst hb
        have hnn : 0 ≤ 1 - η / w a ^ 2 := by
          have : η / w a ^ 2 ≤ 1 := by rw [div_le_iff₀ hj2]; linarith
          linarith
        have hz : (Pi.single i (1 : ℝ) : k → ℝ) a = 0 := Pi.single_eq_of_ne ha _
        simp only [hγj, Pi.add_apply, Pi.smul_apply, Pi.sub_apply, Pi.single_eq_same, smul_eq_mul, hz]
        rw [mul_pow, Real.sq_sqrt hnn]
        field_simp
        ring
      · have hz1 : (Pi.single i (1 : ℝ) : k → ℝ) a = 0 := Pi.single_eq_of_ne ha _
        have hz2 : (Pi.single j (1 : ℝ) : k → ℝ) a = 0 := Pi.single_eq_of_ne hb _
        simp [hγa η a ha hb, hz1, hz2]
  have ht : Tendsto γ (𝓝 0) (𝓝 w) := by
    have := hγc.tendsto 0
    rwa [hγ0] at this
  have h' : ∀ᶠ x in 𝓝[sphere k] w, f x ≤ f w := h
  have hev := ht.eventually (eventually_nhdsWithin_iff.mp h')
  obtain ⟨ε, hε, hball⟩ := Metric.eventually_nhds_iff.mp hev
  obtain ⟨ρ, hρdef⟩ : ∃ ρ : ℝ, ρ = min (ε / 2) (min (w i ^ 2) (w j ^ 2)) := ⟨_, rfl⟩
  have hρ : 0 < ρ := by rw [hρdef]; exact lt_min (by linarith) (lt_min hi2 hj2)
  have hρε : ρ < ε := by
    have : ρ ≤ ε / 2 := by rw [hρdef]; exact min_le_left _ _
    linarith
  have hρi : ρ ≤ w i ^ 2 := by rw [hρdef]; exact le_trans (min_le_right _ _) (min_le_left _ _)
  have hρj : ρ ≤ w j ^ 2 := by rw [hρdef]; exact le_trans (min_le_right _ _) (min_le_right _ _)
  have hu : (fun a => w a ^ 2) ∈ simplex k := sq_mem_simplex w hw
  obtain ⟨hp, hm⟩ := mem_simplex_move (fun a => w a ^ 2) hu i j hij ρ hρ.le hρi hρj
  have key : ∀ η : ℝ, |η| = ρ →
      (fun a => w a ^ 2) + η • (Pi.single i (1 : ℝ) - Pi.single j (1 : ℝ)) ∈ simplex k →
      qf M ((fun a => w a ^ 2) + η • (Pi.single i (1 : ℝ) - Pi.single j (1 : ℝ)))
        ≤ qf M (fun a => w a ^ 2) := by
    intro η hη hmemS
    have hs := hsqγ η (by rw [hη]; exact hρi) (by rw [hη]; exact hρj)
    have hmem : γ η ∈ sphere k := by
      show ∑ a, γ η a ^ 2 = 1
      have e : ∑ a, γ η a ^ 2
          = ∑ a, ((fun a => w a ^ 2) + η • (Pi.single i (1 : ℝ) - Pi.single j (1 : ℝ)) : k → ℝ) a :=
        Finset.sum_congr rfl fun a _ => congrFun hs a
      rw [e]; exact hmemS.2
    have hle := hball (by rw [Real.dist_eq, sub_zero, hη]; exact hρε) hmem
    rw [hf _ hmem, hf w hw, hs] at hle
    exact hle
  have hpk := key ρ (abs_of_pos hρ) hp
  have hmk := key (-ρ) (by rw [abs_neg, abs_of_pos hρ]) (by rw [neg_smul, ← sub_eq_add_neg]; exact hm)
  rw [neg_smul, ← sub_eq_add_neg] at hmk
  rcases exists_larger_near M hM (fun a => w a ^ 2) i j hpos ρ hρ with h1 | h1
  · linarith
  · linarith

/-- the proposition on axes (d) for a law, on the unit sphere: under (P1) the local maximisers of the
kurtosis are exactly the signed basis vectors. -/
theorem maximisers_of_P1 (μ : Measure (k → ℝ))
    (hint : ∀ a b c d, Integrable (fun x : k → ℝ => x a * x b * x c * x d) μ)
    (henergy : ∀ a b c d, ¬ Paired a b c d → ∫ x, x a * x b * x c * x d ∂μ = 0)
    (hP1 : ∀ i j, i ≠ j → 3 * (momentGraph μ).c i j < (momentGraph μ).kappa i) :
    ∀ w ∈ sphere k, (IsLocalMaxOn (kurt μ) (sphere k) w ↔
      ∃ j, ∃ e : ℝ, (e = 1 ∨ e = -1) ∧ w = e • Pi.single j (1 : ℝ)) := by
  obtain ⟨M, hMdef⟩ : ∃ M : Matrix k k ℝ, M = kurtMatrix (mom2 μ) := ⟨_, rfl⟩
  have hsymm : ∀ i j, mom2 μ i j = mom2 μ j i := fun i j => by
    simp only [mom2]; congr 1; funext x; ring
  have hM : M.IsSymm := by rw [hMdef]; exact kurtMatrix_isSymm _ hsymm
  have hMlt : ∀ i j, j ≠ i → M i j < M i i := by
    intro i j hji
    have hij : ¬ i = j := fun e => hji e.symm
    have h := hP1 i j hij
    have e1 : M i j = 3 * (momentGraph μ).c i j := by
      rw [hMdef]; simp [kurtMatrix, momentGraph, mom2, hij]
    have e2 : M i i = (momentGraph μ).kappa i := by
      rw [hMdef]
      simp only [kurtMatrix, Matrix.of_apply, ↓reduceIte, momentGraph, mom2]
      congr 2; funext x; ring
    rw [e1, e2]; exact h
  have hf : ∀ w ∈ sphere k, kurt μ w = qf M (fun a => w a ^ 2) := fun w hw => by
    rw [hMdef]; exact kurt_eq_qf μ hint henergy w hw
  intro w hw
  have hw' : ∑ a, w a ^ 2 = 1 := hw
  constructor
  · intro hloc
    by_contra hnot
    obtain ⟨i, hi⟩ : ∃ i, w i ≠ 0 := by
      by_contra hall
      have hall' : ∀ a, w a = 0 := fun a => by
        by_contra h; exact hall ⟨a, h⟩
      have : ∑ a, w a ^ 2 = 0 := by simp [hall']
      linarith
    obtain ⟨j, hji, hj⟩ : ∃ j, j ≠ i ∧ w j ≠ 0 := by
      by_contra hall
      have hall' : ∀ a, a ≠ i → w a = 0 := fun a ha => by
        by_contra h; exact hall ⟨a, ha, h⟩
      apply hnot
      have hsum : ∑ a, w a ^ 2 = w i ^ 2 :=
        Finset.sum_eq_single i (fun b _ hb => by simp [hall' b hb])
          (fun h => absurd (Finset.mem_univ i) h)
      have h1 : w i ^ 2 = 1 := by linarith
      have h2 : (w i - 1) * (w i + 1) = 0 := by ring_nf; linarith
      refine ⟨i, w i, ?_, ?_⟩
      · rcases mul_eq_zero.mp h2 with h | h
        · left; linarith
        · right; linarith
      · funext a
        by_cases ha : a = i
        · subst ha; simp
        · simp [ha, hall' a ha]
    have hpos : 0 < M i i + M j j - 2 * M i j := by
      have h1 := hMlt i j hji
      have h2 := hMlt j i (fun e => hji e.symm)
      have h3 : M j i = M i j := hM.apply i j
      linarith
    exact not_isLocalMaxOn_of_two (kurt μ) M hM hf w hw i j (fun e => hji e.symm) hi hj hpos hloc
  · rintro ⟨j, e, he, rfl⟩
    exact isLocalMaxOn_axis (kurt μ) M hM hf j (fun i hi => hMlt j i hi) e he

/-- No index occurs an odd number of times among `a, b, c, d`. -/
def NoOddIndex (a b c d : k) : Prop := ∀ e : k, Even ([a, b, c, d].count e)

theorem paired_iff_noOddIndex (a b c d : k) : Paired a b c d ↔ NoOddIndex a b c d := by
  constructor
  · rintro (⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩) e <;>
      (simp only [List.count_cons, List.count_nil, beq_iff_eq]; split_ifs <;> decide)
  · intro h
    have ha := h a
    have hb := h b
    have hc := h c
    have hd := h d
    simp only [List.count_cons, List.count_nil, beq_iff_eq] at ha hb hc hd
    unfold Paired
    by_cases hab : a = b <;> by_cases hac : a = c <;> by_cases had : a = d <;>
      by_cases hbc : b = c <;> by_cases hbd : b = d <;> by_cases hcd : c = d <;>
      simp_all +decide <;> (split_ifs at * <;> simp_all +decide)

/-- The main theorem, end to end. The law `μ` of `s` has integrable fourth-order
monomials (`hint`), fourth moments of energy type (`henergy`: the moment `E[s_a s_b s_c s_d]` vanishes
whenever some index occurs an odd number of times), and satisfies (P1), (P2), (P3). Then the only
orthogonal `R` that maps the law of `Q_A s` onto the law of `Q_B s` is `Q_B Q_Aᵀ`. -/
theorem rotation_identified_of_premises (μ : Measure (k → ℝ)) (QA QB R : Matrix k k ℝ)
    (hA : QA ∈ Matrix.orthogonalGroup k ℝ) (hB : QB ∈ Matrix.orthogonalGroup k ℝ)
    (hR : R ∈ Matrix.orthogonalGroup k ℝ)
    (hint : ∀ a b c d, Integrable (fun x : k → ℝ => x a * x b * x c * x d) μ)
    (henergy : ∀ a b c d, ¬ NoOddIndex a b c d → ∫ x, x a * x b * x c * x d ∂μ = 0)
    (hP1 : ∀ i j, i ≠ j → 3 * (momentGraph μ).c i j < (momentGraph μ).kappa i)
    (hP2 : (momentGraph μ).Rigid) (hP3 : ∀ i, (momentGraph μ).gamma i ≠ 0) :
    ((μ.map (fun x => QA *ᵥ x)).map (fun x => R *ᵥ x) = μ.map (fun x => QB *ᵥ x))
      ↔ R = QB * QAᵀ :=
  rotation_identified_of_maximisers μ QA QB R hA hB hR
    (maximisers_of_P1 μ hint
      (fun a b c d h => henergy a b c d fun h' => h ((paired_iff_noOddIndex a b c d).mpr h')) hP1)
    hP2 hP3

end IdentifiableKey
