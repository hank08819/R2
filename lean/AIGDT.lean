/-
Machine-checked statements for the propositions of the paper.

Every statement is for a benchmark with finitely many cases and probability weights `p`
(sections on Propositions 3.1 and 3.2, the selection bound, the minimax result and the convex
program), or for an abstract real inner-product space (the projection and minimality results).

Proved in full: Proposition 3.2 (a budget certifies a ranking and leaves its direction open);
the selection bound; the minimax result for two candidates; "only the projection acts" and
its two consequences; minimality across benchmark-gap assignments; the limit law for the
stability radius (independent radii with a power-law lower tail: the smallest radius, divided by
a_n, exceeds t with probability tending to exp(-t^(1+α)); the median of the limit).

Proved in part:
* Proposition 3.1 (selection-adjusted coverage).  Proved: on the event that the joint band
  holds, the regret bound and both definite verdicts are correct for EVERY candidate, hence
  for whichever one the benchmark selects; a band that fails with probability at most γ gives
  a wrong verdict with probability at most γ.  Not proved: that the multiplier-bootstrap band
  has asymptotic coverage 1 - γ (the central limit theorem cited in the paper).
* When a verdict is determinate.  Proved: on the band event a margin of twice the band gives
  the correct determinate verdict, and the bound on the standard errors.  Not proved: the lower
  bound (a two-point argument with Pinsker's inequality).
* Worst and typical shifts.  Proved: the two links of stable rank ≤ 1/p_1 ≤ exp(entropy).
  Not proved: the expectation over a uniform direction.
* The worst case as a truncated tilt.  Proved: (i) sufficiency, a truncated tilt that is
  feasible and on the budget maximizes the gap; (ii) the all-slack case attains the
  Cauchy-Schwarz value and nothing exceeds it; (iii) the sharp radius is at least the
  stability radius.  Not proved: existence of the multipliers, the strictness claims, and
  part (iv) with direction constraints.
-/
import Mathlib

open Finset BigOperators

namespace AIGDT

variable {ι : Type*} [Fintype ι]

/-- The identity: deployment gap minus benchmark gap is the covariance of `d` and `r`. -/
theorem gap_identity (p d r : ι → ℝ) (m : ℝ) (hp : ∑ i, p i = 1) (hr : ∑ i, p i * r i = 1)
    (hm : m = ∑ i, p i * d i) :
    (∑ i, p i * (r i * d i)) - m = ∑ i, p i * ((r i - 1) * (d i - m)) := by
  have h : ∀ i, p i * ((r i - 1) * (d i - m))
      = p i * (r i * d i) - p i * d i - m * (p i * r i) + m * p i := fun i => by ring
  simp only [h, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hr, hp, ← hm]; ring

/-- Weighted Cauchy–Schwarz on a finite benchmark. -/
theorem weighted_cs (p a b : ι → ℝ) (hp0 : ∀ i, 0 ≤ p i) :
    (∑ i, p i * (a i * b i)) ^ 2 ≤ (∑ i, p i * a i ^ 2) * (∑ i, p i * b i ^ 2) := by
  apply Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul
  · intro i _; exact mul_nonneg (hp0 i) (sq_nonneg _)
  · intro i _; exact mul_nonneg (hp0 i) (sq_nonneg _)
  · intro i _; exact le_of_eq (by ring)

/-- Proposition 3.2 (i). If the squared budget times the variance of `d` is at most the squared
benchmark gap (that is, κ ≤ κ_fg), no weight inside the budget moves the gap by more than
the gap itself. -/
theorem budget_certifies (p d r : ι → ℝ) (m κ : ℝ) (hp0 : ∀ i, 0 ≤ p i) (hp : ∑ i, p i = 1)
    (hr : ∑ i, p i * r i = 1) (hm : m = ∑ i, p i * d i)
    (hbud : ∑ i, p i * (r i - 1) ^ 2 ≤ κ ^ 2)
    (hcert : κ ^ 2 * (∑ i, p i * (d i - m) ^ 2) ≤ m ^ 2) :
    |(∑ i, p i * (r i * d i)) - m| ≤ |m| := by
  rw [gap_identity p d r m hp hr hm]
  apply sq_le_sq.mp
  have hV : 0 ≤ ∑ i, p i * (d i - m) ^ 2 :=
    Finset.sum_nonneg (fun i _ => mul_nonneg (hp0 i) (sq_nonneg _))
  calc (∑ i, p i * ((r i - 1) * (d i - m))) ^ 2
      ≤ (∑ i, p i * (r i - 1) ^ 2) * (∑ i, p i * (d i - m) ^ 2) := weighted_cs p _ _ hp0
    _ ≤ κ ^ 2 * (∑ i, p i * (d i - m) ^ 2) := mul_le_mul_of_nonneg_right hbud hV
    _ ≤ m ^ 2 := hcert

/-- Proposition 3.2 (i), order form: a certified pair keeps its benchmark order. -/
theorem budget_keeps_order (p d r : ι → ℝ) (m κ : ℝ) (hp0 : ∀ i, 0 ≤ p i) (hp : ∑ i, p i = 1)
    (hr : ∑ i, p i * r i = 1) (hm : m = ∑ i, p i * d i)
    (hbud : ∑ i, p i * (r i - 1) ^ 2 ≤ κ ^ 2)
    (hcert : κ ^ 2 * (∑ i, p i * (d i - m) ^ 2) ≤ m ^ 2) :
    (0 ≤ m → 0 ≤ ∑ i, p i * (r i * d i)) ∧ (m ≤ 0 → ∑ i, p i * (r i * d i) ≤ 0) := by
  have h := abs_le.mp (budget_certifies p d r m κ hp0 hp hr hm hbud hcert)
  constructor
  · intro h0; rw [abs_of_nonneg h0] at h; linarith [h.1]
  · intro h0; rw [abs_of_nonpos h0] at h; linarith [h.2]

/-- The two opposing deployments of Proposition 3.2 (ii), written with `t = κ / sd(d)`. -/
def rPlus (d : ι → ℝ) (m t : ℝ) : ι → ℝ := fun i => 1 + t * (d i - m)
def rMinus (d : ι → ℝ) (m t : ℝ) : ι → ℝ := fun i => 1 - t * (d i - m)

theorem centered_sum (p d : ι → ℝ) (m : ℝ) (hp : ∑ i, p i = 1) (hm : m = ∑ i, p i * d i) :
    ∑ i, p i * (d i - m) = 0 := by
  have h : ∀ i, p i * (d i - m) = p i * d i - m * p i := fun i => by ring
  simp only [h, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hp, ← hm]; ring

omit [Fintype ι] in
/-- Both weights are admissible (nonnegative, mean one) when `t |d - m| ≤ 1`. -/
theorem rPlus_nonneg (d : ι → ℝ) (m t : ℝ) (ht : 0 ≤ t) (hz : ∀ i, t * |d i - m| ≤ 1) :
    ∀ i, 0 ≤ rPlus d m t i := by
  intro i
  have h := abs_le.mp (show |t * (d i - m)| ≤ 1 by rw [abs_mul, abs_of_nonneg ht]; exact hz i)
  unfold rPlus; linarith [h.1]

omit [Fintype ι] in
theorem rMinus_nonneg (d : ι → ℝ) (m t : ℝ) (ht : 0 ≤ t) (hz : ∀ i, t * |d i - m| ≤ 1) :
    ∀ i, 0 ≤ rMinus d m t i := by
  intro i
  have h := abs_le.mp (show |t * (d i - m)| ≤ 1 by rw [abs_mul, abs_of_nonneg ht]; exact hz i)
  unfold rMinus; linarith [h.2]

theorem rPlus_mean (p d : ι → ℝ) (m t : ℝ) (hp : ∑ i, p i = 1) (hm : m = ∑ i, p i * d i) :
    ∑ i, p i * rPlus d m t i = 1 := by
  have h : ∀ i, p i * rPlus d m t i = p i + t * (p i * (d i - m)) := fun i => by
    unfold rPlus; ring
  simp only [h, Finset.sum_add_distrib, ← Finset.mul_sum]
  rw [hp, centered_sum p d m hp hm]; ring

theorem rMinus_mean (p d : ι → ℝ) (m t : ℝ) (hp : ∑ i, p i = 1) (hm : m = ∑ i, p i * d i) :
    ∑ i, p i * rMinus d m t i = 1 := by
  have h : ∀ i, p i * rMinus d m t i = p i - t * (p i * (d i - m)) := fun i => by
    unfold rMinus; ring
  simp only [h, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hp, centered_sum p d m hp hm]; ring

/-- Both weights sit exactly on the budget: mismatch² = (t s)² = κ². -/
theorem rPlus_mismatch (p d : ι → ℝ) (m t s : ℝ) (hvar : ∑ i, p i * (d i - m) ^ 2 = s ^ 2) :
    ∑ i, p i * (rPlus d m t i - 1) ^ 2 = (t * s) ^ 2 := by
  have h : ∀ i, p i * (rPlus d m t i - 1) ^ 2 = t ^ 2 * (p i * (d i - m) ^ 2) := fun i => by
    unfold rPlus; ring
  simp only [h, ← Finset.mul_sum]
  rw [hvar]; ring

theorem rMinus_mismatch (p d : ι → ℝ) (m t s : ℝ) (hvar : ∑ i, p i * (d i - m) ^ 2 = s ^ 2) :
    ∑ i, p i * (rMinus d m t i - 1) ^ 2 = (t * s) ^ 2 := by
  have h : ∀ i, p i * (rMinus d m t i - 1) ^ 2 = t ^ 2 * (p i * (d i - m) ^ 2) := fun i => by
    unfold rMinus; ring
  simp only [h, ← Finset.mul_sum]
  rw [hvar]; ring

/-- Their deployment gaps are `m ± κ s`, with `κ s = t s²`. -/
theorem rPlus_gap (p d : ι → ℝ) (m t s : ℝ) (hp : ∑ i, p i = 1) (hm : m = ∑ i, p i * d i)
    (hvar : ∑ i, p i * (d i - m) ^ 2 = s ^ 2) :
    ∑ i, p i * (rPlus d m t i * d i) = m + t * s ^ 2 := by
  have h : ∀ i, p i * (rPlus d m t i * d i)
      = p i * d i + t * (p i * (d i - m) ^ 2) + t * m * (p i * (d i - m)) := fun i => by
    unfold rPlus; ring
  simp only [h, Finset.sum_add_distrib, ← Finset.mul_sum]
  rw [hvar, centered_sum p d m hp hm, ← hm]; ring

theorem rMinus_gap (p d : ι → ℝ) (m t s : ℝ) (hp : ∑ i, p i = 1) (hm : m = ∑ i, p i * d i)
    (hvar : ∑ i, p i * (d i - m) ^ 2 = s ^ 2) :
    ∑ i, p i * (rMinus d m t i * d i) = m - t * s ^ 2 := by
  have h : ∀ i, p i * (rMinus d m t i * d i)
      = p i * d i - t * (p i * (d i - m) ^ 2) - t * m * (p i * (d i - m)) := fun i => by
    unfold rMinus; ring
  simp only [h, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hvar, centered_sum p d m hp hm, ← hm]; ring

/-- Proposition 3.2 (ii). Beyond the stability radius (`|m| < κ s = t s²`) the two admissible
deployments have gaps of opposite sign, and whichever model a rule returns, it loses at
least `(κ - κ_fg) s = t s² - |m|` on one of them.  Regret of returning `f` under a weight
is `max 0 (gap)`, of returning `g` it is `max 0 (-gap)`. -/
theorem budget_leaves_direction_open (p d : ι → ℝ) (m t s : ℝ) (hp : ∑ i, p i = 1)
    (hm : m = ∑ i, p i * d i) (hvar : ∑ i, p i * (d i - m) ^ 2 = s ^ 2)
    (hbeyond : |m| < t * s ^ 2) :
    (0 < ∑ i, p i * (rPlus d m t i * d i)) ∧ (∑ i, p i * (rMinus d m t i * d i) < 0) ∧
    (t * s ^ 2 - |m| ≤ max 0 (∑ i, p i * (rPlus d m t i * d i))) ∧
    (t * s ^ 2 - |m| ≤ max 0 (-(∑ i, p i * (rMinus d m t i * d i)))) := by
  rw [rPlus_gap p d m t s hp hm hvar, rMinus_gap p d m t s hp hm hvar]
  have h1 := neg_abs_le m
  have h2 := le_abs_self m
  refine ⟨by linarith, by linarith, ?_, ?_⟩
  · exact le_trans (by linarith) (le_max_right _ _)
  · exact le_trans (by linarith) (le_max_right _ _)

/-! ### Proposition 3.1: the selection-adjusted regret bound -/

variable {F : Type*} [Fintype F] [Nonempty F]

/-- Population regret ratio of candidate `f`: excess deployment loss over the best
candidate, divided by `f`'s benchmark risk. -/
noncomputable def RR (θ : F → F → ℝ) (m : F → ℝ) (f : F) : ℝ :=
  max 0 (Finset.univ.sup' Finset.univ_nonempty (fun g => θ f g)) / m f

/-- The upper bound of the test, built from estimates and the joint band of half-width `lam`. -/
noncomputable def RRplus (θh se : F → F → ℝ) (mh sem : F → ℝ) (lam : ℝ) (f : F) : ℝ :=
  max 0 (Finset.univ.sup' Finset.univ_nonempty (fun g => θh f g + lam * se f g))
    / (mh f - lam * sem f)

/-- On the band event the bound covers the regret ratio of EVERY candidate, so it covers the
candidate the benchmark sample selects, however it was selected. -/
theorem regret_bound_of_band (θ θh se : F → F → ℝ) (m mh sem : F → ℝ) (lam : ℝ)
    (hθ : ∀ f g, |θ f g - θh f g| ≤ lam * se f g)
    (hmb : ∀ f, |m f - mh f| ≤ lam * sem f) (hm : ∀ f, 0 < m f)
    (f : F) (hden : 0 < mh f - lam * sem f) :
    RR θ m f ≤ RRplus θh se mh sem lam f := by
  unfold RR RRplus
  have hN : Finset.univ.sup' Finset.univ_nonempty (fun g => θ f g)
      ≤ Finset.univ.sup' Finset.univ_nonempty (fun g => θh f g + lam * se f g) := by
    apply Finset.sup'_le
    intro g _
    have h1 := (abs_le.mp (hθ f g)).2
    exact le_trans (by linarith) (Finset.le_sup' (fun g => θh f g + lam * se f g) (Finset.mem_univ g))
  have hA0 : (0:ℝ) ≤ max 0 (Finset.univ.sup' Finset.univ_nonempty (fun g => θ f g)) := le_max_left _ _
  have hAB := max_le_max (le_refl (0:ℝ)) hN
  have hDm : mh f - lam * sem f ≤ m f := by
    have h2 := (abs_le.mp (hmb f)).1; linarith
  apply (div_le_iff₀ (hm f)).mpr
  rw [div_mul_eq_mul_div]
  apply (le_div_iff₀ hden).mpr
  calc max 0 (Finset.univ.sup' Finset.univ_nonempty (fun g => θ f g)) * (mh f - lam * sem f)
      ≤ max 0 (Finset.univ.sup' Finset.univ_nonempty (fun g => θ f g)) * m f :=
        mul_le_mul_of_nonneg_left hDm hA0
    _ ≤ max 0 (Finset.univ.sup' Finset.univ_nonempty (fun g => θh f g + lam * se f g)) * m f :=
        mul_le_mul_of_nonneg_right hAB (hm f).le

/-- A `certified` verdict is correct on the band event. -/
theorem certified_correct (θ θh se : F → F → ℝ) (m mh sem : F → ℝ) (lam ε : ℝ)
    (hθ : ∀ f g, |θ f g - θh f g| ≤ lam * se f g)
    (hmb : ∀ f, |m f - mh f| ≤ lam * sem f) (hm : ∀ f, 0 < m f)
    (f : F) (hden : 0 < mh f - lam * sem f) (hcert : RRplus θh se mh sem lam f ≤ ε) :
    RR θ m f ≤ ε :=
  le_trans (regret_bound_of_band θ θh se m mh sem lam hθ hmb hm f hden) hcert

/-- An `exceeds` verdict is correct on the band event. -/
theorem exceeds_correct (θ θh se : F → F → ℝ) (m mh sem : F → ℝ) (lam ε : ℝ)
    (hθ : ∀ f g, |θ f g - θh f g| ≤ lam * se f g)
    (hmb : ∀ f, |m f - mh f| ≤ lam * sem f) (hm : ∀ f, 0 < m f) (hε : 0 ≤ ε)
    (f : F) (hexc : ∃ g, ε * (mh f + lam * sem f) < θh f g - lam * se f g) :
    ε < RR θ m f := by
  obtain ⟨g, hg⟩ := hexc
  unfold RR
  have h1 := (abs_le.mp (hθ f g)).1
  have h2 := (abs_le.mp (hmb f)).2
  have h3 : ε * m f ≤ ε * (mh f + lam * sem f) := mul_le_mul_of_nonneg_left (by linarith) hε
  have h4 : θ f g ≤ max 0 (Finset.univ.sup' Finset.univ_nonempty (fun g => θ f g)) :=
    le_trans (Finset.le_sup' (fun g => θ f g) (Finset.mem_univ g)) (le_max_right _ _)
  apply (lt_div_iff₀ (hm f)).mpr
  linarith

/-- If the band fails with probability at most γ, a wrong definite verdict has probability
at most γ, because a wrong verdict can occur only off the band event. -/
theorem wrong_verdict_prob {Ω : Type*} [MeasurableSpace Ω] (P : MeasureTheory.Measure Ω)
    (band wrong : Set Ω) (γ : ENNReal) (hsub : wrong ⊆ bandᶜ) (hcov : P bandᶜ ≤ γ) :
    P wrong ≤ γ :=
  (MeasureTheory.measure_mono hsub).trans hcov


/-! ### Determinacy: a margin of twice the band forces the correct verdict -/

/-- If, on the band event, the population regret of `f` stays below the tolerance by twice the
band, the test returns `certified`. -/
theorem certified_of_margin (θ θh se : F → F → ℝ) (m mh sem : F → ℝ) (lam ε : ℝ)
    (hθ : ∀ f g, |θ f g - θh f g| ≤ lam * se f g)
    (hmb : ∀ f, |m f - mh f| ≤ lam * sem f) (hε : 0 ≤ ε)
    (f : F) (hden : 0 < mh f - lam * sem f)
    (hmargin : ∀ g, θ f g + 2 * (lam * se f g) ≤ ε * (m f - 2 * (lam * sem f))) :
    RRplus θh se mh sem lam f ≤ ε := by
  unfold RRplus
  apply (div_le_iff₀ hden).mpr
  have hm1 := (abs_le.mp (hmb f)).2
  have hstep : ε * (m f - 2 * (lam * sem f)) ≤ ε * (mh f - lam * sem f) :=
    mul_le_mul_of_nonneg_left (by linarith) hε
  apply max_le
  · exact mul_nonneg hε hden.le
  · apply Finset.sup'_le
    intro g _
    have h1 := (abs_le.mp (hθ f g)).1
    have h2 := hmargin g
    linarith

omit [Fintype F] [Nonempty F] in
/-- If, on the band event, the population regret of `f` against some rival is above the
tolerance by twice the band, the test returns `exceeds`. -/
theorem exceeds_of_margin (θ θh se : F → F → ℝ) (m mh sem : F → ℝ) (lam ε : ℝ)
    (hθ : ∀ f g, |θ f g - θh f g| ≤ lam * se f g)
    (hmb : ∀ f, |m f - mh f| ≤ lam * sem f) (hε : 0 ≤ ε)
    (f : F) (hmargin : ∃ g, ε * (m f + 2 * (lam * sem f)) < θ f g - 2 * (lam * se f g)) :
    ∃ g, ε * (mh f + lam * sem f) < θh f g - lam * se f g := by
  obtain ⟨g, hg⟩ := hmargin
  refine ⟨g, ?_⟩
  have h1 := (abs_le.mp (hθ f g)).2
  have h2 := (abs_le.mp (hmb f)).1
  have hstep : ε * (mh f + lam * sem f) ≤ ε * (m f + 2 * (lam * sem f)) :=
    mul_le_mul_of_nonneg_left (by linarith) hε
  linarith

/-- The squared influence terms of a weighted gap are at most the squared range times the sum of
squared weights.  With weights of sample mean one, that sum is `n (1 + κ̂ ^ 2)`. -/
theorem influence_sum_bound {κι : Type*} [Fintype κι] (r d : κι → ℝ) (θ c : ℝ)
    (hd : ∀ i, |d i - θ| ≤ c) :
    ∑ i, (r i * (d i - θ)) ^ 2 ≤ c ^ 2 * ∑ i, (r i) ^ 2 := by
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  have h2 : (d i - θ) ^ 2 ≤ c ^ 2 := sq_le_sq' (abs_le.mp (hd i)).1 (abs_le.mp (hd i)).2
  have hr : 0 ≤ (r i) ^ 2 := sq_nonneg _
  calc (r i * (d i - θ)) ^ 2 = (r i) ^ 2 * (d i - θ) ^ 2 := by ring
    _ ≤ (r i) ^ 2 * c ^ 2 := mul_le_mul_of_nonneg_left h2 hr
    _ = c ^ 2 * (r i) ^ 2 := by ring

/-! ### Stable rank, data entropy and rank -/

/-- First link: `∑ σ_i² ≤ σ_1 ∑ σ_i`, so the stable rank is at most `∑ σ_i / σ_1 = 1 / p_1`. -/
theorem stable_rank_le {κι : Type*} [Fintype κι] (σ : κι → ℝ) (s1 : ℝ)
    (h0 : ∀ i, 0 ≤ σ i) (h1 : ∀ i, σ i ≤ s1) :
    ∑ i, (σ i) ^ 2 ≤ s1 * ∑ i, σ i := by
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  have := mul_le_mul_of_nonneg_right (h1 i) (h0 i)
  calc (σ i) ^ 2 = σ i * σ i := by ring
    _ ≤ s1 * σ i := this

/-- Second link: the entropy of the shares is at least `log (1 / p_1)`, with `p_1` the largest
share, so `1 / p_1 ≤ exp (entropy)`.  (Natural logarithm; in bits this is `1 / p_1 ≤ 2 ^ h`.) -/
theorem entropy_ge_log_inv_max {κι : Type*} [Fintype κι] (p : κι → ℝ) (p1 : ℝ)
    (hp0 : ∀ i, 0 ≤ p i) (hp : ∑ i, p i = 1) (h1 : ∀ i, p i ≤ p1) :
    -Real.log p1 ≤ -∑ i, p i * Real.log (p i) := by
  have h : ∑ i, p i * Real.log (p i) ≤ ∑ i, p i * Real.log p1 := by
    apply Finset.sum_le_sum
    intro i _
    rcases (hp0 i).eq_or_lt with h | h
    · simp [← h]
    · exact mul_le_mul_of_nonneg_left (Real.log_le_log h (h1 i)) (hp0 i)
  rw [← Finset.sum_mul, hp, one_mul] at h
  linarith

/-! ### Selection bound (appendix proposition) -/

/-- A weight inside a mismatch budget `σ` moves the gap of a pair by at most `σ · sd(d)`. -/
theorem gap_le_of_budget (p d r : ι → ℝ) (m σ s : ℝ) (hp0 : ∀ i, 0 ≤ p i) (hp : ∑ i, p i = 1)
    (hr : ∑ i, p i * r i = 1) (hm : m = ∑ i, p i * d i) (hσ : 0 ≤ σ) (hs : 0 ≤ s)
    (hmis : ∑ i, p i * (r i - 1) ^ 2 ≤ σ ^ 2) (hvar : ∑ i, p i * (d i - m) ^ 2 ≤ s ^ 2) :
    ∑ i, p i * (r i * d i) ≤ m + σ * s := by
  have hid := gap_identity p d r m hp hr hm
  have hV : 0 ≤ ∑ i, p i * (d i - m) ^ 2 :=
    Finset.sum_nonneg (fun i _ => mul_nonneg (hp0 i) (sq_nonneg _))
  have hsq : (∑ i, p i * ((r i - 1) * (d i - m))) ^ 2 ≤ (σ * s) ^ 2 := by
    calc (∑ i, p i * ((r i - 1) * (d i - m))) ^ 2
        ≤ (∑ i, p i * (r i - 1) ^ 2) * (∑ i, p i * (d i - m) ^ 2) := weighted_cs p _ _ hp0
      _ ≤ σ ^ 2 * s ^ 2 := mul_le_mul hmis hvar hV (sq_nonneg _)
      _ = (σ * s) ^ 2 := by ring
  have habs := abs_le_of_sq_le_sq' hsq (mul_nonneg hσ hs)
  linarith [habs.2]

/-- Selection bound.  `d = ℓ_{f*} - ℓ_{g*}` with `f*` the benchmark winner (`m ≤ 0`) and
`Δ` a bound on the standard deviation of every pairwise loss difference: the deployment
regret of the benchmark winner is at most `Δ · sd(r)`. -/
theorem selection_bound (p d r : ι → ℝ) (m σ Δ : ℝ) (hp0 : ∀ i, 0 ≤ p i) (hp : ∑ i, p i = 1)
    (hr : ∑ i, p i * r i = 1) (hm : m = ∑ i, p i * d i) (hm0 : m ≤ 0) (hσ : 0 ≤ σ) (hΔ : 0 ≤ Δ)
    (hmis : ∑ i, p i * (r i - 1) ^ 2 ≤ σ ^ 2) (hvar : ∑ i, p i * (d i - m) ^ 2 ≤ Δ ^ 2) :
    ∑ i, p i * (r i * d i) ≤ Δ * σ := by
  have h := gap_le_of_budget p d r m σ Δ hp0 hp hr hm hσ hΔ hmis hvar
  linarith [mul_comm σ Δ]

/-! ### The criterion is minimax-optimal inside a small enough budget (two candidates) -/

/-- With `d = ℓ_f - ℓ_g`, `m = E_μ[d] ≤ 0` (so `f` is the benchmark winner), `s = sd(d)` and
budget `κ = t s`: (a) returning `f` never costs more than `(κ s - m₀)₊` inside the budget;
(b) an admissible weight attains it; (c) returning `g` costs `m₀ + κ s` on an admissible
weight, which is at least as much.  Here `m₀ = -m` and `κ s = t s²`. -/
theorem minimax_two (p d : ι → ℝ) (m t s : ℝ) (hp0 : ∀ i, 0 ≤ p i) (hp : ∑ i, p i = 1)
    (hm : m = ∑ i, p i * d i) (hm0 : m ≤ 0) (ht : 0 ≤ t) (hs : 0 ≤ s)
    (hvar : ∑ i, p i * (d i - m) ^ 2 = s ^ 2) (hz : ∀ i, t * |d i - m| ≤ 1) :
    (∀ r : ι → ℝ, (∑ i, p i * r i = 1) → (∑ i, p i * (r i - 1) ^ 2 ≤ (t * s) ^ 2) →
        max 0 (∑ i, p i * (r i * d i)) ≤ max 0 (m + t * s ^ 2)) ∧
    ((∀ i, 0 ≤ rPlus d m t i) ∧ (∑ i, p i * rPlus d m t i = 1) ∧
        (∑ i, p i * (rPlus d m t i - 1) ^ 2 = (t * s) ^ 2) ∧
        max 0 (∑ i, p i * (rPlus d m t i * d i)) = max 0 (m + t * s ^ 2)) ∧
    ((∀ i, 0 ≤ rMinus d m t i) ∧ (∑ i, p i * rMinus d m t i = 1) ∧
        (∑ i, p i * (rMinus d m t i - 1) ^ 2 = (t * s) ^ 2) ∧
        max 0 (-(∑ i, p i * (rMinus d m t i * d i))) = -m + t * s ^ 2) ∧
    max 0 (m + t * s ^ 2) ≤ -m + t * s ^ 2 := by
  have hts : 0 ≤ t * s ^ 2 := mul_nonneg ht (sq_nonneg s)
  refine ⟨?_, ⟨rPlus_nonneg d m t ht hz, rPlus_mean p d m t hp hm, rPlus_mismatch p d m t s hvar, ?_⟩,
    ⟨rMinus_nonneg d m t ht hz, rMinus_mean p d m t hp hm, rMinus_mismatch p d m t s hvar, ?_⟩, ?_⟩
  · intro r hr hbud
    have h := gap_le_of_budget p d r m (t * s) s hp0 hp hr hm (mul_nonneg ht hs) hs hbud (le_of_eq hvar)
    have h2 : m + t * s * s = m + t * s ^ 2 := by ring
    exact max_le_max (le_refl 0) (by linarith)
  · rw [rPlus_gap p d m t s hp hm hvar]
  · rw [rMinus_gap p d m t s hp hm hvar]
    have h : -(m - t * s ^ 2) = -m + t * s ^ 2 := by ring
    rw [h]; exact max_eq_right (by linarith)
  · exact max_le (by linarith) (by linarith)

/-! ### The worst case as a convex program -/

omit [Fintype ι] in
/-- Pointwise step of the Lagrangian argument: for `β > 0` the map
`r ↦ r a - (β/2)(r-1)²` on `r ≥ 0` is largest at the truncated tilt `max 0 (1 + a/β)`. -/
theorem tilt_pointwise (a β r : ℝ) (hβ : 0 < β) (hr : 0 ≤ r) :
    r * a - β / 2 * (r - 1) ^ 2
      ≤ max 0 (1 + a / β) * a - β / 2 * (max 0 (1 + a / β) - 1) ^ 2 := by
  obtain ⟨q, hq⟩ : ∃ q : ℝ, q = 1 + a / β := ⟨_, rfl⟩
  have ha : a = β * (q - 1) := by rw [hq]; field_simp; ring
  rw [← hq, ha]
  rcases le_total 0 q with h | h
  · rw [max_eq_right h]
    nlinarith [mul_nonneg hβ.le (sq_nonneg (r - q))]
  · rw [max_eq_left h]
    nlinarith [mul_nonneg (mul_nonneg hβ.le hr) (by linarith : (0 : ℝ) ≤ r - 2 * q)]

/-- Proposition (worst case is a truncated tilt), part (i), sufficiency.  If the truncated
tilt `r* = max 0 (1 + (d - α)/β)` with `β > 0` has mean one and sits on the budget, then it
maximizes the deployment gap over every admissible weight inside the budget. -/
theorem truncated_tilt_optimal (p d r rs : ι → ℝ) (α β κ : ℝ) (hp0 : ∀ i, 0 ≤ p i) (hβ : 0 < β)
    (hrs : ∀ i, rs i = max 0 (1 + (d i - α) / β))
    (hrs_mean : ∑ i, p i * rs i = 1) (hrs_bud : ∑ i, p i * (rs i - 1) ^ 2 = κ ^ 2)
    (hr0 : ∀ i, 0 ≤ r i) (hr : ∑ i, p i * r i = 1) (hbud : ∑ i, p i * (r i - 1) ^ 2 ≤ κ ^ 2) :
    ∑ i, p i * (r i * d i) ≤ ∑ i, p i * (rs i * d i) := by
  have hpt : ∀ i, p i * (r i * d i) - α * (p i * r i) - β / 2 * (p i * (r i - 1) ^ 2)
      ≤ p i * (rs i * d i) - α * (p i * rs i) - β / 2 * (p i * (rs i - 1) ^ 2) := by
    intro i
    have h := tilt_pointwise (d i - α) β (r i) hβ (hr0 i)
    rw [← hrs i] at h
    have h2 := mul_le_mul_of_nonneg_left h (hp0 i)
    nlinarith [h2]
  have hsum := Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => hpt i)
  simp only [Finset.sum_sub_distrib, ← Finset.mul_sum] at hsum
  rw [hr, hrs_mean, hrs_bud] at hsum
  nlinarith [mul_nonneg hβ.le (sub_nonneg.mpr hbud)]

/-- Part (ii), all-slack case.  When the untruncated tilt `1 + t (d - m)` is nonnegative, it
is admissible, sits on the budget `κ = t s`, and attains the Cauchy–Schwarz value
`E_μ[d] + κ sd(d)`, which no weight inside the budget exceeds. -/
theorem all_slack_value (p d : ι → ℝ) (m t s : ℝ) (hp0 : ∀ i, 0 ≤ p i) (hp : ∑ i, p i = 1)
    (hm : m = ∑ i, p i * d i) (ht : 0 ≤ t) (hs : 0 ≤ s)
    (hvar : ∑ i, p i * (d i - m) ^ 2 = s ^ 2) :
    (∑ i, p i * (rPlus d m t i * d i) = m + (t * s) * s) ∧
    (∀ r : ι → ℝ, (∑ i, p i * r i = 1) → (∑ i, p i * (r i - 1) ^ 2 ≤ (t * s) ^ 2) →
        ∑ i, p i * (r i * d i) ≤ m + (t * s) * s) := by
  refine ⟨?_, ?_⟩
  · rw [rPlus_gap p d m t s hp hm hvar]; ring
  · intro r hr hbud
    exact gap_le_of_budget p d r m (t * s) s hp0 hp hr hm (mul_nonneg ht hs) hs hbud (le_of_eq hvar)

/-- Part (iii), the inequality `κ⁺ ≥ κ`.  The worst-case gap never exceeds the
Cauchy–Schwarz value, so a budget inside the stability radius (`m + κ s ≤ 0`) keeps the
order of the pair under every weight; the sharp radius is therefore at least the stability
radius. -/
theorem sharp_radius_ge (p d r : ι → ℝ) (m κ s : ℝ) (hp0 : ∀ i, 0 ≤ p i) (hp : ∑ i, p i = 1)
    (hr : ∑ i, p i * r i = 1) (hm : m = ∑ i, p i * d i) (hκ : 0 ≤ κ) (hs : 0 ≤ s)
    (hbud : ∑ i, p i * (r i - 1) ^ 2 ≤ κ ^ 2) (hvar : ∑ i, p i * (d i - m) ^ 2 = s ^ 2)
    (hin : m + κ * s ≤ 0) : ∑ i, p i * (r i * d i) ≤ 0 :=
  le_trans (gap_le_of_budget p d r m κ s hp0 hp hr hm hκ hs hbud (le_of_eq hvar)) hin

/-! ### Only the projection acts, and minimality (abstract inner-product form)

The loss differences live in a real inner-product space `E` (for a finite benchmark,
functions on the cases with the benchmark-weighted inner product); `K` is the span of the
centered loss differences and `v = r - 1` the shift. -/

section Projection
open scoped InnerProductSpace
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A shift acts on a loss difference in `K` only through its projection on `K`. -/
theorem only_projection_acts (K : Submodule ℝ E) [K.HasOrthogonalProjection] (x v : E)
    (hx : x ∈ K) : ⟪x, v⟫_ℝ = ⟪x, K.starProjection v⟫_ℝ := by
  have h := Submodule.starProjection_inner_eq_zero (K := K) v x hx
  rw [inner_sub_left] at h
  have c1 := real_inner_comm x v
  have c2 := real_inner_comm x (K.starProjection v)
  linarith

/-- Equal projections give identical pairwise gaps. -/
theorem equal_projection_equal_gap (K : Submodule ℝ E) [K.HasOrthogonalProjection] (x v v' : E)
    (hx : x ∈ K) (h : K.starProjection v = K.starProjection v') : ⟪x, v⟫_ℝ = ⟪x, v'⟫_ℝ := by
  rw [only_projection_acts K x v hx, only_projection_acts K x v' hx, h]

/-- The visible mismatch is at most the mismatch. -/
theorem visible_mismatch_le (K : Submodule ℝ E) [K.HasOrthogonalProjection] (v : E) :
    ‖K.starProjection v‖ ≤ ‖v‖ := K.norm_starProjection_apply_le v

/-- Equality holds only if the shift lies in `K`. -/
theorem visible_mismatch_eq_iff (K : Submodule ℝ E) [K.HasOrthogonalProjection] (v : E) :
    ‖K.starProjection v‖ = ‖v‖ ↔ v ∈ K := by
  constructor
  · intro h
    have horth : ⟪K.starProjection v, v - K.starProjection v⟫_ℝ = 0 := by
      have h0 := Submodule.starProjection_inner_eq_zero (K := K) v (K.starProjection v)
        (Submodule.starProjection_apply_mem K v)
      rw [real_inner_comm] at h0; exact h0
    have hpy := norm_add_sq_eq_norm_sq_add_norm_sq_real horth
    rw [add_sub_cancel] at hpy
    have hz : ‖v - K.starProjection v‖ * ‖v - K.starProjection v‖ = 0 := by
      rw [h] at hpy; linarith
    have hz' : ‖v - K.starProjection v‖ = 0 := mul_self_eq_zero.mp hz
    have hv : v = K.starProjection v := sub_eq_zero.mp (norm_eq_zero.mp hz')
    rw [hv]; exact Submodule.starProjection_apply_mem K v
  · intro h
    rw [Submodule.starProjection_eq_self_iff.mpr h]

/-- Minimality, first half: two different shifts inside the span of a family `S` of loss
differences are told apart by some member of the family. -/
theorem minimality_exists_pair (S : Set E) (v v' : E) (hv : v ∈ Submodule.span ℝ S)
    (hv' : v' ∈ Submodule.span ℝ S) (hne : v ≠ v') : ∃ x ∈ S, ⟪x, v⟫_ℝ ≠ ⟪x, v'⟫_ℝ := by
  by_contra hcon
  push Not at hcon
  have hsub : Submodule.span ℝ S ≤ (Submodule.span ℝ {v - v'})ᗮ := by
    apply Submodule.span_le.mpr
    intro x hx
    apply Submodule.mem_orthogonal_singleton_iff_inner_left.mpr
    rw [inner_sub_right, hcon x hx, sub_self]
  have hmem : v - v' ∈ (Submodule.span ℝ {v - v'})ᗮ := hsub (Submodule.sub_mem _ hv hv')
  have h0 : ⟪v - v', v - v'⟫_ℝ = 0 := Submodule.mem_orthogonal_singleton_iff_inner_left.mp hmem
  exact hne (sub_eq_zero.mp (inner_self_eq_zero.mp h0))

end Projection

/-- Minimality, second half: if a pair's inner products with the two shifts differ, some
benchmark gap `m` gives the pair opposite strict orders under the two shifts. -/
theorem opposite_orderings (a b : ℝ) (h : a ≠ b) : ∃ m : ℝ, (m + a) * (m + b) < 0 := by
  refine ⟨-(a + b) / 2, ?_⟩
  have h1 : (-(a + b) / 2 + a) * (-(a + b) / 2 + b) = -((a - b) ^ 2) / 4 := by ring
  rw [h1]
  have h2 : 0 < (a - b) ^ 2 :=
    lt_of_le_of_ne (sq_nonneg _) (Ne.symm (pow_ne_zero 2 (sub_ne_zero.mpr h)))
  linarith

/-! ### Limit law for the stability radius -/

open Filter Topology in
/-- If `K - 1 = n` rivals have independent radii with distribution function `F`, the winner's
radius exceeds `x` with probability `(1 - F x) ^ n`.  When `n · F (a_n t) → t^(1+α)`, this
survival probability at `x = a_n t` tends to the Weibull value `exp (-t^(1+α))`. -/
theorem weibull_limit (F : ℝ → ℝ) (a : ℕ → ℝ) (t α : ℝ)
    (h : Tendsto (fun n : ℕ => (n : ℝ) * F (a n * t)) atTop (𝓝 (t ^ (1 + α)))) :
    Tendsto (fun n : ℕ => (1 - F (a n * t)) ^ n) atTop (𝓝 (Real.exp (-(t ^ (1 + α))))) := by
  have hg : Tendsto (fun n : ℕ => (n : ℝ) * (-F (a n * t))) atTop (𝓝 (-(t ^ (1 + α)))) := by
    simpa [mul_neg] using h.neg
  have := Real.tendsto_one_add_pow_exp_of_tendsto hg
  simpa [sub_eq_add_neg] using this

open Filter Topology in
/-- The tail condition gives the scaling used in `weibull_limit`.  If
`F x / (c x^(1+α)) → 1` as `x ↓ 0` and `a_n = (c n)^(-1/(1+α))`, then
`n · F (a_n t) → t^(1+α)` for every `t > 0`. -/
theorem scaled_tail (F : ℝ → ℝ) (c α t : ℝ) (hc : 0 < c) (hα : 0 < 1 + α) (ht : 0 < t)
    (hF : Tendsto (fun x => F x / (c * x ^ (1 + α))) (𝓝[>] 0) (𝓝 1)) :
    Tendsto (fun n : ℕ => (n : ℝ) * F ((c * n) ^ (-1 / (1 + α)) * t)) atTop
      (𝓝 (t ^ (1 + α))) := by
  have hexp : (0 : ℝ) < 1 / (1 + α) := by positivity
  -- the scale tends to zero from the right
  have hcn : Tendsto (fun n : ℕ => c * (n : ℝ)) atTop atTop :=
    Tendsto.const_mul_atTop hc tendsto_natCast_atTop_atTop
  have ha0 : Tendsto (fun n : ℕ => (c * (n : ℝ)) ^ (-1 / (1 + α))) atTop (𝓝 0) := by
    have h1 := (tendsto_rpow_neg_atTop hexp).comp hcn
    refine h1.congr (fun n => ?_)
    simp only [Function.comp]
    congr 1; ring
  have hx0 : Tendsto (fun n : ℕ => (c * (n : ℝ)) ^ (-1 / (1 + α)) * t) atTop (𝓝 0) := by
    simpa using ha0.mul_const t
  have hpos : ∀ᶠ n : ℕ in atTop, 0 < (c * (n : ℝ)) ^ (-1 / (1 + α)) * t := by
    filter_upwards [eventually_gt_atTop 0] with n hn
    have : 0 < c * (n : ℝ) := mul_pos hc (by exact_mod_cast hn)
    exact mul_pos (Real.rpow_pos_of_pos this _) ht
  have hx : Tendsto (fun n : ℕ => (c * (n : ℝ)) ^ (-1 / (1 + α)) * t) atTop (𝓝[>] 0) :=
    tendsto_nhdsWithin_iff.mpr ⟨hx0, hpos⟩
  have hratio := hF.comp hx
  have hfin : Tendsto (fun n : ℕ => t ^ (1 + α) *
      (F ((c * (n : ℝ)) ^ (-1 / (1 + α)) * t) /
        (c * ((c * (n : ℝ)) ^ (-1 / (1 + α)) * t) ^ (1 + α)))) atTop (𝓝 (t ^ (1 + α))) := by
    simpa using hratio.const_mul (t ^ (1 + α))
  refine hfin.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hcn' : 0 < c * (n : ℝ) := mul_pos hc hn'
  have hpow : ((c * (n : ℝ)) ^ (-1 / (1 + α)) * t) ^ (1 + α) = (c * (n : ℝ))⁻¹ * t ^ (1 + α) := by
    rw [Real.mul_rpow (Real.rpow_nonneg hcn'.le _) ht.le, ← Real.rpow_mul hcn'.le]
    have : -1 / (1 + α) * (1 + α) = -1 := by field_simp
    rw [this, Real.rpow_neg_one]
  have htp : 0 < t ^ (1 + α) := Real.rpow_pos_of_pos ht _
  rw [hpow]
  field_simp

open MeasureTheory ProbabilityTheory in
/-- The step the limit law starts from.  If the rivals' radii `X i` are independent and each has
distribution function value `F x` at `x`, then all of them exceed `x` (that is, their minimum
exceeds `x`) with probability `(1 - F x) ^ n`, where `n` is the number of rivals. -/
theorem min_survival {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    {R : Type*} [Fintype R] (X : R → Ω → ℝ) (hX : ∀ i, Measurable (X i))
    (hind : iIndepFun X P) (F : ℝ → ℝ) (x : ℝ)
    (hF : ∀ i, P.real {ω | X i ω ≤ x} = F x) :
    P.real {ω | ∀ i, x < X i ω} = (1 - F x) ^ Fintype.card R := by
  have hset : {ω | ∀ i, x < X i ω} = ⋂ i, X i ⁻¹' Set.Ioi x := by
    ext ω; simp
  have hprod : P (⋂ i, X i ⁻¹' Set.Ioi x) = ∏ i, P (X i ⁻¹' Set.Ioi x) :=
    hind.meas_iInter (fun i => ⟨Set.Ioi x, measurableSet_Ioi, rfl⟩)
  have hone : ∀ i, P.real (X i ⁻¹' Set.Ioi x) = 1 - F x := by
    intro i
    have hc : X i ⁻¹' Set.Ioi x = {ω | X i ω ≤ x}ᶜ := by
      ext ω; simp
    rw [hc, measureReal_compl (measurableSet_le (hX i) measurable_const), hF i]
    simp
  rw [hset, Measure.real, hprod, ENNReal.toReal_prod]
  have : ∀ i, (P (X i ⁻¹' Set.Ioi x)).toReal = 1 - F x := fun i => hone i
  simp [this]

open MeasureTheory ProbabilityTheory Filter Topology in
/-- The limit law, composed.  For each `n`, let `n` rivals have independent radii with common
distribution function `F`, where `F x / (c x^(1+α)) → 1` as `x ↓ 0`.  With
`a_n = (c n)^(-1/(1+α))`, the probability that the smallest radius exceeds `a_n t` tends to
`exp (-t^(1+α))` for every `t > 0`. -/
theorem stability_radius_limit {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (P : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (P n)]
    (X : ∀ n, Fin n → Ω n → ℝ) (hX : ∀ n i, Measurable (X n i))
    (hind : ∀ n, iIndepFun (X n) (P n)) (F : ℝ → ℝ)
    (hF1 : ∀ n i x, (P n).real {ω | X n i ω ≤ x} = F x)
    (c α t : ℝ) (hc : 0 < c) (hα : 0 < 1 + α) (ht : 0 < t)
    (hF : Tendsto (fun x => F x / (c * x ^ (1 + α))) (𝓝[>] 0) (𝓝 1)) :
    Tendsto (fun n : ℕ => (P n).real {ω | ∀ i, (c * n) ^ (-1 / (1 + α)) * t < X n i ω})
      atTop (𝓝 (Real.exp (-(t ^ (1 + α))))) := by
  have h := weibull_limit F (fun n : ℕ => (c * (n : ℝ)) ^ (-1 / (1 + α))) t α
    (scaled_tail F c α t hc hα ht hF)
  refine h.congr (fun n => ?_)
  rw [min_survival (P n) (X n) (hX n) (hind n) F _ (fun i => hF1 n i _)]
  simp

/-- The median of the limit: `exp (-t^(1+α)) = 1/2` at `t = (log 2)^(1/(1+α))`. -/
theorem weibull_median (α : ℝ) (hα : 0 < 1 + α) :
    Real.exp (-(((Real.log 2) ^ (1 / (1 + α))) ^ (1 + α))) = 1 / 2 := by
  have hl : 0 ≤ Real.log 2 := Real.log_nonneg (by norm_num)
  rw [← Real.rpow_mul hl]
  have h1 : 1 / (1 + α) * (1 + α) = 1 := by field_simp
  rw [h1, Real.rpow_one, Real.exp_neg, Real.exp_log (by norm_num)]
  norm_num

end AIGDT

#print axioms AIGDT.budget_keeps_order
#print axioms AIGDT.budget_leaves_direction_open
#print axioms AIGDT.regret_bound_of_band
#print axioms AIGDT.certified_correct
#print axioms AIGDT.exceeds_correct
#print axioms AIGDT.wrong_verdict_prob
#print axioms AIGDT.selection_bound
#print axioms AIGDT.minimax_two
#print axioms AIGDT.truncated_tilt_optimal
#print axioms AIGDT.all_slack_value
#print axioms AIGDT.sharp_radius_ge
#print axioms AIGDT.only_projection_acts
#print axioms AIGDT.equal_projection_equal_gap
#print axioms AIGDT.visible_mismatch_eq_iff
#print axioms AIGDT.minimality_exists_pair
#print axioms AIGDT.opposite_orderings
#print axioms AIGDT.weibull_limit
#print axioms AIGDT.scaled_tail
#print axioms AIGDT.min_survival
#print axioms AIGDT.stability_radius_limit
#print axioms AIGDT.weibull_median
#print axioms AIGDT.certified_of_margin
#print axioms AIGDT.exceeds_of_margin
#print axioms AIGDT.influence_sum_bound
#print axioms AIGDT.stable_rank_le
#print axioms AIGDT.entropy_ge_log_inv_max
