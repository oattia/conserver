import Conserver.Part4SheavesAndWorldModels.Ch12_LatentWorldModels
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Complex.ExponentialBounds

/-!
# Spectral Water-Filling, Crooks Constant-Speed Optimality, & Gauge-Muon

**Monograph Alignment**: Chapter 14 (*Orthogonalized Optimization, Low-Bandwidth Sync, and Data Selection*,
`ch14_optimization_and_alignment.tex`, §14.1, §14.5)
**Python Counterpart**: `conserver/optimizer_and_losses.py` (`ConserverOptimizer`) &
`conserver/distributed_and_robustness.py` (`KroneckerSOAPOptimizer`)

## Pedagogical Overview
Slow-clock synaptic optimization (`θ_τ ∈ Θ`) obeys exact thermodynamic and gauge-symmetry laws:
1. **MIMO Capacity `GL(d)` Invariance, Spectral Co-Ordering, & KKT Water-Filling**:
   Shannon MIMO capacity `½ log det(I + C G)` and all Hankel moment traces `tr((C G)^k)` are
   `GL(d)`-invariant, maximized when signal and Fisher spectra are co-ordered, and condense
   subthreshold nuisance modes to exact `c* = 0` for `β g ≤ 1/ε² + 2μ` (`0 < β ≤ 1`).
2. **Crooks Constant Thermodynamic Speed**:
   Irreversible finite-depth entropy production `L ∑ d_l - (∑ √d_l)²` vanishes iff step-wise
   Fisher/KL speed `d_l` is constant across all layers.
3. **Parameter–Activation Gauge Duality, `SOAP → Muon` Collapse, & Grokking**:
   Rotating hidden fibers `h ↦ R h` conjugates `(W_in, W_out) ↦ (R W_in, W_out Rᵀ)`; `RMSNorm + Liouville`
   isotropy (`R_cov = I`) collapses `GL(n)` Kronecker-whitened polar optimization onto `O(n)` Polar
   `O(n)` Polar `Muon` (closed under `4×4` quaternionic `Sp(q)` blocks and eliminating `κ²`
   untangling slowdown vs. unpreconditioned gradient descent); analytical half-space `piHalfSpaceProject`
   bounds stale uphill overshoot; and weight decay selects low-norm `G`-equivariant circuits over
   nullspace memorization (`Grokking`).
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. `GL(d)` Gauge Invariance of Shannon MIMO Capacity & Hankel Traces -/

/-- Similarity transformation of `C * G` under `C' = A C Aᵀ`, `G' = (A⁻¹)ᵀ G A⁻¹`. -/
theorem mimo_product_conj {d : ℕ}
    (C G : Matrix (Fin d) (Fin d) ℝ)
    (A : (Matrix (Fin d) (Fin d) ℝ)ˣ) :
    (A.val * C * A.valᵀ) * ((A⁻¹).valᵀ * G * (A⁻¹).val) =
      A.val * (C * G) * (A⁻¹).val := by
  have hmid : A.valᵀ * (A⁻¹).valᵀ = (1 : Matrix (Fin d) (Fin d) ℝ) := by
    rw [← Matrix.transpose_mul, Units.inv_mul, Matrix.transpose_one]
  calc
    (A.val * C * A.valᵀ) * ((A⁻¹).valᵀ * G * (A⁻¹).val)
        = A.val * C * (A.valᵀ * (A⁻¹).valᵀ) * G * (A⁻¹).val := by simp only [Matrix.mul_assoc]
    _ = A.val * C * 1 * G * (A⁻¹).val := by rw [hmid]
    _ = A.val * (C * G) * (A⁻¹).val := by simp only [Matrix.mul_one, Matrix.mul_assoc]

/-- Similarity transformation of `1 + C * G` under `A ∈ GL(d, ℝ)`. -/
theorem mimo_one_add_conj {d : ℕ}
    (C G : Matrix (Fin d) (Fin d) ℝ)
    (A : (Matrix (Fin d) (Fin d) ℝ)ˣ) :
    1 + (A.val * C * A.valᵀ) * ((A⁻¹).valᵀ * G * (A⁻¹).val) =
      A.val * (1 + C * G) * (A⁻¹).val := by
  rw [mimo_product_conj, Matrix.mul_add, Matrix.add_mul, Matrix.mul_one, Units.mul_inv]

/-- **`GL(d)` Gauge Invariance of `det(1 + C G)`**. -/
theorem mimo_det_gauge_invariance {d : ℕ}
    (C G : Matrix (Fin d) (Fin d) ℝ)
    (A : (Matrix (Fin d) (Fin d) ℝ)ˣ) :
    Matrix.det (1 + (A.val * C * A.valᵀ) * ((A⁻¹).valᵀ * G * (A⁻¹).val)) =
      Matrix.det (1 + C * G) := by
  rw [mimo_one_add_conj, Matrix.det_mul, Matrix.det_mul]
  calc
    Matrix.det A.val * Matrix.det (1 + C * G) * Matrix.det (A⁻¹).val
        = (Matrix.det A.val * Matrix.det (A⁻¹).val) * Matrix.det (1 + C * G) := by ring
    _ = Matrix.det (A.val * (A⁻¹).val) * Matrix.det (1 + C * G) := by rw [← Matrix.det_mul]
    _ = Matrix.det (1 : Matrix (Fin d) (Fin d) ℝ) * Matrix.det (1 + C * G) := by rw [Units.mul_inv]
    _ = Matrix.det (1 + C * G) := by rw [Matrix.det_one, one_mul]

/-- **`GL(d)` Gauge Invariance of Shannon MIMO Capacity `(1/2) log det(1 + C G)`**. -/
theorem mimo_capacity_gauge_invariance {d : ℕ}
    (C G : Matrix (Fin d) (Fin d) ℝ)
    (A : (Matrix (Fin d) (Fin d) ℝ)ˣ) :
    (1 / 2 : ℝ) *
        Real.log (Matrix.det (1 + (A.val * C * A.valᵀ) * ((A⁻¹).valᵀ * G * (A⁻¹).val))) =
      (1 / 2 : ℝ) * Real.log (Matrix.det (1 + C * G)) := by
  rw [mimo_det_gauge_invariance]

/-- Similarity of all matrix powers `(C' * G')^k = A * (C * G)^k * A⁻¹`. -/
theorem mimo_pow_conj {d : ℕ}
    (C G : Matrix (Fin d) (Fin d) ℝ)
    (A : (Matrix (Fin d) (Fin d) ℝ)ˣ) (k : ℕ) :
    (((A.val * C * A.valᵀ) * ((A⁻¹).valᵀ * G * (A⁻¹).val)) ^ k) =
      A.val * ((C * G) ^ k) * (A⁻¹).val := by
  induction k with
  | zero => simp
  | succ k ih =>
      rw [pow_succ, ih, mimo_product_conj]
      calc
        (A.val * (C * G) ^ k * (A⁻¹).val) * (A.val * (C * G) * (A⁻¹).val)
            = A.val * (C * G) ^ k * ((A⁻¹).val * A.val) * (C * G) * (A⁻¹).val := by
                simp only [Matrix.mul_assoc]
        _ = A.val * ((C * G) ^ k * (C * G)) * (A⁻¹).val := by
                rw [Units.inv_mul, Matrix.mul_one]; simp only [Matrix.mul_assoc]
        _ = A.val * ((C * G) ^ (k + 1)) * (A⁻¹).val := by rw [← pow_succ]

/-- **`GL(d)` Gauge Invariance of All Hankel Moment Traces `trace((C G)^k)`**. -/
theorem mimo_trace_pow_gauge_invariance {d : ℕ}
    (C G : Matrix (Fin d) (Fin d) ℝ)
    (A : (Matrix (Fin d) (Fin d) ℝ)ˣ) (k : ℕ) :
    Matrix.trace (((A.val * C * A.valᵀ) * ((A⁻¹).valᵀ * G * (A⁻¹).val)) ^ k) =
      Matrix.trace ((C * G) ^ k) := by
  rw [mimo_pow_conj, Matrix.trace_mul_comm, ← Matrix.mul_assoc, Units.inv_mul, Matrix.one_mul]

/-! ## 2. Spectral Co-Ordering & Exact KKT Water-Filling Condensation -/

/-- Exact two-mode spectral rearrangement identity. -/
theorem spectral_rearrangement_identity (c₁ c₂ g₁ g₂ : ℝ) :
    (1 + c₁ * g₁) * (1 + c₂ * g₂) - (1 + c₁ * g₂) * (1 + c₂ * g₁) =
      (c₁ - c₂) * (g₁ - g₂) := by
  ring

/-- Co-ordered non-negative eigenvalues maximize two-mode MIMO log-capacity. -/
theorem spectral_rearrangement_log_le {c₁ c₂ g₁ g₂ : ℝ}
    (hc₂ : 0 ≤ c₂) (hc : c₂ ≤ c₁) (hg₂ : 0 ≤ g₂) (hg : g₂ ≤ g₁) :
    Real.log ((1 + c₁ * g₂) * (1 + c₂ * g₁)) ≤
      Real.log ((1 + c₁ * g₁) * (1 + c₂ * g₂)) := by
  have hc₁ : 0 ≤ c₁ := le_trans hc₂ hc
  have hg₁ : 0 ≤ g₁ := le_trans hg₂ hg
  have hpos_mis : 0 < (1 + c₁ * g₂) * (1 + c₂ * g₁) := mul_pos (by nlinarith) (by nlinarith)
  have hdiff : 0 ≤ (c₁ - c₂) * (g₁ - g₂) := mul_nonneg (sub_nonneg.mpr hc) (sub_nonneg.mpr hg)
  exact Real.log_le_log hpos_mis (by linarith [spectral_rearrangement_identity c₁ c₂ g₁ g₂])

/-- Strict two-mode MIMO log-capacity inequality holds iff `c₂ < c₁ ∧ g₂ < g₁`. -/
theorem spectral_rearrangement_log_lt_iff {c₁ c₂ g₁ g₂ : ℝ}
    (hc₂ : 0 ≤ c₂) (hc : c₂ ≤ c₁) (hg₂ : 0 ≤ g₂) (hg : g₂ ≤ g₁) :
    Real.log ((1 + c₁ * g₂) * (1 + c₂ * g₁)) <
      Real.log ((1 + c₁ * g₁) * (1 + c₂ * g₂)) ↔
        c₂ < c₁ ∧ g₂ < g₁ := by
  have hc₁ : 0 ≤ c₁ := le_trans hc₂ hc
  have hg₁ : 0 ≤ g₁ := le_trans hg₂ hg
  have hpos_mis : 0 < (1 + c₁ * g₂) * (1 + c₂ * g₁) := mul_pos (by nlinarith) (by nlinarith)
  have hpos_co : 0 < (1 + c₁ * g₁) * (1 + c₂ * g₂) := mul_pos (by nlinarith) (by nlinarith)
  rw [Real.log_lt_log_iff hpos_mis hpos_co]
  constructor
  · intro hlt
    have hprod_pos : 0 < (c₁ - c₂) * (g₁ - g₂) := by
      linarith [spectral_rearrangement_identity c₁ c₂ g₁ g₂]
    exact ⟨lt_of_le_of_ne hc (fun heq => lt_irrefl (0 : ℝ) (by rw [heq, sub_self, zero_mul] at hprod_pos; exact hprod_pos)),
      lt_of_le_of_ne hg (fun heq => lt_irrefl (0 : ℝ) (by rw [heq, sub_self, mul_zero] at hprod_pos; exact hprod_pos))⟩
  · rintro ⟨hclt, hglt⟩
    linarith [mul_pos (sub_pos.mpr hclt) (sub_pos.mpr hglt), spectral_rearrangement_identity c₁ c₂ g₁ g₂]

/-- Per-mode Gaussian rate-distortion / MIMO water-filling free energy on `c ≥ 0`. -/
def waterfillMode (epsSq beta mu g c : ℝ) : ℝ :=
  (1 / 2 : ℝ) * Real.log (epsSq + c) - (beta / 2) * Real.log (1 + g * c) + mu * c

/-- Analytical derivative expression of `waterfillMode` wrt `c`. -/
def waterfillModeDeriv (epsSq beta mu g c : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (1 / (epsSq + c) - beta * g / (1 + g * c)) + mu

/-- Exact derivative of `waterfillMode` for all `c ≥ 0` (`epsSq > 0, g ≥ 0`). -/
theorem hasDerivAt_waterfillMode {epsSq beta mu g c : ℝ}
    (heps : 0 < epsSq) (hg : 0 ≤ g) (hc : 0 ≤ c) :
    HasDerivAt (waterfillMode epsSq beta mu g)
      ((1 / 2 : ℝ) * (1 / (epsSq + c) - beta * g / (1 + g * c)) + mu) c := by
  have heps_c_pos : 0 < epsSq + c := by linarith
  have hgc_pos : 0 < 1 + g * c := by nlinarith
  have h1_inner : HasDerivAt (fun x : ℝ => epsSq + x) 1 c := by
    simpa using (hasDerivAt_const c epsSq).fun_add (hasDerivAt_id c)
  have h1_log : HasDerivAt (fun x : ℝ => Real.log (epsSq + x)) ((epsSq + c)⁻¹ * 1) c :=
    (Real.hasDerivAt_log heps_c_pos.ne').comp c h1_inner
  have h2_inner : HasDerivAt (fun x : ℝ => 1 + g * x) g c :=
    ((hasDerivAt_const c (1 : ℝ)).fun_add ((hasDerivAt_id c).const_mul g)).congr_deriv (by ring)
  have h2_log : HasDerivAt (fun x : ℝ => Real.log (1 + g * x)) ((1 + g * c)⁻¹ * g) c := by
    simpa [Function.comp_def] using (Real.hasDerivAt_log hgc_pos.ne').comp c h2_inner
  have hlin : HasDerivAt (fun x : ℝ => mu * x) mu c := by
    simpa [mul_one] using (hasDerivAt_id c).const_mul mu
  refine (((h1_log.const_mul (1 / 2 : ℝ)).fun_sub (h2_log.const_mul (beta / 2))).fun_add hlin).congr_deriv ?_
  field_simp [heps_c_pos.ne', hgc_pos.ne']

/-- Quadratic coefficient `A` of the `waterfillModeDeriv` numerator `A c² + B c - D`. -/
def waterfillQuadA (mu g : ℝ) : ℝ := 2 * mu * g

/-- Quadratic coefficient `B` of the `waterfillModeDeriv` numerator `A c² + B c - D`. -/
def waterfillQuadB (epsSq beta mu g : ℝ) : ℝ := g * (1 - beta) + 2 * mu * (1 + g * epsSq)

/-- Quadratic constant `D` of the `waterfillModeDeriv` numerator `A c² + B c - D`. -/
def waterfillQuadD (epsSq beta mu g : ℝ) : ℝ := beta * g * epsSq - 1 - 2 * mu * epsSq

/-- Exact rational decomposition of `waterfillModeDeriv`. -/
theorem waterfillModeDeriv_eq_quad {epsSq beta mu g c : ℝ}
    (heps : 0 < epsSq) (hg : 0 ≤ g) (hc : 0 ≤ c) :
    (1 / 2 : ℝ) * (1 / (epsSq + c) - beta * g / (1 + g * c)) + mu =
      (waterfillQuadA mu g * c ^ 2 + waterfillQuadB epsSq beta mu g * c -
        waterfillQuadD epsSq beta mu g) / (2 * (epsSq + c) * (1 + g * c)) := by
  have heps_c_ne : epsSq + c ≠ 0 := by linarith
  have hgc_ne : 1 + g * c ≠ 0 := by nlinarith
  unfold waterfillQuadA waterfillQuadB waterfillQuadD
  field_simp [heps_c_ne, hgc_ne]; ring

/-- Continuity of `waterfillMode` on `[a, b]` for `0 ≤ a`. -/
lemma continuousOn_waterfillMode {epsSq beta mu g a b : ℝ}
    (heps : 0 < epsSq) (hg : 0 ≤ g) (ha : 0 ≤ a) :
    ContinuousOn (waterfillMode epsSq beta mu g) (Set.Icc a b) :=
  fun _ hx => (hasDerivAt_waterfillMode heps hg (le_trans ha hx.1)).continuousAt.continuousWithinAt

/-- **Exact Global Subthreshold Condensation (General Sharp Condition)**. -/
theorem waterfillMode_condensation_general {epsSq beta mu g c : ℝ}
    (heps : 0 < epsSq) (hmu : 0 < mu) (hg : 0 ≤ g)
    (hsub : beta * g ≤ 1 / epsSq + 2 * mu)
    (hslope : g * (beta - 1) ≤ 2 * mu * (1 + g * epsSq))
    (hc : 0 < c) :
    waterfillMode epsSq beta mu g 0 < waterfillMode epsSq beta mu g c := by
  obtain ⟨t, ht, hslope_eq⟩ := exists_hasDerivAt_eq_slope
    (waterfillMode epsSq beta mu g) (waterfillModeDeriv epsSq beta mu g) hc
    (continuousOn_waterfillMode heps hg le_rfl)
    (fun x hx => hasDerivAt_waterfillMode heps hg (le_of_lt hx.1))
  have ht_pos : 0 < t := ht.1
  have hderiv_pos : 0 < waterfillModeDeriv epsSq beta mu g t := by
    unfold waterfillModeDeriv
    rw [waterfillModeDeriv_eq_quad heps hg (le_of_lt ht_pos)]
    have hD_nonpos : waterfillQuadD epsSq beta mu g ≤ 0 := by
      unfold waterfillQuadD
      have hmul := mul_le_mul_of_nonneg_right hsub (le_of_lt heps)
      have hsimp : (1 / epsSq + 2 * mu) * epsSq = 1 + 2 * mu * epsSq := by field_simp [heps.ne']
      linarith
    have hB_nonneg : 0 ≤ waterfillQuadB epsSq beta mu g := by unfold waterfillQuadB; linarith
    have hnum_pos :
        0 < waterfillQuadA mu g * t ^ 2 + waterfillQuadB epsSq beta mu g * t -
          waterfillQuadD epsSq beta mu g := by
      rcases eq_or_lt_of_le hg with rfl | hg_pos
      · unfold waterfillQuadA waterfillQuadB waterfillQuadD; nlinarith
      · have hA_pos : 0 < waterfillQuadA mu g := by unfold waterfillQuadA; positivity
        linarith [mul_pos hA_pos (sq_pos_of_pos ht_pos), mul_nonneg hB_nonneg (le_of_lt ht_pos)]
    have hden_pos : 0 < 2 * (epsSq + t) * (1 + g * t) := by
      have : 0 < epsSq + t := by linarith
      have : 0 < 1 + g * t := by nlinarith
      positivity
    exact div_pos hnum_pos hden_pos
  rw [sub_zero] at hslope_eq
  have hdiff_pos : 0 < waterfillMode epsSq beta mu g c - waterfillMode epsSq beta mu g 0 := by
    have := mul_pos hderiv_pos hc
    rw [hslope_eq, div_mul_cancel₀ _ hc.ne'] at this; exact this
  linarith

/-- **Exact Global Subthreshold Condensation (`0 < beta ≤ 1`)**. -/
theorem waterfillMode_condensation {epsSq beta mu g c : ℝ}
    (heps : 0 < epsSq) (hbeta_le : beta ≤ 1)
    (hmu : 0 < mu) (hg : 0 ≤ g)
    (hsub : beta * g ≤ 1 / epsSq + 2 * mu)
    (hc : 0 < c) :
    waterfillMode epsSq beta mu g 0 < waterfillMode epsSq beta mu g c :=
  waterfillMode_condensation_general heps hmu hg hsub
    (by linarith [mul_nonpos_of_nonneg_of_nonpos hg (by linarith : beta - 1 ≤ 0),
                  (by positivity : 0 ≤ 2 * mu * (1 + g * epsSq))]) hc

/-- **Local Right-Derivative Condensation (Arbitrary `beta > 0`)**. -/
theorem waterfillMode_deriv_zero_pos {epsSq beta mu g : ℝ}
    (hsub : beta * g < 1 / epsSq + 2 * mu) :
    0 < (1 / 2 : ℝ) * (1 / epsSq - beta * g) + mu := by
  linarith

/-- **Sharpness of `beta ≤ 1` for Global Condensation**. -/
theorem waterfillMode_condensation_requires_beta_bound :
    let epsSq : ℝ := 1 / 2
    let beta : ℝ := 200
    let mu : ℝ := 1 / 100
    let g : ℝ := 1 / 100
    beta * g ≤ 1 / epsSq + 2 * mu ∧
      waterfillMode epsSq beta mu g 100 < waterfillMode epsSq beta mu g 0 := by
  dsimp only
  refine ⟨by norm_num, ?_⟩
  unfold waterfillMode
  have hlog0 : Real.log (1 / 2 + 100 : ℝ) ≤ (1 / 2 + 100 : ℝ) - 1 :=
    Real.log_le_sub_one_of_pos (by norm_num)
  have hlog2 : (0.6931471803 : ℝ) < Real.log 2 := Real.log_two_gt_d9
  rw [show (1 + (1 / 100 : ℝ) * 100) = 2 by norm_num,
      show (1 + (1 / 100 : ℝ) * 0) = 1 by norm_num,
      show (1 / 2 + (0 : ℝ)) = 1 / 2 by norm_num,
      Real.log_one, show Real.log (1 / 2 : ℝ) = -Real.log 2 by rw [one_div, Real.log_inv]]
  linarith

/-- Closed-form positive water-filling KKT root `c*` when `beta * g > 1 / epsSq + 2 * mu`. -/
def waterfillActiveRoot (epsSq beta mu g : ℝ) : ℝ :=
  let A := waterfillQuadA mu g
  let B := waterfillQuadB epsSq beta mu g
  let D := waterfillQuadD epsSq beta mu g
  (-B + Real.sqrt (B ^ 2 + 4 * A * D)) / (2 * A)

/-- Companion negative root of the KKT quadratic. -/
def waterfillNegRoot (epsSq beta mu g : ℝ) : ℝ :=
  let A := waterfillQuadA mu g
  let B := waterfillQuadB epsSq beta mu g
  let D := waterfillQuadD epsSq beta mu g
  (-B - Real.sqrt (B ^ 2 + 4 * A * D)) / (2 * A)

lemma waterfill_superthreshold_pos {epsSq beta mu g : ℝ}
    (heps : 0 < epsSq) (hbeta : 0 < beta) (hmu : 0 < mu)
    (hsup : 1 / epsSq + 2 * mu < beta * g) :
    0 < g ∧ 0 < waterfillQuadA mu g ∧ 0 < waterfillQuadD epsSq beta mu g := by
  have hg_pos : 0 < g := (mul_pos_iff_of_pos_left hbeta).mp (lt_trans (by positivity) hsup)
  have hA_pos : 0 < waterfillQuadA mu g := by unfold waterfillQuadA; positivity
  have hD_pos : 0 < waterfillQuadD epsSq beta mu g := by
    unfold waterfillQuadD
    have hmul := mul_lt_mul_of_pos_right hsup heps
    have hsimp : (1 / epsSq + 2 * mu) * epsSq = 1 + 2 * mu * epsSq := by field_simp [heps.ne']
    linarith
  exact ⟨hg_pos, hA_pos, hD_pos⟩

/-- Strict positivity of `waterfillActiveRoot` in the superthreshold regime. -/
theorem waterfillActiveRoot_pos {epsSq beta mu g : ℝ}
    (heps : 0 < epsSq) (hbeta : 0 < beta) (hmu : 0 < mu)
    (hsup : 1 / epsSq + 2 * mu < beta * g) :
    0 < waterfillActiveRoot epsSq beta mu g := by
  obtain ⟨_, hA_pos, hD_pos⟩ := waterfill_superthreshold_pos heps hbeta hmu hsup
  unfold waterfillActiveRoot; dsimp only
  set A := waterfillQuadA mu g; set B := waterfillQuadB epsSq beta mu g; set D := waterfillQuadD epsSq beta mu g
  have hsqrt_gt : |B| < Real.sqrt (B ^ 2 + 4 * A * D) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_lt_sqrt (sq_nonneg B) (by linarith [mul_pos hA_pos hD_pos])
  exact div_pos (by linarith [le_abs_self B]) (by linarith)

/-- Strict negativity of `waterfillNegRoot` in the superthreshold regime. -/
lemma waterfillNegRoot_neg {epsSq beta mu g : ℝ}
    (heps : 0 < epsSq) (hbeta : 0 < beta) (hmu : 0 < mu)
    (hsup : 1 / epsSq + 2 * mu < beta * g) :
    waterfillNegRoot epsSq beta mu g < 0 := by
  obtain ⟨_, hA_pos, hD_pos⟩ := waterfill_superthreshold_pos heps hbeta hmu hsup
  unfold waterfillNegRoot; dsimp only
  set A := waterfillQuadA mu g; set B := waterfillQuadB epsSq beta mu g; set D := waterfillQuadD epsSq beta mu g
  have hsqrt_gt : |B| < Real.sqrt (B ^ 2 + 4 * A * D) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_lt_sqrt (sq_nonneg B) (by linarith [mul_pos hA_pos hD_pos])
  exact div_neg_of_neg_of_pos (by linarith [neg_le_abs B]) (by linarith)

/-- Exact quadratic factorization `A c² + B c - D = A (c - c*) (c - c_-)`. -/
theorem waterfillQuad_factorization {epsSq beta mu g : ℝ}
    (heps : 0 < epsSq) (hbeta : 0 < beta) (hmu : 0 < mu)
    (hsup : 1 / epsSq + 2 * mu < beta * g) (c : ℝ) :
    waterfillQuadA mu g * c ^ 2 + waterfillQuadB epsSq beta mu g * c -
        waterfillQuadD epsSq beta mu g =
      waterfillQuadA mu g *
        (c - waterfillActiveRoot epsSq beta mu g) *
        (c - waterfillNegRoot epsSq beta mu g) := by
  obtain ⟨_, hA_pos, hD_pos⟩ := waterfill_superthreshold_pos heps hbeta hmu hsup
  unfold waterfillActiveRoot waterfillNegRoot; dsimp only
  set A := waterfillQuadA mu g; set B := waterfillQuadB epsSq beta mu g; set D := waterfillQuadD epsSq beta mu g
  set R := Real.sqrt (B ^ 2 + 4 * A * D)
  have hsq : R ^ 2 = B ^ 2 + 4 * A * D :=
    Real.sq_sqrt (by nlinarith [mul_pos hA_pos hD_pos])
  field_simp [hA_pos.ne']; nlinarith [hsq]

/-- Uniqueness & KKT stationarity of `waterfillActiveRoot` on `(0, ∞)`. -/
theorem waterfillActiveRoot_kkt_unique {epsSq beta mu g : ℝ}
    (heps : 0 < epsSq) (hbeta : 0 < beta) (hmu : 0 < mu)
    (hsup : 1 / epsSq + 2 * mu < beta * g) :
    let cStar := waterfillActiveRoot epsSq beta mu g
    0 < cStar ∧
    1 / (epsSq + cStar) + 2 * mu = beta * g / (1 + g * cStar) ∧
    HasDerivAt (waterfillMode epsSq beta mu g) 0 cStar ∧
    (∀ c > 0, (1 / (epsSq + c) + 2 * mu = beta * g / (1 + g * c)) ↔ c = cStar) := by
  obtain ⟨hg_pos, hA_pos, _⟩ := waterfill_superthreshold_pos heps hbeta hmu hsup
  set cStar := waterfillActiveRoot epsSq beta mu g
  have hcStar_pos : 0 < cStar := waterfillActiveRoot_pos heps hbeta hmu hsup
  have hcNeg_neg : waterfillNegRoot epsSq beta mu g < 0 := waterfillNegRoot_neg heps hbeta hmu hsup
  have hkkt_iff : ∀ c > 0, (1 / (epsSq + c) + 2 * mu = beta * g / (1 + g * c)) ↔ c = cStar := by
    intro c hc_pos
    have hden_pos : 0 < 2 * (epsSq + c) * (1 + g * c) := by
      have : 0 < epsSq + c := by linarith
      have : 0 < 1 + g * c := by nlinarith
      positivity
    have hderiv_eq := waterfillModeDeriv_eq_quad (beta := beta) (mu := mu)
      heps (le_of_lt hg_pos) (le_of_lt hc_pos)
    rw [waterfillQuad_factorization heps hbeta hmu hsup c] at hderiv_eq
    constructor
    · intro hkkt
      have hzero : (1 / 2 : ℝ) * (1 / (epsSq + c) - beta * g / (1 + g * c)) + mu = 0 := by linarith
      rw [hderiv_eq, div_eq_zero_iff] at hzero
      rcases hzero with hnum | hden
      · have hc_minus_neg_pos : 0 < c - waterfillNegRoot epsSq beta mu g := by linarith
        have h1 : waterfillQuadA mu g * (c - cStar) = 0 :=
          (mul_eq_zero.mp hnum).resolve_right hc_minus_neg_pos.ne'
        linarith [(mul_eq_zero.mp h1).resolve_left hA_pos.ne']
      · exact absurd hden hden_pos.ne'
    · rintro rfl
      have hzero : (1 / 2 : ℝ) * (1 / (epsSq + cStar) - beta * g / (1 + g * cStar)) + mu = 0 := by
        rw [hderiv_eq]; simp [cStar]
      linarith
  have hkkt_cStar : 1 / (epsSq + cStar) + 2 * mu = beta * g / (1 + g * cStar) :=
    (hkkt_iff cStar hcStar_pos).mpr rfl
  exact ⟨hcStar_pos, hkkt_cStar,
    (hasDerivAt_waterfillMode (beta := beta) (mu := mu) heps (le_of_lt hg_pos) (le_of_lt hcStar_pos)).congr_deriv (by linarith),
    hkkt_iff⟩

/-- **Strict Global Optimality of Active Water-Filling Root `c*` on `[0, ∞)`**. -/
theorem waterfillActiveRoot_strict_global_min {epsSq beta mu g c : ℝ}
    (heps : 0 < epsSq) (hbeta : 0 < beta) (hmu : 0 < mu)
    (hsup : 1 / epsSq + 2 * mu < beta * g)
    (hc : 0 ≤ c) (hne : c ≠ waterfillActiveRoot epsSq beta mu g) :
    waterfillMode epsSq beta mu g (waterfillActiveRoot epsSq beta mu g) <
      waterfillMode epsSq beta mu g c := by
  obtain ⟨hg_pos, hA_pos, _⟩ := waterfill_superthreshold_pos heps hbeta hmu hsup
  set cStar := waterfillActiveRoot epsSq beta mu g
  have hcStar_pos : 0 < cStar := waterfillActiveRoot_pos heps hbeta hmu hsup
  have hcNeg_neg : waterfillNegRoot epsSq beta mu g < 0 := waterfillNegRoot_neg heps hbeta hmu hsup
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · obtain ⟨t, ht, hslope⟩ := exists_hasDerivAt_eq_slope
      (waterfillMode epsSq beta mu g) (waterfillModeDeriv epsSq beta mu g) hlt
      (continuousOn_waterfillMode heps (le_of_lt hg_pos) hc)
      (fun x hx => hasDerivAt_waterfillMode heps (le_of_lt hg_pos) (le_trans hc (le_of_lt hx.1)))
    have ht_nonneg : 0 ≤ t := le_trans hc (le_of_lt ht.1)
    have hderiv_neg : waterfillModeDeriv epsSq beta mu g t < 0 := by
      unfold waterfillModeDeriv
      rw [waterfillModeDeriv_eq_quad heps (le_of_lt hg_pos) ht_nonneg,
          waterfillQuad_factorization heps hbeta hmu hsup t]
      have hnum_neg :
          waterfillQuadA mu g * (t - cStar) * (t - waterfillNegRoot epsSq beta mu g) < 0 :=
        mul_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hA_pos (sub_neg.mpr ht.2)) (by linarith)
      have hden_pos : 0 < 2 * (epsSq + t) * (1 + g * t) := by
        have : 0 < epsSq + t := by linarith
        have : 0 < 1 + g * t := by nlinarith
        positivity
      exact div_neg_of_neg_of_pos hnum_neg hden_pos
    have hspan_pos : 0 < cStar - c := sub_pos.mpr hlt
    have := mul_neg_of_neg_of_pos hderiv_neg hspan_pos
    rw [hslope, div_mul_cancel₀ _ hspan_pos.ne'] at this; linarith
  · obtain ⟨t, ht, hslope⟩ := exists_hasDerivAt_eq_slope
      (waterfillMode epsSq beta mu g) (waterfillModeDeriv epsSq beta mu g) hgt
      (continuousOn_waterfillMode heps (le_of_lt hg_pos) (le_of_lt hcStar_pos))
      (fun x hx => hasDerivAt_waterfillMode heps (le_of_lt hg_pos)
        (le_trans (le_of_lt hcStar_pos) (le_of_lt hx.1)))
    have ht_nonneg : 0 ≤ t := le_trans (le_of_lt hcStar_pos) (le_of_lt ht.1)
    have hderiv_pos : 0 < waterfillModeDeriv epsSq beta mu g t := by
      unfold waterfillModeDeriv
      rw [waterfillModeDeriv_eq_quad heps (le_of_lt hg_pos) ht_nonneg,
          waterfillQuad_factorization heps hbeta hmu hsup t]
      have hnum_pos :
          0 < waterfillQuadA mu g * (t - cStar) * (t - waterfillNegRoot epsSq beta mu g) :=
        mul_pos (mul_pos hA_pos (sub_pos.mpr ht.1)) (by linarith)
      have hden_pos : 0 < 2 * (epsSq + t) * (1 + g * t) := by
        have : 0 < epsSq + t := by linarith
        have : 0 < 1 + g * t := by nlinarith
        positivity
      exact div_pos hnum_pos hden_pos
    have hspan_pos : 0 < c - cStar := sub_pos.mpr hgt
    have := mul_pos hderiv_pos hspan_pos
    rw [hslope, div_mul_cancel₀ _ hspan_pos.ne'] at this; linarith

/-! ## 3. Crooks Constant-Thermodynamic-Speed Defect -/

/-- Crooks finite-depth constant-speed defect: `L * (∑ l, d l) - (∑ l, √(d l))²`. -/
def crooksDefect {L : ℕ} (d : Fin L → ℝ) : ℝ :=
  (L : ℝ) * (∑ l : Fin L, d l) - (∑ l : Fin L, Real.sqrt (d l)) ^ 2

/-- Lagrange–Cauchy pairwise square identity. -/
lemma lagrange_pairwise_sq_identity {L : ℕ} (r : Fin L → ℝ) :
    (L : ℝ) * (∑ l : Fin L, (r l) ^ 2) - (∑ l : Fin L, r l) ^ 2 =
      (1 / 2 : ℝ) * ∑ l₁ : Fin L, ∑ l₂ : Fin L, (r l₁ - r l₂) ^ 2 := by
  have hexpand :
      (∑ l₁ : Fin L, ∑ l₂ : Fin L, (r l₁ - r l₂) ^ 2) =
        2 * ((L : ℝ) * (∑ l : Fin L, (r l) ^ 2) - (∑ l : Fin L, r l) ^ 2) := by
    have hsub : ∀ l₁ l₂ : Fin L,
        (r l₁ - r l₂) ^ 2 = (r l₁) ^ 2 + (r l₂) ^ 2 - 2 * (r l₁ * r l₂) := fun _ _ => by ring
    simp_rw [hsub, Finset.sum_sub_distrib, Finset.sum_add_distrib]
    have hs1 : (∑ l₁ : Fin L, ∑ _l₂ : Fin L, (r l₁) ^ 2) = (L : ℝ) * ∑ l : Fin L, (r l) ^ 2 := by
      simp [Finset.sum_const, nsmul_eq_mul, Finset.mul_sum]
    have hs2 : (∑ _l₁ : Fin L, ∑ l₂ : Fin L, (r l₂) ^ 2) = (L : ℝ) * ∑ l : Fin L, (r l) ^ 2 := by
      simp [Finset.sum_const, nsmul_eq_mul]
    have hs3 : (∑ l₁ : Fin L, ∑ l₂ : Fin L, 2 * (r l₁ * r l₂)) = 2 * (∑ l : Fin L, r l) ^ 2 := by
      rw [sq, Finset.sum_mul]; simp_rw [Finset.mul_sum]
    rw [hs1, hs2, hs3]; ring
  linarith

/-- Crooks constant-speed defect pairwise identity. -/
theorem crooksDefect_eq_half_sum_sq {L : ℕ} {d : Fin L → ℝ} (hd : ∀ l, 0 ≤ d l) :
    (L : ℝ) * (∑ l : Fin L, d l) - (∑ l : Fin L, Real.sqrt (d l)) ^ 2 =
      (1 / 2 : ℝ) * ∑ l₁ : Fin L, ∑ l₂ : Fin L, (Real.sqrt (d l₁) - Real.sqrt (d l₂)) ^ 2 := by
  rw [show (∑ l : Fin L, d l) = ∑ l : Fin L, (Real.sqrt (d l)) ^ 2 from
    Finset.sum_congr rfl fun l _ => (Real.sq_sqrt (hd l)).symm]
  exact lagrange_pairwise_sq_identity (fun l => Real.sqrt (d l))

/-- Non-negativity of Crooks defect (`crooksDefect ≥ 0`). -/
theorem crooksDefect_nonneg {L : ℕ} {d : Fin L → ℝ} (hd : ∀ l, 0 ≤ d l) :
    0 ≤ (L : ℝ) * (∑ l : Fin L, d l) - (∑ l : Fin L, Real.sqrt (d l)) ^ 2 := by
  rw [crooksDefect_eq_half_sum_sq hd]
  exact mul_nonneg (by norm_num) (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)

/-- Crooks constant-speed optimality (`crooksDefect = 0 ↔ ∀ l₁ l₂, d l₁ = d l₂`). -/
theorem crooksDefect_eq_zero_iff {L : ℕ} {d : Fin L → ℝ} (hd : ∀ l, 0 ≤ d l) :
    (L : ℝ) * (∑ l : Fin L, d l) - (∑ l : Fin L, Real.sqrt (d l)) ^ 2 = 0 ↔
      ∀ l₁ l₂ : Fin L, d l₁ = d l₂ := by
  rw [crooksDefect_eq_half_sum_sq hd]
  constructor
  · intro hzero l₁ l₂
    have hsum0 : (∑ i : Fin L, ∑ j : Fin L, (Real.sqrt (d i) - Real.sqrt (d j)) ^ 2) = 0 := by linarith
    have hi := (Finset.sum_eq_zero_iff_of_nonneg fun _ _ =>
      Finset.sum_nonneg fun _ _ => sq_nonneg _).mp hsum0 l₁ (Finset.mem_univ l₁)
    have hij := (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).mp hi l₂ (Finset.mem_univ l₂)
    have hsqrt_eq : Real.sqrt (d l₁) = Real.sqrt (d l₂) := sub_eq_zero.mp (sq_eq_zero_iff.mp hij)
    calc
      d l₁ = (Real.sqrt (d l₁)) ^ 2 := (Real.sq_sqrt (hd l₁)).symm
      _ = (Real.sqrt (d l₂)) ^ 2 := by rw [hsqrt_eq]
      _ = d l₂ := Real.sq_sqrt (hd l₂)
  · intro hall
    have hterm : ∀ l₁ l₂ : Fin L, (Real.sqrt (d l₁) - Real.sqrt (d l₂)) ^ 2 = 0 :=
      fun l₁ l₂ => by rw [hall l₁ l₂, sub_self, sq, mul_zero]
    simp [hterm]

/-! ## 4. Gauge-Muon, `SOAP → Muon` Collapse, `PI-Momentum`, `Sp(q)` Closure, & Grokking -/

/-- **Spectral Preconditioning Eliminates `κ²` Depth-Untangling Slowdown (`Muon` vs. Unpreconditioned `GD`)**: -/
theorem spectral_preconditioning_eliminates_kappa_untangling_slowdown
    (σ_min σ_max η_m : ℝ)
    (hmin : 0 < σ_min) (hlt : σ_min < σ_max)
    (hη1 : η_m < 1) :
    let κ := σ_max / σ_min
    let η_gd := 1 / σ_max ^ 2
    1 < κ ∧
    1 - η_gd * σ_min ^ 2 = 1 - 1 / κ ^ 2 ∧
    (1 / κ ^ 2 < η_m → (1 - η_m) < (1 - η_gd * σ_min ^ 2)) ∧
    (∀ m : ℕ, 1 ≤ m → 1 / κ ^ 2 < η_m → (1 - η_m) ^ m < (1 - η_gd * σ_min ^ 2) ^ m) := by
  intro κ η_gd
  have hmax : 0 < σ_max := lt_trans hmin hlt
  have hrate : 1 - η_gd * σ_min ^ 2 = 1 - 1 / κ ^ 2 := by
    simp only [η_gd, κ]; field_simp [ne_of_gt hmin, ne_of_gt hmax]
  refine ⟨(one_lt_div hmin).mpr hlt, hrate, fun _ => by rw [hrate]; linarith, ?_⟩
  intro m hm _
  exact pow_lt_pow_left₀ (by rw [hrate]; linarith) (by linarith) (by omega)

/-- Half-space `PI-Momentum` projection stripping opposing momentum `⟨m, v_ref⟩ < 0`. -/
def piHalfSpaceProject {d : ℕ} (m v_ref : Fin d → ℝ) : Fin d → ℝ :=
  if dotProduct m v_ref < 0 then
    m - (dotProduct m v_ref / normSq v_ref) • v_ref
  else
    m

/-- **Standard Momentum Overshoot Ascent vs. `PI-Momentum` Strict Descent**: -/
theorem standard_momentum_overshoot_ascent_vs_pi_momentum_strict_descent {d : ℕ}
    (m m_bad g : Fin d → ℝ) (β : ℝ)
    (hg : g ≠ 0) (hβ0 : 0 < β) (hβ1 : β < 1)
    (hbad : dotProduct m_bad g < -(((1 - β) / β) * normSq g))
    (hcoh : 0 ≤ dotProduct m g) :
    let u_bad := β • m_bad + (1 - β) • g
    let u_pi_any := fun m_in => β • piHalfSpaceProject m_in g + (1 - β) • g
    dotProduct u_bad g < 0 ∧
    (∀ m_in : Fin d → ℝ, (1 - β) * normSq g ≤ dotProduct (u_pi_any m_in) g) ∧
    (∀ m_in : Fin d → ℝ, 0 < dotProduct (u_pi_any m_in) g) ∧
    u_pi_any m = β • m + (1 - β) • g := by
  intro u_bad u_pi_any
  have hg_pos : 0 < normSq g :=
    lt_of_le_of_ne (normSq_nonneg g) (Ne.symm ((normSq_eq_zero_iff g).not.mpr hg))
  have hg_ne : normSq g ≠ 0 := ne_of_gt hg_pos
  have hubad : dotProduct u_bad g < 0 := by
    dsimp only [u_bad]
    rw [add_dotProduct, smul_dotProduct, smul_dotProduct, ← normSq_eq_dotProduct,
      smul_eq_mul, smul_eq_mul]
    have h1 := mul_lt_mul_of_pos_left hbad hβ0
    have hrhs : β * (-((1 - β) / β * normSq g)) = -(1 - β) * normSq g := by
      field_simp [ne_of_gt hβ0]
    linarith
  have hpi_lb : ∀ m_in : Fin d → ℝ, (1 - β) * normSq g ≤ dotProduct (u_pi_any m_in) g := by
    intro m_in; dsimp only [u_pi_any, piHalfSpaceProject]
    split_ifs with hneg
    · rw [add_dotProduct, smul_dotProduct, sub_dotProduct, smul_dotProduct, smul_dotProduct,
        ← normSq_eq_dotProduct, smul_eq_mul, smul_eq_mul, smul_eq_mul, div_mul_cancel₀ _ hg_ne]
      linarith
    · push Not at hneg
      rw [add_dotProduct, smul_dotProduct, smul_dotProduct, ← normSq_eq_dotProduct,
        smul_eq_mul, smul_eq_mul]
      linarith [mul_nonneg (le_of_lt hβ0) hneg]
  exact ⟨hubad, hpi_lb, fun m_in => lt_of_lt_of_le (mul_pos (by linarith) hg_pos) (hpi_lb m_in),
    by
      dsimp only [u_pi_any, piHalfSpaceProject]
      rw [ite_eq_right_iff.mpr fun h => absurd h (not_lt.mpr hcoh)]⟩

/-- **Parameter–Activation Gauge Duality & `Muon` Polar Rotational Isotropy**: -/
theorem parameter_activation_gauge_duality_and_muon_isometry {d : ℕ}
    (W_in W_out R U : Matrix (Fin d) (Fin d) ℝ)
    (hR_left : Rᵀ * R = 1) (hR_right : R * Rᵀ = 1) (hU : Uᵀ * U = 1) :
    (∀ x : Fin d → ℝ, (W_out * Rᵀ) *ᵥ (R *ᵥ (W_in *ᵥ x)) = W_out *ᵥ (W_in *ᵥ x)) ∧
    ((R * U * Rᵀ)ᵀ * (R * U * Rᵀ) = 1) := by
  refine ⟨fun x => by rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, hR_left, Matrix.mul_one], ?_⟩
  calc
    (R * U * Rᵀ)ᵀ * (R * U * Rᵀ)
        = R * (Uᵀ * ((Rᵀ * R) * (U * Rᵀ))) := by
            simp [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
    _ = R * ((Uᵀ * U) * Rᵀ) := by rw [hR_left, Matrix.one_mul, Matrix.mul_assoc]
    _ = R * Rᵀ := by rw [hU, Matrix.one_mul]
    _ = 1 := hR_right

/-- **Universal Optimizer `GL(n)` Natural Invariance & Two-Sided `SOAP`/Shampoo Collapse to `Muon`**:
1. Right-preconditioning `G * R_cov⁻¹` is `GL(n)`-invariant under `x ↦ A x` (`((G Aᵀ) (A R_cov Aᵀ)⁻¹) (A x) = (G R_cov⁻¹) x`).
2. When `RMSNorm + Liouville` isotropy whitens activation/costate Kronecker factors, two-sided
   Shampoo/`SOAP` inverse-fourth-root preconditioning `(G Gᵀ)^{-1/4} G (Gᵀ G)^{-1/4}` on any rank-`r`
   SVD `G = U * diag(σ) * Vᵀ` (`Uᵀ * U = 1`, `Vᵀ * V = 1`, `σ_i > 0`) cancels `σ_i` identically to
   yield the exact Stiefel polar factor `U * Vᵀ` (`Muon`). -/
theorem universal_optimizer_gl_natural_invariance_and_architecture_collapse_to_muon {m n r : ℕ}
    (G : Matrix (Fin m) (Fin n) ℝ)
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
    (σ : Fin r → ℝ) (hσ : ∀ i : Fin r, 0 < σ i)
    (hUtU : Uᵀ * U = 1) (hVtV : Vᵀ * V = 1)
    (A R_cov : Matrix (Fin n) (Fin n) ℝ)
    (hA : IsUnit A.det) (hR : IsUnit R_cov.det) (x : Fin n → ℝ) :
    let B := A⁻¹
    let C := R_cov⁻¹
    let R_cov_prime := A * R_cov * Aᵀ
    let R_cov_prime_inv := Bᵀ * C * B
    let invSqrtσ : Fin r → ℝ := fun i => 1 / Real.sqrt (σ i)
    let G_svd : Matrix (Fin m) (Fin n) ℝ := U * Matrix.diagonal σ * Vᵀ
    let L_inv4 : Matrix (Fin m) (Fin m) ℝ := U * Matrix.diagonal invSqrtσ * Uᵀ
    let R_inv4 : Matrix (Fin n) (Fin n) ℝ := V * Matrix.diagonal invSqrtσ * Vᵀ
    (R_cov_prime * R_cov_prime_inv = 1) ∧
    (((G * Aᵀ) * R_cov_prime_inv) *ᵥ (A *ᵥ x) = (G * C) *ᵥ x) ∧
    (L_inv4 * G_svd * R_inv4 = U * Vᵀ ∧ (V * Vᵀ = 1 → (U * Vᵀ)ᵀ * (U * Vᵀ) = 1)) := by
  dsimp only
  set B := A⁻¹; set C := R_cov⁻¹
  have hAB : A * B = 1 := Matrix.mul_nonsing_inv A hA
  have hBA : B * A = 1 := Matrix.nonsing_inv_mul A hA
  have hRC : R_cov * C = 1 := Matrix.mul_nonsing_inv R_cov hR
  have hAtBt : Aᵀ * Bᵀ = 1 := by simpa [Matrix.transpose_mul] using congr_arg Matrix.transpose hBA
  set invSqrtσ : Fin r → ℝ := fun i => 1 / Real.sqrt (σ i)
  have hdiag_cancel :
      Matrix.diagonal invSqrtσ * Matrix.diagonal σ * Matrix.diagonal invSqrtσ =
        (1 : Matrix (Fin r) (Fin r) ℝ) := by
    rw [Matrix.diagonal_mul_diagonal, Matrix.diagonal_mul_diagonal]
    ext i j
    by_cases hij : i = j
    · subst hij
      simp only [Matrix.diagonal_apply_eq, Matrix.one_apply_eq, invSqrtσ]
      have hs_pos : 0 < Real.sqrt (σ i) := Real.sqrt_pos.mpr (hσ i)
      have hsq : Real.sqrt (σ i) * Real.sqrt (σ i) = σ i := Real.mul_self_sqrt (le_of_lt (hσ i))
      field_simp [ne_of_gt hs_pos]
      linarith
    · simp [hij]
  have hsoap_muon :
      (U * Matrix.diagonal invSqrtσ * Uᵀ) * (U * Matrix.diagonal σ * Vᵀ) *
          (V * Matrix.diagonal invSqrtσ * Vᵀ) = U * Vᵀ := by
    have h1 :
        (U * Matrix.diagonal invSqrtσ * Uᵀ) * (U * Matrix.diagonal σ * Vᵀ) =
          U * (Matrix.diagonal invSqrtσ * Matrix.diagonal σ) * Vᵀ := by
      calc (U * Matrix.diagonal invSqrtσ * Uᵀ) * (U * Matrix.diagonal σ * Vᵀ)
          = U * Matrix.diagonal invSqrtσ * (Uᵀ * U) * Matrix.diagonal σ * Vᵀ := by
              simp [Matrix.mul_assoc]
        _ = U * (Matrix.diagonal invSqrtσ * Matrix.diagonal σ) * Vᵀ := by
              rw [hUtU, Matrix.mul_one]; simp [Matrix.mul_assoc]
    rw [h1]
    calc (U * (Matrix.diagonal invSqrtσ * Matrix.diagonal σ) * Vᵀ) *
            (V * Matrix.diagonal invSqrtσ * Vᵀ)
        = U * (Matrix.diagonal invSqrtσ * Matrix.diagonal σ) * (Vᵀ * V) *
            Matrix.diagonal invSqrtσ * Vᵀ := by simp [Matrix.mul_assoc]
      _ = U * (Matrix.diagonal invSqrtσ * Matrix.diagonal σ * Matrix.diagonal invSqrtσ) * Vᵀ := by
            rw [hVtV, Matrix.mul_one]; simp [Matrix.mul_assoc]
      _ = U * Vᵀ := by rw [hdiag_cancel, Matrix.mul_one]
  refine ⟨?_, ?_, ⟨hsoap_muon, fun hVVt => ?_⟩⟩
  · calc
      (A * R_cov * Aᵀ) * (Bᵀ * C * B) = A * R_cov * (Aᵀ * Bᵀ) * C * B := by simp [Matrix.mul_assoc]
      _ = A * (R_cov * C) * B := by rw [hAtBt, Matrix.mul_one]; simp [Matrix.mul_assoc]
      _ = A * B := by rw [hRC, Matrix.mul_one]
      _ = 1 := hAB
  · rw [Matrix.mulVec_mulVec]
    rw [show ((G * Aᵀ) * (Bᵀ * C * B)) * A = G * C by
      calc
        ((G * Aᵀ) * (Bᵀ * C * B)) * A = G * (Aᵀ * Bᵀ) * C * (B * A) := by simp [Matrix.mul_assoc]
        _ = G * C := by rw [hAtBt, hBA, Matrix.mul_one, Matrix.mul_one]]
  · calc (U * Vᵀ)ᵀ * (U * Vᵀ) = V * (Uᵀ * U) * Vᵀ := by
          simp [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
      _ = V * Vᵀ := by rw [hUtU, Matrix.mul_one]
      _ = 1 := hVVt

/-- **`RMSNorm` Alone Permits Anisotropy (`SOAP ≠ Muon`), While `RMSNorm + Liouville` Forces Isotropy**:
An anisotropic vector `z_aniso = ![7/5, 1/5]` is an exact fixed point of `rmsNorm 0 1` on `S¹(√2)`
(`(7/5)² + (1/5)² = 50/25 = 2`) with unequal coordinate squares `(z_aniso 0)² = 49/25 ≠ 1/25 = (z_aniso 1)²`,
whereas adding the Liouville log-volume barrier uniquely forces `v j = 1` for every `j : Fin d`. -/
theorem rmsnorm_alone_permits_anisotropy_while_rmsnorm_plus_liouville_forces_identity {d : ℕ}
    (v : Fin d → ℝ) (hv : ∀ j : Fin d, 0 < v j) :
    let z_aniso : Fin 2 → ℝ := ![7 / 5, 1 / 5]
    (normSq z_aniso = 2 ∧
      rmsNorm 0 (fun _ => 1) z_aniso = z_aniso ∧
      (z_aniso 0) ^ 2 ≠ (z_aniso 1) ^ 2) ∧
    ((∑ j : Fin d, (v j - 1 - Real.log (v j)) / 2 = 0) ↔ (∀ j : Fin d, v j = 1)) := by
  dsimp only
  have hz_norm : normSq (![7 / 5, 1 / 5] : Fin 2 → ℝ) = 2 := by
    unfold normSq; simp [Fin.sum_univ_two]; norm_num
  have hz_rms :
      rmsNorm 0 (fun _ => 1) (![7 / 5, 1 / 5] : Fin 2 → ℝ) = (![7 / 5, 1 / 5] : Fin 2 → ℝ) := by
    ext i
    unfold rmsNorm
    have hrad :
        ((∑ j : Fin 2, ((![7 / 5, 1 / 5] : Fin 2 → ℝ) j) ^ 2) / ((2 : ℕ) : ℝ) + 0) = 1 := by
      simp [Fin.sum_univ_two]; norm_num
    rw [hrad, Real.sqrt_one, div_one, one_mul]
  have hz_ne :
      ((![7 / 5, 1 / 5] : Fin 2 → ℝ) 0) ^ 2 ≠ ((![7 / 5, 1 / 5] : Fin 2 → ℝ) 1) ^ 2 := by
    simp; norm_num
  refine ⟨⟨hz_norm, hz_rms, hz_ne⟩, ?_⟩
  constructor
  · intro h0 j
    have hnn : ∀ m : Fin d, 0 ≤ (v m - 1 - Real.log (v m)) / 2 :=
      fun m => (liouville_log_volume_prevents_collapse_and_selects_isotropy (v m) (hv m)).1
    have hj0 := (Finset.sum_eq_zero_iff_of_nonneg (fun m _ => hnn m)).mp h0 j (Finset.mem_univ j)
    exact (liouville_log_volume_prevents_collapse_and_selects_isotropy (v j) (hv j)).2.1.mp hj0
  · intro hall; refine Finset.sum_eq_zero fun j _ => ?_; rw [hall j]; simp

/-- **`4×4` Quaternion Real Block Closure Under Transpose & Odd Polar Polynomials**: -/
theorem quaternion_real_block_embedding_closed_under_transpose_and_polar_polynomial
    (a₀ a₁ a₂ a₃ b₀ b₁ b₂ b₃ : ℝ) :
    let c₀ := a₀ * b₀ - a₁ * b₁ - a₂ * b₂ - a₃ * b₃
    let c₁ := a₀ * b₁ + a₁ * b₀ + a₂ * b₃ - a₃ * b₂
    let c₂ := a₀ * b₂ - a₁ * b₃ + a₂ * b₀ + a₃ * b₁
    let c₃ := a₀ * b₃ + a₁ * b₂ - a₂ * b₁ + a₃ * b₀
    ((quatRealBlock4 a₀ a₁ a₂ a₃)ᵀ = quatRealBlock4 a₀ (-a₁) (-a₂) (-a₃)) ∧
    (quatRealBlock4 a₀ a₁ a₂ a₃ * quatRealBlock4 b₀ b₁ b₂ b₃ = quatRealBlock4 c₀ c₁ c₂ c₃) := by
  dsimp only
  refine ⟨?_, ?_⟩
  · ext i j; fin_cases i <;> fin_cases j <;> simp [quatRealBlock4]
  · ext i j; fin_cases i <;> fin_cases j <;>
      simp [quatRealBlock4, Matrix.mul_apply, Fin.sum_univ_four] <;> ring

/-- **Grokking as Weight-Decay Selection Over the Training-Nullspace Gauge Fiber**:
Given an equivariant circuit `W_sym : Matrix (Fin m) (Fin d) ℝ` and an orthogonal training-nullspace
memorization component `Δ_null` (`∀ i, Δ_null *ᵥ X_train i = 0`, `frobInner W_sym Δ_null = 0`) that
corrupts held-out test predictions (`Δ_null *ᵥ x_test ≠ 0`), `W_mem = W_sym + Δ_null` matches `W_sym`
identically on every training input yet disagrees on `x_test`, while any positive weight decay
`lam_wd > 0` strictly favors `W_sym` by `(lam_wd / 2) * frobNormSq Δ_null > 0`. -/
theorem grokking_weight_decay_selects_equivariant_circuit_over_memorization {m d N : ℕ}
    (W_sym Δ_null : Matrix (Fin m) (Fin d) ℝ)
    (X_train : Fin N → Fin d → ℝ) (x_test : Fin d → ℝ)
    (lam_wd : ℝ)
    (hNull_train : ∀ i : Fin N, Δ_null *ᵥ X_train i = 0)
    (hOrth : frobInner W_sym Δ_null = 0)
    (hTest : Δ_null *ᵥ x_test ≠ 0)
    (hlam : 0 < lam_wd) :
    let W_mem : Matrix (Fin m) (Fin d) ℝ := W_sym + Δ_null
    ((∀ i : Fin N, W_mem *ᵥ X_train i = W_sym *ᵥ X_train i) ∧
      W_mem *ᵥ x_test ≠ W_sym *ᵥ x_test) ∧
    (frobNormSq W_mem = frobNormSq W_sym + frobNormSq Δ_null) ∧
    ((lam_wd / 2) * frobNormSq W_sym < (lam_wd / 2) * frobNormSq W_mem ∧
      (lam_wd / 2) * frobNormSq W_mem - (lam_wd / 2) * frobNormSq W_sym =
        (lam_wd / 2) * frobNormSq Δ_null) := by
  dsimp only
  have hΔ_ne : Δ_null ≠ 0 := fun h0 => hTest (by rw [h0, Matrix.zero_mulVec])
  have hΔ_pos : 0 < frobNormSq Δ_null :=
    lt_of_le_of_ne (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
      (Ne.symm ((frobNormSq_eq_zero_iff Δ_null).not.mpr hΔ_ne))
  have hpyth : frobNormSq (W_sym + Δ_null) = frobNormSq W_sym + frobNormSq Δ_null := by
    have hexp :
        frobNormSq (W_sym + Δ_null) =
          frobNormSq W_sym + 2 * frobInner W_sym Δ_null + frobNormSq Δ_null := by
      unfold frobNormSq frobInner
      simp only [Matrix.add_apply, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    rw [hexp, hOrth]; ring
  refine ⟨⟨?_, ?_⟩, hpyth, ⟨?_, ?_⟩⟩
  · intro i
    rw [Matrix.add_mulVec, hNull_train i, add_zero]
  · intro heq
    rw [Matrix.add_mulVec] at heq
    apply hTest
    ext r; have hr := congr_fun heq r
    simp only [Pi.add_apply, Pi.zero_apply] at hr ⊢; linarith
  · rw [hpyth]
    nlinarith [mul_pos (by linarith : 0 < lam_wd / 2) hΔ_pos]
  · rw [hpyth]; ring

end

end Conserver
