import Conserver.Part1Foundations.Ch03A_GaugeAbsorptionAndBlockSymmetries
import Conserver.Part1Foundations.Ch04B_CovariantActionAndSymplecticGeometry

/-!
# Fast-Clock Costates, Conserved Depth Charges, & Slow-Clock Least Action

**Monograph Alignment**: Chapter 4 (*Backpropagation, Least Action, and Five Conserved Depth Quantities*,
`ch04_least_action_and_noether.tex`, §4.1–§4.5)
**Python Counterpart**: `conserver/conservation_diagnostics.py` (`fast_clock_action_and_costate`,
`compute_depth_conserved_charges`, `training_least_action_step_and_gap`)

## Overview
This module establishes the variational conservation structure across inference and training:
1. **Gauge-Fiber Gradient Orthogonality & Weight-Decay Synaptic Balancedness**: Continuous gauge
   invariance forces `⟨∇L, v_gauge⟩ = 0`, so weight decay selects the minimum-norm balanced point
   `W_V W_Vᵀ = W_Oᵀ W_O` (`AttentionHead`) and `s*_j = √(v_j / u_j)` (`SwiGLU`).
2. **Linearized Fast-Clock Costate Stationarity**: Stationarizing the linearized constrained action
   `S_fast(h, p)` yields (`↔`) both the forward pass (`∂S/∂p = 0`) and backpropagation (`∂S/∂h = 0`),
   identifying backpropagated gradients `p_l` as discrete Legendre costates.
3. **Depth Conservation Law & Five Symmetry Charges**:
   - `SO(d)` Feature–Gradient Angular Momentum Bivector `L_l = h_l ∧ p_l` & Synaptic Balancedness,
   - `ℝ_{>0}` Scale Invariance of `rmsSphereProject` (`⟨p_l, h_l⟩ = 0`, motivating `PI-Split`),
   - `ℝ_{log Z}` Zero-Sum Softmax Score Current & Partition Sink Normalization,
   - `SO(2)` Rotary Spectral Helicity `⟨p, J h⟩` through `ComplexBandLinear`,
   - Autonomous Linear Flow Pairing `⟨p, v(h)⟩` & Column-Stochastic Stream Sum Conservation.
4. **Slow-Clock Riemannian Training Least Action**: Riemannian completion of squares proving
   `-G_Θ⁻¹ g` uniquely minimizes slow-clock training action and aligns collinearly with `-g` whenever
   the pullback metric is isotropic `Jᵀ J = c² I`.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Gauge-Fiber Gradient Orthogonality & Synaptic Weight-Decay Balancedness -/

/-- **Gauge-Generator Gradient Orthogonality**:
If `L : E → ℝ` has Fréchet derivative `f'` at `θ` and `L (γ s) = L θ` along a differentiable gauge
curve `γ` with `γ 0 = θ` and velocity `v`, then `f' v = 0`. -/
theorem gauge_generator_orthogonality {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {L : E → ℝ} {θ v : E} {f' : E →L[ℝ] ℝ} {γ : ℝ → E}
    (hL : HasFDerivAt L f' θ)
    (hγ : HasDerivAt γ v 0)
    (hγ0 : γ 0 = θ)
    (hinv : ∀ s : ℝ, L (γ s) = L θ) :
    f' v = 0 := by
  have hL' : HasFDerivAt L f' (γ 0) := hγ0.symm ▸ hL
  have hcomp : HasDerivAt (L ∘ γ) (f' v) 0 := hL'.comp_hasDerivAt 0 hγ
  have hconst_eq : L ∘ γ = fun _ : ℝ => L θ := funext hinv
  have hconst : HasDerivAt (L ∘ γ) 0 0 := hconst_eq ▸ hasDerivAt_const (0 : ℝ) (L θ)
  exact hcomp.unique hconst

/-- Inner-product formulation of gauge gradient orthogonality. -/
theorem gauge_gradient_inner_eq_zero {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [CompleteSpace E]
    {L : E → ℝ} {θ grad v : E} {γ : ℝ → E}
    (hL : HasGradientAt L grad θ)
    (hγ : HasDerivAt γ v 0)
    (hγ0 : γ 0 = θ)
    (hinv : ∀ s : ℝ, L (γ s) = L θ) :
    inner ℝ grad v = 0 := by
  have hf := gauge_generator_orthogonality hL.hasFDerivAt hγ hγ0 hinv
  simpa [InnerProductSpace.toDual_apply_apply] using hf

/-- Exact first variation of `‖R(s) W_V‖_F² + ‖W_O R_inv(s)‖_F²` along a `GL(dv)` gauge curve. -/
theorem frobNormSq_vo_gauge_hasDerivAt {d dv : ℕ}
    (W_V : Matrix (Fin dv) (Fin d) ℝ)
    (W_O : Matrix (Fin d) (Fin dv) ℝ)
    {R R_inv : ℝ → Matrix (Fin dv) (Fin dv) ℝ}
    {S : Matrix (Fin dv) (Fin dv) ℝ}
    (hR0 : R 0 = 1) (hRinv0 : R_inv 0 = 1)
    (hR : ∀ i k, HasDerivAt (fun s => R s i k) (S i k) 0)
    (hRinv : ∀ k q, HasDerivAt (fun s => R_inv s k q) ((-S) k q) 0) :
    HasDerivAt
      (fun s => frobNormSq (R s * W_V) + frobNormSq (W_O * R_inv s))
      (2 * Matrix.trace (Sᵀ * (W_V * W_Vᵀ - W_Oᵀ * W_O))) 0 := by
  have hterm1 :
      HasDerivAt (fun s => frobNormSq (R s * W_V))
        (∑ i : Fin dv, ∑ j : Fin d, 2 * W_V i j * ((S * W_V) i j)) 0 := by
    unfold frobNormSq
    refine HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => ?_
    have hentry : HasDerivAt (fun s => (R s * W_V) i j) ((S * W_V) i j) 0 := by
      simp only [Matrix.mul_apply]
      exact HasDerivAt.fun_sum fun k _ => (hR i k).mul_const (W_V k j)
    have hval0 : (R 0 * W_V) i j = W_V i j := by rw [hR0, Matrix.one_mul]
    have hmul := hentry.fun_mul hentry
    simp only [← sq] at hmul
    refine hmul.congr_deriv ?_; rw [hval0]; ring
  have hterm2 :
      HasDerivAt (fun s => frobNormSq (W_O * R_inv s))
        (∑ p : Fin d, ∑ q : Fin dv, 2 * W_O p q * ((W_O * (-S)) p q)) 0 := by
    unfold frobNormSq
    refine HasDerivAt.fun_sum fun p _ => HasDerivAt.fun_sum fun q _ => ?_
    have hentry : HasDerivAt (fun s => (W_O * R_inv s) p q) ((W_O * (-S)) p q) 0 := by
      simp only [Matrix.mul_apply]
      exact HasDerivAt.fun_sum fun k _ => (hRinv k q).const_mul (W_O p k)
    have hval0 : (W_O * R_inv 0) p q = W_O p q := by rw [hRinv0, Matrix.mul_one]
    have hmul := hentry.fun_mul hentry
    simp only [← sq] at hmul
    refine hmul.congr_deriv ?_; rw [hval0]; ring
  have hsum := hterm1.fun_add hterm2
  refine hsum.congr_deriv ?_
  have alg1 :
      (∑ i : Fin dv, ∑ j : Fin d, 2 * W_V i j * ((S * W_V) i j)) =
        2 * Matrix.trace (Sᵀ * (W_V * W_Vᵀ)) := by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply, Finset.mul_sum]
    have step1 :
        (∑ i : Fin dv, ∑ j : Fin d, ∑ k : Fin dv, 2 * W_V i j * (S i k * W_V k j)) =
          ∑ i : Fin dv, ∑ k : Fin dv, ∑ j : Fin d, 2 * (S i k * (W_V k j * W_V i j)) := by
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => by ring
    rw [step1, Finset.sum_comm]
    refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun i _ =>
      Finset.sum_congr rfl fun j _ => by ring
  have alg2 :
      (∑ p : Fin d, ∑ q : Fin dv, 2 * W_O p q * ((W_O * (-S)) p q)) =
        -(2 * Matrix.trace (Sᵀ * (W_Oᵀ * W_O))) := by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply,
      Matrix.neg_apply, Finset.mul_sum, ← Finset.sum_neg_distrib]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun q _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun p _ => by ring
  rw [alg1, alg2, mul_sub, Matrix.trace_sub]; ring

/-- Symmetric `GL(dv)` gauge stationarity of Frobenius norm holds iff `W_V * W_Vᵀ = W_Oᵀ * W_O`. -/
theorem vo_norm_balance_iff_symmetric_stationary {d dv : ℕ}
    (W_V : Matrix (Fin dv) (Fin d) ℝ)
    (W_O : Matrix (Fin d) (Fin dv) ℝ) :
    (∀ S : Matrix (Fin dv) (Fin dv) ℝ, S.IsSymm →
      deriv (fun s =>
        frobNormSq ((matExpUnit S s).val * W_V) +
          frobNormSq (W_O * ((matExpUnit S s)⁻¹).val)) 0 = 0) ↔
      W_V * W_Vᵀ = W_Oᵀ * W_O := by
  constructor
  · intro hstat
    let M : Matrix (Fin dv) (Fin dv) ℝ := W_V * W_Vᵀ - W_Oᵀ * W_O
    have hMsym : M.IsSymm := by
      simp [M, Matrix.IsSymm, Matrix.transpose_sub, Matrix.transpose_mul, Matrix.transpose_transpose]
    have hderiv := frobNormSq_vo_gauge_hasDerivAt W_V W_O
      (matExpUnit_zero_val M) (matExpUnit_zero_inv M)
      (hasDerivAt_matExpUnit_apply M) (hasDerivAt_matExpUnit_inv_apply M)
    have hzero : 2 * Matrix.trace (Mᵀ * M) = 0 := by rw [← hderiv.deriv]; exact hstat M hMsym
    have htrace : Matrix.trace (Mᵀ * M) = 0 := by linarith
    have hfrob : frobNormSq M = 0 := by rw [frobNormSq_eq_trace_transpose_mul, htrace]
    exact sub_eq_zero.mp ((frobNormSq_eq_zero_iff M).mp hfrob)
  · intro hbal S _
    have hderiv := frobNormSq_vo_gauge_hasDerivAt W_V W_O
      (matExpUnit_zero_val S) (matExpUnit_zero_inv S)
      (hasDerivAt_matExpUnit_apply S) (hasDerivAt_matExpUnit_inv_apply S)
    rw [hderiv.deriv, hbal, sub_self, mul_zero, Matrix.trace_zero, mul_zero]

/-- Weight-decay regularized `AttentionHead` stationarity forces `W_V * W_Vᵀ = W_Oᵀ * W_O`. -/
theorem vo_gauge_weight_decay_balance {T d dk dv : ℕ}
    (W_Q W_K : Matrix (Fin dk) (Fin d) ℝ)
    (W_V : Matrix (Fin dv) (Fin d) ℝ)
    (W_O : Matrix (Fin d) (Fin dv) ℝ)
    (X : Fin T → Fin d → ℝ)
    (L_out : (Fin T → Fin d → ℝ) → ℝ)
    {lam : ℝ} (hlam : lam ≠ 0)
    (hstationary : ∀ S : Matrix (Fin dv) (Fin dv) ℝ, S.IsSymm →
      deriv (fun s : ℝ =>
        L_out (attentionHead W_Q W_K
          ((matExpUnit S s).val * W_V) (W_O * ((matExpUnit S s)⁻¹).val) X) +
        (lam / 2) * (frobNormSq ((matExpUnit S s).val * W_V) +
          frobNormSq (W_O * ((matExpUnit S s)⁻¹).val))) 0 = 0) :
    W_V * W_Vᵀ = W_Oᵀ * W_O := by
  apply (vo_norm_balance_iff_symmetric_stationary W_V W_O).mp
  intro S hS
  let γ : ℝ → Matrix (Fin dv) (Fin d) ℝ × Matrix (Fin d) (Fin dv) ℝ :=
    fun s => ((matExpUnit S s).val * W_V, W_O * ((matExpUnit S s)⁻¹).val)
  have htask_const : ∀ s : ℝ,
      L_out (attentionHead W_Q W_K (γ s).1 (γ s).2 X) =
        L_out (attentionHead W_Q W_K W_V W_O X) := fun s => by
    simp only [γ, attentionHead_vo_gauge_invariance]
  have htask_deriv : HasDerivAt
      (fun s : ℝ => L_out (attentionHead W_Q W_K (γ s).1 (γ s).2 X)) 0 0 := by
    rw [funext htask_const]; exact hasDerivAt_const 0 _
  have hfrob_deriv := frobNormSq_vo_gauge_hasDerivAt W_V W_O
    (matExpUnit_zero_val S) (matExpUnit_zero_inv S)
    (hasDerivAt_matExpUnit_apply S) (hasDerivAt_matExpUnit_inv_apply S)
  have htot_deriv := htask_deriv.fun_add (hfrob_deriv.const_mul (lam / 2))
  have htot_zero := hstationary S hS
  rw [htot_deriv.deriv, zero_add] at htot_zero
  have htrace_zero : 2 * Matrix.trace (Sᵀ * (W_V * W_Vᵀ - W_Oᵀ * W_O)) = 0 := by
    rcases mul_eq_zero.mp htot_zero with hlam2 | htr
    · exfalso; apply hlam; linarith
    · exact htr
  rw [hfrob_deriv.deriv]
  exact htrace_zero

/-- AM–GM minimum Frobenius norm on the `SwiGLU` `W_up`/`W_down` rescaling fiber. -/
theorem swiglu_gauge_fiber_min_norm {m : ℕ}
    {u v s : Fin m → ℝ}
    (hu : ∀ j : Fin m, 0 < u j)
    (hv : ∀ j : Fin m, 0 < v j)
    (hs : ∀ j : Fin m, 0 < s j) :
    2 * (∑ j : Fin m, u j * v j) ≤ ∑ j : Fin m, ((s j * u j) ^ 2 + (v j / s j) ^ 2) ∧
    ((∑ j : Fin m, ((s j * u j) ^ 2 + (v j / s j) ^ 2) = 2 * ∑ j : Fin m, u j * v j) ↔
      ∀ j : Fin m, (s j) ^ 2 = v j / u j) ∧
    (∀ j : Fin m, (s j) ^ 2 = v j / u j → (s j * u j) ^ 2 = (v j / s j) ^ 2) := by
  have hsq_id : ∀ j : Fin m,
      ((s j * u j) ^ 2 + (v j / s j) ^ 2) - 2 * (u j * v j) =
        (s j * u j - v j / s j) ^ 2 := by
    intro j; have hsj : s j ≠ 0 := (hs j).ne'; field_simp [hsj]; ring
  have hsum_id :
      (∑ j : Fin m, ((s j * u j) ^ 2 + (v j / s j) ^ 2)) - 2 * (∑ j : Fin m, u j * v j) =
        ∑ j : Fin m, (s j * u j - v j / s j) ^ 2 := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => hsq_id j
  refine ⟨?_, ?_, ?_⟩
  · have hnn : 0 ≤ ∑ j : Fin m, (s j * u j - v j / s j) ^ 2 :=
      Finset.sum_nonneg fun _ _ => sq_nonneg _
    linarith
  · constructor
    · intro heq j
      have hsum0 : ∑ i : Fin m, (s i * u i - v i / s i) ^ 2 = 0 := by linarith
      have hj0 : (s j * u j - v j / s j) ^ 2 = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).mp hsum0 j (Finset.mem_univ j)
      have hbal : s j * u j = v j / s j := sub_eq_zero.mp (sq_eq_zero_iff.mp hj0)
      have hsj : s j ≠ 0 := (hs j).ne'
      have huj : u j ≠ 0 := (hu j).ne'
      field_simp [hsj, huj] at hbal ⊢; linarith
    · intro hall
      have hsum0 : ∑ j : Fin m, (s j * u j - v j / s j) ^ 2 = 0 := by
        refine Finset.sum_eq_zero fun j _ => ?_
        have hj := hall j
        have hsj : s j ≠ 0 := (hs j).ne'
        have huj : u j ≠ 0 := (hu j).ne'
        have hbal : s j * u j = v j / s j := by
          have h1 : (s j) ^ 2 * u j = v j := by rw [hj, div_mul_cancel₀ _ huj]
          field_simp [hsj]; linarith
        rw [hbal, sub_self, sq, mul_zero]
      linarith
  · intro j hj
    have hsj : s j ≠ 0 := (hs j).ne'
    have huj : u j ≠ 0 := (hu j).ne'
    calc
      (s j * u j) ^ 2 = (s j) ^ 2 * (u j) ^ 2 := by ring
      _ = (v j / u j) * (u j) ^ 2 := by rw [hj]
      _ = u j * v j := by field_simp [huj]
      _ = (v j) ^ 2 / (v j / u j) := by have hvj : v j ≠ 0 := (hv j).ne'; field_simp [huj, hvj]
      _ = (v j) ^ 2 / (s j) ^ 2 := by rw [← hj]
      _ = (v j / s j) ^ 2 := by field_simp [hsj]

/-- Closed-form optimal `SwiGLU` gauge rescaling `s*_j = √(v_j / u_j)`. -/
def optimalSwiGLUGaugeScale {m : ℕ} (u v : Fin m → ℝ) (j : Fin m) : ℝ :=
  Real.sqrt (v j / u j)

/-- Constructive matrix-level `SwiGLU` gauge-fiber projection achieving minimum Frobenius norm. -/
theorem swiglu_optimal_gauge_projection {d m : ℕ}
    (W_gate W_up : Matrix (Fin m) (Fin d) ℝ)
    (W_down : Matrix (Fin d) (Fin m) ℝ)
    (hu_pos : ∀ j : Fin m, 0 < Real.sqrt (∑ k : Fin d, (W_up j k) ^ 2))
    (hv_pos : ∀ j : Fin m, 0 < Real.sqrt (∑ i : Fin d, (W_down i j) ^ 2)) :
    let u : Fin m → ℝ := fun j => Real.sqrt (∑ k : Fin d, (W_up j k) ^ 2)
    let v : Fin m → ℝ := fun j => Real.sqrt (∑ i : Fin d, (W_down i j) ^ 2)
    let sStar := optimalSwiGLUGaugeScale u v
    let W_up' := Matrix.diagonal sStar * W_up
    let W_down' := W_down * Matrix.diagonal (fun j => (sStar j)⁻¹)
    (∀ x : Fin d → ℝ, swiglu W_gate W_up' W_down' x = swiglu W_gate W_up W_down x) ∧
    (∀ j : Fin m, (W_up' * W_up'ᵀ) j j = (W_down'ᵀ * W_down') j j) ∧
    frobNormSq W_up' + frobNormSq W_down' = 2 * ∑ j : Fin m, u j * v j := by
  dsimp only
  set u : Fin m → ℝ := fun j => Real.sqrt (∑ k : Fin d, (W_up j k) ^ 2)
  set v : Fin m → ℝ := fun j => Real.sqrt (∑ i : Fin d, (W_down i j) ^ 2)
  set sStar := optimalSwiGLUGaugeScale u v
  have hs_pos : ∀ j : Fin m, 0 < sStar j := fun j => Real.sqrt_pos.mpr (div_pos (hv_pos j) (hu_pos j))
  have hs_ne : ∀ j : Fin m, sStar j ≠ 0 := fun j => (hs_pos j).ne'
  have hs_sq : ∀ j : Fin m, (sStar j) ^ 2 = v j / u j := fun j =>
    Real.sq_sqrt (le_of_lt (div_pos (hv_pos j) (hu_pos j)))
  have hu_sq : ∀ j : Fin m, (u j) ^ 2 = ∑ k : Fin d, (W_up j k) ^ 2 := fun j =>
    Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hv_sq : ∀ j : Fin m, (v j) ^ 2 = ∑ i : Fin d, (W_down i j) ^ 2 := fun j =>
    Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  obtain ⟨_, ⟨_, hmin_mpr⟩, hbal⟩ := swiglu_gauge_fiber_min_norm hu_pos hv_pos hs_pos
  have hrow_up : ∀ j : Fin m,
      ((Matrix.diagonal sStar * W_up) * (Matrix.diagonal sStar * W_up)ᵀ) j j =
        (sStar j * u j) ^ 2 := by
    intro j; rw [Matrix.mul_apply]; simp only [Matrix.transpose_apply, Matrix.diagonal_mul]
    have hpull : (∑ k : Fin d, sStar j * W_up j k * (sStar j * W_up j k)) =
        (sStar j) ^ 2 * ∑ k : Fin d, (W_up j k) ^ 2 := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ => by ring
    rw [hpull, ← hu_sq j]; ring
  have hcol_down : ∀ j : Fin m,
      ((W_down * Matrix.diagonal (fun j => (sStar j)⁻¹))ᵀ *
        (W_down * Matrix.diagonal (fun j => (sStar j)⁻¹))) j j =
        (v j / sStar j) ^ 2 := by
    intro j; rw [Matrix.mul_apply]; simp only [Matrix.transpose_apply, Matrix.mul_diagonal]
    have hpull : (∑ i : Fin d, W_down i j * (sStar j)⁻¹ * (W_down i j * (sStar j)⁻¹)) =
        ((sStar j)⁻¹) ^ 2 * ∑ i : Fin d, (W_down i j) ^ 2 := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => by ring
    rw [hpull, ← hv_sq j, div_eq_mul_inv]; ring
  refine ⟨fun x => swiglu_rescale_up_down_invariance sStar hs_ne W_gate W_up W_down x, ?_, ?_⟩
  · intro j; rw [hrow_up j, hcol_down j]; exact hbal j (hs_sq j)
  · have hf_up : frobNormSq (Matrix.diagonal sStar * W_up) = ∑ j : Fin m, (sStar j * u j) ^ 2 := by
      unfold frobNormSq; refine Finset.sum_congr rfl fun j _ => ?_
      simp only [Matrix.diagonal_mul]
      have hpull : (∑ k : Fin d, (sStar j * W_up j k) ^ 2) =
          (sStar j) ^ 2 * ∑ k : Fin d, (W_up j k) ^ 2 := by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ => by ring
      rw [hpull, ← hu_sq j]; ring
    have hf_down : frobNormSq (W_down * Matrix.diagonal (fun j => (sStar j)⁻¹)) =
        ∑ j : Fin m, (v j / sStar j) ^ 2 := by
      unfold frobNormSq; rw [Finset.sum_comm]; refine Finset.sum_congr rfl fun j _ => ?_
      simp only [Matrix.mul_diagonal]
      have hpull : (∑ i : Fin d, (W_down i j * (sStar j)⁻¹) ^ 2) =
          ((sStar j)⁻¹) ^ 2 * ∑ i : Fin d, (W_down i j) ^ 2 := by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => by ring
      rw [hpull, ← hv_sq j, div_eq_mul_inv]; ring
    rw [hf_up, hf_down, ← Finset.sum_add_distrib]
    exact hmin_mpr hs_sq

/-! ## 2. Linearized Fast-Clock Costate Stationarity & Depth Conservation Law -/

/-- First variation of the linearized discrete Fast-Clock Action
`S_fast(h, p) = ⟨g_L, h_L⟩ - ∑ l, ⟨p_l, h_{l+1} - J_l h_l⟩`. -/
def actionFirstVariation {M d : ℕ}
    (J_step : Fin (M + 1) → Matrix (Fin d) (Fin d) ℝ)
    (g_L : Fin d → ℝ)
    (h : Fin (M + 2) → (Fin d → ℝ))
    (p : Fin (M + 1) → (Fin d → ℝ))
    (δh : Fin (M + 2) → (Fin d → ℝ))
    (δp : Fin (M + 1) → (Fin d → ℝ)) : ℝ :=
  dotProduct g_L (δh (Fin.last (M + 1))) -
    ∑ l : Fin (M + 1),
      (dotProduct (δp l) (h l.succ - J_step l *ᵥ h l.castSucc) +
       dotProduct (p l) (δh l.succ - J_step l *ᵥ δh l.castSucc))

/-- **Fast-Clock Costate Stationarity**:
`actionFirstVariation = 0` for all `(δh, δp)` (`δh 0 = 0`) iff `h` satisfies the linearized forward
pass AND `p` satisfies backpropagation (`p_L = g_L`, `p_k = J_{k+1}ᵀ p_{k+1}`). -/
theorem fast_clock_costate_stationarity_yields_forward_pass_and_backprop_momentum {M d : ℕ}
    (J_step : Fin (M + 1) → Matrix (Fin d) (Fin d) ℝ)
    (g_L : Fin d → ℝ)
    (h : Fin (M + 2) → (Fin d → ℝ))
    (p : Fin (M + 1) → (Fin d → ℝ)) :
    (∀ (δh : Fin (M + 2) → (Fin d → ℝ)) (δp : Fin (M + 1) → (Fin d → ℝ)),
      δh 0 = 0 → actionFirstVariation J_step g_L h p δh δp = 0) ↔
    ((∀ l : Fin (M + 1), h l.succ = J_step l *ᵥ h l.castSucc) ∧
     p (Fin.last M) = g_L ∧
     (∀ k : Fin M, p k.castSucc = (J_step k.succ)ᵀ *ᵥ p k.succ)) := by
  classical
  have hrearr : ∀ (δh : Fin (M + 2) → (Fin d → ℝ)), δh 0 = 0 →
      dotProduct g_L (δh (Fin.last (M + 1))) -
        (∑ l : Fin (M + 1), dotProduct (p l) (δh l.succ - J_step l *ᵥ δh l.castSucc)) =
      dotProduct (g_L - p (Fin.last M)) (δh (Fin.last (M + 1))) -
        ∑ k : Fin M, dotProduct (p k.castSucc - (J_step k.succ)ᵀ *ᵥ p k.succ) (δh k.castSucc.succ) := by
    intro δh hδ0
    have hterm : ∀ l : Fin (M + 1),
        dotProduct (p l) (δh l.succ - J_step l *ᵥ δh l.castSucc) =
          (-dotProduct ((J_step l)ᵀ *ᵥ p l) (δh l.castSucc)) + dotProduct (p l) (δh l.succ) := by
      intro l; rw [dotProduct_sub, Matrix.dotProduct_mulVec, Matrix.mulVec_transpose]; ring
    simp_rw [hterm]
    rw [sum_pairwise_rearrange_with_boundary
        (fun l u => -dotProduct ((J_step l)ᵀ *ᵥ p l) u)
        (fun l u => dotProduct (p l) u) δh]
    rw [hδ0, dotProduct_zero, neg_zero, zero_add]
    have hidx : ∀ k : Fin M,
        (-dotProduct ((J_step k.succ)ᵀ *ᵥ p k.succ) (δh k.castSucc.succ) +
          dotProduct (p k.castSucc) (δh k.castSucc.succ)) =
        dotProduct (p k.castSucc - (J_step k.succ)ᵀ *ᵥ p k.succ) (δh k.castSucc.succ) := by
      intro k; rw [sub_dotProduct]; ring
    simp_rw [hidx]; rw [sub_dotProduct]; ring
  have hzero_of_dot : ∀ v : Fin d → ℝ, dotProduct v v = 0 → v = 0 := by
    intro v hv
    exact (normSq_eq_zero_iff v).mp (by rw [normSq_eq_dotProduct]; exact hv)
  constructor
  · intro hstat
    refine ⟨?_, ?_, ?_⟩
    · intro l₀
      let r_f := h l₀.succ - J_step l₀ *ᵥ h l₀.castSucc
      let δp : Fin (M + 1) → (Fin d → ℝ) := fun l => if l = l₀ then r_f else 0
      have hv := hstat 0 δp rfl
      unfold actionFirstVariation at hv
      simp only [Pi.zero_apply, dotProduct_zero, Matrix.mulVec_zero, sub_self, add_zero] at hv
      have hsum : (∑ l : Fin (M + 1), dotProduct (δp l) (h l.succ - J_step l *ᵥ h l.castSucc)) =
          dotProduct r_f r_f := by
        rw [Finset.sum_eq_single l₀]
        · simp [δp, r_f]
        · intro b _ hb; simp [δp, hb]
        · intro hmem; exact False.elim (hmem (Finset.mem_univ l₀))
      rw [hsum] at hv
      exact sub_eq_zero.mp (hzero_of_dot r_f (by linarith))
    · let r_L := g_L - p (Fin.last M)
      let δh : Fin (M + 2) → (Fin d → ℝ) := fun j => if j = Fin.last (M + 1) then r_L else 0
      have h0 : δh 0 = 0 := by
        simp only [δh, ite_eq_right_iff]; intro heq
        have hval := congr_arg Fin.val heq; simp at hval
      have hv := hstat δh 0 h0
      unfold actionFirstVariation at hv
      simp only [Pi.zero_apply, zero_dotProduct, zero_add] at hv
      rw [hrearr δh h0] at hv
      have hk0 : ∀ k : Fin M, δh k.castSucc.succ = 0 := by
        intro k; simp only [δh, ite_eq_right_iff]; intro heq
        have hval : k.val + 1 = M + 1 := by simpa using congr_arg Fin.val heq
        omega
      have hsum0 : (∑ k : Fin M,
          dotProduct (p k.castSucc - (J_step k.succ)ᵀ *ᵥ p k.succ) (δh k.castSucc.succ)) = 0 :=
        Finset.sum_eq_zero fun k _ => by rw [hk0 k, dotProduct_zero]
      have hlast_eq : δh (Fin.last (M + 1)) = r_L := by simp [δh]
      rw [hsum0, sub_zero, hlast_eq] at hv
      exact (sub_eq_zero.mp (hzero_of_dot r_L hv)).symm
    · intro k₀
      let r_k := p k₀.castSucc - (J_step k₀.succ)ᵀ *ᵥ p k₀.succ
      let δh := interiorBump k₀ r_k
      have h0 : δh 0 = 0 := interiorBump_zero k₀ r_k
      have hL : δh (Fin.last (M + 1)) = 0 := interiorBump_last k₀ r_k
      have hv := hstat δh 0 h0
      unfold actionFirstVariation at hv
      simp only [Pi.zero_apply, zero_dotProduct, zero_add] at hv
      rw [hrearr δh h0, hL, dotProduct_zero, zero_sub] at hv
      have hsum : (∑ k : Fin M,
          dotProduct (p k.castSucc - (J_step k.succ)ᵀ *ᵥ p k.succ) (δh k.castSucc.succ)) =
          dotProduct r_k r_k := by
        rw [Finset.sum_eq_single k₀]
        · simp [δh, r_k]
        · intro b _ hb; have hb0 : δh b.castSucc.succ = 0 := by simp [δh, hb]
          rw [hb0, dotProduct_zero]
        · intro hmem; exact False.elim (hmem (Finset.mem_univ k₀))
      rw [hsum] at hv
      exact sub_eq_zero.mp (hzero_of_dot r_k (by linarith))
  · rintro ⟨hfwd, hpL, hbwd⟩ δh δp hδ0
    unfold actionFirstVariation
    rw [Finset.sum_add_distrib]
    have hsum_p : (∑ l : Fin (M + 1), dotProduct (δp l) (h l.succ - J_step l *ᵥ h l.castSucc)) = 0 :=
      Finset.sum_eq_zero fun l _ => by rw [hfwd l, sub_self, dotProduct_zero]
    rw [hsum_p, zero_add, hrearr δh hδ0, hpL, sub_self, zero_dotProduct]
    have hsum_h : (∑ k : Fin M,
        dotProduct (p k.castSucc - (J_step k.succ)ᵀ *ᵥ p k.succ) (δh k.castSucc.succ)) = 0 :=
      Finset.sum_eq_zero fun k _ => by rw [hbwd k, sub_self, zero_dotProduct]
    rw [hsum_h, sub_zero]

/-- Canonical conserved depth charge `Q_ξ(h, p) := ⟨p, ξ *ᵥ h⟩`. -/
def depthConservedCharge {d : ℕ} (ξ : Matrix (Fin d) (Fin d) ℝ) (h p : Fin d → ℝ) : ℝ :=
  dotProduct p (ξ *ᵥ h)

/-- **Depth Conservation Across Equivariant Linearized Layers**:
Whenever `J_l * ξ = ξ * J_l`, `h_next = J_l *ᵥ h_curr`, and `p_curr = J_lᵀ *ᵥ p_next`,
`depthConservedCharge ξ h_curr p_curr = depthConservedCharge ξ h_next p_next`. -/
theorem master_depth_conserved_charge_across_equivariant_depth {d : ℕ}
    (J_l ξ : Matrix (Fin d) (Fin d) ℝ)
    (h_curr h_next p_curr p_next : Fin d → ℝ)
    (hEquiv : J_l * ξ = ξ * J_l)
    (hFwd : h_next = J_l *ᵥ h_curr)
    (hBwd : p_curr = J_lᵀ *ᵥ p_next) :
    depthConservedCharge ξ h_curr p_curr = depthConservedCharge ξ h_next p_next := by
  unfold depthConservedCharge
  rw [hBwd, hFwd, Matrix.mulVec_transpose, ← Matrix.dotProduct_mulVec,
      Matrix.mulVec_mulVec, hEquiv, ← Matrix.mulVec_mulVec]

/-! ## 3. Five Conserved Depth Charges & Discrete Sectors -/

/-- Skew-symmetric `SO(d)` Feature–Gradient Angular Momentum Bivector `L_{ij} = h_i p_j - p_i h_j`. -/
def angularMomentumBivector {d : ℕ} (h p : Fin d → ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  Matrix.of fun i j => h i * p j - p i * h j

/-- **Charge 1: `SO(d)` Angular Momentum Bivector & Synaptic Balancedness**. -/
theorem sod_angular_momentum_bivector_and_synaptic_balancedness {d n_in n_out : ℕ}
    (h p : Fin d → ℝ) (R : Matrix (Fin d) (Fin d) ℝ)
    (W₁ : Matrix (Fin d) (Fin n_in) ℝ)
    (W₂ : Matrix (Fin n_out) (Fin d) ℝ)
    (G : Matrix (Fin n_out) (Fin n_in) ℝ) :
    let L := angularMomentumBivector h p
    let W₁_dot := -W₂ᵀ * G
    let W₂_dot := -G * W₁ᵀ
    (Lᵀ = -L) ∧
    (angularMomentumBivector (R *ᵥ h) (R *ᵥ p) = R * L * Rᵀ) ∧
    ((∑ i : Fin d, ∑ j : Fin d, (L i j) ^ 2) =
      2 * (normSq h * normSq p - (dotProduct h p) ^ 2)) ∧
    ((W₁_dot * W₁ᵀ + W₁ * W₁_dotᵀ) - (W₂ᵀ * W₂_dot + W₂_dotᵀ * W₂) = 0) := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩
  · ext i j; simp [angularMomentumBivector]; ring
  · ext i j
    simp only [angularMomentumBivector, Matrix.of_apply, Matrix.mul_apply, Matrix.transpose_apply,
      Matrix.mulVec, dotProduct]
    calc
      (∑ k : Fin d, R i k * h k) * (∑ l : Fin d, R j l * p l) -
          (∑ k : Fin d, R i k * p k) * (∑ l : Fin d, R j l * h l)
          = ∑ k : Fin d, ∑ l : Fin d,
              (R i k * R j l * (h k * p l - p k * h l)) := by
              rw [Finset.sum_mul_sum, Finset.sum_mul_sum, ← Finset.sum_sub_distrib]
              refine Finset.sum_congr rfl fun k _ => ?_
              rw [← Finset.sum_sub_distrib]
              refine Finset.sum_congr rfl fun l _ => by ring
      _ = ∑ l : Fin d, (∑ k : Fin d, R i k * (h k * p l - p k * h l)) * R j l := by
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun l _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun k _ => by ring
  · unfold angularMomentumBivector normSq dotProduct
    simp only [Matrix.of_apply]
    have hexp :
        (∑ i : Fin d, ∑ j : Fin d, (h i * p j - p i * h j) ^ 2) =
          (∑ i : Fin d, ∑ j : Fin d, (h i) ^ 2 * (p j) ^ 2) +
          (∑ i : Fin d, ∑ j : Fin d, (p i) ^ 2 * (h j) ^ 2) -
          2 * (∑ i : Fin d, ∑ j : Fin d, (h i * p i) * (h j * p j)) := by
      have hterm : ∀ i j : Fin d,
          (h i * p j - p i * h j) ^ 2 =
            ((h i) ^ 2 * (p j) ^ 2 + (p i) ^ 2 * (h j) ^ 2) - 2 * ((h i * p i) * (h j * p j)) :=
        fun i j => by ring
      simp_rw [hterm, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [hexp, ← Finset.sum_mul_sum, ← Finset.sum_mul_sum, ← Finset.sum_mul_sum]; ring
  · have h1 : (-W₂ᵀ * G) * W₁ᵀ = -(W₂ᵀ * G * W₁ᵀ) := by simp [Matrix.mul_assoc]
    have h2 : W₁ * (-W₂ᵀ * G)ᵀ = -(W₁ * Gᵀ * W₂) := by
      simp [Matrix.transpose_mul, Matrix.transpose_neg, Matrix.transpose_transpose, Matrix.mul_assoc]
    have h3 : W₂ᵀ * (-G * W₁ᵀ) = -(W₂ᵀ * G * W₁ᵀ) := by simp [Matrix.mul_assoc]
    have h4 : (-G * W₁ᵀ)ᵀ * W₂ = -(W₁ * Gᵀ * W₂) := by
      simp [Matrix.transpose_mul, Matrix.transpose_neg, Matrix.transpose_transpose, Matrix.mul_assoc]
    rw [h1, h2, h3, h4]; abel

/-- **Charge 2: `ℝ_{>0}` Scale Invariance of `rmsSphereProject`, Euler Radial Nullspace, & Zero Radial Work (`PI-Split`)**:
`rmsSphereProject (α • h) = rmsSphereProject h` for all `α > 0`, so its radial directional
derivative vanishes identically (`d/dt|_{t=0} rmsSphereProject ((1 + t) • h) = 0`); consequently
any scale-invariant Jacobian `J_norm *ᵥ h = 0` enforces `⟨p, h⟩ = 0` (`p = J_normᵀ p_next`), so
parallel carry `c • h` does zero first-order work while strictly inflating `‖h + c • h + u_⊥‖²`. -/
theorem weyl_scale_zero_virial_gauss_law_deduces_pisplit {d : ℕ}
    (J_norm : Matrix (Fin d) (Fin d) ℝ) (h p_next u_perp : Fin d → ℝ) (c α : ℝ)
    (hScaleInv : J_norm *ᵥ h = 0)
    (hh_pos : 0 < normSq h) (horth : dotProduct h u_perp = 0)
    (hc_pos : 0 < c) (hα_pos : 0 < α) :
    let p : Fin d → ℝ := J_normᵀ *ᵥ p_next
    (rmsSphereProject (α • h) = rmsSphereProject h ∧
      HasDerivAt (fun t : ℝ => rmsSphereProject ((1 + t) • h)) 0 0) ∧
    (depthConservedCharge 1 h p = 0 ∧ dotProduct p h = 0) ∧
    (dotProduct p (c • h + u_perp) = dotProduct p u_perp) ∧
    (normSq (h + u_perp) < normSq (h + c • h + u_perp)) := by
  dsimp only
  have hrms_scale : ∀ β : ℝ, 0 < β → rmsSphereProject (β • h) = rmsSphereProject h := by
    intro β hβ_pos
    unfold rmsSphereProject
    have hns : normSq (β • h) = β ^ 2 * normSq h := by
      unfold normSq; rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring
    rw [hns, smul_smul]
    congr 1
    have hβ_ne : β ≠ 0 := ne_of_gt hβ_pos
    have hrew : (d : ℝ) / (β ^ 2 * normSq h) = ((d : ℝ) / normSq h) / (β ^ 2) :=
      div_mul_eq_div_div_swap (d : ℝ) (β ^ 2) (normSq h)
    rw [hrew, Real.sqrt_div (div_nonneg (Nat.cast_nonneg d) (le_of_lt hh_pos)),
        Real.sqrt_sq (le_of_lt hβ_pos), div_mul_cancel₀ _ hβ_ne]
  have hrad_deriv : HasDerivAt (fun t : ℝ => rmsSphereProject ((1 + t) • h)) 0 0 := by
    have hev : (fun t : ℝ => rmsSphereProject ((1 + t) • h)) =ᶠ[nhds (0 : ℝ)]
        (fun _ : ℝ => rmsSphereProject h) := by
      refine Filter.eventuallyEq_of_mem (Metric.ball_mem_nhds (0 : ℝ) zero_lt_one) ?_
      intro t ht
      have habs : |t| < 1 := by simpa [Metric.mem_ball, Real.dist_eq] using ht
      exact hrms_scale (1 + t) (by linarith [(abs_lt.mp habs).1])
    exact (hasDerivAt_const (0 : ℝ) (rmsSphereProject h)).congr_of_eventuallyEq hev
  have hph : dotProduct (J_normᵀ *ᵥ p_next) h = 0 := by
    rw [Matrix.mulVec_transpose, ← Matrix.dotProduct_mulVec, hScaleInv, dotProduct_zero]
  have hcharge : depthConservedCharge 1 h (J_normᵀ *ᵥ p_next) = 0 := by
    unfold depthConservedCharge; rw [Matrix.one_mulVec, hph]
  have hwork : dotProduct (J_normᵀ *ᵥ p_next) (c • h + u_perp) =
      dotProduct (J_normᵀ *ᵥ p_next) u_perp := by
    rw [dotProduct_add, dotProduct_smul, hph, smul_eq_mul, mul_zero, zero_add]
  have hn1 : normSq (h + u_perp) = normSq h + normSq u_perp := by
    simpa [one_pow, one_mul, one_smul] using normSq_smul_add_orth h u_perp 1 1 horth
  have hn2 : normSq (h + c • h + u_perp) = (1 + c) ^ 2 * normSq h + normSq u_perp := by
    have hcomb : h + c • h = (1 + c) • h := by
      ext i; simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
    rw [hcomb]
    simpa [one_pow, one_mul, one_smul] using normSq_smul_add_orth h u_perp (1 + c) 1 horth
  refine ⟨⟨hrms_scale α hα_pos, hrad_deriv⟩, ⟨hcharge, hph⟩, hwork, ?_⟩
  rw [hn1, hn2]
  have h1c : 1 < (1 + c) ^ 2 := by nlinarith
  nlinarith

/-- **Charge 3: `ℝ_{log Z}` Zero-Sum Softmax Current & Grand-Canonical Sink Shift Invariance**:
For any logits `z : Fin N → ℝ`, sink bias `b_sink : ℝ`, and uniform shift `b_prompt : ℝ`, any
normalized softmax distribution `p` (`∑ i, p i = 1`) has zero-sum score gradient `∑ i, g i = 0`
invariant to `u ↦ u + b_prompt`, and the grand-canonical context+sink probabilities built from
`(z, b_sink)` satisfy `(∑ i, p_ctx i) + p_sink = 1` and exact joint shift invariance under
`(z + b_prompt, b_sink + b_prompt)`. -/
theorem log_z_partition_zero_sum_current_and_grand_canonical_sink {N : ℕ}
    (p u z : Fin N → ℝ) (b_prompt b_sink : ℝ)
    (hp_sum : ∑ i : Fin N, p i = 1) :
    let g : Fin N → ℝ := fun i => p i * (u i - ∑ j : Fin N, p j * u j)
    let g_shifted : Fin N → ℝ :=
      fun i => p i * ((u i + b_prompt) - ∑ j : Fin N, p j * (u j + b_prompt))
    let Z_tot := (∑ i : Fin N, Real.exp (z i)) + Real.exp b_sink
    let p_ctx : Fin N → ℝ := fun i => Real.exp (z i) / Z_tot
    let p_sink : ℝ := Real.exp b_sink / Z_tot
    let Z_tot_sh := (∑ i : Fin N, Real.exp (z i + b_prompt)) + Real.exp (b_sink + b_prompt)
    (∑ i : Fin N, g i = 0) ∧
    (g_shifted = g) ∧
    ((∑ i : Fin N, p_ctx i) + p_sink = 1 ∧
      Real.exp (b_sink + b_prompt) / Z_tot_sh = p_sink) := by
  dsimp only
  set μ_u : ℝ := ∑ j : Fin N, p j * u j
  refine ⟨?_, ?_, ?_⟩
  · have hsplit :
        (∑ i : Fin N, p i * (u i - μ_u)) =
          (∑ i : Fin N, p i * u i) - (∑ i : Fin N, p i) * μ_u := by
      calc
        (∑ i : Fin N, p i * (u i - μ_u))
            = ∑ i : Fin N, (p i * u i - p i * μ_u) := Finset.sum_congr rfl fun i _ => by ring
        _ = (∑ i : Fin N, p i * u i) - (∑ i : Fin N, p i * μ_u) :=
              Finset.sum_sub_distrib _ _
        _ = (∑ i : Fin N, p i * u i) - (∑ i : Fin N, p i) * μ_u := by rw [← Finset.sum_mul]
    rw [hsplit, hp_sum, one_mul, sub_self]
  · ext i
    have hsum_sh : (∑ j : Fin N, p j * (u j + b_prompt)) = μ_u + b_prompt := by
      calc
        (∑ j : Fin N, p j * (u j + b_prompt))
            = ∑ j : Fin N, (p j * u j + p j * b_prompt) := Finset.sum_congr rfl fun j _ => by ring
        _ = μ_u + (∑ j : Fin N, p j) * b_prompt := by rw [Finset.sum_add_distrib, ← Finset.sum_mul]
        _ = μ_u + b_prompt := by rw [hp_sum, one_mul]
    rw [hsum_sh]; ring
  · have hctx_nn : 0 ≤ ∑ i : Fin N, Real.exp (z i) :=
      Finset.sum_nonneg fun i _ => le_of_lt (Real.exp_pos (z i))
    have hZ_pos : 0 < (∑ i : Fin N, Real.exp (z i)) + Real.exp b_sink :=
      by linarith [Real.exp_pos b_sink]
    have hZ_ne : (∑ i : Fin N, Real.exp (z i)) + Real.exp b_sink ≠ 0 := ne_of_gt hZ_pos
    refine ⟨by rw [← Finset.sum_div, ← add_div, div_self hZ_ne], ?_⟩
    have hsh :
        (∑ i : Fin N, Real.exp (z i + b_prompt)) + Real.exp (b_sink + b_prompt) =
          Real.exp b_prompt * ((∑ i : Fin N, Real.exp (z i)) + Real.exp b_sink) := by
      have hs : (∑ i : Fin N, Real.exp (z i + b_prompt)) =
          Real.exp b_prompt * ∑ i : Fin N, Real.exp (z i) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => by rw [Real.exp_add, mul_comm]
      rw [hs, Real.exp_add, mul_add]; ring
    rw [hsh, Real.exp_add]
    have hexp_ne : Real.exp b_prompt ≠ 0 := ne_of_gt (Real.exp_pos b_prompt)
    field_simp [hexp_ne, hZ_ne]

/-- **Charge 4: `SO(2)` Rotary Spectral Helicity Through `ComplexBandLinear` (`complexMat2`)**. -/
theorem rotary_so2_spectral_helicity_conservation_vs_linear_torque
    (a b : ℝ) (c p : Fin 2 → ℝ) :
    let W_c := complexMat2 a b
    let W_aniso : Matrix (Fin 2) (Fin 2) ℝ := !![2, 0; 0, 1]
    (W_c * rotGen2 = rotGen2 * W_c ∧
      depthConservedCharge rotGen2 c (W_cᵀ *ᵥ p) = depthConservedCharge rotGen2 (W_c *ᵥ c) p) ∧
    (W_aniso * rotGen2 ≠ rotGen2 * W_aniso ∧
      depthConservedCharge rotGen2 ![1, 0] (W_anisoᵀ *ᵥ ![0, 1]) ≠
        depthConservedCharge rotGen2 (W_aniso *ᵥ ![1, 0]) ![0, 1]) := by
  dsimp only
  have hcomm : complexMat2 a b * rotGen2 = rotGen2 * complexMat2 a b := by
    ext i j; fin_cases i <;> fin_cases j <;>
      simp [complexMat2, rotGen2, Matrix.mul_apply, Fin.sum_univ_two]
  have hcons := master_depth_conserved_charge_across_equivariant_depth
    (complexMat2 a b) rotGen2 c (complexMat2 a b *ᵥ c) ((complexMat2 a b)ᵀ *ᵥ p) p
    hcomm rfl rfl
  refine ⟨⟨hcomm, hcons⟩, ⟨?_, ?_⟩⟩
  · intro heq
    have h01 := congr_fun (congr_fun heq 0) 1
    simp [rotGen2, Matrix.mul_apply, Fin.sum_univ_two] at h01
  · simp [depthConservedCharge, rotGen2, Matrix.mulVec, dotProduct, Fin.sum_univ_two]

/-- **Charge 5: Autonomous Linear Flow Pairing & Column-Stochastic Stream Sum Conservation**. -/
theorem autonomous_flow_hamiltonian_conservation_and_discrete_wigner_sectors {d B : ℕ}
    (Dv : Matrix (Fin d) (Fin d) ℝ) (v p : Fin d → ℝ)
    (H : Matrix (Fin B) (Fin B) ℝ) (x : Fin B → ℝ)
    (hColStoch : ∀ b : Fin B, ∑ a : Fin B, H a b = 1) :
    let p_dot : Fin d → ℝ := -(Dvᵀ *ᵥ p)
    let v_dot : Fin d → ℝ := Dv *ᵥ v
    (dotProduct p_dot v + dotProduct p v_dot = 0) ∧
    (∑ a : Fin B, (H *ᵥ x) a = ∑ b : Fin B, x b) := by
  dsimp only
  refine ⟨?_, ?_⟩
  · rw [neg_dotProduct, Matrix.mulVec_transpose, ← Matrix.dotProduct_mulVec]; ring
  · simp only [Matrix.mulVec, dotProduct]
    calc
      (∑ a : Fin B, ∑ b : Fin B, H a b * x b)
          = ∑ b : Fin B, (∑ a : Fin B, H a b) * x b := by
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun b _ => (Finset.sum_mul _ _ _).symm
      _ = ∑ b : Fin B, x b := Finset.sum_congr rfl fun b _ => by rw [hColStoch b, one_mul]

/-! ## 4. Slow-Clock Riemannian Training Least Action -/

/-- **Slow-Clock Riemannian Training Least Action & Stiefel Pullback Metric Flattening**:
1. `(1/2) ⟨θ̇, G_Θ θ̇⟩ + (1/2) ⟨g, G_Θ⁻¹ g⟩ ≥ -⟨g, θ̇⟩` with equality iff `θ̇ = -G_Θ⁻¹ g`.
2. Whenever a parameter/feature Jacobian `J : Matrix (Fin M) (Fin P) ℝ` has scaled-Stiefel columns
   `Jᵀ * J = c² • 1` (`c ≠ 0`), its Gauss–Newton pullback metric `G_iso := Jᵀ * J` satisfies
   `G_iso * ((c ^ 2)⁻¹ • 1) = 1` and its natural gradient `-((c ^ 2)⁻¹ • 1) *ᵥ g = -(c ^ 2)⁻¹ • g`
   is strictly collinear with Euclidean `-g`. -/
theorem riemannian_training_least_action_and_conserver_metric_flattening {M P : ℕ}
    (G_Θ : Matrix (Fin P) (Fin P) ℝ)
    (hSym : G_Θᵀ = G_Θ) (hDet : IsUnit G_Θ.det)
    (hPosDef : ∀ u : Fin P → ℝ, u ≠ 0 → 0 < dotProduct u (G_Θ *ᵥ u))
    (J : Matrix (Fin M) (Fin P) ℝ) (c : ℝ) (hc : c ≠ 0)
    (hStiefel : Jᵀ * J = (c ^ 2) • (1 : Matrix (Fin P) (Fin P) ℝ))
    (θ_dot g : Fin P → ℝ) :
    let r : Fin P → ℝ := θ_dot + G_Θ⁻¹ *ᵥ g
    let L_act : ℝ := (1 / 2 : ℝ) * dotProduct θ_dot (G_Θ *ᵥ θ_dot) +
                     (1 / 2 : ℝ) * dotProduct g (G_Θ⁻¹ *ᵥ g)
    let G_iso := Jᵀ * J
    let G_iso_inv := (c ^ 2)⁻¹ • (1 : Matrix (Fin P) (Fin P) ℝ)
    (L_act = -dotProduct g θ_dot + (1 / 2 : ℝ) * dotProduct r (G_Θ *ᵥ r)) ∧
    (-dotProduct g θ_dot ≤ L_act ∧ (L_act = -dotProduct g θ_dot ↔ θ_dot = -(G_Θ⁻¹ *ᵥ g))) ∧
    (G_iso * G_iso_inv = 1 ∧ -(G_iso_inv *ᵥ g) = -(c ^ 2)⁻¹ • g) := by
  dsimp only
  set r : Fin P → ℝ := θ_dot + G_Θ⁻¹ *ᵥ g
  have hGGinv : G_Θ * G_Θ⁻¹ = 1 := Matrix.mul_nonsing_inv G_Θ hDet
  have hGr : G_Θ *ᵥ r = G_Θ *ᵥ θ_dot + g := by
    dsimp [r]; rw [Matrix.mulVec_add, Matrix.mulVec_mulVec, hGGinv, Matrix.one_mulVec]
  have hsym_bilin : dotProduct (G_Θ⁻¹ *ᵥ g) (G_Θ *ᵥ θ_dot) = dotProduct θ_dot g := by
    rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, hSym, Matrix.mulVec_mulVec,
      hGGinv, Matrix.one_mulVec, dotProduct_comm]
  have hsq_comp :
      (1 / 2 : ℝ) * dotProduct θ_dot (G_Θ *ᵥ θ_dot) +
          (1 / 2 : ℝ) * dotProduct g (G_Θ⁻¹ *ᵥ g) =
        -dotProduct g θ_dot + (1 / 2 : ℝ) * dotProduct r (G_Θ *ᵥ r) := by
    have hexp_r :
        dotProduct r (G_Θ *ᵥ r) =
          dotProduct θ_dot (G_Θ *ᵥ θ_dot) + dotProduct θ_dot g +
          dotProduct (G_Θ⁻¹ *ᵥ g) (G_Θ *ᵥ θ_dot) + dotProduct (G_Θ⁻¹ *ᵥ g) g := by
      rw [hGr]; dsimp [r]; rw [add_dotProduct, dotProduct_add, dotProduct_add]; ring
    rw [hexp_r, hsym_bilin, dotProduct_comm θ_dot g, dotProduct_comm (G_Θ⁻¹ *ᵥ g) g]; ring
  have hr_nonneg : 0 ≤ dotProduct r (G_Θ *ᵥ r) := by
    by_cases hr0 : r = 0
    · rw [hr0, zero_dotProduct]
    · exact le_of_lt (hPosDef r hr0)
  have hc2_ne : c ^ 2 ≠ 0 := pow_ne_zero 2 hc
  refine ⟨hsq_comp, ⟨by linarith, ?_⟩, ⟨?_, ?_⟩⟩
  · constructor
    · intro heq
      have hr0 : r = 0 := by by_contra hne; linarith [hPosDef r hne]
      dsimp [r] at hr0
      ext i; have hi := congr_fun hr0 i
      simp only [Pi.add_apply, Pi.neg_apply, Pi.zero_apply] at hi ⊢; linarith
    · intro hθ
      have hr0 : r = 0 := by dsimp [r]; rw [hθ]; ext i; simp
      rw [hsq_comp, hr0, zero_dotProduct, mul_zero, add_zero]
  · rw [hStiefel, Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul,
        mul_inv_cancel₀ hc2_ne, one_smul]
  · rw [Matrix.smul_mulVec, Matrix.one_mulVec, neg_smul]

/-! ## 5. Nonlinear Variable-Width Fast-Clock `HasFDerivAt` JVP / VJP Cotangent Duality -/

/-- Exact reverse-mode VJP adjoint `(J* p)_j = ⟨p, J (e_j)⟩` of a continuous linear Fréchet
derivative `J : (Fin d_in → ℝ) →L[ℝ] (Fin d_out → ℝ)` across variable widths `d_in → d_out`. -/
def vjpAdjoint {d_in d_out : ℕ}
    (J : (Fin d_in → ℝ) →L[ℝ] (Fin d_out → ℝ)) (p : Fin d_out → ℝ) : Fin d_in → ℝ :=
  fun j => dotProduct p (J (Pi.single j 1))

/-- End-to-end forward composition of an `L`-layer variable-width nonlinear stack
`f : (l : ℕ) → (Fin (d l) → ℝ) → (Fin (d (l + 1)) → ℝ)`. -/
def nonlinearStackFwd (d : ℕ → ℕ)
    (f : (l : ℕ) → (Fin (d l) → ℝ) → (Fin (d (l + 1)) → ℝ)) :
    (L : ℕ) → (Fin (d 0) → ℝ) → (Fin (d L) → ℝ)
  | 0, x => x
  | L + 1, x => f L (nonlinearStackFwd d f L x)

/-- Forward-mode JVP composition across an `L`-layer variable-width Fréchet derivative chain. -/
def nonlinearStackJVP (d : ℕ → ℕ)
    (J : (l : ℕ) → (Fin (d l) → ℝ) →L[ℝ] (Fin (d (l + 1)) → ℝ)) :
    (L : ℕ) → (Fin (d 0) → ℝ) →L[ℝ] (Fin (d L) → ℝ)
  | 0 => ContinuousLinearMap.id ℝ (Fin (d 0) → ℝ)
  | L + 1 => (J L).comp (nonlinearStackJVP d J L)

/-- Reverse-mode VJP backpropagation recursion across an `L`-layer variable-width derivative chain. -/
def nonlinearStackVJP (d : ℕ → ℕ)
    (J : (l : ℕ) → (Fin (d l) → ℝ) →L[ℝ] (Fin (d (l + 1)) → ℝ)) :
    (L : ℕ) → (Fin (d L) → ℝ) → (Fin (d 0) → ℝ)
  | 0, p => p
  | L + 1, p => nonlinearStackVJP d J L (vjpAdjoint (J L) p)

/-- **Nonlinear Variable-Width Fast-Clock `HasFDerivAt` JVP / VJP Cotangent Duality**:
1. For any single differentiable nonlinear layer `g : (Fin d_in → ℝ) → (Fin d_out → ℝ)` with
   `HasFDerivAt g J_g h`, the directional JVP derivative `d/dε g(h + ε δh)|_{ε=0} = J_g δh` and
   reverse-mode VJP adjoint `vjpAdjoint J_g p` (equal to `Mᵀ *ᵥ p` whenever `J_g v = M *ᵥ v`)
   satisfy exact cotangent pairing invariance `⟨p, J_g δh⟩ = ⟨vjpAdjoint J_g p, δh⟩`.
2. By induction across any `L`-layer variable-width nonlinear composition `nonlinearStackFwd d f L`
   with layerwise `HasFDerivAt (f l) (J l) (nonlinearStackFwd d f l h₀)`, the composed map has
   exact Fréchet derivative `nonlinearStackJVP d J L` at `h₀` and conserves the cotangent pairing
   `⟨p_L, nonlinearStackJVP d J L δh₀⟩ = ⟨nonlinearStackVJP d J L p_L, δh₀⟩` end-to-end. -/
theorem nonlinear_fast_clock_vjp_jvp_duality
    {d_in d_out : ℕ}
    {g : (Fin d_in → ℝ) → (Fin d_out → ℝ)}
    {J_g : (Fin d_in → ℝ) →L[ℝ] (Fin d_out → ℝ)}
    {h : Fin d_in → ℝ} (hg : HasFDerivAt g J_g h)
    (δh : Fin d_in → ℝ) (p : Fin d_out → ℝ)
    (d : ℕ → ℕ)
    (f : (l : ℕ) → (Fin (d l) → ℝ) → (Fin (d (l + 1)) → ℝ))
    (J : (l : ℕ) → (Fin (d l) → ℝ) →L[ℝ] (Fin (d (l + 1)) → ℝ))
    (h₀ δh₀ : Fin (d 0) → ℝ)
    (L : ℕ) (p_L : Fin (d L) → ℝ)
    (hf : ∀ l < L, HasFDerivAt (f l) (J l) (nonlinearStackFwd d f l h₀)) :
    (HasDerivAt (fun ε : ℝ => g (h + ε • δh)) (J_g δh) 0 ∧
      dotProduct p (J_g δh) = dotProduct (vjpAdjoint J_g p) δh ∧
      (∀ M : Matrix (Fin d_out) (Fin d_in) ℝ,
        (∀ v : Fin d_in → ℝ, J_g v = M *ᵥ v) → vjpAdjoint J_g p = Mᵀ *ᵥ p)) ∧
    (HasFDerivAt (nonlinearStackFwd d f L) (nonlinearStackJVP d J L) h₀ ∧
      dotProduct p_L (nonlinearStackJVP d J L δh₀) =
        dotProduct (nonlinearStackVJP d J L p_L) δh₀) := by
  have hpair_any : ∀ {a b : ℕ} (K : (Fin a → ℝ) →L[ℝ] (Fin b → ℝ))
      (q : Fin b → ℝ) (v : Fin a → ℝ),
      dotProduct q (K v) = dotProduct (vjpAdjoint K q) v := by
    intro a b K q v
    have hv_basis : v = ∑ j : Fin a, v j • (Pi.single j (1 : ℝ) : Fin a → ℝ) := by
      ext k
      simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.single_apply]
      rw [Finset.sum_eq_single k
        (fun j _ hjk => by simp [Ne.symm hjk])
        (fun hnot => False.elim (hnot (Finset.mem_univ k)))]
      simp
    conv_lhs => rw [hv_basis]
    rw [map_sum]
    simp_rw [K.map_smul]
    unfold vjpAdjoint
    unfold dotProduct
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => by ring
  have hdir : HasDerivAt (fun ε : ℝ => g (h + ε • δh)) (J_g δh) 0 := by
    have hsmul : HasDerivAt (fun ε : ℝ => ε • δh) δh 0 := by
      simpa [one_smul] using (hasDerivAt_id (0 : ℝ)).smul_const δh
    have hline : HasDerivAt (fun ε : ℝ => h + ε • δh) δh 0 := hsmul.const_add h
    have hg0 : HasFDerivAt g J_g (h + (0 : ℝ) • δh) := by simpa using hg
    exact hg0.comp_hasDerivAt 0 hline
  have hmat : ∀ M : Matrix (Fin d_out) (Fin d_in) ℝ,
      (∀ v : Fin d_in → ℝ, J_g v = M *ᵥ v) → vjpAdjoint J_g p = Mᵀ *ᵥ p := by
    intro M hM; ext j
    unfold vjpAdjoint
    rw [hM (Pi.single j 1), Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
    simp only [Matrix.mulVec, dotProduct, Pi.single_apply]
    rw [Finset.sum_eq_single j
      (fun k _ hkj => by simp [hkj])
      (fun hnot => False.elim (hnot (Finset.mem_univ j)))]
    simp [mul_comm]
  refine ⟨⟨hdir, hpair_any J_g p δh, hmat⟩, ?_⟩
  induction L with
  | zero =>
      refine ⟨?_, rfl⟩
      change HasFDerivAt id (ContinuousLinearMap.id ℝ (Fin (d 0) → ℝ)) h₀
      exact hasFDerivAt_id h₀
  | succ m ih =>
      obtain ⟨hf_m, hpair_m⟩ :=
        ih (p_L := vjpAdjoint (J m) p_L) (fun l hl => hf l (Nat.lt_succ_of_lt hl))
      have htop : HasFDerivAt (f m) (J m) (nonlinearStackFwd d f m h₀) :=
        hf m (Nat.lt_succ_self m)
      have hcomp :
          HasFDerivAt (fun x => f m (nonlinearStackFwd d f m x))
            ((J m).comp (nonlinearStackJVP d J m)) h₀ :=
        htop.comp h₀ hf_m
      refine ⟨hcomp, ?_⟩
      simp only [nonlinearStackJVP, ContinuousLinearMap.comp_apply, nonlinearStackVJP]
      rw [hpair_any (J m) p_L (nonlinearStackJVP d J m δh₀), hpair_m]

end

end Conserver
