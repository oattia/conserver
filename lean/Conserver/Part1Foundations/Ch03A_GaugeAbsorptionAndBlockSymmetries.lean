import Conserver.Core.NeuralPrimitives

/-!
# Gauge Absorption, Curvature Floors, & Canonical Block Symmetries

**Monograph Alignment**: Chapter 3 (*Free Coordinates vs. Locked Interfaces: Absorption and Error Floors*,
`ch03_symmetry_and_conservation.tex`, §3.1–§3.3) & Chapter 1 (`ch01_introduction.tex`, §1.2–§1.4)
**Python Counterpart**: `conserver/linear_and_gates.py` & `conserver/latent_attention.py`

## Overview
Deep networks exhibit continuous and discrete parameter symmetries ("pure gauges") alongside locked
representation transformations ("broken gauges"):
1. **Pure-Gauge Zero-Defect Equivalence**: Whenever a state transformation `T` and its left inverse
   `T⁻¹` can be absorbed into downstream learnable parameters `P_avail`, `T` leaves every achievable
   loss sublevel set invariant.
2. **Covariant Step Decomposition**: When weight sharing (`g < 1`), sparse routing (`χ > 0`),
   quantization, or frozen interfaces prevent absorbing `T`, Euclidean state differences decompose
   into covariant innovation `Δ_cov = x_curr - T(x_prev)` plus frame drift `δ_gauge = T(x_prev) - x_prev`.
3. **Conformal Polar Decomposition `CO(d) = ℝ_{>0} × O(d)`**: Separates isometric angular transport
   `O(d)` from positive radial scale `ℝ_{>0}`, motivating `RMSNorm` hypersphere projection over
   unclamped Euclidean drift.
4. **Canonical Block Symmetries & Counterexamples**: Formalizes `SwiGLU` permutation/rescaling
   gauges, `SiLU` non-homogeneity, pre-`RoPE` bilinear `AttentionHead` `GL(d_k) × GL(d_v)` invariance,
   `adaLN-Zero` identity initialization, isotropic `RMSNorm` `O(d)` equivariance vs. `d = 2` `rot45`
   counterexamples for anisotropic `RMSNorm`, coordinate `ℓ₄` moments, and diagonal `Adam`
   preconditioning, plus external-vs-internal symmetry bias–variance crossover.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Pure-Gauge Absorption & Covariant Step Decomposition -/

/-- A state transformation `T : X → X` is **gauge-absorbable** by parameter subset `P_avail` of step
operator `F : P → X → Y` if every parameter `θ ∈ P_avail` has a gauge-compensated partner
`θ' ∈ P_avail` producing identical outputs on `T`-transformed states. -/
def IsGaugeAbsorbable {P X Y : Type*} (F : P → X → Y) (P_avail : Set P) (T : X → X) : Prop :=
  ∀ θ ∈ P_avail, ∃ θ' ∈ P_avail, ∀ x : X, F θ' (T x) = F θ x

/-- **Pure-Gauge Zero-Defect Equivalence**:
Whenever `T` and `T_inv` (`T_inv ∘ T = id`) are gauge-absorbable by `P_avail`, the achievable loss
sublevel set on `T x` equals the achievable loss sublevel set on `x` for every loss `L` and `r : ℝ`. -/
theorem master_pure_gauge_zero_defect {P X Y : Type*}
    (F : P → X → Y) (P_avail : Set P) (T T_inv : X → X)
    (h_left : ∀ x, T_inv (T x) = x)
    (h_abs : IsGaugeAbsorbable F P_avail T)
    (h_abs_inv : IsGaugeAbsorbable F P_avail T_inv)
    (L : Y → X → ℝ) (x : X) (r : ℝ) :
    (∃ θ' ∈ P_avail, L (F θ' (T x)) x ≤ r) ↔ (∃ θ ∈ P_avail, L (F θ x) x ≤ r) := by
  constructor
  · rintro ⟨θ', hθ', hL⟩
    obtain ⟨θ, hθ, hF⟩ := h_abs_inv θ' hθ'
    refine ⟨θ, hθ, ?_⟩
    have heq : F θ x = F θ' (T x) := by
      have h1 := hF (T x)
      rw [h_left x] at h1
      exact h1
    rw [heq]
    exact hL
  · rintro ⟨θ, hθ, hL⟩
    obtain ⟨θ', hθ', hF⟩ := h_abs θ hθ
    refine ⟨θ', hθ', ?_⟩
    rw [hF x]
    exact hL

/-- Covariant discrete step connection `∇_T(x_prev, x_curr) = x_curr - T(x_prev)`. -/
def covariantStep {d : ℕ} (T : (Fin d → ℝ) → (Fin d → ℝ)) (x_prev x_curr : Fin d → ℝ) : Fin d → ℝ :=
  x_curr - T x_prev

/-- **Naive vs. Covariant Step Energy Decomposition**:
For any state transition `T`, Euclidean step energy `‖x_curr - x_prev‖²` equals
`‖Δ_cov‖² + ‖δ_gauge‖² + 2 ⟨Δ_cov, δ_gauge⟩`, so whenever covariant innovation `Δ_cov` is
orthogonal to frame drift `δ_gauge = T x_prev - x_prev` (`‖δ_gauge‖² > 0`), naive subtraction incurs
strict excess energy `‖δ_gauge‖² > 0`. -/
theorem master_naive_vs_covariant_defect_identity {d : ℕ}
    (T : (Fin d → ℝ) → (Fin d → ℝ)) (x_prev x_curr : Fin d → ℝ) :
    let Δ_cov := covariantStep T x_prev x_curr
    let δ_gauge := T x_prev - x_prev
    (normSq (x_curr - x_prev) = normSq Δ_cov + normSq δ_gauge + 2 * dotProduct Δ_cov δ_gauge) ∧
    (dotProduct Δ_cov δ_gauge = 0 → 0 < normSq δ_gauge →
      normSq (x_curr - x_prev) = normSq Δ_cov + normSq δ_gauge ∧
      normSq Δ_cov < normSq (x_curr - x_prev)) := by
  dsimp only
  set Δ_cov := covariantStep T x_prev x_curr
  set δ_gauge := T x_prev - x_prev
  have hsplit : x_curr - x_prev = Δ_cov + δ_gauge := by
    ext j; simp [Δ_cov, δ_gauge, covariantStep]
  have hexp_gen : normSq (Δ_cov + δ_gauge) =
      normSq Δ_cov + normSq δ_gauge + 2 * dotProduct Δ_cov δ_gauge := by
    rw [normSq_eq_dotProduct, normSq_eq_dotProduct, normSq_eq_dotProduct,
        add_dotProduct, dotProduct_add, dotProduct_add, dotProduct_comm δ_gauge Δ_cov]
    ring
  rw [hsplit]
  refine ⟨hexp_gen, fun horth hdrift => ?_⟩
  have hexp0 : normSq (Δ_cov + δ_gauge) = normSq Δ_cov + normSq δ_gauge := by
    rw [hexp_gen, horth, mul_zero, add_zero]
  exact ⟨hexp0, by linarith⟩

/-- **Conformal Polar Group `CO(d) = ℝ_{>0} × O(d)` Factorization**:
Radial scaling `s • ·` commutes with orthogonal rotation `R *ᵥ ·` (`Rᵀ * R = 1`), squared norm
factors as `s² ‖x‖²`, and when `s > 0` and `x ≠ 0`, `√(‖s (R x)‖² / ‖x‖²)` uniquely recovers `s`. -/
theorem unified_conformal_polar_factorization {d : ℕ}
    (R : Matrix (Fin d) (Fin d) ℝ) (hR : Rᵀ * R = 1)
    (s : ℝ) (x : Fin d → ℝ) :
    (s • (R *ᵥ x) = R *ᵥ (s • x)) ∧
    (normSq (s • (R *ᵥ x)) = s ^ 2 * normSq x) ∧
    (0 < s → 0 < normSq x → Real.sqrt (normSq (s • (R *ᵥ x)) / normSq x) = s) := by
  have hiso : normSq (R *ᵥ x) = normSq x := normSq_orthogonal_invariant R hR x
  have hnorm : normSq (s • (R *ᵥ x)) = s ^ 2 * normSq x := by
    unfold normSq at hiso ⊢
    have hsc : (∑ j : Fin d, (s * (R *ᵥ x) j) ^ 2) = s ^ 2 * (∑ j : Fin d, ((R *ᵥ x) j) ^ 2) := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => by ring
    change (∑ j : Fin d, (s * (R *ᵥ x) j) ^ 2) = _
    rw [hsc, hiso]
  refine ⟨(Matrix.mulVec_smul R s x).symm, hnorm, fun hs hx => ?_⟩
  rw [hnorm, mul_div_cancel_right₀ (s ^ 2) (ne_of_gt hx), Real.sqrt_sq (le_of_lt hs)]

/-! ## 2. Block-Level Gauge Symmetries (`SwiGLU`, `AttentionHead`, `adaLN-Zero`) -/

/-- Permuting rows of `W_gate`, `W_up` and columns of `W_down` by `σ : Equiv.Perm (Fin m)`
preserves `swiglu` identically for all inputs `x`. -/
theorem swiglu_perm_invariance {d m : ℕ}
    (σ : Equiv.Perm (Fin m))
    (W_gate W_up : Matrix (Fin m) (Fin d) ℝ)
    (W_down : Matrix (Fin d) (Fin m) ℝ)
    (x : Fin d → ℝ) :
    swiglu (W_gate.submatrix σ id) (W_up.submatrix σ id) (W_down.submatrix id σ) x =
      swiglu W_gate W_up W_down x := by
  ext i
  simp only [swiglu, Matrix.mulVec, dotProduct, Matrix.submatrix_apply, id_eq]
  exact Equiv.sum_comp σ
    (fun j => W_down i j * (silu (∑ k, W_gate j k * x k) * ∑ k, W_up j k * x k))

/-- Scaling row `j` of `W_up` by `c j ≠ 0` and column `j` of `W_down` by `(c j)⁻¹`
preserves `swiglu` identically for all inputs `x`. -/
theorem swiglu_rescale_up_down_invariance {d m : ℕ}
    (c : Fin m → ℝ) (hc : ∀ j, c j ≠ 0)
    (W_gate W_up : Matrix (Fin m) (Fin d) ℝ)
    (W_down : Matrix (Fin d) (Fin m) ℝ)
    (x : Fin d → ℝ) :
    swiglu W_gate (Matrix.diagonal c * W_up) (W_down * Matrix.diagonal (fun j => (c j)⁻¹)) x =
      swiglu W_gate W_up W_down x := by
  ext i
  simp only [swiglu, Matrix.mulVec, dotProduct, Matrix.diagonal_mul, Matrix.mul_diagonal]
  refine Finset.sum_congr rfl ?_
  intro j _
  have hsum : (∑ k : Fin d, c j * W_up j k * x k) = c j * (∑ k : Fin d, W_up j k * x k) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => by ring
  rw [hsum]
  have hcj := hc j
  calc
    W_down i j * (c j)⁻¹ * (silu (∑ k, W_gate j k * x k) * (c j * ∑ k, W_up j k * x k))
        = ((c j)⁻¹ * c j) *
            (W_down i j * (silu (∑ k, W_gate j k * x k) * ∑ k, W_up j k * x k)) := by ring
    _ = W_down i j * (silu (∑ k, W_gate j k * x k) * ∑ k, W_up j k * x k) := by
        rw [inv_mul_cancel₀ hcj, one_mul]

/-- Entrywise lambda version of `SwiGLU` `W_up`/`W_down` rescaling gauge invariance. -/
theorem swiglu_rescale_up_down_invariance' {d m : ℕ}
    (c : Fin m → ℝ) (hc : ∀ j, c j ≠ 0)
    (W_gate W_up : Matrix (Fin m) (Fin d) ℝ)
    (W_down : Matrix (Fin d) (Fin m) ℝ)
    (x : Fin d → ℝ) :
    swiglu W_gate (fun j k => c j * W_up j k) (fun i j => W_down i j * (c j)⁻¹) x =
      swiglu W_gate W_up W_down x := by
  have h1 : (fun j k => c j * W_up j k) = Matrix.diagonal c * W_up := by
    ext j k; simp [Matrix.diagonal_mul]
  have h2 : (fun i j => W_down i j * (c j)⁻¹) = W_down * Matrix.diagonal (fun j => (c j)⁻¹) := by
    ext i j; simp [Matrix.mul_diagonal]
  rw [h1, h2]
  exact swiglu_rescale_up_down_invariance c hc W_gate W_up W_down x

/-- `SiLU` is NOT positively 1-homogeneous: `silu (2 * 1) ≠ 2 * silu 1`. -/
theorem silu_scale_breaking : silu ((2 : ℝ) * 1) ≠ 2 * silu 1 := by
  intro h
  simp only [silu, mul_one] at h
  have hpos2 : (0 : ℝ) < 1 + Real.exp (-2) := by linarith [Real.exp_pos (-2)]
  have hpos1 : (0 : ℝ) < 1 + Real.exp (-1) := by linarith [Real.exp_pos (-1)]
  have hrew : (2 : ℝ) * (1 / (1 + Real.exp (-1))) = 2 / (1 + Real.exp (-1)) := by ring
  rw [hrew, div_eq_div_iff hpos2.ne' hpos1.ne'] at h
  have hexp : Real.exp (-2) = Real.exp (-1) := by linarith
  have heq : (-2 : ℝ) = -1 := Real.exp_injective hexp
  norm_num at heq

/-- Concrete `d = 1, m = 1` `SwiGLU` counterexample: scaling `W_gate` by `2` and `W_down` by `2⁻¹`
alters the network output at `x = ![1]`. -/
theorem swiglu_gate_scale_breaking :
    swiglu (!![(2 : ℝ)]) (!![(1 : ℝ)]) (!![(2⁻¹ : ℝ)]) ![1] ≠
      swiglu (!![(1 : ℝ)]) (!![(1 : ℝ)]) (!![(1 : ℝ)]) ![1] := by
  intro h
  have h0 := congr_fun h 0
  simp only [swiglu, Matrix.mulVec, dotProduct, Fin.sum_univ_one, Fin.isValue,
    Matrix.of_apply, Matrix.cons_val', Matrix.empty_val',
    Matrix.cons_val_fin_one, mul_one] at h0
  apply silu_scale_breaking
  rw [mul_one]
  linarith

/-- Transforming `(W_Q, W_K) ↦ ((P⁻¹)ᵀ W_Q, P W_K)` (`P ∈ GL(dk, ℝ)`) preserves `<Q_t, K_s>`. -/
theorem attention_qk_dot_invariance {d dk : ℕ}
    (P : (Matrix (Fin dk) (Fin dk) ℝ)ˣ)
    (W_Q W_K : Matrix (Fin dk) (Fin d) ℝ)
    (x_t x_s : Fin d → ℝ) :
    dotProduct (((P⁻¹).valᵀ * W_Q).mulVec x_t) ((P.val * W_K).mulVec x_s) =
      dotProduct (W_Q.mulVec x_t) (W_K.mulVec x_s) := by
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
      Matrix.dotProduct_mulVec, Matrix.mulVec_transpose,
      Matrix.vecMul_vecMul, Units.inv_mul, Matrix.vecMul_one]

/-- `QKᵀ` `GL(dk)` gauge invariance of `attentionScore`. -/
theorem attentionScore_qk_gauge_invariance {T d dk : ℕ}
    (P : (Matrix (Fin dk) (Fin dk) ℝ)ˣ)
    (W_Q W_K : Matrix (Fin dk) (Fin d) ℝ)
    (X : Fin T → Fin d → ℝ) (t s : Fin T) :
    attentionScore ((P⁻¹).valᵀ * W_Q) (P.val * W_K) X t s =
      attentionScore W_Q W_K X t s := by
  simp only [attentionScore, attention_qk_dot_invariance]

/-- `QKᵀ` `GL(dk)` gauge invariance of `attentionWeights`. -/
theorem attentionWeights_qk_gauge_invariance {T d dk : ℕ}
    (P : (Matrix (Fin dk) (Fin dk) ℝ)ˣ)
    (W_Q W_K : Matrix (Fin dk) (Fin d) ℝ)
    (X : Fin T → Fin d → ℝ) (t s : Fin T) :
    attentionWeights ((P⁻¹).valᵀ * W_Q) (P.val * W_K) X t s =
      attentionWeights W_Q W_K X t s := by
  simp only [attentionWeights, attentionScore_qk_gauge_invariance]

/-- `QKᵀ` `GL(dk)` gauge invariance of `attentionHead`. -/
theorem attentionHead_qk_gauge_invariance {T d dk dv : ℕ}
    (P : (Matrix (Fin dk) (Fin dk) ℝ)ˣ)
    (W_Q W_K : Matrix (Fin dk) (Fin d) ℝ)
    (W_V : Matrix (Fin dv) (Fin d) ℝ)
    (W_O : Matrix (Fin d) (Fin dv) ℝ)
    (X : Fin T → Fin d → ℝ) :
    attentionHead ((P⁻¹).valᵀ * W_Q) (P.val * W_K) W_V W_O X =
      attentionHead W_Q W_K W_V W_O X := by
  ext t i
  simp only [attentionHead, attentionWeights_qk_gauge_invariance]

/-- `VO` `GL(dv)` gauge invariance `(W_V, W_O) ↦ (R W_V, W_O R⁻¹)` of `attentionHead`. -/
theorem attentionHead_vo_gauge_invariance {T d dk dv : ℕ}
    (R : (Matrix (Fin dv) (Fin dv) ℝ)ˣ)
    (W_Q W_K : Matrix (Fin dk) (Fin d) ℝ)
    (W_V : Matrix (Fin dv) (Fin d) ℝ)
    (W_O : Matrix (Fin d) (Fin dv) ℝ)
    (X : Fin T → Fin d → ℝ) :
    attentionHead W_Q W_K (R.val * W_V) (W_O * (R⁻¹).val) X =
      attentionHead W_Q W_K W_V W_O X := by
  ext t i
  simp only [attentionHead]
  have hsum :
      (∑ s : Fin T, attentionWeights W_Q W_K X t s • (R.val * W_V).mulVec (X s)) =
        R.val.mulVec (∑ s : Fin T, attentionWeights W_Q W_K X t s • W_V.mulVec (X s)) := by
    rw [mulVec_sum]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [← Matrix.mulVec_mulVec, Matrix.mulVec_smul]
  rw [hsum, Matrix.mulVec_mulVec, Matrix.mul_assoc, Units.inv_mul, Matrix.mul_one]

/-- Joint `GL(dk) × GL(dv)` gauge invariance of unnormalized pre-`RoPE` bilinear `attentionHead`. -/
theorem attentionHead_gl_gauge_invariance {T d dk dv : ℕ}
    (P : (Matrix (Fin dk) (Fin dk) ℝ)ˣ)
    (R : (Matrix (Fin dv) (Fin dv) ℝ)ˣ)
    (W_Q W_K : Matrix (Fin dk) (Fin d) ℝ)
    (W_V : Matrix (Fin dv) (Fin d) ℝ)
    (W_O : Matrix (Fin d) (Fin dv) ℝ)
    (X : Fin T → Fin d → ℝ) :
    attentionHead ((P⁻¹).valᵀ * W_Q) (P.val * W_K) (R.val * W_V) (W_O * (R⁻¹).val) X =
      attentionHead W_Q W_K W_V W_O X := by
  rw [attentionHead_qk_gauge_invariance, attentionHead_vo_gauge_invariance]

/-- When the residual gate `alpha` is zero, `adaLNZeroBlock` reduces to the exact identity `x`. -/
theorem adaLNZeroBlock_zero_init {d : ℕ}
    (eps : ℝ) (gamma beta : Fin d → ℝ)
    (sublayer : (Fin d → ℝ) → (Fin d → ℝ))
    (x : Fin d → ℝ) :
    adaLNZeroBlock eps (fun _ => 0) gamma beta sublayer x = x := by
  ext i
  simp [adaLNZeroBlock]

/-! ## 3. `O(d)` Equivariance vs. Basis-Symmetry Breaking & Normalization Geometry -/

/-- Isotropic `RMSNorm` (`gamma = fun _ => c`) commutes with every orthogonal matrix `Qᵀ * Q = 1`. -/
theorem rmsNorm_isotropic_orthogonal_equivariant {d : ℕ}
    (eps c : ℝ) (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1) (x : Fin d → ℝ) :
    rmsNorm eps (fun _ => c) (Q.mulVec x) = Q.mulVec (rmsNorm eps (fun _ => c) x) := by
  have hnorm : (∑ j : Fin d, (Q.mulVec x j) ^ 2) = ∑ j : Fin d, (x j) ^ 2 :=
    normSq_orthogonal_invariant Q hQ x
  let s : ℝ := c / Real.sqrt ((∑ j : Fin d, (x j) ^ 2) / (d : ℝ) + eps)
  have hrhs : rmsNorm eps (fun _ => c) x = s • x := by
    ext i; simp only [rmsNorm, s, Pi.smul_apply, smul_eq_mul]; ring
  have hlhs : rmsNorm eps (fun _ => c) (Q.mulVec x) = s • Q.mulVec x := by
    ext i; simp only [rmsNorm, hnorm, s, Pi.smul_apply, smul_eq_mul]; ring
  rw [hlhs, hrhs, Matrix.mulVec_smul]

/-- Anisotropic `RMSNorm` gain `gamma = ![1, 2]` breaks `O(2)` equivariance under `rot45`. -/
theorem rmsNorm_anisotropic_breaks_orthogonal {eps : ℝ} (heps : 0 ≤ eps) :
    rmsNorm eps ![1, 2] (rot45.mulVec ![1, 0]) ≠
      rot45.mulVec (rmsNorm eps ![1, 2] ![1, 0]) := by
  intro h
  have hqx : rot45.mulVec ![(1 : ℝ), 0] = ![1 / Real.sqrt 2, 1 / Real.sqrt 2] := by
    ext i; fin_cases i <;> simp [rot45, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  have h1 := congr_fun h 1
  rw [hqx] at h1
  have hnorm_qx : (∑ j : Fin 2, (![1 / Real.sqrt 2, 1 / Real.sqrt 2] j) ^ 2) = 1 := by
    rw [← hqx]
    have := normSq_orthogonal_invariant rot45 rot45_transpose_mul_self ![1, 0]
    simpa [normSq, Fin.sum_univ_two] using this
  have hnorm_x : (∑ j : Fin 2, (![(1 : ℝ), 0] j) ^ 2) = 1 := by
    simp [Fin.sum_univ_two]
  have hlhs : rmsNorm eps ![1, 2] ![1 / Real.sqrt 2, 1 / Real.sqrt 2] 1 =
      2 * ((1 / Real.sqrt 2) / Real.sqrt (1 / 2 + eps)) := by
    unfold rmsNorm; rw [hnorm_qx]; simp
  have hrhs : (rot45.mulVec (rmsNorm eps ![1, 2] ![1, 0])) 1 =
      (1 / Real.sqrt 2) / Real.sqrt (1 / 2 + eps) := by
    simp only [rmsNorm, hnorm_x, rot45, Matrix.mulVec, dotProduct, Fin.sum_univ_two,
      Fin.isValue, Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.empty_val',
      Matrix.cons_val_fin_one, Matrix.cons_val_one, Nat.cast_ofNat, zero_div, mul_zero, add_zero]
    ring
  rw [hlhs, hrhs] at h1
  have hs_pos : (0 : ℝ) < 1 / Real.sqrt 2 :=
    div_pos one_pos (Real.sqrt_pos.mpr (by norm_num))
  have hr_pos : (0 : ℝ) < Real.sqrt (1 / 2 + eps) := Real.sqrt_pos.mpr (by linarith)
  have hquot_pos : (0 : ℝ) < (1 / Real.sqrt 2) / Real.sqrt (1 / 2 + eps) :=
    div_pos hs_pos hr_pos
  linarith

/-- Coordinate `ℓ₄` fourth-moment functional `∑ i, (x i)⁴`. -/
def l4Moment {d : ℕ} (x : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, (x i) ^ 4

/-- Coordinate `ℓ₄` fourth moment is invariant under hyperoctahedral signed permutations `B_d`. -/
theorem l4Moment_signedPerm_invariant {d : ℕ}
    (σ : Equiv.Perm (Fin d)) (s : Fin d → ℝ)
    (hs : ∀ i, s i = 1 ∨ s i = -1) (x : Fin d → ℝ) :
    l4Moment (fun i => s i * x (σ i)) = l4Moment x := by
  simp only [l4Moment]
  have hpow : ∀ i, (s i * x (σ i)) ^ 4 = (x (σ i)) ^ 4 := by
    intro i
    rcases hs i with h1 | hm1
    · rw [h1, one_mul]
    · rw [hm1]; ring
  simp_rw [hpow]
  exact Equiv.sum_comp σ (fun i => (x i) ^ 4)

/-- Coordinate `ℓ₄` fourth moment breaks `O(2)` orthogonal invariance under `rot45`. -/
theorem l4Moment_breaks_orthogonal :
    l4Moment (rot45.mulVec ![1, 0]) ≠ l4Moment ![1, 0] := by
  have hqx : rot45.mulVec ![(1 : ℝ), 0] = ![1 / Real.sqrt 2, 1 / Real.sqrt 2] := by
    ext i; fin_cases i <;> simp [rot45, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  have hs4 : (1 / Real.sqrt 2 : ℝ) ^ 4 = 1 / 4 := by
    have hs2 : (1 / Real.sqrt 2 : ℝ) ^ 2 = 1 / 2 := by simpa [sq] using inv_sqrt_two_sq
    calc
      (1 / Real.sqrt 2 : ℝ) ^ 4 = ((1 / Real.sqrt 2 : ℝ) ^ 2) ^ 2 := by ring
      _ = (1 / 2 : ℝ) ^ 2 := by rw [hs2]
      _ = 1 / 4 := by norm_num
  rw [hqx]
  simp only [l4Moment, Fin.sum_univ_two, Fin.isValue, Matrix.cons_val_zero,
    Matrix.cons_val_one, Matrix.cons_val_fin_one, hs4]
  norm_num

/-- Diagonal entrywise Adam-style preconditioning map `g_i ↦ g_i / √(g_i² + eps)`. -/
def adamPrecond {d : ℕ} (eps : ℝ) (g : Fin d → ℝ) : Fin d → ℝ :=
  fun i => g i / Real.sqrt ((g i) ^ 2 + eps)

/-- Diagonal Adam preconditioning commutes with signed coordinate permutations `B_d`. -/
theorem adamPrecond_signedPerm_equivariant {d : ℕ}
    (eps : ℝ) (σ : Equiv.Perm (Fin d)) (s : Fin d → ℝ)
    (hs : ∀ i, s i = 1 ∨ s i = -1) (g : Fin d → ℝ) :
    adamPrecond eps (fun i => s i * g (σ i)) =
      fun i => s i * adamPrecond eps g (σ i) := by
  ext i
  simp only [adamPrecond]
  have hsq : (s i * g (σ i)) ^ 2 = (g (σ i)) ^ 2 := by
    rcases hs i with h1 | hm1
    · rw [h1]; ring
    · rw [hm1]; ring
  rw [hsq, mul_div_assoc]

/-- Diagonal Adam preconditioning breaks `O(2)` equivariance under `rot45`. -/
theorem adamPrecond_breaks_orthogonal {eps : ℝ} (heps : 0 ≤ eps) :
    adamPrecond eps (rot45.mulVec ![1, 0]) ≠
      rot45.mulVec (adamPrecond eps ![1, 0]) := by
  intro h
  have h0 := congr_fun h 0
  have hqx : rot45.mulVec ![(1 : ℝ), 0] = ![1 / Real.sqrt 2, 1 / Real.sqrt 2] := by
    ext i; fin_cases i <;> simp [rot45, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  have hs2 : (1 / Real.sqrt 2 : ℝ) ^ 2 = 1 / 2 := by simpa [sq] using inv_sqrt_two_sq
  rw [hqx] at h0
  simp only [adamPrecond, rot45, Matrix.mulVec, dotProduct, Fin.sum_univ_two, Fin.isValue,
    Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.empty_val',
    Matrix.cons_val_fin_one, Matrix.cons_val_one, hs2, one_pow, zero_pow (by decide : 2 ≠ 0),
    zero_add, zero_div, mul_zero, add_zero] at h0
  have hs_pos : (0 : ℝ) < 1 / Real.sqrt 2 :=
    div_pos one_pos (Real.sqrt_pos.mpr (by norm_num))
  have hr1_pos : (0 : ℝ) < Real.sqrt (1 / 2 + eps) := Real.sqrt_pos.mpr (by linarith)
  have hr2_pos : (0 : ℝ) < Real.sqrt (1 + eps) := Real.sqrt_pos.mpr (by linarith)
  have hrew : (1 / Real.sqrt 2) * (1 / Real.sqrt (1 + eps)) =
      (1 / Real.sqrt 2) / Real.sqrt (1 + eps) := by ring
  rw [hrew, div_eq_div_iff hr1_pos.ne' hr2_pos.ne'] at h0
  have hsqrt_eq : Real.sqrt (1 / 2 + eps) = Real.sqrt (1 + eps) := by nlinarith [hs_pos]
  have hsq_eq : (1 / 2 + eps : ℝ) = 1 + eps := by
    calc
      1 / 2 + eps = (Real.sqrt (1 / 2 + eps)) ^ 2 := (Real.sq_sqrt (by linarith)).symm
      _ = (Real.sqrt (1 + eps)) ^ 2 := by rw [hsqrt_eq]
      _ = 1 + eps := Real.sq_sqrt (by linarith)
  linarith

/-- Existential form of diagonal `Adam` `O(2)` non-equivariance. -/
theorem exists_orthogonal_adam_noncommuting {eps : ℝ} (heps : 0 ≤ eps) :
    ∃ (Q : Matrix (Fin 2) (Fin 2) ℝ) (g : Fin 2 → ℝ),
      Qᵀ * Q = 1 ∧ adamPrecond eps (Q.mulVec g) ≠ Q.mulVec (adamPrecond eps g) :=
  ⟨rot45, ![1, 0], rot45_transpose_mul_self, adamPrecond_breaks_orthogonal heps⟩

/-- Hyperspherical radial `RMS` projection clamps `normSq (rmsSphereProject x) = d` identically. -/
theorem hypersphere_rmsnorm_exact_energy_clamp {d : ℕ}
    (x : Fin d → ℝ) (hx : 0 < normSq x) :
    normSq (rmsSphereProject x) = (d : ℝ) := by
  have hd_nn : (0 : ℝ) ≤ (d : ℝ) / normSq x := div_nonneg (Nat.cast_nonneg d) (le_of_lt hx)
  have hsq : (Real.sqrt ((d : ℝ) / normSq x)) ^ 2 = (d : ℝ) / normSq x := Real.sq_sqrt hd_nn
  have hscale :
      normSq (rmsSphereProject x) = (Real.sqrt ((d : ℝ) / normSq x)) ^ 2 * normSq x := by
    unfold rmsSphereProject normSq
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Pi.smul_apply, smul_eq_mul]
    ring
  rw [hscale, hsq, div_mul_cancel₀ _ (ne_of_gt hx)]

/-- Euclidean `Peri-Norm` without radial state projection grows quadratically `normSq x₀ + r² α² d`
under coherent orthogonal updates `u`. -/
theorem perinorm_coherent_euclidean_quadratic_growth {d : ℕ}
    (x₀ u : Fin d → ℝ) (α : ℝ) (r : ℕ)
    (hu : normSq u = (d : ℝ))
    (horth : dotProduct x₀ u = 0) :
    normSq (x₀ + ((r : ℝ) * α) • u) = normSq x₀ + (r : ℝ) ^ 2 * α ^ 2 * (d : ℝ) := by
  have hexp :
      normSq (x₀ + ((r : ℝ) * α) • u) =
        normSq x₀ + ((r : ℝ) * α) ^ 2 * normSq u := by
    simpa [one_pow, one_mul, one_smul] using normSq_smul_add_orth x₀ u 1 ((r : ℝ) * α) horth
  rw [hexp, hu]
  ring

/-! ## 4. External Group Invariance vs. Internal Gauge Absorption & Bias–Variance Crossover -/

/-- **External Symmetry Bias vs. Internal Gauge Absorption & Sample-Size Crossover**:
1. Any invertible representation transform `x ↦ M x` (`M_inv * M = 1`) before an unconstrained
   linear map `W` is absorbed via `(W * M_inv) *ᵥ (M *ᵥ x) = W *ᵥ x` with zero approximation bias.
2. By contrast, forcing a readout `f : (Fin d → ℝ) → ℝ` to be strictly `G`-invariant (`f (R *ᵥ x) = f x`)
   when target labels differ across the orbit (`y₁ ≠ y₂`) incurs a positive irreducible orbit-average
   squared error `(f x - y₁)² + (f (R *ᵥ x) - y₂)² ≥ (y₁ - y₂)² / 2 > 0`.
3. Under bias–variance risk `C / n + ε_sq`, hard-coded external invariance (`C_eq / n + ε_sq`) beats
   unconstrained learning (`C_full / n`) if and only if `n * ε_sq < C_full - C_eq`. -/
theorem gdl_external_vs_internal_gauge_absorption_and_sample_crossover {d m : ℕ}
    (W : Matrix (Fin m) (Fin d) ℝ) (M M_inv R : Matrix (Fin d) (Fin d) ℝ)
    (x : Fin d → ℝ) (hMinv : M_inv * M = 1)
    (f : (Fin d → ℝ) → ℝ) (hInv : f (R *ᵥ x) = f x)
    (y₁ y₂ : ℝ) (hy : y₁ ≠ y₂)
    (C_eq C_full ε_sq n : ℝ) (hn : 0 < n) :
    ((W * M_inv) *ᵥ (M *ᵥ x) = W *ᵥ x) ∧
    ((y₁ - y₂) ^ 2 / 2 ≤ (f x - y₁) ^ 2 + (f (R *ᵥ x) - y₂) ^ 2 ∧
      0 < (f x - y₁) ^ 2 + (f (R *ᵥ x) - y₂) ^ 2) ∧
    (C_eq / n + ε_sq < C_full / n ↔ n * ε_sq < C_full - C_eq) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, hMinv, Matrix.mul_one]
  · rw [hInv]
    have hid :
        ((f x - y₁) ^ 2 + (f x - y₂) ^ 2) - (y₁ - y₂) ^ 2 / 2 =
          2 * (f x - (y₁ + y₂) / 2) ^ 2 := by ring
    have hge : (y₁ - y₂) ^ 2 / 2 ≤ (f x - y₁) ^ 2 + (f x - y₂) ^ 2 := by
      linarith [sq_nonneg (f x - (y₁ + y₂) / 2)]
    have hpos : 0 < (y₁ - y₂) ^ 2 / 2 := div_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr hy)) two_pos
    exact ⟨hge, lt_of_lt_of_le hpos hge⟩
  · have hn_ne : n ≠ 0 := ne_of_gt hn
    constructor
    · intro hlt
      have hmul := mul_lt_mul_of_pos_left hlt hn
      have h1 : n * (C_eq / n + ε_sq) = C_eq + n * ε_sq := by field_simp [hn_ne]
      have h2 : n * (C_full / n) = C_full := by field_simp [hn_ne]
      linarith
    · intro hlt
      have hdiv := div_lt_div_of_pos_right (by linarith : C_eq + n * ε_sq < C_full) hn
      have hsplit : (C_eq + n * ε_sq) / n = C_eq / n + ε_sq := by field_simp [hn_ne]
      linarith

end

end Conserver
