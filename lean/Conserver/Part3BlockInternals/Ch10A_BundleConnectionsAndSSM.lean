import Conserver.Core.NeuralPrimitives
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic

/-!
# Unified Bundle Connections, Non-Abelian `Spin(4)` Transport, & SSM Taxonomy

**Monograph Alignment**: Chapter 10 (*Positional Transport, Single-Cache Latent Attention, and Infinite Memory*,
`ch10_attention_and_memory.tex`, §10.1, §10.3, §10.5)
**Python Counterpart**: `conserver/geometric_positions.py` (`BandedRotaryEmbedding`,
`apply_banded_rope`, `Spin4Connection`)

## Pedagogical Overview
1. **Unified Bundle Connections**:
   - `Sinusoidal` additive encodings inject cross-term noise `⟨x_i, p_j⟩ + ⟨p_i, x_j⟩`;
   - `ALiBi` / `xPos` implement flat conformal `ℝ_{log Z}` additive log-decay (avoiding multiplicative
     negative-score inversion);
   - `RoPE` implements flat abelian `SO(2)^{d/2}` holonomy (requiring `mod 2π` reduction for bounded
     ULP error across unbounded context);
   - Curved non-abelian `O(d)` / `Spin(4)` quaternion parallel transport breaks `SO(2)` commutativity
     and evaluates in `O(log T)` associative prefix-scan tree depth.
2. **SSM Operator Taxonomy & Finite-State Recall Ceilings**:
   Positive diagonal SSMs (`Mamba-2`/`GLA`) cannot track any nontrivial cycle; planar rotary SSMs
   (`Mamba-3`) commute on non-abelian word pairs; `β = 2` Householder reflections (`GatedDeltaNet`)
   generate `D₃ ≅ S₃`; ZOH/Ito step coupling governs horizon extrapolation; and Pigeonhole/rank
   ceilings prove why fixed-state models cannot replace random-access KV memory once novel facts
   exceed state capacity.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Unified Bundle Connections & Non-Abelian `O(d)` / `Spin(4)` Transport -/

/-- Unified Bundle Connection theorem covering Sinusoidal cross-terms, `RoPE` `SO(2)` relative-shift
holonomy, `ALiBi` additive log-decay, `xPos` inverse-scale growth, and curved non-abelian `O(d)`
parallel transport. -/
theorem bundle_connection_unifies_rope_alibi_xpos_sinusoidal_and_curved_od_transport {d : ℕ}
    (x_i p_i x_j p_j q k : Fin d → ℝ)
    (m t_j t_k t_i γ : ℝ) (t_step : ℕ)
    (hγ₀ : 0 < γ) (hγ₁ : γ < 1) (ht : 1 ≤ t_step)
    (Q₀ H₁ H₂ : Matrix (Fin d) (Fin d) ℝ)
    (hQ₀ : Q₀ * Q₀ᵀ = 1) (hH₁ : H₁ * H₁ᵀ = 1) (hH₂ : H₂ * H₂ᵀ = 1) :
    let Q₂ : Matrix (Fin d) (Fin d) ℝ := H₂ * (H₁ * Q₀)
    (dotProduct (x_i + p_i) (x_j + p_j) - (dotProduct x_i x_j + dotProduct p_i p_j) =
      dotProduct x_i p_j + dotProduct p_i x_j) ∧
    ((ropeMat2 t_i)ᵀ * ropeMat2 t_j = ropeMat2 (t_j - t_i) ∧
      (-m * (t_i - t_k)) + (-m * (t_k - t_j)) = -m * (t_i - t_j)) ∧
    (swap01Mat3 * swap12Mat3 ≠ swap12Mat3 * swap01Mat3 ∧
      dotProduct (Q₂ᵀ *ᵥ q) (Q₀ᵀ *ᵥ k) = dotProduct q ((H₂ * H₁) *ᵥ k) ∧
      normSq (Q₂ᵀ *ᵥ q) = normSq q ∧
      1 < (1 / γ) ^ t_step) := by
  dsimp only
  have hrope_rel : (ropeMat2 t_i)ᵀ * ropeMat2 t_j = ropeMat2 (t_j - t_i) := by
    ext r c; fin_cases r <;> fin_cases c <;>
      simp [ropeMat2, Matrix.mul_apply, Fin.sum_univ_two, Real.cos_sub, Real.sin_sub] <;> ring
  have hQ₂_orth : (H₂ * (H₁ * Q₀)) * (H₂ * (H₁ * Q₀))ᵀ = 1 := by
    calc
      (H₂ * (H₁ * Q₀)) * (H₂ * (H₁ * Q₀))ᵀ
          = H₂ * ((H₁ * Q₀) * (Q₀ᵀ * H₁ᵀ)) * H₂ᵀ := by simp only [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = H₂ * (H₁ * (Q₀ * Q₀ᵀ) * H₁ᵀ) * H₂ᵀ := by simp only [Matrix.mul_assoc]
      _ = H₂ * (H₁ * H₁ᵀ) * H₂ᵀ := by rw [hQ₀, Matrix.mul_one]
      _ = H₂ * H₂ᵀ := by rw [hH₁, Matrix.mul_one]
      _ = 1 := hH₂
  refine ⟨by rw [add_dotProduct, dotProduct_add, dotProduct_add]; ring,
    ⟨hrope_rel, by ring⟩, ⟨?_, ?_, ?_, one_lt_pow₀ ((one_lt_div hγ₀).mpr hγ₁) (by omega)⟩⟩
  · intro heq
    have h02 := congr_fun (congr_fun heq 0) 2
    simp [swap01Mat3, swap12Mat3, Matrix.mul_apply, Fin.sum_univ_three] at h02
  · rw [Matrix.mulVec_transpose, ← Matrix.dotProduct_mulVec, Matrix.mulVec_mulVec]
    have hprod : (H₂ * (H₁ * Q₀)) * Q₀ᵀ = H₂ * H₁ := by
      calc (H₂ * (H₁ * Q₀)) * Q₀ᵀ = (H₂ * H₁) * (Q₀ * Q₀ᵀ) := by simp only [Matrix.mul_assoc]
        _ = H₂ * H₁ := by rw [hQ₀, Matrix.mul_one]
    rw [hprod]
  · rw [normSq_eq_dotProduct, normSq_eq_dotProduct, Matrix.dotProduct_mulVec,
      ← Matrix.mulVec_transpose, Matrix.transpose_transpose, Matrix.mulVec_mulVec,
      hQ₂_orth, Matrix.one_mulVec]

/-- Compact `SO(2)` `RoPE` torus aliasing at `Λ = 2π / ω` vs. `[0, π / ω]` injectivity. -/
theorem compact_rope_torus_aliasing_vs_window_injectivity
    (ω t Δ₁ Δ₂ : ℝ) (hω : 0 < ω)
    (hΔ₁ : 0 ≤ Δ₁) (hΔ_lt : Δ₁ < Δ₂) (hΔ₂ : Δ₂ ≤ Real.pi / ω) :
    let Λ := 2 * Real.pi / ω
    (0 < Λ ∧ ropeMat2 ((t + Λ) * ω) = ropeMat2 (t * ω)) ∧
    ((ropeMat2 (Δ₂ * ω)) 0 0 < (ropeMat2 (Δ₁ * ω)) 0 0 ∧
      ropeMat2 (Δ₁ * ω) ≠ ropeMat2 (Δ₂ * ω)) := by
  dsimp only
  have hω_ne : ω ≠ 0 := ne_of_gt hω
  have hΛ_pos : 0 < 2 * Real.pi / ω := div_pos (by positivity) hω
  have hmul_period : (t + 2 * Real.pi / ω) * ω = t * ω + 2 * Real.pi := by field_simp [hω_ne]
  have halias : ropeMat2 ((t + 2 * Real.pi / ω) * ω) = ropeMat2 (t * ω) := by
    rw [hmul_period]; ext i j; fin_cases i <;> fin_cases j <;>
      simp [ropeMat2, Real.cos_add_two_pi, Real.sin_add_two_pi]
  have h1_mem : Δ₁ * ω ∈ Set.Icc (0 : ℝ) Real.pi := by
    refine ⟨mul_nonneg hΔ₁ (le_of_lt hω), ?_⟩
    calc Δ₁ * ω ≤ Δ₂ * ω := mul_le_mul_of_nonneg_right (le_of_lt hΔ_lt) (le_of_lt hω)
      _ ≤ (Real.pi / ω) * ω := mul_le_mul_of_nonneg_right hΔ₂ (le_of_lt hω)
      _ = Real.pi := div_mul_cancel₀ Real.pi hω_ne
  have h2_mem : Δ₂ * ω ∈ Set.Icc (0 : ℝ) Real.pi := by
    refine ⟨mul_nonneg (le_trans hΔ₁ (le_of_lt hΔ_lt)) (le_of_lt hω), ?_⟩
    calc Δ₂ * ω ≤ (Real.pi / ω) * ω := mul_le_mul_of_nonneg_right hΔ₂ (le_of_lt hω)
      _ = Real.pi := div_mul_cancel₀ Real.pi hω_ne
  have hcos_lt : Real.cos (Δ₂ * ω) < Real.cos (Δ₁ * ω) :=
    Real.strictAntiOn_cos h1_mem h2_mem (mul_lt_mul_of_pos_right hΔ_lt hω)
  have hentry_lt : (ropeMat2 (Δ₂ * ω)) 0 0 < (ropeMat2 (Δ₁ * ω)) 0 0 := by simpa [ropeMat2] using hcos_lt
  exact ⟨⟨hΛ_pos, halias⟩, ⟨hentry_lt, fun heq => lt_irrefl _ (heq ▸ hentry_lt)⟩⟩

/-- Contractive conformal semigroup `γ • ropeMat2` breaks wrap-around torus aliasing. -/
theorem dissipative_conformal_position_decay_kills_wraparound
    (ω t γ : ℝ) (hω : 0 < ω) (hγ_pos : 0 < γ) (hγ_lt : γ < 1)
    (x : Fin 2 → ℝ) (hx : 0 < normSq x) :
    let Λ := 2 * Real.pi / ω
    let y_base := ropeMat2 (t * ω) *ᵥ x
    let y_wrap := (γ • ropeMat2 ((t + Λ) * ω)) *ᵥ x
    normSq y_wrap = γ ^ 2 * normSq y_base ∧ normSq y_wrap < normSq y_base ∧ y_wrap ≠ y_base := by
  dsimp only
  have hω_ne : ω ≠ 0 := ne_of_gt hω
  have halias : ropeMat2 ((t + 2 * Real.pi / ω) * ω) = ropeMat2 (t * ω) := by
    rw [show (t + 2 * Real.pi / ω) * ω = t * ω + 2 * Real.pi by field_simp [hω_ne]]
    ext i j; fin_cases i <;> fin_cases j <;> simp [ropeMat2, Real.cos_add_two_pi, Real.sin_add_two_pi]
  rw [halias, Matrix.smul_mulVec]
  have hbase_norm : normSq (ropeMat2 (t * ω) *ᵥ x) = normSq x := by
    unfold normSq ropeMat2
    simp only [Fin.sum_univ_two, Matrix.mulVec, dotProduct, Matrix.of_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one]
    nlinarith [Real.cos_sq_add_sin_sq (t * ω), sq_nonneg (x 0), sq_nonneg (x 1)]
  have hsmul : normSq (γ • (ropeMat2 (t * ω) *ᵥ x)) = γ ^ 2 * normSq (ropeMat2 (t * ω) *ᵥ x) := by
    unfold normSq; simp only [Fin.sum_univ_two, Pi.smul_apply, smul_eq_mul]; ring
  have hbase_pos : 0 < normSq (ropeMat2 (t * ω) *ᵥ x) := by rwa [hbase_norm]
  have hlt : normSq (γ • (ropeMat2 (t * ω) *ᵥ x)) < normSq (ropeMat2 (t * ω) *ᵥ x) := by
    rw [hsmul]; nlinarith [mul_lt_mul_of_pos_right (by nlinarith : γ ^ 2 < 1) hbase_pos]
  exact ⟨hsmul, hlt, fun heq => lt_irrefl _ (heq ▸ hlt)⟩

/-- Multiplicative conformal score inversion on negative scores vs. additive log-decay exactness. -/
theorem multiplicative_conformal_score_inversion_vs_additive_log_decay_exactness
    (s_far s_near α_far γ s : ℝ) (d : ℕ) (d₁ d₂ d_near d_far : ℝ)
    (hs_lt : s_far < s_near) (hs_near_neg : s_near < 0)
    (hα_lt : α_far < s_near / s_far)
    (hγ_pos : 0 < γ) (hγ_lt1 : γ < 1)
    (hd_lt : d₁ < d₂) (hd_le : d_near ≤ d_far) :
    (s_near < α_far * s_far ∧ Real.exp s_near < Real.exp (α_far * s_far)) ∧
    (Real.exp (s + (d : ℝ) * Real.log γ) = γ ^ d * Real.exp s) ∧
    (s + d₂ * Real.log γ < s + d₁ * Real.log γ) ∧
    (s_far + d_far * Real.log γ < s_near + d_near * Real.log γ) := by
  have hs_far_neg : s_far < 0 := lt_trans hs_lt hs_near_neg
  have hinv : s_near < α_far * s_far := by
    have hm := mul_lt_mul_of_neg_right hα_lt hs_far_neg
    rwa [div_mul_cancel₀ _ (ne_of_lt hs_far_neg)] at hm
  have hboltz : Real.exp (s + (d : ℝ) * Real.log γ) = γ ^ d * Real.exp s := by
    rw [Real.exp_add, Real.exp_natCast_mul, Real.exp_log hγ_pos, mul_comm]
  have hlog_neg : Real.log γ < 0 := Real.log_neg hγ_pos hγ_lt1
  exact ⟨⟨hinv, Real.exp_lt_exp.mpr hinv⟩, hboltz,
    by linarith [mul_lt_mul_of_neg_right hd_lt hlog_neg],
    by linarith [mul_le_mul_of_nonpos_right hd_le (le_of_lt hlog_neg)]⟩

/-- Large-position float ULP phase error vs. `mod 2π` angle reduction: reducing `t * ω` by an
integer multiple `k` of `2π` into `θ_mod = t * ω - k * (2π) ∈ [-π, π]` preserves the exact
`ropeMat2` rotation while bounding the floating-point argument ULP scale at `π * u_mach < u_mach * |t * ω|`. -/
theorem rope_large_position_float_ulp_phase_error_vs_modular_two_pi_reduction
    (t ω u_mach : ℝ) (k : ℤ)
    (hu : 0 < u_mach) (htω : Real.pi < |t * ω|)
    (hmod : |t * ω - (k : ℝ) * (2 * Real.pi)| ≤ Real.pi) :
    let θ_mod := t * ω - (k : ℝ) * (2 * Real.pi)
    (ropeMat2 θ_mod = ropeMat2 (t * ω)) ∧
    (u_mach * |θ_mod| ≤ Real.pi * u_mach ∧ Real.pi * u_mach < u_mach * |t * ω|) := by
  dsimp only
  have hstep_pos : ∀ α : ℝ, ropeMat2 (α + 2 * Real.pi) = ropeMat2 α := fun α => by
    ext i j; fin_cases i <;> fin_cases j <;> simp [ropeMat2, Real.cos_add_two_pi, Real.sin_add_two_pi]
  have hstep_neg : ∀ α : ℝ, ropeMat2 (α - 2 * Real.pi) = ropeMat2 α := fun α => by
    have h := (hstep_pos (α - 2 * Real.pi)).symm
    rwa [show α - 2 * Real.pi + 2 * Real.pi = α by ring] at h
  have hper_nat : ∀ n : ℕ, ∀ α : ℝ,
      ropeMat2 (α - (n : ℝ) * (2 * Real.pi)) = ropeMat2 α ∧
      ropeMat2 (α + (n : ℝ) * (2 * Real.pi)) = ropeMat2 α := by
    intro n; induction n with
    | zero => intro α; simp
    | succ m ih =>
        intro α
        have hs1 : α - ((m + 1 : ℕ) : ℝ) * (2 * Real.pi) =
            (α - (m : ℝ) * (2 * Real.pi)) - 2 * Real.pi := by push_cast; ring
        have hs2 : α + ((m + 1 : ℕ) : ℝ) * (2 * Real.pi) =
            (α + (m : ℝ) * (2 * Real.pi)) + 2 * Real.pi := by push_cast; ring
        exact ⟨by rw [hs1, hstep_neg, (ih α).1], by rw [hs2, hstep_pos, (ih α).2]⟩
  have hper_k : ropeMat2 (t * ω - (k : ℝ) * (2 * Real.pi)) = ropeMat2 (t * ω) := by
    cases k with
    | ofNat n => simpa using (hper_nat n (t * ω)).1
    | negSucc n =>
        rw [show t * ω - ((Int.negSucc n : ℤ) : ℝ) * (2 * Real.pi) =
          t * ω + ((n + 1 : ℕ) : ℝ) * (2 * Real.pi) by push_cast; ring]
        exact (hper_nat (n + 1) (t * ω)).2
  exact ⟨hper_k, by nlinarith, by nlinarith⟩

/-- `Spin(4) ≅ SU(2)_L × SU(2)_R` quaternion-pair exact `SO(4)` isometry & `O(log T)` tree-scan drift. -/
theorem spin4_isoclinic_quaternion_pair_exact_so4_isometry_and_tree_drift_bound
    (qL qR_bar q₂ q₁ x : Fin 4 → ℝ)
    (hqL : normSq qL = 1) (hqR : normSq qR_bar = 1)
    (L_tree T_seq : ℕ) (ε : ℝ) (hLT : L_tree < T_seq) (hε : 0 < ε) :
    (normSq (quatMul4 qL (quatMul4 x qR_bar)) = normSq x) ∧
    (quatMul4 (quatMul4 q₂ q₁) x = quatMul4 q₂ (quatMul4 q₁ x)) ∧
    ((L_tree : ℝ) * ε < (T_seq : ℝ) * ε) := by
  have hmul_norm : ∀ u v : Fin 4 → ℝ, normSq (quatMul4 u v) = normSq u * normSq v := by
    intro u v; simp [normSq, quatMul4, Fin.sum_univ_four]; ring
  refine ⟨by rw [hmul_norm, hmul_norm, hqL, hqR, mul_one, one_mul], ?_,
    mul_lt_mul_of_pos_right (Nat.cast_lt.mpr hLT) hε⟩
  ext i; fin_cases i <;> simp [quatMul4] <;> ring

/-! ## 2. Sequence-Time SSM Operator Taxonomy, Horizon Coupling, & Recall Ceilings -/

/-- Planar rotary SSMs (`Mamba-3`) cannot distinguish non-commuting 2-symbol words `(g₁, g₂)` vs. `(g₂, g₁)`. -/
theorem planar_rotary_nonabelian_word_indistinguishability
    {G Y : Type*} {m : ℕ}
    (c s : G → Fin m → ℝ)
    (X₀ : Fin m → Fin 2 → ℝ)
    (readout : (Fin m → Fin 2 → ℝ) → Y)
    (g₁ g₂ : G) :
    readout (blockDiagPlanarRot (c g₁) (s g₁) (blockDiagPlanarRot (c g₂) (s g₂) X₀)) =
      readout (blockDiagPlanarRot (c g₂) (s g₂) (blockDiagPlanarRot (c g₁) (s g₁) X₀)) := by
  rw [blockDiagPlanarRot_comm]

/-- Positive diagonal SSMs (`0 < a i`) cannot realize any minimal-period-`≥ 2` cycle. -/
theorem positive_diagonal_ssm_no_nontrivial_cycle {d : ℕ}
    (a x : Fin d → ℝ) (m : ℕ) (hm : 1 ≤ m)
    (ha : ∀ i, 0 < a i)
    (hperiod : (fun i => (a i) ^ m * x i) = x) :
    (fun i => a i * x i) = x := by
  ext i
  have hi : (a i) ^ m * x i = x i := congr_fun hperiod i
  by_cases hx : x i = 0
  · simp [hx]
  · have hpow1 : (a i) ^ m = 1 := mul_right_cancel₀ hx (by simpa [one_mul] using hi)
    have ha1 : a i = 1 := by
      by_contra hne
      rcases lt_or_gt_of_ne hne with hlt | hgt
      · linarith [pow_lt_one₀ (le_of_lt (ha i)) hlt (by omega : m ≠ 0)]
      · linarith [one_lt_pow₀ hgt (by omega : m ≠ 0)]
    simp [ha1]

/-- Iterated Householder key-projection recurrence `⟨k, H_{β,k}^[m] x⟩ = (1 - β)^m ⟨k, x⟩`. -/
theorem householder_dot_iter {d : ℕ}
    (β : ℝ) (k : Fin d → ℝ) (hk : normSq k = 1) (m : ℕ) (x : Fin d → ℝ) :
    dotProduct k ((householderStep β k)^[m] x) = (1 - β) ^ m * dotProduct k x ∧
    (0 < β → β < 1 → 1 ≤ m → 0 < (1 - β) ^ m ∧ (1 - β) ^ m < 1) := by
  have hk_dot : dotProduct k k = 1 := by rw [← normSq_eq_dotProduct]; exact hk
  have h1 : ∀ y : Fin d → ℝ, dotProduct k (householderStep β k y) = (1 - β) * dotProduct k y := by
    intro y; set s := dotProduct k y
    change ∑ i : Fin d, k i * (y i - β * s * k i) = (1 - β) * s
    have hsp : ∑ i : Fin d, k i * (y i - β * s * k i) =
        (∑ i : Fin d, k i * y i) - β * s * (∑ i : Fin d, k i * k i) := by
      simp only [Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [hsp]; change s - β * s * dotProduct k k = (1 - β) * s; rw [hk_dot]; ring
  refine ⟨?_, fun hβ0 hβ1 hm => ⟨pow_pos (by linarith) m, pow_lt_one₀ (by linarith) (by linarith) (by omega)⟩⟩
  induction m generalizing x with
  | zero => simp
  | succ n ih => rw [Function.iterate_succ_apply, ih (householderStep β k x), h1 x]; ring

/-- At `β = 2`, `householderStep 2 k` is an involutive `O(d)` isometry flipping `k ↦ -k`. -/
theorem householder_neg_eigval_parity_and_isometry {d : ℕ}
    (k : Fin d → ℝ) (hk_unit : normSq k = 1) (hk_ne : k ≠ 0) :
    (∀ x : Fin d → ℝ, normSq (householderStep 2 k x) = normSq x) ∧
    (∀ x : Fin d → ℝ, householderStep 2 k (householderStep 2 k x) = x) ∧
    householderStep 2 k k = -k ∧
    householderStep 2 k k ≠ k ∧
    (∀ β : ℝ, β < 1 → 0 < 1 - β ∧ householderStep β k k = (1 - β) • k) := by
  have hk_dot : dotProduct k k = 1 := by rw [← normSq_eq_dotProduct]; exact hk_unit
  have hdot_step : ∀ β : ℝ, ∀ x : Fin d → ℝ,
      dotProduct k (householderStep β k x) = (1 - β) * dotProduct k x := by
    intro β x
    simpa using (householder_dot_iter β k hk_unit 1 x).1
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro x
    set s := dotProduct k x
    change (∑ i : Fin d, (x i - 2 * s * k i) ^ 2) = ∑ i : Fin d, (x i) ^ 2
    have hexp : ∑ i : Fin d, (x i - 2 * s * k i) ^ 2 =
        (∑ i : Fin d, (x i) ^ 2) - 4 * s * (∑ i : Fin d, k i * x i) +
          4 * s ^ 2 * (∑ i : Fin d, k i * k i) := by
      simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [hexp]
    change (∑ i : Fin d, (x i) ^ 2) - 4 * s * s + 4 * s ^ 2 * dotProduct k k = _
    rw [hk_dot]; ring
  · intro x
    have hd2 := hdot_step 2 x
    unfold householderStep
    change (x - (2 * dotProduct k x) • k) - (2 * dotProduct k (householderStep 2 k x)) • k = x
    rw [hd2]; ext i; simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
  · unfold householderStep; rw [hk_dot]; ext i; simp [Pi.smul_apply, smul_eq_mul]; ring
  · unfold householderStep; rw [hk_dot]; intro hEq; apply hk_ne; ext i
    have hi := congr_fun hEq i
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply] at hi ⊢; linarith
  · intro β hβ
    refine ⟨by linarith, ?_⟩
    unfold householderStep; rw [hk_dot]; ext i; simp [Pi.smul_apply, smul_eq_mul]; ring

/-- Two `β = 2` Householder reflections at `60°` generate the non-abelian dihedral group `D₃ ≅ S₃`. -/
theorem householder_S3_dihedral_generation :
    let k₁ : Fin 2 → ℝ := ![1, 0]
    let k₂ : Fin 2 → ℝ := ![1 / 2, Real.sqrt 3 / 2]
    let H₁ := householderStep 2 k₁
    let H₂ := householderStep 2 k₂
    normSq k₁ = 1 ∧
    normSq k₂ = 1 ∧
    (∀ x, H₁ (H₁ x) = x) ∧
    (∀ x, H₂ (H₂ x) = x) ∧
    H₁ (H₂ ![1, 0]) ≠ H₂ (H₁ ![1, 0]) ∧
    (∀ x, ((H₁ ∘ H₂)^[3]) x = x) ∧
    (H₁ ∘ H₂) ![1, 0] ≠ ![1, 0] := by
  intro k₁ k₂ H₁ H₂
  have hsq3 : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have hcub3 : Real.sqrt 3 ^ 3 = 3 * Real.sqrt 3 := by
    calc Real.sqrt 3 ^ 3 = Real.sqrt 3 ^ 2 * Real.sqrt 3 := by ring
      _ = 3 * Real.sqrt 3 := by rw [hsq3]
  have hpos3 : (0 : ℝ) < Real.sqrt 3 := Real.sqrt_pos.mpr (by norm_num)
  have hk1 : normSq k₁ = 1 := by simp [normSq, Fin.sum_univ_two, k₁]
  have hk2 : normSq k₂ = 1 := by simp [normSq, Fin.sum_univ_two, k₂]; nlinarith [hsq3]
  have hk1_ne : k₁ ≠ 0 := by intro h; have h0 := congr_fun h 0; simp [k₁] at h0
  have hk2_ne : k₂ ≠ 0 := by intro h; have h0 := congr_fun h 0; simp [k₂] at h0
  have hH1_form : ∀ x : Fin 2 → ℝ, H₁ x = ![-x 0, x 1] := by
    intro x; ext i; (fin_cases i <;>
      simp [H₁, householderStep, dotProduct, Fin.sum_univ_two, k₁, smul_eq_mul]); ring
  have hH2_form : ∀ x : Fin 2 → ℝ,
      H₂ x = ![(1 / 2 : ℝ) * x 0 - (Real.sqrt 3 / 2) * x 1,
               -(Real.sqrt 3 / 2) * x 0 - (1 / 2 : ℝ) * x 1] := by
    intro x; ext i; fin_cases i
    · simp [H₂, householderStep, dotProduct, Fin.sum_univ_two, k₂, smul_eq_mul]; ring
    · simp [H₂, householderStep, dotProduct, Fin.sum_univ_two, k₂, smul_eq_mul]; ring_nf; rw [hsq3]; ring
  have hComp : ∀ x : Fin 2 → ℝ,
      (H₁ ∘ H₂) x = ![-(1 / 2 : ℝ) * x 0 + (Real.sqrt 3 / 2) * x 1,
                      -(Real.sqrt 3 / 2) * x 0 - (1 / 2 : ℝ) * x 1] := by
    intro x; simp only [Function.comp_apply, hH2_form x, hH1_form]
    ext i; (fin_cases i <;> simp); ring
  refine ⟨hk1, hk2,
    (householder_neg_eigval_parity_and_isometry k₁ hk1 hk1_ne).2.1,
    (householder_neg_eigval_parity_and_isometry k₂ hk2 hk2_ne).2.1, ?_, ?_, ?_⟩
  · intro hEq; have h1 := congr_fun hEq 1
    rw [hH1_form, hH2_form, hH2_form, hH1_form] at h1; simp at h1; linarith
  · intro x
    simp only [Function.iterate_succ_apply', Function.iterate_zero_apply, hComp]
    ext i; fin_cases i <;> { simp; ring_nf; rw [hcub3, hsq3]; ring }
  · intro hEq; have h0 := congr_fun hEq 0; rw [hComp] at h0; simp at h0; linarith

/-- Exact Euclidean energy conservation of 2D rotary transitions (`c² + s² = 1`). -/
theorem rotary2D_ssm_energy_conservation (c s x₀ x₁ : ℝ) (hcs : c ^ 2 + s ^ 2 = 1) :
    (c * x₀ - s * x₁) ^ 2 + (s * x₀ + c * x₁) ^ 2 = x₀ ^ 2 + x₁ ^ 2 := by
  calc (c * x₀ - s * x₁) ^ 2 + (s * x₀ + c * x₁) ^ 2 = (c ^ 2 + s ^ 2) * (x₀ ^ 2 + x₁ ^ 2) := by ring
    _ = x₀ ^ 2 + x₁ ^ 2 := by rw [hcs, one_mul]

/-- Hankel rank-1 obstruction proving 1st-order SSMs cannot absorb 2-step multistep momentum. -/
theorem sequence_time_multistep_hankel_obstruction
    (α β b c : ℝ) (hβ : β ≠ 0) (hcb : c * b ≠ 0) :
    (∀ a b' c' : ℝ, (c' * b') * (a ^ 2 * (c' * b')) - (a * (c' * b')) ^ 2 = 0) ∧
    (c * b) * ((α ^ 2 + β) * (c * b)) - (α * (c * b)) ^ 2 = β * (c * b) ^ 2 ∧
    ¬ ∃ a b' c' : ℝ,
        c' * b' = c * b ∧
        a * (c' * b') = α * (c * b) ∧
        a ^ 2 * (c' * b') = (α ^ 2 + β) * (c * b) := by
  refine ⟨fun _ _ _ => by ring, by ring, ?_⟩
  rintro ⟨a, b', c', h0, h1, h2⟩
  have hdet0 : (c' * b') * (a ^ 2 * (c' * b')) - (a * (c' * b')) ^ 2 = 0 := by ring
  rw [h2, h1, h0] at hdet0
  exact mul_ne_zero hβ (pow_ne_zero 2 hcb) (by linarith)

/-- Pure additive scalar SSM recurrence `s_{t+1} = a * s_t + b` from `s_0 = 0`. -/
def additiveSSMState (a b : ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => a * additiveSSMState a b t + b

/-- Delta-rule scalar recurrence `s_{t+1} = (1 - β) * s_t + β * v`. -/
def deltaRuleSSMState (β v s₀ : ℝ) : ℕ → ℝ
  | 0 => s₀
  | t + 1 => (1 - β) * deltaRuleSSMState β v s₀ t + β * v

/-- Additive SSM horizon blowup vs. Delta-rule `O(1)` equilibrium (`0 < β < 2`). -/
theorem additive_ssm_horizon_inflation_vs_deltarule_equilibrium
    (b β v s₀ : ℝ) (hβ0 : 0 < β) (hβ2 : β < 2) :
    (∀ T : ℕ, additiveSSMState 1 b T = (T : ℝ) * b) ∧
    |1 - β| < 1 ∧
    (∀ t : ℕ, deltaRuleSSMState β v s₀ t - v = (1 - β) ^ t * (s₀ - v)) ∧
    (∀ t : ℕ, |deltaRuleSSMState β v s₀ t - v| ≤ |s₀ - v|) := by
  have hadd : ∀ T : ℕ, additiveSSMState 1 b T = (T : ℝ) * b := by
    intro T; induction T with
    | zero => simp [additiveSSMState]
    | succ n ih => simp only [additiveSSMState, one_mul, ih, Nat.cast_add, Nat.cast_one]; ring
  have habs : |1 - β| < 1 := abs_lt.mpr ⟨by linarith, by linarith⟩
  have hclosed : ∀ t : ℕ, deltaRuleSSMState β v s₀ t - v = (1 - β) ^ t * (s₀ - v) := by
    intro t; induction t with
    | zero => simp [deltaRuleSSMState]
    | succ n ih =>
      rw [show deltaRuleSSMState β v s₀ (n + 1) - v = (1 - β) * (deltaRuleSSMState β v s₀ n - v) by
            simp only [deltaRuleSSMState]; ring, ih, pow_succ']; ring
  refine ⟨hadd, habs, hclosed, fun t => ?_⟩
  rw [hclosed t, abs_mul, abs_pow]
  calc |1 - β| ^ t * |s₀ - v| ≤ 1 * |s₀ - v| :=
        mul_le_mul_of_nonneg_right (pow_le_one₀ (abs_nonneg _) (le_of_lt habs)) (abs_nonneg _)
    _ = |s₀ - v| := one_mul _

/-- Horizon-rescaled decay `a_eval ^ k = a_train` matches cumulative retention at `k * T_train`. -/
theorem ssm_horizon_rescaled_decay_exact_envelope_match
    (a_train a_eval : ℝ) (k T_train : ℕ)
    (hscale : a_eval ^ k = a_train) :
    a_eval ^ (k * T_train) = a_train ^ T_train ∧
    1 - a_eval ^ (k * T_train) = 1 - a_train ^ T_train := by
  have hp : a_eval ^ (k * T_train) = a_train ^ T_train := by rw [pow_mul, hscale]
  exact ⟨hp, by rw [hp]⟩

/-- ZOH-coupled step rescaling matches deterministic state envelope vs. uncoupled blowup. -/
theorem zoh_coupled_ssm_exact_envelope_vs_uncoupled_blowup
    (a_train a_eval b : ℝ) (k T_train : ℕ)
    (ha_tr0 : 0 < a_train) (ha_lt : a_train < a_eval) (ha_ev1 : a_eval < 1)
    (hb : 0 < b) (hT : 1 ≤ T_train)
    (hscale : a_eval ^ k = a_train) :
    let b_zoh := ((1 - a_eval) / (1 - a_train)) * b
    (∀ a : ℝ, a ≠ 1 → ∀ T : ℕ, additiveSSMState a b T = ((1 - a ^ T) / (1 - a)) * b) ∧
    additiveSSMState a_eval b_zoh (k * T_train) = additiveSSMState a_train b T_train ∧
    additiveSSMState a_train b T_train < additiveSSMState a_eval b (k * T_train) := by
  intro b_zoh
  have hgeom_gen : ∀ a c : ℝ, a ≠ 1 → ∀ T : ℕ, additiveSSMState a c T = ((1 - a ^ T) / (1 - a)) * c := by
    intro a c ha T
    have h1a : 1 - a ≠ 0 := sub_ne_zero.mpr (Ne.symm ha)
    induction T with
    | zero => simp [additiveSSMState]
    | succ n ih => simp only [additiveSSMState, ih]; field_simp [h1a]; ring
  have h1_tr_pos : 0 < 1 - a_train := by linarith
  have h1_ev_pos : 0 < 1 - a_eval := by linarith
  have ha_tr_ne1 : a_train ≠ 1 := by linarith
  have ha_ev_ne1 : a_eval ≠ 1 := by linarith
  have hpow_eq : a_eval ^ (k * T_train) = a_train ^ T_train := by rw [pow_mul, hscale]
  have hzoh : additiveSSMState a_eval b_zoh (k * T_train) = additiveSSMState a_train b T_train := by
    rw [hgeom_gen a_eval b_zoh ha_ev_ne1 (k * T_train), hgeom_gen a_train b ha_tr_ne1 T_train, hpow_eq]
    dsimp only [b_zoh]; field_simp [ne_of_gt h1_tr_pos, ne_of_gt h1_ev_pos]
  have hpow_lt1 : a_train ^ T_train < 1 := pow_lt_one₀ (le_of_lt ha_tr0) (by linarith) (Nat.ne_of_gt hT)
  have huncoupled : additiveSSMState a_train b T_train < additiveSSMState a_eval b (k * T_train) := by
    rw [hgeom_gen a_train b ha_tr_ne1 T_train, hgeom_gen a_eval b ha_ev_ne1 (k * T_train), hpow_eq]
    exact mul_lt_mul_of_pos_right (div_lt_div_of_pos_left (by linarith) h1_ev_pos (by linarith)) hb
  exact ⟨fun a ha T => hgeom_gen a b ha T, hzoh, huncoupled⟩

/-- Ito variance-coupled rescaling `w_ito² = (1 - a_eval²) / (1 - a_train²)` matches second moments. -/
theorem ito_variance_coupled_ssm_exact_second_moment_match
    (a_train a_eval σ_sq : ℝ) (k T_train : ℕ)
    (ha_tr0 : 0 < a_train) (ha_lt : a_train < a_eval) (ha_ev1 : a_eval < 1)
    (hσ : 0 < σ_sq) (hT : 1 ≤ T_train)
    (hscale : a_eval ^ k = a_train) :
    let w_lin := (1 - a_eval) / (1 - a_train)
    let var_ito := ((1 - a_eval ^ 2) / (1 - a_train ^ 2)) * σ_sq
    additiveSSMState (a_train ^ 2) σ_sq T_train < additiveSSMState (a_eval ^ 2) σ_sq (k * T_train) ∧
    additiveSSMState (a_eval ^ 2) (w_lin ^ 2 * σ_sq) (k * T_train) < additiveSSMState (a_train ^ 2) σ_sq T_train ∧
    additiveSSMState (a_eval ^ 2) var_ito (k * T_train) = additiveSSMState (a_train ^ 2) σ_sq T_train := by
  intro w_lin var_ito
  have ha2_tr0 : 0 < a_train ^ 2 := sq_pos_of_pos ha_tr0
  have ha2_lt : a_train ^ 2 < a_eval ^ 2 :=
    sq_lt_sq.mpr (by rw [abs_of_pos ha_tr0, abs_of_pos (lt_trans ha_tr0 ha_lt)]; exact ha_lt)
  have hscale2 : (a_eval ^ 2) ^ k = a_train ^ 2 := by
    rw [← pow_mul, mul_comm, pow_mul, hscale]
  obtain ⟨hgeom, hito, hunc⟩ := zoh_coupled_ssm_exact_envelope_vs_uncoupled_blowup
    (a_train ^ 2) (a_eval ^ 2) σ_sq k T_train ha2_tr0 ha2_lt (by nlinarith) hσ hT hscale2
  refine ⟨hunc, ?_, hito⟩
  have hgeom_any : ∀ a c : ℝ, a ≠ 1 → ∀ T : ℕ, additiveSSMState a c T = ((1 - a ^ T) / (1 - a)) * c := by
    intro a c ha T
    have h1a : 1 - a ≠ 0 := sub_ne_zero.mpr (Ne.symm ha)
    induction T with
    | zero => simp [additiveSSMState]
    | succ n ih => simp only [additiveSSMState, ih]; field_simp [h1a]; ring
  have hpow2_eq : (a_eval ^ 2) ^ (k * T_train) = (a_train ^ 2) ^ T_train := by rw [pow_mul, hscale2]
  rw [hgeom_any (a_eval ^ 2) (w_lin ^ 2 * σ_sq) (by nlinarith) (k * T_train),
      hgeom_any (a_train ^ 2) σ_sq (by nlinarith) T_train, hpow2_eq]
  have hpow2_lt1 : (a_train ^ 2) ^ T_train < 1 :=
    pow_lt_one₀ (le_of_lt ha2_tr0) (by nlinarith) (Nat.ne_of_gt hT)
  have h1_tr_pos : 0 < 1 - a_train := by linarith
  have h1_ev_pos : 0 < 1 - a_eval := by linarith
  have hw_lt : w_lin ^ 2 / (1 - a_eval ^ 2) < 1 / (1 - a_train ^ 2) := by
    dsimp only [w_lin]
    rw [div_lt_div_iff₀ (by nlinarith) (by nlinarith)]
    have hlhs : ((1 - a_eval) / (1 - a_train)) ^ 2 * (1 - a_train ^ 2) =
        ((1 - a_eval) ^ 2 * (1 + a_train)) / (1 - a_train) := by
      rw [show 1 - a_train ^ 2 = (1 - a_train) * (1 + a_train) by ring]
      field_simp [ne_of_gt h1_tr_pos]
    rw [hlhs, one_mul, div_lt_iff₀ h1_tr_pos,
        show (1 - a_eval) ^ 2 * (1 + a_train) = (1 - a_eval) * ((1 - a_eval) * (1 + a_train)) by ring,
        show (1 - a_eval ^ 2) * (1 - a_train) = (1 - a_eval) * ((1 + a_eval) * (1 - a_train)) by ring]
    exact mul_lt_mul_of_pos_left (by nlinarith) h1_ev_pos
  rw [show ((1 - (a_train ^ 2) ^ T_train) / (1 - a_eval ^ 2)) * (w_lin ^ 2 * σ_sq) =
        (1 - (a_train ^ 2) ^ T_train) * σ_sq * (w_lin ^ 2 / (1 - a_eval ^ 2)) by ring,
      show ((1 - (a_train ^ 2) ^ T_train) / (1 - a_train ^ 2)) * σ_sq =
        (1 - (a_train ^ 2) ^ T_train) * σ_sq * (1 / (1 - a_train ^ 2)) by ring]
  exact mul_lt_mul_of_pos_left hw_lt (mul_pos (by linarith) hσ)

/-- **Single-Lane Rank-`r` Bottleneck Impossibility vs. Multi-Lane Skip-Bus & Reversible `PI-Split`**:
1. Whenever bottleneck rank `r < d`, **no** rank-`r` matrix factorization
   `(W_out : Matrix (Fin d) (Fin r) ℝ) * (W_in : Matrix (Fin r) (Fin d) ℝ)` can equal the `d × d`
   identity `1` (its zero-padded `d × d` factor has a zero last row and hence determinant `0 ≠ 1`),
   whereas a `2`-lane rank-`r` sum `P₀ * P₀ᵀ + P₁ * P₁ᵀ` on `Fin (2 * r)` realizes the exact full-rank
   identity `1`.
2. Reversible `1d PI-Split` retains strict memory (`M₁ < B_bus * M₁`) and step-latency
   (`T_wall / τ_multistream < T_wall / τ_pi`) advantages when `1 < B_bus` and `τ_pi < τ_multistream`. -/
theorem kv_free_ssm_skip_bus_pareto_trichotomy {r d : ℕ}
    (hrd : r < d)
    (W_out : Matrix (Fin d) (Fin r) ℝ) (W_in : Matrix (Fin r) (Fin d) ℝ)
    (B_bus M₁ T_wall τ_pi τ_multistream : ℝ)
    (hB : 1 < B_bus) (hM : 0 < M₁) (hT : 0 < T_wall)
    (hτ_pi : 0 < τ_pi) (hτ_lt : τ_pi < τ_multistream) :
    let P₀ : Matrix (Fin (2 * r)) (Fin r) ℝ :=
      Matrix.of fun i m => if i.val = m.val then 1 else 0
    let P₁ : Matrix (Fin (2 * r)) (Fin r) ℝ :=
      Matrix.of fun i m => if i.val = r + m.val then 1 else 0
    (W_out * W_in ≠ (1 : Matrix (Fin d) (Fin d) ℝ) ∧
      P₀ * P₀ᵀ + P₁ * P₁ᵀ = (1 : Matrix (Fin (2 * r)) (Fin (2 * r)) ℝ)) ∧
    (M₁ < B_bus * M₁) ∧
    (T_wall / τ_multistream < T_wall / τ_pi) := by
  dsimp only
  refine ⟨⟨?_, ?_⟩, by nlinarith [mul_lt_mul_of_pos_right hB hM],
    div_lt_div_of_pos_left hT hτ_pi hτ_lt⟩
  · intro heq
    let A : Matrix (Fin d) (Fin d) ℝ :=
      Matrix.of fun i k => if hk : k.val < r then W_out i ⟨k.val, hk⟩ else 0
    let B : Matrix (Fin d) (Fin d) ℝ :=
      Matrix.of fun k j => if hk : k.val < r then W_in ⟨k.val, hk⟩ j else 0
    have hAB : A * B = W_out * W_in := by
      ext i j
      simp only [A, B, Matrix.mul_apply, Matrix.of_apply]
      let g : ℕ → ℝ := fun n => if hn : n < r then W_out i ⟨n, hn⟩ * W_in ⟨n, hn⟩ j else 0
      have hlhs :
          (∑ k : Fin d, (if hk : k.val < r then W_out i ⟨k.val, hk⟩ else 0) *
              (if hk : k.val < r then W_in ⟨k.val, hk⟩ j else 0)) =
            ∑ k : Fin d, g k.val := by
        refine Finset.sum_congr rfl fun k _ => ?_
        by_cases hk : k.val < r <;> simp [g, hk]
      have hrhs : (∑ m : Fin r, W_out i m * W_in m j) = ∑ m : Fin r, g m.val := by
        refine Finset.sum_congr rfl fun m _ => by simp [g, m.isLt]
      rw [hlhs, hrhs, Fin.sum_univ_eq_sum_range g d, Fin.sum_univ_eq_sum_range g r]
      exact (Finset.sum_subset (Finset.range_mono (le_of_lt hrd)) fun n hnd hnr => by
        have hnot : ¬ n < r := by simpa [Finset.mem_range] using hnr
        simp [g, hnot]).symm
    let k_last : Fin d := ⟨d - 1, by omega⟩
    have hB_det0 : B.det = 0 := by
      refine Matrix.det_eq_zero_of_row_eq_zero k_last fun j => ?_
      have hnot : ¬ k_last.val < r := by dsimp [k_last]; omega
      simp [B, hnot]
    have hdet1 : (A * B).det = 1 := by rw [hAB, heq, Matrix.det_one]
    rw [Matrix.det_mul, hB_det0, mul_zero] at hdet1
    norm_num at hdet1
  · ext i j
    simp only [Matrix.add_apply, Matrix.mul_apply, Matrix.transpose_apply,
      Matrix.of_apply, Matrix.one_apply]
    by_cases hij : i = j
    · subst hij
      by_cases hi : i.val < r
      · let m₀ : Fin r := ⟨i.val, hi⟩
        have hs0 : (∑ m : Fin r, (if i.val = m.val then (1 : ℝ) else 0) *
            (if i.val = m.val then 1 else 0)) = 1 := by
          rw [Finset.sum_eq_single m₀
            (fun m _ hm => by
              have hne : i.val ≠ m.val := fun h => hm (Fin.ext h.symm)
              simp [hne])
            (fun hnot => False.elim (hnot (Finset.mem_univ m₀)))]
          simp [m₀]
        have hs1 : (∑ m : Fin r, (if i.val = r + m.val then (1 : ℝ) else 0) *
            (if i.val = r + m.val then 1 else 0)) = 0 :=
          Finset.sum_eq_zero fun m _ => by
            have hne : i.val ≠ r + m.val := by omega
            simp [hne]
        rw [hs0, hs1]; simp
      · let m₁ : Fin r := ⟨i.val - r, by omega⟩
        have hs0 : (∑ m : Fin r, (if i.val = m.val then (1 : ℝ) else 0) *
            (if i.val = m.val then 1 else 0)) = 0 :=
          Finset.sum_eq_zero fun m _ => by
            have hne : i.val ≠ m.val := by omega
            simp [hne]
        have hs1 : (∑ m : Fin r, (if i.val = r + m.val then (1 : ℝ) else 0) *
            (if i.val = r + m.val then 1 else 0)) = 1 := by
          rw [Finset.sum_eq_single m₁
            (fun m _ hm => by
              have hne : i.val ≠ r + m.val := fun h => hm (Fin.ext (by dsimp [m₁]; omega))
              simp [hne])
            (fun hnot => False.elim (hnot (Finset.mem_univ m₁)))]
          have heq_m : i.val = r + m₁.val := by dsimp [m₁]; omega
          simp [heq_m]
        rw [hs0, hs1]; simp
    · have hval_ne : i.val ≠ j.val := fun h => hij (Fin.ext h)
      have hs0 : (∑ m : Fin r, (if i.val = m.val then (1 : ℝ) else 0) *
          (if j.val = m.val then 1 else 0)) = 0 :=
        Finset.sum_eq_zero fun m _ => by
          by_cases him : i.val = m.val
          · have hjm : j.val ≠ m.val := by omega
            simp [him, hjm]
          · simp [him]
      have hs1 : (∑ m : Fin r, (if i.val = r + m.val then (1 : ℝ) else 0) *
          (if j.val = r + m.val then 1 else 0)) = 0 :=
        Finset.sum_eq_zero fun m _ => by
          by_cases him : i.val = r + m.val
          · have hjm : j.val ≠ r + m.val := by omega
            simp [him, hjm]
          · simp [him]
      rw [hs0, hs1]; simp [hij]

/-- Finite-state Pigeonhole recall impossibility when `|State| < |Dict|`. -/
theorem ssm_finite_state_pigeonhole_impossibility
    {Dict State : Type*} [Fintype Dict] [Fintype State] [DecidableEq Dict]
    (hcap : Fintype.card State < Fintype.card Dict)
    (encode : Dict → State) (decode : State → Dict) :
    ∃ D : Dict, decode (encode D) ≠ D := by
  by_contra h_all; push Not at h_all
  have hinj : Function.Injective encode := fun d₁ d₂ heq => by
    rw [← h_all d₁, ← h_all d₂, heq]
  exact Nat.not_le_of_gt hcap (Fintype.card_le_of_injective encode hinj)

/-- Linear key-value associative state matrix rank ceiling when `q_dep = ∑ α_i q_i`. -/
theorem linear_kv_memory_rank_dictionary_bound {N d_k d_v : ℕ}
    (q : Fin N → Fin d_k → ℝ) (v : Fin N → Fin d_v → ℝ)
    (α : Fin N → ℝ) (v_new : Fin d_v → ℝ)
    (h_indep_val : v_new ≠ ∑ i : Fin N, (α i) • (v i)) :
    let q_dep : Fin d_k → ℝ := ∑ i : Fin N, (α i) • (q i)
    ¬ ∃ H : Matrix (Fin d_v) (Fin d_k) ℝ,
        (∀ i : Fin N, H.mulVec (q i) = v i) ∧ H.mulVec q_dep = v_new := by
  intro q_dep ⟨H, hv, hnew⟩
  apply h_indep_val; rw [← hnew]; ext c
  simp only [q_dep, Matrix.mulVec, dotProduct, Finset.sum_apply, Pi.smul_apply, smul_eq_mul,
    Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hvi := congr_fun (hv i) c
  simp only [Matrix.mulVec, dotProduct] at hvi
  rw [← hvi, Finset.mul_sum]
  refine Finset.sum_congr rfl fun r _ => by ring

/-- Fixed-state infinite-context Pigeonhole collision & recall no-go. -/
theorem fixed_state_infinite_context_pigeonhole_no_go
    {History State : Type*} [Fintype History] [Fintype State]
    (hcard : Fintype.card State < Fintype.card History)
    (enc : History → State) (dec : State → History) :
    (∃ h₁ h₂ : History, h₁ ≠ h₂ ∧ enc h₁ = enc h₂) ∧
    ¬ (∀ h : History, dec (enc h) = h) := by
  obtain ⟨h₁, h₂, hne, heq⟩ := Fintype.exists_ne_map_eq_of_card_lt enc hcard
  refine ⟨⟨h₁, h₂, hne, heq⟩, fun hall => hne ?_⟩
  calc h₁ = dec (enc h₁) := (hall h₁).symm
    _ = dec (enc h₂) := by rw [heq]
    _ = h₂ := hall h₂

/-- **Explicit Chain-of-Thought Scratchpad KV Growth & Readout Separation**:
Appending `k ≥ 1` Chain-of-Thought scratchpad steps expands addressable KV memory from `T * d_k` to
`(T + k) * d_k` scalars (`T < T + k`), and separates distinct intermediate reasoning traces
`v_cot₁ j₀ ≠ v_cot₂ j₀` sharing an identical prompt `v_prompt` via valid simplex attention weights
over `Fin (T + k)`, whereas any attention distribution supported strictly on the prompt (`s.val < T`)
is completely blind to `v_cot₁` vs. `v_cot₂`. -/
theorem explicit_cot_kv_slot_growth {T k d_k d_v : ℕ}
    (hk : 1 ≤ k) (hdk : 1 ≤ d_k)
    (v_prompt : Fin T → Fin d_v → ℝ)
    (v_cot₁ v_cot₂ : Fin k → Fin d_v → ℝ)
    (j₀ : Fin k) (hdiff : v_cot₁ j₀ ≠ v_cot₂ j₀)
    (α_prompt : Fin (T + k) → ℝ)
    (hprompt_only : ∀ s : Fin (T + k), T ≤ s.val → α_prompt s = 0) :
    let kvExt := fun (vc : Fin k → Fin d_v → ℝ) (s : Fin (T + k)) =>
      if h : s.val < T then v_prompt ⟨s.val, h⟩
      else vc ⟨s.val - T, by omega⟩
    (T < T + k ∧ T * d_k < (T + k) * d_k) ∧
    ((∑ s : Fin (T + k), α_prompt s • kvExt v_cot₁ s) =
      (∑ s : Fin (T + k), α_prompt s • kvExt v_cot₂ s)) ∧
    (∃ α_cot : Fin (T + k) → ℝ,
      (∀ s : Fin (T + k), 0 ≤ α_cot s) ∧
      (∑ s : Fin (T + k), α_cot s = 1) ∧
      (∑ s : Fin (T + k), α_cot s • kvExt v_cot₁ s) ≠
        (∑ s : Fin (T + k), α_cot s • kvExt v_cot₂ s)) := by
  intro kvExt
  refine ⟨⟨by omega, Nat.mul_lt_mul_of_pos_right (by omega) (by omega)⟩, ?_, ?_⟩
  · refine Finset.sum_congr rfl fun s _ => ?_
    by_cases hs : s.val < T
    · simp [kvExt, hs]
    · rw [hprompt_only s (Nat.le_of_not_lt hs), zero_smul, zero_smul]
  · let s₀ : Fin (T + k) := ⟨T + j₀.val, by omega⟩
    refine ⟨fun s => if s = s₀ then 1 else 0, ?_, ?_, ?_⟩
    · intro s; by_cases h : s = s₀ <;> simp [h]
    · simp
    · have heval : ∀ vc : Fin k → Fin d_v → ℝ,
          (∑ s : Fin (T + k), (if s = s₀ then (1 : ℝ) else 0) • kvExt vc s) = vc j₀ := by
        intro vc
        rw [Finset.sum_eq_single s₀
          (fun b _ hb => by simp [hb])
          (fun hnot => False.elim (hnot (Finset.mem_univ s₀)))]
        have hnot_lt : ¬ s₀.val < T := by dsimp [s₀]; omega
        simp only [↓reduceIte, one_smul, kvExt, hnot_lt, ↓reduceDIte]
        congr 1; ext; dsimp [s₀]; omega
      rw [heval v_cot₁, heval v_cot₂]
      exact hdiff

/-! ## 3. `Spin(4)` Inner-Product Holonomy & Non-Abelian Icosian `2I / A₅` Generators -/

/-- Quaternion multiplicative identity `(1, 0, 0, 0)` on `Fin 4 → ℝ`. -/
def quatId4 : Fin 4 → ℝ := ![1, 0, 0, 0]

/-- Quaternion conjugate `(w, -x, -y, -z)` on `Fin 4 → ℝ`. -/
def quatConj4 (q : Fin 4 → ℝ) : Fin 4 → ℝ :=
  ![q 0, -q 1, -q 2, -q 3]

/-- Bilateral `Spin(4) ≅ SU(2)_L × SU(2)_R` isoclinic action `x ↦ qL ⋆ x ⋆ conj(qR)`. -/
def spin4Act (qL qR x : Fin 4 → ℝ) : Fin 4 → ℝ :=
  quatMul4 (quatMul4 qL x) (quatConj4 qR)

/-- Hurwitz order-`6` (`SU(2)`) / order-`3` (`SO(3)`) half-integer quaternion `(1/2, 1/2, 1/2, 1/2)`. -/
def icosianG3 : Fin 4 → ℝ := ![1 / 2, 1 / 2, 1 / 2, 1 / 2]

/-- Golden-ratio icosian unit quaternion `((1 + √5)/4, (√5 - 1)/4, 1/2, 0)` generating order-`5`
rotations inside the binary icosahedral subgroup `2I ⊂ SU(2)` (`2I / {±1} ≅ A₅`). -/
def icosianG5 : Fin 4 → ℝ :=
  ![(1 + Real.sqrt 5) / 4, (Real.sqrt 5 - 1) / 4, 1 / 2, 0]

/-- **`Spin(4)` Isoclinic Inner-Product Holonomy & Adjoint Identity**:
For arbitrary quaternion pairs `(qL_i, qR_i)`, `(qL_j, qR_j)` and query/key fibers `q, k : Fin 4 → ℝ`,
the lifted dot product `⟨spin4Act qL_i qR_i q, spin4Act qL_j qR_j k⟩` equals the relative-holonomy
inner product `⟨q, spin4Act (conj(qL_i) ⋆ qL_j) (conj(qR_i) ⋆ qR_j) k⟩ =
⟨q, (conj(qL_i) ⋆ qL_j) ⋆ k ⋆ (conj(qR_j) ⋆ qR_i)⟩`, and preserves exact Euclidean norm and
two-sided invertibility whenever `normSq qL_i = 1` and `normSq qR_i = 1`. -/
theorem spin4_isoclinic_inner_product_holonomy_identity
    (qL_i qR_i qL_j qR_j q k : Fin 4 → ℝ) :
    (dotProduct (spin4Act qL_i qR_i q) (spin4Act qL_j qR_j k) =
      dotProduct q (spin4Act (quatMul4 (quatConj4 qL_i) qL_j) (quatMul4 (quatConj4 qR_i) qR_j) k)) ∧
    (dotProduct (spin4Act qL_i qR_i q) (spin4Act qL_j qR_j k) =
      dotProduct q
        (quatMul4 (quatMul4 (quatMul4 (quatConj4 qL_i) qL_j) k) (quatMul4 (quatConj4 qR_j) qR_i))) ∧
    (normSq qL_i = 1 → normSq qR_i = 1 →
      normSq (spin4Act qL_i qR_i q) = normSq q ∧
      spin4Act (quatConj4 qL_i) (quatConj4 qR_i) (spin4Act qL_i qR_i q) = q) := by
  have hmul_norm : ∀ u v : Fin 4 → ℝ, normSq (quatMul4 u v) = normSq u * normSq v := by
    intro u v; simp [normSq, quatMul4, Fin.sum_univ_four]; ring
  have hconj_norm : ∀ u : Fin 4 → ℝ, normSq (quatConj4 u) = normSq u := by
    intro u; simp [normSq, quatConj4, Fin.sum_univ_four]
  have hhol1 :
      dotProduct (spin4Act qL_i qR_i q) (spin4Act qL_j qR_j k) =
        dotProduct q
          (spin4Act (quatMul4 (quatConj4 qL_i) qL_j) (quatMul4 (quatConj4 qR_i) qR_j) k) := by
    simp [spin4Act, quatMul4, quatConj4, dotProduct, Fin.sum_univ_four]; ring
  have hconj_anti :
      quatConj4 (quatMul4 (quatConj4 qR_i) qR_j) = quatMul4 (quatConj4 qR_j) qR_i := by
    ext idx; fin_cases idx <;> simp [quatConj4, quatMul4] <;> ring
  refine ⟨hhol1, ?_, fun hqL hqR => ⟨?_, ?_⟩⟩
  · rw [hhol1]; unfold spin4Act; rw [hconj_anti]
  · rw [spin4Act, hmul_norm, hmul_norm, hconj_norm, hqL, hqR, one_mul, mul_one]
  · have hid_alg :
        spin4Act (quatConj4 qL_i) (quatConj4 qR_i) (spin4Act qL_i qR_i q) =
          (normSq qL_i * normSq qR_i) • q := by
      ext idx; fin_cases idx <;>
        simp [spin4Act, quatMul4, quatConj4, normSq, Fin.sum_univ_four, smul_eq_mul] <;> ring
    rw [hid_alg, hqL, hqR, mul_one, one_smul]

/-- **Non-Abelian Icosian `2I / A₅` Order-`3` & Order-`5` Generators Inside `Spin(4)`**:
Explicit unit quaternions `-icosianG3` (order `3`) and `-icosianG5` (order `5`) lie on `S³ ⊂ ℍ`,
generate nontrivial period-`3` and period-`5` `Spin(4)` orthogonal actions, and fail to commute
(`(-icosianG3) ⋆ (-icosianG5) ≠ (-icosianG5) ⋆ (-icosianG3)`), realizing non-solvable icosahedral
`2I / A₅` holonomy in `4D` real fiber blocks. -/
theorem spin4_icosian_non_abelian_order5_order3_generators :
    let u3 : Fin 4 → ℝ := -icosianG3
    let u5 : Fin 4 → ℝ := -icosianG5
    let L3 : (Fin 4 → ℝ) → (Fin 4 → ℝ) := spin4Act u3 quatId4
    let L5 : (Fin 4 → ℝ) → (Fin 4 → ℝ) := spin4Act u5 quatId4
    normSq u3 = 1 ∧
    normSq u5 = 1 ∧
    u3 ≠ quatId4 ∧
    u5 ≠ quatId4 ∧
    quatMul4 (quatMul4 u3 u3) u3 = quatId4 ∧
    quatMul4 (quatMul4 (quatMul4 (quatMul4 u5 u5) u5) u5) u5 = quatId4 ∧
    quatMul4 u3 u5 ≠ quatMul4 u5 u3 ∧
    (∀ x : Fin 4 → ℝ, (L3^[3]) x = x) ∧
    (∀ x : Fin 4 → ℝ, (L5^[5]) x = x) ∧
    L3 (L5 quatId4) ≠ L5 (L3 quatId4) := by
  intro u3 u5 L3 L5
  have hsq5 : Real.sqrt 5 ^ 2 = 5 := Real.sq_sqrt (by norm_num)
  have hsqrt5_lt3 : Real.sqrt 5 < 3 := by
    have h9 : Real.sqrt 5 ^ 2 < 3 ^ 2 := by rw [hsq5]; norm_num
    nlinarith [Real.sqrt_nonneg 5]
  have hu3_norm : normSq u3 = 1 := by
    simp [u3, icosianG3, normSq, Fin.sum_univ_four]; norm_num
  have hu5_norm : normSq u5 = 1 := by
    simp [u5, icosianG5, normSq, Fin.sum_univ_four]
    nlinarith [hsq5]
  have hu3_ne : u3 ≠ quatId4 := by
    intro h; have h0 := congr_fun h 0; simp [u3, icosianG3, quatId4] at h0; norm_num at h0
  have hu5_ne : u5 ≠ quatId4 := by
    intro h; have h2 := congr_fun h 2; simp [u5, icosianG5, quatId4] at h2
  have hu3_cub : quatMul4 (quatMul4 u3 u3) u3 = quatId4 := by
    ext idx; fin_cases idx <;> simp [u3, icosianG3, quatId4, quatMul4] <;> norm_num
  -- Cayley-Hamilton recurrence q^2 = (2 q_0) q - normSq(q) * 1 for unit quaternion u5
  have hq_id_r : ∀ x : Fin 4 → ℝ, quatMul4 x quatId4 = x := by
    intro x; ext idx; fin_cases idx <;> simp [quatMul4, quatId4]
  have hq_id_l : ∀ x : Fin 4 → ℝ, quatMul4 quatId4 x = x := by
    intro x; ext idx; fin_cases idx <;> simp [quatMul4, quatId4]
  have hq_assoc : ∀ a b c : Fin 4 → ℝ, quatMul4 (quatMul4 a b) c = quatMul4 a (quatMul4 b c) := by
    intro a b c; ext idx; fin_cases idx <;> simp [quatMul4] <;> ring
  have hq_lin_l : ∀ (a b : ℝ) (x y z : Fin 4 → ℝ),
      quatMul4 (a • x - b • y) z = a • quatMul4 x z - b • quatMul4 y z := by
    intro a b x y z; ext idx; fin_cases idx <;> simp [quatMul4, smul_eq_mul] <;> ring
  set w : ℝ := u5 0
  have hw_minpoly : 4 * w ^ 2 + 2 * w - 1 = 0 := by
    have hw_def : w = -(1 + Real.sqrt 5) / 4 := by simp [w, u5, icosianG5]; ring
    rw [hw_def]; nlinarith [hsq5]
  have hu5_sq : quatMul4 u5 u5 = (2 * w) • u5 - (1 : ℝ) • quatId4 := by
    have hch : quatMul4 u5 u5 = (2 * w) • u5 - (normSq u5) • quatId4 := by
      ext idx; fin_cases idx <;>
        simp [w, quatMul4, quatId4, normSq, Fin.sum_univ_four, smul_eq_mul] <;> ring
    rwa [hu5_norm] at hch
  have hstep_ch : ∀ a b : ℝ,
      quatMul4 ((a • u5) - (b • quatId4)) u5 = (2 * w * a - b) • u5 - a • quatId4 := by
    intro a b
    rw [hq_lin_l, hq_id_l, hu5_sq]
    ext idx; simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
  have hu5_p3 : quatMul4 (quatMul4 u5 u5) u5 = (4 * w ^ 2 - 1) • u5 - (2 * w) • quatId4 := by
    rw [hu5_sq, hstep_ch]
    ext idx; simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
  have hu5_p4 :
      quatMul4 (quatMul4 (quatMul4 u5 u5) u5) u5 =
        (8 * w ^ 3 - 4 * w) • u5 - (4 * w ^ 2 - 1) • quatId4 := by
    rw [hu5_p3, hstep_ch]
    ext idx; simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
  have hu5_p5 :
      quatMul4 (quatMul4 (quatMul4 (quatMul4 u5 u5) u5) u5) u5 = quatId4 := by
    rw [hu5_p4, hstep_ch]
    have hc1 : 2 * w * (8 * w ^ 3 - 4 * w) - (4 * w ^ 2 - 1) = 0 := by
      calc
        2 * w * (8 * w ^ 3 - 4 * w) - (4 * w ^ 2 - 1)
            = (4 * w ^ 2 - 2 * w - 1) * (4 * w ^ 2 + 2 * w - 1) := by ring
        _ = 0 := by rw [hw_minpoly, mul_zero]
    have hc0 : -(8 * w ^ 3 - 4 * w) = (1 : ℝ) := by
      have hsub : -(8 * w ^ 3 - 4 * w) - 1 = (-2 * w + 1) * (4 * w ^ 2 + 2 * w - 1) := by ring
      rw [hw_minpoly, mul_zero] at hsub
      linarith
    ext idx
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, hc1, zero_mul, zero_sub, ← neg_mul, hc0,
      one_mul]
  have hnoncomm : quatMul4 u3 u5 ≠ quatMul4 u5 u3 := by
    intro heq
    have h3 := congr_fun heq 3
    simp only [u3, u5, icosianG3, icosianG5, quatMul4, Pi.neg_apply, Matrix.cons_val] at h3
    linarith
  have hconj_id : quatConj4 quatId4 = quatId4 := by
    ext idx; fin_cases idx <;> simp [quatConj4, quatId4]
  have hL_act : ∀ q x : Fin 4 → ℝ, spin4Act q quatId4 x = quatMul4 q x := by
    intro q x; simp [spin4Act, hconj_id, hq_id_r]
  refine ⟨hu3_norm, hu5_norm, hu3_ne, hu5_ne, hu3_cub, hu5_p5, hnoncomm, ?_, ?_, ?_⟩
  · intro x
    simp only [Function.iterate_succ_apply', Function.iterate_zero_apply, L3, hL_act]
    rw [← hq_assoc, ← hq_assoc, hu3_cub, hq_id_l]
  · intro x
    simp only [Function.iterate_succ_apply', Function.iterate_zero_apply, L5, hL_act]
    rw [← hq_assoc, ← hq_assoc, ← hq_assoc, ← hq_assoc, hu5_p5, hq_id_l]
  · simp only [L3, L5, hL_act, hq_id_r]
    exact hnoncomm

end

end Conserver
