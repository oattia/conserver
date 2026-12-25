import Conserver.Core.NeuralPrimitives

/-!
# Sparse Mixture-of-Experts (`Γ = g(1 - χ)`) & Multi-Scale Renormalization (`RG`)

**Monograph Alignment**: Chapter 6 (*Looped Reasoning, Sparse Expert Routing, and Leak-Free Sequence Pooling*,
`ch06_loops_and_moe.tex`, §6.2–§6.4)
**Python Counterpart**: `conserver/ffn_moe_and_block.py` (`ConserverFFN`) &
`conserver/batch_section.py` (`pushforward_rg`, `pullback_rg`)

## Overview
1. **Effective Gauge Absorption `Γ = g(1 - χ)` & Sparse MoE Churn**:
   No single downstream matrix `W` can simultaneously invert distinct routed expert frames `E₁ ≠ E₂`.
   Top-`k / N_E` routing introduces a positive churn floor `χ = 1 - k / N_E` scaling with
   `L (1 - k / N_E) σ_∥²`.
2. **Token-Pooling & Prefix-Causal RG Hourglass**:
   Coarse-graining `b` tokens into 1 macro-section couples `(× b, × √b, +log b)` drift, fluctuation,
   and log-volume scaling, preserves exact Pythagorean block energy `μ + √E_fluct • u`, assigns zero
   weight to zero-measure padding slots, and uses completed-chunk indexing `c_causal = (t + 1) / b - 1`
   to prevent autoregressive future lookahead.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Sparse MoE Effective Gauge Absorption `Γ = g(1 - χ)` & Routing Churn -/

/-- Effective inter-step gauge-absorption coefficient `Γ(g, χ) = g * (1 - χ)`. -/
def effectiveGaugeAbsorption (g χ : ℝ) : ℝ :=
  g * (1 - χ)

/-- Boundary regimes of `effectiveGaugeAbsorption`: `Γ ∈ [0, 1]`, `Γ(1, 0) = 1`, and `Γ = 0 ↔ g = 0 ∨ χ = 1`. -/
theorem effectiveGaugeAbsorption_bounds_and_regimes {g χ : ℝ}
    (hg0 : 0 ≤ g) (hg1 : g ≤ 1) (hχ0 : 0 ≤ χ) (hχ1 : χ ≤ 1) :
    0 ≤ effectiveGaugeAbsorption g χ ∧
    effectiveGaugeAbsorption g χ ≤ 1 ∧
    effectiveGaugeAbsorption 1 0 = 1 ∧
    (effectiveGaugeAbsorption g χ = 0 ↔ g = 0 ∨ χ = 1) := by
  unfold effectiveGaugeAbsorption
  refine ⟨mul_nonneg hg0 (by linarith), by nlinarith, by ring, ?_⟩
  rw [mul_eq_zero]
  constructor
  · rintro (hg | h1); exacts [Or.inl hg, Or.inr (by linarith)]
  · rintro (hg | h1); exacts [Or.inl hg, Or.inr (by linarith)]

/-- No single matrix `W` can simultaneously left-invert two distinct expert frames `E₁ ≠ E₂`. -/
theorem sparse_routing_no_simultaneous_left_inverse {d : ℕ}
    (W E₁ E₂ E₁_inv : Matrix (Fin d) (Fin d) ℝ)
    (hInv1 : E₁ * E₁_inv = 1)
    (hW1 : W * E₁ = 1) (hW2 : W * E₂ = 1)
    (hNe : E₁ ≠ E₂) : False := by
  have hEqW : W = E₁_inv := by
    calc
      W = W * 1 := (Matrix.mul_one W).symm
      _ = W * (E₁ * E₁_inv) := by rw [hInv1]
      _ = (W * E₁) * E₁_inv := (Matrix.mul_assoc W E₁ E₁_inv).symm
      _ = 1 * E₁_inv := by rw [hW1]
      _ = E₁_inv := Matrix.one_mul E₁_inv
  have h12 : E₁_inv * E₂ = 1 := by simpa [hEqW] using hW2
  have hEqE : E₁ = E₂ := by
    calc
      E₁ = E₁ * 1 := (Matrix.mul_one E₁).symm
      _ = E₁ * (E₁_inv * E₂) := by rw [h12]
      _ = (E₁ * E₁_inv) * E₂ := (Matrix.mul_assoc E₁ E₁_inv E₂).symm
      _ = 1 * E₂ := by rw [hInv1]
      _ = E₂ := Matrix.one_mul E₂
  exact hNe hEqE

/-- **Hybrid Shared-Dense + Routed-MoE Gauge Decomposition & Cauchy–Schwarz Load-Imbalance Floor**:
In a hybrid block `(1 - w_r) • W_dense x + w_r • W_exp(route(x)) x` (`0 ≤ w_r < 1`), the dense
branch absorbs invertible `GL(d)` transforms identically, routed expert mismatch `(W_a - W_b) x ≠ 0`
contracts in `normSq` by `w_r² < 1`, and for any router load distribution `p : Fin N_E → ℝ`
(`∑ e, p e = 1`), `∑ e, (p e)² = 1 / N_E + ∑ e, (p e - 1 / N_E)² ≥ 1 / N_E` with strict inequality
whenever `p e₁ ≠ p e₂`. -/
theorem hybrid_moe_subbranch_gauge_absorption_decomposition {d N_E : ℕ}
    (hNE : 1 ≤ N_E)
    (W_dense W_a W_b G : Matrix (Fin d) (Fin d) ℝ) (hG : IsUnit G.det)
    (x : Fin d → ℝ) (hmis : (W_a - W_b) *ᵥ x ≠ 0)
    (w_r : ℝ) (hw0 : 0 ≤ w_r) (hw1 : w_r < 1)
    (p : Fin N_E → ℝ) (hp_sum : ∑ e : Fin N_E, p e = 1)
    (e₁ e₂ : Fin N_E) (hp_ne : p e₁ ≠ p e₂) :
    (∀ y : Fin d → ℝ, (W_dense * G⁻¹) *ᵥ (G *ᵥ y) = W_dense *ᵥ y) ∧
    (normSq (w_r • ((W_a - W_b) *ᵥ x)) < normSq ((W_a - W_b) *ᵥ x)) ∧
    ((1 / (N_E : ℝ)) < ∑ e : Fin N_E, (p e) ^ 2) := by
  have hNE_pos : (0 : ℝ) < (N_E : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le zero_lt_one hNE)
  have hNE_ne : (N_E : ℝ) ≠ 0 := ne_of_gt hNE_pos
  refine ⟨fun y => ?_, ?_, ?_⟩
  · rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, Matrix.nonsing_inv_mul _ hG, Matrix.mul_one]
  · have hm_pos : 0 < normSq ((W_a - W_b) *ᵥ x) :=
      lt_of_le_of_ne (normSq_nonneg _) (Ne.symm ((normSq_eq_zero_iff _).not.mpr hmis))
    have hsc : normSq (w_r • ((W_a - W_b) *ᵥ x)) = w_r ^ 2 * normSq ((W_a - W_b) *ᵥ x) := by
      unfold normSq; rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring
    rw [hsc]
    nlinarith [mul_lt_mul_of_pos_right (by nlinarith : w_r ^ 2 < 1) hm_pos]
  · set u := 1 / (N_E : ℝ)
    have hdecomp :
        (∑ e : Fin N_E, (p e) ^ 2) - 1 / (N_E : ℝ) = ∑ e : Fin N_E, (p e - u) ^ 2 := by
      have hexp :
          (∑ e : Fin N_E, (p e - u) ^ 2) =
            (∑ e : Fin N_E, (p e) ^ 2) - 2 * u * (∑ e : Fin N_E, p e) + (N_E : ℝ) * u ^ 2 := by
        have h1 : (∑ e : Fin N_E, (p e - u) ^ 2) =
            ∑ e : Fin N_E, ((p e) ^ 2 - 2 * u * p e + u ^ 2) :=
          Finset.sum_congr rfl fun _ _ => by ring
        rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
            Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      rw [hexp, hp_sum]; dsimp [u]; field_simp [hNE_ne]; ring
    have hvar_pos : 0 < ∑ e : Fin N_E, (p e - u) ^ 2 := by
      refine lt_of_le_of_ne (Finset.sum_nonneg fun _ _ => sq_nonneg _) fun h0 => hp_ne ?_
      have he1 := (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).mp
        h0.symm e₁ (Finset.mem_univ e₁)
      have he2 := (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).mp
        h0.symm e₂ (Finset.mem_univ e₂)
      linarith [sq_eq_zero_iff.mp he1, sq_eq_zero_iff.mp he2]
    linarith

/-- Fine-grained Top-`k` subset `S : Finset (Fin N_E1)` (`S.card = k < N_E1`) leaves inactive
fraction `|univ \ S| / N_E1 = 1 - k / N_E1 > 0`, growing strictly as `N_E1 < N_E2`. -/
theorem moe_fine_grained_churn_permanent_overtraining_floor {k N_E1 N_E2 : ℕ}
    (S : Finset (Fin N_E1)) (hcard : S.card = k)
    (sigma_par_sq : ℝ)
    (hk : 1 ≤ k) (h1 : k < N_E1) (h2 : N_E1 < N_E2) (hsig : 0 < sigma_par_sq) :
    let inactive_frac := ((Finset.univ \ S).card : ℝ) / (N_E1 : ℝ)
    let chi1 := 1 - (k : ℝ) / (N_E1 : ℝ)
    let chi2 := 1 - (k : ℝ) / (N_E2 : ℝ)
    inactive_frac = chi1 ∧
    0 < chi1 ∧ chi1 < chi2 ∧ 0 < chi1 * sigma_par_sq ∧ chi1 * sigma_par_sq < chi2 * sigma_par_sq := by
  dsimp only
  have hk_r : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le zero_lt_one hk)
  have h1_r : (k : ℝ) < (N_E1 : ℝ) := Nat.cast_lt.mpr h1
  have h2_r : (N_E1 : ℝ) < (N_E2 : ℝ) := Nat.cast_lt.mpr h2
  have hN1 : (0 : ℝ) < (N_E1 : ℝ) := lt_trans hk_r h1_r
  have hsdiff_card : (Finset.univ \ S).card = N_E1 - k := by
    rw [Finset.card_sdiff_of_subset (Finset.subset_univ S), Finset.card_univ, Fintype.card_fin, hcard]
  have hinact : ((Finset.univ \ S).card : ℝ) / (N_E1 : ℝ) = 1 - (k : ℝ) / (N_E1 : ℝ) := by
    rw [hsdiff_card, Nat.cast_sub (le_of_lt h1)]
    field_simp [ne_of_gt hN1]
  have hdiv1 : (k : ℝ) / (N_E1 : ℝ) < 1 := (div_lt_one hN1).mpr h1_r
  have hdiv_lt : (k : ℝ) / (N_E2 : ℝ) < (k : ℝ) / (N_E1 : ℝ) :=
    div_lt_div_of_pos_left hk_r hN1 h2_r
  have hchi1_pos : 0 < 1 - (k : ℝ) / (N_E1 : ℝ) := sub_pos.mpr hdiv1
  have hchi_lt : 1 - (k : ℝ) / (N_E1 : ℝ) < 1 - (k : ℝ) / (N_E2 : ℝ) := by linarith
  exact ⟨hinact, hchi1_pos, hchi_lt, mul_pos hchi1_pos hsig, mul_lt_mul_of_pos_right hchi_lt hsig⟩

/-- Cumulative unabsorbable MoE echo scales strictly with `L * (1 - k / N_E)`. -/
theorem moe_depth_times_churn_cumulative_echo_scaling
    (L1 L2 k N_E1 N_E2 sigma_sq : ℝ)
    (hL1 : 0 < L1) (hL_lt : L1 < L2)
    (hk : 0 < k) (hN1 : k < N_E1) (hN_lt : N_E1 < N_E2)
    (hsig : 0 < sigma_sq) :
    L1 * (1 - k / N_E1) * sigma_sq < L2 * (1 - k / N_E2) * sigma_sq := by
  have hNE1_pos : 0 < N_E1 := lt_trans hk hN1
  have hchi1_pos : 0 < 1 - k / N_E1 := sub_pos.mpr ((div_lt_one hNE1_pos).mpr hN1)
  have hdiv_lt : k / N_E2 < k / N_E1 := div_lt_div_of_pos_left hk hNE1_pos hN_lt
  have hchi_lt : 1 - k / N_E1 < 1 - k / N_E2 := by linarith
  have hchi2_pos : 0 < 1 - k / N_E2 := lt_trans hchi1_pos hchi_lt
  have hprod_lt : L1 * (1 - k / N_E1) < L2 * (1 - k / N_E2) :=
    lt_trans (mul_lt_mul_of_pos_left hchi_lt hL1) (mul_lt_mul_of_pos_right hL_lt hchi2_pos)
  exact mul_lt_mul_of_pos_right hprod_lt hsig

/-! ## 2. Multi-Scale Renormalization Group (`RG`) & Prefix-Causal Hourglass -/

/-- Simultaneous `(× b, × √b, +log b)` drift, stochastic diffusion, and partition scaling law. -/
theorem wilsonian_token_pooling_rg_drift_diffusion_partition_coupling
    (b Δt σ_noise s_tok : ℝ) (hb : 1 < b) (hσ : 0 < σ_noise) :
    let dt_micro := Δt / b
    let var_coupled := b * (σ_noise / Real.sqrt b) ^ 2
    let var_naive := b * (σ_noise / b) ^ 2
    (b * dt_micro = Δt) ∧
    (var_coupled = σ_noise ^ 2 ∧ var_naive < σ_noise ^ 2) ∧
    (Real.exp (s_tok + Real.log b) = b * Real.exp s_tok) := by
  dsimp only
  have hb_pos : 0 < b := lt_trans zero_lt_one hb
  have hb_ne : b ≠ 0 := ne_of_gt hb_pos
  have hsq_b : (Real.sqrt b) ^ 2 = b := Real.sq_sqrt (le_of_lt hb_pos)
  refine ⟨mul_div_cancel₀ Δt hb_ne, ⟨?_, ?_⟩, ?_⟩
  · rw [div_pow, hsq_b, mul_div_cancel₀ _ hb_ne]
  · have hvn : b * (σ_noise / b) ^ 2 = σ_noise ^ 2 / b := by field_simp [hb_ne]
    rw [hvn]; exact div_lt_self (pow_pos hσ 2) hb
  · rw [Real.exp_add, Real.exp_log hb_pos, mul_comm]

/-- Exact 1D Pythagorean block energy conservation `μ + √E_fluct • u` vs. `1 / √d` shrinkage. -/
theorem wilsonian_1d_pythagorean_energy_conservation_vs_inv_sqrt_d_shrinkage {b d : ℕ}
    (hb : 1 ≤ b) (hd : 1 < d)
    (h : Fin b → (Fin d → ℝ)) (u : Fin d → ℝ)
    (hu_unit : normSq u = 1)
    (h_orth : dotProduct (fun k => (∑ j : Fin b, h j k) / (b : ℝ)) u = 0) :
    let μ : Fin d → ℝ := fun k => (∑ j : Fin b, h j k) / (b : ℝ)
    let E_fluct : ℝ := (∑ j : Fin b, normSq (h j - μ)) / (b : ℝ)
    let h_rg : Fin d → ℝ := μ + Real.sqrt E_fluct • u
    let h_bug : Fin d → ℝ := μ + Real.sqrt (E_fluct / (d : ℝ)) • u
    ((∑ j : Fin b, normSq (h j)) / (b : ℝ) = normSq μ + E_fluct) ∧
    (normSq h_rg = (∑ j : Fin b, normSq (h j)) / (b : ℝ)) ∧
    (0 < E_fluct → normSq h_bug < (∑ j : Fin b, normSq (h j)) / (b : ℝ)) := by
  dsimp only
  set μ : Fin d → ℝ := fun k => (∑ j : Fin b, h j k) / (b : ℝ)
  set E_fluct : ℝ := (∑ j : Fin b, normSq (h j - μ)) / (b : ℝ)
  have hb_pos : (0 : ℝ) < (b : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le zero_lt_one hb)
  have hb_ne : (b : ℝ) ≠ 0 := ne_of_gt hb_pos
  have hE_nn : 0 ≤ E_fluct :=
    div_nonneg (Finset.sum_nonneg fun _ _ => normSq_nonneg _) (le_of_lt hb_pos)
  have hcoord : ∀ k : Fin d,
      (∑ j : Fin b, (h j k - μ k) ^ 2) = (∑ j : Fin b, (h j k) ^ 2) - (b : ℝ) * (μ k) ^ 2 := by
    intro k
    have hsum_h : (∑ j : Fin b, h j k) = (b : ℝ) * μ k := by dsimp [μ]; field_simp [hb_ne]
    calc
      (∑ j : Fin b, (h j k - μ k) ^ 2)
          = ∑ j : Fin b, ((h j k) ^ 2 - 2 * μ k * h j k + (μ k) ^ 2) :=
              Finset.sum_congr rfl fun j _ => by ring
      _ = (∑ j : Fin b, (h j k) ^ 2) - 2 * μ k * (∑ j : Fin b, h j k) + (b : ℝ) * (μ k) ^ 2 := by
              rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
                Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      _ = (∑ j : Fin b, (h j k) ^ 2) - (b : ℝ) * (μ k) ^ 2 := by rw [hsum_h]; ring
  have hpyth : (∑ j : Fin b, normSq (h j)) / (b : ℝ) = normSq μ + E_fluct := by
    dsimp [E_fluct]; unfold normSq; simp only [Pi.sub_apply]
    rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ) (f := fun j k => (h j k - μ k) ^ 2)]
    simp_rw [hcoord]
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum,
      Finset.sum_comm (s := Finset.univ) (t := Finset.univ) (f := fun j k => (h j k) ^ 2)]
    field_simp [hb_ne]; ring
  have horth_norm : ∀ c : ℝ, normSq (μ + c • u) = normSq μ + c ^ 2 := by
    intro c
    have h1 := normSq_smul_add_orth μ u 1 c h_orth
    rw [one_pow, one_mul, one_smul, hu_unit, mul_one] at h1
    exact h1
  refine ⟨hpyth, by rw [horth_norm, Real.sq_sqrt hE_nn, hpyth], ?_⟩
  intro hE_pos
  have hd_gt1 : (1 : ℝ) < (d : ℝ) := Nat.one_lt_cast.mpr hd
  have hd_pos : (0 : ℝ) < (d : ℝ) := lt_trans zero_lt_one hd_gt1
  have hdiv_nn : 0 ≤ E_fluct / (d : ℝ) := div_nonneg (le_of_lt hE_pos) (le_of_lt hd_pos)
  rw [horth_norm, Real.sq_sqrt hdiv_nn, hpyth]
  linarith [div_lt_self hE_pos hd_gt1]

/-- Multi-Scale RG Hourglass log-volume additivity, fine-detail pullback preservation, & `b²×` attention speedup. -/
theorem multiscale_rg_hourglass_pushforward_pullback_cocycle_and_loop_speedup {C n_b d : ℕ}
    (ΔΩ b₁ b₂ R T b : ℝ)
    (hΔ : 0 < ΔΩ) (hb₁ : 0 < b₁) (hb₂ : 0 < b₂)
    (hR : 0 < R) (hT : 0 < T) (hb : 1 < b)
    (h_fine : Fin C → Fin n_b → Fin d → ℝ)
    (u_coarse : Fin C → Fin d → ℝ) (c : Fin C) (j₁ j₂ : Fin n_b) :
    let h_out : Fin C → Fin n_b → Fin d → ℝ := fun c' j' => h_fine c' j' + u_coarse c'
    (Real.log (ΔΩ * b₁ * b₂) = Real.log ΔΩ + Real.log b₁ + Real.log b₂) ∧
    (h_out c j₁ - h_out c j₂ = h_fine c j₁ - h_fine c j₂) ∧
    (R * (T / b) < R * T ∧ R * (T / b) ^ 2 < R * T ^ 2) := by
  dsimp only
  refine ⟨?_, ?_, ⟨mul_lt_mul_of_pos_left (div_lt_self hT hb) hR, ?_⟩⟩
  · rw [Real.log_mul (ne_of_gt (mul_pos hΔ hb₁)) (ne_of_gt hb₂),
      Real.log_mul (ne_of_gt hΔ) (ne_of_gt hb₁)]
  · ext i; simp only [Pi.add_apply, Pi.sub_apply]; ring
  · have hlt1 : T / b < T := div_lt_self hT hb
    have hpos_div : 0 ≤ T / b := le_of_lt (div_pos hT (by linarith))
    have hsq : (T / b) ^ 2 < T ^ 2 := sq_lt_sq.mpr (by rw [abs_of_nonneg hpos_div, abs_of_pos hT]; exact hlt1)
    exact mul_lt_mul_of_pos_left hsq hR

/-- Completed-chunk index `c_causal = (t + 1) / b - 1` prevents future token lookahead. -/
theorem causal_rg_hourglass_completed_chunk_index_prevents_future_leakage
    (b t j : ℕ) (hb : 2 ≤ b) (ht : b ≤ t + 1) (hj : j < b) :
    (0 < b - 1) ∧ (((t + 1) / b - 1) * b + j ≤ t) := by
  refine ⟨by omega, ?_⟩
  have hmul : ((t + 1) / b) * b ≤ t + 1 := Nat.div_mul_le_self (t + 1) b
  have hq : 1 ≤ (t + 1) / b := (Nat.le_div_iff_mul_le (by omega)).mpr (by omega)
  have hb_le : b ≤ ((t + 1) / b) * b := by
    calc b = 1 * b := (one_mul b).symm
      _ ≤ ((t + 1) / b) * b := Nat.mul_le_mul_right b hq
  have hsub : ((t + 1) / b - 1) * b + b = ((t + 1) / b) * b := by
    rw [Nat.sub_mul, one_mul, Nat.sub_add_cancel hb_le]
  omega

/-- **Measure-Weighted Section Pushforward Zero-Padding Invariance & Straight-Ray Integration**:
For any `N`-slot `ℝ^d` section `h : Fin N → Fin d → ℝ` and support set `S_valid : Finset (Fin N)`
outside which padding slots carry zero measure (`i ∉ S_valid → w i = 0`, `0 < ∑ i ∈ S_valid, w i`):
1. The measure-weighted pushforward over `Fin N` coincides identically with the pushforward over
   `S_valid` alone (zero padding leakage across arbitrary `h i` for `i ∉ S_valid`),
2. Constant fields `h = fun _ => v₀` push forward identically to `v₀`, and
3. `M`-step uniform Euler integration on a straight ray `x₀ + ∑_{s < M} (1 / M) • v₀` equals `x₀ + v₀`. -/
theorem measure_weighted_rg_pushforward_zero_padding_leak_and_flow_straight_ray_exactness
    {N d : ℕ} (S_valid : Finset (Fin N)) (w : Fin N → ℝ)
    (h : Fin N → Fin d → ℝ) (x₀ v₀ : Fin d → ℝ) (M : ℕ)
    (hpad : ∀ i : Fin N, i ∉ S_valid → w i = 0)
    (hw_pos : 0 < ∑ i ∈ S_valid, w i) (hM : 1 ≤ M) :
    let W_all := ∑ i : Fin N, w i
    let W_val := ∑ i ∈ S_valid, w i
    (W_all = W_val ∧
      W_all⁻¹ • (∑ i : Fin N, w i • h i) = W_val⁻¹ • (∑ i ∈ S_valid, w i • h i)) ∧
    (W_all⁻¹ • (∑ i : Fin N, w i • v₀) = v₀) ∧
    (x₀ + (∑ _s ∈ Finset.range M, (1 / (M : ℝ)) • v₀) = x₀ + v₀) := by
  dsimp only
  have hW_eq : (∑ i : Fin N, w i) = ∑ i ∈ S_valid, w i :=
    (Finset.sum_subset (Finset.subset_univ S_valid) fun i _ hi => hpad i hi).symm
  have hvec_eq : (∑ i : Fin N, w i • h i) = ∑ i ∈ S_valid, w i • h i :=
    (Finset.sum_subset (Finset.subset_univ S_valid) fun i _ hi => by rw [hpad i hi, zero_smul]).symm
  have hW_ne : (∑ i : Fin N, w i) ≠ 0 := by rw [hW_eq]; exact ne_of_gt hw_pos
  have hM_ne : (M : ℝ) ≠ 0 := ne_of_gt (Nat.cast_pos.mpr (lt_of_lt_of_le zero_lt_one hM))
  refine ⟨⟨hW_eq, by rw [hW_eq, hvec_eq]⟩, ?_, ?_⟩
  · rw [← Finset.sum_smul, smul_smul, inv_mul_cancel₀ hW_ne, one_smul]
  · rw [← Finset.sum_smul, Finset.sum_const, Finset.card_range, nsmul_eq_mul,
        mul_one_div_cancel hM_ne, one_smul]

end

end Conserver
