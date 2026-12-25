import Conserver.Core.NeuralPrimitives

/-!
# The `Conserver` Architecture, Scaling Laws, & Zero-Shock Retrofit

**Monograph Alignment**: Chapter 17 (*The Illustrated `Conserver` Blueprint and Scaling Atlas*,
`ch17_conserver_master_architecture.tex`, §17.1–§17.5)
**Python Counterpart**: `conserver/model.py` (`Conserver`, `ConserverConfig`) &
`mini_conserver/mini_conserver.py` (`MinConserver`, `MinConserverBlock`)

## Pedagogical Overview
Synthesizing Parts I–VI into the unified `Conserver` architecture (`Section`, `ConserverLinear`,
`ConserverAttention`, `ConserverFFN`, `ConserverOptimizer`) explains both classical `(N, D)` scaling
laws and non-`(N, D)` phase boundaries:
1. **Gauge-Aware Depth-`μP` (`α* = √(g / L_eff)`)**:
   Unifies diffusive `1 / √L` scaling (`g = 1` unshared) and ballistic `1 / L` scaling (`g = 1 / L`
   looped/ODE) in a single closed-form variance law.
2. **Asymptotic Washout (`Γ_absorb = 1`) vs. Permanent Scaling Multiplier (`Γ_absorb < 1`)**:
   In dense unshared stacks (`g = 1, χ = 0`), multi-stream residual reparameterizations wash out as
   `D → ∞`, whereas looped (`g < 1`) and sparse MoE (`χ > 0`) stacks exhibit a permanent positive
   scaling gap `(1 - g(1 - χ)) Δ_struct > 0` across token budgets.
3. **Two-Axis `(N, r)` Scaling, Adaptive-Depth Sizing, & `N^{1/3}` Cubic Shape Law**:
   Contractive loop passes `r` decay compositional residual exponentially toward the `N`-capacity
   floor (`U-turning` when swirl `Ω` is unclosed), `L³ ≤ B_bus² N / (c r_sub²)` governs aspect-ratio
   scaling, iso-active-FLOP matching deconfounds MoE loop comparisons, and `μ = 0` `PI-Split`
   retrofits pretrained checkpoints with zero step-`0` output jump.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Unified Gauge-Aware Depth-`μP` & Asymptotic Scaling Dichotomy -/

/-- **Unified Gauge-Aware Depth-`μP` Scaling Law (`α* = √(g / L_eff)`)**: -/
theorem gauge_aware_depth_mup_scaling_law {k_core d : ℕ}
    (r : ℕ) (hk : 1 ≤ k_core) (hr : 1 ≤ r)
    (u : Fin k_core → Fin d → ℝ) (σ_sq : ℝ) (hσ : 0 < σ_sq)
    (hpow : ∀ i : Fin k_core, normSq (u i) = σ_sq)
    (horth : ∀ i j : Fin k_core, i ≠ j → dotProduct (u i) (u j) = 0) :
    let L_eff : ℝ := (r : ℝ) * (k_core : ℝ)
    let g : ℝ := (k_core : ℝ) / L_eff
    let α_star : ℝ := Real.sqrt (g / L_eff)
    let traj := fun α : ℝ => ∑ i : Fin k_core, (α * (r : ℝ)) • u i
    (∀ α : ℝ, normSq (traj α) = α ^ 2 * (L_eff / g) * σ_sq) ∧
    normSq (traj α_star) = σ_sq ∧
    (r = 1 → 2 ≤ k_core → normSq (traj (1 / L_eff)) < σ_sq) ∧
    (k_core = 1 → 2 ≤ r → σ_sq < normSq (traj (1 / Real.sqrt L_eff))) := by
  intro L_eff g α_star traj
  have hk_pos : (0 : ℝ) < (k_core : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one hk)
  have hr_pos : (0 : ℝ) < (r : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one hr)
  have hL_pos : 0 < L_eff := mul_pos hr_pos hk_pos
  have hg_pos : 0 < g := div_pos hk_pos hL_pos
  have hLg_eq : L_eff / g = (k_core : ℝ) * (r : ℝ) ^ 2 := by
    dsimp only [L_eff, g]; field_simp [ne_of_gt hk_pos, ne_of_gt hr_pos]
  have hmaster : ∀ α : ℝ, normSq (traj α) = α ^ 2 * (L_eff / g) * σ_sq := by
    intro α; dsimp only [traj]
    have horth_scaled : ∀ i j : Fin k_core, i ≠ j →
        dotProduct ((α * (r : ℝ)) • u i) ((α * (r : ℝ)) • u j) = 0 := fun i j hij => by
      rw [smul_dotProduct, dotProduct_smul, horth i j hij, smul_eq_mul, smul_eq_mul, mul_zero, mul_zero]
    rw [normSq_sum_pairwise_orthogonal _ horth_scaled]
    have hterm : ∀ i : Fin k_core, normSq ((α * (r : ℝ)) • u i) = (α * (r : ℝ)) ^ 2 * σ_sq := fun i => by
      rw [normSq_eq_dotProduct, smul_dotProduct, dotProduct_smul, ← normSq_eq_dotProduct,
        hpow i, smul_eq_mul, smul_eq_mul]; ring
    simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hLg_eq]; ring
  have hstar : normSq (traj α_star) = σ_sq := by
    rw [hmaster α_star]; dsimp only [α_star]
    rw [Real.sq_sqrt (le_of_lt (div_pos hg_pos hL_pos))]
    field_simp [ne_of_gt hg_pos, ne_of_gt hL_pos]
  refine ⟨hmaster, hstar, ?_, ?_⟩
  · intro hr1 hk2
    rw [hmaster (1 / L_eff), hLg_eq, hr1]; simp only [Nat.cast_one, one_pow, mul_one]
    rw [show L_eff = (k_core : ℝ) by dsimp only [L_eff]; rw [hr1, Nat.cast_one, one_mul]]
    rw [show (1 / (k_core : ℝ)) ^ 2 * (k_core : ℝ) = 1 / (k_core : ℝ) by field_simp [ne_of_gt hk_pos]]
    have hk_gt1 : (1 : ℝ) < (k_core : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num : 1 < 2) hk2)
    nlinarith [(div_lt_one hk_pos).mpr hk_gt1]
  · intro hk1 hr2
    rw [hmaster (1 / Real.sqrt L_eff), hLg_eq, hk1]; simp only [Nat.cast_one, one_mul]
    rw [show L_eff = (r : ℝ) by dsimp only [L_eff]; rw [hk1, Nat.cast_one, mul_one],
      one_div, inv_pow, Real.sq_sqrt (le_of_lt hr_pos),
      show ((r : ℝ))⁻¹ * (r : ℝ) ^ 2 = (r : ℝ) by field_simp [ne_of_gt hr_pos]]
    have hr_gt1 : (1 : ℝ) < (r : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num : 1 < 2) hr2)
    nlinarith

/-- Excess scaling loss `(1 - g * (1 - χ)) * Δ_struct + c_untangle * D^{-β}`. -/
def gaugeScalingExcessLoss (g χ Δ_struct c_untangle invD_pow : ℝ) : ℝ :=
  (1 - g * (1 - χ)) * Δ_struct + c_untangle * invD_pow

/-- **Asymptotic Scaling-Law Dichotomy (`Dense Washout` vs. `MoE / Looped Permanent Floor`)**: -/
theorem gauge_absorption_asymptotic_washout_vs_permanent_floor
    (g χ Δ_struct c_untangle : ℝ)
    (hΔ : 0 < Δ_struct) (hc : 0 < c_untangle)
    (h_incomplete : g * (1 - χ) < 1) :
    (∀ ε invD_pow : ℝ, 0 < ε → invD_pow < ε / c_untangle →
      gaugeScalingExcessLoss 1 0 Δ_struct c_untangle invD_pow < ε) ∧
    0 < (1 - g * (1 - χ)) * Δ_struct ∧
    (∀ invD_pow : ℝ, 0 < invD_pow →
      (1 - g * (1 - χ)) * Δ_struct < gaugeScalingExcessLoss g χ Δ_struct c_untangle invD_pow) := by
  refine ⟨?_, mul_pos (by linarith) hΔ, fun invD_pow hpos => ?_⟩
  · intro ε invD_pow hε hsmall
    have _ := hε
    unfold gaugeScalingExcessLoss
    have h1 := mul_lt_mul_of_pos_left hsmall hc
    linarith [mul_div_cancel₀ ε (ne_of_gt hc)]
  · unfold gaugeScalingExcessLoss
    linarith [mul_pos hc hpos]

/-! ## 2. Two-Axis `(N, r)` Scaling, Adaptive-Depth Sizing, & Cubic `N^{1/3}` Shape Laws -/

/-- **Two-Axis Parameter-vs.-Recurrence Scaling Law & Unclosed Swirl U-Turn**: -/
theorem decoupled_capacity_floor_vs_loop_exponential_scaling
    (L_cap C₀ ρ : ℝ) (hC : 0 < C₀) (hρ0 : 0 < ρ) (hρ1 : ρ < 1) :
    let L_PH := fun r : ℕ => L_cap + C₀ * ρ ^ (2 * r)
    let R := gaugeRot2D (Real.pi / 2)
    let x₀ : Fin 2 → ℝ := ![1, 0]
    let x_star : Fin 2 → ℝ := ![0, 1]
    (∀ r : ℕ, L_cap < L_PH (r + 1) ∧ L_PH (r + 1) < L_PH r) ∧
    normSq (R.mulVec x₀ - x_star) = 0 ∧
    normSq (R.mulVec (R.mulVec x₀) - x_star) = 2 ∧
    normSq (R.mulVec x₀ - x_star) < normSq (R.mulVec (R.mulVec x₀) - x_star) := by
  intro L_PH R x₀ x_star
  have hmono : ∀ r : ℕ, L_cap < L_PH (r + 1) ∧ L_PH (r + 1) < L_PH r := by
    intro r; dsimp only [L_PH]
    have hpow_pos : 0 < ρ ^ (2 * r) := pow_pos hρ0 (2 * r)
    have hpow_next_pos : 0 < ρ ^ (2 * (r + 1)) := pow_pos hρ0 (2 * (r + 1))
    have hstep : ρ ^ (2 * (r + 1)) < ρ ^ (2 * r) := by
      rw [show 2 * (r + 1) = 2 * r + 2 by ring, pow_add]
      nlinarith [mul_lt_mul_of_pos_left (by nlinarith : ρ ^ 2 < 1) hpow_pos]
    exact ⟨by linarith [mul_pos hC hpow_next_pos], by linarith [mul_lt_mul_of_pos_left hstep hC]⟩
  have hx1 : R.mulVec x₀ = x_star := by
    ext i; fin_cases i <;>
      simp [R, ropeMat2, x₀, x_star, Matrix.mulVec, dotProduct, Fin.sum_univ_two,
        Real.cos_pi_div_two, Real.sin_pi_div_two]
  have hx2 : R.mulVec x_star = ![-1, 0] := by
    ext i; fin_cases i <;>
      simp [R, ropeMat2, x_star, Matrix.mulVec, dotProduct, Fin.sum_univ_two,
        Real.cos_pi_div_two, Real.sin_pi_div_two]
  have herr1 : normSq (R.mulVec x₀ - x_star) = 0 := by
    rw [hx1, sub_self]; exact (normSq_eq_zero_iff 0).mpr rfl
  have herr2 : normSq (R.mulVec (R.mulVec x₀) - x_star) = 2 := by
    rw [hx1, hx2]; simp [normSq, x_star, Fin.sum_univ_two]; norm_num
  exact ⟨hmono, herr1, herr2, by linarith⟩

/-- **Adaptive-Depth Core Capacity vs. Monolithic Unshared Sizing Pareto**: -/
theorem tripartite_world_model_capacity_vs_monolithic_3t_pareto
    (r r_max k_core P_layer p_hard : ℝ)
    (hr : 1 < r) (hrmax : r ≤ r_max) (hk : 0 < k_core) (hP : 0 < P_layer)
    (hp_lt : p_hard < 1) :
    let N_mono := r * k_core * P_layer
    let N_core := k_core * P_layer
    let L_mono := r * k_core
    let L_loop_max := r_max * k_core
    let flops_adapt := ((1 - p_hard) * 1 + p_hard * r) * k_core * P_layer
    (N_core < N_mono) ∧
    (L_mono ≤ L_loop_max) ∧
    (flops_adapt < N_mono) := by
  dsimp only
  have hkP : 0 < k_core * P_layer := mul_pos hk hP
  refine ⟨by linarith [mul_lt_mul_of_pos_right hr hkP],
    mul_le_mul_of_nonneg_right hrmax (le_of_lt hk), ?_⟩
  have hr_eff_lt : (1 - p_hard) * 1 + p_hard * r < r := by
    nlinarith [mul_pos (by linarith : 0 < 1 - p_hard) (by linarith : 0 < r - 1)]
  linarith [mul_lt_mul_of_pos_right hr_eff_lt hkP]

/-- **Subspace Non-Crowding Cubic Depth–Width Scaling Law (`L³ ≤ N / (c r_sub²)`)**: -/
theorem subspace_noncrowding_cubic_depth_width_scaling_law
    (N c L d r_sub : ℝ)
    (hc : 0 < c) (hL : 0 < L) (hd : 0 < d) (hr : 0 < r_sub)
    (hparam : N = c * L * d ^ 2) :
    (L * r_sub ≤ d ↔ L ^ 3 ≤ N / (c * r_sub ^ 2)) ∧
    (L * r_sub ≤ d ↔ (r_sub / c) * N ≤ d ^ 3) := by
  have hc_ne : c ≠ 0 := ne_of_gt hc
  have hcr2_pos : 0 < c * r_sub ^ 2 := mul_pos hc (pow_pos hr 2)
  have hLr_pos : 0 < L * r_sub := mul_pos hL hr
  refine ⟨?_, ?_⟩
  · constructor
    · intro hle
      rw [le_div_iff₀ hcr2_pos, hparam]
      have hmul := mul_le_mul_of_nonneg_left (by nlinarith : (L * r_sub) ^ 2 ≤ d ^ 2) (le_of_lt (mul_pos hc hL))
      linarith [show L ^ 3 * (c * r_sub ^ 2) = (c * L) * (L * r_sub) ^ 2 by ring]
    · intro hcube
      have hm := (le_div_iff₀ hcr2_pos).mp hcube
      have h2 : (c * L) * (L * r_sub) ^ 2 ≤ (c * L) * d ^ 2 := by linarith [hm, hparam]
      nlinarith [le_of_mul_le_mul_left h2 (mul_pos hc hL)]
  · constructor
    · intro hle
      rw [show (r_sub / c) * N = (L * r_sub) * d ^ 2 by rw [hparam]; field_simp [hc_ne]]
      linarith [mul_le_mul_of_nonneg_right hle (le_of_lt (pow_pos hd 2))]
    · intro hcube
      rw [show (r_sub / c) * N = (L * r_sub) * d ^ 2 by rw [hparam]; field_simp [hc_ne]] at hcube
      exact le_of_mul_le_mul_left (by linarith : d ^ 2 * (L * r_sub) ≤ d ^ 2 * d) (pow_pos hd 2)

/-- **Multi-Stream Bus Expansion Relaxes the Cubic Depth Ceiling by `B_bus² ×`**: -/
theorem widened_bus_relaxes_cubic_depth_ceiling
    (N c L d r_sub B_bus : ℝ)
    (hc : 0 < c) (hL : 0 < L) (hd : 0 < d) (hr : 0 < r_sub) (hB : 1 < B_bus)
    (hparam : N = c * L * d ^ 2) :
    (L * r_sub ≤ B_bus * d ↔ L ^ 3 ≤ B_bus ^ 2 * (N / (c * r_sub ^ 2))) ∧
    N / (c * r_sub ^ 2) < B_bus ^ 2 * (N / (c * r_sub ^ 2)) := by
  have hcr2_pos : 0 < c * r_sub ^ 2 := mul_pos hc (pow_pos hr 2)
  have hLr_pos : 0 < L * r_sub := mul_pos hL hr
  have hBd_pos : 0 < B_bus * d := mul_pos (lt_trans zero_lt_one hB) hd
  have hN_pos : 0 < N := by rw [hparam]; positivity
  have hbase_pos : 0 < N / (c * r_sub ^ 2) := div_pos hN_pos hcr2_pos
  refine ⟨?_, by nlinarith [mul_lt_mul_of_pos_right (by nlinarith : 1 < B_bus ^ 2) hbase_pos]⟩
  constructor
  · intro hle
    have hmul := mul_le_mul_of_nonneg_left (by nlinarith : (L * r_sub) ^ 2 ≤ (B_bus * d) ^ 2)
      (le_of_lt (mul_pos hc hL))
    rw [show B_bus ^ 2 * (N / (c * r_sub ^ 2)) = (B_bus ^ 2 * N) / (c * r_sub ^ 2) by ring,
        le_div_iff₀ hcr2_pos, hparam]
    linarith [show L ^ 3 * (c * r_sub ^ 2) = (c * L) * (L * r_sub) ^ 2 by ring,
              show (c * L) * (B_bus * d) ^ 2 = B_bus ^ 2 * (c * L * d ^ 2) by ring]
  · intro hcube
    rw [show B_bus ^ 2 * (N / (c * r_sub ^ 2)) = (B_bus ^ 2 * N) / (c * r_sub ^ 2) by ring,
        le_div_iff₀ hcr2_pos, hparam] at hcube
    have h2 : (c * L) * (L * r_sub) ^ 2 ≤ (c * L) * (B_bus * d) ^ 2 := by linarith
    nlinarith [le_of_mul_le_mul_left h2 (mul_pos hc hL)]

/-! ## 3. Deconfounding Diagnostics, Cadence Conditioning, & Zero-Shock Retrofit -/

/-- **Iso-Active-FLOP Deconfounding Law Across Dense, Looped, & Sparse MoE Models**:
For a stack of `L` unique blocks, `r` loop passes, `E` total experts per block, `k` active experts
per token, and per-expert cost `d_exp > 0`, unique parameter count scales as `L * E * d_exp` whereas
active per-token compute scales as `L * r * k * d_exp`. Matching parameter count (`L₁ * E₁ = L₂ * E₂`)
without matching `L * r * k` confounds per-token FLOPs whenever `L₁ * r₁ * k₁ ≠ L₂ * r₂ * k₂`,
whereas iso-active-FLOP matching (`L₁ * r₁ * k₁ = L₂ * r₂ * k₂`) equalizes per-token compute across
different `(L, r, k, E)` configurations while separating total parameter capacity (`L₁ * E₁ < L₂ * E₂`). -/
theorem iso_active_flop_deconfounding_law
    (L₁ r₁ k₁ E₁ L₂ r₂ k₂ E₂ L₃ r₃ k₃ E₃ d_exp : ℝ)
    (hd : 0 < d_exp)
    (hIsoParam_12 : L₁ * E₁ = L₂ * E₂)
    (hDiffAct_12 : L₁ * r₁ * k₁ ≠ L₂ * r₂ * k₂)
    (hIsoAct_23 : L₂ * r₂ * k₂ = L₃ * r₃ * k₃)
    (hMoreParam_23 : L₂ * E₂ < L₃ * E₃) :
    let uniqueParams : ℝ → ℝ → ℝ := fun L E => L * E * d_exp
    let activeFLOPs : ℝ → ℝ → ℝ → ℝ := fun L r k => L * r * k * d_exp
    (uniqueParams L₁ E₁ = uniqueParams L₂ E₂ ∧
      activeFLOPs L₁ r₁ k₁ ≠ activeFLOPs L₂ r₂ k₂) ∧
    (activeFLOPs L₂ r₂ k₂ = activeFLOPs L₃ r₃ k₃ ∧
      uniqueParams L₂ E₂ < uniqueParams L₃ E₃) := by
  dsimp only
  refine ⟨⟨by rw [hIsoParam_12], ?_⟩, ⟨by rw [hIsoAct_23], mul_lt_mul_of_pos_right hMoreParam_23 hd⟩⟩
  intro heq
  exact hDiffAct_12 (mul_right_cancel₀ (ne_of_gt hd) heq)

/-- **Unconditioned Multi-Cadence Prefix Collision vs. Conditioned Exactness**: -/
theorem unconditioned_multicadence_prefix_collision_vs_conditioned_exactness
    {Prefix α : Type*} (p : Prefix) (y_A y_B : α) (hne : y_A ≠ y_B) :
    (∀ f : Prefix → α, f p ≠ y_A ∨ f p ≠ y_B) ∧
    (∃ f_cond : Bool → Prefix → α, f_cond true p = y_A ∧ f_cond false p = y_B) := by
  refine ⟨fun f => ?_, ⟨fun b _ => if b then y_A else y_B, rfl, rfl⟩⟩
  by_cases h : f p = y_A
  · right; rw [h]; exact hne
  · left; exact h

/-- **Zero-Shock `PI-Split` Retrofit Continuity (`tangentPiSplit 0 τ h u = h + u`) vs. Cross-Layer `CLA` Step-`0` Jump**:
At `μ = 0`, the canonical `tangentPiSplit 0 τ h u` operator reduces identically to the standard
additive residual `h + u` for every `h, u ∈ ℝ^d` and `τ ∈ ℝ` (zero step-`0` retrofit shock),
whereas cross-layer `CLA` key sharing incurs a strict step-`0` attention logit jump
`⟨q, k_orig⟩ - ⟨q, k_anc⟩ ≠ 0` whenever `⟨q, k_orig - k_anc⟩ ≠ 0`. -/
theorem zero_shock_pisplit_retrofit_identity_vs_cla_kv_jump {d : ℕ}
    (h u q k_orig k_anc : Fin d → ℝ)
    (hmismatch : dotProduct q (k_orig - k_anc) ≠ 0) :
    (∀ τ : ℝ, tangentPiSplit 0 τ h u = h + u) ∧
    0 < (dotProduct q k_orig - dotProduct q k_anc) ^ 2 := by
  refine ⟨fun τ => ?_, ?_⟩
  · unfold tangentPiSplit
    by_cases hh0 : normSq h = 0
    · simp [hh0]
    · simp only [hh0, ↓reduceIte, zero_div, sub_zero, one_smul]
      ext i; simp only [Pi.add_apply, Pi.sub_apply]; ring
  · rw [← dotProduct_sub]
    exact sq_pos_of_ne_zero hmismatch

end

end Conserver
