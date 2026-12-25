import Conserver.Core.NeuralPrimitives

/-!
# Continuous Flow Matching vs. Discrete Masked Diffusion (`λ_⊥*`-Split & `PI-CFG`)

**Monograph Alignment**: Chapter 7 (*Generative Flows and Masked Diffusion: Fast Sampling Without Endpoint Bias*,
`ch07_diffusion_and_flow.tex`, §7.1–§7.4)
**Python Counterpart**: `conserver/optimizer_and_losses.py` (`SpatialWorldHead`)

## Pedagogical Overview
Continuous ODE flow matching (`SiT-XL/2`) and discrete masked diffusion (`LLaDA`) occupy opposite
ends of the step-churn spectrum:
1. **Smooth `AB2` vs. Jump `PI-Split` Dichotomy**: On smooth quadratic flows, classic `AB2` has
   exact `0` error (`AB2 > PI-Split > Euler`), whereas under discrete unmasking jumps `η_⊥`,
   unprojected `AB2` injects `(1/4) h² ‖η_⊥‖²` error while `PI-Split` incurs `0` orthogonal jump error.
2. **Churn-Adaptive `λ_⊥*`-Split Pareto Optimality & Dimensionless Coherence**: Setting
   `λ* = S_curv / (S_curv + N_jump)` strictly dominates both `AB2` (`λ = 1`) and `PI-Split` (`λ = 0`),
   doubling the clean-limit `NFE` scaling exponent from `K⁻²` to `K⁻⁴`.
3. **Training-Time Acceleration Penalty Bias vs. Inference Orthogonal `AB2`**:
   Penalizing marginal velocity/acceleration norms during training biases conditional-mean
   velocities (`v_reg ≠ v̄`), whereas inference-time orthogonal `AB2` achieves zero collinear
   overshoot along straight rays.
4. **`Carry-Dropout` & `PI-CFG`**: Bernoulli carry dropout breaks `K = 1` vs. `K ≥ 2` gauge
   degeneracy, while orthogonal `PI-CFG` eliminates parallel guidance manifold overshoot.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Smooth `AB2` vs. Jump `PI-Split` & Churn-Adaptive `λ_⊥*`-Split -/

/-- On smooth quadratic flows `x(t) = x₀ + t v₀ + ½ t² (a_par + a_orth)`, `AB2` achieves `0` error,
`PI-Split` incurs `¼ h⁴ ‖a_orth‖²`, and `Euler` incurs `¼ h⁴ (‖a_par‖² + ‖a_orth‖²)`. -/
theorem ab2_exact_on_quadratic_beats_pisplit_and_euler {d : ℕ}
    (x₀ v₀ a_par a_orth : Fin d → ℝ) (h : ℝ)
    (horth : dotProduct a_par a_orth = 0) (hh : h ≠ 0) :
    let a := a_par + a_orth
    let v_0 := v₀
    let v_prev := v₀ - h • a
    let x_true := x₀ + h • v₀ + ((1 / 2 : ℝ) * h ^ 2) • a
    let x_euler := x₀ + h • v_0
    let x_pisplit := x₀ + h • v₀ + ((1 / 2 : ℝ) * h ^ 2) • a_par
    let x_ab2 := x₀ + h • ((3 / 2 : ℝ) • v_0 - (1 / 2 : ℝ) • v_prev)
    normSq (x_true - x_ab2) = 0 ∧
    normSq (x_true - x_pisplit) = (1 / 4 : ℝ) * h ^ 4 * normSq a_orth ∧
    normSq (x_true - x_euler) = (1 / 4 : ℝ) * h ^ 4 * (normSq a_par + normSq a_orth) ∧
    (a_orth ≠ 0 → normSq (x_true - x_ab2) < normSq (x_true - x_pisplit)) ∧
    (a_par ≠ 0 → normSq (x_true - x_pisplit) < normSq (x_true - x_euler)) := by
  intro a v_0 v_prev x_true x_euler x_pisplit x_ab2
  have hab2_zero : x_true - x_ab2 = 0 := by
    ext i; simp only [x_true, x_ab2, v_0, v_prev, a, Pi.sub_apply, Pi.add_apply, Pi.smul_apply,
      smul_eq_mul, Pi.zero_apply]; ring
  have hpi_diff : x_true - x_pisplit = ((1 / 2 : ℝ) * h ^ 2) • a_orth := by
    ext i; simp only [x_true, x_pisplit, a, Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
  have heul_diff : x_true - x_euler = ((1 / 2 : ℝ) * h ^ 2) • (a_par + a_orth) := by
    ext i; simp only [x_true, x_euler, v_0, a, Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
  have hscale : ∀ (c : ℝ) (w : Fin d → ℝ), normSq (c • w) = c ^ 2 * normSq w := by
    intro c w; unfold normSq; rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by simp [Pi.smul_apply, smul_eq_mul]; ring
  have hpyth : normSq (a_par + a_orth) = normSq a_par + normSq a_orth := by
    simpa [one_pow, one_mul, one_smul] using normSq_smul_add_orth a_par a_orth 1 1 horth
  have hh4_pos : 0 < (1 / 4 : ℝ) * h ^ 4 := by
    have hh2 : 0 < h ^ 2 := sq_pos_of_ne_zero hh
    nlinarith
  have h1 : normSq (x_true - x_ab2) = 0 := by rw [hab2_zero]; exact (normSq_eq_zero_iff 0).mpr rfl
  have h2 : normSq (x_true - x_pisplit) = (1 / 4 : ℝ) * h ^ 4 * normSq a_orth := by
    rw [hpi_diff, hscale]; ring
  have h3 : normSq (x_true - x_euler) = (1 / 4 : ℝ) * h ^ 4 * (normSq a_par + normSq a_orth) := by
    rw [heul_diff, hscale, hpyth]; ring
  refine ⟨h1, h2, h3, ?_, ?_⟩
  · intro ha_orth; rw [h1, h2]
    exact mul_pos hh4_pos
      (lt_of_le_of_ne (normSq_nonneg a_orth) (Ne.symm ((normSq_eq_zero_iff a_orth).not.mpr ha_orth)))
  · intro ha_par; rw [h2, h3]
    have hp : 0 < normSq a_par :=
      lt_of_le_of_ne (normSq_nonneg a_par) (Ne.symm ((normSq_eq_zero_iff a_par).not.mpr ha_par))
    nlinarith

/-- On a straight ray `x_true = x₀ + h • v_hat` where the previous step suffered an orthogonal
discrete unmasking jump `v_prev = v_hat + η_orth` (`⟨η_orth, v_hat⟩ = 0`), parallel-projected
`PI-Split` multistep extrapolation incurs `0` jump error while preserving smooth collinear
acceleration `v_hat - (v_hat - α • v_hat) ↦ α • v_hat`, whereas unprojected `AB2` injects
`¼ h² ‖η_orth‖² > 0`. -/
theorem pisplit_beats_ab2_under_discrete_jump_noise {d : ℕ}
    (x₀ v_hat η_orth : Fin d → ℝ) (h α : ℝ)
    (hv : 0 < normSq v_hat)
    (horth : dotProduct η_orth v_hat = 0) (hh : h ≠ 0) (hη : η_orth ≠ 0) :
    let v_prev := v_hat + η_orth
    let x_true := x₀ + h • v_hat
    let x_ab2 := x₀ + h • ((3 / 2 : ℝ) • v_hat - (1 / 2 : ℝ) • v_prev)
    let dv_par := (dotProduct (v_hat - v_prev) v_hat / normSq v_hat) • v_hat
    let dv_smooth := (dotProduct (v_hat - (v_hat - α • v_hat)) v_hat / normSq v_hat) • v_hat
    let x_pisplit := x₀ + h • (v_hat + (1 / 2 : ℝ) • dv_par)
    x_pisplit = x_true ∧
    dv_smooth = α • v_hat ∧
    normSq (x_true - x_pisplit) = 0 ∧
    normSq (x_true - x_ab2) = (1 / 4 : ℝ) * h ^ 2 * normSq η_orth ∧
    normSq (x_true - x_pisplit) < normSq (x_true - x_ab2) := by
  intro v_prev x_true x_ab2 dv_par dv_smooth x_pisplit
  have hdiff_v : v_hat - v_prev = -η_orth := by
    ext i; simp [v_prev]
  have hdv_zero : dv_par = 0 := by
    dsimp only [dv_par]
    rw [hdiff_v, neg_dotProduct, horth, neg_zero, zero_div, zero_smul]
  have hdv_smooth : dv_smooth = α • v_hat := by
    dsimp only [dv_smooth]
    have hsub : v_hat - (v_hat - α • v_hat) = α • v_hat := by ext i; simp
    rw [hsub, smul_dotProduct, smul_eq_mul, ← normSq_eq_dotProduct,
        mul_div_cancel_right₀ α (ne_of_gt hv)]
  have hpi_eq : x_pisplit = x_true := by
    dsimp only [x_pisplit, x_true]
    rw [hdv_zero, smul_zero, add_zero]
  have hpi_ns : normSq (x_true - x_pisplit) = 0 := by
    rw [hpi_eq, sub_self]
    exact (normSq_eq_zero_iff 0).mpr rfl
  have hab2_diff : x_true - x_ab2 = ((1 / 2 : ℝ) * h) • η_orth := by
    ext i
    simp only [x_true, x_ab2, v_prev, Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    ring
  have hab2_ns : normSq (x_true - x_ab2) = (1 / 4 : ℝ) * h ^ 2 * normSq η_orth := by
    rw [hab2_diff]
    unfold normSq; rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring
  have hpos : 0 < (1 / 4 : ℝ) * h ^ 2 * normSq η_orth := by
    have hh2 : 0 < h ^ 2 := sq_pos_of_ne_zero hh
    have hη_pos : 0 < normSq η_orth :=
      lt_of_le_of_ne (normSq_nonneg η_orth) (Ne.symm ((normSq_eq_zero_iff η_orth).not.mpr hη))
    positivity
  exact ⟨hpi_eq, hdv_smooth, hpi_ns, hab2_ns, by linarith⟩

/-- Orthogonal step-error objective `E(lam) = (1 - lam)² S_curv + lam² N_jump`. -/
def churnOrthogonalError (S_curv N_jump lam : ℝ) : ℝ :=
  (1 - lam) ^ 2 * S_curv + lam ^ 2 * N_jump

/-- Optimal MMSE orthogonal multistep gain `lam* = S_curv / (S_curv + N_jump)`. -/
def optimalOrthogonalGain (S_curv N_jump : ℝ) : ℝ :=
  S_curv / (S_curv + N_jump)

/-- **Unified `λ_⊥*`-Split Pareto Optimality**: `lam*` uniquely minimizes `churnOrthogonalError`,
strictly beating both `PI-Split` (`lam = 0`) and `AB2` (`lam = 1`) whenever `S_curv > 0` and `N_jump > 0`. -/
theorem churn_adaptive_lambda_split_pareto_optimality
    (S N : ℝ) (hS : 0 ≤ S) (hN : 0 ≤ N) (hSN : 0 < S + N) :
    let lam_star := optimalOrthogonalGain S N
    0 ≤ lam_star ∧
    lam_star ≤ 1 ∧
    (0 < S → optimalOrthogonalGain S 0 = 1) ∧
    (0 < N → optimalOrthogonalGain 0 N = 0) ∧
    (∀ lam : ℝ,
      churnOrthogonalError S N lam =
        (S * N) / (S + N) + (S + N) * (lam - lam_star) ^ 2) ∧
    (∀ lam : ℝ, churnOrthogonalError S N lam_star ≤ churnOrthogonalError S N lam) ∧
    (0 < S → 0 < N →
      churnOrthogonalError S N lam_star < churnOrthogonalError S N 0 ∧
      churnOrthogonalError S N lam_star < churnOrthogonalError S N 1) := by
  intro lam_star
  have hSN_ne : S + N ≠ 0 := ne_of_gt hSN
  have hsq_id : ∀ lam : ℝ,
      churnOrthogonalError S N lam = (S * N) / (S + N) + (S + N) * (lam - lam_star) ^ 2 := by
    intro lam; unfold churnOrthogonalError
    simp only [lam_star, optimalOrthogonalGain]; field_simp [hSN_ne]; ring
  have hstar_val : churnOrthogonalError S N lam_star = (S * N) / (S + N) := by rw [hsq_id lam_star]; ring
  refine ⟨div_nonneg hS (le_of_lt hSN), (div_le_one hSN).mpr (by linarith), ?_, ?_, hsq_id, ?_, ?_⟩
  · intro hSp; unfold optimalOrthogonalGain; simp [ne_of_gt hSp]
  · intro _; unfold optimalOrthogonalGain; simp
  · intro lam; rw [hsq_id lam, hstar_val]
    linarith [mul_nonneg (le_of_lt hSN) (sq_nonneg (lam - lam_star))]
  · intro hSp hNp
    have h0 : churnOrthogonalError S N 0 = S := by unfold churnOrthogonalError; ring
    have h1 : churnOrthogonalError S N 1 = N := by unfold churnOrthogonalError; ring
    rw [hstar_val, h0, h1]
    exact ⟨(div_lt_iff₀ hSN).mpr (by nlinarith), (div_lt_iff₀ hSN).mpr (by nlinarith)⟩

/-- Dimensionless cross-step coherence estimator `⟨u₁, u₂⟩ / (½ (‖u₁‖² + ‖u₂‖²))` recovers `λ*`
scale-invariantly, whereas mismatched `O(dt)` state diffusion collapses as `dt → 0`. -/
theorem dimensionless_coherence_plugin_estimator_invariance {d : ℕ}
    (c η₁ η₂ : Fin d → ℝ) (σ_η_sq γ a D dt ε : ℝ)
    (hc1 : dotProduct c η₁ = 0) (hc2 : dotProduct c η₂ = 0) (h12 : dotProduct η₁ η₂ = 0)
    (hn1 : normSq η₁ = σ_η_sq) (hn2 : normSq η₂ = σ_η_sq)
    (hγ : γ ≠ 0)
    (hD : 0 < D) (hdt : 0 < dt) (hε1 : ε < 1)
    (hsmall_dt : a ^ 2 * dt ^ 3 < (2 * D * ε) / (1 - ε)) :
    let u₁ := c + η₁
    let u₂ := c + η₂
    let coh := fun x y : Fin d → ℝ => dotProduct x y / ((1 / 2 : ℝ) * (normSq x + normSq y))
    coh u₁ u₂ = normSq c / (normSq c + σ_η_sq) ∧
    coh (γ • u₁) (γ • u₂) = coh u₁ u₂ ∧
    (a ^ 2 * dt ^ 4) / (a ^ 2 * dt ^ 4 + 2 * D * dt) < ε := by
  intro u₁ u₂ coh
  have hnum : dotProduct u₁ u₂ = normSq c := by
    dsimp only [u₁, u₂]
    rw [add_dotProduct, dotProduct_add, dotProduct_add, ← normSq_eq_dotProduct,
      hc2, dotProduct_comm η₁ c, hc1, h12]; ring
  have hns1 : normSq u₁ = normSq c + σ_η_sq := by
    have h := normSq_smul_add_orth c η₁ 1 1 hc1
    simpa [u₁, one_pow, one_mul, one_smul, hn1] using h
  have hns2 : normSq u₂ = normSq c + σ_η_sq := by
    have h := normSq_smul_add_orth c η₂ 1 1 hc2
    simpa [u₂, one_pow, one_mul, one_smul, hn2] using h
  have hcoh_val : coh u₁ u₂ = normSq c / (normSq c + σ_η_sq) := by
    dsimp only [coh]; rw [hnum, hns1, hns2]; congr 1; ring
  have hscale : coh (γ • u₁) (γ • u₂) = coh u₁ u₂ := by
    dsimp only [coh]
    have hd_sc : dotProduct (γ • u₁) (γ • u₂) = γ ^ 2 * dotProduct u₁ u₂ := by
      rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]; ring
    have hn_sc : ∀ v : Fin d → ℝ, normSq (γ • v) = γ ^ 2 * normSq v := by
      intro v; rw [normSq_eq_dotProduct, smul_dotProduct, dotProduct_smul, ← normSq_eq_dotProduct,
        smul_eq_mul, smul_eq_mul]; ring
    rw [hd_sc, hn_sc u₁, hn_sc u₂]
    have hg2_ne : γ ^ 2 ≠ 0 := pow_ne_zero 2 hγ
    have hden_u : (1 / 2 : ℝ) * (γ ^ 2 * normSq u₁ + γ ^ 2 * normSq u₂) =
        γ ^ 2 * ((1 / 2 : ℝ) * (normSq u₁ + normSq u₂)) := by ring
    rw [hden_u, mul_div_mul_left _ _ hg2_ne]
  have hbug : (a ^ 2 * dt ^ 4) / (a ^ 2 * dt ^ 4 + 2 * D * dt) < ε := by
    have hdt_ne : dt ≠ 0 := ne_of_gt hdt
    have hden_dt : 0 < a ^ 2 * dt ^ 3 + 2 * D := by positivity
    have h1ε : 0 < 1 - ε := by linarith
    have hsimp : (a ^ 2 * dt ^ 4) / (a ^ 2 * dt ^ 4 + 2 * D * dt) =
        (a ^ 2 * dt ^ 3) / (a ^ 2 * dt ^ 3 + 2 * D) := by
      have hden4 : a ^ 2 * dt ^ 4 + 2 * D * dt ≠ 0 := ne_of_gt (by positivity)
      field_simp [hdt_ne, ne_of_gt hden_dt, hden4]
    rw [hsimp, div_lt_iff₀ hden_dt]
    have hm := (lt_div_iff₀ h1ε).mp hsmall_dt
    nlinarith
  exact ⟨hcoh_val, hscale, hbug⟩

/-- Multi-step `NFE` scaling exponent doubling (`K⁻² → K⁻⁴`) and churn crossover. -/
theorem multistep_nfe_scaling_exponent_doubling_and_churn_crossover
    (K κ₁ κ₂ σ_sq : ℝ) (hK : 0 < K) (hκ₁ : 0 < κ₁) :
    let E₀ := fun s : ℝ => κ₁ / K ^ 2 + s / K
    let E₁ := fun s : ℝ => κ₂ / K ^ 4 + 2 * s / K
    let E_lam := fun (s lam : ℝ) =>
      κ₁ * (1 - lam) ^ 2 / K ^ 2 + κ₂ * lam ^ 2 / K ^ 4 + (1 + lam ^ 2) * s / K
    (κ₂ < κ₁ * K ^ 2 → E₁ 0 < E₀ 0 ∧ E₁ 0 / E₀ 0 = (κ₂ / κ₁) / K ^ 2) ∧
    (κ₁ * K ^ 2 - κ₂ < σ_sq * K ^ 3 → E₀ σ_sq < E₁ σ_sq) ∧
    (E_lam σ_sq 0 = E₀ σ_sq ∧ E_lam σ_sq 1 = E₁ σ_sq) := by
  intro E₀ E₁ E_lam
  have hK2 : 0 < K ^ 2 := pow_pos hK 2
  have hK4 : 0 < K ^ 4 := pow_pos hK 4
  have hK_ne : K ≠ 0 := ne_of_gt hK
  have hκ₁_ne : κ₁ ≠ 0 := ne_of_gt hκ₁
  refine ⟨?_, ?_, ?_⟩
  · intro hlt; dsimp only [E₀, E₁]; simp only [mul_zero, zero_div, add_zero]
    have hineq : κ₂ / K ^ 4 < κ₁ / K ^ 2 := by
      rw [div_lt_div_iff₀ hK4 hK2]
      calc κ₂ * K ^ 2 < (κ₁ * K ^ 2) * K ^ 2 := mul_lt_mul_of_pos_right hlt hK2
        _ = κ₁ * K ^ 4 := by ring
    exact ⟨hineq, by field_simp [hK_ne, hκ₁_ne]⟩
  · intro hchurn; dsimp only [E₀, E₁]
    have hrew : (κ₂ / K ^ 4 + 2 * σ_sq / K) - (κ₁ / K ^ 2 + σ_sq / K) =
        (σ_sq * K ^ 3 - (κ₁ * K ^ 2 - κ₂)) / K ^ 4 := by field_simp [hK_ne]; ring
    linarith [div_pos (by linarith : 0 < σ_sq * K ^ 3 - (κ₁ * K ^ 2 - κ₂)) hK4]
  · dsimp only [E_lam, E₀, E₁]; constructor <;> ring

/-! ## 2. Acceleration-Penalty Bias, `Carry-Dropout`, `PI-CFG`, & Orthogonal `AB2` -/

/-- Training-time trajectory-acceleration regularization induces irreducible terminal bias. -/
theorem traj_accel_reg_induces_irreducible_terminal_bias {d : ℕ}
    (x₀ v₀ a_star : Fin d → ℝ) (γ : ℝ) (hγ : 0 < γ) (ha : a_star ≠ 0) :
    let a_γ := (1 / (1 + γ)) • a_star
    (∀ a : Fin d → ℝ,
      (1 / 2 : ℝ) * normSq (a_γ - a_star) + (γ / 2) * normSq a_γ ≤
        (1 / 2 : ℝ) * normSq (a - a_star) + (γ / 2) * normSq a) ∧
    let x1_star := x₀ + v₀ + (1 / 2 : ℝ) • a_star
    let x1_reg := x₀ + v₀ + (1 / 2 : ℝ) • a_γ
    normSq (x1_reg - x1_star) = (1 / 4 : ℝ) * (γ / (1 + γ)) ^ 2 * normSq a_star ∧
    0 < normSq (x1_reg - x1_star) := by
  intro a_γ
  have h1γ_ne : 1 + γ ≠ 0 := ne_of_gt (by linarith)
  refine ⟨?_, ?_⟩
  · intro a
    have hdiff_nn : 0 ≤ ∑ i : Fin d, ((1 + γ) / 2) * (a i - a_star i / (1 + γ)) ^ 2 :=
      Finset.sum_nonneg fun i _ => mul_nonneg (by positivity) (sq_nonneg _)
    have hid :
        ((1 / 2 : ℝ) * normSq (a - a_star) + (γ / 2) * normSq a) -
          ((1 / 2 : ℝ) * normSq (a_γ - a_star) + (γ / 2) * normSq a_γ) =
        ∑ i : Fin d, ((1 + γ) / 2) * (a i - a_star i / (1 + γ)) ^ 2 := by
      unfold normSq
      simp only [a_γ, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Finset.mul_sum,
        ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => by field_simp [h1γ_ne]; ring
    linarith
  · intro x1_star x1_reg
    have hbias : normSq (x1_reg - x1_star) = (1 / 4 : ℝ) * (γ / (1 + γ)) ^ 2 * normSq a_star := by
      unfold normSq; rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => by
        simp only [x1_reg, x1_star, a_γ, Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
        field_simp [h1γ_ne]; ring
    have ha_pos : 0 < normSq a_star :=
      lt_of_le_of_ne (normSq_nonneg a_star) (Ne.symm ((normSq_eq_zero_iff a_star).not.mpr ha))
    have hpos : 0 < (1 / 4 : ℝ) * (γ / (1 + γ)) ^ 2 * normSq a_star := by positivity
    exact ⟨hbias, by linarith⟩

/-- Uncoupled conditional flow-matching (`CFM`) marginal acceleration penalty over an ensemble of
`K` conditional velocities `v_cond : Fin K → Fin d → ℝ`: by exact conditional bias–variance
decomposition, penalizing `lam_acc * c_marg² * ‖v‖₂²` shrinks the optimal predictor away from the
unbiased conditional mean `v_bar = (1/K) ∑_k v_cond(k)` (`v_reg ≠ v_bar`). -/
theorem uncoupled_cfm_marginal_acceleration_penalty_mean_bias {K d : ℕ}
    (v_cond : Fin K → Fin d → ℝ) (c_marg lam_acc : ℝ)
    (hK : 0 < K)
    (hv : ((1 / (K : ℝ)) • ∑ k : Fin K, v_cond k) ≠ 0)
    (hc : c_marg ≠ 0) (hlam : 0 < lam_acc) :
    let v_bar : Fin d → ℝ := (1 / (K : ℝ)) • ∑ k : Fin K, v_cond k
    let v_reg : Fin d → ℝ := (1 / (1 + lam_acc * c_marg ^ 2)) • v_bar
    let L_cfm := fun v : Fin d → ℝ =>
      (1 / (K : ℝ)) * (∑ k : Fin K, normSq (v - v_cond k)) +
        lam_acc * c_marg ^ 2 * normSq v
    (∀ v : Fin d → ℝ,
      (1 / (K : ℝ)) * (∑ k : Fin K, normSq (v - v_cond k)) =
        normSq (v - v_bar) + (1 / (K : ℝ)) * (∑ k : Fin K, normSq (v_cond k - v_bar))) ∧
    (∀ v : Fin d → ℝ, L_cfm v_reg ≤ L_cfm v) ∧
    (0 < normSq (v_reg - v_bar)) ∧
    (((1 / (1 + (0 : ℝ) * c_marg ^ 2)) • v_bar) = v_bar) := by
  intro v_bar v_reg L_cfm
  have hK_pos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr hK
  have hK_ne : (K : ℝ) ≠ 0 := ne_of_gt hK_pos
  have hc2 : 0 < c_marg ^ 2 := sq_pos_of_ne_zero hc
  have hpen : 0 < lam_acc * c_marg ^ 2 := mul_pos hlam hc2
  have hden : 0 < 1 + lam_acc * c_marg ^ 2 := by linarith
  have hden_ne : 1 + lam_acc * c_marg ^ 2 ≠ 0 := ne_of_gt hden
  have hbv : ∀ v : Fin d → ℝ,
      (1 / (K : ℝ)) * (∑ k : Fin K, normSq (v - v_cond k)) =
        normSq (v - v_bar) + (1 / (K : ℝ)) * (∑ k : Fin K, normSq (v_cond k - v_bar)) := by
    intro v
    have hlhs : (∑ k : Fin K, normSq (v - v_cond k)) =
        ∑ i : Fin d, ∑ k : Fin K, (v i - v_cond k i) ^ 2 := by
      unfold normSq; simp only [Pi.sub_apply]; exact Finset.sum_comm
    have hrhs : (∑ k : Fin K, normSq (v_cond k - v_bar)) =
        ∑ i : Fin d, ∑ k : Fin K, (v_cond k i - v_bar i) ^ 2 := by
      unfold normSq; simp only [Pi.sub_apply]; exact Finset.sum_comm
    rw [hlhs, hrhs]
    unfold normSq
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hvbar_i : (K : ℝ) * v_bar i = ∑ k : Fin K, v_cond k i := by
      simp only [v_bar, Pi.smul_apply, smul_eq_mul, Finset.sum_apply]
      field_simp [hK_ne]
    have hsum_diff : (∑ k : Fin K, (v_bar i - v_cond k i)) = 0 := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          nsmul_eq_mul, hvbar_i, sub_self]
    have hexp_k :
        (∑ k : Fin K, (v i - v_cond k i) ^ 2) =
          (K : ℝ) * (v i - v_bar i) ^ 2 +
            2 * (v i - v_bar i) * (∑ k : Fin K, (v_bar i - v_cond k i)) +
            (∑ k : Fin K, (v_cond k i - v_bar i) ^ 2) := by
      have h1 : (∑ k : Fin K, (v i - v_cond k i) ^ 2) =
          (∑ k : Fin K, ((v i - v_bar i) ^ 2 +
            2 * (v i - v_bar i) * (v_bar i - v_cond k i) +
            (v_cond k i - v_bar i) ^ 2)) :=
        Finset.sum_congr rfl fun k _ => by ring
      rw [h1, Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_const,
          Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum]
    simp only [Pi.sub_apply]
    rw [hexp_k, hsum_diff]
    field_simp [hK_ne]
    ring
  refine ⟨hbv, ?_, ?_, by simp⟩
  · intro v
    dsimp only [L_cfm]
    rw [hbv v_reg, hbv v]
    have hdiff_nn : 0 ≤ ∑ i : Fin d,
        (1 + lam_acc * c_marg ^ 2) * (v i - v_bar i / (1 + lam_acc * c_marg ^ 2)) ^ 2 :=
      Finset.sum_nonneg fun i _ => mul_nonneg (le_of_lt hden) (sq_nonneg _)
    have hquad :
        (normSq (v - v_bar) + lam_acc * c_marg ^ 2 * normSq v) -
          (normSq (v_reg - v_bar) + lam_acc * c_marg ^ 2 * normSq v_reg) =
        ∑ i : Fin d,
          (1 + lam_acc * c_marg ^ 2) * (v i - v_bar i / (1 + lam_acc * c_marg ^ 2)) ^ 2 := by
      unfold normSq
      simp only [v_reg, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Finset.mul_sum,
        ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => by field_simp [hden_ne]; ring
    linarith
  · have hbar_pos : 0 < normSq v_bar :=
      lt_of_le_of_ne (normSq_nonneg v_bar) (Ne.symm ((normSq_eq_zero_iff v_bar).not.mpr hv))
    have hbias_eq :
        normSq (v_reg - v_bar) =
          ((lam_acc * c_marg ^ 2) / (1 + lam_acc * c_marg ^ 2)) ^ 2 * normSq v_bar := by
      unfold normSq
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => by
        simp only [v_reg, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
        field_simp [hden_ne]; ring
    rw [hbias_eq]
    positivity

/-- Bernoulli `Carry-Dropout` breaks `K = 1` vs. `K ≥ 2` carry gauge degeneracy (`LLaDA`). -/
theorem carry_dropout_breaks_gauge_degeneracy {d : ℕ}
    (y_cold y_full δ : Fin d → ℝ) (p_drop : ℝ)
    (hp0 : 0 < p_drop) (hp1 : p_drop < 1) (hδ : δ ≠ 0) :
    (normSq (((y_cold + δ) + ((y_full - y_cold) - δ)) - y_full) = 0 ∧
     0 < normSq ((y_cold + δ) - y_cold)) ∧
    (∀ f g : Fin d → ℝ,
      p_drop * normSq (f - y_cold) + (1 - p_drop) * normSq ((f + g) - y_full) = 0 ↔
        f = y_cold ∧ g = y_full - y_cold) := by
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · have hz : ((y_cold + δ) + ((y_full - y_cold) - δ)) - y_full = 0 := by ext i; simp
    rw [hz]; exact (normSq_eq_zero_iff 0).mpr rfl
  · have hd : (y_cold + δ) - y_cold = δ := by ext i; simp
    rw [hd]; exact lt_of_le_of_ne (normSq_nonneg δ) (Ne.symm ((normSq_eq_zero_iff δ).not.mpr hδ))
  · intro f g
    have h1p : 0 < 1 - p_drop := by linarith
    constructor
    · intro hzero
      have hnn1 : 0 ≤ p_drop * normSq (f - y_cold) := mul_nonneg (le_of_lt hp0) (normSq_nonneg _)
      have hnn2 : 0 ≤ (1 - p_drop) * normSq ((f + g) - y_full) :=
        mul_nonneg (le_of_lt h1p) (normSq_nonneg _)
      have hf : f = y_cold := sub_eq_zero.mp ((normSq_eq_zero_iff _).mp (by nlinarith))
      have hfg : (f + g) - y_full = 0 := (normSq_eq_zero_iff _).mp (by nlinarith)
      refine ⟨hf, ?_⟩
      ext i; have hi := congr_fun hfg i; have hfi := congr_fun hf i
      simp only [Pi.sub_apply, Pi.add_apply, Pi.zero_apply] at hi hfi ⊢; linarith
    · rintro ⟨hfeq, hgeq⟩; rw [hfeq, hgeq]
      have hz1 : y_cold - y_cold = (0 : Fin d → ℝ) := sub_self y_cold
      have hz2 : (y_cold + (y_full - y_cold)) - y_full = (0 : Fin d → ℝ) := by ext i; simp
      rw [hz1, hz2, (normSq_eq_zero_iff 0).mpr rfl]; ring

/-- Orthogonal `PI-CFG` eliminates parallel streamline speed overshoot while keeping `100%` steering. -/
theorem cfg_parallel_overshoot_vs_orthogonal_pi_cfg {d : ℕ}
    (v_c Δv_orth : Fin d → ℝ) (α w : ℝ)
    (hvc : v_c ≠ 0) (hα : 0 < α) (hw : 1 < w)
    (horth : dotProduct v_c Δv_orth = 0) :
    let v_cfg := v_c + (w - 1) • ((α • v_c) + Δv_orth)
    let v_picfg := v_c + (w - 1) • Δv_orth
    dotProduct v_cfg v_c = (1 + (w - 1) * α) * normSq v_c ∧
    normSq v_c < dotProduct v_cfg v_c ∧
    dotProduct v_picfg v_c = normSq v_c ∧
    normSq (v_picfg - v_c) = (w - 1) ^ 2 * normSq Δv_orth := by
  intro v_cfg v_picfg
  have hvc_pos : 0 < normSq v_c :=
    lt_of_le_of_ne (normSq_nonneg v_c) (Ne.symm ((normSq_eq_zero_iff v_c).not.mpr hvc))
  have horth_sym : dotProduct Δv_orth v_c = 0 := by rw [dotProduct_comm, horth]
  have hcfg_dot : dotProduct v_cfg v_c = (1 + (w - 1) * α) * normSq v_c := by
    dsimp only [v_cfg]
    rw [add_dotProduct, smul_dotProduct, add_dotProduct, smul_dotProduct,
      ← normSq_eq_dotProduct, horth_sym, smul_eq_mul, smul_eq_mul]; ring
  have hover : normSq v_c < dotProduct v_cfg v_c := by
    rw [hcfg_dot]; linarith [mul_pos (mul_pos (by linarith : 0 < w - 1) hα) hvc_pos]
  have hpicfg_dot : dotProduct v_picfg v_c = normSq v_c := by
    dsimp only [v_picfg]
    rw [add_dotProduct, smul_dotProduct, ← normSq_eq_dotProduct, horth_sym, smul_eq_mul,
      mul_zero, add_zero]
  have hsteer : normSq (v_picfg - v_c) = (w - 1) ^ 2 * normSq Δv_orth := by
    have hdiff : v_picfg - v_c = (w - 1) • Δv_orth := add_sub_cancel_left v_c _
    rw [hdiff]; unfold normSq; rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring
  exact ⟨hcfg_dot, hover, hpicfg_dot, hsteer⟩

/-- Orthogonal Adams–Bashforth predictor–corrector achieves zero collinear overshoot along straight
flow rays. -/
theorem flow_orthogonal_adams_bashforth_predictor_corrector_zero_collinear_overshoot {d : ℕ}
    (v dv : Fin d → ℝ) (lam : ℝ)
    (hv_pos : 0 < normSq v) (hlam_ne : lam ≠ 0) :
    let dv_perp : Fin d → ℝ := dv - (dotProduct v dv / normSq v) • v
    let dv_col : Fin d → ℝ := lam • v
    let dv_col_perp : Fin d → ℝ := dv_col - (dotProduct v dv_col / normSq v) • v
    (dotProduct v dv_perp = 0) ∧
    (dv_col_perp = 0 ∧ v + (1 / 2 : ℝ) • dv_col_perp = v) ∧
    (v + (1 / 4 : ℝ) • dv_col ≠ v) := by
  dsimp only
  have hns : dotProduct v v = normSq v := (normSq_eq_dotProduct v).symm
  have hv_norm_ne : normSq v ≠ 0 := ne_of_gt hv_pos
  have hv_ne : v ≠ 0 := fun hv0 => hv_norm_ne ((normSq_eq_zero_iff v).mpr hv0)
  refine ⟨?_, ?_, ?_⟩
  · rw [dotProduct_sub, dotProduct_smul, hns, smul_eq_mul, div_mul_cancel₀ _ hv_norm_ne, sub_self]
  · have hcp : lam • v - (dotProduct v (lam • v) / normSq v) • v = 0 := by
      rw [dotProduct_smul, hns, smul_eq_mul, mul_div_cancel_right₀ _ hv_norm_ne, sub_self]
    exact ⟨hcp, by rw [hcp, smul_zero, add_zero]⟩
  · intro heq
    have h0 : ((1 / 4 : ℝ) * lam) • v = 0 := by
      rw [← smul_smul]; ext i; have hi := congr_fun heq i
      simp only [Pi.add_apply, Pi.zero_apply] at hi ⊢; linarith
    exact hv_ne ((smul_eq_zero.mp h0).resolve_left (mul_ne_zero (by norm_num) hlam_ne))

end

end Conserver
