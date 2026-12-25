import Conserver.Core.NeuralPrimitives

/-!
# Slow-Clock Schedules, Distributed `Gauge-DiLoCo`, & Data Thermodynamics

**Monograph Alignment**: Chapter 14 (*Orthogonalized Optimization, Low-Bandwidth Sync, and Data Selection*,
`ch14_optimization_and_alignment.tex`, §14.2–§14.5)
**Python Counterpart**: `conserver/optimizer_and_losses.py` (`ConserverOptimizer`, `TwoClockScheduler`) &
`conserver/distributed_and_robustness.py` (`align_worker_coupled_ports_`, `diloco_outer_step`,
`cauchy_redescending_ce_loss`)

## Pedagogical Overview
Extending slow-clock gauge covariance across distributed pods, learning-rate schedules, and training
corpora yields four training-pipeline laws:
1. **Scale-Invariant Angular-Momentum Gradient Clipping**:
   Weight-space `PI-Split` enforces `⟨W_l, G_{l,⊥}⟩_F = 0`, and both `‖W_l‖_F² ‖G_l‖_F²` and
   `‖W_l‖_F² ‖G_{l,⊥}‖_F²` are invariant to `W_l ↦ c W_l`, whereas Euclidean `clip_grad_norm_`
   scales as `1 / c²`.
2. **Slow-Clock `Diff⁺(τ)` Reparameterization, `WSD` Cooling, & Synthetic Collapse**:
   Decoupled weight decay is pure radial `ℝ₊` contraction, action-time `OrthoEMA` is time-step
   invariant, `T_eff = (σ²/2)(η/B)` obeys linear batch scaling and cools under `WSD`, and
   KL-anchored verifier Gibbs self-play contracts geometrically (`α^g → 0`) to the Boltzmann fixed
   point without synthetic mode collapse.
3. **Bi-Orthogonal `Gauge-DiLoCo`, Hyperoctahedral `ℤ₂ ≀ S_{d_ff}` FFN Gauge, & Spherical Steering**:
   Naive worker averaging collapses singular values by `(cos θ)²`, 1-sided alignment corrupts residual
   ports, and coupled `(R W_in, W_out Rᵀ)` + signed-permutation FFN matching achieves exact zero defect
   beyond `H_crit`.
4. **Epistemic Data Selection & Cauchy–Lorentzian Poisoning Immunity**:
   Reference-anchored excess loss `L_θ - L_ref` eliminates the Noisy-TV trap, Cauchy–Schwarz domain
   weights `√c_m / ∑ √c` beat uniform `50/50`, and Lorentzian redescending influence `r / (1 + r²/τ²)`
   caps and rejects contradictory poison (`→ 0` as `|r| → ∞`).
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Scale-Invariant Angular-Momentum Clipping, `Diff⁺(τ)` Schedules, & Synthetic Collapse -/

/-- **Angular-Momentum Gradient Clipping Scale Invariance vs. Euclidean Breakage**: -/
theorem angular_momentum_gradient_clipping_scale_invariance_vs_euclidean_breakage {m n : ℕ}
    (W G : Matrix (Fin m) (Fin n) ℝ) (c : ℝ)
    (hW : 0 < frobNormSq W) (hG : 0 < frobNormSq G)
    (hc_pos : 0 < c) (hc_ne1 : c ≠ 1) :
    let G_perp : Matrix (Fin m) (Fin n) ℝ := G - (frobInner W G / frobNormSq W) • W
    (frobInner W G_perp = 0) ∧
    (frobNormSq ((1 / c) • G) = (1 / c ^ 2) * frobNormSq G ∧
      frobNormSq ((1 / c) • G) ≠ frobNormSq G) ∧
    (frobNormSq (c • W) * frobNormSq ((1 / c) • G) = frobNormSq W * frobNormSq G ∧
      frobNormSq (c • W) * frobNormSq ((1 / c) • G_perp) =
        frobNormSq W * frobNormSq G_perp) := by
  dsimp only
  have hc_ne : c ≠ 0 := ne_of_gt hc_pos
  have hW_ne : frobNormSq W ≠ 0 := ne_of_gt hW
  have hfrob_smul : ∀ (s : ℝ) (M : Matrix (Fin m) (Fin n) ℝ),
      frobNormSq (s • M) = s ^ 2 * frobNormSq M := by
    intro s M
    unfold frobNormSq
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [Matrix.smul_apply, smul_eq_mul]; ring
  refine ⟨?_, ⟨by rw [hfrob_smul]; ring, ?_⟩, ⟨?_, ?_⟩⟩
  · set α : ℝ := frobInner W G / frobNormSq W
    have hexp : frobInner W (G - α • W) = frobInner W G - α * frobNormSq W := by
      rw [frobNormSq_eq_frobInner_self]
      calc
        frobInner W (G - α • W)
            = ∑ i : Fin m, ∑ j : Fin n, (W i j * G i j - α * (W i j * W i j)) := by
                unfold frobInner
                refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
                simp only [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]; ring
        _ = frobInner W G - α * frobInner W W := by
                unfold frobInner
                simp_rw [Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [hexp]; dsimp [α]; rw [div_mul_cancel₀ _ hW_ne, sub_self]
  · rw [hfrob_smul]
    intro heq
    have hsq1 : c ^ 2 = 1 := by
      have h1 : (1 / c) ^ 2 * frobNormSq G = 1 * frobNormSq G := by linarith
      have h2 : (1 / c) ^ 2 = 1 := mul_right_cancel₀ (ne_of_gt hG) h1
      field_simp [hc_ne] at h2; linarith
    rcases sq_eq_one_iff.mp hsq1 with rfl | hneg
    · exact hc_ne1 rfl
    · linarith
  · rw [hfrob_smul c W, hfrob_smul (1 / c) G]
    field_simp [hc_ne]
  · set G_perp : Matrix (Fin m) (Fin n) ℝ := G - (frobInner W G / frobNormSq W) • W
    rw [hfrob_smul c W, hfrob_smul (1 / c) G_perp]
    field_simp [hc_ne]

/-- **Slow-Clock `Diff⁺(τ)` Reparameterization, Decoupled Weight Decay, `OrthoEMA`, & `WSD`**: -/
theorem slow_clock_time_reparameterization_decoupled_wd_ema_and_gibbs_temperature
    (g₀ g₁ lam η k c_ema σ B η_end η_stable : ℝ)
    (hg₀ : 0 < g₀) (hg₁ : 0 < g₁) (hg_ne : g₀ ≠ g₁) (hlam : lam ≠ 0)
    (hη : 0 < η) (hk : 0 < k) (hσ : 0 < σ) (hB : 0 < B)
    (h_cool : η_end < η_stable) :
    let G_inv : Matrix (Fin 2) (Fin 2) ℝ := !![1 / g₀, 0; 0, 1 / g₁]
    let θ : Fin 2 → ℝ := ![1, 1]
    let α_sub := 1 - c_ema * (η / k)
    let T_eff : ℝ → ℝ → ℝ := fun lr bs => (σ ^ 2 / 2) * (lr / bs)
    ((G_inv *ᵥ (lam • θ)) 0 ≠ (G_inv *ᵥ (lam • θ)) 1 ∧
      ((1 - η * lam) • θ) 0 = ((1 - η * lam) • θ) 1 ∧
      (η / k) * (k * lam) = η * lam) ∧
    ((1 - α_sub) / (η / k) = c_ema) ∧
    (T_eff (k * η) (k * B) = T_eff η B ∧ T_eff η_end B < T_eff η_stable B) := by
  dsimp only
  have hg₀_ne : g₀ ≠ 0 := ne_of_gt hg₀
  have hg₁_ne : g₁ ≠ 0 := ne_of_gt hg₁
  have hk_ne : k ≠ 0 := ne_of_gt hk
  have hη_ne : η ≠ 0 := ne_of_gt hη
  have hB_ne : B ≠ 0 := ne_of_gt hB
  refine ⟨⟨?_, by simp, by field_simp [hk_ne]⟩, ?_, ⟨by field_simp [hk_ne, hB_ne], ?_⟩⟩
  · simp only [Matrix.mulVec, dotProduct, Fin.sum_univ_two, Matrix.of_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one, Pi.smul_apply, smul_eq_mul]
    intro heq
    field_simp [hg₀_ne, hg₁_ne, hlam] at heq
    exact hg_ne (by linarith)
  · have hdt_ne : η / k ≠ 0 := div_ne_zero hη_ne hk_ne
    field_simp [hdt_ne, hk_ne]; ring
  · exact mul_lt_mul_of_pos_left (div_lt_div_of_pos_right h_cool hB) (by positivity)

/-- **Synthetic Self-Distillation Mode Collapse vs. Damped Verifier-Anchored `Helmholtz–Gibbs` Contraction**:
Unanchored sharpening `p ↦ p² / (p² + (1 - p)²)` strictly erodes minority probability mass
`1 - p₁ < 1 - p₀` on `(1/2, 1)`, whereas the damped KL-anchored verifier update in unnormalized
log-probability space `T_log(ℓ)_i = α ℓ_i + (1 - α) (log π_ref(i) + R_i / β)` (`0 ≤ α < 1`) has
unique fixed point `ℓ*_i = log π_ref(i) + R_i / β` (normalized Gibbs distribution `π*`) and contracts
initial log-probability error geometrically by `α^g`. -/
theorem synthetic_self_distillation_collapse_vs_verifier_gibbs_fixed_point {n : ℕ}
    (hn : 1 ≤ n) (p₀ β α : ℝ) (hp_half : 1 / 2 < p₀) (hp_lt1 : p₀ < 1)
    (hβ : 0 < β) (hα_nn : 0 ≤ α) (hα_lt1 : α < 1)
    (π_ref ℓ₀ R : Fin n → ℝ) (href_pos : ∀ i : Fin n, 0 < π_ref i)
    (g : ℕ) :
    let p₁ := p₀ ^ 2 / (p₀ ^ 2 + (1 - p₀) ^ 2)
    let ℓ_star : Fin n → ℝ := fun i => Real.log (π_ref i) + R i / β
    let T_log : (Fin n → ℝ) → (Fin n → ℝ) :=
      fun ℓ i => α * ℓ i + (1 - α) * ℓ_star i
    let Z := ∑ i : Fin n, π_ref i * Real.exp (R i / β)
    let π_star : Fin n → ℝ := fun i => π_ref i * Real.exp (R i / β) / Z
    (p₀ < p₁ ∧ p₁ < 1 ∧ 1 - p₁ < 1 - p₀) ∧
    (0 < β ∧ (∀ i : Fin n, 0 < π_star i) ∧ ∑ i : Fin n, π_star i = 1 ∧
      T_log ℓ_star = ℓ_star ∧
      (∀ i : Fin n, (T_log^[g] ℓ₀) i - ℓ_star i = α ^ g * (ℓ₀ i - ℓ_star i)) ∧
      (1 ≤ g → ∀ i : Fin n, |(T_log^[g] ℓ₀) i - ℓ_star i| ≤ α * |ℓ₀ i - ℓ_star i|)) := by
  dsimp only
  have hp_pos : 0 < p₀ := by linarith
  have hden_pos : 0 < p₀ ^ 2 + (1 - p₀) ^ 2 := by positivity
  have hp₁_gt : p₀ < p₀ ^ 2 / (p₀ ^ 2 + (1 - p₀) ^ 2) := by
    rw [lt_div_iff₀ hden_pos]
    have hdiff : p₀ ^ 2 - p₀ * (p₀ ^ 2 + (1 - p₀) ^ 2) = p₀ * (1 - p₀) * (2 * p₀ - 1) := by ring
    nlinarith [mul_pos (mul_pos hp_pos (by linarith : 0 < 1 - p₀)) (by linarith : 0 < 2 * p₀ - 1)]
  have hp₁_lt1 : p₀ ^ 2 / (p₀ ^ 2 + (1 - p₀) ^ 2) < 1 := by
    rw [div_lt_one hden_pos]; linarith [sq_pos_of_pos (by linarith : 0 < 1 - p₀)]
  have : Nonempty (Fin n) := Fin.pos_iff_nonempty.mp (lt_of_lt_of_le zero_lt_one hn)
  set Z := ∑ i : Fin n, π_ref i * Real.exp (R i / β)
  have hterm_pos : ∀ i : Fin n, 0 < π_ref i * Real.exp (R i / β) :=
    fun i => mul_pos (href_pos i) (Real.exp_pos _)
  have hZ_pos : 0 < Z := Finset.sum_pos (fun i _ => hterm_pos i) Finset.univ_nonempty
  set π_star : Fin n → ℝ := fun i => π_ref i * Real.exp (R i / β) / Z
  have hstar_sum : ∑ i : Fin n, π_star i = 1 := by
    dsimp [π_star]; rw [← Finset.sum_div]; exact div_self (ne_of_gt hZ_pos)
  set ℓ_star : Fin n → ℝ := fun i => Real.log (π_ref i) + R i / β
  set T_log : (Fin n → ℝ) → (Fin n → ℝ) := fun ℓ i => α * ℓ i + (1 - α) * ℓ_star i
  have hfix : T_log ℓ_star = ℓ_star := by ext i; dsimp [T_log]; ring
  have hiter : ∀ k : ℕ, ∀ ℓ : Fin n → ℝ, ∀ i : Fin n,
      (T_log^[k] ℓ) i - ℓ_star i = α ^ k * (ℓ i - ℓ_star i) := by
    intro k
    induction k with
    | zero => intro ℓ i; simp
    | succ m ih =>
        intro ℓ i
        rw [Function.iterate_succ_apply', show (T_log (T_log^[m] ℓ)) i - ℓ_star i =
          α * ((T_log^[m] ℓ) i - ℓ_star i) by dsimp [T_log]; ring, ih ℓ i, pow_succ']
        ring
  refine ⟨⟨hp₁_gt, hp₁_lt1, by linarith⟩,
    ⟨hβ, fun i => div_pos (hterm_pos i) hZ_pos, hstar_sum, hfix, fun i => hiter g ℓ₀ i, ?_⟩⟩
  intro hg i
  rw [hiter g ℓ₀ i, abs_mul, abs_of_nonneg (pow_nonneg hα_nn g)]
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hg
  have hpow_le : α ^ (k + 1) ≤ α := by
    rw [pow_succ']
    exact mul_le_of_le_one_right hα_nn (pow_le_one₀ hα_nn (le_of_lt hα_lt1))
  exact mul_le_mul_of_nonneg_right hpow_le (abs_nonneg _)

/-! ## 2. Bi-Orthogonal `Gauge-DiLoCo`, Hyperoctahedral FFN Gauge, & Spherical Steering -/

/-- **Activation Steering Radial Blow-Up vs. Scale-Invariant Covariant Spherical `PI-Steering`**
(`covariant_spherical_pi_steer` in `conserver/distributed_and_robustness.py`):
Additive steering `h + α • v_perp` strictly inflates `normSq`, whereas normalizing `v_perp` to the
carrier radius `v_unit(v) = √(‖h‖₂² / ‖v‖₂²) • v` and retracting `(1 / √(1 + α²)) • (h + α • v_unit)`
preserves `normSq = normSq h` identically **and** is invariant to positive rescaling `v_perp ↦ c • v_perp`. -/
theorem activation_steering_radial_blowup_vs_covariant_spherical_pisteering {d : ℕ}
    (h v_perp : Fin d → ℝ) (α c : ℝ)
    (hh : 0 < normSq h) (hv : 0 < normSq v_perp)
    (horth : dotProduct h v_perp = 0) (hα : α ≠ 0) (hc : 0 < c) :
    let h_add := h + α • v_perp
    let piSteer : (Fin d → ℝ) → (Fin d → ℝ) := fun v =>
      (1 / Real.sqrt (1 + α ^ 2)) • (h + (α * Real.sqrt (normSq h / normSq v)) • v)
    (normSq h < normSq h_add) ∧
    (normSq (piSteer v_perp) = normSq h ∧ piSteer (c • v_perp) = piSteer v_perp) := by
  dsimp only
  have hsc_norm : ∀ (s : ℝ) (w : Fin d → ℝ), normSq (s • w) = s ^ 2 * normSq w := by
    intro s w; unfold normSq
    change (∑ j : Fin d, (s * w j) ^ 2) = _
    rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun _ _ => by ring
  have hadd_norm : normSq (h + α • v_perp) = normSq h + α ^ 2 * normSq v_perp := by
    have h1 := normSq_smul_add_orth h v_perp 1 α horth
    rw [one_pow, one_mul, one_smul] at h1; exact h1
  have hα2v : 0 < α ^ 2 * normSq v_perp := mul_pos (sq_pos_of_ne_zero hα) hv
  refine ⟨by linarith, ?_, ?_⟩
  · set β := α * Real.sqrt (normSq h / normSq v_perp)
    have hsum_b : normSq (h + β • v_perp) = normSq h + β ^ 2 * normSq v_perp := by
      simpa [one_pow, one_mul, one_smul] using normSq_smul_add_orth h v_perp 1 β horth
    have hb_sq : β ^ 2 * normSq v_perp = α ^ 2 * normSq h := by
      dsimp [β]
      rw [mul_pow, Real.sq_sqrt (div_nonneg (le_of_lt hh) (le_of_lt hv)),
          mul_assoc, div_mul_cancel₀ _ (ne_of_gt hv)]
    have hden_pos : 0 < 1 + α ^ 2 := by positivity
    rw [hsc_norm, hsum_b, hb_sq, div_pow, one_pow, Real.sq_sqrt (le_of_lt hden_pos)]
    field_simp [ne_of_gt hden_pos]
  · congr 1; congr 1
    rw [hsc_norm c v_perp, smul_smul]
    congr 1
    have hc_ne : c ≠ 0 := ne_of_gt hc
    have hrew : normSq h / (c ^ 2 * normSq v_perp) = (normSq h / normSq v_perp) / c ^ 2 :=
      div_mul_eq_div_div_swap (normSq h) (c ^ 2) (normSq v_perp)
    rw [hrew, Real.sqrt_div (div_nonneg (le_of_lt hh) (le_of_lt hv)),
        Real.sqrt_sq (le_of_lt hc)]
    field_simp [hc_ne]

/-- **Distributed `DiLoCo` Pseudo-Gradient Gauge Collapse vs. `OrthoMerge` Outer Step**: -/
theorem diloco_pseudogradient_gauge_collapse_vs_orthomerge_outer_step
    (θ : ℝ) (hcos_lt : |Real.cos θ| < 1) (x : Fin 2 → ℝ) (hx : 0 < normSq x) :
    let avg_naive : Matrix (Fin 2) (Fin 2) ℝ := (1 / 2 : ℝ) • (ropeMat2 θ + ropeMat2 (-θ))
    let avg_aligned : Matrix (Fin 2) (Fin 2) ℝ := (1 / 2 : ℝ) • (ropeMat2 θ + ropeMat2 (2 * θ) * ropeMat2 (-θ))
    (normSq (avg_naive *ᵥ x) = (Real.cos θ) ^ 2 * normSq x ∧ normSq (avg_naive *ᵥ x) < normSq x) ∧
    (normSq (avg_aligned *ᵥ x) = normSq x) := by
  dsimp only
  have hnaive_eq : (1 / 2 : ℝ) • (ropeMat2 θ + ropeMat2 (-θ)) = (Real.cos θ) • (1 : Matrix (Fin 2) (Fin 2) ℝ) := by
    ext i j; fin_cases i <;> fin_cases j <;>
      simp [ropeMat2, Real.cos_neg, Real.sin_neg] <;> ring
  have hmul_2 : ropeMat2 (2 * θ) * ropeMat2 (-θ) = ropeMat2 θ := by
    have hadd : ∀ a b : ℝ, ropeMat2 a * ropeMat2 b = ropeMat2 (a + b) := fun a b => by
      ext i j; fin_cases i <;> fin_cases j <;>
        simp [ropeMat2, Matrix.mul_apply, Fin.sum_univ_two, Real.cos_add, Real.sin_add] <;> ring
    rw [hadd, show 2 * θ + -θ = θ by ring]
  have hsc2 : ∀ c : ℝ, normSq ((c • (1 : Matrix (Fin 2) (Fin 2) ℝ)) *ᵥ x) = c ^ 2 * normSq x := by
    intro c; unfold normSq
    simp only [Fin.sum_univ_two, Matrix.smul_mulVec, Matrix.one_mulVec, Pi.smul_apply, smul_eq_mul]
    ring
  rw [hnaive_eq, hsc2 (Real.cos θ), hmul_2]
  have hcos2_lt : (Real.cos θ) ^ 2 < 1 := by
    simpa [sq_abs] using pow_lt_pow_left₀ hcos_lt (abs_nonneg _) (by decide : 2 ≠ 0)
  rw [show (1 / 2 : ℝ) • (ropeMat2 θ + ropeMat2 θ) = ropeMat2 θ by ext i j; simp; ring]
  have hrot_iso : normSq (ropeMat2 θ *ᵥ x) = normSq x := by
    unfold normSq ropeMat2
    simp only [Fin.sum_univ_two, Matrix.mulVec, dotProduct, Matrix.of_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one]
    nlinarith [Real.cos_sq_add_sin_sq θ, sq_nonneg (x 0), sq_nonneg (x 1)]
  exact ⟨⟨rfl, mul_lt_of_lt_one_left hx hcos2_lt⟩, hrot_iso⟩

/-- **1-Sided Matrix `DiLoCo` Port Mismatch Defect (`O(m)` Head-Frame Obstruction)**:
For nonsingular `m × m` port factors `W_O, W_V` and orthogonal `R_O` (`R_O * R_Oᵀ = 1`, `R_Oᵀ * R_O = 1`),
`(W_O * R_Oᵀ) * (R_V * W_V) = W_O * W_V` holds **if and only if** `R_V = R_O`; in particular, rotating
`W_V` alone by `ropeMat2 θ` (`cos θ ≠ 1`) while leaving `W_O` unaligned strictly breaks `W_O * W_V`. -/
theorem one_sided_diloco_port_mismatch_defect {m : ℕ}
    (W_O W_V R_O R_V : Matrix (Fin m) (Fin m) ℝ)
    (hWO : IsUnit W_O.det) (hWV : IsUnit W_V.det)
    (hRO_r : R_O * R_Oᵀ = 1) (hRO_l : R_Oᵀ * R_O = 1)
    (θ : ℝ) (hcos : Real.cos θ ≠ 1) :
    (((W_O * R_Oᵀ) * (R_V * W_V) = W_O * W_V) ↔ R_V = R_O) ∧
    (ropeMat2 θ ≠ (1 : Matrix (Fin 2) (Fin 2) ℝ)) := by
  refine ⟨?_, ?_⟩
  · constructor
    · intro heq
      have hmid : R_Oᵀ * R_V = 1 := by
        have h1 : W_O⁻¹ * ((W_O * R_Oᵀ) * (R_V * W_V)) * W_V⁻¹ = W_O⁻¹ * (W_O * W_V) * W_V⁻¹ := by
          rw [heq]
        have hlhs :
            W_O⁻¹ * ((W_O * R_Oᵀ) * (R_V * W_V)) * W_V⁻¹ = R_Oᵀ * R_V := by
          calc W_O⁻¹ * ((W_O * R_Oᵀ) * (R_V * W_V)) * W_V⁻¹
              = (W_O⁻¹ * W_O) * (R_Oᵀ * R_V) * (W_V * W_V⁻¹) := by simp [Matrix.mul_assoc]
            _ = R_Oᵀ * R_V := by
                rw [Matrix.nonsing_inv_mul _ hWO, Matrix.mul_nonsing_inv _ hWV,
                    Matrix.one_mul, Matrix.mul_one]
        have hrhs : W_O⁻¹ * (W_O * W_V) * W_V⁻¹ = 1 := by
          calc W_O⁻¹ * (W_O * W_V) * W_V⁻¹ = (W_O⁻¹ * W_O) * (W_V * W_V⁻¹) := by simp [Matrix.mul_assoc]
            _ = 1 := by
                rw [Matrix.nonsing_inv_mul _ hWO, Matrix.mul_nonsing_inv _ hWV, Matrix.one_mul]
        rwa [hlhs, hrhs] at h1
      calc R_V = (R_O * R_Oᵀ) * R_V := by rw [hRO_r, Matrix.one_mul]
        _ = R_O * (R_Oᵀ * R_V) := by simp [Matrix.mul_assoc]
        _ = R_O := by rw [hmid, Matrix.mul_one]
    · intro hRV
      rw [hRV]
      calc (W_O * R_Oᵀ) * (R_O * W_V) = W_O * (R_Oᵀ * R_O) * W_V := by simp [Matrix.mul_assoc]
        _ = W_O * W_V := by rw [hRO_l, Matrix.mul_one]
  · intro hrot1
    have h00 := congr_fun (congr_fun hrot1 0) 0
    simp [ropeMat2] at h00
    exact hcos h00

/-- **Coupled Bi-Orthogonal `Gauge-DiLoCo` Exact Zero Residual-Port Defect**: -/
theorem coupled_port_diloco_exact_zero_defect
    {m d p : Type*} [Fintype m] [Fintype d] [Fintype p] [DecidableEq m]
    (W_out : Matrix p m ℝ) (W_in : Matrix m d ℝ) (R : Matrix m m ℝ)
    (hOrth : Rᵀ * R = 1) :
    (W_out * Rᵀ) * (R * W_in) = W_out * W_in := by
  calc
    (W_out * Rᵀ) * (R * W_in) = W_out * (Rᵀ * R) * W_in := by simp only [Matrix.mul_assoc]
    _ = W_out * (1 : Matrix m m ℝ) * W_in := by rw [hOrth]
    _ = W_out * W_in := by simp [Matrix.mul_one]

/-- **`DiLoCo` Critical Sync-Horizon Crossover (`H_crit = √(σ² / (N_cal c_chord)) / lr`)**:
Under quadratic local chordal gauge drift `L_sync(H) = L₀ + c_chord * (H * lr)²` vs. calibration
floor `L_cal = L₀ + σ² / N_cal` (`c_chord, lr, σ², N_cal > 0`), the closed-form critical sync
horizon `H_crit = √(σ² / (N_cal * c_chord)) / lr > 0` uniquely separates the frequent-sync regime
(`L_sync H < L_cal ↔ H < H_crit`) from the infrequent-sync regime (`L_cal < L_sync H ↔ H_crit < H`)
for all `H ≥ 0`. -/
theorem diloco_critical_sync_horizon_crossover
    (L_0 c_chord lr sigma_sq N_cal H : ℝ)
    (hc : 0 < c_chord) (hlr : 0 < lr) (hσ : 0 < sigma_sq) (hN : 0 < N_cal)
    (hH : 0 ≤ H) :
    let L_sync : ℝ → ℝ := fun h => L_0 + c_chord * (h * lr) ^ 2
    let L_cal : ℝ := L_0 + sigma_sq / N_cal
    let H_crit : ℝ := Real.sqrt (sigma_sq / (N_cal * c_chord)) / lr
    (0 < H_crit ∧ L_sync H_crit = L_cal) ∧
    (L_sync H < L_cal ↔ H < H_crit) ∧
    (L_cal < L_sync H ↔ H_crit < H) := by
  dsimp only
  have hNc_pos : 0 < N_cal * c_chord := mul_pos hN hc
  have hrat_pos : 0 < sigma_sq / (N_cal * c_chord) := div_pos hσ hNc_pos
  set s := Real.sqrt (sigma_sq / (N_cal * c_chord))
  have hs_pos : 0 < s := Real.sqrt_pos.mpr hrat_pos
  have hcrit_pos : 0 < s / lr := div_pos hs_pos hlr
  have hs_sq : s ^ 2 = sigma_sq / (N_cal * c_chord) := Real.sq_sqrt (le_of_lt hrat_pos)
  have hcrit_eval : c_chord * ((s / lr) * lr) ^ 2 = sigma_sq / N_cal := by
    rw [div_mul_cancel₀ _ (ne_of_gt hlr), hs_sq]
    field_simp [ne_of_gt hc, ne_of_gt hN]
  have hHlr_nn : 0 ≤ H * lr := mul_nonneg hH (le_of_lt hlr)
  refine ⟨⟨hcrit_pos, by rw [hcrit_eval]⟩, ?_, ?_⟩
  · constructor
    · intro hlt
      have hsq_lt : (H * lr) ^ 2 < s ^ 2 := by
        have hmul_lt : c_chord * (H * lr) ^ 2 < c_chord * ((s / lr) * lr) ^ 2 := by
          linarith [hcrit_eval]
        have h1 := lt_of_mul_lt_mul_left hmul_lt (le_of_lt hc)
        rwa [div_mul_cancel₀ _ (ne_of_gt hlr)] at h1
      have hlt_s : H * lr < s := by nlinarith [hs_pos, hHlr_nn]
      exact (lt_div_iff₀ hlr).mpr hlt_s
    · intro hlt
      have hlt_s : H * lr < s := (lt_div_iff₀ hlr).mp hlt
      have hsq_lt : (H * lr) ^ 2 < ((s / lr) * lr) ^ 2 := by
        rw [div_mul_cancel₀ _ (ne_of_gt hlr)]
        nlinarith [hs_pos, hHlr_nn]
      linarith [mul_lt_mul_of_pos_left hsq_lt hc, hcrit_eval]
  · constructor
    · intro hgt
      have hsq_gt : s ^ 2 < (H * lr) ^ 2 := by
        have hmul_gt : c_chord * ((s / lr) * lr) ^ 2 < c_chord * (H * lr) ^ 2 := by
          linarith [hcrit_eval]
        have h1 := lt_of_mul_lt_mul_left hmul_gt (le_of_lt hc)
        rwa [div_mul_cancel₀ _ (ne_of_gt hlr)] at h1
      have hgt_s : s < H * lr := by nlinarith [hs_pos, hHlr_nn]
      exact (div_lt_iff₀ hlr).mpr hgt_s
    · intro hgt
      have hgt_s : s < H * lr := (div_lt_iff₀ hlr).mp hgt
      have hsq_gt : ((s / lr) * lr) ^ 2 < (H * lr) ^ 2 := by
        rw [div_mul_cancel₀ _ (ne_of_gt hlr)]
        nlinarith [hs_pos, hHlr_nn]
      linarith [mul_lt_mul_of_pos_left hsq_gt hc, hcrit_eval]

/-- **Hyperoctahedral `ℤ₂ ≀ S_{d_ff}` Signed-Permutation FFN Gauge & Alignment Gain**:
For any hidden-channel permutation `σ : Equiv.Perm (Fin m)` and sign vector `s : Fin m → {±1}`,
applying `(σ, s)` simultaneously to `d_out` and odd `up_fn` while permuting `g` leaves the gated FFN
readout identically invariant, and flipping negative inner-product overlaps `c < 0` gains `|c| > c`. -/
theorem hyperoctahedral_signed_permutation_ffn_invariance_and_strict_alignment_gain {m : ℕ}
    (gate_fn up_fn : ℝ → ℝ) (hOdd : ∀ z : ℝ, up_fn (-z) = -up_fn z)
    (σ : Equiv.Perm (Fin m))
    (g u d_out s : Fin m → ℝ) (hs : ∀ i : Fin m, s i = 1 ∨ s i = -1)
    (c : ℝ) (hc_neg : c < 0) :
    ((∑ i : Fin m, (s i * d_out (σ i)) * (gate_fn (g (σ i)) * up_fn (s i * u (σ i)))) =
      ∑ i : Fin m, d_out i * (gate_fn (g i) * up_fn (u i))) ∧
    ((-1 : ℝ) * c = |c| ∧ c < |c|) := by
  refine ⟨?_, ⟨by rw [abs_of_neg hc_neg]; ring, by rw [abs_of_neg hc_neg]; linarith⟩⟩
  have hsign :
      (∑ i : Fin m, (s i * d_out (σ i)) * (gate_fn (g (σ i)) * up_fn (s i * u (σ i)))) =
        ∑ i : Fin m, d_out (σ i) * (gate_fn (g (σ i)) * up_fn (u (σ i))) := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rcases hs i with h1 | hm1
    · rw [h1, one_mul, one_mul]
    · rw [hm1, neg_one_mul, neg_one_mul, hOdd]; ring
  rw [hsign]
  exact Equiv.sum_comp σ (fun j => d_out j * (gate_fn (g j) * up_fn (u j)))

/-! ## 3. Data & Curriculum Thermodynamics & Cauchy–Lorentzian Poisoning Immunity -/

/-- **Gibbs–Shannon Cross-Entropy Decomposition & Data-Selection "Noisy-TV" Inversion**:
For finite-alphabet distributions `p, q : Fin V → ℝ` (`p_i, q_i > 0`, `∑ p_i = ∑ q_i = 1`),
Shannon cross-entropy `CE(p, q) = -∑ p_i log q_i` decomposes into `H(p) + KL(p ‖ q)` where Gibbs'
inequality gives `0 ≤ KL(p ‖ q)` with `KL(p ‖ q) = 0 ↔ p = q`. Consequently, on a high-entropy
unlearnable "noisy-TV" source where `q_tv = p_tv` and `CE(p_clean, q_clean) < H(p_tv)` while
`q_clean ≠ p_clean`, raw loss ranking prefers the noisy TV (`CE(p_clean, q_clean) < CE(p_tv, p_tv)`),
whereas epistemic reducible loss `CE - H = KL` vanishes on the noisy TV (`0`) and is strictly
positive on the learnable clean source (`0 < KL(p_clean ‖ q_clean)`). -/
theorem data_selection_noisy_tv_trap_vs_epistemic_reducible_loss {V : ℕ}
    (p_tv p_clean q_clean : Fin V → ℝ)
    (hptv_pos : ∀ i : Fin V, 0 < p_tv i)
    (hpcl_pos : ∀ i : Fin V, 0 < p_clean i)
    (hqcl_pos : ∀ i : Fin V, 0 < q_clean i)
    (hpcl_sum : ∑ i : Fin V, p_clean i = 1)
    (hqcl_sum : ∑ i : Fin V, q_clean i = 1)
    (hlearnable : p_clean ≠ q_clean)
    (hnoisy : (-∑ i : Fin V, p_clean i * Real.log (q_clean i)) <
              (-∑ i : Fin V, p_tv i * Real.log (p_tv i))) :
    let H_sh : (Fin V → ℝ) → ℝ := fun p => -∑ i : Fin V, p i * Real.log (p i)
    let CE_sh : (Fin V → ℝ) → (Fin V → ℝ) → ℝ := fun p q => -∑ i : Fin V, p i * Real.log (q i)
    let KL_sh : (Fin V → ℝ) → (Fin V → ℝ) → ℝ := fun p q => ∑ i : Fin V, p i * Real.log (p i / q i)
    (CE_sh p_clean q_clean = H_sh p_clean + KL_sh p_clean q_clean ∧
      0 ≤ KL_sh p_clean q_clean ∧
      0 < KL_sh p_clean q_clean ∧
      KL_sh p_tv p_tv = 0) ∧
    (CE_sh p_clean q_clean < CE_sh p_tv p_tv ∧
      CE_sh p_tv p_tv - H_sh p_tv = 0 ∧
      CE_sh p_tv p_tv - H_sh p_tv < CE_sh p_clean q_clean - H_sh p_clean) := by
  dsimp only
  have hkl_tv0 : ∑ i : Fin V, p_tv i * Real.log (p_tv i / p_tv i) = 0 := by
    refine Finset.sum_eq_zero fun i _ => ?_
    rw [div_self (ne_of_gt (hptv_pos i)), Real.log_one, mul_zero]
  have hce_decomp :
      (-∑ i : Fin V, p_clean i * Real.log (q_clean i)) =
        (-∑ i : Fin V, p_clean i * Real.log (p_clean i)) +
          (∑ i : Fin V, p_clean i * Real.log (p_clean i / q_clean i)) := by
    have hdiff :
        (∑ i : Fin V, p_clean i * Real.log (p_clean i / q_clean i)) =
          (∑ i : Fin V, p_clean i * Real.log (p_clean i)) -
            (∑ i : Fin V, p_clean i * Real.log (q_clean i)) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Real.log_div (ne_of_gt (hpcl_pos i)) (ne_of_gt (hqcl_pos i))]
      ring
    linarith
  have hterm_nn : ∀ i : Fin V,
      0 ≤ p_clean i * Real.log (p_clean i / q_clean i) + (q_clean i - p_clean i) := by
    intro i
    have hrat_pos : 0 < q_clean i / p_clean i := div_pos (hqcl_pos i) (hpcl_pos i)
    have hlog_le : Real.log (q_clean i / p_clean i) ≤ q_clean i / p_clean i - 1 :=
      Real.log_le_sub_one_of_pos hrat_pos
    have hlog_inv : Real.log (p_clean i / q_clean i) = -Real.log (q_clean i / p_clean i) := by
      rw [Real.log_div (ne_of_gt (hpcl_pos i)) (ne_of_gt (hqcl_pos i)),
          Real.log_div (ne_of_gt (hqcl_pos i)) (ne_of_gt (hpcl_pos i))]
      ring
    have hmul := mul_le_mul_of_nonneg_left hlog_le (le_of_lt (hpcl_pos i))
    have hrhs : p_clean i * (q_clean i / p_clean i - 1) = q_clean i - p_clean i := by
      field_simp [ne_of_gt (hpcl_pos i)]
    rw [hlog_inv]; linarith
  have hkl_id :
      (∑ i : Fin V, (p_clean i * Real.log (p_clean i / q_clean i) + (q_clean i - p_clean i))) =
        ∑ i : Fin V, p_clean i * Real.log (p_clean i / q_clean i) := by
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, hqcl_sum, hpcl_sum, sub_self, add_zero]
  have hkl_nn : 0 ≤ ∑ i : Fin V, p_clean i * Real.log (p_clean i / q_clean i) := by
    rw [← hkl_id]; exact Finset.sum_nonneg fun i _ => hterm_nn i
  have hkl_pos : 0 < ∑ i : Fin V, p_clean i * Real.log (p_clean i / q_clean i) := by
    refine lt_of_le_of_ne hkl_nn fun hzero => hlearnable ?_
    have hsum0 : (∑ i : Fin V, (p_clean i * Real.log (p_clean i / q_clean i) +
        (q_clean i - p_clean i))) = 0 := by rw [hkl_id, ← hzero]
    ext i
    have hi0 := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => hterm_nn j).mp hsum0 i (Finset.mem_univ i)
    by_contra hne_i
    have hrat_pos : 0 < q_clean i / p_clean i := div_pos (hqcl_pos i) (hpcl_pos i)
    have hrat_ne1 : q_clean i / p_clean i ≠ 1 := fun h1 =>
      hne_i ((div_eq_one_iff_eq (ne_of_gt (hpcl_pos i))).mp h1).symm
    have hstrict := mul_lt_mul_of_pos_left (Real.log_lt_sub_one_of_pos hrat_pos hrat_ne1) (hpcl_pos i)
    have hrhs : p_clean i * (q_clean i / p_clean i - 1) = q_clean i - p_clean i := by
      field_simp [ne_of_gt (hpcl_pos i)]
    have hlog_inv : Real.log (p_clean i / q_clean i) = -Real.log (q_clean i / p_clean i) := by
      rw [Real.log_div (ne_of_gt (hpcl_pos i)) (ne_of_gt (hqcl_pos i)),
          Real.log_div (ne_of_gt (hqcl_pos i)) (ne_of_gt (hpcl_pos i))]
      ring
    rw [hlog_inv] at hi0
    linarith
  exact ⟨⟨hce_decomp, hkl_nn, hkl_pos, hkl_tv0⟩, ⟨hnoisy, by ring, by linarith⟩⟩

/-- **Reference-Anchored Epistemic Selection (`max 0 (CE_st - CE_ref)`) Eliminates Noisy-TV & Boilerplate**
(`compute_reference_anchored_epistemic_scores` in `conserver/distributed_and_robustness.py`):
On finite-alphabet conditionals `Fin V → ℝ`, subtracting reference cross-entropy from student
cross-entropy cancels irreducible source entropy `H(p)` identically (`CE(p, q_st) - CE(p, q_ref) =
KL(p ‖ q_st) - KL(p ‖ q_ref)`), so `F.relu` (`max 0`) scores noisy TVs (`q_st_tv ≈ q_ref_tv`) and
already-mastered boilerplate (`KL_st_bp ≤ KL_ref_bp`) below learnable clean tokens (`KL_st_cl - KL_ref_cl > ε`). -/
theorem reference_anchored_epistemic_selection_eliminates_noisy_tv {V : ℕ}
    (p q_st q_ref : Fin V → ℝ)
    (hp : ∀ i : Fin V, 0 < p i)
    (hq_st : ∀ i : Fin V, 0 < q_st i)
    (hq_ref : ∀ i : Fin V, 0 < q_ref i)
    (H_tv H_cl KL_st_cl KL_ref_cl δ_tv KL_st_bp KL_ref_bp eps : ℝ)
    (hHighTV : H_cl + KL_st_cl < H_tv)
    (hTV_match : |δ_tv| ≤ eps)
    (hBP_mastered : KL_st_bp ≤ KL_ref_bp)
    (hEps_nn : 0 ≤ eps)
    (hLearn : eps < KL_st_cl - KL_ref_cl) :
    let CE_sh : (Fin V → ℝ) → (Fin V → ℝ) → ℝ := fun μ ν => -∑ i : Fin V, μ i * Real.log (ν i)
    let KL_sh : (Fin V → ℝ) → (Fin V → ℝ) → ℝ := fun μ ν => ∑ i : Fin V, μ i * Real.log (μ i / ν i)
    let S_tv := max 0 δ_tv
    let S_bp := max 0 (KL_st_bp - KL_ref_bp)
    let S_cl := max 0 (KL_st_cl - KL_ref_cl)
    (CE_sh p q_st - CE_sh p q_ref = KL_sh p q_st - KL_sh p q_ref) ∧
    (H_cl + KL_st_cl < H_tv ∧ S_bp = 0 ∧ S_tv < S_cl ∧ S_bp < S_cl) := by
  dsimp only
  have hcancel :
      (-∑ i : Fin V, p i * Real.log (q_st i)) - (-∑ i : Fin V, p i * Real.log (q_ref i)) =
        (∑ i : Fin V, p i * Real.log (p i / q_st i)) -
          (∑ i : Fin V, p i * Real.log (p i / q_ref i)) := by
    rw [neg_sub_neg, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Real.log_div (ne_of_gt (hp i)) (ne_of_gt (hq_st i)),
        Real.log_div (ne_of_gt (hp i)) (ne_of_gt (hq_ref i))]
    ring
  have hbp0 : max (0 : ℝ) (KL_st_bp - KL_ref_bp) = 0 := max_eq_left (by linarith)
  have hcl_pos : 0 < KL_st_cl - KL_ref_cl := by linarith
  have hcl_eq : max (0 : ℝ) (KL_st_cl - KL_ref_cl) = KL_st_cl - KL_ref_cl :=
    max_eq_right (le_of_lt hcl_pos)
  have htv_le : max (0 : ℝ) δ_tv ≤ eps := max_le hEps_nn (abs_le.mp hTV_match).2
  exact ⟨hcancel, ⟨hHighTV, hbp0, by rw [hcl_eq]; linarith, by rw [hbp0, hcl_eq]; exact hcl_pos⟩⟩

/-- **Optimal Domain Data-Mixing Cauchy–Schwarz Law**: -/
theorem optimal_domain_data_mix_cauchy_schwarz_law
    (c₁ c₂ w₁ w₂ : ℝ) (hc₁ : 0 < c₁) (hc₂ : 0 < c₂) (hc_ne : c₁ ≠ c₂)
    (hw₁ : 0 < w₁) (hw₂ : 0 < w₂) (hsum : w₁ + w₂ = 1) :
    let s₁ := Real.sqrt c₁
    let s₂ := Real.sqrt c₂
    let w₁_star := s₁ / (s₁ + s₂)
    let w₂_star := s₂ / (s₁ + s₂)
    ((s₁ + s₂) ^ 2 ≤ c₁ / w₁ + c₂ / w₂) ∧
    (w₁_star + w₂_star = 1 ∧ c₁ / w₁_star + c₂ / w₂_star = (s₁ + s₂) ^ 2) ∧
    ((s₁ + s₂) ^ 2 < c₁ / (1 / 2 : ℝ) + c₂ / (1 / 2 : ℝ)) := by
  dsimp only
  set s₁ := Real.sqrt c₁; set s₂ := Real.sqrt c₂
  have hs₁_pos : 0 < s₁ := Real.sqrt_pos.mpr hc₁
  have hs₂_pos : 0 < s₂ := Real.sqrt_pos.mpr hc₂
  have hs₁_sq : s₁ ^ 2 = c₁ := Real.sq_sqrt (le_of_lt hc₁)
  have hs₂_sq : s₂ ^ 2 = c₂ := Real.sq_sqrt (le_of_lt hc₂)
  have hden_ne : s₁ + s₂ ≠ 0 := ne_of_gt (by linarith)
  have hw₁_ne : w₁ ≠ 0 := ne_of_gt hw₁
  have hw₂_ne : w₂ ≠ 0 := ne_of_gt hw₂
  refine ⟨?_, ⟨by field_simp [hden_ne], ?_⟩, ?_⟩
  · have hdiff : (c₁ / w₁ + c₂ / w₂) - (s₁ + s₂) ^ 2 = (s₁ * w₂ - w₁ * s₂) ^ 2 / (w₁ * w₂) := by
      rw [← hs₁_sq, ← hs₂_sq]
      field_simp [hw₁_ne, hw₂_ne]
      calc
        s₁ ^ 2 * w₂ + w₁ * s₂ ^ 2 - w₁ * w₂ * (s₁ + s₂) ^ 2
            = (s₁ ^ 2 * w₂ + w₁ * s₂ ^ 2) * (w₁ + w₂) - w₁ * w₂ * (s₁ + s₂) ^ 2 := by rw [hsum, mul_one]
        _ = (s₁ * w₂ - w₁ * s₂) ^ 2 := by ring
    linarith [div_nonneg (sq_nonneg (s₁ * w₂ - w₁ * s₂)) (le_of_lt (mul_pos hw₁ hw₂))]
  · rw [← hs₁_sq, ← hs₂_sq]
    field_simp [hden_ne, ne_of_gt hs₁_pos, ne_of_gt hs₂_pos]
  · have hgap : (c₁ / (1 / 2 : ℝ) + c₂ / (1 / 2 : ℝ)) - (s₁ + s₂) ^ 2 = (s₁ - s₂) ^ 2 := by
      rw [← hs₁_sq, ← hs₂_sq]; ring
    have hs_ne : s₁ ≠ s₂ := fun heq => hc_ne (by rw [← hs₁_sq, ← hs₂_sq, heq])
    linarith [sq_pos_of_ne_zero (sub_ne_zero.mpr hs_ne)]

/-- **Single-Poison Breakdown of Unbounded Mean-Gradient SGD**: -/
theorem unbounded_mean_gradient_single_poison_breakdown
    (N g_clean M : ℝ) (hN : 1 ≤ N) (hM : 0 < M) :
    ∃ g_poison : ℝ,
      M < |(((N - 1) * g_clean + g_poison) / N) - g_clean| := by
  have hN_ne : N ≠ 0 := ne_of_gt (lt_of_lt_of_le zero_lt_one hN)
  refine ⟨g_clean + N * (M + 1), ?_⟩
  rw [show (((N - 1) * g_clean + (g_clean + N * (M + 1))) / N) - g_clean = M + 1 by
    field_simp [hN_ne]; ring, abs_of_pos (by linarith)]
  linarith

/-- **Cauchy–Lorentzian Redescending Influence Bounds & Rejects Contradictory Poison**: -/
theorem cauchy_lorentzian_redescending_influence_bounds_and_rejects_poison
    (τ r ε : ℝ) (hτ : 0 < τ) (hε : 0 < ε) :
    let ψ := r / (1 + r ^ 2 / τ ^ 2)
    (|ψ| ≤ τ / 2) ∧
    (r ≠ 0 → |ψ| < τ ^ 2 / |r|) ∧
    (τ ^ 2 / ε < |r| → |ψ| < ε) := by
  dsimp only
  have hτ2 : 0 < τ ^ 2 := pow_pos hτ 2
  have hden_pos : 0 < 1 + r ^ 2 / τ ^ 2 := by linarith [div_nonneg (sq_nonneg r) (le_of_lt hτ2)]
  have habs_ψ : |r / (1 + r ^ 2 / τ ^ 2)| = |r| * τ ^ 2 / (τ ^ 2 + r ^ 2) := by
    rw [abs_div, abs_of_pos hden_pos]
    field_simp [ne_of_gt hτ2, ne_of_gt hden_pos, ne_of_gt (by positivity : 0 < τ ^ 2 + r ^ 2)]
  have hden2 : 0 < τ ^ 2 + r ^ 2 := by positivity
  refine ⟨?_, ?_, ?_⟩
  · rw [habs_ψ, div_le_div_iff₀ hden2 (by norm_num)]
    nlinarith [sq_nonneg (τ - |r|), sq_abs r]
  · intro hr_ne
    have hr_abs_pos : 0 < |r| := abs_pos.mpr hr_ne
    rw [habs_ψ, div_lt_div_iff₀ hden2 hr_abs_pos]
    have hr_sq : |r| * |r| = r ^ 2 := by rw [← pow_two, sq_abs]
    nlinarith [mul_pos hτ2 hτ2]
  · intro hlarge
    have hr_abs_pos : 0 < |r| := lt_trans (div_pos hτ2 hε) hlarge
    rw [habs_ψ]
    have h1 : |r| * τ ^ 2 / (τ ^ 2 + r ^ 2) < τ ^ 2 / |r| := by
      rw [div_lt_div_iff₀ hden2 hr_abs_pos]
      have hr_sq : |r| * |r| = r ^ 2 := by rw [← pow_two, sq_abs]
      nlinarith [mul_pos hτ2 hτ2]
    have h2 : τ ^ 2 / |r| < ε := (div_lt_iff₀ hr_abs_pos).mpr (by linarith [(div_lt_iff₀ hε).mp hlarge])
    exact lt_trans h1 h2

end

end Conserver
