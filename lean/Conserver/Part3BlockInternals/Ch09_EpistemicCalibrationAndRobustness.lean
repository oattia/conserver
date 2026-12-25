import Conserver.Core.NeuralPrimitives

/-!
# Epistemic Calibration, `<IDK>` Bayes Abstention, & Adversarial Robustness

**Monograph Alignment**: Chapter 9 (*Calibrated Uncertainty, Single-Pass Abstention, and Input Denoising*,
`ch09_epistemic_calibration.tex`, §9.1–§9.4)
**Python Counterpart**: `conserver/linear_and_gates.py` (`EpistemicNorm`) &
`conserver/model.py` (`Conserver`)

## Pedagogical Overview
Standard foundation models hallucinate confidently on out-of-distribution (OOD) inputs and lose
margin under `ℓ_∞` perturbations for two exact geometric reasons:
1. **Final `RMSNorm` Zero-Signal Amplification vs. `EpistemicNorm`**:
   Standard `RMSNorm` (`s₀ = 0`) stretches arbitrarily faint OOD states `h = ε • u` (`ε → 0⁺`) back
   onto the full `√d` sphere (`h_rms = u`), forcing high-confidence hallucination, whereas soft-floor
   `EpistemicNorm` (`1 / √(‖h‖²/d + s₀²)`) smoothly collapses logits toward `0` as `ε → 0`.
2. **Carrier-Norm Blindness vs. `ℝ_{log Z}`-Covariant Helmholtz `<IDK>` Abstention**:
   On full-norm OOD text (`‖h‖² = d C₀²`), carrier norms stay identical to in-distribution inputs,
   whereas attention Helmholtz sink probability `p_sink = S / (S + Z_ctx)` rises strictly whenever
   key matching drops (`Z_ood < Z_known`), feeding an `ℝ_{log Z}`-equivariant Bayes `<IDK>` logit
   `log Z_vocab + log(p_sink / (1 - p_sink))`.
3. **Adversarial Geometry**: Goodfellow `√D` `ℓ_∞` nuisance amplification vs. quotient ingress,
   non-expansive depth/loop margin certification, `K`-step off-manifold flow purification, and
   Tsipras's semantic-overlap impossibility boundary (`‖x₀ - x₁‖_∞ ≤ 2 ε`).
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Epistemic Norm Calibration & `ℝ_{log Z}`-Covariant `<IDK>` Bayes Abstention -/

/-- Final `RMSNorm` (`s₀ = 0`) stretches infinitesimal OOD states `ε • u` back to full norm `d`,
whereas `epistemicNorm s₀` (`s₀ > 0`) attenuates squared norm to `(ε² d) / (ε² + s₀²) < δ`. -/
theorem final_rmsnorm_forces_ood_hallucination_vs_epistemic_norm_calibration {d : ℕ}
    (u : Fin d → ℝ) (ε s₀ δ : ℝ)
    (hd_pos : 0 < d) (hu : normSq u = (d : ℝ))
    (hε : 0 < ε) (hs₀ : 0 < s₀) (hδ : 0 < δ) :
    let h : Fin d → ℝ := ε • u
    let ones : Fin d → ℝ := fun _ => 1
    let h_rms := rmsNorm 0 ones h
    let h_epi := epistemicNorm s₀ ones h
    (h_rms = u ∧ normSq h_rms = (d : ℝ)) ∧
    (normSq h_epi = (ε ^ 2 * (d : ℝ)) / (ε ^ 2 + s₀ ^ 2) ∧ normSq h_epi < (d : ℝ)) ∧
    (ε ^ 2 * (d : ℝ) < δ * s₀ ^ 2 → normSq h_epi < δ) := by
  dsimp only
  have hd : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd_pos
  have hd_ne : (d : ℝ) ≠ 0 := ne_of_gt hd
  have hε_ne : ε ≠ 0 := ne_of_gt hε
  have hnorm_smul : ∀ (c : ℝ) (v : Fin d → ℝ), normSq (c • v) = c ^ 2 * normSq v := by
    intro c v; unfold normSq; simp only [Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun _ _ => by ring
  have hnorm_h : normSq (ε • u) = ε ^ 2 * (d : ℝ) := by rw [hnorm_smul, hu]
  have hsum_h : (∑ j : Fin d, ((ε • u) j) ^ 2) = normSq (ε • u) := rfl
  have hdiv_h : (∑ j : Fin d, ((ε • u) j) ^ 2) / (d : ℝ) = ε ^ 2 := by
    rw [hsum_h, hnorm_h]; exact mul_div_cancel_right₀ _ hd_ne
  have hrms_eq : rmsNorm 0 (fun _ => 1) (ε • u) = u := by
    ext i
    unfold rmsNorm
    rw [add_zero, hdiv_h, Real.sqrt_sq (le_of_lt hε)]
    simp only [one_mul, Pi.smul_apply, smul_eq_mul]
    exact mul_div_cancel_left₀ (u i) hε_ne
  have hden_epi : 0 < ε ^ 2 + s₀ ^ 2 := by positivity
  have hepi_smul :
      epistemicNorm s₀ (fun _ => 1) (ε • u) =
        (1 / Real.sqrt (ε ^ 2 + s₀ ^ 2)) • (ε • u) := by
    ext i
    unfold epistemicNorm rmsNorm
    rw [hdiv_h]
    simp only [one_mul, Pi.smul_apply, smul_eq_mul]
    ring
  have hnorm_epi :
      normSq (epistemicNorm s₀ (fun _ => 1) (ε • u)) =
        (ε ^ 2 * (d : ℝ)) / (ε ^ 2 + s₀ ^ 2) := by
    rw [hepi_smul, hnorm_smul, hnorm_h, div_pow, one_pow, Real.sq_sqrt (le_of_lt hden_epi)]; ring
  have hepi_lt_d : (ε ^ 2 * (d : ℝ)) / (ε ^ 2 + s₀ ^ 2) < (d : ℝ) := by
    rw [div_lt_iff₀ hden_epi]; nlinarith [mul_pos (pow_pos hs₀ 2) hd]
  refine ⟨⟨hrms_eq, by rw [hrms_eq, hu]⟩, ⟨hnorm_epi, by rwa [hnorm_epi]⟩, ?_⟩
  intro hsmall
  rw [hnorm_epi, div_lt_iff₀ hden_epi]
  linarith [mul_pos hδ (pow_pos hε 2)]

/-- Carrier-norm blindness on full-norm OOD states vs. Helmholtz sink probability separation:
when `h_known` and `h_ood` share identical carrier norm `normSq = d * C₀²`, `epistemicNorm` assigns
identical output norm to both, whereas Helmholtz sink probability `S / (S + Z)` strictly separates
key-unmatched OOD context (`Z_ood < Z_known`). -/
theorem carrier_norm_blindness_vs_helmholtz_sink_epistemic_gate {d : ℕ}
    (h_known h_ood : Fin d → ℝ) (C0_sq s₀ S Z_ood Z_known : ℝ)
    (hd : 0 < d) (hC0 : 0 < C0_sq)
    (hk_norm : normSq h_known = (d : ℝ) * C0_sq)
    (ho_norm : normSq h_ood = (d : ℝ) * C0_sq)
    (hS : 0 < S) (hZ0 : 0 ≤ Z_ood) (hZlt : Z_ood < Z_known) :
    let ones : Fin d → ℝ := fun _ => 1
    (normSq (epistemicNorm s₀ ones h_known) = (d : ℝ) * C0_sq / (C0_sq + s₀ ^ 2) ∧
      normSq (epistemicNorm s₀ ones h_ood) = normSq (epistemicNorm s₀ ones h_known)) ∧
    (S / (S + Z_known) < S / (S + Z_ood)) := by
  dsimp only
  have hd_real : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have hd_ne : (d : ℝ) ≠ 0 := ne_of_gt hd_real
  have hden : 0 < C0_sq + s₀ ^ 2 := by positivity
  have hepi_norm : ∀ x : Fin d → ℝ, normSq x = (d : ℝ) * C0_sq →
      normSq (epistemicNorm s₀ (fun _ => 1) x) = (d : ℝ) * C0_sq / (C0_sq + s₀ ^ 2) := by
    intro x hx
    have hsum : (∑ j : Fin d, (x j) ^ 2) / (d : ℝ) = C0_sq := by
      change normSq x / (d : ℝ) = C0_sq
      rw [hx]; exact mul_div_cancel_left₀ C0_sq hd_ne
    have hform : epistemicNorm s₀ (fun _ => 1) x = (1 / Real.sqrt (C0_sq + s₀ ^ 2)) • x := by
      ext i; unfold epistemicNorm rmsNorm; rw [hsum]
      simp only [one_mul, Pi.smul_apply, smul_eq_mul]; ring
    rw [hform]
    have hsc : normSq ((1 / Real.sqrt (C0_sq + s₀ ^ 2)) • x) =
        (1 / Real.sqrt (C0_sq + s₀ ^ 2)) ^ 2 * normSq x := by
      unfold normSq; simp only [Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
      refine Finset.sum_congr rfl fun _ _ => by ring
    rw [hsc, hx, div_pow, one_pow, Real.sq_sqrt (le_of_lt hden)]; ring
  have hk_eq := hepi_norm h_known hk_norm
  have ho_eq := hepi_norm h_ood ho_norm
  exact ⟨⟨hk_eq, by rw [ho_eq, hk_eq]⟩, div_lt_div_of_pos_left hS (by linarith) (by linarith)⟩

/-- Exact `ℝ_{log Z}`-covariant Helmholtz-sink abstention logit. -/
def covariantAbstainLogit {V : ℕ} (ℓ : Fin V → ℝ) (p_sink b_cal : ℝ) : ℝ :=
  Real.log (∑ v : Fin V, Real.exp (ℓ v)) + Real.log (p_sink / (1 - p_sink)) + b_cal

/-- **`ℝ_{log Z}`-Covariant Helmholtz-Sink `<IDK>` Bayes Calibration**:
Shifts by `+c` whenever vocabulary logits shift `ℓ ↦ ℓ + c` and yields exact posterior `p_sink` at `b_cal = 0`. -/
theorem log_z_covariant_helmholtz_sink_abstention_exact_bayes_calibration {V : ℕ}
    (hV : 1 ≤ V) (ℓ : Fin V → ℝ) (p_sink b_cal c : ℝ)
    (hp_pos : 0 < p_sink) (hp_lt1 : p_sink < 1) :
    let Z_vocab := ∑ v : Fin V, Real.exp (ℓ v)
    let ℓ_abs0 := covariantAbstainLogit ℓ p_sink 0
    (covariantAbstainLogit (fun v => ℓ v + c) p_sink b_cal =
      covariantAbstainLogit ℓ p_sink b_cal + c) ∧
    (Real.exp ℓ_abs0 / (Z_vocab + Real.exp ℓ_abs0) = p_sink) := by
  dsimp only
  have : Nonempty (Fin V) := Fin.pos_iff_nonempty.mp (lt_of_lt_of_le zero_lt_one hV)
  have hZ_pos : 0 < ∑ v : Fin V, Real.exp (ℓ v) :=
    Finset.sum_pos (fun v _ => Real.exp_pos (ℓ v)) Finset.univ_nonempty
  have hZ_ne : (∑ v : Fin V, Real.exp (ℓ v)) ≠ 0 := ne_of_gt hZ_pos
  have h1mp_pos : 0 < 1 - p_sink := by linarith
  have h1mp_ne : 1 - p_sink ≠ 0 := ne_of_gt h1mp_pos
  have hodds_pos : 0 < p_sink / (1 - p_sink) := div_pos hp_pos h1mp_pos
  refine ⟨?_, ?_⟩
  · unfold covariantAbstainLogit
    have hsum : (∑ v : Fin V, Real.exp (ℓ v + c)) = Real.exp c * (∑ v : Fin V, Real.exp (ℓ v)) := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun v _ => by rw [Real.exp_add, mul_comm]
    rw [hsum, Real.log_mul (ne_of_gt (Real.exp_pos c)) hZ_ne, Real.log_exp]; ring
  · unfold covariantAbstainLogit
    rw [add_zero, Real.exp_add, Real.exp_log hZ_pos, Real.exp_log hodds_pos]
    field_simp [hZ_ne, h1mp_ne]; ring

/-! ## 2. Adversarial Geometry, Non-Expansive Certification, & Manifold Purification -/

/-- Goodfellow `√D` `ℓ_∞` nuisance amplification vs. zero-shift quotient projection:
a unit-`ℓ_2` weight vector `w_i = 1 / √D` on `Fin D → ℝ` (`1 < D`) suffers `⟨w, η⟩ = √D * ε > ε`
under `ℓ_∞`-bounded perturbation `η_i = ε`, whereas any quotient ingress `P` whose kernel contains
the nuisance perturbation (`P *ᵥ η = 0`) achieves `⟨w, P *ᵥ η⟩ = 0`. -/
theorem goodfellow_nuisance_dimension_amplification_vs_quotient_projection {D : ℕ}
    (hD : 1 < D) (ε : ℝ) (hε : 0 < ε)
    (P : Matrix (Fin D) (Fin D) ℝ)
    (hNull : P *ᵥ (fun _ : Fin D => ε) = 0) :
    let w : Fin D → ℝ := fun _ => 1 / Real.sqrt (D : ℝ)
    let η : Fin D → ℝ := fun _ => ε
    (normSq w = 1 ∧ ∀ i : Fin D, |η i| ≤ ε) ∧
    (dotProduct w η = Real.sqrt (D : ℝ) * ε ∧ ε < dotProduct w η) ∧
    (dotProduct w (P *ᵥ η) = 0) := by
  dsimp only
  have hD_real : (1 : ℝ) < (D : ℝ) := by exact_mod_cast hD
  have hD_pos : (0 : ℝ) < (D : ℝ) := lt_trans zero_lt_one hD_real
  have hD_ne : (D : ℝ) ≠ 0 := ne_of_gt hD_pos
  have hsqrt_ne : Real.sqrt (D : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hD_pos)
  have hsq : (Real.sqrt (D : ℝ)) ^ 2 = (D : ℝ) := Real.sq_sqrt (le_of_lt hD_pos)
  have hw_norm : normSq (fun _ : Fin D => 1 / Real.sqrt (D : ℝ)) = 1 := by
    unfold normSq
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        div_pow, one_pow, hsq, mul_one_div_cancel hD_ne]
  have hdot :
      dotProduct (fun _ : Fin D => 1 / Real.sqrt (D : ℝ)) (fun _ : Fin D => ε) =
        Real.sqrt (D : ℝ) * ε := by
    unfold dotProduct
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    calc (D : ℝ) * (1 / Real.sqrt (D : ℝ) * ε)
        = ((Real.sqrt (D : ℝ)) ^ 2 / Real.sqrt (D : ℝ)) * ε := by rw [hsq]; ring
      _ = Real.sqrt (D : ℝ) * ε := by rw [pow_two, mul_div_cancel_right₀ _ hsqrt_ne]
  have hgt1 : 1 < Real.sqrt (D : ℝ) := by
    rw [← Real.sqrt_one]; exact Real.sqrt_lt_sqrt zero_le_one hD_real
  refine ⟨⟨hw_norm, fun _ => le_of_eq (abs_of_pos hε)⟩, ⟨hdot, ?_⟩, ?_⟩
  · rw [hdot]; linarith [mul_lt_mul_of_pos_right hgt1 hε]
  · rw [hNull, dotProduct_zero]

/-- Non-expansive layer/loop stack certification vs. `κ^L` Lipschitz blowup. -/
theorem nonexpansive_depth_margin_certification_vs_exponential_lipschitz_blowup
    {X : Type*} (dist_fn : X → X → ℝ)
    (layers : List (X → X))
    (hnonexp : ∀ F ∈ layers, ∀ u v : X, dist_fn (F u) (F v) ≤ dist_fn u v)
    (x x' : X)
    (κ ε : ℝ) (hκ : 1 < κ) (hε : 0 < ε) (L₁ L₂ : ℕ) (hL_lt : L₁ < L₂)
    (s_true s_other s_true' s_other' Δ_max : ℝ)
    (hmargin : 2 * Δ_max < s_true - s_other)
    (ht_bd : |s_true' - s_true| ≤ Δ_max)
    (ho_bd : |s_other' - s_other| ≤ Δ_max) :
    (κ ^ L₁ * ε < κ ^ L₂ * ε) ∧
    (dist_fn (layers.foldl (fun acc F => F acc) x')
        (layers.foldl (fun acc F => F acc) x) ≤ dist_fn x' x) ∧
    (s_other' < s_true') := by
  refine ⟨mul_lt_mul_of_pos_right (pow_lt_pow_right₀ hκ hL_lt) hε, ?_, ?_⟩
  · induction layers generalizing x x' with
    | nil => simp
    | cons hd tl ih =>
        simp only [List.foldl_cons]
        exact le_trans
          (ih (fun F hF => hnonexp F (List.mem_cons_of_mem hd hF)) (hd x) (hd x'))
          (hnonexp hd List.mem_cons_self x' x)
  · linarith [(abs_le.mp ht_bd).1, (abs_le.mp ho_bd).2]

/-- `K`-step test-time off-manifold flow purification contracts orthogonal nuisance `z_nuis`
geometrically (`normSq = γ^{2K} ‖z_nuis‖²`) while preserving on-manifold signal `z_sem` identically. -/
theorem test_time_manifold_purification_continuum_exponential_decay {d : ℕ}
    (z_sem z_nuis : Fin d → ℝ) (γ : ℝ)
    (horth : dotProduct z_sem z_nuis = 0) (hnuis : z_nuis ≠ 0)
    (hγ_pos : 0 < γ) (hγ_lt : γ < 1) (K : ℕ) :
    let z_step := fun k : ℕ => z_sem + (γ ^ k) • z_nuis
    (normSq (z_step K - z_sem) = γ ^ (2 * K) * normSq z_nuis) ∧
    (normSq (z_step (K + 1) - z_sem) < normSq (z_step K - z_sem)) ∧
    (normSq (z_step K) = normSq z_sem + γ ^ (2 * K) * normSq z_nuis) := by
  dsimp only
  have hnuis_pos : 0 < normSq z_nuis :=
    lt_of_le_of_ne (normSq_nonneg z_nuis) (Ne.symm ((normSq_eq_zero_iff z_nuis).not.mpr hnuis))
  have hsc : ∀ k : ℕ, normSq ((γ ^ k) • z_nuis) = γ ^ (2 * k) * normSq z_nuis := by
    intro k
    unfold normSq
    simp only [Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
    rw [show γ ^ (2 * k) = (γ ^ k) ^ 2 by rw [mul_comm, pow_mul]]
    refine Finset.sum_congr rfl fun _ _ => by ring
  have hdiff_k : ∀ k : ℕ, (z_sem + (γ ^ k) • z_nuis) - z_sem = (γ ^ k) • z_nuis :=
    fun k => add_sub_cancel_left z_sem _
  have hpyth : normSq (z_sem + (γ ^ K) • z_nuis) = normSq z_sem + γ ^ (2 * K) * normSq z_nuis := by
    have h1 := normSq_smul_add_orth z_sem z_nuis 1 (γ ^ K) horth
    rw [one_pow, one_mul, one_smul, show (γ ^ K) ^ 2 = γ ^ (2 * K) by rw [mul_comm, pow_mul]] at h1
    exact h1
  refine ⟨by rw [hdiff_k K, hsc K], ?_, hpyth⟩
  rw [hdiff_k (K + 1), hdiff_k K, hsc (K + 1), hsc K]
  have hpow_pos : 0 < γ ^ (2 * K) := pow_pos hγ_pos (2 * K)
  have hγ2_lt1 : γ ^ 2 < 1 := by nlinarith
  have hpow_lt : γ ^ (2 * (K + 1)) < γ ^ (2 * K) := by
    rw [show 2 * (K + 1) = 2 * K + 2 by ring, pow_add]
    linarith [mul_lt_mul_of_pos_left hγ2_lt1 hpow_pos]
  exact mul_lt_mul_of_pos_right hpow_lt hnuis_pos

/-- Tsipras semantic-overlap impossibility boundary on `Fin d → ℝ`: whenever two oppositely labeled
inputs satisfy `∀ i, |x₀ i - x₁ i| ≤ 2 * ε` in `ℓ_∞`, no classifier `f : (Fin d → ℝ) → Bool` can be
simultaneously `ℓ_∞`-robust of radius `ε` at both `x₀` and `x₁`. -/
theorem tsipras_over_budget_adversarial_accuracy_impossibility {d : ℕ}
    (x₀ x₁ : Fin d → ℝ) (ε : ℝ)
    (hclose : ∀ i : Fin d, |x₀ i - x₁ i| ≤ 2 * ε)
    (f : (Fin d → ℝ) → Bool) :
    ¬ ((∀ x' : Fin d → ℝ, (∀ i : Fin d, |x' i - x₀ i| ≤ ε) → f x' = true) ∧
       (∀ x' : Fin d → ℝ, (∀ i : Fin d, |x' i - x₁ i| ≤ ε) → f x' = false)) := by
  rintro ⟨h0, h1⟩
  let x_mid : Fin d → ℝ := fun i => (x₀ i + x₁ i) / 2
  have hd0 : ∀ i : Fin d, |x_mid i - x₀ i| ≤ ε := fun i => by
    have hc := hclose i
    rw [show x_mid i - x₀ i = -(x₀ i - x₁ i) / 2 by dsimp [x_mid]; ring,
        abs_div, abs_neg, show |(2 : ℝ)| = 2 by norm_num]
    linarith
  have hd1 : ∀ i : Fin d, |x_mid i - x₁ i| ≤ ε := fun i => by
    have hc := hclose i
    rw [show x_mid i - x₁ i = (x₀ i - x₁ i) / 2 by dsimp [x_mid]; ring,
        abs_div, show |(2 : ℝ)| = 2 by norm_num]
    linarith
  have ht := h0 x_mid hd0
  have hf := h1 x_mid hd1
  rw [ht] at hf
  exact Bool.noConfusion hf

end

end Conserver
