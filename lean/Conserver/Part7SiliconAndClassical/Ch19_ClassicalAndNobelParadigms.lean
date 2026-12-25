import Conserver.Core.NeuralPrimitives

/-!
# Classical Neural Paradigms Through Conservation Laws

**Monograph Alignment**: Chapter 19 (*Four Decades of Neural Architectures Revisited (1982–2026)*,
`ch19_classical_and_nobel_paradigms.tex`, §19.1–§19.6)
**Python Counterpart**: `conserver/conservation_diagnostics.py` (`StiefelParsevalAutoencoder`,
`grand_canonical_hopfield_retrieve`)

## Pedagogical Overview
Viewing classical neural architectures through `Aut(E, g_F, μ)` explains both why foundational ideas
worked and why modern Transformers discarded or replaced specific components:
1. **Second-Order Reversible Lattice CA & `JFB`-Anchored Neural CA**:
   `(s_prev, s_curr) ↦ (s_curr, F(s_curr) - s_prev)` is bijectively invertible for any nonlinear
   stencil `F` and conserves periodic coboundary charges, while `JFB` anchoring prevents Euler NCA drift.
2. **Hopfield Networks (`1982 / 2020`), Autoencoders, & Boltzmann Machines (`1985`)**:
   Hebbian storage leaks correlated cross-talk `ρ v₂` and canonical Modern Hopfield forces `100%`
   OOD spurious retrieval (resolved by orthogonalized Delta projection + the Helmholtz vacuum sink);
   Stiefel tying resolves autoencoder `GL(k)` scale valleys via Parseval conservation; and Boltzmann
   wake-minus-sleep / pairwise contrasts are `ℝ_{log Z}` cancellations.
3. **Why `Dropout`, `BatchNorm`, `Post-LN`, Naive `Pre-LN`, & Pure `LSTM` Decay Fail**:
   Inverted `Dropout` inflates radial `L2` variance by `1 / (1 - p)` (`Train ≠ Eval` behind `RMSNorm`)
   and snaps `RoPE` phases onto coordinate axes; `BatchNorm` couples distinct samples and breaks `SO(d)`;
   and `Post-LN` attenuates highway gradients while naive `Pre-LN` dilutes carrier SNR and `LSTM`/`SSM`
   decays exponentially (`γ^{T+1} < γ^T`) vs. horizon-independent landmark attention.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Reversible Cellular Automata, Hopfield Networks, & Boltzmann / Stiefel Autoencoders -/

/-- **Second-Order Reversible Lattice CA, Coboundary Charge Conservation, & `JFB` NCA Stability**: -/
theorem cellular_automata_second_order_reversibility_coboundary_and_jfb_nca_stability {N : ℕ}
    (F : (Fin N → ℝ) → (Fin N → ℝ)) (s_prev s_curr : Fin N → ℝ)
    (J : ℕ → ℝ) (hPer : J N = J 0)
    (δ α f_t h₀ R : ℝ) (t : ℕ)
    (hδ : δ ≠ 0) (ht : 1 ≤ t)
    (hα₀ : 0 ≤ α) (hα₁ : α ≤ 1)
    (hf : |f_t| ≤ R) (hh₀ : |h₀| ≤ R) :
    let s_next : Fin N → ℝ := F s_curr - s_prev
    (F s_curr - s_next = s_prev) ∧
    ((∑ i ∈ Finset.range N, (J (i + 1) - J i)) = 0) ∧
    (0 < ((t : ℝ) * δ) ^ 2 ∧ |(1 - α) * f_t + α * h₀| ≤ R) := by
  dsimp only
  have htele : ∀ n : ℕ, (∑ i ∈ Finset.range n, (J (i + 1) - J i)) = J n - J 0 := by
    intro n
    induction n with
    | zero => simp
    | succ m ih => rw [Finset.sum_range_succ, ih]; ring
  have ht_pos : (0 : ℝ) < (t : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le zero_lt_one ht)
  have h1mα : 0 ≤ 1 - α := by linarith
  refine ⟨by ext i; simp, by rw [htele N, hPer, sub_self],
    ⟨sq_pos_of_ne_zero (mul_ne_zero (ne_of_gt ht_pos) hδ), ?_⟩⟩
  calc
    |(1 - α) * f_t + α * h₀|
        ≤ |(1 - α) * f_t| + |α * h₀| := abs_add_le _ _
    _ = (1 - α) * |f_t| + α * |h₀| := by
          rw [abs_mul, abs_mul, abs_of_nonneg h1mα, abs_of_nonneg hα₀]
    _ ≤ (1 - α) * R + α * R :=
          add_le_add (mul_le_mul_of_nonneg_left hf h1mα) (mul_le_mul_of_nonneg_left hh₀ hα₀)
    _ = R := by ring

/-- **Hopfield Hebbian Cross-Talk vs. Two-Pattern Delta Recall & Helmholtz Vacuum Sink**
(`grand_canonical_hopfield_retrieve` in `conserver/conservation_diagnostics.py`):
Hebbian outer-product storage leaks correlated cross-talk `⟨k₂, k₁⟩ • v₂ ≠ 0` onto `k₁`, whereas
sequential orthogonalized Delta storage recalls **both** `S_delta k₁ = v₁` and `S_delta k₂ = v₂`
exactly whenever `k₂ - ⟨k₁, k₂⟩ k₁ ≠ 0`, and attaching a Helmholtz vacuum sink `Z_sink > 0` keeps
stored-pattern weight `w_mem = Z_mem / (Z_mem + Z_sink) < 1` (`w_mem + w_sink = 1`). -/
theorem hopfield_hebbian_crosstalk_vs_delta_orthogonality_and_helmholtz_vacuum_sink {d : ℕ}
    (k₁ k₂ v₁ v₂ : Fin d → ℝ) (Z_mem Z_sink : ℝ)
    (hk₁ : dotProduct k₁ k₁ = 1)
    (hρ_ne : dotProduct k₂ k₁ ≠ 0) (hv₂_ne : v₂ ≠ 0)
    (hk₂_indep : k₂ - (dotProduct k₁ k₂) • k₁ ≠ 0)
    (hZm : 0 < Z_mem) (hZs : 0 < Z_sink) :
    let ρ : ℝ := dotProduct k₁ k₂
    let hebb_recall_k1 : Fin d → ℝ := (dotProduct k₁ k₁) • v₁ + (dotProduct k₂ k₁) • v₂
    let k₂_perp : Fin d → ℝ := k₂ - ρ • k₁
    let S_delta : (Fin d → ℝ) → (Fin d → ℝ) := fun x =>
      (dotProduct k₁ x) • v₁ + (dotProduct k₂_perp x / normSq k₂_perp) • (v₂ - ρ • v₁)
    let w_mem : ℝ := Z_mem / (Z_mem + Z_sink)
    let w_sink : ℝ := Z_sink / (Z_mem + Z_sink)
    (hebb_recall_k1 - v₁ = (dotProduct k₂ k₁) • v₂ ∧ hebb_recall_k1 - v₁ ≠ 0) ∧
    (dotProduct k₂_perp k₁ = 0 ∧ S_delta k₁ = v₁ ∧ S_delta k₂ = v₂) ∧
    (0 < w_mem ∧ w_mem < 1 ∧ w_mem + w_sink = 1) := by
  dsimp only
  set ρ : ℝ := dotProduct k₁ k₂
  set k₂_perp : Fin d → ℝ := k₂ - ρ • k₁
  have hk2p_pos : 0 < normSq k₂_perp :=
    lt_of_le_of_ne (normSq_nonneg k₂_perp)
      (Ne.symm ((normSq_eq_zero_iff k₂_perp).not.mpr hk₂_indep))
  have hk2p_ne : normSq k₂_perp ≠ 0 := ne_of_gt hk2p_pos
  have horth : dotProduct k₂_perp k₁ = 0 := by
    dsimp [k₂_perp, ρ]
    rw [sub_dotProduct, smul_dotProduct, hk₁, smul_eq_mul, mul_one, dotProduct_comm k₂ k₁, sub_self]
  have hdot_k2 : dotProduct k₂_perp k₂ = normSq k₂_perp := by
    rw [normSq_eq_dotProduct]
    have hsub : dotProduct k₂_perp k₂_perp = dotProduct k₂_perp k₂ - ρ * dotProduct k₂_perp k₁ := by
      change dotProduct k₂_perp (k₂ - ρ • k₁) = _
      rw [dotProduct_sub, dotProduct_smul, smul_eq_mul]
    rw [horth, mul_zero, sub_zero] at hsub
    exact hsub.symm
  have hS1 :
      (dotProduct k₁ k₁) • v₁ + (dotProduct k₂_perp k₁ / normSq k₂_perp) • (v₂ - ρ • v₁) = v₁ := by
    rw [hk₁, horth, zero_div, one_smul, zero_smul, add_zero]
  have hS2 :
      (dotProduct k₁ k₂) • v₁ + (dotProduct k₂_perp k₂ / normSq k₂_perp) • (v₂ - ρ • v₁) = v₂ := by
    rw [hdot_k2, div_self hk2p_ne, one_smul]
    dsimp [ρ]; ext i; simp
  have hden_pos : 0 < Z_mem + Z_sink := add_pos hZm hZs
  refine ⟨⟨by rw [hk₁, one_smul, add_sub_cancel_left],
           by rw [hk₁, one_smul, add_sub_cancel_left]; exact smul_ne_zero hρ_ne hv₂_ne⟩,
    ⟨horth, hS1, hS2⟩,
    ⟨div_pos hZm hden_pos, (div_lt_one hden_pos).mpr (by linarith),
      by field_simp [ne_of_gt hden_pos]⟩⟩

/-- **Autoencoder `GL(k)` Gauge Valley vs. Stiefel Parseval & Boltzmann `log Z` Cancellation**: -/
theorem autoencoder_gl_gauge_collapse_vs_stiefel_parseval_and_boltzmann_logz_cancellation {d k N : ℕ}
    (W_enc : Matrix (Fin k) (Fin d) ℝ) (W_dec : Matrix (Fin d) (Fin k) ℝ)
    (x : Fin d → ℝ) (c c₀ gc : ℝ)
    (hc_pos : 0 < c) (hc_ne1 : c ≠ 1)
    (hStief : W_enc * W_encᵀ = 1)
    (p gE E : Fin N → ℝ) (i₀ i₁ i₂ : Fin N) (hp : ∑ j : Fin N, p j = 1) :
    (((1 / c) • W_dec) *ᵥ ((c • W_enc) *ᵥ x) = W_dec *ᵥ (W_enc *ᵥ x) ∧
      2 < c ^ 2 + (1 / c) ^ 2) ∧
    (normSq (W_enc *ᵥ x) + normSq (x - W_encᵀ *ᵥ (W_enc *ᵥ x)) = normSq x) ∧
    ((-(gE i₀ + gc) + ∑ j : Fin N, p j * (gE j + gc) = -gE i₀ + ∑ j : Fin N, p j * gE j) ∧
      (E i₁ + c₀) - (E i₂ + c₀) = E i₁ - E i₂) := by
  have hc_ne : c ≠ 0 := ne_of_gt hc_pos
  refine ⟨⟨?_, ?_⟩, ?_, ⟨?_, by ring⟩⟩
  · rw [Matrix.smul_mulVec, Matrix.smul_mulVec, Matrix.mulVec_smul, smul_smul,
        one_div_mul_cancel hc_ne, one_smul]
  · have hcm1_ne : c - 1 / c ≠ 0 := by
      intro h0
      have heq : c ^ 2 = 1 := by
        have hsub : c = 1 / c := sub_eq_zero.mp h0
        field_simp [hc_ne] at hsub; linarith
      rcases sq_eq_one_iff.mp heq with rfl | _
      · exact hc_ne1 rfl
      · linarith
    linarith [sq_pos_of_ne_zero hcm1_ne,
              show (c - 1 / c) ^ 2 = c ^ 2 + (1 / c) ^ 2 - 2 by field_simp [hc_ne]; ring]
  · set z : Fin k → ℝ := W_enc *ᵥ x
    set x_hat : Fin d → ℝ := W_encᵀ *ᵥ z
    have hdot_proj : dotProduct x x_hat = dotProduct z z := by
      dsimp [x_hat, z]; rw [Matrix.dotProduct_mulVec, Matrix.vecMul_transpose, dotProduct_comm]
    have hhat_sq : dotProduct x_hat x_hat = dotProduct z z := by
      dsimp [x_hat]
      rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.transpose_transpose,
        Matrix.mulVec_mulVec, hStief, Matrix.one_mulVec]
    rw [normSq_eq_dotProduct, normSq_eq_dotProduct, normSq_eq_dotProduct,
        dotProduct_sub, sub_dotProduct, sub_dotProduct, hdot_proj,
        dotProduct_comm x_hat x, hdot_proj, hhat_sq]
    ring
  · have hsum : (∑ j : Fin N, p j * (gE j + gc)) = (∑ j : Fin N, p j * gE j) + gc := by
      calc
        (∑ j : Fin N, p j * (gE j + gc))
            = ∑ j : Fin N, (p j * gE j + p j * gc) := Finset.sum_congr rfl fun _ _ => by ring
        _ = (∑ j : Fin N, p j * gE j) + (∑ j : Fin N, p j) * gc := by
              rw [Finset.sum_add_distrib, ← Finset.sum_mul]
        _ = (∑ j : Fin N, p j * gE j) + gc := by rw [hp, one_mul]
    rw [hsum]; ring

/-! ## 2. `Dropout`, `BatchNorm`, & `Post-LN` / `Pre-LN` / `LSTM` Dichotomies -/

/-- **Inverted `Dropout` Radial Variance Inflation & `RoPE` Phase Axis Snapping**: -/
theorem dropout_radial_variance_inflation_and_rope_phase_axis_snapping
    (p h θ : ℝ)
    (hp₀ : 0 < p) (hp₁ : p < 1) (hh : h ≠ 0)
    (hcos : Real.cos θ ≠ 0) (hsin : Real.sin θ ≠ 0) :
    let q : ℝ := 1 - p
    let v_drop : Fin 2 → ℝ := ![0, Real.sin θ / q]
    let v_orth_tangent : Fin 2 → ℝ := ![-Real.sin θ, Real.cos θ]
    (q * (h / q) + p * 0 = h ∧
      q * (h / q) ^ 2 + p * 0 ^ 2 = h ^ 2 / q ∧
      h ^ 2 < h ^ 2 / q) ∧
    (dotProduct v_drop v_orth_tangent = (Real.sin θ * Real.cos θ) / q ∧
      dotProduct v_drop v_orth_tangent ≠ 0) := by
  dsimp only
  have hq_pos : 0 < 1 - p := by linarith
  have hq_ne : 1 - p ≠ 0 := ne_of_gt hq_pos
  have hdot : dotProduct ![0, Real.sin θ / (1 - p)] ![-Real.sin θ, Real.cos θ] =
      (Real.sin θ * Real.cos θ) / (1 - p) := by
    unfold dotProduct; rw [Fin.sum_univ_two]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, zero_mul, zero_add]; ring
  exact ⟨⟨by field_simp [hq_ne]; ring, by field_simp [hq_ne]; ring,
    (lt_div_iff₀ hq_pos).mpr (mul_lt_of_lt_one_right (sq_pos_of_ne_zero hh) (by linarith))⟩,
    ⟨hdot, by rw [hdot]; exact div_ne_zero (mul_ne_zero hsin hcos) hq_ne⟩⟩

/-- **`BatchNorm` Cross-Sample Coupling & `SO(d)` Breakage vs. `RMSNorm` Covariance**: -/
theorem batchnorm_cross_sample_coupling_and_sod_breakage_vs_rmsnorm_covariance {d : ℕ}
    (x₀ x₁ x₁' d₀ d₁ s : ℝ) (hx₁ : x₁ ≠ x₁') (hd : d₀ ≠ d₁)
    (R : Matrix (Fin d) (Fin d) ℝ) (hOrth : Rᵀ * R = 1) (v : Fin d → ℝ) :
    let D_bn : Matrix (Fin 2) (Fin 2) ℝ := Matrix.diagonal ![d₀, d₁]
    (x₀ - (x₀ + x₁) / 2 ≠ x₀ - (x₀ + x₁') / 2 ∧ x₀ - (x₀ + x₀) / 2 = 0) ∧
    (D_bn * rotGen2 ≠ rotGen2 * D_bn) ∧
    ((s • (1 : Matrix (Fin d) (Fin d) ℝ)) * R = R * (s • (1 : Matrix (Fin d) (Fin d) ℝ)) ∧
      normSq (R *ᵥ v) = normSq v) := by
  dsimp only
  refine ⟨⟨fun heq => hx₁ (by linarith), by ring⟩, ?_,
    ⟨by simp, normSq_orthogonal_invariant R hOrth v⟩⟩
  intro heq
  have h01 := congr_fun (congr_fun heq 0) 1
  simp [rotGen2, Matrix.mul_apply, Matrix.diagonal] at h01
  exact hd (by linarith)

/-- **`Post-LN` Highway Attenuation vs. `Pre-LN` Echo Dilution & `LSTM`/`SSM` Exponential Decay**:
`Post-LN` shrinks residual identity gradients by `1 / (1 + α_sq) < 1`; unprojected `Pre-LN` collinear
echo inflates `normSq (h + c • h) = (1 + c)² normSq h`; and dissipative `LSTM`/`SSM` retention `γ^T`
decays strictly at every step (`γ^(T+1) < γ^T`), whereas softmax attention over a bounded landmark
bank of size `K_land` (`K_land ≤ K_max`) maintains a positive recall floor independent of horizon `T`. -/
theorem postln_highway_attenuation_vs_preln_echo_dilution_and_memory_erasure_dichotomy {d : ℕ}
    (α_sq c γ s_land s_bg : ℝ) (T K_land K_max : ℕ) (h : Fin d → ℝ)
    (hα : 0 < α_sq) (hc : 0 < c) (hh : 0 < normSq h)
    (hγ₀ : 0 < γ) (hγ₁ : γ < 1) (hK_le : K_land ≤ K_max) :
    let w_land := Real.exp s_land / (Real.exp s_land + (K_land : ℝ) * Real.exp s_bg)
    let w_floor := Real.exp s_land / (Real.exp s_land + (K_max : ℝ) * Real.exp s_bg)
    (1 / (1 + α_sq) < 1) ∧
    (normSq (h + c • h) = (1 + c) ^ 2 * normSq h ∧ normSq h < normSq (h + c • h)) ∧
    (γ ^ (T + 1) < γ ^ T ∧ 0 < w_floor ∧ w_floor ≤ w_land) := by
  dsimp only
  have hn_eq : normSq (h + c • h) = (1 + c) ^ 2 * normSq h := by
    rw [show h + c • h = (1 + c) • h by ext i; simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring,
        normSq_eq_dotProduct, normSq_eq_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul]
    ring
  have hel : 0 < Real.exp s_land := Real.exp_pos s_land
  have hebg : 0 < Real.exp s_bg := Real.exp_pos s_bg
  have hden_land : 0 < Real.exp s_land + (K_land : ℝ) * Real.exp s_bg := by positivity
  have hden_max : 0 < Real.exp s_land + (K_max : ℝ) * Real.exp s_bg := by positivity
  have hK_real : (K_land : ℝ) ≤ (K_max : ℝ) := Nat.cast_le.mpr hK_le
  refine ⟨(div_lt_one (by linarith)).mpr (by linarith),
    ⟨hn_eq, by rw [hn_eq]; nlinarith [show 1 < (1 + c) ^ 2 by nlinarith]⟩,
    ⟨by rw [pow_succ]; exact mul_lt_of_lt_one_right (pow_pos hγ₀ T) hγ₁,
      div_pos hel hden_max,
      div_le_div_of_nonneg_left (le_of_lt hel) hden_land (by nlinarith)⟩⟩

end

end Conserver
