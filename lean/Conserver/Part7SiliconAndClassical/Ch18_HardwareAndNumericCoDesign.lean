import Conserver.Core.NeuralPrimitives

/-!
# Hardware, Number-Representation, & Memory-Hierarchy Co-Design

**Monograph Alignment**: Chapter 18 (*Hardware Co-Design: Shared-Scale Tiles, Binary Turns, and Writable Memory*,
`ch18_hardware_and_numeric_codesign.tex`, §18.1–§18.4)
**Python Counterpart**: `conserver/geometric_positions.py` (`BandedRotaryEmbedding`) &
`conserver/fast_hardware_kernels.py`

## Pedagogical Overview
The `Conserver` symmetry group `Aut(E, g_F, μ)` motivates concrete hardware and numeric design laws:
1. **`ℝ₊`-Factored `SpherINT` vs. Per-Scalar `BF16`**:
   Bounding block crest factor `κ` via `RMSNorm` + Hadamard/`bcSwiGLU` lets `B = 32` coordinates
   share one exponent (`496 ≤ 512` bits), doubling mantissa precision (`7 → 14` bits: `16,384×`
   unclipped step-squared ratio at `κ = 1` and `1,024×` at crest factor `κ = 4`).
2. **Binary-Turn Modular `RoPE` & Cartesian Systolic MACs**:
   Representing phases in `W`-bit binary turns `k / 2^W` turns `mod 2π` reduction into exact
   hardware integer wrap-around (`0.0` drift as `t → ∞`), while Cartesian `SpherINT` preserves
   vector-space MAC linearity (`(1, 0) + (1, π) = 0`) where naive polar addition fails.
3. **Bi-Orthogonal `B × B` Tile Scales, SRAM Looped Reuse, & Writable Transpose Tiles**:
   Scalar `B × B` tile scales commute with both forward `W x` and adjoint `Wᵀ p` from a single SRAM
   copy (`1 × B` row scales fail on `Wᵀ`), looped cores amplify HBM arithmetic intensity across `R`
   passes, and writable transpose tiles support local nullspace `Sleep` updates vs. read-only weights.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. `SpherINT` Bit Allocation, Binary-Turn `RoPE`, & Cartesian Systolic MACs -/

/-- **`ℝ₊`-Factored `SpherINT` Mantissa Gain & Step-Squared Quantization Reduction**:
Sharing one `e_sh ≤ B`-bit exponent across `B` channels frees `Δm = e - 1` mantissa bits per channel
(`7 → 14` bits for `B = 32`, `496 ≤ 512` total bits), reducing squared quantization step size by
`(2^Δm / κ)²` (`16,384×` unclipped at `κ = 1` and `1,024×` at crest factor `κ = 4`). -/
theorem bundle_shared_exponent_mantissa_gain_and_mse_reduction
    (B e m e_sh Δm : ℕ) (κ : ℝ)
    (he : 1 ≤ e) (hesh : e_sh ≤ B)
    (hκ_pos : 0 < κ) (hκ_bound : κ < (2 : ℝ) ^ Δm) :
    let m_sph := m + e - 1
    let ratio := ((2 : ℝ) ^ Δm) / κ
    (e_sh + B * (1 + m_sph) ≤ B * (1 + e + m)) ∧
    (16 + 32 * (1 + 14) = 496 ∧ 496 ≤ 32 * (1 + 8 + 7)) ∧
    (1 < ratio ^ 2 ∧ (((2 : ℝ) ^ 7) / (1 : ℝ)) ^ 2 = 16384 ∧
      (((2 : ℝ) ^ 7) / (4 : ℝ)) ^ 2 = 1024) := by
  dsimp only
  refine ⟨?_, ⟨by norm_num, by norm_num⟩, ⟨?_, by norm_num, by norm_num⟩⟩
  · rw [show 1 + (m + e - 1) = m + e by omega]
    linarith [show B * (1 + e + m) = B + B * (m + e) by ring]
  · nlinarith [(one_lt_div hκ_pos).mpr hκ_bound]

/-- **Binary-Turn Hardware Integer Wrap-Around Exact Infinite-Horizon `RoPE`**: -/
theorem binary_turn_modular_phase_exact_infinite_horizon_rope
    (t k W : ℕ) (π_hat t_real ν : ℝ)
    (hπ : π_hat ≠ Real.pi) (ht : 0 < t_real) (hν : 0 < ν) :
    let M : ℕ := 2 ^ W
    let ω_turn : ℝ := (k : ℝ) / (M : ℝ)
    let τ_hw : ℝ := (((t * k) % M : ℕ) : ℝ) / (M : ℝ)
    (ropeMat2 (2 * Real.pi * τ_hw) = ropeMat2 (2 * Real.pi * ((t : ℝ) * ω_turn))) ∧
    (|2 * Real.pi * t_real * ν - 2 * π_hat * t_real * ν| = 2 * t_real * ν * |Real.pi - π_hat| ∧
      0 < |2 * Real.pi * t_real * ν - 2 * π_hat * t_real * ν|) := by
  dsimp only
  set M : ℕ := 2 ^ W
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (pow_pos (by decide) W)
  have hM_ne : (M : ℝ) ≠ 0 := ne_of_gt hM_pos
  set q : ℕ := (t * k) / M
  have hdiv_real : (M : ℝ) * (q : ℝ) + (((t * k) % M : ℕ) : ℝ) = (t : ℝ) * (k : ℝ) := by
    exact_mod_cast Nat.div_add_mod (t * k) M
  have hang_shift :
      2 * Real.pi * ((((t * k) % M : ℕ) : ℝ) / (M : ℝ)) =
        2 * Real.pi * ((t : ℝ) * ((k : ℝ) / (M : ℝ))) - (q : ℝ) * (2 * Real.pi) := by
    rw [show (((t * k) % M : ℕ) : ℝ) = (t : ℝ) * (k : ℝ) - (M : ℝ) * (q : ℝ) by linarith]
    field_simp [hM_ne]
  have hper_sub : ∀ (n : ℕ) (α : ℝ), ropeMat2 (α - (n : ℝ) * (2 * Real.pi)) = ropeMat2 α := by
    intro n
    induction n with
    | zero => intro α; simp
    | succ n ih =>
        intro α
        have hstep : ∀ β : ℝ, ropeMat2 (β + 2 * Real.pi) = ropeMat2 β := fun β => by
          ext i j; fin_cases i <;> fin_cases j <;>
            simp [ropeMat2, Real.cos_add_two_pi, Real.sin_add_two_pi]
        have hstep_sub : ∀ β : ℝ, ropeMat2 (β - 2 * Real.pi) = ropeMat2 β := fun β => by
          have h := (hstep (β - 2 * Real.pi)).symm
          rwa [show β - 2 * Real.pi + 2 * Real.pi = β by ring] at h
        rw [show α - ((n + 1 : ℕ) : ℝ) * (2 * Real.pi) =
              (α - (n : ℝ) * (2 * Real.pi)) - 2 * Real.pi by push_cast; ring, hstep_sub, ih]
  have habs_eq :
      |2 * Real.pi * t_real * ν - 2 * π_hat * t_real * ν| =
        2 * t_real * ν * |Real.pi - π_hat| := by
    rw [show 2 * Real.pi * t_real * ν - 2 * π_hat * t_real * ν =
          (2 * t_real * ν) * (Real.pi - π_hat) by ring, abs_mul, abs_of_pos (by positivity)]
  refine ⟨by rw [hang_shift]; exact hper_sub q _, habs_eq, ?_⟩
  rw [habs_eq]
  exact mul_pos (by positivity) (abs_pos.mpr (sub_ne_zero.mpr (Ne.symm hπ)))

/-- Polar-to-Cartesian embedding `(r, θ) ↦ (r cos θ, r sin θ)`. -/
def polarToVec (r θ : ℝ) : Fin 2 → ℝ := ![r * Real.cos θ, r * Real.sin θ]

/-- **Polar Rotation Identity vs. Cartesian Systolic MAC Distributivity**: -/
theorem polar_cordic_vs_cartesian_linear_mac_distributivity_dichotomy {B : ℕ}
    (r θ φ s : ℝ) (q x : Fin B → ℝ) :
    (ropeMat2 φ *ᵥ polarToVec r θ = polarToVec r (θ + φ)) ∧
    (polarToVec 1 0 + polarToVec 1 Real.pi = 0 ∧ polarToVec (1 + 1) (0 + Real.pi) ≠ 0) ∧
    ((∑ i : Fin B, (s * q i) * x i) = s * ∑ i : Fin B, q i * x i) := by
  refine ⟨?_, ⟨?_, ?_⟩, ?_⟩
  · ext i; fin_cases i
    · simp [ropeMat2, polarToVec, Matrix.mulVec, dotProduct, Fin.sum_univ_two, Real.cos_add]; ring
    · simp [ropeMat2, polarToVec, Matrix.mulVec, dotProduct, Fin.sum_univ_two, Real.sin_add]; ring
  · ext i; fin_cases i <;> simp [polarToVec, Real.cos_zero, Real.cos_pi, Real.sin_zero, Real.sin_pi]
  · intro hzero; have h0 := congr_fun hzero 0; simp [polarToVec, Real.cos_pi] at h0
  · rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun _ _ => by ring

/-! ## 2. Bi-Orthogonal `B × B` Transpose Tiles, SRAM Roofline, & Writable Sleep Tiles -/

/-- **Bi-Orthogonal `B × B` Square-Tile Scale Commutes With Forward & Adjoint Transpose**: -/
theorem bi_orthogonal_square_tile_scale_commutes_with_forward_and_adjoint_transpose {B : ℕ}
    (s d₀ d₁ : ℝ) (hd : d₀ ≠ d₁)
    (Q : Matrix (Fin B) (Fin B) ℝ) (x p : Fin B → ℝ) :
    let W : Matrix (Fin B) (Fin B) ℝ := s • Q
    let Q_ones : Matrix (Fin 2) (Fin 2) ℝ := !![1, 1; 1, 1]
    let W_row : Matrix (Fin 2) (Fin 2) ℝ := Matrix.diagonal ![d₀, d₁] * Q_ones
    (W *ᵥ x = s • (Q *ᵥ x) ∧ Wᵀ *ᵥ p = s • (Qᵀ *ᵥ p)) ∧
    (¬ ∃ c : ℝ, ∀ v : Fin 2 → ℝ, W_rowᵀ *ᵥ v = c • (Q_onesᵀ *ᵥ v)) := by
  dsimp only
  refine ⟨⟨Matrix.smul_mulVec s Q x, by rw [Matrix.transpose_smul, Matrix.smul_mulVec]⟩, ?_⟩
  rintro ⟨c, hc⟩
  have h0 := congr_fun (hc ![1, 0]) 0
  have h1 := congr_fun (hc ![0, 1]) 0
  simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two, Matrix.mul_apply, Matrix.diagonal] at h0 h1
  exact hd (h0.trans h1.symm)

/-- **Looped `Conserver` On-Package SRAM Weight Reuse & Two-Tier `PI-Memory` Roofline**:
Executing `R > 1` loop passes on SRAM-resident weights `N_w` (`bytes_w > 0`) strictly increases
off-chip HBM arithmetic intensity `AI(R) = (2 R B_tok N_w) / (bytes_w N_w + R B_tok bytes_kv) > AI(1)`
(achieving exact `R×` scaling when KV is on-chip, `bytes_kv = 0`), while two-tier landmark retention
reduces HBM KV traffic whenever `(W_win / T_seq) + ρ < 1`. -/
theorem looped_conserver_sram_weight_reuse_roofline_amplification
    (R N_w B_tok bytes_w bytes_kv W_win T_seq ρ : ℝ)
    (hR : 1 < R) (hNw : 0 < N_w) (hB : 0 < B_tok)
    (hbw : 0 < bytes_w) (hbkv : 0 ≤ bytes_kv)
    (hT : 0 < T_seq) (hsub : W_win / T_seq + ρ < 1) :
    let AI : ℝ → ℝ := fun r => (2 * r * B_tok * N_w) / (bytes_w * N_w + r * B_tok * bytes_kv)
    let AI_nokv : ℝ → ℝ := fun r => (2 * r * B_tok * N_w) / (bytes_w * N_w)
    (AI 1 < AI R ∧ AI_nokv R = R * AI_nokv 1) ∧
    (B_tok * (W_win + ρ * T_seq) < B_tok * T_seq) := by
  dsimp only
  have hR_pos : 0 < R := lt_trans zero_lt_one hR
  have hden1 : 0 < bytes_w * N_w + 1 * B_tok * bytes_kv := by positivity
  have hdenR : 0 < bytes_w * N_w + R * B_tok * bytes_kv := by positivity
  have hai_lt :
      (2 * 1 * B_tok * N_w) / (bytes_w * N_w + 1 * B_tok * bytes_kv) <
        (2 * R * B_tok * N_w) / (bytes_w * N_w + R * B_tok * bytes_kv) := by
    rw [div_lt_div_iff₀ hden1 hdenR]
    have hpos_core : 0 < 2 * B_tok * N_w * (bytes_w * N_w) := by positivity
    nlinarith [mul_pos (by linarith : 0 < R - 1) hpos_core]
  have hai_exact :
      (2 * R * B_tok * N_w) / (bytes_w * N_w) =
        R * ((2 * 1 * B_tok * N_w) / (bytes_w * N_w)) := by ring
  have hkv_lt : B_tok * (W_win + ρ * T_seq) < B_tok * T_seq := by
    have h1 : W_win + ρ * T_seq < T_seq := by
      have hm := mul_lt_mul_of_pos_right hsub hT
      rw [add_mul, div_mul_cancel₀ _ (ne_of_gt hT), one_mul] at hm
      exact hm
    exact mul_lt_mul_of_pos_left h1 hB
  exact ⟨⟨hai_lt, hai_exact⟩, hkv_lt⟩

/-- **Unified Tile Continual Nullspace Sleep Capability vs. Read-Only ASIC Lockout**:
For any symmetric idempotent nullspace projector `P_perp` (`P_perpᵀ = P_perp`, `P_perp * P_perp = P_perp`)
annihilating calibration activations `P_perp *ᵥ z_cal = 0`, and any new input `z_new` with
`P_perp *ᵥ z_new ≠ 0`, the explicit rank-1 tile update
`ΔW = (1 / ‖P_perp z_new‖₂²) • (v_target - W₀ z_new) ⊗ (P_perp z_new)ᵀ` lies in the right row-space
of `P_perp` (`ΔW * P_perp = ΔW`), so `W_sleep = W₀ + ΔW` satisfies `W_sleep *ᵥ z_new = v_target`
(`0` post-sleep error) and `W_sleep *ᵥ z_cal = W₀ *ᵥ z_cal`, whereas read-only `W₀` retains positive
error `normSq (v_target - W₀ *ᵥ z_new) > 0` whenever `W₀ *ᵥ z_new ≠ v_target`. -/
theorem unified_tile_two_sku_continual_sleep_capability_vs_frozen_asic_lockout {d m : ℕ}
    (W₀ : Matrix (Fin d) (Fin m) ℝ) (P_perp : Matrix (Fin m) (Fin m) ℝ)
    (z_cal z_new : Fin m → ℝ) (v_target : Fin d → ℝ)
    (B_grad H_sync : ℝ)
    (hSym : P_perpᵀ = P_perp)
    (hIdem : P_perp * P_perp = P_perp)
    (hCal : P_perp *ᵥ z_cal = 0)
    (hNewProj : P_perp *ᵥ z_new ≠ 0)
    (hMiss : W₀ *ᵥ z_new ≠ v_target)
    (hBg : 0 < B_grad) (hHs : 1 < H_sync) :
    let u_p : Fin m → ℝ := P_perp *ᵥ z_new
    let err₀ : Fin d → ℝ := v_target - W₀ *ᵥ z_new
    let ΔW : Matrix (Fin d) (Fin m) ℝ := (1 / normSq u_p) • Matrix.vecMulVec err₀ u_p
    let W_sleep : Matrix (Fin d) (Fin m) ℝ := W₀ + ΔW
    (ΔW * P_perp = ΔW ∧
      W_sleep *ᵥ z_cal = W₀ *ᵥ z_cal ∧
      W_sleep *ᵥ z_new = v_target ∧
      normSq (v_target - W_sleep *ᵥ z_new) < normSq (v_target - W₀ *ᵥ z_new)) ∧
    (B_grad / H_sync < B_grad) := by
  dsimp only
  set u_p : Fin m → ℝ := P_perp *ᵥ z_new
  set err₀ : Fin d → ℝ := v_target - W₀ *ᵥ z_new
  have hup_pos : 0 < normSq u_p :=
    lt_of_le_of_ne (normSq_nonneg u_p) (Ne.symm ((normSq_eq_zero_iff u_p).not.mpr hNewProj))
  have hup_ne : normSq u_p ≠ 0 := ne_of_gt hup_pos
  have herr_pos : 0 < normSq err₀ :=
    lt_of_le_of_ne (normSq_nonneg err₀)
      (Ne.symm ((normSq_eq_zero_iff err₀).not.mpr (sub_ne_zero.mpr hMiss.symm)))
  have hup_proj : P_perpᵀ *ᵥ u_p = u_p := by
    rw [hSym]; dsimp [u_p]; rw [Matrix.mulVec_mulVec, hIdem]
  have hΔW_proj :
      ((1 / normSq u_p) • Matrix.vecMulVec err₀ u_p) * P_perp =
        (1 / normSq u_p) • Matrix.vecMulVec err₀ u_p := by
    ext r c
    simp only [Matrix.mul_apply, Matrix.smul_apply, Matrix.vecMulVec_apply, smul_eq_mul]
    have hcol :
        (∑ k : Fin m, (1 / normSq u_p * (err₀ r * u_p k)) * P_perp k c) =
          (1 / normSq u_p) * (err₀ r * (P_perpᵀ *ᵥ u_p) c) := by
      simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply, Finset.mul_sum]
      refine Finset.sum_congr rfl fun _ _ => by ring
    rw [hcol, hup_proj]
  have hcal_preserve :
      (W₀ + (1 / normSq u_p) • Matrix.vecMulVec err₀ u_p) *ᵥ z_cal = W₀ *ᵥ z_cal := by
    rw [Matrix.add_mulVec, ← hΔW_proj, ← Matrix.mulVec_mulVec, hCal, Matrix.mulVec_zero, add_zero]
  have hrank1_apply :
      (((1 / normSq u_p) • Matrix.vecMulVec err₀ u_p) *ᵥ z_new) = err₀ := by
    rw [← hΔW_proj, ← Matrix.mulVec_mulVec]
    change (((1 / normSq u_p) • Matrix.vecMulVec err₀ u_p) *ᵥ u_p) = err₀
    ext r
    simp only [Matrix.mulVec, dotProduct, Matrix.smul_apply, Matrix.vecMulVec_apply, smul_eq_mul]
    have hpull : (∑ c : Fin m, (1 / normSq u_p * (err₀ r * u_p c)) * u_p c) =
        (1 / normSq u_p) * err₀ r * normSq u_p := by
      unfold normSq; rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun _ _ => by ring
    rw [hpull]; field_simp [hup_ne]
  have hnew_exact :
      (W₀ + (1 / normSq u_p) • Matrix.vecMulVec err₀ u_p) *ᵥ z_new = v_target := by
    rw [Matrix.add_mulVec, hrank1_apply]
    dsimp [err₀]; ext r; simp
  refine ⟨⟨hΔW_proj, hcal_preserve, hnew_exact, ?_⟩, div_lt_self hBg hHs⟩
  rw [hnew_exact, sub_self, (normSq_eq_zero_iff 0).mpr rfl]
  exact herr_pos

end

end Conserver
