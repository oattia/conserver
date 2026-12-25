import Conserver.Core.NeuralPrimitives
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic

/-!
# Covariant Latent World Models, Liouville Volume, & Causal Caveats

**Monograph Alignment**: Chapter 12 (*Decoder-Free World Models: Preventing Collapse and Rollout Drift*,
`ch12_latent_world_models.tex`, §12.1–§12.4)
**Python Counterpart**: `conserver/distributed_and_robustness.py` (`ContinuumPIJEPA`,
`liouville_volume_guard`) & `conserver/optimizer_and_losses.py` (`SpatialWorldHead`, `SE3FrameHead`)

## Pedagogical Overview
Why do decoder-free Joint-Embedding Predictive Architectures (`JEPA`) collapse, drift off-manifold
during multi-step rollouts, or blur multimodal futures?
1. **Weyl Contraction Collapse vs. Liouville Log-Volume & `OrthoEMA`**:
   Removing an external decoder leaves `ℝ₊` scale unlocked (`z ↦ λ z` drives MSE `→ 0`), whereas
   the Liouville barrier `½(v - 1 - log v)` uniquely selects unit isotropy `v = 1`, computes in
   `O(B² d + B³)` via Dual-Gram invariance when `B < d`, and pairs with `1`-step Newton–Schulz
   `OrthoEMA` (`O(e²)` shrinkage cancellation, zero SVD).
2. **Spherical `PI-JEPA` Rollout, Cayley / Double-Householder Isometries, & Section Expressivity**:
   `piJepaAutoStep` preserves exact target norm `R_target` across arbitrary rollout horizons `K`,
   while spherical geodesics, incremental double-Householder reflections, and `eps`-free skew
   Cayley operators break the single-step `90°` hemisphere barrier, preserve multi-object inner
   products, and maintain spatial section expressivity without global-pooling collapse.
3. **Quotient Planning Speedup, Conditional Fiber Flow, & Pearl Causal Non-Identifiability**:
   Planning in latent quotient space before one conditional fiber render saves
   `K ((M - 1) S_diff N_patch - M N_lat)` FLOPs, eliminates deterministic MSE blur on bimodal fibers,
   and requires explicit `do(A = a)` action conditioning by Pearl's observational non-identifiability theorem.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Decoder-Free `JEPA` Collapse, Liouville Volume Barrier, & `OrthoEMA` -/

/-- **Decoder-Free `JEPA` Collapses Under Unbroken `ℝ₊` Weyl Contraction**: -/
theorem jepa_decoder_free_weyl_contraction_collapse {d : ℕ}
    (z_pred z_tgt : Fin d → ℝ) (herr : 0 < normSq (z_pred - z_tgt))
    (lam : ℝ) (hlam_pos : 0 < lam) (hlam_lt : lam < 1) :
    let err := normSq (z_pred - z_tgt)
    (normSq (lam • z_pred - lam • z_tgt) = lam ^ 2 * err ∧
      normSq (lam • z_pred - lam • z_tgt) < err) ∧
    (∀ ε : ℝ, 0 < ε → ∃ c : ℝ, 0 < c ∧ c ^ 2 * err < ε) := by
  dsimp only
  have hscale : normSq (lam • z_pred - lam • z_tgt) = lam ^ 2 * normSq (z_pred - z_tgt) := by
    unfold normSq
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun _ _ => by ring
  have hsq_lt : lam ^ 2 < 1 := by nlinarith
  refine ⟨⟨hscale, by rw [hscale]; nlinarith [mul_lt_mul_of_pos_right hsq_lt herr]⟩, ?_⟩
  intro ε hε
  let c := min (1 / 2 : ℝ) (Real.sqrt (ε / (2 * normSq (z_pred - z_tgt))))
  have hratio_pos : 0 < ε / (2 * normSq (z_pred - z_tgt)) := div_pos hε (by positivity)
  have hc_pos : 0 < c := lt_min (by norm_num) (Real.sqrt_pos.mpr hratio_pos)
  have hc_le : c ≤ Real.sqrt (ε / (2 * normSq (z_pred - z_tgt))) := min_le_right _ _
  refine ⟨c, hc_pos, ?_⟩
  have hc_sq : c ^ 2 ≤ ε / (2 * normSq (z_pred - z_tgt)) := by
    calc
      c ^ 2 ≤ (Real.sqrt (ε / (2 * normSq (z_pred - z_tgt)))) ^ 2 :=
        pow_le_pow_left₀ (le_of_lt hc_pos) hc_le 2
      _ = ε / (2 * normSq (z_pred - z_tgt)) := Real.sq_sqrt (le_of_lt hratio_pos)
  have herr_ne : normSq (z_pred - z_tgt) ≠ 0 := ne_of_gt herr
  have hprod : c ^ 2 * normSq (z_pred - z_tgt) ≤ ε / 2 := by
    calc
      c ^ 2 * normSq (z_pred - z_tgt)
          ≤ (ε / (2 * normSq (z_pred - z_tgt))) * normSq (z_pred - z_tgt) :=
            mul_le_mul_of_nonneg_right hc_sq (le_of_lt herr)
      _ = ε / 2 := by field_simp [herr_ne]
  linarith

/-- **Liouville Log-Volume Potential Prevents Collapse & Selects Unit Isotropy**: -/
theorem liouville_log_volume_prevents_collapse_and_selects_isotropy
    (v : ℝ) (hv : 0 < v) :
    let liouvilleMode := (v - 1 - Real.log v) / 2
    (0 ≤ liouvilleMode) ∧
    (liouvilleMode = 0 ↔ v = 1) ∧
    (v < 1 → (1 - 1 / v) / 2 < 0) := by
  dsimp only
  have hle : Real.log v ≤ v - 1 := Real.log_le_sub_one_of_pos hv
  refine ⟨by linarith, ?_, fun hv_lt1 => by linarith [(one_lt_div hv).mpr hv_lt1]⟩
  constructor
  · intro h0
    by_contra hne
    linarith [Real.log_lt_sub_one_of_pos hv hne]
  · rintro rfl; simp

/-- **Dual-Gram `O(B² d + B³)` `O(d)`-Invariant Liouville Speedup & Nonzero Spectrum Transfer**:
The `B × B` dual Gram `Z * Zᵀ` is strictly invariant under right `O(d)` rotations `Z ↦ Z * R`,
matches every spectral power trace `tr((Zᵀ Z)^{k+1}) = tr((Z Zᵀ)^{k+1})` (`k : ℕ`) of the `d × d`
covariance `Zᵀ * Z`, maps every nonzero eigenpair `(Zᵀ Z) v = λ v` (`λ ≠ 0, v ≠ 0`) to a nonzero
eigenpair `(Z Zᵀ) (Z v) = λ (Z v)` (`Z v ≠ 0`), and reduces cubic complexity `B d² + d³` to
`B² d + B³` whenever `B < d`. -/
theorem liouville_dual_gram_invariance_and_cubic_complexity_reduction {B d : ℕ}
    (Z : Matrix (Fin B) (Fin d) ℝ) (R : Matrix (Fin d) (Fin d) ℝ) (hR : R * Rᵀ = 1)
    (hB : 0 < B) (hBd : B < d) :
    ((Z * R) * (Z * R)ᵀ = Z * Zᵀ) ∧
    (∀ k : ℕ, Matrix.trace ((Zᵀ * Z) ^ (k + 1)) = Matrix.trace ((Z * Zᵀ) ^ (k + 1))) ∧
    (∀ (v : Fin d → ℝ) (lam : ℝ),
      (Zᵀ * Z) *ᵥ v = lam • v →
        (Z * Zᵀ) *ᵥ (Z *ᵥ v) = lam • (Z *ᵥ v) ∧ (lam ≠ 0 → v ≠ 0 → Z *ᵥ v ≠ 0)) ∧
    (B ^ 2 * d + B ^ 3 < B * d ^ 2 + d ^ 3) := by
  have hshift : ∀ k : ℕ, Z * ((Zᵀ * Z) ^ k * Zᵀ) = (Z * Zᵀ) ^ (k + 1) := by
    intro k
    induction k with
    | zero => simp [pow_one]
    | succ m ih =>
        calc
          Z * ((Zᵀ * Z) ^ (m + 1) * Zᵀ)
              = Z * (((Zᵀ * Z) * (Zᵀ * Z) ^ m) * Zᵀ) := by rw [pow_succ']
          _ = (Z * Zᵀ) * (Z * ((Zᵀ * Z) ^ m * Zᵀ)) := by simp [Matrix.mul_assoc]
          _ = (Z * Zᵀ) * (Z * Zᵀ) ^ (m + 1) := by rw [ih]
          _ = (Z * Zᵀ) ^ (m + 1 + 1) := (pow_succ' (Z * Zᵀ) (m + 1)).symm
  refine ⟨?_, ?_, ?_, ?_⟩
  · calc
      (Z * R) * (Z * R)ᵀ = Z * (R * Rᵀ) * Zᵀ := by simp [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = Z * Zᵀ := by rw [hR, Matrix.mul_one]
  · intro k
    calc
      Matrix.trace ((Zᵀ * Z) ^ (k + 1))
          = Matrix.trace (Zᵀ * (Z * (Zᵀ * Z) ^ k)) := by rw [pow_succ', Matrix.mul_assoc]
      _ = Matrix.trace ((Z * (Zᵀ * Z) ^ k) * Zᵀ) := Matrix.trace_mul_comm Zᵀ _
      _ = Matrix.trace (Z * ((Zᵀ * Z) ^ k * Zᵀ)) := by rw [Matrix.mul_assoc]
      _ = Matrix.trace ((Z * Zᵀ) ^ (k + 1)) := by rw [hshift k]
  · intro v lam heig
    refine ⟨?_, ?_⟩
    · calc
        (Z * Zᵀ) *ᵥ (Z *ᵥ v)
            = Z *ᵥ ((Zᵀ * Z) *ᵥ v) := by simp [Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = Z *ᵥ (lam • v) := by rw [heig]
        _ = lam • (Z *ᵥ v) := Matrix.mulVec_smul Z lam v
    · intro hlam hv hZv0
      have h0 : lam • v = 0 := by
        rw [← heig, ← Matrix.mulVec_mulVec, hZv0, Matrix.mulVec_zero]
      exact (smul_eq_zero.mp h0).elim hlam hv
  · have h1 : B ^ 2 * d < B * d ^ 2 := by
      have hmul : B * B < B * d := Nat.mul_lt_mul_of_pos_left hBd hB
      nlinarith
    exact Nat.add_lt_add h1 (Nat.pow_lt_pow_left hBd (by decide : 3 ≠ 0))

/-- **`1`-Step TensorCore Newton–Schulz `OrthoEMA` Quadratic Defect Cancellation**: -/
theorem ortho_ema_single_newton_schulz_quadratic_defect_cancellation
    (e : ℝ) (he_pos : 0 < e) (he_lt : e < 1) :
    let ns_scale := (3 - (1 - e)) / 2
    let new_sq_norm := (1 - e) * ns_scale ^ 2
    (new_sq_norm - 1 = -(3 / 4 : ℝ) * e ^ 2 - (1 / 4 : ℝ) * e ^ 3) ∧
    (|new_sq_norm - 1| < e ^ 2 ∧ e ^ 2 < e) := by
  dsimp only
  have hid : (1 - e) * ((3 - (1 - e)) / 2) ^ 2 - 1 = -(3 / 4 : ℝ) * e ^ 2 - (1 / 4 : ℝ) * e ^ 3 := by
    ring
  have he2 : 0 < e ^ 2 := pow_pos he_pos 2
  have he3 : 0 < e ^ 3 := pow_pos he_pos 3
  have hneg : -(3 / 4 : ℝ) * e ^ 2 - (1 / 4 : ℝ) * e ^ 3 < 0 := by linarith
  have habs : |(1 - e) * ((3 - (1 - e)) / 2) ^ 2 - 1| = (3 / 4 : ℝ) * e ^ 2 + (1 / 4 : ℝ) * e ^ 3 := by
    rw [hid, abs_of_neg hneg]; ring
  have hlt_sq : |(1 - e) * ((3 - (1 - e)) / 2) ^ 2 - 1| < e ^ 2 := by
    rw [habs]; nlinarith [mul_lt_mul_of_pos_left he_lt he2]
  exact ⟨hid, hlt_sq, by nlinarith⟩

/-! ## 2. Spherical `PI-JEPA` Rollout, Lie Operators, & Section Expressivity -/

/-- `O(d)`-linear orthogonalized spherical `PI-JEPA` latent rollout step. -/
def piJepaAutoStep {d : ℕ} (R_target : ℝ) (z u_raw : Fin d → ℝ) (β : ℝ) : Fin d → ℝ :=
  let u_perp : Fin d → ℝ := u_raw - (dotProduct z u_raw / R_target) • z
  let scale : ℝ := 1 / Real.sqrt (1 + β ^ 2 * (normSq u_perp / R_target))
  scale • (z + β • u_perp)

/-- **Unconditional Multi-Step `PI-JEPA` Rollout Manifold Stability**: -/
theorem pi_jepa_spherical_rollout_exact_manifold_stability {d : ℕ}
    (R_target : ℝ) (hR : 0 < R_target)
    (z₀ u_raw : Fin d → ℝ) (hz₀ : normSq z₀ = R_target)
    (steps : List ((Fin d → ℝ) × ℝ)) :
    (piJepaAutoStep R_target z₀ u_raw 0 = z₀) ∧
    (normSq (steps.foldl (fun z s => piJepaAutoStep R_target z s.1 s.2) z₀) = R_target) := by
  have hR_ne : R_target ≠ 0 := ne_of_gt hR
  have hzero : ∀ z : Fin d → ℝ, piJepaAutoStep R_target z u_raw 0 = z := fun z => by
    unfold piJepaAutoStep; simp [Real.sqrt_one]
  have hstep : ∀ (z u : Fin d → ℝ) (β : ℝ),
      normSq z = R_target → normSq (piJepaAutoStep R_target z u β) = R_target := by
    intro z u β hz
    unfold piJepaAutoStep; dsimp only
    set c := dotProduct z u / R_target
    set u_perp : Fin d → ℝ := u - c • z
    have hzz : dotProduct z z = R_target := by rw [← normSq_eq_dotProduct, hz]
    have horth : dotProduct z u_perp = 0 := by
      change dotProduct z (u - c • z) = 0
      rw [dotProduct_sub, dotProduct_smul, smul_eq_mul, hzz]
      dsimp [c]; rw [div_mul_cancel₀ _ hR_ne, sub_self]
    have hsum_orth : normSq (z + β • u_perp) = R_target + β ^ 2 * normSq u_perp := by
      have h1 := normSq_smul_add_orth z u_perp 1 β horth
      rw [one_pow, one_mul, one_smul, hz] at h1; exact h1
    set rad := 1 + β ^ 2 * (normSq u_perp / R_target)
    have hrad_pos : 0 < rad := by
      dsimp [rad]
      linarith [mul_nonneg (sq_nonneg β) (div_nonneg (normSq_nonneg u_perp) (le_of_lt hR))]
    have hsmul_sq :
        normSq ((1 / Real.sqrt rad) • (z + β • u_perp)) =
          (1 / Real.sqrt rad) ^ 2 * normSq (z + β • u_perp) := by
      unfold normSq; simp only [Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
      refine Finset.sum_congr rfl fun _ _ => by ring
    rw [hsmul_sq, hsum_orth, div_pow, one_pow, Real.sq_sqrt (le_of_lt hrad_pos)]
    dsimp [rad]
    have hnum_ne : R_target + β ^ 2 * normSq u_perp ≠ 0 := by
      linarith [mul_nonneg (sq_nonneg β) (normSq_nonneg u_perp)]
    field_simp [hR_ne, hnum_ne]
  refine ⟨hzero z₀, ?_⟩
  induction steps generalizing z₀ with
  | nil => simpa using hz₀
  | cons hd tl ih =>
      simp only [List.foldl_cons]
      exact ih (piJepaAutoStep R_target z₀ hd.1 hd.2) (hstep z₀ hd.1 hd.2 hz₀)

/-- **Gnomonic `PI-JEPA` Hemisphere Barrier vs. Exact Spherical Exponential Map**: -/
theorem gnomonic_pijepa_hemisphere_barrier_vs_exact_spherical_exponential_map {d : ℕ}
    (R_target β θ : ℝ) (hR : 0 < R_target)
    (z u_raw v_orth : Fin d → ℝ)
    (hz : normSq z = R_target) (hv_norm : normSq v_orth = R_target)
    (hv_orth : dotProduct z v_orth = 0) :
    let expSphere : ℝ → (Fin d → ℝ) := fun φ => Real.cos φ • z + Real.sin φ • v_orth
    (0 < dotProduct z (piJepaAutoStep R_target z u_raw β)) ∧
    (normSq (expSphere θ) = R_target) ∧
    (dotProduct z (expSphere θ) = R_target * Real.cos θ) ∧
    (expSphere Real.pi = -z) := by
  dsimp only
  have hR_ne : R_target ≠ 0 := ne_of_gt hR
  have hzz : dotProduct z z = R_target := by rw [← normSq_eq_dotProduct, hz]
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold piJepaAutoStep; dsimp only
    set u_perp : Fin d → ℝ := u_raw - (dotProduct z u_raw / R_target) • z
    have horth : dotProduct z u_perp = 0 := by
      change dotProduct z (u_raw - (dotProduct z u_raw / R_target) • z) = 0
      rw [dotProduct_sub, dotProduct_smul, smul_eq_mul, hzz, div_mul_cancel₀ _ hR_ne, sub_self]
    have hrad_pos : 0 < 1 + β ^ 2 * (normSq u_perp / R_target) := by
      linarith [mul_nonneg (sq_nonneg β) (div_nonneg (normSq_nonneg u_perp) (le_of_lt hR))]
    rw [dotProduct_smul, dotProduct_add, dotProduct_smul, horth]
    simp only [smul_eq_mul, mul_zero, add_zero, hzz]
    exact mul_pos (one_div_pos.mpr (Real.sqrt_pos.mpr hrad_pos)) hR
  · rw [normSq_smul_add_orth z v_orth (Real.cos θ) (Real.sin θ) hv_orth, hz, hv_norm]
    nlinarith [Real.cos_sq_add_sin_sq θ]
  · rw [dotProduct_add, dotProduct_smul, dotProduct_smul, hzz, hv_orth]
    simp [smul_eq_mul, mul_comm]
  · ext j; simp [Real.cos_pi, Real.sin_pi]

/-- **Full `O(d³)` Skew-Symmetric Cayley `O(d)` Multi-Object Isometry**: -/
theorem cayley_so_d_lie_operator_multi_object_isometry {d : ℕ}
    (A : Matrix (Fin d) (Fin d) ℝ) (hskew : Aᵀ = -A)
    (hdet : IsUnit (1 + A).det) (z₁ z₂ : Fin d → ℝ) :
    let U := (1 - A) * (1 + A)⁻¹
    (Uᵀ * U = 1) ∧
    (dotProduct (U *ᵥ z₁) (U *ᵥ z₂) = dotProduct z₁ z₂) := by
  dsimp only
  set B : Matrix (Fin d) (Fin d) ℝ := (1 + A)⁻¹
  have hMB : (1 + A) * B = 1 := Matrix.mul_nonsing_inv (1 + A) hdet
  have hBM : B * (1 + A) = 1 := Matrix.nonsing_inv_mul (1 + A) hdet
  have h1pA_tr : (1 + A)ᵀ = 1 - A := by
    rw [Matrix.transpose_add, Matrix.transpose_one, hskew, sub_eq_add_neg]
  have h1mA_tr : (1 - A)ᵀ = 1 + A := by
    rw [Matrix.transpose_sub, Matrix.transpose_one, hskew, sub_neg_eq_add]
  have hBt_mul : Bᵀ * (1 - A) = 1 := by
    simpa [Matrix.transpose_mul, h1pA_tr] using congr_arg Matrix.transpose hMB
  have hcomm_A : (1 + A) * (1 - A) = (1 - A) * (1 + A) := by
    simp only [Matrix.add_mul, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_add,
      Matrix.one_mul, Matrix.mul_one]
    ext i j; simp; ring
  have hcomm_B : (1 - A) * B = B * (1 - A) := by
    calc
      (1 - A) * B = (B * (1 + A)) * ((1 - A) * B) := by rw [hBM, Matrix.one_mul]
      _ = B * ((1 + A) * (1 - A)) * B := by simp [Matrix.mul_assoc]
      _ = B * ((1 - A) * (1 + A)) * B := by rw [hcomm_A]
      _ = (B * (1 - A)) * ((1 + A) * B) := by simp [Matrix.mul_assoc]
      _ = B * (1 - A) := by rw [hMB, Matrix.mul_one]
  have hUtU : ((1 - A) * B)ᵀ * ((1 - A) * B) = 1 := by
    rw [Matrix.transpose_mul, h1mA_tr, hcomm_B]
    calc
      (Bᵀ * (1 + A)) * (B * (1 - A)) = Bᵀ * ((1 + A) * B) * (1 - A) := by simp [Matrix.mul_assoc]
      _ = Bᵀ * (1 - A) := by rw [hMB, Matrix.mul_one]
      _ = 1 := hBt_mul
  exact ⟨hUtU, by rw [Matrix.dotProduct_mulVec, ← Matrix.vecMul_transpose, Matrix.vecMul_vecMul, hUtU, Matrix.vecMul_one]⟩

/-- **`PI-JEPA` Action Generator DoF (`d` vs. `d(d-1)/2`) Sample-Complexity Crossover (`N_crit`)**:
For dimension `d ≥ 4`, `1`-Householder generator parameter count `D_low = d` is strictly smaller
than full `𝔰𝔬(d)` skew-symmetric DoF `D_high = d * (d - 1) / 2`; against approximation bias
`bias_low > 0` (`sigma_sq > 0`), the closed-form sample threshold
`N_crit = sigma_sq * (D_high - D_low) / bias_low > 0` uniquely determines when low-DoF generators
win (`0 < N < N_crit ↔ R_low N < R_high N`) vs. when full `𝔰𝔬(d)` generators win
(`N_crit < N ↔ R_high N < R_low N`). -/
theorem pijepa_generator_dof_sample_complexity_crossover
    (d : ℕ) (hd : 4 ≤ d) (sigma_sq bias_low N : ℝ)
    (hsig : 0 < sigma_sq) (hbias : 0 < bias_low) (hN : 0 < N) :
    let D_low : ℝ := (d : ℝ)
    let D_high : ℝ := (d : ℝ) * ((d : ℝ) - 1) / 2
    let R_low : ℝ → ℝ := fun m => bias_low + sigma_sq * D_low / m
    let R_high : ℝ → ℝ := fun m => sigma_sq * D_high / m
    let N_crit : ℝ := sigma_sq * (D_high - D_low) / bias_low
    (D_low < D_high ∧ 0 < N_crit ∧ R_low N_crit = R_high N_crit) ∧
    (R_low N < R_high N ↔ N < N_crit) ∧
    (R_high N < R_low N ↔ N_crit < N) := by
  dsimp only
  have hd_r : (4 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  have hD_lt : (d : ℝ) < (d : ℝ) * ((d : ℝ) - 1) / 2 := by nlinarith
  set D_low : ℝ := (d : ℝ)
  set D_high : ℝ := (d : ℝ) * ((d : ℝ) - 1) / 2
  have hD_diff : 0 < D_high - D_low := by linarith
  set N_crit : ℝ := sigma_sq * (D_high - D_low) / bias_low
  have hcrit_pos : 0 < N_crit := div_pos (mul_pos hsig hD_diff) hbias
  have hcrit_ne : N_crit ≠ 0 := ne_of_gt hcrit_pos
  have hbias_ne : bias_low ≠ 0 := ne_of_gt hbias
  have hN_ne : N ≠ 0 := ne_of_gt hN
  have hgap : ∀ m : ℝ, m ≠ 0 →
      sigma_sq * D_high / m - (bias_low + sigma_sq * D_low / m) =
        (bias_low / m) * (N_crit - m) := by
    intro m hm; dsimp [N_crit]; field_simp [hm, hbias_ne]; ring
  have hfac_pos : 0 < bias_low / N := div_pos hbias hN
  refine ⟨⟨hD_lt, hcrit_pos, ?_⟩, ?_, ?_⟩
  · have h0 := hgap N_crit hcrit_ne
    rw [sub_self, mul_zero] at h0; linarith
  · constructor
    · intro hlt
      have hpos : 0 < (bias_low / N) * (N_crit - N) := by linarith [hgap N hN_ne]
      linarith [(mul_pos_iff_of_pos_left hfac_pos).mp hpos]
    · intro hlt
      have hpos : 0 < (bias_low / N) * (N_crit - N) := mul_pos hfac_pos (by linarith)
      linarith [hgap N hN_ne]
  · constructor
    · intro hgt
      have hneg : (bias_low / N) * (N_crit - N) < 0 := by linarith [hgap N hN_ne]
      by_contra hle; push Not at hle
      linarith [mul_nonneg (le_of_lt hfac_pos) (by linarith : 0 ≤ N_crit - N)]
    · intro hgt
      have hneg : (bias_low / N) * (N_crit - N) < 0 := mul_neg_of_pos_of_neg hfac_pos (by linarith)
      linarith [hgap N hN_ne]

/-- **Cancellation-Free Incremental Double-Householder Reflection Identity**: -/
theorem householder_double_reflection_cancellation_free_incremental_identity {d : ℕ}
    (v₁ v₂ z : Fin d → ℝ)
    (hv₁ : dotProduct v₁ v₁ = 1) (hv₂ : dotProduct v₂ v₂ = 1) :
    let dv : Fin d → ℝ := v₂ - v₁
    let dvSq : ℝ := dotProduct dv dv
    let z_inc : Fin d → ℝ :=
      z + (2 * dotProduct z v₁) • (dv - dvSq • v₂) - (2 * dotProduct z dv) • v₂
    (dvSq = 2 - 2 * dotProduct v₁ v₂) ∧
    (householderReflect v₂ (householderReflect v₁ z) = z_inc) ∧
    (v₂ = v₁ → z_inc = z) ∧
    (normSq (householderReflect v₂ (householderReflect v₁ z)) = normSq z) := by
  dsimp only
  have hdv_sq : dotProduct (v₂ - v₁) (v₂ - v₁) = 2 - 2 * dotProduct v₁ v₂ := by
    rw [dotProduct_sub, sub_dotProduct, sub_dotProduct, hv₂, hv₁, dotProduct_comm v₂ v₁]; ring
  have hisom : ∀ (u x : Fin d → ℝ), dotProduct u u = 1 → normSq (householderReflect u x) = normSq x := by
    intro u x hu
    rw [normSq_eq_dotProduct, normSq_eq_dotProduct]
    unfold householderReflect
    rw [dotProduct_sub, sub_dotProduct, sub_dotProduct, dotProduct_smul, smul_dotProduct,
      smul_dotProduct, dotProduct_smul, hu, dotProduct_comm u x]
    simp only [smul_eq_mul]; ring
  have heq :
      householderReflect v₂ (householderReflect v₁ z) =
        z + (2 * dotProduct z v₁) •
            ((v₂ - v₁) - dotProduct (v₂ - v₁) (v₂ - v₁) • v₂) -
          (2 * dotProduct z (v₂ - v₁)) • v₂ := by
    rw [hdv_sq]; unfold householderReflect
    have hzv₂ : dotProduct z (v₂ - v₁) = dotProduct z v₂ - dotProduct z v₁ := dotProduct_sub z v₂ v₁
    have hz1v₂ :
        dotProduct (z - (2 * dotProduct z v₁) • v₁) v₂ =
          dotProduct z v₂ - 2 * dotProduct z v₁ * dotProduct v₁ v₂ := by
      rw [sub_dotProduct, smul_dotProduct, smul_eq_mul]
    rw [hz1v₂, hzv₂]
    ext j; simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
  refine ⟨hdv_sq, heq, ?_, by rw [hisom v₂ _ hv₂, hisom v₁ _ hv₁]⟩
  rintro rfl; simp [sub_self]

/-- **Clamped `eps` Normalization Norm Shrinkage vs. Unconditional Skew Cayley Isometry**: -/
theorem eps_clamped_normalize_norm_shrinkage_vs_cayley_skew_unconditional_isometry {d : ℕ}
    (v z w : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ)
    (hv_lt1 : dotProduct v v < 1) (hzv : dotProduct z v ≠ 0)
    (hSkew : Aᵀ = -A) (hSolve : (1 + A) *ᵥ w = z) :
    let z_cayley : Fin d → ℝ := (2 : ℝ) • w - z
    (normSq (householderReflect v z) =
        normSq z - 4 * (1 - dotProduct v v) * (dotProduct z v) ^ 2 ∧
      normSq (householderReflect v z) < normSq z) ∧
    (normSq z_cayley = normSq z) := by
  dsimp only
  have href :
      normSq (householderReflect v z) =
        normSq z - 4 * (1 - dotProduct v v) * (dotProduct z v) ^ 2 := by
    rw [normSq_eq_dotProduct, normSq_eq_dotProduct]
    unfold householderReflect
    rw [dotProduct_sub, sub_dotProduct, sub_dotProduct, dotProduct_smul, smul_dotProduct,
      smul_dotProduct, dotProduct_smul, dotProduct_comm v z]
    simp only [smul_eq_mul]; ring
  have hlt : normSq (householderReflect v z) < normSq z := by
    rw [href]
    nlinarith [mul_pos (by linarith : 0 < 1 - dotProduct v v) (sq_pos_of_ne_zero hzv)]
  have hwAw : dotProduct w (A *ᵥ w) = 0 := skew_symmetric_quad_form_zero A hSkew w
  have hcay : normSq ((2 : ℝ) • w - z) = normSq z := by
    rw [normSq_eq_dotProduct, normSq_eq_dotProduct, ← hSolve]
    rw [show (1 + A) *ᵥ w = w + A *ᵥ w by rw [Matrix.add_mulVec, Matrix.one_mulVec]]
    rw [show (2 : ℝ) • w - (w + A *ᵥ w) = w - A *ᵥ w by
      ext j; simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring]
    rw [dotProduct_sub, sub_dotProduct, sub_dotProduct,
      dotProduct_add, add_dotProduct, add_dotProduct,
      dotProduct_comm (A *ᵥ w) w, hwAw]
    ring
  exact ⟨⟨href, hlt⟩, hcay⟩

/-- **Spatially Indexed Section `PI-JEPA` vs. Pooled-Constant Collapse**: -/
theorem spatially_indexed_section_jepa_expressivity_vs_pooled_constant_collapse {N d : ℕ}
    (y_pool y₀ y₁ : ℝ) (hy : y₀ ≠ y₁)
    (z : Fin N → Fin d → ℝ) (ΔΩ : Fin N → ℝ)
    (R : Fin N → Matrix (Fin d) (Fin d) ℝ)
    (hOrth : ∀ i : Fin N, (R i)ᵀ * R i = 1) :
    ((y₀ - y₁) ^ 2 / 2 ≤ (y_pool - y₀) ^ 2 + (y_pool - y₁) ^ 2 ∧
      0 < (y_pool - y₀) ^ 2 + (y_pool - y₁) ^ 2) ∧
    ((∀ i : Fin N, normSq ((R i) *ᵥ z i) = normSq (z i)) ∧
      (∑ i : Fin N, ΔΩ i * normSq ((R i) *ᵥ z i)) = ∑ i : Fin N, ΔΩ i * normSq (z i)) := by
  have hident :
      (y_pool - y₀) ^ 2 + (y_pool - y₁) ^ 2 =
        (y₀ - y₁) ^ 2 / 2 + 2 * (y_pool - (y₀ + y₁) / 2) ^ 2 := by ring
  have hpos_gap : 0 < (y₀ - y₁) ^ 2 / 2 := by
    linarith [sq_pos_of_ne_zero (sub_ne_zero.mpr hy)]
  have hsq_pen : 0 ≤ 2 * (y_pool - (y₀ + y₁) / 2) ^ 2 := by positivity
  have hnorm_i : ∀ i : Fin N, normSq ((R i) *ᵥ z i) = normSq (z i) :=
    fun i => normSq_orthogonal_invariant (R i) (hOrth i) (z i)
  refine ⟨⟨by linarith, by linarith⟩, ⟨hnorm_i, Finset.sum_congr rfl fun i _ => by rw [hnorm_i i]⟩⟩

/-! ## 3. Quotient Planning Speedup, Conditional Fiber Flow, & Pearl Causal Caveat -/

/-- **Quotient-Rollout vs. Pixel-Diffusion Planning Speedup**: -/
theorem world_model_quotient_rollout_vs_pixel_diffusion_speedup
    (M K S_diff N_patch N_lat : ℝ)
    (hK : 0 < K) (hlat : M * N_lat < (M - 1) * S_diff * N_patch) :
    let C_pixel := M * K * S_diff * N_patch
    let C_quot := M * K * N_lat + K * S_diff * N_patch
    C_pixel - C_quot = K * ((M - 1) * S_diff * N_patch - M * N_lat) ∧ C_quot < C_pixel := by
  dsimp only
  have hdiff :
      M * K * S_diff * N_patch - (M * K * N_lat + K * S_diff * N_patch) =
        K * ((M - 1) * S_diff * N_patch - M * N_lat) := by ring
  exact ⟨hdiff, by linarith [mul_pos hK (by linarith : 0 < (M - 1) * S_diff * N_patch - M * N_lat)]⟩

/-- **Deterministic MSE Decoder Blur vs. Conditional Fiber Flow on `ℝ^d`**:
For symmetric multimodal fiber outcomes `±x₀ ∈ ℝ^d` (`x₀ ≠ 0`), any deterministic predictor `x`
minimizes MSE uniquely at the off-manifold centroid `x = 0` (`0 ≠ ±x₀`, incurring irreducible blur
`normSq x₀ > 0`), whereas a latent-conditioned generator `ξ • x₀` (`ξ ∈ {±1}`) preserves sphere radius
`normSq (ξ • x₀) = normSq x₀` and hits the exact fiber modes `{x₀, -x₀}`. -/
theorem world_model_fiber_bundle_deterministic_blur_vs_conditional_flow {d : ℕ}
    (x₀ x : Fin d → ℝ) (hx₀ : x₀ ≠ 0) :
    let mse := (normSq (x - x₀) + normSq (x - (-x₀))) / 2
    (mse = normSq x + normSq x₀ ∧ normSq x₀ ≤ mse ∧ (mse = normSq x₀ ↔ x = 0)) ∧
    ((0 : Fin d → ℝ) ≠ x₀ ∧ (0 : Fin d → ℝ) ≠ -x₀) ∧
    (∀ ξ : ℝ, (ξ = 1 ∨ ξ = -1) →
      normSq (ξ • x₀) = normSq x₀ ∧ (ξ • x₀ = x₀ ∨ ξ • x₀ = -x₀)) := by
  dsimp only
  have hid : (normSq (x - x₀) + normSq (x - -x₀)) / 2 = normSq x + normSq x₀ := by
    unfold normSq
    rw [← Finset.sum_add_distrib, Finset.sum_div, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => by simp only [Pi.sub_apply, Pi.neg_apply]; ring
  refine ⟨⟨hid, by rw [hid]; linarith [normSq_nonneg x], ?_⟩,
    ⟨hx₀.symm, fun h0 => hx₀ (neg_eq_zero.mp h0.symm)⟩, ?_⟩
  · rw [hid]
    constructor
    · intro heq; exact (normSq_eq_zero_iff x).mp (by linarith)
    · rintro rfl; rw [(normSq_eq_zero_iff 0).mpr rfl]; ring
  · intro ξ hξ
    rcases hξ with rfl | rfl
    · simp
    · refine ⟨?_, Or.inr (by ext i; simp)⟩
      unfold normSq; refine Finset.sum_congr rfl fun i _ => by simp

/-- Structural Causal Model (`SCM`) over a uniform binary latent confounder `U ∈ {false, true}`:
`A = fA(U)` and `Y = fY(U, A)`, where `do(A := a_do)` replaces `fA(U)` by `a_do` inside `fY`. -/
structure BinarySCM where
  fA : Bool → Bool
  fY : Bool → Bool → Bool

/-- Observational joint probability `P_M(A = a, Y = y)` under `U ~ Uniform({false, true})`. -/
def BinarySCM.obsProb (M : BinarySCM) (a y : Bool) : ℝ :=
  (1 / 2 : ℝ) * (if (M.fA true == a) && (M.fY true (M.fA true) == y) then 1 else 0) +
  (1 / 2 : ℝ) * (if (M.fA false == a) && (M.fY false (M.fA false) == y) then 1 else 0)

/-- Interventional outcome probability `P_M(Y = true | do(A := a_do))` via graph mutilation. -/
def BinarySCM.doProbYTrue (M : BinarySCM) (a_do : Bool) : ℝ :=
  (1 / 2 : ℝ) * (if M.fY true a_do == true then 1 else 0) +
  (1 / 2 : ℝ) * (if M.fY false a_do == true then 1 else 0)

/-- **Pearl Observational Non-Identifiability Caveat for World Models**:
Two structural causal models (`M_causal : Y = A` vs. `M_confounded : Y = U`) induce **100%
identical** observational joint distributions `P(A = a, Y = y)` across all `(a, y) ∈ Bool × Bool`,
yet diverge maximally (`1 ≠ 0`) in average causal effect under `do(A := a)` mutilation. -/
theorem pearl_observational_world_model_non_identifiability_theorem :
    let M_causal : BinarySCM := ⟨id, fun _u a => a⟩
    let M_confounded : BinarySCM := ⟨id, fun u _a => u⟩
    (∀ a y : Bool, M_causal.obsProb a y = M_confounded.obsProb a y) ∧
    (M_causal.doProbYTrue true - M_causal.doProbYTrue false = 1) ∧
    (M_confounded.doProbYTrue true - M_confounded.doProbYTrue false = 0) ∧
    (M_causal.doProbYTrue true - M_causal.doProbYTrue false ≠
      M_confounded.doProbYTrue true - M_confounded.doProbYTrue false) := by
  dsimp only [BinarySCM.obsProb, BinarySCM.doProbYTrue]
  refine ⟨?_, by norm_num, by norm_num, by norm_num⟩
  intro a y; cases a <;> cases y <;> norm_num

/-- Dimension-averaged Liouville volume barrier
`𝒱_Liouville(v) = (1 / (2 d)) * ((∑ j, v j) - d - ∑ j, log (v j))`
matching `(1 / d) KL(𝒩(0, diag(v)) ‖ 𝒩(0, I_d))` (`Ch. 12`, Eq. `12.1` & `liouville_volume_guard`). -/
def liouvilleGuardNormed (d : ℕ) (v : Fin d → ℝ) : ℝ :=
  (1 / (2 * (d : ℝ))) * ((∑ j : Fin d, v j) - (d : ℝ) - ∑ j : Fin d, Real.log (v j))

/-- **Dimension-Averaged Liouville Volume Barrier Positivity, Unique Isotropy Minimum, & `0⁺` Divergence**:
For any positive fiber dimension `d > 0`:
1. On positive spectra `v j > 0`, `liouvilleGuardNormed d v` equals the dimension-averaged mode sum
   `(1 / (2 d)) ∑ j, (v j - 1 - log (v j))`, is globally nonnegative, vanishes if and only if
   `v = fun _ => 1`, and is strictly positive off unit isotropy;
2. As any single eigenvalue `v' j₀ → 0⁺`, `liouvilleGuardNormed d v'` diverges above every real
   threshold `M : ℝ` regardless of the remaining positive eigenvalues. -/
theorem liouvilleGuardNormed_pos_and_unique_min {d : ℕ} (hd : 0 < d) :
    (∀ v : Fin d → ℝ, (∀ j : Fin d, 0 < v j) →
      liouvilleGuardNormed d v = (1 / (2 * (d : ℝ))) * ∑ j : Fin d, (v j - 1 - Real.log (v j)) ∧
      0 ≤ liouvilleGuardNormed d v ∧
      (liouvilleGuardNormed d v = 0 ↔ v = fun _ => 1) ∧
      (v ≠ (fun _ => 1) → 0 < liouvilleGuardNormed d v)) ∧
    (∀ (j₀ : Fin d) (M : ℝ), ∃ δ : ℝ, 0 < δ ∧
      ∀ v' : Fin d → ℝ, (∀ j : Fin d, 0 < v' j) → v' j₀ < δ →
        M < liouvilleGuardNormed d v') := by
  have hd_real : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have hpref_pos : (0 : ℝ) < 1 / (2 * (d : ℝ)) := div_pos zero_lt_one (by linarith)
  have hdecomp : ∀ v : Fin d → ℝ,
      liouvilleGuardNormed d v = (1 / (2 * (d : ℝ))) * ∑ j : Fin d, (v j - 1 - Real.log (v j)) := by
    intro v
    unfold liouvilleGuardNormed
    congr 1
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, mul_one]
  have hmode_nn : ∀ x : ℝ, 0 < x → 0 ≤ x - 1 - Real.log x := by
    intro x hx; linarith [Real.log_le_sub_one_of_pos hx]
  refine ⟨?_, ?_⟩
  · intro v hv
    have hnn : 0 ≤ liouvilleGuardNormed d v := by
      rw [hdecomp v]
      exact mul_nonneg (le_of_lt hpref_pos) (Finset.sum_nonneg fun j _ => hmode_nn (v j) (hv j))
    have hzero_iff : liouvilleGuardNormed d v = 0 ↔ v = fun _ => 1 := by
      rw [hdecomp v, mul_eq_zero, or_iff_right (ne_of_gt hpref_pos),
        Finset.sum_eq_zero_iff_of_nonneg (fun j _ => hmode_nn (v j) (hv j))]
      constructor
      · intro hall; ext j
        have hj0 := hall j (Finset.mem_univ j)
        by_contra hne
        linarith [Real.log_lt_sub_one_of_pos (hv j) hne]
      · rintro rfl j _; simp
    exact ⟨hdecomp v, hnn, hzero_iff, fun hne =>
      lt_of_le_of_ne hnn (Ne.symm (hzero_iff.not.mpr hne))⟩
  · intro j₀ M
    let B : ℝ := max M 0 + 1
    have hB_pos : 0 < B := by dsimp [B]; positivity
    let δ : ℝ := Real.exp (-(2 * (d : ℝ) * B + 1))
    refine ⟨δ, Real.exp_pos _, fun v' hv' hv_lt => ?_⟩
    rw [hdecomp v']
    have hsingle :
        v' j₀ - 1 - Real.log (v' j₀) ≤ ∑ j : Fin d, (v' j - 1 - Real.log (v' j)) :=
      Finset.single_le_sum (fun j _ => hmode_nn (v' j) (hv' j)) (Finset.mem_univ j₀)
    have hlog_lt : Real.log (v' j₀) < -(2 * (d : ℝ) * B + 1) := by
      have h := Real.log_lt_log (hv' j₀) hv_lt
      rwa [Real.log_exp] at h
    have hterm_gt : 2 * (d : ℝ) * B < v' j₀ - 1 - Real.log (v' j₀) := by
      linarith [hv' j₀]
    have hsum_gt : 2 * (d : ℝ) * B < ∑ j : Fin d, (v' j - 1 - Real.log (v' j)) :=
      lt_of_lt_of_le hterm_gt hsingle
    have hmul_gt : B < (1 / (2 * (d : ℝ))) * ∑ j : Fin d, (v' j - 1 - Real.log (v' j)) := by
      have hm := mul_lt_mul_of_pos_left hsum_gt hpref_pos
      have h2d_ne : 2 * (d : ℝ) ≠ 0 := ne_of_gt (by linarith)
      have hlhs : (1 / (2 * (d : ℝ))) * (2 * (d : ℝ) * B) = B := by field_simp [h2d_ne]
      rwa [hlhs] at hm
    have hM_lt_B : M < B := by dsimp [B]; linarith [le_max_left M 0]
    exact lt_trans hM_lt_B hmul_gt

end

end Conserver
