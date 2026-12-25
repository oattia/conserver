import Conserver.Core.NeuralPrimitives
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic

/-!
# Polar Retractions, Dyadic Halley Quintics, & Lie Continuums

**Monograph Alignment**: Chapter 13 (*Fast Matrix Shortcuts, Exact Solvers, and the Compute Transistor*,
`ch13_shortcuts_vs_exact.tex`, §13.1–§13.2, §13.4)
**Python Counterpart**: `conserver/orthogonal_retraction.py` (`dyadic_polar_retract_2d`,
`dyadic_polar_retract_3d`, `complex_polar_retract_3d`) &
`conserver/distributed_and_robustness.py` (`ContinuumPIJEPA`)

## Pedagogical Overview
How do we bridge `O(d³)` exact canonical polar/Lie operators (`SVD`, `Cayley`) and pure TensorCore
systems speed without sacrificing mathematical guarantees?
1. **Amortized Weight-Space vs. Per-Token Roofline**:
   When global token batch `B_tok > d`, an `O(d³ / H)` weight-space polar retraction is strictly
   cheaper than one `B_tok d²` linear GEMM, whereas per-token `O(B_tok d³)` transitions motivate
   rank-indexed `O(K d)` Householder and `O(r² d + r³)` Woodbury continuums.
2. **Exact Polar SVD vs. Iterated Newton–Schulz & Dyadic Padé–Halley Quintic**:
   Unscaled Newton–Schulz converges to `+1` only for `σ ∈ (0, √3)` (flipping sign toward `-1` on
   `(√3, √5)` and diverging for `σ > √5`), and `Muon`'s `(3.4445, -4.7750, 2.0315)` quintic
   shrinks unit ports (`q(1) = 0.701 ≠ 1`). Normalizing via an underflow-free dyadic Schatten power
   telescope and iterating the **Dyadic Padé–Halley Quintic `(15/8, -10/8, 3/8)`** preserves
   `p(1) = 1` identically in IEEE-754 floats, achieves cubic `O((1 - σ)³)` local convergence, and
   contracts two-sidedly across the super-unit `BF16` rounding window `(1, √(7/3))`.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Amortized Roofline, Exact Polar SVD, & Matrix Newton–Schulz -/

/-- **Weight-Space Amortization vs. Per-Token `O(d³)` Roofline Separation**: -/
theorem weight_space_cubic_amortization_dominance
    (B_tok d H : ℝ) (hd : 1 < d) (hB : d < B_tok) (hH : 1 ≤ H) :
    d ^ 3 / H ≤ d ^ 3 ∧ d ^ 3 < B_tok * d ^ 2 ∧ B_tok * d ^ 2 < B_tok * d ^ 3 := by
  have hd_pos : 0 < d := lt_trans zero_lt_one hd
  have hd2_pos : 0 < d ^ 2 := pow_pos hd_pos 2
  have hd3_pos : 0 < d ^ 3 := pow_pos hd_pos 3
  have hB_pos : 0 < B_tok := lt_trans hd_pos hB
  refine ⟨div_le_self (le_of_lt hd3_pos) hH, ?_, ?_⟩
  · nlinarith [mul_lt_mul_of_pos_right hB hd2_pos]
  · exact mul_lt_mul_of_pos_left (by nlinarith : d ^ 2 < d ^ 3) hB_pos

/-- **Full-Matrix Non-Commutative `Newton–Schulz` Defect & Finite-Basin Divergence**: -/
theorem matrix_newton_schulz_exact_noncommutative_defect_and_divergence {d : ℕ}
    (X : Matrix (Fin d) (Fin d) ℝ) :
    let E : Matrix (Fin d) (Fin d) ℝ := 1 - Xᵀ * X
    let N : Matrix (Fin d) (Fin d) ℝ := (1 / 2 : ℝ) • (X * ((3 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ) - Xᵀ * X))
    let ns_scalar : ℝ → ℝ := fun σ => σ * (3 - σ ^ 2) / 2
    (Nᵀ * N - 1 = -(3 / 4 : ℝ) • (E ^ 2) - (1 / 4 : ℝ) • (E ^ 3)) ∧
    (ns_scalar 2 = -1 ∧ |ns_scalar 3| = 9 ∧ 3 < |ns_scalar 3|) := by
  dsimp only
  set E : Matrix (Fin d) (Fin d) ℝ := 1 - Xᵀ * X
  have hXtX : Xᵀ * X = 1 - E := by dsimp [E]; abel
  have h3 : (3 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ) - Xᵀ * X = (2 : ℝ) • 1 + E := by
    rw [hXtX]; ext i j; simp [Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply]; ring
  have hE_symm : Eᵀ = E := by
    dsimp [E]; simp [Matrix.transpose_sub, Matrix.transpose_mul, Matrix.transpose_transpose]
  have h2E_symm : ((2 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ) + E)ᵀ = (2 : ℝ) • 1 + E := by
    simp [Matrix.transpose_add, Matrix.transpose_smul, hE_symm]
  have hNtN :
      ((1 / 2 : ℝ) • (X * ((3 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ) - Xᵀ * X)))ᵀ *
        ((1 / 2 : ℝ) • (X * ((3 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ) - Xᵀ * X))) =
      (1 / 4 : ℝ) • (((2 : ℝ) • 1 + E) * (1 - E) * ((2 : ℝ) • 1 + E)) := by
    rw [h3]
    calc
      ((1 / 2 : ℝ) • (X * ((2 : ℝ) • 1 + E)))ᵀ * ((1 / 2 : ℝ) • (X * ((2 : ℝ) • 1 + E)))
          = ((1 / 2 : ℝ) * (1 / 2 : ℝ)) •
              ((((2 : ℝ) • 1 + E)ᵀ * (Xᵀ * X)) * ((2 : ℝ) • 1 + E)) := by
            simp [Matrix.transpose_smul, Matrix.transpose_mul, smul_smul, Matrix.mul_assoc]
      _ = (1 / 4 : ℝ) • (((2 : ℝ) • 1 + E) * (1 - E) * ((2 : ℝ) • 1 + E)) := by
            rw [show (1 / 2 : ℝ) * (1 / 2 : ℝ) = 1 / 4 by norm_num, h2E_symm, hXtX]
  have hpoly :
      ((2 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ) + E) * (1 - E) * ((2 : ℝ) • 1 + E) =
        (4 : ℝ) • 1 - (3 : ℝ) • (E ^ 2) - E ^ 3 := by
    have hexp1 :
        ((2 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ) + E) * (1 - E) =
          (2 : ℝ) • 1 - E - E * E := by
      simp only [Matrix.add_mul, Matrix.mul_sub, Matrix.smul_mul, Matrix.one_mul, Matrix.mul_one]
      ext i j; simp; ring
    rw [hexp1]
    simp only [Matrix.sub_mul, Matrix.mul_add, Matrix.mul_smul, Matrix.smul_mul,
      Matrix.one_mul, Matrix.mul_one, pow_two, pow_three, Matrix.mul_assoc]
    ext i j; simp; ring
  refine ⟨?_, by norm_num, by norm_num, by norm_num⟩
  rw [hNtN, hpoly]
  ext i j; simp [Matrix.sub_apply, Matrix.smul_apply]; ring

/-- **Exact `O(d³)` Polar Factor (`SVD`) Global Eckart–Young–Procrustes Optimality**: -/
theorem exact_polar_svd_global_procrustes_optimality {d : ℕ}
    (U V R : Matrix (Fin d) (Fin d) ℝ) (σ : Fin d → ℝ)
    (hUtU : Uᵀ * U = 1) (hUUt : U * Uᵀ = 1)
    (hVtV : Vᵀ * V = 1) (hVVt : V * Vᵀ = 1)
    (hRtR : Rᵀ * R = 1) (hσ : ∀ i : Fin d, 0 ≤ σ i) :
    let X := U * Matrix.diagonal σ * Vᵀ
    let Q_polar := U * Vᵀ
    (Q_polarᵀ * Q_polar = 1) ∧
    (Matrix.trace (Xᵀ * Q_polar) = ∑ i : Fin d, σ i) ∧
    (Matrix.trace (Xᵀ * R) ≤ Matrix.trace (Xᵀ * Q_polar)) := by
  dsimp only
  have hQ_orth : (U * Vᵀ)ᵀ * (U * Vᵀ) = 1 := by
    calc
      (U * Vᵀ)ᵀ * (U * Vᵀ) = V * (Uᵀ * U) * Vᵀ := by
        simp [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
      _ = V * Vᵀ := by rw [hUtU, Matrix.mul_one]
      _ = 1 := hVVt
  have hXt : (U * Matrix.diagonal σ * Vᵀ)ᵀ = V * Matrix.diagonal σ * Uᵀ := by
    simp [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.diagonal_transpose, Matrix.mul_assoc]
  have htr_polar : Matrix.trace ((U * Matrix.diagonal σ * Vᵀ)ᵀ * (U * Vᵀ)) = ∑ i : Fin d, σ i := by
    rw [hXt]
    have hmul : (V * Matrix.diagonal σ * Uᵀ) * (U * Vᵀ) = V * Matrix.diagonal σ * Vᵀ := by
      calc
        (V * Matrix.diagonal σ * Uᵀ) * (U * Vᵀ)
            = V * Matrix.diagonal σ * (Uᵀ * U) * Vᵀ := by simp [Matrix.mul_assoc]
        _ = V * Matrix.diagonal σ * Vᵀ := by rw [hUtU, Matrix.mul_one]
    rw [hmul, Matrix.trace_mul_comm, ← Matrix.mul_assoc, hVtV, Matrix.one_mul]
    simp [Matrix.trace, Matrix.diag]
  set M : Matrix (Fin d) (Fin d) ℝ := Uᵀ * R * V
  have hMtM : Mᵀ * M = 1 := by
    dsimp [M]
    calc
      (Uᵀ * R * V)ᵀ * (Uᵀ * R * V)
          = Vᵀ * (Rᵀ * ((U * Uᵀ) * (R * V))) := by
            simp [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
      _ = Vᵀ * ((Rᵀ * R) * V) := by rw [hUUt, Matrix.one_mul, Matrix.mul_assoc]
      _ = Vᵀ * V := by rw [hRtR, Matrix.one_mul]
      _ = 1 := hVtV
  have hM_diag_le : ∀ i : Fin d, M i i ≤ 1 := by
    intro i
    have h1 : (Mᵀ * M) i i = 1 := by rw [hMtM]; simp
    have hsum : ∑ k : Fin d, (M k i) ^ 2 = 1 := by
      simpa [Matrix.mul_apply, Matrix.transpose_apply, pow_two] using h1
    have hsq_le : (M i i) ^ 2 ≤ 1 := by
      rw [← hsum]; exact Finset.single_le_sum (fun k _ => sq_nonneg (M k i)) (Finset.mem_univ i)
    nlinarith
  have htr_R : Matrix.trace ((U * Matrix.diagonal σ * Vᵀ)ᵀ * R) = ∑ i : Fin d, σ i * M i i := by
    rw [hXt]
    calc
      Matrix.trace ((V * Matrix.diagonal σ * Uᵀ) * R)
          = Matrix.trace (V * (Matrix.diagonal σ * (Uᵀ * R))) := by simp [Matrix.mul_assoc]
      _ = Matrix.trace ((Matrix.diagonal σ * (Uᵀ * R)) * V) := Matrix.trace_mul_comm _ _
      _ = Matrix.trace (Matrix.diagonal σ * M) := by dsimp [M]; simp [Matrix.mul_assoc]
      _ = ∑ i : Fin d, σ i * M i i := by simp [Matrix.trace, Matrix.diag, Matrix.diagonal_mul]
  exact ⟨hQ_orth, htr_polar, by
    rw [htr_R, htr_polar]
    exact Finset.sum_le_sum fun i _ => mul_le_of_le_one_right (hσ i) (hM_diag_le i)⟩

/-- Iterated Newton–Schulz per-mode spectral defect `e_k = 1 - σ_k²` after `k` cubic steps. -/
def nsDefectIter : ℕ → ℝ → ℝ
  | 0, e₀ => e₀
  | k + 1, e₀ => (3 / 4 : ℝ) * (nsDefectIter k e₀) ^ 2 + (1 / 4 : ℝ) * (nsDefectIter k e₀) ^ 3

/-- **Frobenius-Normalized `K`-Step Newton–Schulz Double-Exponential `e₀^(2^K)` Continuum**:
For any positive singular value `σ₀ > 0` accompanied by remaining Frobenius energy `S_rest > 0`,
`e_init = 1 - σ₀² / (σ₀² + S_rest)` lies strictly in `(0, 1)` and `nsDefectIter K e_init` contracts
super-exponentially below `e_init ^ (2 ^ K)`. -/
theorem frobenius_normalized_iterated_newton_schulz_double_exponential_continuum
    (σ₀ S_rest e₀ : ℝ) (hσ : 0 < σ₀) (hS : 0 < S_rest)
    (he_pos : 0 < e₀) (he_lt : e₀ < 1) (K : ℕ) :
    let σ_norm_sq := σ₀ ^ 2 / (σ₀ ^ 2 + S_rest)
    let e_init := 1 - σ_norm_sq
    (0 < σ_norm_sq ∧ σ_norm_sq < 1 ∧ 0 < e_init ∧ e_init < 1 ∧
      nsDefectIter K e_init ≤ e_init ^ (2 ^ K)) ∧
    (0 < nsDefectIter K e₀ ∧
      nsDefectIter (K + 1) e₀ < nsDefectIter K e₀ ∧
      nsDefectIter K e₀ ≤ e₀ ^ (2 ^ K)) := by
  dsimp only
  have hσ2 : 0 < σ₀ ^ 2 := pow_pos hσ 2
  have hden : 0 < σ₀ ^ 2 + S_rest := by linarith
  have hnorm_pos : 0 < σ₀ ^ 2 / (σ₀ ^ 2 + S_rest) := div_pos hσ2 hden
  have hnorm_lt : σ₀ ^ 2 / (σ₀ ^ 2 + S_rest) < 1 := (div_lt_one hden).mpr (by linarith)
  have hall : ∀ e : ℝ, 0 < e → e < 1 → ∀ k : ℕ,
      0 < nsDefectIter k e ∧ nsDefectIter k e < 1 ∧ nsDefectIter k e ≤ e ^ (2 ^ k) := by
    intro e hep hel k
    induction k with
    | zero => simp [nsDefectIter, hep, hel]
    | succ k ih =>
        rcases ih with ⟨hk_pos, hk_lt, hk_le⟩
        set x := nsDefectIter k e
        have hx2_pos : 0 < x ^ 2 := pow_pos hk_pos 2
        have hx3_pos : 0 < x ^ 3 := pow_pos hk_pos 3
        have hstep_pos : 0 < (3 / 4 : ℝ) * x ^ 2 + (1 / 4 : ℝ) * x ^ 3 := by positivity
        have hx3_lt_x2 : x ^ 3 < x ^ 2 := by
          linarith [mul_lt_mul_of_pos_left hk_lt hx2_pos]
        have hstep_lt_x2 : (3 / 4 : ℝ) * x ^ 2 + (1 / 4 : ℝ) * x ^ 3 < x ^ 2 := by linarith
        have hx2_lt_1 : x ^ 2 < 1 := by nlinarith
        have hpow_le : x ^ 2 ≤ e ^ (2 ^ (k + 1)) := by
          calc
            x ^ 2 ≤ (e ^ (2 ^ k)) ^ 2 := pow_le_pow_left₀ (le_of_lt hk_pos) hk_le 2
            _ = e ^ (2 ^ k * 2) := (pow_mul e (2 ^ k) 2).symm
            _ = e ^ (2 ^ (k + 1)) := by rw [pow_succ]
        exact ⟨hstep_pos, lt_trans hstep_lt_x2 hx2_lt_1, le_trans (le_of_lt hstep_lt_x2) hpow_le⟩
  rcases hall e₀ he_pos he_lt K with ⟨hK_pos, hK_lt, hK_le⟩
  rcases hall (1 - σ₀ ^ 2 / (σ₀ ^ 2 + S_rest)) (by linarith) (by linarith) K with
    ⟨_, _, hinit_le⟩
  have hnext_lt : nsDefectIter (K + 1) e₀ < nsDefectIter K e₀ := by
    simp only [nsDefectIter]
    set x := nsDefectIter K e₀
    have hx2_pos : 0 < x ^ 2 := pow_pos hK_pos 2
    have hx3_lt_x2 : x ^ 3 < x ^ 2 := by linarith [mul_lt_mul_of_pos_left hK_lt hx2_pos]
    have hx2_lt_x : x ^ 2 < x := by linarith [mul_lt_mul_of_pos_left hK_lt hK_pos]
    linarith
  exact ⟨⟨hnorm_pos, hnorm_lt, by linarith, by linarith, hinit_le⟩, ⟨hK_pos, hnext_lt, hK_le⟩⟩

/-! ## 2. Dyadic Padé–Halley Quintic, Schatten Power Pre-Scaling, & `BF16` Basin -/

/-- Classical cubic Newton–Schulz singular-value map `p(σ) = ½ σ (3 - σ²)`. -/
def nsCubic (σ : ℝ) : ℝ := (1 / 2 : ℝ) * σ * (3 - σ ^ 2)

/-- **`√r / ‖W‖_F` Rank-1 Anisotropic Sign-Flip (`r ≥ 4`) vs. Safe Frobenius Contraction**:
On a rank-1 `r`-dimensional singular spectrum `σ_vec = (s, 0, ..., 0)` (`s > 0`, `r ≥ 4`), naive
`√r / ‖W‖_F` pre-scaling inflates the leading singular value to `√r ≥ 2`, causing `nsCubic` to flip
sign (`nsCubic (√r) < 0`, and diverge for `σ_big ≥ 3`), whereas pure Frobenius normalization keeps
all singular values in `(0, 1]` where `nsCubic` contracts quadratically toward `+1`. -/
theorem frob_sqrt_dim_newton_schulz_anisotropic_sign_flip_vs_safe_frob_contraction
    {r : ℕ} (hr : 4 ≤ r) (s σ_big σ : ℝ) (hs : 0 < s) (hbig : 3 ≤ σ_big)
    (hσ_pos : 0 < σ) (hσ_le : σ ≤ 1) :
    let σ_vec : Fin r → ℝ := fun i => if i.val = 0 then s else 0
    let σ_lead_scaled : ℝ :=
      Real.sqrt (r : ℝ) * σ_vec ⟨0, by omega⟩ / Real.sqrt (∑ i : Fin r, (σ_vec i) ^ 2)
    (σ_lead_scaled = Real.sqrt (r : ℝ) ∧ 2 ≤ σ_lead_scaled ∧ nsCubic σ_lead_scaled < 0) ∧
    (σ_big < |nsCubic σ_big|) ∧
    (0 < nsCubic σ ∧ nsCubic σ ≤ 1 ∧ σ ≤ nsCubic σ ∧
      1 - nsCubic σ = (1 / 2 : ℝ) * (1 - σ) ^ 2 * (2 + σ)) := by
  dsimp only
  let i0 : Fin r := ⟨0, by omega⟩
  have hsum_sq : (∑ i : Fin r, (if i.val = 0 then s else (0 : ℝ)) ^ 2) = s ^ 2 := by
    rw [Finset.sum_eq_single i0
      (fun j _ hj => by
        have hne : j.val ≠ 0 := fun h => hj (Fin.ext h)
        simp [hne])
      (fun hnot => False.elim (hnot (Finset.mem_univ i0)))]
    simp [i0]
  have hlead_eq :
      Real.sqrt (r : ℝ) * s /
          Real.sqrt (∑ i : Fin r, (if i.val = 0 then s else (0 : ℝ)) ^ 2) =
        Real.sqrt (r : ℝ) := by
    rw [hsum_sq, Real.sqrt_sq (le_of_lt hs), mul_div_cancel_right₀ _ (ne_of_gt hs)]
  have hr_ge4 : (4 : ℝ) ≤ (r : ℝ) := by exact_mod_cast hr
  have hsqrt_ge2 : 2 ≤ Real.sqrt (r : ℝ) := by
    rw [show (2 : ℝ) = Real.sqrt ((2 : ℝ) ^ 2) by rw [Real.sqrt_sq (by norm_num)]]
    exact Real.sqrt_le_sqrt (by norm_num; linarith)
  unfold nsCubic
  have hflip : (1 / 2 : ℝ) * Real.sqrt (r : ℝ) * (3 - (Real.sqrt (r : ℝ)) ^ 2) < 0 := by
    rw [Real.sq_sqrt (by linarith)]
    have hpos_r : 0 < Real.sqrt (r : ℝ) := by linarith
    nlinarith
  have hexplode : σ_big < |(1 / 2 : ℝ) * σ_big * (3 - σ_big ^ 2)| := by
    have hsq : 9 ≤ σ_big ^ 2 := by nlinarith
    have hneg : (1 / 2 : ℝ) * σ_big * (3 - σ_big ^ 2) < 0 := by nlinarith
    rw [abs_of_neg hneg]; nlinarith
  have hid : 1 - (1 / 2 : ℝ) * σ * (3 - σ ^ 2) = (1 / 2 : ℝ) * (1 - σ) ^ 2 * (2 + σ) := by ring
  have hpos : 0 < (1 / 2 : ℝ) * σ * (3 - σ ^ 2) := by nlinarith [show σ ^ 2 ≤ 1 by nlinarith]
  have hle1 : (1 / 2 : ℝ) * σ * (3 - σ ^ 2) ≤ 1 := by
    have hnn : 0 ≤ (1 / 2 : ℝ) * (1 - σ) ^ 2 * (2 + σ) := by positivity
    linarith
  have hge : σ ≤ (1 / 2 : ℝ) * σ * (3 - σ ^ 2) := by
    have hdiff : (1 / 2 : ℝ) * σ * (3 - σ ^ 2) - σ = (1 / 2 : ℝ) * σ * (1 - σ ^ 2) := by ring
    nlinarith [show σ ^ 2 ≤ 1 by nlinarith]
  simp only [↓reduceIte]
  rw [hlead_eq]
  exact ⟨⟨rfl, hsqrt_ge2, hflip⟩, hexplode, hpos, hle1, hge, hid⟩

/-- `Muon` non-unit stochastic quintic `(3.4445, -4.7750, 2.0315)`. -/
def muonQuintic (σ : ℝ) : ℝ :=
  (34445 / 10000 : ℝ) * σ - (47750 / 10000 : ℝ) * σ ^ 3 + (20315 / 10000 : ℝ) * σ ^ 5

/-- Exact IEEE-754 Dyadic Padé–Halley polar quintic `(15/8, -10/8, 3/8)`. -/
def dyadicPolarQuintic (σ : ℝ) : ℝ :=
  (15 / 8 : ℝ) * σ - (10 / 8 : ℝ) * σ ^ 3 + (3 / 8 : ℝ) * σ ^ 5

/-- **Non-Unit Quintic Port Distortion vs. Dyadic Padé–Halley Cubic Polar**: -/
theorem non_unit_quintic_port_distortion_vs_dyadic_halley_quintic_supercubic_polar
    (σ : ℝ) (hσ_pos : 0 < σ) (hσ_le : σ ≤ 1) :
    (muonQuintic 1 = 701 / 1000 ∧ (muonQuintic 1) ^ 2 - 1 = -508599 / 1000000) ∧
    (dyadicPolarQuintic 1 = 1) ∧
    (1 - dyadicPolarQuintic σ = (1 / 8 : ℝ) * (1 - σ) ^ 3 * (8 + 9 * σ + 3 * σ ^ 2)) ∧
    (0 < dyadicPolarQuintic σ ∧ dyadicPolarQuintic σ ≤ 1) := by
  have hm : muonQuintic 1 = 701 / 1000 ∧ (muonQuintic 1) ^ 2 - 1 = -508599 / 1000000 := by
    unfold muonQuintic; norm_num
  have hd1 : dyadicPolarQuintic 1 = 1 := by unfold dyadicPolarQuintic; norm_num
  have hcub : 1 - dyadicPolarQuintic σ =
      (1 / 8 : ℝ) * (1 - σ) ^ 3 * (8 + 9 * σ + 3 * σ ^ 2) := by
    unfold dyadicPolarQuintic; ring
  have hd_le1 : dyadicPolarQuintic σ ≤ 1 := by
    have h1 : 0 ≤ 1 - σ := by linarith
    have hnn : 0 ≤ (1 / 8 : ℝ) * (1 - σ) ^ 3 * (8 + 9 * σ + 3 * σ ^ 2) := by positivity
    linarith
  have hd_pos : 0 < dyadicPolarQuintic σ := by
    unfold dyadicPolarQuintic
    rw [show (15 / 8 : ℝ) * σ - (10 / 8 : ℝ) * σ ^ 3 + (3 / 8 : ℝ) * σ ^ 5 =
      (σ / 8) * (5 + 10 * (1 - σ ^ 2) + 3 * σ ^ 4) by ring]
    have h1m : 0 ≤ 1 - σ ^ 2 := by nlinarith
    exact mul_pos (by linarith) (by positivity)
  exact ⟨hm, hd1, hcub, hd_pos, hd_le1⟩

/-- **Dyadic Quintic Two-Sided `(1, √(7/3))` `BF16` Basin & Frobenius Starvation**: -/
theorem dyadic_quintic_two_sided_basin_and_frob_prescale_starvation
    (σ_hi σ c_frob : ℝ)
    (h1 : 1 < σ_hi) (h73 : 3 * σ_hi ^ 2 < 7)
    (hσ_pos : 0 < σ) (hσ_le1 : σ ≤ 1)
    (hc_pos : 0 < c_frob) (hc_lt1 : c_frob < 1) :
    (∀ s : ℝ, dyadicPolarQuintic s - s = (s / 8) * (s ^ 2 - 1) * (3 * s ^ 2 - 7)) ∧
    (1 < dyadicPolarQuintic σ_hi ∧ dyadicPolarQuintic σ_hi < σ_hi) ∧
    (dyadicPolarQuintic (c_frob * σ) < dyadicPolarQuintic σ) := by
  have hfac : ∀ s : ℝ, dyadicPolarQuintic s - s = (s / 8) * (s ^ 2 - 1) * (3 * s ^ 2 - 7) := by
    intro s; unfold dyadicPolarQuintic; ring
  refine ⟨hfac, ⟨?_, ?_⟩, ?_⟩
  · have hcub : dyadicPolarQuintic σ_hi - 1 =
        (1 / 8 : ℝ) * (σ_hi - 1) ^ 3 * (8 + 9 * σ_hi + 3 * σ_hi ^ 2) := by
      unfold dyadicPolarQuintic; ring
    have hd1 : 0 < σ_hi - 1 := by linarith
    have hpos : 0 < (1 / 8 : ℝ) * (σ_hi - 1) ^ 3 * (8 + 9 * σ_hi + 3 * σ_hi ^ 2) := by positivity
    linarith
  · have hf := hfac σ_hi
    have hprod_neg : (σ_hi / 8) * (σ_hi ^ 2 - 1) * (3 * σ_hi ^ 2 - 7) < 0 :=
      mul_neg_of_pos_of_neg (mul_pos (by linarith) (by nlinarith)) (by linarith)
    linarith
  · set a := c_frob * σ
    have ha_lt : a < σ := by dsimp [a]; nlinarith
    have ha_pos : 0 < a := mul_pos hc_pos hσ_pos
    have hpos_kernel :
        0 < 15 - 10 * (a ^ 2 + a * σ + σ ^ 2) +
            3 * (a ^ 4 + a ^ 3 * σ + a ^ 2 * σ ^ 2 + a * σ ^ 3 + σ ^ 4) := by
      rw [show 15 - 10 * (a ^ 2 + a * σ + σ ^ 2) +
            3 * (a ^ 4 + a ^ 3 * σ + a ^ 2 * σ ^ 2 + a * σ ^ 3 + σ ^ 4) =
          3 * (1 - a ^ 2) ^ 2 + 3 * (1 - σ ^ 2) ^ 2 + 2 * (1 - a * σ) ^ 2 +
          (1 - a) * (1 + σ) * (1 + a) * (1 - σ) +
          3 * (1 - a ^ 2) * (1 - a * σ) + 3 * (1 - σ ^ 2) * (1 - a * σ) by ring]
      have h1_a : 0 < 1 - a := by linarith
      have h1pa : 0 < 1 + a := by linarith
      have h1_s : 0 ≤ 1 - σ := by linarith
      have h1ps : 0 < 1 + σ := by linarith
      have h1a2 : 0 < 1 - a ^ 2 := by nlinarith
      have h1s2 : 0 ≤ 1 - σ ^ 2 := by nlinarith
      have h1as : 0 < 1 - a * σ := by nlinarith
      positivity
    have hfactor_diff :
        dyadicPolarQuintic σ - dyadicPolarQuintic a =
          ((σ - a) / 8) *
            (15 - 10 * (a ^ 2 + a * σ + σ ^ 2) +
              3 * (a ^ 4 + a ^ 3 * σ + a ^ 2 * σ ^ 2 + a * σ ^ 3 + σ ^ 4)) := by
      unfold dyadicPolarQuintic; ring
    linarith [mul_pos (by linarith : 0 < (σ - a) / 8) hpos_kernel]

/-- **Schatten-`2m` Spectral Norm Sandwich & Underflow-Free Dyadic Telescopes**
(`dyadic_polar_retract_2d` `3`-factor `(s₁ s₂ s₄)^8 = n₁^4 n₂^2 n₄` and `4`-factor `(s₁ s₂ s₄ s₈)^16 =
n₁^8 n₂^4 n₄^2 n₈` in `conserver/orthogonal_retraction.py`): -/
theorem schatten_power_spectral_norm_sandwich_and_underflow_free_telescope {r m : ℕ}
    (hm : 1 ≤ m) (lam : Fin r → ℝ) (hlam : ∀ i : Fin r, 0 ≤ lam i)
    (n₁ n₂ n₄ n₈ : ℝ) (hn₁ : 0 ≤ n₁) (hn₂ : 0 ≤ n₂) (hn₄ : 0 ≤ n₄) (hn₈ : 0 ≤ n₈) :
    let s₁ := Real.sqrt n₁
    let s₂ := Real.sqrt (Real.sqrt n₂)
    let s₄ := Real.sqrt (Real.sqrt (Real.sqrt n₄))
    let s₈ := Real.sqrt (Real.sqrt (Real.sqrt (Real.sqrt n₈)))
    (∀ i : Fin r,
      (lam i) ^ m ≤ ∑ j : Fin r, (lam j) ^ m ∧
      ∑ j : Fin r, (lam j) ^ m ≤ (∑ j : Fin r, lam j) ^ m) ∧
    ((s₁ * s₂ * s₄) ^ 8 = n₁ ^ 4 * n₂ ^ 2 * n₄ ∧
      (s₁ * s₂ * s₄ * s₈) ^ 16 = n₁ ^ 8 * n₂ ^ 4 * n₄ ^ 2 * n₈) := by
  dsimp only
  refine ⟨fun i => ⟨Finset.single_le_sum (fun j _ => pow_nonneg (hlam j) m) (Finset.mem_univ i),
    sum_pow_le_pow_sum_of_nonneg Finset.univ lam (fun j _ => hlam j) m hm⟩, ⟨?_, ?_⟩⟩
  · have hs1 : (Real.sqrt n₁) ^ 2 = n₁ := Real.sq_sqrt hn₁
    have hs2_a : (Real.sqrt (Real.sqrt n₂)) ^ 2 = Real.sqrt n₂ := Real.sq_sqrt (Real.sqrt_nonneg _)
    have hs2_b : (Real.sqrt n₂) ^ 2 = n₂ := Real.sq_sqrt hn₂
    have hs4_a : (Real.sqrt (Real.sqrt (Real.sqrt n₄))) ^ 2 = Real.sqrt (Real.sqrt n₄) :=
      Real.sq_sqrt (Real.sqrt_nonneg _)
    have hs4_b : (Real.sqrt (Real.sqrt n₄)) ^ 2 = Real.sqrt n₄ := Real.sq_sqrt (Real.sqrt_nonneg _)
    have hs4_c : (Real.sqrt n₄) ^ 2 = n₄ := Real.sq_sqrt hn₄
    have q1 : (Real.sqrt n₁) ^ 8 = n₁ ^ 4 := by
      calc (Real.sqrt n₁) ^ 8 = ((Real.sqrt n₁) ^ 2) ^ 4 := by ring
        _ = n₁ ^ 4 := by rw [hs1]
    have q2 : (Real.sqrt (Real.sqrt n₂)) ^ 8 = n₂ ^ 2 := by
      calc (Real.sqrt (Real.sqrt n₂)) ^ 8 = (((Real.sqrt (Real.sqrt n₂)) ^ 2) ^ 2) ^ 2 := by ring
        _ = n₂ ^ 2 := by rw [hs2_a, hs2_b]
    have q4 : (Real.sqrt (Real.sqrt (Real.sqrt n₄))) ^ 8 = n₄ := by
      calc (Real.sqrt (Real.sqrt (Real.sqrt n₄))) ^ 8 =
          (((Real.sqrt (Real.sqrt (Real.sqrt n₄))) ^ 2) ^ 2) ^ 2 := by ring
        _ = n₄ := by rw [hs4_a, hs4_b, hs4_c]
    calc (Real.sqrt n₁ * Real.sqrt (Real.sqrt n₂) * Real.sqrt (Real.sqrt (Real.sqrt n₄))) ^ 8
        = (Real.sqrt n₁) ^ 8 * (Real.sqrt (Real.sqrt n₂)) ^ 8 *
            (Real.sqrt (Real.sqrt (Real.sqrt n₄))) ^ 8 := by ring
      _ = n₁ ^ 4 * n₂ ^ 2 * n₄ := by rw [q1, q2, q4]
  · have hs1 : (Real.sqrt n₁) ^ 2 = n₁ := Real.sq_sqrt hn₁
    have hs2_a : (Real.sqrt (Real.sqrt n₂)) ^ 2 = Real.sqrt n₂ := Real.sq_sqrt (Real.sqrt_nonneg _)
    have hs2_b : (Real.sqrt n₂) ^ 2 = n₂ := Real.sq_sqrt hn₂
    have hs4_a : (Real.sqrt (Real.sqrt (Real.sqrt n₄))) ^ 2 = Real.sqrt (Real.sqrt n₄) :=
      Real.sq_sqrt (Real.sqrt_nonneg _)
    have hs4_b : (Real.sqrt (Real.sqrt n₄)) ^ 2 = Real.sqrt n₄ := Real.sq_sqrt (Real.sqrt_nonneg _)
    have hs4_c : (Real.sqrt n₄) ^ 2 = n₄ := Real.sq_sqrt hn₄
    have hs8_a :
        (Real.sqrt (Real.sqrt (Real.sqrt (Real.sqrt n₈)))) ^ 2 =
          Real.sqrt (Real.sqrt (Real.sqrt n₈)) := Real.sq_sqrt (Real.sqrt_nonneg _)
    have hs8_b :
        (Real.sqrt (Real.sqrt (Real.sqrt n₈))) ^ 2 = Real.sqrt (Real.sqrt n₈) :=
      Real.sq_sqrt (Real.sqrt_nonneg _)
    have hs8_c : (Real.sqrt (Real.sqrt n₈)) ^ 2 = Real.sqrt n₈ := Real.sq_sqrt (Real.sqrt_nonneg _)
    have hs8_d : (Real.sqrt n₈) ^ 2 = n₈ := Real.sq_sqrt hn₈
    have p1 : (Real.sqrt n₁) ^ 16 = n₁ ^ 8 := by
      calc (Real.sqrt n₁) ^ 16 = ((Real.sqrt n₁) ^ 2) ^ 8 := by ring
        _ = n₁ ^ 8 := by rw [hs1]
    have p2 : (Real.sqrt (Real.sqrt n₂)) ^ 16 = n₂ ^ 4 := by
      calc (Real.sqrt (Real.sqrt n₂)) ^ 16 = (((Real.sqrt (Real.sqrt n₂)) ^ 2) ^ 2) ^ 4 := by ring
        _ = n₂ ^ 4 := by rw [hs2_a, hs2_b]
    have p4 : (Real.sqrt (Real.sqrt (Real.sqrt n₄))) ^ 16 = n₄ ^ 2 := by
      calc (Real.sqrt (Real.sqrt (Real.sqrt n₄))) ^ 16 =
          ((((Real.sqrt (Real.sqrt (Real.sqrt n₄))) ^ 2) ^ 2) ^ 2) ^ 2 := by ring
        _ = n₄ ^ 2 := by rw [hs4_a, hs4_b, hs4_c]
    have p8 : (Real.sqrt (Real.sqrt (Real.sqrt (Real.sqrt n₈)))) ^ 16 = n₈ := by
      calc (Real.sqrt (Real.sqrt (Real.sqrt (Real.sqrt n₈)))) ^ 16 =
          ((((Real.sqrt (Real.sqrt (Real.sqrt (Real.sqrt n₈)))) ^ 2) ^ 2) ^ 2) ^ 2 := by ring
        _ = n₈ := by rw [hs8_a, hs8_b, hs8_c, hs8_d]
    calc
      (Real.sqrt n₁ * Real.sqrt (Real.sqrt n₂) *
          Real.sqrt (Real.sqrt (Real.sqrt n₄)) *
          Real.sqrt (Real.sqrt (Real.sqrt (Real.sqrt n₈)))) ^ 16
          = (Real.sqrt n₁) ^ 16 * (Real.sqrt (Real.sqrt n₂)) ^ 16 *
              (Real.sqrt (Real.sqrt (Real.sqrt n₄))) ^ 16 *
              (Real.sqrt (Real.sqrt (Real.sqrt (Real.sqrt n₈)))) ^ 16 := by ring
      _ = n₁ ^ 8 * n₂ ^ 4 * n₄ ^ 2 * n₈ := by rw [p1, p2, p4, p8]

/-! ## 3. `O(K d)` Householder–Cartan & `O(r² d + r³)` Woodbury `O(d)` Continuums -/

/-- `K`-step Householder–Cartan reflection tower (`O(K d)` FLOPs, spanning `O(d)` at `K = d` and
`SO(d)` for even `K`). -/
def householderTower {d : ℕ} (vs : List (Fin d → ℝ)) (x : Fin d → ℝ) : Fin d → ℝ :=
  vs.foldl (fun acc v => householderReflectVec v acc) x

/-- **`O(K d)` Householder–Cartan Reflection Tower Exact Isometry & Antipodal Reach**: -/
theorem householder_reflection_tower_exact_isometry_and_antipodal_reach {d : ℕ}
    (vs : List (Fin d → ℝ)) (hunit : ∀ v ∈ vs, dotProduct v v = 1)
    (z₁ z₂ v₀ : Fin d → ℝ) (hv₀ : dotProduct v₀ v₀ = 1) (r : ℝ) :
    (dotProduct (householderTower vs z₁) (householderTower vs z₂) = dotProduct z₁ z₂) ∧
    (householderReflectVec v₀ (r • v₀) = -(r • v₀)) := by
  have hsingle : ∀ (v x₁ x₂ : Fin d → ℝ),
      dotProduct v v = 1 →
      dotProduct (householderReflectVec v x₁) (householderReflectVec v x₂) = dotProduct x₁ x₂ := by
    intro v x₁ x₂ hv
    unfold householderReflectVec
    have hsym1 : dotProduct x₁ v = dotProduct v x₁ := dotProduct_comm x₁ v
    rw [dotProduct_sub, sub_dotProduct, sub_dotProduct, dotProduct_smul, smul_dotProduct,
      smul_dotProduct, dotProduct_smul]
    simp only [smul_eq_mul, hsym1, hv]; ring
  refine ⟨?_, ?_⟩
  · induction vs generalizing z₁ z₂ with
    | nil => simp [householderTower]
    | cons hd tl ih =>
        simp only [householderTower, List.foldl_cons]
        have hhd : dotProduct hd hd = 1 := hunit hd List.mem_cons_self
        have htl : ∀ v ∈ tl, dotProduct v v = 1 :=
          fun v hv => hunit v (List.mem_cons_of_mem hd hv)
        have hrec := ih htl (householderReflectVec hd z₁) (householderReflectVec hd z₂)
        simp only [householderTower] at hrec
        rw [hrec]; exact hsingle hd z₁ z₂ hhd
  · unfold householderReflectVec
    rw [dotProduct_smul, hv₀, smul_eq_mul, mul_one]
    ext j; simp only [Pi.sub_apply, Pi.smul_apply, Pi.neg_apply, smul_eq_mul]; ring

/-- **Exact `O(r² d + r³)` Woodbury Rank-`r` Cayley Continuum**:
Inverting `(1 + U_B V_B)` via the `r × r` capacitance `(1 + V_B U_B)⁻¹` is exact, yields an exact
`O(d)` Cayley isometry `U_cayᵀ * U_cay = 1` whenever `A = U_B * V_B` is skew-symmetric (`Aᵀ = -A`),
and reduces `d³` dense inversion cost to `r² d + r³ < d³` when `r < d`. -/
theorem woodbury_lowrank_cayley_cost_and_exact_identity {d r : ℕ}
    (U_B : Matrix (Fin d) (Fin r) ℝ) (V_B : Matrix (Fin r) (Fin d) ℝ)
    (hCap : IsUnit (1 + V_B * U_B).det)
    (r₁ r₂ : ℕ) (hd_pos : 0 < d) (hr_lt : r₁ < r₂) (hr₂_lt_d : r₂ < d) :
    let A : Matrix (Fin d) (Fin d) ℝ := U_B * V_B
    let W_inv : Matrix (Fin d) (Fin d) ℝ := 1 - U_B * (1 + V_B * U_B)⁻¹ * V_B
    let U_cay : Matrix (Fin d) (Fin d) ℝ := (1 - A) * W_inv
    ((1 + A) * W_inv = 1 ∧ W_inv * (1 + A) = 1) ∧
    (Aᵀ = -A → U_cayᵀ * U_cay = 1) ∧
    (r₁ ^ 2 * d + r₁ ^ 3 < r₂ ^ 2 * d + r₂ ^ 3 ∧
      2 * r₂ ^ 2 * d + r₂ ^ 3 < 3 * d ^ 3) := by
  dsimp only
  set C : Matrix (Fin r) (Fin r) ℝ := (1 + V_B * U_B)⁻¹
  have hMC : (1 + V_B * U_B) * C = 1 := Matrix.mul_nonsing_inv (1 + V_B * U_B) hCap
  have hCM : C * (1 + V_B * U_B) = 1 := Matrix.nonsing_inv_mul (1 + V_B * U_B) hCap
  have hright_cancel :
      U_B * C * V_B + (U_B * V_B) * (U_B * C * V_B) = U_B * V_B := by
    calc
      U_B * C * V_B + (U_B * V_B) * (U_B * C * V_B)
          = (U_B * ((1 + V_B * U_B) * C)) * V_B := by
              simp [Matrix.add_mul, Matrix.mul_add, Matrix.mul_assoc]
      _ = (U_B * (1 : Matrix (Fin r) (Fin r) ℝ)) * V_B := by rw [hMC]
      _ = U_B * V_B := by rw [Matrix.mul_one]
  have hleft_cancel :
      U_B * C * V_B + (U_B * C * V_B) * (U_B * V_B) = U_B * V_B := by
    calc
      U_B * C * V_B + (U_B * C * V_B) * (U_B * V_B)
          = (U_B * (C * (1 + V_B * U_B))) * V_B := by
              simp [Matrix.add_mul, Matrix.mul_add, Matrix.mul_assoc]
      _ = (U_B * (1 : Matrix (Fin r) (Fin r) ℝ)) * V_B := by rw [hCM]
      _ = U_B * V_B := by rw [Matrix.mul_one]
  have hinv_r : (1 + U_B * V_B) * (1 - U_B * C * V_B) = 1 := by
    have hexp :
        (1 + U_B * V_B) * (1 - U_B * C * V_B) =
          1 + U_B * V_B - (U_B * C * V_B + (U_B * V_B) * (U_B * C * V_B)) := by
      simp only [Matrix.add_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one]
    rw [hexp, hright_cancel, add_sub_cancel_right]
  have hinv_l : (1 - U_B * C * V_B) * (1 + U_B * V_B) = 1 := by
    have hexp :
        (1 - U_B * C * V_B) * (1 + U_B * V_B) =
          1 + U_B * V_B - (U_B * C * V_B + (U_B * C * V_B) * (U_B * V_B)) := by
      simp only [Matrix.sub_mul, Matrix.mul_add, Matrix.one_mul, Matrix.mul_one]; abel
    rw [hexp, hleft_cancel, add_sub_cancel_right]
  refine ⟨⟨hinv_r, hinv_l⟩, ?_, ⟨?_, ?_⟩⟩
  · intro hskew
    set A : Matrix (Fin d) (Fin d) ℝ := U_B * V_B
    set W_inv : Matrix (Fin d) (Fin d) ℝ := 1 - U_B * C * V_B
    have h1pA_tr : (1 + A)ᵀ = 1 - A := by
      rw [Matrix.transpose_add, Matrix.transpose_one, hskew, sub_eq_add_neg]
    have h1mA_tr : (1 - A)ᵀ = 1 + A := by
      rw [Matrix.transpose_sub, Matrix.transpose_one, hskew, sub_neg_eq_add]
    have hWt_mul : W_invᵀ * (1 - A) = 1 := by
      simpa [Matrix.transpose_mul, h1pA_tr] using congr_arg Matrix.transpose hinv_r
    have hcomm_A : (1 + A) * (1 - A) = (1 - A) * (1 + A) := by
      simp only [Matrix.add_mul, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_add,
        Matrix.one_mul, Matrix.mul_one]
      ext i j; simp; ring
    have hcomm_W : (1 - A) * W_inv = W_inv * (1 - A) := by
      calc
        (1 - A) * W_inv = (W_inv * (1 + A)) * ((1 - A) * W_inv) := by rw [hinv_l, Matrix.one_mul]
        _ = W_inv * ((1 + A) * (1 - A)) * W_inv := by simp [Matrix.mul_assoc]
        _ = W_inv * ((1 - A) * (1 + A)) * W_inv := by rw [hcomm_A]
        _ = (W_inv * (1 - A)) * ((1 + A) * W_inv) := by simp [Matrix.mul_assoc]
        _ = W_inv * (1 - A) := by rw [hinv_r, Matrix.mul_one]
    rw [Matrix.transpose_mul, h1mA_tr, hcomm_W]
    calc
      (W_invᵀ * (1 + A)) * (W_inv * (1 - A))
          = W_invᵀ * ((1 + A) * W_inv) * (1 - A) := by simp [Matrix.mul_assoc]
      _ = W_invᵀ * (1 - A) := by rw [hinv_r, Matrix.mul_one]
      _ = 1 := hWt_mul
  · exact Nat.add_lt_add
      (Nat.mul_lt_mul_of_pos_right (Nat.pow_lt_pow_left hr_lt (by decide : 2 ≠ 0)) hd_pos)
      (Nat.pow_lt_pow_left hr_lt (by decide : 3 ≠ 0))
  · have hr2_le : r₂ ^ 2 ≤ d ^ 2 := Nat.pow_le_pow_left (le_of_lt hr₂_lt_d) 2
    have hr3_lt : r₂ ^ 3 < d ^ 3 := Nat.pow_lt_pow_left hr₂_lt_d (by decide : 3 ≠ 0)
    nlinarith

/-- **Exact Derivative & Global Monotonicity Factorization of the Dyadic Polar Quintic**:
`p₅(s) = (15/8) s - (10/8) s³ + (3/8) s⁵` (`dyadicPolarQuintic`) has exact derivative
`p₅'(σ) = (15/8) (1 - σ²)² ≥ 0` at every `σ ∈ ℝ`, vanishing exclusively at the Stiefel fixed points
`σ = ±1` (super-cubic tangency `p₅'(1) = p₅''(1) = 0` without interior critical points on `(-1, 1)`). -/
theorem hasDerivAt_dyadicPolarQuintic (σ : ℝ) :
    HasDerivAt (fun s : ℝ => (15 / 8 : ℝ) * s - (10 / 8 : ℝ) * s ^ 3 + (3 / 8 : ℝ) * s ^ 5)
      ((15 / 8 : ℝ) * (1 - σ ^ 2) ^ 2) σ ∧
    HasDerivAt dyadicPolarQuintic ((15 / 8 : ℝ) * (1 - σ ^ 2) ^ 2) σ ∧
    0 ≤ (15 / 8 : ℝ) * (1 - σ ^ 2) ^ 2 ∧
    ((15 / 8 : ℝ) * (1 - σ ^ 2) ^ 2 = 0 ↔ σ = 1 ∨ σ = -1) := by
  have hid : HasDerivAt (fun s : ℝ => s) 1 σ := hasDerivAt_id σ
  have h2 : HasDerivAt (fun s : ℝ => s * s) (1 * σ + σ * 1) σ := hid.mul hid
  have h3 : HasDerivAt (fun s : ℝ => s ^ 3) (3 * σ ^ 2) σ := by
    have hfn : (fun s : ℝ => s ^ 3) = (fun s : ℝ => (s * s) * s) := by ext s; ring
    rw [hfn]
    exact (h2.mul hid).congr_deriv (by ring)
  have h4 : HasDerivAt (fun s : ℝ => (s * s) * (s * s))
      ((1 * σ + σ * 1) * (σ * σ) + (σ * σ) * (1 * σ + σ * 1)) σ := h2.mul h2
  have h5 : HasDerivAt (fun s : ℝ => s ^ 5) (5 * σ ^ 4) σ := by
    have hfn : (fun s : ℝ => s ^ 5) = (fun s : ℝ => ((s * s) * (s * s)) * s) := by ext s; ring
    rw [hfn]
    exact (h4.mul hid).congr_deriv (by ring)
  have hp :
      HasDerivAt (fun s : ℝ => (15 / 8 : ℝ) * s - (10 / 8 : ℝ) * s ^ 3 + (3 / 8 : ℝ) * s ^ 5)
        ((15 / 8 : ℝ) * (1 - σ ^ 2) ^ 2) σ :=
    (((hid.const_mul (15 / 8 : ℝ)).sub (h3.const_mul (10 / 8 : ℝ))).add
      (h5.const_mul (3 / 8 : ℝ))).congr_deriv (by ring)
  have hp_def : HasDerivAt dyadicPolarQuintic ((15 / 8 : ℝ) * (1 - σ ^ 2) ^ 2) σ := hp
  refine ⟨hp, hp_def, by positivity, ?_⟩
  constructor
  · intro hz
    have hsq0 : (1 - σ ^ 2) ^ 2 = 0 := by linarith
    have h1 : σ ^ 2 = 1 := by linarith [sq_eq_zero_iff.mp hsq0]
    exact sq_eq_one_iff.mp h1
  · rintro (rfl | rfl) <;> norm_num

end

end Conserver
