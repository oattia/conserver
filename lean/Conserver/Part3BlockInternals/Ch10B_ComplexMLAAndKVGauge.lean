import Conserver.Core.NeuralPrimitives
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
# `Complex-MLA`, Exact `SO(2)` Schur Commutant, & Multiplicity-Hadamard KV Folding

**Monograph Alignment**: Chapter 10 (*Positional Transport, Single-Cache Latent Attention, and Infinite Memory*,
`ch10_attention_and_memory.tex`, §10.2, §10.5)
**Python Counterpart**: `mini_conserver/mini_conserver.py` (`ComplexBandLinear`),
`conserver/linear_and_gates.py` (`ConserverLinear`), &
`conserver/latent_attention.py` (`ConserverAttention`)

## Pedagogical Overview
Why does standard `DeepSeek-V2/V3` Multi-Head Latent Attention (`MLA`) require a separate
uncompressed `k_pe` cache for `RoPE`?
1. **Generic Low-Rank Non-Commutation vs. `Complex-MLA` Schur Maximality**:
   Anisotropic real projections `diag(2, 1)` fail to commute with `R(π/2)`, whereas `2×2` complex
   blocks `[[a, -b], [b, a]]` commute identically with every `ropeMat2 θ` and span **100%** (`iff`)
   of the `SO(2)` Schur commutant — eliminating the `k_pe` sidecar cache with zero positional error.
2. **`FP32` Fused Commutativity, Multiplicity Banding, & Unitary Hadamard `INT4` KV Folding**:
   Intermediate `BF16` casts introduce `(a² + b²) ‖η‖²` commutator drift; sharing `F` frequency bands
   scales parameter capacity by `k×` at fixed KV size; and applying `H_M ⊗ I_2` across the multiplicity
   axis commutes with `RoPE` while folding offline into `W_UK`.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. `MLA`, `GQA`, & `CLA` Latent Gauge Invariances -/

/-- Single-layer `MLA` latent basis change `G ∈ GL(d_c)` is absorbed by `W_UK * G_inv`. -/
theorem mla_single_layer_latent_gauge_invariance {d d_c d_k : ℕ}
    (W_Q : Matrix (Fin d_k) (Fin d) ℝ)
    (W_UK : Matrix (Fin d_k) (Fin d_c) ℝ)
    (W_DKV : Matrix (Fin d_c) (Fin d) ℝ)
    (G G_inv : Matrix (Fin d_c) (Fin d_c) ℝ)
    (hInv : G_inv * G = 1)
    (h_q h_k : Fin d → ℝ) :
    let W_DKV' := G * W_DKV
    let W_UK' := W_UK * G_inv
    W_UK'.mulVec (W_DKV'.mulVec h_k) = W_UK.mulVec (W_DKV.mulVec h_k) ∧
    dotProduct (W_Q.mulVec h_q) (W_UK'.mulVec (W_DKV'.mulVec h_k)) =
      dotProduct (W_Q.mulVec h_q) (W_UK.mulVec (W_DKV.mulVec h_k)) := by
  intro W_DKV' W_UK'
  have hk_eq : W_UK'.mulVec (W_DKV'.mulVec h_k) = W_UK.mulVec (W_DKV.mulVec h_k) := by
    simp only [W_DKV', W_UK', Matrix.mulVec_mulVec]
    rw [Matrix.mul_assoc W_UK G_inv (G * W_DKV), ← Matrix.mul_assoc G_inv G W_DKV, hInv, Matrix.one_mul]
  exact ⟨hk_eq, by rw [hk_eq]⟩

/-- Single-layer `GQA` group-head gauge invariance `⟨H q_j, H_inv_T k_g⟩ = ⟨q_j, k_g⟩`. -/
theorem gqa_group_head_gauge_invariance {d_k : ℕ}
    (H H_inv_T : Matrix (Fin d_k) (Fin d_k) ℝ)
    (hInv : H.transpose * H_inv_T = 1)
    (q_j k_g : Fin d_k → ℝ) :
    dotProduct (H.mulVec q_j) (H_inv_T.mulVec k_g) = dotProduct q_j k_g := by
  rw [Matrix.dotProduct_mulVec, Matrix.vecMul_mulVec, hInv, Matrix.vecMul_one]

/-- Cross-layer `MLA` (`CLA-4`) post-anchor MoE routing obstruction (`χ > 0`). -/
theorem cla_moe_post_anchor_routing_obstruction {d d_c d_k : ℕ}
    (W_DKV : Matrix (Fin d_c) (Fin d) ℝ)
    (W_K_star : Matrix (Fin d_k) (Fin d) ℝ)
    (E₁ E₂ : Matrix (Fin d) (Fin d) ℝ)
    (h : Fin d → ℝ) :
    ((W_K_star * E₁).mulVec h ≠ (W_K_star * E₂).mulVec h →
      ¬ ∃ W_UK : Matrix (Fin d_k) (Fin d_c) ℝ,
          W_UK.mulVec (W_DKV.mulVec h) = (W_K_star * E₁).mulVec h ∧
          W_UK.mulVec (W_DKV.mulVec h) = (W_K_star * E₂).mulVec h) ∧
    (∀ W_UK : Matrix (Fin d_k) (Fin d_c) ℝ,
      let k_cla := W_UK.mulVec (W_DKV.mulVec h)
      let k₁ := (W_K_star * E₁).mulVec h
      let k₂ := (W_K_star * E₂).mulVec h
      (1 / 4 : ℝ) * normSq (k₁ - k₂) ≤ max (normSq (k_cla - k₁)) (normSq (k_cla - k₂))) := by
  refine ⟨fun hNe ⟨W_UK, h1, h2⟩ => hNe (by rw [← h1, ← h2]), ?_⟩
  intro W_UK k_cla k₁ k₂
  have hpara : normSq (k₁ - k₂) ≤ 2 * normSq (k_cla - k₁) + 2 * normSq (k_cla - k₂) := by
    have hnonneg : 0 ≤ ∑ i : Fin d_k, ((k_cla i - k₁ i) + (k_cla i - k₂ i)) ^ 2 :=
      Finset.sum_nonneg fun i _ => sq_nonneg _
    have hid :
        (∑ i : Fin d_k, (k₁ i - k₂ i) ^ 2) +
          (∑ i : Fin d_k, ((k_cla i - k₁ i) + (k_cla i - k₂ i)) ^ 2) =
        2 * (∑ i : Fin d_k, (k_cla i - k₁ i) ^ 2) +
          2 * (∑ i : Fin d_k, (k_cla i - k₂ i) ^ 2) := by
      simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => by ring
    unfold normSq; simp only [Pi.sub_apply]; linarith
  linarith [le_max_left (normSq (k_cla - k₁)) (normSq (k_cla - k₂)),
            le_max_right (normSq (k_cla - k₁)) (normSq (k_cla - k₂))]

/-- `MLA CLA` unshared per-layer up-projections absorb any invertible `GL(r)` latent drift `A`,
whereas any rank-deficient compression `P` (`P *ᵥ v = 0`) annihilates nonzero target modes `y_target ≠ 0`
for every downstream linear map `Q`. -/
theorem mla_cla_unshared_upproj_exact_gauge_absorption_vs_raw_gqa_cla {r d_kv : ℕ}
    (W_UK W_UV : Matrix (Fin d_kv) (Fin r) ℝ)
    (A : Matrix (Fin r) (Fin r) ℝ) (hA : IsUnit A.det)
    (P : Matrix (Fin r) (Fin d_kv) ℝ) (v y_target : Fin d_kv → ℝ)
    (hNull : P *ᵥ v = 0) (hy : y_target ≠ 0) :
    (∀ c : Fin r → ℝ,
      (W_UK * A⁻¹) *ᵥ (A *ᵥ c) = W_UK *ᵥ c ∧
      (W_UV * A⁻¹) *ᵥ (A *ᵥ c) = W_UV *ᵥ c) ∧
    (∀ Q : Matrix (Fin d_kv) (Fin r) ℝ, (Q * P) *ᵥ v ≠ y_target) := by
  refine ⟨fun c => ⟨?_, ?_⟩, ?_⟩
  · rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, Matrix.nonsing_inv_mul _ hA, Matrix.mul_one]
  · rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, Matrix.nonsing_inv_mul _ hA, Matrix.mul_one]
  · intro Q heq
    rw [← Matrix.mulVec_mulVec, hNull, Matrix.mulVec_zero] at heq
    exact hy heq.symm

/-! ## 2. `Complex-MLA` Exact `SO(2)` Schur Commutant, Precision, Banding, & Hadamard KV Folding -/

/-- Generic anisotropic projection `diag(2, 1)` fails to commute with `ropeMat2 (π / 2)`. -/
theorem rope_generic_lowrank_noncommutation_obstruction :
    let W_aniso : Matrix (Fin 2) (Fin 2) ℝ := !![2, 0; 0, 1]
    W_aniso * ropeMat2 (Real.pi / 2) ≠ ropeMat2 (Real.pi / 2) * W_aniso := by
  dsimp only [ropeMat2]; intro heq
  have h01 := congr_fun (congr_fun heq 0) 1
  simp [Matrix.mul_apply, Fin.sum_univ_two, Real.cos_pi_div_two, Real.sin_pi_div_two] at h01

/-- `Complex-MLA` commutes with `RoPE` and preserves exact relative shift `s - t` inside the compressed cache. -/
theorem complex_equivariant_mla_exact_rope_commutation_and_shift_invariance
    (a b θ t s : ℝ) (q c : Fin 2 → ℝ) :
    (complexProj2 a b * ropeMat2 θ = ropeMat2 θ * complexProj2 a b) ∧
    ((ropeMat2 t)ᵀ * ropeMat2 s = ropeMat2 (s - t)) ∧
    (dotProduct (ropeMat2 t *ᵥ q) (complexProj2 a b *ᵥ (ropeMat2 s *ᵥ c)) =
      dotProduct q (ropeMat2 (s - t) *ᵥ (complexProj2 a b *ᵥ c))) := by
  have hcomm : ∀ φ : ℝ, complexProj2 a b * ropeMat2 φ = ropeMat2 φ * complexProj2 a b := fun φ => by
    ext i j; fin_cases i <;> fin_cases j <;>
      simp [complexProj2, complexMat2, ropeMat2, Matrix.mul_apply, Fin.sum_univ_two] <;> ring
  have hrel : (ropeMat2 t)ᵀ * ropeMat2 s = ropeMat2 (s - t) := by
    ext i j; fin_cases i <;> fin_cases j <;>
      simp [ropeMat2, Matrix.mul_apply, Fin.sum_univ_two,
        Real.cos_sub, Real.sin_sub] <;> ring
  refine ⟨hcomm θ, hrel, ?_⟩
  rw [Matrix.mulVec_mulVec, hcomm s, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
    ← Matrix.vecMul_transpose, Matrix.vecMul_vecMul, hrel, ← Matrix.dotProduct_mulVec]

/-- **Exact `SO(2)` Schur Commutant (`iff`) & Linear + Anti-Linear `MLA` Decomposition**:
`W` commutes with all `ropeMat2 θ` iff `W = complexProj2 (W 0 0) (W 1 0)`, whereas `antiComplexProj2`
creates sum-of-positions `-(t + s)` interference. -/
theorem mla_schur_commutant_iff_and_antilinear_decomposition
    (W : Matrix (Fin 2) (Fin 2) ℝ) (t s : ℝ) :
    let a := (W 0 0 + W 1 1) / 2
    let b := (W 1 0 - W 0 1) / 2
    let c := (W 0 0 - W 1 1) / 2
    let d := (W 1 0 + W 0 1) / 2
    ((∀ θ : ℝ, W * ropeMat2 θ = ropeMat2 θ * W) ↔ W = complexProj2 (W 0 0) (W 1 0)) ∧
    (W = complexProj2 a b + antiComplexProj2 c d) ∧
    ((ropeMat2 t)ᵀ * (antiComplexProj2 c d * ropeMat2 s) =
      ropeMat2 (-(t + s)) * antiComplexProj2 c d) := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · constructor
    · intro hall
      have hpi2 := hall (Real.pi / 2)
      have h00 := congr_fun (congr_fun hpi2 0) 0
      have h01 := congr_fun (congr_fun hpi2 0) 1
      simp only [ropeMat2, Matrix.mul_apply, Fin.sum_univ_two, Matrix.of_apply,
        Matrix.cons_val_zero, Matrix.cons_val_one, Real.cos_pi_div_two, Real.sin_pi_div_two] at h00 h01
      ext i j; fin_cases i <;> fin_cases j <;> simp [complexProj2, complexMat2] <;> linarith
    · intro hW θ; rw [hW]
      exact (complex_equivariant_mla_exact_rope_commutation_and_shift_invariance
        (W 0 0) (W 1 0) θ 0 0 ![0, 0] ![0, 0]).1
  · ext i j; fin_cases i <;> fin_cases j <;> simp [complexProj2, complexMat2, antiComplexProj2] <;> ring
  · rw [show -(t + s) = -t - s by ring]
    ext i j; fin_cases i <;> fin_cases j <;>
      simp [antiComplexProj2, ropeMat2, Matrix.mul_apply, Fin.sum_univ_two,
        sub_eq_add_neg, Real.cos_add, Real.sin_add, Real.cos_neg, Real.sin_neg] <;> ring

/-- Intermediate `BF16` cast breaks `Complex-MLA` / `RoPE` commutativity with error `(a² + b²) ‖η‖²`. -/
theorem intermediate_bf16_cast_breaks_complex_mla_rope_commutativity
    (a b θ : ℝ) (c η : Fin 2 → ℝ) :
    let y_ideal := ropeMat2 θ *ᵥ (complexMat2 a b *ᵥ c)
    let y_fused := complexMat2 a b *ᵥ (ropeMat2 θ *ᵥ c)
    let y_split_bf16 := complexMat2 a b *ᵥ (ropeMat2 θ *ᵥ c + η)
    (y_fused = y_ideal) ∧
    (y_split_bf16 - y_ideal = complexMat2 a b *ᵥ η) ∧
    (normSq (y_split_bf16 - y_ideal) = (a ^ 2 + b ^ 2) * normSq η) := by
  dsimp only
  have hcomm : complexMat2 a b *ᵥ (ropeMat2 θ *ᵥ c) = ropeMat2 θ *ᵥ (complexMat2 a b *ᵥ c) := by
    ext i; fin_cases i <;>
      simp [complexMat2, ropeMat2, Matrix.mulVec, dotProduct, Fin.sum_univ_two] <;> ring
  have hdiff : complexMat2 a b *ᵥ (ropeMat2 θ *ᵥ c + η) - ropeMat2 θ *ᵥ (complexMat2 a b *ᵥ c) =
      complexMat2 a b *ᵥ η := by rw [Matrix.mulVec_add, hcomm, add_sub_cancel_left]
  have hnorm : normSq (complexMat2 a b *ᵥ η) = (a ^ 2 + b ^ 2) * normSq η := by
    unfold normSq complexMat2
    simp only [Fin.sum_univ_two, Matrix.mulVec, dotProduct, Matrix.of_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one]; ring
  exact ⟨hcomm, hdiff, by rw [hdiff, hnorm]⟩

/-- Multiplicity-bandwidth scaling (`F_coarse = F` vs. `F_fine = k * F`) increases `ComplexBandLinear`
parameter capacity `k×` at identical KV latent footprint. -/
theorem complex_mla_multiplicity_bandwidth_scaling_and_exact_rope_commutation
    (F m_out m_in k : ℕ) (a b θ : ℝ)
    (hF : 1 ≤ F) (hm_out : 1 ≤ m_out) (hm_in : 1 ≤ m_in) (hk : 2 ≤ k) :
    let F_fine : ℕ := k * F
    let F_coarse : ℕ := F
    let N_fine : ℕ := 2 * F_fine * m_out * m_in
    let N_coarse : ℕ := 2 * F_coarse * (k * m_out) * (k * m_in)
    (F_coarse * (k * m_in) = F_fine * m_in) ∧
    (N_coarse = k * N_fine ∧ N_fine < N_coarse ∧ m_in < k * m_in) ∧
    (complexMat2 a b * ropeMat2 θ = ropeMat2 θ * complexMat2 a b) := by
  dsimp only
  have hN_pos : 0 < 2 * (k * F) * m_out * m_in := by positivity
  have hN_eq : 2 * F * (k * m_out) * (k * m_in) = k * (2 * (k * F) * m_out * m_in) := by ring
  refine ⟨by ring, ⟨hN_eq, by rw [hN_eq]; exact lt_mul_of_one_lt_left hN_pos (by omega),
    lt_mul_of_one_lt_left (by omega) (by omega)⟩, ?_⟩
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [complexMat2, ropeMat2, Matrix.mul_apply, Fin.sum_univ_two] <;> ring

/-- Multiplicity-axis orthogonal/Hadamard transform `(H_M ⊗ I_2)` across `M` complex channels. -/
def applyMultHadamard {M : ℕ}
    (H_M : Matrix (Fin M) (Fin M) ℝ) (c : Fin M → Fin 2 → ℝ) (m : Fin M) : Fin 2 → ℝ :=
  fun a => ∑ k : Fin M, H_M m k * c k a

/-- Bandwise `SO(2)` `RoPE` rotation `(I_M ⊗ R_θ)` across `M` multiplicity channels. -/
def applyBandRoPE {M : ℕ}
    (θ : ℝ) (c : Fin M → Fin 2 → ℝ) (m : Fin M) : Fin 2 → ℝ :=
  ropeMat2 θ *ᵥ c m

/-- Multi-channel `ComplexLinear2x2` up-projection `M → N`. -/
def applyComplexUp {M N : ℕ}
    (W_re W_im : Matrix (Fin N) (Fin M) ℝ) (c : Fin M → Fin 2 → ℝ) (n : Fin N) : Fin 2 → ℝ :=
  fun a => ∑ m : Fin M, (complexMat2 (W_re n m) (W_im n m) *ᵥ c m) a

/-- Unitary multiplicity-Hadamard KV cache commutes with `RoPE` and folds offline into `W_UK`. -/
theorem unitary_multiplicity_hadamard_kv_cache_commutes_with_rope_and_folds {M N : ℕ}
    (H_M : Matrix (Fin M) (Fin M) ℝ) (hInv : H_M * H_M = 1)
    (W_re W_im : Matrix (Fin N) (Fin M) ℝ)
    (θ : ℝ) (c : Fin M → Fin 2 → ℝ) :
    let H2_real : Matrix (Fin 2) (Fin 2) ℝ := !![1, 1; 1, -1]
    (applyMultHadamard H_M (applyBandRoPE θ c) =
      applyBandRoPE θ (applyMultHadamard H_M c) ∧
      H2_real * rotGen2 ≠ rotGen2 * H2_real) ∧
    (applyMultHadamard H_M (applyMultHadamard H_M c) = c) ∧
    (applyComplexUp (W_re * H_M) (W_im * H_M) (applyMultHadamard H_M c) =
      applyComplexUp W_re W_im c) := by
  dsimp only
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · ext m a; fin_cases a <;>
      simp only [applyMultHadamard, applyBandRoPE, ropeMat2, Matrix.mulVec, dotProduct,
        Fin.sum_univ_two, Matrix.of_apply]
    · calc
        (∑ k : Fin M, H_M m k * (Real.cos θ * c k 0 + -Real.sin θ * c k 1))
            = ∑ k : Fin M, (Real.cos θ * (H_M m k * c k 0) + -Real.sin θ * (H_M m k * c k 1)) :=
                Finset.sum_congr rfl fun k _ => by ring
        _ = Real.cos θ * (∑ k : Fin M, H_M m k * c k 0) +
              -Real.sin θ * (∑ k : Fin M, H_M m k * c k 1) := by
                rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    · calc
        (∑ k : Fin M, H_M m k * (Real.sin θ * c k 0 + Real.cos θ * c k 1))
            = ∑ k : Fin M, (Real.sin θ * (H_M m k * c k 0) + Real.cos θ * (H_M m k * c k 1)) :=
                Finset.sum_congr rfl fun k _ => by ring
        _ = Real.sin θ * (∑ k : Fin M, H_M m k * c k 0) +
              Real.cos θ * (∑ k : Fin M, H_M m k * c k 1) := by
                rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  · intro heq
    have h00 := congr_fun (congr_fun heq 0) 0
    simp [rotGen2, Matrix.mul_apply, Fin.sum_univ_two] at h00
    norm_num at h00
  · ext m a; unfold applyMultHadamard
    calc
      (∑ k : Fin M, H_M m k * (∑ j : Fin M, H_M k j * c j a))
          = ∑ k : Fin M, ∑ j : Fin M, (H_M m k * H_M k j) * c j a := by
              refine Finset.sum_congr rfl fun k _ => ?_
              rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => by ring
      _ = ∑ j : Fin M, (∑ k : Fin M, H_M m k * H_M k j) * c j a := by
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun j _ => (Finset.sum_mul _ _ _).symm
      _ = ∑ j : Fin M, (H_M * H_M) m j * c j a := rfl
      _ = c m a := by rw [hInv]; simp [Matrix.one_apply]
  · have hfold : ∀ (W : Matrix (Fin N) (Fin M) ℝ) (n : Fin N) (idx : Fin 2),
        (∑ m : Fin M, (W * H_M) n m * (∑ k : Fin M, H_M m k * c k idx)) =
          ∑ m : Fin M, W n m * c m idx := by
      intro W n idx
      change ((W * H_M) *ᵥ (H_M *ᵥ fun k => c k idx)) n = (W *ᵥ fun m => c m idx) n
      rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, hInv, Matrix.mul_one]
    ext n a; fin_cases a <;>
      simp only [applyComplexUp, applyMultHadamard, complexMat2,
        Matrix.mulVec, dotProduct, Fin.sum_univ_two, Matrix.of_apply]
    · calc
        (∑ m : Fin M, ((W_re * H_M) n m * (∑ k : Fin M, H_M m k * c k 0) +
            -(W_im * H_M) n m * (∑ k : Fin M, H_M m k * c k 1)))
            = (∑ m : Fin M, (W_re * H_M) n m * (∑ k : Fin M, H_M m k * c k 0)) -
              (∑ m : Fin M, (W_im * H_M) n m * (∑ k : Fin M, H_M m k * c k 1)) := by
                rw [← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl fun m _ => by ring
        _ = (∑ m : Fin M, W_re n m * c m 0) - (∑ m : Fin M, W_im n m * c m 1) := by
              rw [hfold W_re n 0, hfold W_im n 1]
        _ = ∑ m : Fin M, (W_re n m * c m 0 + -W_im n m * c m 1) := by
              rw [← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl fun m _ => by ring
    · calc
        (∑ m : Fin M, ((W_im * H_M) n m * (∑ k : Fin M, H_M m k * c k 0) +
            (W_re * H_M) n m * (∑ k : Fin M, H_M m k * c k 1)))
            = (∑ m : Fin M, (W_im * H_M) n m * (∑ k : Fin M, H_M m k * c k 0)) +
              (∑ m : Fin M, (W_re * H_M) n m * (∑ k : Fin M, H_M m k * c k 1)) :=
                Finset.sum_add_distrib
        _ = (∑ m : Fin M, W_im n m * c m 0) + (∑ m : Fin M, W_re n m * c m 1) := by
              rw [hfold W_im n 0, hfold W_re n 1]
        _ = ∑ m : Fin M, (W_im n m * c m 0 + W_re n m * c m 1) := Finset.sum_add_distrib.symm

end

end Conserver
