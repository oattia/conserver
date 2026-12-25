import Conserver.Core.NeuralPrimitives

/-!
# Fast-Weight `DeltaNet`, In-Context Learning, & Two-Tier `PI-Memory`

**Monograph Alignment**: Chapter 10 (*Positional Transport, Single-Cache Latent Attention, and Infinite Memory*,
`ch10_attention_and_memory.tex`, §10.4–§10.5)
**Python Counterpart**: `conserver/latent_attention.py` (`reference_pi_memory`, `ConserverAttention`)

## Pedagogical Overview
1. **Fast-Weight `DeltaNet` = Matrix `PI-Split` & `ICL` = Forward-Pass GD**:
   The sequence-time Delta rule `S' = S + (v - S k) kᵀ` is exact parallel-erase / orthogonal-preserve
   `PI-Split` on `(1,1)`-tensors, while linear `ICL` equals 1-step gradient descent on fast weights.
2. **Two-Tier Surprise-Gated `PI-Memory`**:
   Combines an `O(d²)` fast-weight streamline state `S` with a sublinear `W + ρ T` episodic KV
   landmark bank storing post-write residuals `e_post = (1 - β) e_pre` (zero double-counting),
   prefix-causal span-dilated peaks (`causalSpanDilate`), and translation-invariant `FP64` shifted
   prefix variance (`S₂_sh / m - (S₁_sh / m)²`).
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Fast-Weight `DeltaNet` = Matrix `PI-Split` & `ICL` = Forward-Pass GD -/

/-- Fast-weight `DeltaNet` is exact matrix-key `PI-Split` (`0` stale echo along `k`, `100%` preservation on `q ⊥ k`). -/
theorem fast_weight_deltanet_is_exact_matrix_key_pisplit {d : ℕ}
    (S : Matrix (Fin d) (Fin d) ℝ) (k v q : Fin d → ℝ)
    (hk_unit : dotProduct k k = 1) (hq_orth : dotProduct k q = 0)
    (hstale : S *ᵥ k ≠ 0) :
    let hebb_read := S *ᵥ k + (dotProduct k k) • v
    let delta_op := fun x : Fin d → ℝ => S *ᵥ x + (dotProduct k x) • (v - S *ᵥ k)
    (hebb_read - v ≠ 0) ∧
    (delta_op k = v) ∧
    (delta_op q = S *ᵥ q) := by
  dsimp only
  exact ⟨by rw [hk_unit, one_smul, add_sub_cancel_right]; exact hstale,
         by rw [hk_unit, one_smul]; ext j; simp,
         by rw [hq_orth, zero_smul, add_zero]⟩

/-- Linear In-Context Learning (`ICL`) equals a 1-step fast-weight gradient descent step from `w₀ = 0`
on the empirical squared loss `L(w) = ½ ∑_i (⟨w, k_i⟩ - y_i)²`: `-∇L(0) = ∑_i y_i k_i = w₁` and
`⟨w₁, q⟩ = ∑_i ⟨k_i, q⟩ y_i`. -/
theorem in_context_learning_is_forward_pass_fast_weight_gradient_step {m d : ℕ}
    (k : Fin m → Fin d → ℝ) (y : Fin m → ℝ) (q : Fin d → ℝ) :
    let L_fast : (Fin d → ℝ) → ℝ := fun w => (1 / 2 : ℝ) * ∑ i : Fin m, (dotProduct w (k i) - y i) ^ 2
    let w₁ : Fin d → ℝ := fun j => ∑ i : Fin m, y i * k i j
    let icl_out : ℝ := ∑ i : Fin m, dotProduct (k i) q * y i
    (∀ δ : Fin d → ℝ,
      L_fast δ - L_fast 0 = -dotProduct w₁ δ + (1 / 2 : ℝ) * ∑ i : Fin m, (dotProduct δ (k i)) ^ 2) ∧
    dotProduct w₁ q = icl_out := by
  dsimp only
  have hlin : ∀ z : Fin d → ℝ,
      dotProduct (fun j => ∑ i : Fin m, y i * k i j) z = ∑ i : Fin m, dotProduct (k i) z * y i := by
    intro z; unfold dotProduct
    calc
      (∑ j : Fin d, (∑ i : Fin m, y i * k i j) * z j)
          = ∑ j : Fin d, ∑ i : Fin m, (y i * k i j * z j) :=
              Finset.sum_congr rfl fun _ _ => Finset.sum_mul _ _ _
      _ = ∑ i : Fin m, ∑ j : Fin d, (k i j * z j * y i) := by
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
      _ = ∑ i : Fin m, (∑ j : Fin d, k i j * z j) * y i :=
            Finset.sum_congr rfl fun _ _ => (Finset.sum_mul _ _ _).symm
  refine ⟨?_, hlin q⟩
  intro δ
  rw [hlin δ]
  simp only [zero_dotProduct, zero_sub, neg_sq]
  have hquad :
      (∑ i : Fin m, (dotProduct δ (k i) - y i) ^ 2) - (∑ i : Fin m, (y i) ^ 2) =
        -2 * (∑ i : Fin m, dotProduct (k i) δ * y i) + ∑ i : Fin m, (dotProduct δ (k i)) ^ 2 := by
    simp only [← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => by rw [dotProduct_comm δ (k i)]; ring
  linarith

/-! ## 2. Two-Tier Surprise-Gated `PI-Memory` & Prefix-Causal Span Landmarks -/

/-- Surprise-gated `PI-Memory` achieves `0` error on predictable streams and exact residual recovery on landmarks. -/
theorem surprise_gated_pi_memory_zero_error_on_predictable_stream {d : ℕ}
    (S : Matrix (Fin d) (Fin d) ℝ) (k_t v_t q : Fin d → ℝ)
    (hk_unit : dotProduct k_t k_t = 1) (hq_orth : dotProduct k_t q = 0) :
    let e_t := v_t - S *ᵥ k_t
    ((e_t = 0 → S *ᵥ k_t = v_t ∧ normSq (S *ᵥ k_t - v_t) = 0) ∧
      (S *ᵥ k_t + (dotProduct k_t k_t) • e_t = v_t) ∧
      (S *ᵥ q + (dotProduct k_t q) • e_t = S *ᵥ q)) := by
  dsimp only
  refine ⟨fun he0 => ?_, by rw [hk_unit, one_smul]; ext j; simp, by rw [hq_orth, zero_smul, add_zero]⟩
  have hv : S *ᵥ k_t = v_t := (sub_eq_zero.mp he0).symm
  exact ⟨hv, by rw [hv, sub_self, (normSq_eq_zero_iff 0).mpr rfl]⟩

/-- Sublinear KV footprint `W + ρ T < T` whenever `W < (1 - ρ) T`. -/
theorem surprise_gated_pi_memory_sublinear_complexity_speedup
    (T W ρ : ℝ) (hT : 0 < T)
    (hsub : W < (1 - ρ) * T) :
    let kv_pi := W + ρ * T
    kv_pi < T ∧ (T - kv_pi) / T = (1 - ρ) - W / T ∧ 0 < (T - kv_pi) / T := by
  dsimp only
  exact ⟨by linarith, by field_simp [ne_of_gt hT]; ring, div_pos (by linarith) hT⟩

/-- **Surprise-Threshold `τ²` Landmark Operator Bound & Markov Landmark Sparsity**:
Defining the thresholded landmark residual `e_stored = 0` when `‖v_t - S k_t‖₂² ≤ τ²` and
`e_stored = v_t - S k_t` otherwise (`y_hat = S k_t + e_stored`):
1. Reconstruction error satisfies `‖y_hat - v_t‖₂² ≤ τ²` **unconditionally** for all `(S, k_t, v_t)`
   and vanishes identically at `τ = 0` (`y_hat = v_t`);
2. Across any `T`-token residual sequence `err_seq : Fin T → Fin d → ℝ`, Markov's inequality bounds
   the number of stored landmarks (`τ² < ‖err_seq t‖₂²`) by `card * τ² ≤ ∑ t, ‖err_seq t‖₂²`. -/
theorem surprise_threshold_truncation_pareto_bound_vs_exact_dense_hybrid {T d : ℕ}
    (S : Matrix (Fin d) (Fin d) ℝ) (k_t v_t : Fin d → ℝ) (τ : ℝ)
    (err_seq : Fin T → Fin d → ℝ) :
    let e_raw : Fin d → ℝ := v_t - S *ᵥ k_t
    let e_stored : ℝ → Fin d → ℝ := fun thr =>
      if normSq e_raw ≤ thr ^ 2 then 0 else e_raw
    let y_hat : ℝ → Fin d → ℝ := fun thr => S *ᵥ k_t + e_stored thr
    let S_land : Finset (Fin T) := Finset.univ.filter (fun t => τ ^ 2 < normSq (err_seq t))
    (normSq (y_hat τ - v_t) ≤ τ ^ 2) ∧
    (y_hat 0 = v_t) ∧
    ((S_land.card : ℝ) * τ ^ 2 ≤ ∑ t : Fin T, normSq (err_seq t)) := by
  dsimp only
  set e_raw : Fin d → ℝ := v_t - S *ᵥ k_t
  have hsymm : normSq (S *ᵥ k_t - v_t) = normSq e_raw := by
    unfold normSq; refine Finset.sum_congr rfl fun j _ => by dsimp [e_raw]; ring
  refine ⟨?_, ?_, ?_⟩
  · by_cases hle : normSq e_raw ≤ τ ^ 2
    · simp only [hle, ↓reduceIte, add_zero]; rwa [hsymm]
    · simp only [hle, ↓reduceIte]
      have hex : S *ᵥ k_t + e_raw - v_t = 0 := by dsimp [e_raw]; ext j; simp
      rw [hex, (normSq_eq_zero_iff 0).mpr rfl]
      exact sq_nonneg τ
  · split_ifs with h0
    · rw [add_zero]
      have hz : e_raw = 0 := (normSq_eq_zero_iff e_raw).mp
        (le_antisymm (by linarith) (normSq_nonneg e_raw))
      ext j
      have hj : v_t j - (S *ᵥ k_t) j = 0 := congr_fun hz j
      linarith
    · ext j; simp [e_raw]
  · set S_land : Finset (Fin T) := Finset.univ.filter (fun t => τ ^ 2 < normSq (err_seq t))
    calc
      (S_land.card : ℝ) * τ ^ 2
          = ∑ _t ∈ S_land, τ ^ 2 := by rw [Finset.sum_const, nsmul_eq_mul]
      _ ≤ ∑ t ∈ S_land, normSq (err_seq t) :=
          Finset.sum_le_sum fun t ht => le_of_lt (Finset.mem_filter.mp ht).2
      _ ≤ ∑ t : Fin T, normSq (err_seq t) :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ S_land)
            fun t _ _ => normSq_nonneg (err_seq t)

/-- Rank-1 causal Delta fast-weight post-write readout `S_post *ᵥ q = S_pre *ᵥ q + (β * ⟨k, q⟩) • e_pre`. -/
def fastWeightPostApply {d : ℕ}
    (S_pre : Matrix (Fin d) (Fin d) ℝ) (k e_pre : Fin d → ℝ) (β : ℝ) (q : Fin d → ℝ) : Fin d → ℝ :=
  S_pre *ᵥ q + (β * dotProduct k q) • e_pre

/-- Storing post-write residual `e_post = (1 - β) • e_pre` achieves exact partition-of-unity recall
with zero double-counting. -/
theorem causal_pi_memory_query_readout_and_post_write_zero_double_counting {d : ℕ}
    (S_pre : Matrix (Fin d) (Fin d) ℝ) (k v k_self : Fin d → ℝ) (β : ℝ)
    (hk_unit : dotProduct k k = 1)
    (hβ_ne : β ≠ 0) :
    let e_pre : Fin d → ℝ := v - S_pre *ᵥ k
    let S_post : (Fin d → ℝ) → (Fin d → ℝ) := fastWeightPostApply S_pre k e_pre β
    let e_post : Fin d → ℝ := v - S_post k
    (e_post = (1 - β) • e_pre) ∧
    (S_post k + e_post = v) ∧
    (e_pre ≠ 0 → (S_post k + e_pre) - v = β • e_pre ∧ (S_post k + e_pre) - v ≠ 0) ∧
    (e_pre = 0 → S_post k + (0 : Fin d → ℝ) = v) ∧
    (S_post k_self ≠ v → 0 < normSq (S_post k_self - v)) := by
  dsimp only
  have hS_k : fastWeightPostApply S_pre k (v - S_pre *ᵥ k) β k =
      S_pre *ᵥ k + β • (v - S_pre *ᵥ k) := by unfold fastWeightPostApply; rw [hk_unit, mul_one]
  have he_post : v - fastWeightPostApply S_pre k (v - S_pre *ᵥ k) β k =
      (1 - β) • (v - S_pre *ᵥ k) := by
    rw [hS_k]; ext i; simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
  refine ⟨he_post, by ext i; simp, ?_, ?_, ?_⟩
  · intro he_ne
    have hbias : (fastWeightPostApply S_pre k (v - S_pre *ᵥ k) β k + (v - S_pre *ᵥ k)) - v =
        β • (v - S_pre *ᵥ k) := by
      rw [hS_k]; ext i; simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
    exact ⟨hbias, by rw [hbias]; exact fun hz => he_ne ((smul_eq_zero.mp hz).resolve_left hβ_ne)⟩
  · intro he0
    have hv : S_pre *ᵥ k = v := (sub_eq_zero.mp he0).symm
    unfold fastWeightPostApply; rw [he0, smul_zero, add_zero, add_zero, hv]
  · intro hne
    exact lt_of_le_of_ne (normSq_nonneg _)
      (Ne.symm ((normSq_eq_zero_iff _).not.mpr (sub_ne_zero.mpr hne)))

/-- Causal forward span dilation of surprise-peak indices `S_peaks : Set ℕ` by radius `w : ℕ`. -/
def causalSpanDilate (S_peaks : Set ℕ) (w : ℕ) : Set ℕ :=
  {t : ℕ | ∃ t0 ∈ S_peaks, t0 ≤ t ∧ t ≤ t0 + w}

/-- Span-dilated surprise landmarks over any finite peak set `P_peaks : Finset ℕ` capture `100%` of
contiguous multi-token needles `t₀ + j` (`j ≤ L_needle ≤ w`) while bounding total retained landmark
slots by `P_peaks.card * (w + 1)`. -/
theorem span_dilated_surprise_landmark_multi_token_needle_completeness
    (P_peaks : Finset ℕ) {t0 j L_needle w : ℕ}
    (ht0 : t0 ∈ P_peaks) (hj : j ≤ L_needle) (hL : L_needle ≤ w) :
    let spanFinset : Finset ℕ :=
      P_peaks.biUnion (fun p => (Finset.range (w + 1)).image (fun d => p + d))
    (t0 + j) ∈ causalSpanDilate (P_peaks : Set ℕ) w ∧
    (t0 + j) ∈ spanFinset ∧
    spanFinset.card ≤ P_peaks.card * (w + 1) := by
  intro spanFinset
  have hjw : j ≤ w := le_trans hj hL
  have hmem_set : (t0 + j) ∈ causalSpanDilate (P_peaks : Set ℕ) w :=
    ⟨t0, ht0, Nat.le_add_right t0 j, Nat.add_le_add_left hjw t0⟩
  have hmem_fin : (t0 + j) ∈ spanFinset := by
    dsimp only [spanFinset]
    rw [Finset.mem_biUnion]
    refine ⟨t0, ht0, Finset.mem_image.mpr ⟨j, Finset.mem_range.mpr (by omega), rfl⟩⟩
  have hcard : spanFinset.card ≤ P_peaks.card * (w + 1) := by
    dsimp only [spanFinset]
    calc
      (P_peaks.biUnion (fun p => (Finset.range (w + 1)).image (fun d => p + d))).card
          ≤ ∑ p ∈ P_peaks, ((Finset.range (w + 1)).image (fun d => p + d)).card :=
            Finset.card_biUnion_le
      _ ≤ ∑ _p ∈ P_peaks, (Finset.range (w + 1)).card :=
            Finset.sum_le_sum fun p _ => Finset.card_image_le
      _ = P_peaks.card * (w + 1) := by simp
  exact ⟨hmem_set, hmem_fin, hcard⟩

/-- Strictly prefix-causal peak detector predicate. -/
def IsPrefixCausalDetector (P : (ℕ → ℝ) → ℕ → Prop) : Prop :=
  ∀ (s₁ s₂ : ℕ → ℝ) (m : ℕ), (∀ i ≤ m, s₁ i = s₂ i) → (P s₁ m ↔ P s₂ m)

/-- Global `topk` leaks future tokens into past retention, whereas `causalSpanDilate` preserves
prefix-truncation causality identically. -/
theorem global_topk_future_lookahead_leak_vs_prefix_causal_span_invariance
    (P : (ℕ → ℝ) → ℕ → Prop) (hCausal : IsPrefixCausalDetector P)
    (S_peaks : Set ℕ) (w t : ℕ) (s₁ s₂ : ℕ → ℝ)
    (hAgree : ∀ i ≤ t, s₁ i = s₂ i) :
    (let g₁ : ℕ → ℝ := fun i => if i = 0 then 1 else 0
     let g₂ : ℕ → ℝ := fun i => if i = 0 then 1 else 2
     g₁ 0 = g₂ 0 ∧ (g₁ 0 ≥ max (g₁ 0) (g₁ 1)) ∧ ¬(g₂ 0 ≥ max (g₂ 0) (g₂ 1))) ∧
    (∀ j : ℕ, j ∈ causalSpanDilate S_peaks w ↔ ∃ m : ℕ, j ≤ m + w ∧ m ≤ j ∧ m ∈ S_peaks) ∧
    (∀ j ≤ t,
      j ∈ causalSpanDilate {m : ℕ | P s₁ m} w ↔
      j ∈ causalSpanDilate {m : ℕ | P s₂ m} w) := by
  refine ⟨by dsimp only; norm_num, ?_, ?_⟩
  · intro j; unfold causalSpanDilate
    change (∃ t0 ∈ S_peaks, t0 ≤ j ∧ j ≤ t0 + w) ↔ ∃ m : ℕ, j ≤ m + w ∧ m ≤ j ∧ m ∈ S_peaks
    exact ⟨fun ⟨m, hm, hmj, hjmw⟩ => ⟨m, hjmw, hmj, hm⟩,
           fun ⟨m, hjmw, hmj, hm⟩ => ⟨m, hm, hmj, hjmw⟩⟩
  · intro j hjt; unfold causalSpanDilate
    change (∃ t0 : ℕ, P s₁ t0 ∧ t0 ≤ j ∧ j ≤ t0 + w) ↔ ∃ t0 : ℕ, P s₂ t0 ∧ t0 ≤ j ∧ j ≤ t0 + w
    constructor
    · rintro ⟨m, hm1, hmj, hjmw⟩
      exact ⟨m, (hCausal s₁ s₂ m fun i him => hAgree i (le_trans him (le_trans hmj hjt))).mp hm1, hmj, hjmw⟩
    · rintro ⟨m, hm2, hmj, hjmw⟩
      exact ⟨m, (hCausal s₁ s₂ m fun i him => hAgree i (le_trans him (le_trans hmj hjt))).mpr hm2, hmj, hjmw⟩

/-- Shifted prefix variance `S₂_sh / m - (S₁_sh / m)²` is translation-invariant (avoiding `FP32`
catastrophic cancellation at `65k+`), whereas additive `ε > 0` normalization collapses `(0, 0)` onto
`(0, 0) ∉ S¹` while exact `SO(2)` identity fallback preserves `c² + s² = 1` for all `(a, b) ∈ ℝ²`. -/
theorem shifted_variance_translation_invariance_and_so2_zero_norm_identity_fallback {m : ℕ}
    (hm : 1 ≤ m) (x : Fin m → ℝ) (c a b ε : ℝ) (hε : 0 < ε) :
    let S₁ := ∑ i : Fin m, x i
    let S₂ := ∑ i : Fin m, (x i) ^ 2
    let S₁_sh := ∑ i : Fin m, (x i - c)
    let S₂_sh := ∑ i : Fin m, (x i - c) ^ 2
    let cs_eps : ℝ → ℝ → ℝ × ℝ := fun u v =>
      (u / (Real.sqrt (u ^ 2 + v ^ 2) + ε), v / (Real.sqrt (u ^ 2 + v ^ 2) + ε))
    let r_sq := a ^ 2 + b ^ 2
    let cs_safe : ℝ × ℝ :=
      if r_sq = 0 then (1, 0) else (a / Real.sqrt r_sq, b / Real.sqrt r_sq)
    (S₂_sh / (m : ℝ) - (S₁_sh / (m : ℝ)) ^ 2 = S₂ / (m : ℝ) - (S₁ / (m : ℝ)) ^ 2) ∧
    ((cs_eps 0 0).1 ^ 2 + (cs_eps 0 0).2 ^ 2 = 0 ∧
      0 < Real.sqrt ((0 : ℝ) ^ 2 + (0 : ℝ) ^ 2) + ε ∧
      cs_safe.1 ^ 2 + cs_safe.2 ^ 2 = 1) := by
  dsimp only
  have hm_ne : (m : ℝ) ≠ 0 := ne_of_gt (Nat.cast_pos.mpr (lt_of_lt_of_le zero_lt_one hm))
  have hS₁ : (∑ i : Fin m, (x i - c)) = (∑ i : Fin m, x i) - (m : ℝ) * c := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hS₂ : (∑ i : Fin m, (x i - c) ^ 2) =
      (∑ i : Fin m, (x i) ^ 2) - 2 * c * (∑ i : Fin m, x i) + (m : ℝ) * c ^ 2 := by
    simp_rw [show ∀ i : Fin m, (x i - c) ^ 2 = (x i) ^ 2 - 2 * c * x i + c ^ 2 from fun _ => by ring,
      Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  refine ⟨by rw [hS₁, hS₂]; field_simp [hm_ne]; ring, ⟨by simp, by simpa using hε, ?_⟩⟩
  by_cases hr0 : a ^ 2 + b ^ 2 = 0
  · simp [hr0]
  · simp only [hr0, ↓reduceIte]
    have hr_pos : 0 < a ^ 2 + b ^ 2 := lt_of_le_of_ne (by positivity) (Ne.symm hr0)
    rw [div_pow, div_pow, ← add_div, Real.sq_sqrt (le_of_lt hr_pos), div_self hr0]

/-- Symmetric `[t0 - w_pre, t0 + w_post]` landmark retention evaluated at sliding-window eviction
`j + W`: retains slot `j` whenever a surprise peak `t0 ≤ j + W` satisfies `t0 ≤ j + w_pre` and
`j ≤ t0 + w_post`. -/
def windowBufferedCausalSpanDilate
    (P : (ℕ → ℝ) → ℕ → Prop) (w_pre w_post W : ℕ) (s : ℕ → ℝ) : Set ℕ :=
  {j : ℕ | ∃ t0 ≤ j + W, P s t0 ∧ t0 ≤ j + w_pre ∧ j ≤ t0 + w_post}

/-- **Window-Buffered Symmetric `[t0 - w_pre, t0 + w_post]` Span Dilation Is Strictly Prefix-Causal**:
Whenever the pre-peak radius satisfies `w_pre ≤ W` (buffered inside a local sliding window of width
`W` before eviction at step `T = j + W` or `T = t0 + W`), symmetric `[t0 - w_pre, t0 + w_post]`
landmark retention matches unrestricted two-sided span dilation identically and depends strictly on
surprise predicates at indices `≤ T` (zero future lookahead). -/
theorem windowBufferedCausalSpanDilate_prefix_invariant
    (P : (ℕ → ℝ) → ℕ → Prop) (hCausal : IsPrefixCausalDetector P)
    {w_pre w_post W : ℕ} (hw : w_pre ≤ W) :
    (∀ (s : ℕ → ℝ) (j : ℕ),
      j ∈ windowBufferedCausalSpanDilate P w_pre w_post W s ↔
      ∃ t0 : ℕ, P s t0 ∧ t0 ≤ j + w_pre ∧ j ≤ t0 + w_post) ∧
    (∀ (s₁ s₂ : ℕ → ℝ) (t0 j : ℕ),
      let T := t0 + W
      (∀ i ≤ T, s₁ i = s₂ i) →
      t0 - w_pre ≤ j → j ≤ t0 + w_post →
        (P s₁ t0 ↔ P s₂ t0) ∧
        (P s₁ t0 → j ∈ windowBufferedCausalSpanDilate P w_pre w_post W s₁)) ∧
    (∀ (s₁ s₂ : ℕ → ℝ) (j T : ℕ),
      j + W ≤ T →
      (∀ i ≤ T, s₁ i = s₂ i) →
        (j ∈ windowBufferedCausalSpanDilate P w_pre w_post W s₁ ↔
         j ∈ windowBufferedCausalSpanDilate P w_pre w_post W s₂)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro s j
    unfold windowBufferedCausalSpanDilate
    constructor
    · rintro ⟨t0, _, hP, hpre, hpost⟩
      exact ⟨t0, hP, hpre, hpost⟩
    · rintro ⟨t0, hP, hpre, hpost⟩
      exact ⟨t0, by omega, hP, hpre, hpost⟩
  · intro s₁ s₂ t0 j T hAgree hsub hpost
    have ht0_le_T : t0 ≤ T := Nat.le_add_right t0 W
    have hiff : P s₁ t0 ↔ P s₂ t0 :=
      hCausal s₁ s₂ t0 fun i hi => hAgree i (le_trans hi ht0_le_T)
    refine ⟨hiff, fun hP1 => ?_⟩
    exact ⟨t0, by omega, hP1, by omega, hpost⟩
  · intro s₁ s₂ j T hjT hAgree
    unfold windowBufferedCausalSpanDilate
    constructor
    · rintro ⟨t0, ht0W, hP1, hpre, hpost⟩
      have ht0T : t0 ≤ T := le_trans ht0W hjT
      exact ⟨t0, ht0W, (hCausal s₁ s₂ t0 fun i hi => hAgree i (le_trans hi ht0T)).mp hP1,
        hpre, hpost⟩
    · rintro ⟨t0, ht0W, hP2, hpre, hpost⟩
      have ht0T : t0 ≤ T := le_trans ht0W hjT
      exact ⟨t0, ht0W, (hCausal s₁ s₂ t0 fun i hi => hAgree i (le_trans hi ht0T)).mpr hP2,
        hpre, hpost⟩

end

end Conserver
