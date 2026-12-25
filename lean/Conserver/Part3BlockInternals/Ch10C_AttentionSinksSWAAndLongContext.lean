import Conserver.Core.NeuralPrimitives

/-!
# Attention Sinks, `SWA:Full` Hybrids, Frozen-KV Loops, & Long-Context Partition Laws

**Monograph Alignment**: Chapter 10 (*Positional Transport, Single-Cache Latent Attention, and Infinite Memory*,
`ch10_attention_and_memory.tex`, §10.4–§10.5) & Chapter 9 (`ch09_epistemic_calibration.tex`, §9.2)
**Python Counterpart**: `conserver/latent_attention.py` (`ConserverAttention`, `safe_sdpa`) &
`conserver/fast_hardware_kernels.py` (`flash_attn_zero_value_sink`)

## Pedagogical Overview
Why do standard Transformers synthesize giant BOS attention sinks (`Xiao et al.`), why do
`SWA:Full` hybrids suffer global highway dilution, and why does uniform `log T` temperature scaling
collapse on needleless prompts?
1. **BOS Nullspace Sink vs. Explicit Zero-Value Helmholtz Sink**: Standard softmax forces convex
   weights `∑ α_i = 1` (`simplex_convex_hull_noop_obstruction`), compelling `Pre-LN` models to park
   massive activations in `ker(W_O W_V)`—which crowds semantic variance on hyperspheres and flips
   under loop curl. Attaching an explicit `v_sink = 0` Helmholtz reservoir restores exact no-ops.
2. **`SWA:Full` Light-Cone, 2-Step Chord Falsification, & Global-Anchor Protection**: Local `SWA(W)`
   has strict light-cone `K * W`; 2-step chords forget global anchors after 2 layers; and
   `anchorProtectedStep` preserves global retrieval monotonically across any `K` `SWA` layers.
3. **Frozen-KV Loops, `H2O` `+log m` Eviction Restitution, & Clamped Horizon Sink**:
   Extensive sink `μ₀ + log(max(1, T / T_train))` preserves exact short-context identity while
   achieving `T`-invariant noise suppression on needleless prompts, and restores `T`-invariant
   needle recall when paired with `+ log T` landmark/multiplicity restitution.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. BOS Nullspace Sinks, Sink Starvation, Semantic Crowding, & `QK-Norm` -/

/-- `Pre-LN` massive-activation BOS nullspace sink gauge (`(W_O W_V) e_sink = 0`). -/
theorem preln_massive_activation_nullspace_sink_gauge {d d_q : ℕ}
    (W_K : Matrix (Fin d_q) (Fin d) ℝ)
    (W_OV : Matrix (Fin d) (Fin d) ℝ)
    (q : Fin d_q → ℝ) (x_sem e_sink : Fin d → ℝ) (M γ Λ : ℝ)
    (hγ : 0 < γ)
    (hkey : dotProduct q (W_K.mulVec e_sink) = γ)
    (hnull : W_OV.mulVec e_sink = 0) :
    let x_bos := x_sem + M • e_sink
    dotProduct q (W_K.mulVec x_bos) = dotProduct q (W_K.mulVec x_sem) + M * γ ∧
    W_OV.mulVec x_bos = W_OV.mulVec x_sem ∧
    ((Λ - dotProduct q (W_K.mulVec x_sem)) / γ < M → Λ < dotProduct q (W_K.mulVec x_bos)) := by
  intro x_bos
  have hlogit : dotProduct q (W_K.mulVec x_bos) = dotProduct q (W_K.mulVec x_sem) + M * γ := by
    dsimp only [x_bos]; rw [Matrix.mulVec_add, Matrix.mulVec_smul, dotProduct_add, dotProduct_smul, smul_eq_mul, hkey]
  have hval : W_OV.mulVec x_bos = W_OV.mulVec x_sem := by
    dsimp only [x_bos]; rw [Matrix.mulVec_add, Matrix.mulVec_smul, hnull, smul_zero, add_zero]
  exact ⟨hlogit, hval, fun hM => by rw [hlogit]; linarith [(div_lt_iff₀ hγ).mp hM]⟩

/-- Simplex convex-hull no-op obstruction (`∑ α_i = 1` cannot output `0` on co-aligned values). -/
theorem simplex_convex_hull_noop_obstruction {W d : ℕ}
    (α : Fin W → ℝ) (v : Fin W → Fin d → ℝ) (w : Fin d → ℝ) (ε : ℝ)
    (hα_nn : ∀ i : Fin W, 0 ≤ α i)
    (hα_sum : ∑ i : Fin W, α i = 1)
    (hε : 0 < ε)
    (hv : ∀ i : Fin W, ε ≤ dotProduct (v i) w) :
    ε ≤ dotProduct (∑ i : Fin W, (α i) • (v i)) w ∧
    (∑ i : Fin W, (α i) • (v i)) ≠ 0 := by
  have hdot : dotProduct (∑ i : Fin W, (α i) • (v i)) w = ∑ i : Fin W, α i * dotProduct (v i) w := by
    rw [sum_dotProduct]; refine Finset.sum_congr rfl fun i _ => by rw [smul_dotProduct, smul_eq_mul]
  have hge : ε ≤ dotProduct (∑ i : Fin W, (α i) • (v i)) w := by
    rw [hdot]
    calc ε = ∑ i : Fin W, α i * ε := by rw [← Finset.sum_mul, hα_sum, one_mul]
      _ ≤ ∑ i : Fin W, α i * dotProduct (v i) w :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hv i) (hα_nn i)
  exact ⟨hge, fun hzero => by rw [hzero, zero_dotProduct] at hge; linarith⟩

/-- Perpendicular `SWA` drift `δ_perp ≠ 0` dilutes post-`RMSNorm` global SNR `‖a_glob‖² / ‖a_glob + δ_perp‖² < 1`. -/
theorem swa_sink_starvation_post_rmsnorm_snr_dilution {d : ℕ}
    (a_glob δ_perp : Fin d → ℝ)
    (ha : a_glob ≠ 0) (hδ : δ_perp ≠ 0)
    (horth : dotProduct a_glob δ_perp = 0) :
    dotProduct (a_glob + δ_perp) a_glob = normSq a_glob ∧
    normSq (a_glob + δ_perp) = normSq a_glob + normSq δ_perp ∧
    normSq a_glob / normSq (a_glob + δ_perp) < 1 ∧
    normSq a_glob / normSq (a_glob + (0 : Fin d → ℝ)) = 1 := by
  have ha_pos : 0 < normSq a_glob :=
    lt_of_le_of_ne (normSq_nonneg a_glob) (Ne.symm ((normSq_eq_zero_iff a_glob).not.mpr ha))
  have hδ_pos : 0 < normSq δ_perp :=
    lt_of_le_of_ne (normSq_nonneg δ_perp) (Ne.symm ((normSq_eq_zero_iff δ_perp).not.mpr hδ))
  have hnum : dotProduct (a_glob + δ_perp) a_glob = normSq a_glob := by
    rw [add_dotProduct, ← normSq_eq_dotProduct, dotProduct_comm δ_perp a_glob, horth, add_zero]
  have hpyth : normSq (a_glob + δ_perp) = normSq a_glob + normSq δ_perp := by
    simpa [one_pow, one_mul, one_smul] using normSq_smul_add_orth a_glob δ_perp 1 1 horth
  exact ⟨hnum, hpyth, (div_lt_one (by linarith)).mpr (by linarith),
    by rw [add_zero, div_self (ne_of_gt ha_pos)]⟩

/-- Zero-value Helmholtz sink `S > 0` restores sub-stochastic exact no-op inside `SWA` windows. -/
theorem zero_value_sink_logit_restores_exact_noop {W d : ℕ}
    (w : Fin W → ℝ) (v : Fin W → Fin d → ℝ) (S V_max : ℝ)
    (hw : ∀ i : Fin W, 0 ≤ w i) (hS : 0 < S)
    (hv_bdd : ∀ (i : Fin W) (j : Fin d), |v i j| ≤ V_max) :
    let Z := ∑ i : Fin W, w i
    let α_sink : Fin W → ℝ := fun i => w i / (S + Z)
    let u_sink : Fin d → ℝ := ∑ i : Fin W, (α_sink i) • (v i)
    (∀ i : Fin W, 0 ≤ α_sink i) ∧
    (∑ i : Fin W, α_sink i) = Z / (S + Z) ∧
    Z / (S + Z) < 1 ∧
    (∀ j : Fin d, |u_sink j| ≤ (Z / (S + Z)) * V_max) ∧
    (∀ (δ : ℝ), 0 < δ → (Z * V_max) / δ < S → ∀ j : Fin d, |u_sink j| < δ) := by
  intro Z α_sink u_sink
  have hZ_nn : 0 ≤ Z := Finset.sum_nonneg fun i _ => hw i
  have hSZ_pos : 0 < S + Z := by linarith
  have hα_nn : ∀ i : Fin W, 0 ≤ α_sink i := fun i => div_nonneg (hw i) (le_of_lt hSZ_pos)
  have hsum : (∑ i : Fin W, α_sink i) = Z / (S + Z) := by dsimp only [α_sink, Z]; rw [← Finset.sum_div]
  have hcoord : ∀ j : Fin d, |u_sink j| ≤ (Z / (S + Z)) * V_max := by
    intro j
    rw [show u_sink j = ∑ i : Fin W, α_sink i * v i j by
          simp [u_sink, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]]
    calc |∑ i : Fin W, α_sink i * v i j|
          ≤ ∑ i : Fin W, |α_sink i * v i j| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ i : Fin W, α_sink i * |v i j| :=
          Finset.sum_congr rfl fun i _ => by rw [abs_mul, abs_of_nonneg (hα_nn i)]
      _ ≤ ∑ i : Fin W, α_sink i * V_max :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hv_bdd i j) (hα_nn i)
      _ = (Z / (S + Z)) * V_max := by rw [← Finset.sum_mul, hsum]
  refine ⟨hα_nn, hsum, (div_lt_one hSZ_pos).mpr (by linarith), hcoord, ?_⟩
  intro δ hδ hS_big j
  have hZV_lt : Z * V_max < S * δ := (div_lt_iff₀ hδ).mp hS_big
  have hδZ_nn : 0 ≤ δ * Z := mul_nonneg (le_of_lt hδ) hZ_nn
  exact lt_of_le_of_lt (hcoord j)
    (by rw [div_mul_eq_mul_div, div_lt_iff₀ hSZ_pos]; linarith)

/-- Allocating squared amplitude `M_sq` to channel `0` on `normSq x = R_sq` crowds semantic variance. -/
theorem hypersphere_massive_activation_crowds_semantic_variance {d : ℕ}
    (x : Fin (d + 1) → ℝ) (R_sq M_sq : ℝ)
    (hsphere : normSq x = R_sq)
    (hmass : (x 0) ^ 2 = M_sq) :
    M_sq ≤ R_sq ∧
    (∑ i : Fin d, (x i.succ) ^ 2) = R_sq - M_sq ∧
    (M_sq = R_sq → ∀ i : Fin d, x i.succ = 0) := by
  have hsplit : normSq x = (x 0) ^ 2 + ∑ i : Fin d, (x i.succ) ^ 2 :=
    Fin.sum_univ_succ fun k => (x k) ^ 2
  have hrem_nn : 0 ≤ ∑ i : Fin d, (x i.succ) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hrem_eq : (∑ i : Fin d, (x i.succ) ^ 2) = R_sq - M_sq := by linarith
  refine ⟨by linarith, hrem_eq, fun hsat i => ?_⟩
  have hsum0 : (∑ j : Fin d, (x j.succ) ^ 2) = 0 := by linarith
  have hi_le := Finset.single_le_sum (fun j _ => sq_nonneg (x j.succ)) (Finset.mem_univ i)
  exact sq_eq_zero_iff.mp (by linarith [sq_nonneg (x i.succ)])

/-- `90°` recurrent curl rotates channel-aligned massive sinks out of channel 0 on Pass 1 and sign-flips them on Pass 2. -/
theorem rotational_loop_flips_and_leaks_channel_sink
    (M : ℝ) (hM : 0 < M) :
    let S := planarRot2D 0 1
    let x₀ : Fin 2 → ℝ := ![M, 0]
    (S x₀) 0 = 0 ∧
    ((S x₀) 1) ^ 2 = M ^ 2 ∧
    0 < ((S x₀) 1) ^ 2 ∧
    (S^[2] x₀) 0 = -M ∧
    (S^[2] x₀) 0 < 0 := by
  intro S x₀
  have hp1_0 : (S x₀) 0 = 0 := by simp [S, x₀, planarRot2D]
  have hp1_1 : (S x₀) 1 = M := by simp [S, x₀, planarRot2D]
  have hp2_0 : (S^[2] x₀) 0 = -M := by simp [Function.iterate_succ_apply', S, x₀, planarRot2D]
  exact ⟨hp1_0, by rw [hp1_1], by rw [hp1_1]; exact sq_pos_of_pos hM, hp2_0, by linarith⟩

/-- `QK-Norm` bounds `(⟨q, k⟩)² ≤ C⁴` and guarantees a strictly positive softmax floor. -/
theorem qknorm_uniform_logit_bound_and_attention_floor {d n : ℕ}
    (q k : Fin d → ℝ) (γ C B : ℝ)
    (hq : normSq q ≤ C ^ 2) (hk : normSq k ≤ C ^ 2)
    (z : Fin (n + 1) → ℝ) (hz : ∀ j : Fin (n + 1), -B ≤ z j ∧ z j ≤ B)
    (i : Fin (n + 1)) :
    dotProduct (γ • q) (γ • k) = γ ^ 2 * dotProduct q k ∧
    (dotProduct q k) ^ 2 ≤ C ^ 4 ∧
    1 / (((n : ℝ) + 1) * Real.exp (2 * B)) ≤
      Real.exp (z i) / ∑ j : Fin (n + 1), Real.exp (z j) ∧
    0 < 1 / (((n : ℝ) + 1) * Real.exp (2 * B)) := by
  have hbilin : dotProduct (γ • q) (γ • k) = γ ^ 2 * dotProduct q k := by
    rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]; ring
  have hcs : (dotProduct q k) ^ 2 ≤ C ^ 4 := by
    calc (dotProduct q k) ^ 2 ≤ normSq q * normSq k := cauchy_schwarz_fin q k
      _ ≤ C ^ 2 * C ^ 2 := mul_le_mul hq hk (normSq_nonneg k) (sq_nonneg C)
      _ = C ^ 4 := by ring
  have hn1_pos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  have hexp2B_pos : 0 < Real.exp (2 * B) := Real.exp_pos _
  have hden_pos : 0 < ∑ j : Fin (n + 1), Real.exp (z j) :=
    Finset.sum_pos (fun j _ => Real.exp_pos (z j)) Finset.univ_nonempty
  have hnum_ge : Real.exp (-B) ≤ Real.exp (z i) := Real.exp_le_exp.mpr (hz i).1
  have hden_le : (∑ j : Fin (n + 1), Real.exp (z j)) ≤ ((n : ℝ) + 1) * Real.exp B := by
    calc (∑ j : Fin (n + 1), Real.exp (z j)) ≤ ∑ _j : Fin (n + 1), Real.exp B :=
          Finset.sum_le_sum fun j _ => Real.exp_le_exp.mpr (hz j).2
      _ = ((n : ℝ) + 1) * Real.exp B := by simp [Finset.sum_const, Fintype.card_fin, nsmul_eq_mul]
  have hfloor : 1 / (((n : ℝ) + 1) * Real.exp (2 * B)) ≤
      Real.exp (z i) / ∑ j : Fin (n + 1), Real.exp (z j) := by
    rw [div_le_div_iff₀ (mul_pos hn1_pos hexp2B_pos) hden_pos]
    have hexp_prod : Real.exp B * Real.exp (-B) = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    have hexp_2B : Real.exp (2 * B) = Real.exp B * Real.exp B := by rw [← Real.exp_add]; ring_nf
    calc 1 * ∑ j : Fin (n + 1), Real.exp (z j) ≤ ((n : ℝ) + 1) * Real.exp B := by linarith
      _ = ((n : ℝ) + 1) * Real.exp B * (Real.exp B * Real.exp (-B)) := by rw [hexp_prod, mul_one]
      _ = (((n : ℝ) + 1) * Real.exp (2 * B)) * Real.exp (-B) := by rw [hexp_2B]; ring
      _ ≤ ((n : ℝ) + 1) * Real.exp (2 * B) * Real.exp (z i) :=
          mul_le_mul_of_nonneg_left hnum_ge (le_of_lt (mul_pos hn1_pos hexp2B_pos))
      _ = Real.exp (z i) * (((n : ℝ) + 1) * Real.exp (2 * B)) := mul_comm _ _
  exact ⟨hbilin, hcs, hfloor, div_pos zero_lt_one (mul_pos hn1_pos hexp2B_pos)⟩

/-! ## 2. `SWA:Full` Light-Cones, Global-Anchor Protection, & Frozen-KV Loops -/

/-- Causal sliding-window operator predicate of window width `W`. -/
def IsCausalSWA {V : Type*} (W : ℕ) (F : (ℕ → V) → (ℕ → V)) : Prop :=
  ∀ x y : ℕ → V, ∀ t : ℕ,
    (∀ s : ℕ, s ≤ t → t ≤ s + W → x s = y s) → F x t = F y t

/-- Left-fold composition of `K` sequence layers. -/
def composeSeqLayers {V : Type*} : (ℕ → (ℕ → V) → (ℕ → V)) → ℕ → (ℕ → V) → (ℕ → V)
  | _, 0, x => x
  | layers, k + 1, x => layers k (composeSeqLayers layers k x)

/-- Stacking `K` `SWA(W)` layers has exact causal light-cone `K * W`. -/
theorem swa_causal_receptive_field_induction {V : Type*}
    (W : ℕ) (layers : ℕ → (ℕ → V) → (ℕ → V))
    (hSWA : ∀ k : ℕ, IsCausalSWA W (layers k)) :
    ∀ K : ℕ, IsCausalSWA (K * W) (composeSeqLayers layers K) := by
  intro K; induction K with
  | zero => intro x y t hxy; exact hxy t (le_refl t) (by simp)
  | succ k ih =>
    intro x y t hxy; simp only [composeSeqLayers]
    apply hSWA k _ _ t; intro s hs_le ht_le
    apply ih x y s; intro u hu_le hs_u
    have hmul : (k + 1) * W = k * W + W := Nat.succ_mul k W
    exact hxy u (le_trans hu_le hs_le) (by omega)

/-- Zero sensitivity to distant tokens `p + K * W < t` across `K` stacked `SWA(W)` layers. -/
theorem swa_desert_zero_distant_sensitivity {V : Type*}
    (W K p t : ℕ) (layers : ℕ → (ℕ → V) → (ℕ → V))
    (hSWA : ∀ k : ℕ, IsCausalSWA W (layers k))
    (hdist : p + K * W < t)
    (x y : ℕ → V) (h_agree_elsewhere : ∀ s : ℕ, s ≠ p → x s = y s) :
    composeSeqLayers layers K x t = composeSeqLayers layers K y t :=
  swa_causal_receptive_field_induction W layers hSWA K x y t fun s _ _ =>
    h_agree_elsewhere s (by omega)

/-- Post-anchor trajectory `h₀ + u_glob + ∑_{j < k} u_swa j`. -/
def swaPostAnchorTrajectory {d : ℕ}
    (h₀ u_glob : Fin d → ℝ) (u_swa : ℕ → Fin d → ℝ) : ℕ → Fin d → ℝ
  | 0 => h₀ + u_glob
  | k + 1 => swaPostAnchorTrajectory h₀ u_glob u_swa k + u_swa k

/-- 2-step finite-difference chords forget `u_glob` completely after 2 `SWA` layers. -/
theorem two_step_chord_forgets_global_anchor {d : ℕ}
    (h₀ u_glob₁ u_glob₂ : Fin d → ℝ) (u_swa : ℕ → Fin d → ℝ) (k : ℕ) :
    swaPostAnchorTrajectory h₀ u_glob₁ u_swa (k + 2) -
      swaPostAnchorTrajectory h₀ u_glob₁ u_swa k =
        u_swa k + u_swa (k + 1) ∧
    swaPostAnchorTrajectory h₀ u_glob₁ u_swa (k + 2) -
      swaPostAnchorTrajectory h₀ u_glob₁ u_swa k =
    swaPostAnchorTrajectory h₀ u_glob₂ u_swa (k + 2) -
      swaPostAnchorTrajectory h₀ u_glob₂ u_swa k := by
  have htel : ∀ ug : Fin d → ℝ,
      swaPostAnchorTrajectory h₀ ug u_swa (k + 2) -
        swaPostAnchorTrajectory h₀ ug u_swa k = u_swa k + u_swa (k + 1) := by
    intro ug; simp only [swaPostAnchorTrajectory]; ext i; simp only [Pi.sub_apply, Pi.add_apply]; ring
  exact ⟨htel u_glob₁, by rw [htel u_glob₁, htel u_glob₂]⟩

/-- Global-anchor non-erasure step `h + u - (μ * min 0 ⟨u, â⟩) • â`. -/
def anchorProtectedStep {d : ℕ} (μ : ℝ) (a_hat h u : Fin d → ℝ) : Fin d → ℝ :=
  h + u - (μ * min 0 (dotProduct u a_hat)) • a_hat

/-- Multi-step trajectory under `anchorProtectedStep`. -/
def anchorProtectedTrajectory {d : ℕ}
    (μ : ℝ) (a_hat h_init : Fin d → ℝ) (u_swa : ℕ → Fin d → ℝ) : ℕ → Fin d → ℝ
  | 0 => h_init
  | k + 1 => anchorProtectedStep μ a_hat (anchorProtectedTrajectory μ a_hat h_init u_swa k) (u_swa k)

/-- Global-anchor projection is monotonically non-decreasing across any `K` `SWA` layers (`μ = 1`). -/
theorem global_anchor_monotone_across_any_K_swa_layers {d : ℕ}
    (a_hat h_init : Fin d → ℝ) (u_swa : ℕ → Fin d → ℝ)
    (ha_unit : dotProduct a_hat a_hat = 1) :
    (∀ K : ℕ, dotProduct h_init a_hat ≤
      dotProduct (anchorProtectedTrajectory 1 a_hat h_init u_swa K) a_hat) ∧
    (∀ (μ : ℝ) (h u w : Fin d → ℝ), dotProduct w a_hat = 0 →
      dotProduct (anchorProtectedStep μ a_hat h u) w = dotProduct (h + u) w) ∧
    (∀ (μ : ℝ) (h u : Fin d → ℝ), 0 < μ → dotProduct u a_hat < 0 →
      dotProduct (h + u) a_hat < dotProduct (anchorProtectedStep μ a_hat h u) a_hat) := by
  have hdot_step : ∀ (μ : ℝ) (h u : Fin d → ℝ),
      dotProduct (anchorProtectedStep μ a_hat h u) a_hat =
        dotProduct h a_hat + dotProduct u a_hat - μ * min 0 (dotProduct u a_hat) := by
    intro μ h u
    simp only [anchorProtectedStep, sub_dotProduct, add_dotProduct, smul_dotProduct, smul_eq_mul, ha_unit]; ring
  refine ⟨?_, ?_, ?_⟩
  · intro K; induction K with
    | zero => exact le_refl _
    | succ k ih =>
      simp only [anchorProtectedTrajectory]; rw [hdot_step 1 _ (u_swa k)]
      linarith [min_le_right 0 (dotProduct (u_swa k) a_hat)]
  · intro μ h u w hw_orth
    have hwa : dotProduct a_hat w = 0 := by rw [dotProduct_comm]; exact hw_orth
    simp only [anchorProtectedStep, sub_dotProduct, smul_dotProduct, smul_eq_mul, hwa]; ring
  · intro μ h u hμ hu_neg
    rw [hdot_step μ h u, min_eq_right (le_of_lt hu_neg), add_dotProduct]
    linarith [mul_neg_of_pos_of_neg hμ hu_neg]

/-- Pythagorean SNR dilution of global highway signal by orthogonal local `SWA` echo. -/
theorem swa_global_highway_pythagorean_snr {d : ℕ}
    (s_glob e_loc : Fin d → ℝ)
    (horth : dotProduct s_glob e_loc = 0) :
    normSq (s_glob + e_loc) = normSq s_glob + normSq e_loc ∧
    (e_loc ≠ 0 → normSq s_glob < normSq (s_glob + e_loc)) ∧
    (normSq (s_glob + e_loc) = normSq s_glob ↔ e_loc = 0) := by
  have hpyth : normSq (s_glob + e_loc) = normSq s_glob + normSq e_loc := by
    simpa [one_pow, one_mul, one_smul] using normSq_smul_add_orth s_glob e_loc 1 1 horth
  refine ⟨hpyth, fun hne => ?_, ?_⟩
  · rw [hpyth]
    linarith [lt_of_le_of_ne (normSq_nonneg e_loc) (Ne.symm ((normSq_eq_zero_iff e_loc).not.mpr hne))]
  · rw [hpyth]
    exact ⟨fun hEq => (normSq_eq_zero_iff e_loc).mp (by linarith),
           fun hz => by rw [hz, (normSq_eq_zero_iff 0).mpr rfl]; ring⟩

/-- Full-KV orthogonal co-rotation preserves `⟨R^[r] q₀, R^[r] k₀⟩ = ⟨q₀, k₀⟩`. -/
theorem full_kv_orthogonal_corotation_invariance {d : ℕ}
    (R : Matrix (Fin d) (Fin d) ℝ)
    (hOrth : R.transpose * R = 1)
    (r : ℕ) (q₀ k₀ : Fin d → ℝ) :
    dotProduct ((R.mulVec)^[r] q₀) ((R.mulVec)^[r] k₀) = dotProduct q₀ k₀ := by
  have h1 : ∀ u v : Fin d → ℝ, dotProduct (R.mulVec u) (R.mulVec v) = dotProduct u v := fun u v => by
    rw [Matrix.dotProduct_mulVec, Matrix.vecMul_mulVec, hOrth, Matrix.vecMul_one]
  induction r generalizing q₀ k₀ with
  | zero => simp
  | succ n ih => rw [Function.iterate_succ_apply, Function.iterate_succ_apply, ih, h1]

/-- Pass-1 Frozen-KV under `90°` swirl reverses positive logits on Pass 2 (`⟨S^[2] q₀, k₀⟩ = -⟨q₀, k₀⟩ < 0`). -/
theorem frozen_kv_broken_corotation_sign_reversal
    (q₀ k₀ : Fin 2 → ℝ) (hpos : 0 < dotProduct q₀ k₀) :
    let S := planarRot2D 0 1
    dotProduct (S^[2] q₀) (S^[2] k₀) = dotProduct q₀ k₀ ∧
    dotProduct (S^[2] q₀) k₀ = -dotProduct q₀ k₀ ∧
    dotProduct (S^[2] q₀) k₀ < 0 := by
  intro S
  have hS2 : ∀ v : Fin 2 → ℝ, S^[2] v = -v := fun v => by
    simp only [Function.iterate_succ_apply', Function.iterate_zero_apply, S]
    rw [planarRot2D_comp]; ext i; fin_cases i <;> simp [planarRot2D]
  refine ⟨by rw [hS2 q₀, hS2 k₀]; simp [dotProduct, Fin.sum_univ_two],
    by rw [hS2 q₀]; simp [dotProduct, Fin.sum_univ_two], ?_⟩
  rw [hS2 q₀, neg_dotProduct]; linarith

/-- Contractive closure guarantees geometric Frozen-KV logit convergence `(⟨q_r, k₀⟩ - ⟨q*, k₀⟩)² ≤ ρ^{2r} ...`. -/
theorem frozen_kv_contractive_closure_logit_convergence {d : ℕ}
    (q₀ q_star q_r k₀ : Fin d → ℝ) (ρ : ℝ) (r : ℕ)
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hcontract : normSq (q_r - q_star) ≤ ρ ^ (2 * r) * normSq (q₀ - q_star)) :
    (dotProduct q_r k₀ - dotProduct q_star k₀) ^ 2 ≤
      ρ ^ (2 * r) * normSq (q₀ - q_star) * normSq k₀ ∧
    (1 ≤ r → normSq (q₀ - q_star) * normSq k₀ > 0 →
      ρ ^ (2 * r) * normSq (q₀ - q_star) * normSq k₀ < normSq (q₀ - q_star) * normSq k₀) := by
  refine ⟨?_, fun hr hprod_pos => by nlinarith [pow_lt_one₀ hρ0 hρ1 (by omega : 2 * r ≠ 0)]⟩
  rw [← sub_dotProduct]
  calc (dotProduct (q_r - q_star) k₀) ^ 2
        ≤ normSq (q_r - q_star) * normSq k₀ := cauchy_schwarz_fin (q_r - q_star) k₀
    _ ≤ (ρ ^ (2 * r) * normSq (q₀ - q_star)) * normSq k₀ :=
        mul_le_mul_of_nonneg_right hcontract (normSq_nonneg k₀)
    _ = ρ ^ (2 * r) * normSq (q₀ - q_star) * normSq k₀ := by ring

/-- Cross-step KV score drift decomposition `⟨q_base + α u + e_orth, k₀⟩`. -/
theorem cross_step_kv_score_drift_decomposition {d : ℕ}
    (q_base u_stream e_orth k₀ : Fin d → ℝ) (α : ℝ) :
    dotProduct (q_base + α • u_stream + e_orth) k₀ =
      dotProduct q_base k₀ + α * dotProduct u_stream k₀ + dotProduct e_orth k₀ ∧
    (e_orth = 0 →
      dotProduct (q_base + α • u_stream + e_orth) k₀ =
        dotProduct q_base k₀ + α * dotProduct u_stream k₀) := by
  have hlin : dotProduct (q_base + α • u_stream + e_orth) k₀ =
      dotProduct q_base k₀ + α * dotProduct u_stream k₀ + dotProduct e_orth k₀ := by
    rw [add_dotProduct, add_dotProduct, smul_dotProduct, smul_eq_mul]
  exact ⟨hlin, fun he => by subst he; simp⟩

/-! ## 3. KV Eviction `+log m` Restitution & Horizon-Invariant Helmholtz Sinks -/

/-- `H2O` / `SnapKV` eviction partition inflation vs. 1-slot `+log m` restitution. -/
theorem kv_eviction_partition_inflation_vs_log_multiplicity_restitution {m d : ℕ}
    (hm : 1 ≤ m) (Z_keep : ℝ) (hZk : 0 < Z_keep)
    (S_keep : Fin d → ℝ) (ℓ : Fin m → ℝ) :
    let Z_evict : ℝ := ∑ j : Fin m, Real.exp (ℓ j)
    let ℓ_bar : ℝ := (∑ j : Fin m, ℓ j) / (m : ℝ)
    let Z_rest : ℝ := Real.exp (ℓ_bar + Real.log (m : ℝ))
    let y_full := (1 / (Z_keep + Z_evict)) • S_keep
    let y_naive := (1 / Z_keep) • S_keep
    (1 < 1 + Z_evict / Z_keep ∧ y_naive = (1 + Z_evict / Z_keep) • y_full) ∧
    (∀ c : ℝ, (∀ j : Fin m, ℓ j = c) → Z_rest = Z_evict) ∧
    (0 < Z_rest ∧ Z_rest ≤ Z_evict ∧ |Z_evict - Z_rest| < |Z_evict - 0|) := by
  intro Z_evict ℓ_bar Z_rest y_full y_naive
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one hm)
  have hm_ne : (m : ℝ) ≠ 0 := ne_of_gt hm_pos
  have j0 : Fin m := ⟨0, lt_of_lt_of_le Nat.zero_lt_one hm⟩
  have hZe_pos : 0 < Z_evict := Finset.sum_pos (fun j _ => Real.exp_pos (ℓ j)) ⟨j0, Finset.mem_univ j0⟩
  have hZtot_pos : 0 < Z_keep + Z_evict := add_pos hZk hZe_pos
  have hy_scale : y_naive = (1 + Z_evict / Z_keep) • y_full := by
    dsimp only [y_naive, y_full]; rw [smul_smul]; congr 1
    field_simp [ne_of_gt hZk, ne_of_gt hZtot_pos]
  have hZrest_eq : Z_rest = (m : ℝ) * Real.exp ℓ_bar := by
    dsimp only [Z_rest]; rw [Real.exp_add, Real.exp_log hm_pos, mul_comm]
  have hunif : ∀ c : ℝ, (∀ j : Fin m, ℓ j = c) → Z_rest = Z_evict := by
    intro c hc; rw [hZrest_eq]
    have hbar_c : ℓ_bar = c := by
      dsimp only [ℓ_bar]; simp_rw [hc, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      exact mul_div_cancel_left₀ c hm_ne
    dsimp only [Z_evict]
    simp_rw [hc, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hbar_c]
  have hZrest_pos : 0 < Z_rest := by rw [hZrest_eq]; exact mul_pos hm_pos (Real.exp_pos ℓ_bar)
  have hjensen : Z_rest ≤ Z_evict := by
    rw [hZrest_eq]; dsimp only [Z_evict]
    have hpt : ∀ j : Fin m, Real.exp ℓ_bar + (ℓ j - ℓ_bar) * Real.exp ℓ_bar ≤ Real.exp (ℓ j) := by
      intro j
      have hmul := mul_le_mul_of_nonneg_right (Real.add_one_le_exp (ℓ j - ℓ_bar)) (le_of_lt (Real.exp_pos ℓ_bar))
      have hexp_split : Real.exp (ℓ j - ℓ_bar) * Real.exp ℓ_bar = Real.exp (ℓ j) := by
        rw [← Real.exp_add]; ring_nf
      linarith
    have hsum := Finset.sum_le_sum (s := Finset.univ) (fun j _ => hpt j)
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, ← Finset.sum_mul, Finset.sum_sub_distrib, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      show (∑ x : Fin m, ℓ x) - (m : ℝ) * ℓ_bar = 0 by dsimp only [ℓ_bar]; field_simp [hm_ne]; ring,
      zero_mul, add_zero] at hsum
    exact hsum
  have herr_lt : |Z_evict - Z_rest| < |Z_evict - 0| := by
    rw [sub_zero, abs_of_nonneg (by linarith), abs_of_pos hZe_pos]; linarith
  exact ⟨⟨by linarith [div_pos hZe_pos hZk], hy_scale⟩, hunif, ⟨hZrest_pos, hjensen, herr_lt⟩⟩

/-- Long-context `+log k` needle margin rescue. -/
theorem long_context_attention_partition_dilution_and_log_k_exact_rescue
    (s_needle Z_noise k : ℝ) (hZ : 0 < Z_noise) (hk : 1 < k) :
    let E_needle := Real.exp s_needle
    let p_train := E_needle / (E_needle + Z_noise)
    let p_unscaled := E_needle / (E_needle + k * Z_noise)
    let p_rescued := Real.exp (s_needle + Real.log k) / (Real.exp (s_needle + Real.log k) + k * Z_noise)
    (p_unscaled < p_train ∧ p_unscaled < E_needle / (k * Z_noise)) ∧
    (p_rescued = p_train) := by
  dsimp only
  have hE : 0 < Real.exp s_needle := Real.exp_pos s_needle
  have hk_pos : 0 < k := lt_trans zero_lt_one hk
  have hd_tr : 0 < Real.exp s_needle + Z_noise := add_pos hE hZ
  refine ⟨⟨div_lt_div_of_pos_left hE hd_tr (by nlinarith),
           div_lt_div_of_pos_left hE (mul_pos hk_pos hZ) (by linarith)⟩, ?_⟩
  rw [Real.exp_add, Real.exp_log hk_pos]
  have hd_res : 0 < Real.exp s_needle * k + k * Z_noise := by positivity
  field_simp [ne_of_gt hk_pos, ne_of_gt hd_tr, ne_of_gt hd_res]

/-- Naive `log T` uniform logit temperature scaling causes `> 50%` noise-spike collapse. -/
theorem naive_log_t_temperature_causes_noise_spike_collapse
    (M s₀ δ β : ℝ) (hM : 0 < M) (hδ : 0 < δ) (hβ : Real.log M / δ < β) :
    1 / 2 < Real.exp (β * (s₀ + δ)) / (Real.exp (β * (s₀ + δ)) + M * Real.exp (β * s₀)) := by
  have hexp_gt : M < Real.exp (β * δ) := by
    rw [← Real.exp_log hM]; exact Real.exp_lt_exp.mpr ((div_lt_iff₀ hδ).mp hβ)
  have he₀ : 0 < Real.exp (β * s₀) := Real.exp_pos _
  have hsplit : Real.exp (β * (s₀ + δ)) = Real.exp (β * s₀) * Real.exp (β * δ) := by
    rw [mul_add, Real.exp_add]
  have hden : 0 < Real.exp (β * (s₀ + δ)) + M * Real.exp (β * s₀) := by positivity
  rw [div_lt_div_iff₀ (by norm_num) hden, hsplit]
  nlinarith [mul_lt_mul_of_pos_left hexp_gt he₀]

/-- Extensive Helmholtz zero-value sink `Z_sink = exp(μ₀ + log T)` achieves `T`-invariant noise
suppression `w_noise_only = 1 / (1 + exp Δ) < 1 / 2` on needleless prompts; while an unscaled
single-token needle `exp(μ₀ + M)` is diluted by `T` (`w_needle_raw < w_needle_scaled` for `T > 1`),
pairing the extensive sink with `+ log T` landmark/multiplicity restitution (`exp(μ₀ + log T + M)`)
restores exact `T`-invariant recall `exp M / (exp M + exp(-Δ) + 1)`. -/
theorem extensive_helmholtz_sink_horizon_invariant_recall_and_noise_suppression
    (T μ₀ Δ M : ℝ) (hT : 1 < T) (hΔ : 0 < Δ) :
    let Z_sink := Real.exp (μ₀ + Real.log T)
    let Z_noise := T * Real.exp (μ₀ - Δ)
    let w_noise_only := Z_noise / (Z_noise + Z_sink)
    let Z_needle_raw := Real.exp (μ₀ + M)
    let w_needle_raw := Z_needle_raw / (Z_needle_raw + Z_noise + Z_sink)
    let Z_needle_scaled := Real.exp (μ₀ + Real.log T + M)
    let w_needle_scaled := Z_needle_scaled / (Z_needle_scaled + Z_noise + Z_sink)
    (w_noise_only = 1 / (1 + Real.exp Δ) ∧ w_noise_only < 1 / 2) ∧
    (w_needle_raw = Real.exp M / (Real.exp M + T * (Real.exp (-Δ) + 1)) ∧
      w_needle_raw < Real.exp M / (Real.exp M + Real.exp (-Δ) + 1)) ∧
    (w_needle_scaled = Real.exp M / (Real.exp M + Real.exp (-Δ) + 1)) := by
  dsimp only
  have hT_pos : 0 < T := lt_trans zero_lt_one hT
  have hT_ne : T ≠ 0 := ne_of_gt hT_pos
  have heμ_pos : 0 < Real.exp μ₀ := Real.exp_pos μ₀
  have heμ_ne : Real.exp μ₀ ≠ 0 := ne_of_gt heμ_pos
  have hcommon : T * Real.exp μ₀ ≠ 0 := mul_ne_zero hT_ne heμ_ne
  have hsink : Real.exp (μ₀ + Real.log T) = T * Real.exp μ₀ := by
    rw [Real.exp_add, Real.exp_log hT_pos, mul_comm]
  have hnoise : T * Real.exp (μ₀ - Δ) = T * Real.exp μ₀ * Real.exp (-Δ) := by
    rw [sub_eq_add_neg, Real.exp_add]; ring
  have hneedle_raw : Real.exp (μ₀ + M) = Real.exp μ₀ * Real.exp M := Real.exp_add μ₀ M
  have hneedle : Real.exp (μ₀ + Real.log T + M) = T * Real.exp μ₀ * Real.exp M := by
    rw [Real.exp_add, hsink]
  have hw_noise : (T * Real.exp (μ₀ - Δ)) / (T * Real.exp (μ₀ - Δ) + Real.exp (μ₀ + Real.log T)) =
      1 / (1 + Real.exp Δ) := by
    rw [hsink, hnoise,
        show (T * Real.exp μ₀ * Real.exp (-Δ)) / (T * Real.exp μ₀ * Real.exp (-Δ) + T * Real.exp μ₀) =
          ((T * Real.exp μ₀) * Real.exp (-Δ)) / ((T * Real.exp μ₀) * (Real.exp (-Δ) + 1)) by ring,
        mul_div_mul_left _ _ hcommon, Real.exp_neg]
    field_simp [ne_of_gt (Real.exp_pos Δ)]
  have hw_lt : 1 / (1 + Real.exp Δ) < 1 / 2 := by
    have h1 : (1 : ℝ) < Real.exp Δ := by simpa using Real.exp_lt_exp.mpr hΔ
    rw [div_lt_div_iff₀ (by linarith) (by norm_num)]; linarith
  have hw_raw :
      Real.exp (μ₀ + M) /
          (Real.exp (μ₀ + M) + T * Real.exp (μ₀ - Δ) + Real.exp (μ₀ + Real.log T)) =
        Real.exp M / (Real.exp M + T * (Real.exp (-Δ) + 1)) := by
    rw [hneedle_raw, hnoise, hsink,
        show (Real.exp μ₀ * Real.exp M) /
            (Real.exp μ₀ * Real.exp M + T * Real.exp μ₀ * Real.exp (-Δ) + T * Real.exp μ₀) =
          (Real.exp μ₀ * Real.exp M) / (Real.exp μ₀ * (Real.exp M + T * (Real.exp (-Δ) + 1))) by ring]
    exact mul_div_mul_left _ _ heμ_ne
  have hw_raw_lt :
      Real.exp M / (Real.exp M + T * (Real.exp (-Δ) + 1)) <
        Real.exp M / (Real.exp M + Real.exp (-Δ) + 1) := by
    have heM : 0 < Real.exp M := Real.exp_pos M
    have hbg : 0 < Real.exp (-Δ) + 1 := by linarith [Real.exp_pos (-Δ)]
    have hden_s : 0 < Real.exp M + Real.exp (-Δ) + 1 := by linarith
    have hgt : Real.exp M + Real.exp (-Δ) + 1 < Real.exp M + T * (Real.exp (-Δ) + 1) := by
      nlinarith [mul_lt_mul_of_pos_right hT hbg]
    exact div_lt_div_of_pos_left heM hden_s hgt
  have hw_needle :
      Real.exp (μ₀ + Real.log T + M) /
          (Real.exp (μ₀ + Real.log T + M) + T * Real.exp (μ₀ - Δ) + Real.exp (μ₀ + Real.log T)) =
        Real.exp M / (Real.exp M + Real.exp (-Δ) + 1) := by
    rw [hneedle, hnoise, hsink,
        show (T * Real.exp μ₀ * Real.exp M) /
            (T * Real.exp μ₀ * Real.exp M + T * Real.exp μ₀ * Real.exp (-Δ) + T * Real.exp μ₀) =
          ((T * Real.exp μ₀) * Real.exp M) / ((T * Real.exp μ₀) * (Real.exp M + Real.exp (-Δ) + 1)) by ring]
    exact mul_div_mul_left _ _ hcommon
  exact ⟨⟨hw_noise, by rwa [hw_noise]⟩, ⟨hw_raw, by rwa [hw_raw]⟩, hw_needle⟩

/-- Clamped horizon sink `μ₀ + log(max(1, T / T_train))` unifies short-context identity with long-context scaling. -/
theorem clamped_horizon_helmholtz_sink_short_context_identity_and_long_context_invariance
    (T T_train μ₀ : ℝ) (hT_tr : 0 < T_train) :
    let κ := max (1 : ℝ) (T / T_train)
    let offset := μ₀ + Real.log κ
    (T ≤ T_train → offset = μ₀) ∧
    (T_train ≤ T → Real.exp offset = (T / T_train) * Real.exp μ₀) := by
  dsimp only
  refine ⟨fun hle => by rw [max_eq_left ((div_le_one hT_tr).mpr hle), Real.log_one, add_zero], ?_⟩
  intro hge
  have hdiv_ge : 1 ≤ T / T_train := (one_le_div hT_tr).mpr hge
  rw [max_eq_right hdiv_ge, Real.exp_add, Real.exp_log (lt_of_lt_of_le zero_lt_one hdiv_ge), mul_comm]

end

end Conserver
