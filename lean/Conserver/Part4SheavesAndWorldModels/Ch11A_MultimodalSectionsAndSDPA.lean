import Conserver.Core.NeuralPrimitives
import Conserver.Part2Highway.Ch06B_SparseMoEAndRenormalization
import Conserver.Part3BlockInternals.Ch10B_ComplexMLAAndKVGauge

/-!
# Multimodal Sections, Adaptive Quadtrees, & Augmented `SDPA`

**Monograph Alignment**: Chapter 11 (*One Attention Backbone Across Bytes, Signals, Graphs, and 3D Space*,
`ch11_multimodal_fields.tex`, §11.1–§11.2, §11.5)
**Python Counterpart**: `conserver/batch_section.py` (`Section`, `pushforward_rg`, `pullback_rg`) &
`conserver/latent_attention.py` (`ConserverAttention`, `safe_sdpa`)

## Pedagogical Overview
Standard Vision-Language and Omni-Modal Transformers treat every visual patch, audio frame, or raw
byte as a unit-weight token (`ΔΩ = 1`), creating three structural pathologies:
1. **Resolution/FPS Token Flooding**: Refining resolution or frame rate `r`-fold inflates visual
   partition mass `r × Z_vis` and starves text instructions, whereas attaching the volume
   log-jacobian `+log(Ω / r)` makes attention invariant to sampling density across `r ∈ (0, ∞)`.
2. **Adaptive Patch Coalescing & Tokenizer-Free Byte Chunking**: Coalescing `m` homogeneous cells
   into one coarse section with accumulated volume `∑ ω_i` and physical centroid `x̄` preserves
   exact partition mass, `0`th/`1`st spatial wavevector moments, and `1D` Pythagorean character
   energy while cutting intra-region self-attention FLOPs `m² → 1`.
3. **Cross-Modal Stiefel Connectors, 3D Axial `Complex-MLA`, & Augmented `SDPA`**: Stiefel
   connectors prevent cross-modal norm surges, `3D` axial `Complex-MLA` preserves `(Δt, Δy, Δx)`
   shift invariance inside the compressed KV cache, and `Fin d ⊕ Fin 2` query/key augmentation
   executes both log-volume weights and the Helmholtz sink via standard `O(T)`-memory FlashAttention.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Multimodal Partition Balance, Connector Rank, & Markov Over-Smoothing -/

/-- **Multimodal VLM Visual Token Flooding & Exact Budget Restitution**:
Uncalibrated visual partition mass `Z_vis > 0` dilutes text share `Z_txt / (Z_txt + Z_vis) < 1`,
whereas log-partition calibration `-log (Z_vis / (α_vis * Z_txt))` fixes text share at
`1 / (1 + α_vis)` independent of visual token count. -/
theorem multimodal_vlm_visual_token_flooding_and_partition_balance
    (Z_txt Z_vis α_vis : ℝ) (htxt : 0 < Z_txt) (hvis : 0 < Z_vis) (hα : 0 < α_vis) :
    let Z_vis_cal := Z_vis * Real.exp (-Real.log (Z_vis / (α_vis * Z_txt)))
    (Z_txt / (Z_txt + Z_vis) < 1) ∧
    (Z_txt / (Z_txt + Z_vis_cal) = 1 / (1 + α_vis)) := by
  dsimp only
  have hsum : 0 < Z_txt + Z_vis := add_pos htxt hvis
  have hrat_pos : 0 < Z_vis / (α_vis * Z_txt) := div_pos hvis (mul_pos hα htxt)
  refine ⟨(div_lt_one hsum).mpr (by linarith), ?_⟩
  rw [Real.exp_neg, Real.exp_log hrat_pos]
  have hcal : Z_vis * (Z_vis / (α_vis * Z_txt))⁻¹ = α_vis * Z_txt := by
    field_simp [ne_of_gt hvis, ne_of_gt hα, ne_of_gt htxt]
  rw [hcal]
  have hd1 : 0 < Z_txt + α_vis * Z_txt := by positivity
  have hd2 : 0 < 1 + α_vis := by linarith
  field_simp [ne_of_gt htxt, ne_of_gt hd1, ne_of_gt hd2]

/-- **Multimodal Connector Full-Rank Gauge Absorption vs. Rank-Bottleneck Nullspace Defect**:
A full-rank projector `W_conn` absorbs any `G_vis ∈ GL(d)` via `W_conn * G_vis⁻¹`, whereas any
rank-bottlenecked compression `P` (`P *ᵥ v = 0`) irreversibly annihilates nonzero target modes
`y_target ≠ 0` regardless of the downstream up-projection `W_up`. -/
theorem multimodal_connector_rank_bottleneck_gauge_obstruction {d d_c m : ℕ}
    (W_conn G_vis : Matrix (Fin d) (Fin d) ℝ) (hG : IsUnit G_vis.det)
    (P : Matrix (Fin d_c) (Fin d) ℝ) (v : Fin d → ℝ) (y_target : Fin m → ℝ)
    (hNull : P *ᵥ v = 0) (hy : y_target ≠ 0) :
    (∀ u : Fin d → ℝ, (W_conn * G_vis⁻¹) *ᵥ (G_vis *ᵥ u) = W_conn *ᵥ u) ∧
    (∀ W_up : Matrix (Fin m) (Fin d_c) ℝ, (W_up * P) *ᵥ v ≠ y_target) := by
  refine ⟨?_, ?_⟩
  · intro u
    rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, Matrix.nonsing_inv_mul _ hG, Matrix.mul_one]
  · intro W_up heq
    rw [← Matrix.mulVec_mulVec, hNull, Matrix.mulVec_zero] at heq
    exact hy heq.symm

/-- **Token Over-Smoothing Markov Contraction & Differential Restitution**:
Symmetric row-stochastic mixing `[[1 - p, p], [p, 1 - p]]` (`0 < p < 1/2`) contracts pairwise
token dispersion by `(1 - 2p)² < 1`, whereas differential restitution `1 / (1 - 2p)` restores it. -/
theorem token_oversmoothing_markov_contraction_and_differential_restitution
    (x₀ x₁ p : ℝ) (hne : x₀ ≠ x₁) (hp0 : 0 < p) (hp1 : p < 1 / 2) :
    let y₀ := (1 - p) * x₀ + p * x₁
    let y₁ := p * x₀ + (1 - p) * x₁
    let disp_in := (x₀ - x₁) ^ 2
    let disp_out := (y₀ - y₁) ^ 2
    (y₀ - y₁ = (1 - 2 * p) * (x₀ - x₁)) ∧
    (disp_out < disp_in) ∧
    (((1 / (1 - 2 * p)) * (y₀ - y₁)) ^ 2 = disp_in) := by
  dsimp only
  have hdiff : ((1 - p) * x₀ + p * x₁) - (p * x₀ + (1 - p) * x₁) = (1 - 2 * p) * (x₀ - x₁) := by
    ring
  have h12p_pos : 0 < 1 - 2 * p := by linarith
  have hsq_lt1 : (1 - 2 * p) ^ 2 < 1 := by nlinarith
  have hd_pos : 0 < (x₀ - x₁) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
  refine ⟨hdiff, ?_, ?_⟩
  · rw [hdiff, mul_pow]
    exact mul_lt_of_lt_one_left hd_pos hsq_lt1
  · rw [hdiff]
    have hne_12p : 1 - 2 * p ≠ 0 := ne_of_gt h12p_pos
    field_simp [hne_12p]

/-! ## 2. Continuous-Field Volume Quadrature, Quadtrees, & 3D `Complex-MLA` -/

/-- **Continuous-Field Jacobian Volume Measure (`+log ΔΩ`) Resolution & FPS Invariance**:
Assigning each `r`-fold refined sub-patch its physical volume element `ΔΩ = Ω / r` via logit
`s_v + log (Ω / r)` keeps both visual partition `Ω * exp s_v` and text share invariant across `r > 0`. -/
theorem multimodal_riemann_volume_refinement_invariance
    (Z_txt Ω s_v r : ℝ) (hZ : 0 < Z_txt) (hΩ : 0 < Ω) (hr : 1 < r) :
    let share_1x := Z_txt / (Z_txt + Real.exp s_v)
    let share_rx_naive := Z_txt / (Z_txt + r * Real.exp s_v)
    let Z_vis_quadrature := r * Real.exp (s_v + Real.log (Ω / r))
    (share_rx_naive < share_1x) ∧
    (Z_vis_quadrature = Ω * Real.exp s_v) ∧
    (Z_txt / (Z_txt + Z_vis_quadrature) = Z_txt / (Z_txt + Ω * Real.exp s_v)) := by
  dsimp only
  have hr_pos : 0 < r := lt_trans zero_lt_one hr
  have hr_ne : r ≠ 0 := ne_of_gt hr_pos
  have hev : 0 < Real.exp s_v := Real.exp_pos s_v
  have hden1 : 0 < Z_txt + Real.exp s_v := by positivity
  have hdenr : 0 < Z_txt + r * Real.exp s_v := by positivity
  have hstarve : Z_txt / (Z_txt + r * Real.exp s_v) < Z_txt / (Z_txt + Real.exp s_v) := by
    rw [div_lt_div_iff₀ hdenr hden1]
    nlinarith [mul_lt_mul_of_pos_right hr hev]
  have hquad : r * Real.exp (s_v + Real.log (Ω / r)) = Ω * Real.exp s_v := by
    rw [Real.exp_add, Real.exp_log (div_pos hΩ hr_pos)]
    field_simp [hr_ne]
  exact ⟨hstarve, hquad, by rw [hquad]⟩

/-- **Exact Volume-Conserving Adaptive Patch Coalescing Speedup**:
Merging `m ≥ 2` homogeneous patches of volumes `ω i > 0` into one coarse section with logit
`s₀ + log (∑ i, ω i)` preserves exact partition mass while cutting intra-region pairs `m² → 1`. -/
theorem multimodal_adaptive_patch_coalescing_exact_speedup {m : ℕ}
    (hm : 2 ≤ m) (ω : Fin m → ℝ) (hω : ∀ i : Fin m, 0 < ω i) (s₀ : ℝ) :
    let Ω_tot := ∑ i : Fin m, ω i
    (Real.exp (s₀ + Real.log Ω_tot) = ∑ i : Fin m, Real.exp (s₀ + Real.log (ω i))) ∧
    (1 < m ^ 2) := by
  dsimp only
  have hm_pos : 0 < m := lt_of_lt_of_le (by norm_num) hm
  have : Nonempty (Fin m) := Fin.pos_iff_nonempty.mp hm_pos
  have hΩ_pos : 0 < ∑ i : Fin m, ω i :=
    Finset.sum_pos (fun i _ => hω i) Finset.univ_nonempty
  refine ⟨?_, by nlinarith⟩
  rw [Real.exp_add, Real.exp_log hΩ_pos, mul_comm, Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Real.exp_add, Real.exp_log (hω i), mul_comm]

/-- **Cross-Modal Stiefel Alignment & Degree-1 vs. Degree-2 Surge Law**:
Stiefel connectors `Eᵀ * E = 1` preserve `normSq` exactly, and degree-1 `λ^L` scaling is strictly
smaller than degree-2 `(λ²)^L` `SwiGLU` surge across depth `L ≥ 1` (`λ > 1`). -/
theorem multimodal_stiefel_connector_eliminates_cone_and_swiglu_explosion {d : ℕ}
    (E : Matrix (Fin d) (Fin d) ℝ) (hE : Eᵀ * E = 1) (v : Fin d → ℝ)
    (lam : ℝ) (hlam : 1 < lam) (L : ℕ) (hL : 1 ≤ L) :
    (normSq (E *ᵥ v) = normSq v) ∧
    (lam ^ L < (lam ^ 2) ^ L) := by
  refine ⟨normSq_orthogonal_invariant E hE v, ?_⟩
  have hlam_pos : 0 < lam := lt_trans zero_lt_one hlam
  exact pow_lt_pow_left₀ (by nlinarith) (le_of_lt hlam_pos) (Nat.ne_of_gt hL)

/-- **3D Spatiotemporal Axial `Complex-Equivariant MLA` Shift Invariance**:
Rotating compressed 3D axial latents `(c_t, c_y, c_x)` by `(ropeMat2 t, ropeMat2 y, ropeMat2 x)`
before `complexProj2` decompression yields exact `(t - t_q, y - y_q, x - x_q)` relative scores. -/
theorem spatiotemporal_3d_axial_complex_mla_shift_invariance
    (at_ bt_ ay_ by_ ax_ bx_ t_q y_q x_q t y x : ℝ)
    (q_t q_y q_x c_t c_y c_x : Fin 2 → ℝ) :
    (dotProduct (ropeMat2 t_q *ᵥ q_t) (complexProj2 at_ bt_ *ᵥ (ropeMat2 t *ᵥ c_t)) +
      dotProduct (ropeMat2 y_q *ᵥ q_y) (complexProj2 ay_ by_ *ᵥ (ropeMat2 y *ᵥ c_y)) +
      dotProduct (ropeMat2 x_q *ᵥ q_x) (complexProj2 ax_ bx_ *ᵥ (ropeMat2 x *ᵥ c_x))) =
    (dotProduct q_t (ropeMat2 (t - t_q) *ᵥ (complexProj2 at_ bt_ *ᵥ c_t)) +
      dotProduct q_y (ropeMat2 (y - y_q) *ᵥ (complexProj2 ay_ by_ *ᵥ c_y)) +
      dotProduct q_x (ropeMat2 (x - x_q) *ᵥ (complexProj2 ax_ bx_ *ᵥ c_x))) := by
  have ht := (complex_equivariant_mla_exact_rope_commutation_and_shift_invariance
    at_ bt_ 0 t_q t q_t c_t).2.2
  have hy := (complex_equivariant_mla_exact_rope_commutation_and_shift_invariance
    ay_ by_ 0 y_q y q_y c_y).2.2
  have hx := (complex_equivariant_mla_exact_rope_commutation_and_shift_invariance
    ax_ bx_ 0 x_q x q_x c_x).2.2
  rw [ht, hy, hx]

/-- **Adaptive Quadtree Physical Centroid Conservation**:
Propagating coarse volume `G * ΔΩ` and centroid `x̄ = (∑ g, x_g) / G` in `ℝ^D` preserves both
`0`th-order volume and `1`st-order `D`-dimensional wavevector phase moments
`∑ g, ΔΩ * ⟨k, x_g⟩ = (G * ΔΩ) * ⟨k, x̄⟩`. -/
theorem quadtree_patch_centroid_preserves_zeroth_and_first_spatial_moments {G D : ℕ}
    (hG : 1 ≤ G) (x : Fin G → (Fin D → ℝ)) (ΔΩ : ℝ) (k : Fin D → ℝ) :
    let Ω_coarse : ℝ := (G : ℝ) * ΔΩ
    let x_bar : Fin D → ℝ := fun a => (∑ g : Fin G, x g a) / (G : ℝ)
    (∑ _g : Fin G, ΔΩ = Ω_coarse) ∧
    (∑ g : Fin G, ΔΩ * dotProduct k (x g) = Ω_coarse * dotProduct k x_bar) := by
  dsimp only
  have hG_ne : (G : ℝ) ≠ 0 := ne_of_gt (Nat.cast_pos.mpr (lt_of_lt_of_le zero_lt_one hG))
  refine ⟨by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul], ?_⟩
  unfold dotProduct
  calc
    (∑ g : Fin G, ΔΩ * ∑ a : Fin D, k a * x g a)
        = ∑ g : Fin G, ∑ a : Fin D, ΔΩ * (k a * x g a) :=
            Finset.sum_congr rfl fun _ _ => Finset.mul_sum _ _ _
    _ = ∑ a : Fin D, ∑ g : Fin G, ΔΩ * (k a * x g a) := Finset.sum_comm
    _ = ∑ a : Fin D, ((G : ℝ) * ΔΩ) * (k a * ((∑ g : Fin G, x g a) / (G : ℝ))) := by
          refine Finset.sum_congr rfl fun a _ => ?_
          have hpull : (∑ g : Fin G, ΔΩ * (k a * x g a)) = (ΔΩ * k a) * ∑ g : Fin G, x g a := by
            rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun _ _ => by ring
          rw [hpull]; field_simp [hG_ne]
    _ = ((G : ℝ) * ΔΩ) * ∑ a : Fin D, k a * ((∑ g : Fin G, x g a) / (G : ℝ)) :=
          (Finset.mul_sum _ _ _).symm

/-- **Tokenizer-Free `1D` Byte-Latent Ingress = `1D` Volume-Weighted Quadtree**:
Pooling `b ≥ 1` bytes starting at `t_start` conserves physical centroid `t_start + b / 2`,
partition weight `b * exp s_byte`, and Pythagorean character `L2` energy. -/
theorem tokenizer_free_byte_latent_is_1d_instance_of_radon_nikodym_bundle_ingress {b d : ℕ}
    (hb : 1 ≤ b) (hd : 1 < d) (t_start s_byte : ℝ)
    (h : Fin b → (Fin d → ℝ)) (u : Fin d → ℝ)
    (hu_unit : normSq u = 1)
    (h_orth : dotProduct (fun k => (∑ j : Fin b, h j k) / (b : ℝ)) u = 0) :
    let μ : Fin d → ℝ := fun k => (∑ j : Fin b, h j k) / (b : ℝ)
    let E_fluct : ℝ := (∑ j : Fin b, normSq (h j - μ)) / (b : ℝ)
    ((∑ j : Fin b, (t_start + (j : ℝ) + 1 / 2)) / (b : ℝ) = t_start + (b : ℝ) / 2) ∧
    ((b : ℝ) * Real.exp s_byte = Real.exp (s_byte + Real.log (b : ℝ))) ∧
    (normSq (μ + Real.sqrt E_fluct • u) = (∑ j : Fin b, normSq (h j)) / (b : ℝ)) := by
  dsimp only
  have hb_pos : (0 : ℝ) < (b : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le zero_lt_one hb)
  have hb_ne : (b : ℝ) ≠ 0 := ne_of_gt hb_pos
  have hrange : ∀ n : ℕ,
      (∑ j ∈ Finset.range n, (t_start + (j : ℝ) + 1 / 2)) =
        (n : ℝ) * t_start + (n : ℝ) ^ 2 / 2 := by
    intro n
    induction n with
    | zero => simp
    | succ k ih => rw [Finset.sum_range_succ, ih]; push_cast; ring
  have hpyth := (wilsonian_1d_pythagorean_energy_conservation_vs_inv_sqrt_d_shrinkage
    hb hd h u hu_unit h_orth).2.1
  refine ⟨?_, ?_, hpyth⟩
  · rw [Fin.sum_univ_eq_sum_range (fun j : ℕ => t_start + (j : ℝ) + 1 / 2) b, hrange b]
    field_simp [hb_ne]
  · rw [Real.exp_add, Real.exp_log hb_pos, mul_comm]

/-- **Measure-Weighted Section Integration vs. Unweighted Quadtree Subdivision Bias**:
Integrating `ℝ^d`-valued sections against positive cell volumes `Ω₀, Ω₁ > 0` (`vol_fine = Ω₀ / G`) is
strictly invariant to `G`-fold adaptive subdivision, whereas unweighted `.mean(dim=1)` introduces
strict bias whenever `G ≥ 2` and `h₀ ≠ h₁`. -/
theorem measure_weighted_section_integral_invariance_vs_unweighted_quadtree_bias {d : ℕ}
    (G : ℕ) (hG : 2 ≤ G) (Ω₀ Ω₁ : ℝ) (hΩ₀ : 0 < Ω₀) (hΩ₁ : 0 < Ω₁)
    (h₀ h₁ : Fin d → ℝ) (hne : h₀ ≠ h₁) :
    let vol_fine : ℝ := Ω₀ / (G : ℝ)
    let denom_fine : ℝ := (∑ _g : Fin G, vol_fine) + Ω₁
    (0 < denom_fine ∧ 0 < Ω₀ + Ω₁ ∧
      denom_fine⁻¹ • ((∑ _g : Fin G, vol_fine • h₀) + Ω₁ • h₁) =
        (Ω₀ + Ω₁)⁻¹ • (Ω₀ • h₀ + Ω₁ • h₁)) ∧
    (((G : ℝ) + 1)⁻¹ • ((G : ℝ) • h₀ + h₁) ≠ (1 / 2 : ℝ) • (h₀ + h₁)) := by
  dsimp only
  have hG_real : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
  have hG_ne : (G : ℝ) ≠ 0 := ne_of_gt (by linarith)
  have hsum_vol : (∑ _g : Fin G, Ω₀ / (G : ℝ)) = Ω₀ := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hG_ne]
  have hsum_vec : (∑ _g : Fin G, (Ω₀ / (G : ℝ)) • h₀) = Ω₀ • h₀ := by
    rw [← Finset.sum_smul, hsum_vol]
  refine ⟨⟨by rw [hsum_vol]; linarith, by linarith, by rw [hsum_vol, hsum_vec]⟩, ?_⟩
  intro heq
  apply hne
  ext i
  have hi := congr_fun heq i
  simp only [Pi.smul_apply, Pi.add_apply, smul_eq_mul] at hi
  have hGp1_ne : (G : ℝ) + 1 ≠ 0 := ne_of_gt (by linarith)
  have hcross : 2 * ((G : ℝ) * h₀ i + h₁ i) = ((G : ℝ) + 1) * (h₀ i + h₁ i) := by
    field_simp [hGp1_ne] at hi
    linarith
  have hfac : ((G : ℝ) - 1) * (h₀ i - h₁ i) = 0 := by linarith
  rcases mul_eq_zero.mp hfac with hG1 | hdiff
  · linarith
  · linarith

/-! ## 3. Exact `O(T)`-Memory FlashAttention / `SDPA` Embedding of Log-Volumes + Sink -/

/-- Augmented `SDPA` query `(q, 1/s, b/s) ∈ ℝ^{d + 2}`. -/
def augQuery {d : ℕ} (q : Fin d → ℝ) (s b : ℝ) : Fin d ⊕ Fin 2 → ℝ :=
  Sum.elim q ![1 / s, b / s]

/-- Augmented `SDPA` key `(k_j, ℓ_j, 0) ∈ ℝ^{d + 2}` carrying log-volume `ℓ_j = log ΔΩ_j`. -/
def augKey {d : ℕ} (k : Fin d → ℝ) (log_vol : ℝ) : Fin d ⊕ Fin 2 → ℝ :=
  Sum.elim k ![log_vol, 0]

/-- Augmented `SDPA` Helmholtz sink key `(0, 0, 1) ∈ ℝ^{d + 2}`. -/
def augSinkKey (d : ℕ) : Fin d ⊕ Fin 2 → ℝ :=
  Sum.elim 0 ![0, 1]

/-- Augmented `SDPA` real value `(v_j, 0) ∈ ℝ^{dv + 1}`. -/
def augVal {dv : ℕ} (v : Fin dv → ℝ) : Fin dv ⊕ Fin 1 → ℝ :=
  Sum.elim v ![0]

/-- Augmented `SDPA` Helmholtz sink indicator value `(0, 1) ∈ ℝ^{dv + 1}`. -/
def augSinkVal (dv : ℕ) : Fin dv ⊕ Fin 1 → ℝ :=
  Sum.elim 0 ![1]

/-- **Exact `SDPA` Embedding of Log-Volumes & Helmholtz Sink**:
Two auxiliary `SDPA` channels reproduce `s * ⟨q, k_j⟩ + log ΔΩ_j` and sink logit `b` identically,
while one auxiliary value channel reads out exact per-token sink probability `w_sink`. -/
theorem sdpa_augmented_radon_nikodym_and_helmholtz_sink_exact_equivalence {d dv T : ℕ}
    (q k : Fin d → ℝ) (s b log_vol w_sink : ℝ) (hs : 0 < s)
    (V : Fin T → Fin dv → ℝ) (w : Fin T → ℝ) :
    let out_aug : Fin dv ⊕ Fin 1 → ℝ :=
      fun idx => w_sink * augSinkVal dv idx + ∑ j : Fin T, w j * augVal (V j) idx
    (s * dotProduct (augQuery q s b) (augKey k log_vol) = s * dotProduct q k + log_vol) ∧
    (s * dotProduct (augQuery q s b) (augSinkKey d) = b) ∧
    ((fun i : Fin dv => out_aug (Sum.inl i)) = (fun i : Fin dv => ∑ j : Fin T, w j * V j i) ∧
      out_aug (Sum.inr 0) = w_sink) := by
  dsimp only
  have hs_ne : s ≠ 0 := ne_of_gt hs
  refine ⟨?_, ?_, ⟨?_, ?_⟩⟩
  · unfold dotProduct augQuery augKey
    rw [Fintype.sum_sum_type, Fin.sum_univ_two]
    simp only [Sum.elim_inl, Sum.elim_inr, Matrix.cons_val_zero, Matrix.cons_val_one,
      mul_zero, add_zero]
    field_simp [hs_ne]
  · unfold dotProduct augQuery augSinkKey
    rw [Fintype.sum_sum_type, Fin.sum_univ_two]
    simp only [Sum.elim_inl, Sum.elim_inr, Pi.zero_apply, mul_zero, Finset.sum_const_zero,
      Matrix.cons_val_zero, Matrix.cons_val_one, mul_one, zero_add]
    field_simp [hs_ne]
  · ext i; simp [augSinkVal, augVal]
  · simp [augSinkVal, augVal]

end

end Conserver
