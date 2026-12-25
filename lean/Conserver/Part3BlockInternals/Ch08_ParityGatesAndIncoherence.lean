import Conserver.Core.NeuralPrimitives

/-!
# Parity Gates, Hadamard Incoherence, & Overflow-Free Algebraic Nonlinearities

**Monograph Alignment**: Chapter 8 (*Gated Activations, Mirror Symmetry, and Four-Bit Outliers*,
`ch08_parity_and_activations.tex`, §8.1–§8.5)
**Python Counterpart**: `mini_conserver/mini_conserver.py` (`bounded_mixed_parity_glu`) &
`conserver/linear_and_gates.py` (`bounded_parity_glu`, `algebraic_spherical_gate`,
`stereographic_even_gate`, `fast_block_walsh_hadamard`)

## Pedagogical Overview
Why do Transformers adopt gated `SwiGLU`-family FFNs, yet suffer massive activations and
`INT4`/`FP8` quantization deadzones?
1. **`ℤ₂` Pure-Oddness Expressivity No-Go**: `RMSNorm`, linear maps, and un-biased self-attention
   are strictly `ℤ₂`-odd (`f(-x) = -f(x)`), which cannot approximate any nonzero even function
   (`XOR` / norm detection) without parity breaking inside the FFN.
2. **Orientable Curl vs. `SwiGLU` `O(t²)` Massive-Activation Blowup**: `SwiGLU` achieves zero-drift
   origin equilibrium and input-reversible rotational curl, while its identity
   `silu(z) - silu(-z) = z` generates quadratic DC bias `r² (g₀ u₀)` along rays — tamed by
   soft-capped `cSwiGLU` (`< τ` Lipschitz gate) and a zero-value Helmholtz sink.
3. **`√d` Width Spikes, Walsh–Hadamard Port Incoherence, & Bilateral `bcSwiGLU`**:
   One-sided `cSwiGLU` still grows as `τ c_w √d`; orthogonal/tiled Hadamard ports reduce `1`-sparse
   crest factors by `√m`, and bilateral `bcSwiGLU` enforces dimension-free `|g_τ * cLinear(u, τ_u)| ≤ τ_g τ_u`.
4. **Transcendental-Free Mixed-Parity Gates & Kahan Max-Scaling**:
   Replaces `exp` with hardware `rsqrt` (`algebraicSphericalGate`), rational even gates
   (`algebraicEvenGate`, `stereographicEvenGate`), and `boundedMixedParityGLU`, scaled by
   `max(|z|, τ)` so normalized squares stay in `[1, 2]` across the floating-point range.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. `ℤ₂` Sign-Parity Conservation & Pure-Oddness Expressivity No-Go -/

/-- `RMSNorm`, linear projections, and full scaled dot-product `attentionHead` are strictly `ℤ₂`-odd,
while bilinear `attentionScore` and `attentionWeights` are strictly `ℤ₂`-even. -/
theorem rmsnorm_linear_attention_exact_z2_oddness {T d dk dv : ℕ}
    (eps : ℝ) (gamma : Fin d → ℝ) (x : Fin d → ℝ)
    (W : Matrix (Fin d) (Fin d) ℝ)
    (W_Q W_K : Matrix (Fin dk) (Fin d) ℝ)
    (W_V : Matrix (Fin dv) (Fin d) ℝ)
    (W_O : Matrix (Fin d) (Fin dv) ℝ)
    (X : Fin T → Fin d → ℝ) (t s : Fin T) :
    (rmsNorm eps gamma (-x) = -rmsNorm eps gamma x) ∧
    (W *ᵥ (-x) = -(W *ᵥ x)) ∧
    (attentionScore W_Q W_K (fun i => -X i) t s = attentionScore W_Q W_K X t s) ∧
    (attentionHead W_Q W_K W_V W_O (fun i => -X i) = -attentionHead W_Q W_K W_V W_O X) := by
  have hmv_neg : ∀ {m n : ℕ} (M : Matrix (Fin m) (Fin n) ℝ) (v : Fin n → ℝ),
      M *ᵥ (-v) = -(M *ᵥ v) := fun M v => by
    ext r; simp [Matrix.mulVec, dotProduct]
  have hscore : ∀ t' s' : Fin T,
      attentionScore W_Q W_K (fun i => -X i) t' s' = attentionScore W_Q W_K X t' s' := by
    intro t' s'
    unfold attentionScore
    rw [hmv_neg, hmv_neg, neg_dotProduct, dotProduct_neg, neg_neg]
  have hweights : ∀ t' s' : Fin T,
      attentionWeights W_Q W_K (fun i => -X i) t' s' = attentionWeights W_Q W_K X t' s' := by
    intro t' s'
    unfold attentionWeights
    simp only [hscore]
  refine ⟨?_, hmv_neg W x, hscore t s, ?_⟩
  · ext i; simp only [rmsNorm, Pi.neg_apply, neg_sq]; ring
  · ext t' j
    unfold attentionHead
    have hsum_neg :
        (∑ s : Fin T, attentionWeights W_Q W_K (fun i => -X i) t' s • (W_V *ᵥ -X s)) =
          -(∑ s : Fin T, attentionWeights W_Q W_K X t' s • (W_V *ᵥ X s)) := by
      simp only [hweights, hmv_neg, smul_neg, Finset.sum_neg_distrib]
    change (W_O *ᵥ (∑ s : Fin T, attentionWeights W_Q W_K (fun i => -X i) t' s • (W_V *ᵥ -X s))) j =
      -(W_O *ᵥ (∑ s : Fin T, attentionWeights W_Q W_K X t' s • (W_V *ᵥ X s))) j
    rw [hsum_neg, hmv_neg, Pi.neg_apply]

/-- Any purely `ℤ₂`-odd network (`M (-x) = -M x`) incurs MSE `≥ y_target² > 0` on symmetric pairs. -/
theorem purely_odd_network_expressivity_nogo {X : Type*} [Neg X]
    (M : X → ℝ) (h_odd : ∀ x : X, M (-x) = -M x)
    (x₀ : X) (y_target : ℝ) (hy : y_target ≠ 0) :
    ((M x₀ - y_target) ^ 2 + (M (-x₀) - y_target) ^ 2) / 2 ≥ y_target ^ 2 ∧
    0 < y_target ^ 2 := by
  rw [h_odd x₀]
  have hid : ((M x₀ - y_target) ^ 2 + (-M x₀ - y_target) ^ 2) / 2 = (M x₀) ^ 2 + y_target ^ 2 := by ring
  rw [hid]
  exact ⟨by nlinarith [sq_nonneg (M x₀)], sq_pos_of_ne_zero hy⟩

/-- Exact `SwiGLU` DC rectifier identity `silu z - silu (-z) = z` and quadratic ray blowup vs.
Cauchy-damped `O(1)` parity breaking `(z²) / (1 + z² / τ²) < τ²`. -/
theorem swiglu_parity_decomposition_massive_activation_vs_bounded_parity_breaking
    (z u r g₀ u₀ τ : ℝ) (hτ : 0 < τ) :
    let dc_swiglu := silu z * u + silu (-z) * (-u)
    let dc_ray := silu (r * g₀) * (r * u₀) + silu (-(r * g₀)) * (-(r * u₀))
    (silu z - silu (-z) = z) ∧
    (dc_swiglu = z * u) ∧
    (dc_ray = r ^ 2 * (g₀ * u₀)) ∧
    ((z ^ 2) / (1 + z ^ 2 / τ ^ 2) < τ ^ 2) := by
  dsimp only
  have hsilu_diff : ∀ w : ℝ, silu w - silu (-w) = w := by
    intro w; unfold silu
    have hp1 : 0 < 1 + Real.exp (-w) := by linarith [Real.exp_pos (-w)]
    have hp2 : 0 < 1 + Real.exp w := by linarith [Real.exp_pos w]
    have hmul_exp : Real.exp (-w) * Real.exp w = 1 := by rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
    rw [neg_neg]; field_simp [ne_of_gt hp1, ne_of_gt hp2]
    have hring :
        w * (1 + Real.exp (-w)) * (1 + Real.exp w) =
          w * (1 + Real.exp w + (1 + Real.exp (-w))) + w * (Real.exp (-w) * Real.exp w - 1) := by ring
    rw [hmul_exp] at hring; linarith
  have hdc : silu z * u + silu (-z) * (-u) = z * u := by
    calc silu z * u + silu (-z) * (-u) = (silu z - silu (-z)) * u := by ring
      _ = z * u := by rw [hsilu_diff z]
  have hdc_ray : silu (r * g₀) * (r * u₀) + silu (-(r * g₀)) * (-(r * u₀)) = r ^ 2 * (g₀ * u₀) := by
    calc silu (r * g₀) * (r * u₀) + silu (-(r * g₀)) * (-(r * u₀))
        = (silu (r * g₀) - silu (-(r * g₀))) * (r * u₀) := by ring
      _ = r ^ 2 * (g₀ * u₀) := by rw [hsilu_diff (r * g₀)]; ring
  refine ⟨hsilu_diff z, hdc, hdc_ray, ?_⟩
  have hτ2_pos : 0 < τ ^ 2 := pow_pos hτ 2
  have hden_pos : 0 < 1 + z ^ 2 / τ ^ 2 := by positivity
  rw [div_lt_iff₀ hden_pos]
  have hrhs : τ ^ 2 * (1 + z ^ 2 / τ ^ 2) = τ ^ 2 + z ^ 2 := by field_simp [ne_of_gt hτ2_pos]
  linarith [hrhs, hτ2_pos]

/-! ## 2. Rotational Curl Mechanics, Symmetric Potential Trade-Offs, & `cSwiGLU` Lipschitz Bounds -/

/-- Skew-symmetric bilinear curl form for a rank-1 Jacobian `c • (w_d ⊗ w_uᵀ)`. -/
def rankOneSkewCurl {d : ℕ} (c : ℝ) (w_d w_u u v : Fin d → ℝ) : ℝ :=
  (1 / 2 : ℝ) * c * (dotProduct w_d u * dotProduct w_u v - dotProduct w_d v * dotProduct w_u u)

/-- Un-gated monotone 2-matrix FFNs (`0 ≤ dsigma`) cannot reverse curl orientation across inputs. -/
theorem two_matrix_monotone_ffn_nonreversible_curl {d : ℕ}
    (dsigma : ℝ → ℝ) (hmono : ∀ z : ℝ, 0 ≤ dsigma z)
    (w_d w_u u v : Fin d → ℝ) :
    ∀ x₁ x₂ : Fin d → ℝ,
      ¬ (0 < rankOneSkewCurl (dsigma (dotProduct w_u x₁)) w_d w_u u v ∧
         rankOneSkewCurl (dsigma (dotProduct w_u x₂)) w_d w_u u v < 0) := by
  intro x₁ x₂ ⟨hpos, hneg⟩
  unfold rankOneSkewCurl at hpos hneg
  set wedge := dotProduct w_d u * dotProduct w_u v - dotProduct w_d v * dotProduct w_u u
  have hd1 : 0 ≤ (1 / 2 : ℝ) * dsigma (dotProduct w_u x₁) := mul_nonneg (by norm_num) (hmono _)
  have hd2 : 0 ≤ (1 / 2 : ℝ) * dsigma (dotProduct w_u x₂) := mul_nonneg (by norm_num) (hmono _)
  have hw_pos : 0 < wedge := by
    by_contra hle; push Not at hle
    linarith [mul_nonpos_of_nonneg_of_nonpos hd1 hle]
  linarith [mul_nonneg hd2 (le_of_lt hw_pos)]

/-- Exact Jacobian action `J_GLU(x) v` of a single `GLU` neuron. -/
def gluUnitJacobianApply {d : ℕ}
    (sigma dsigma : ℝ → ℝ) (w_d w_g w_u x v : Fin d → ℝ) : Fin d → ℝ :=
  (sigma (dotProduct w_g x) * dotProduct w_u v +
    dotProduct w_u x * dsigma (dotProduct w_g x) * dotProduct w_g v) • w_d

/-- Skew-symmetric curl quadratic form `<u, Ω_GLU(x) v>` of a `GLU` neuron. -/
def gluUnitSkewCurl {d : ℕ}
    (sigma dsigma : ℝ → ℝ) (w_d w_g w_u x u v : Fin d → ℝ) : ℝ :=
  (1 / 2 : ℝ) * (dotProduct u (gluUnitJacobianApply sigma dsigma w_d w_g w_u x v) -
                 dotProduct v (gluUnitJacobianApply sigma dsigma w_d w_g w_u x u))

/-- `SwiGLU` (`sigma 0 = 0`, `0 < dsigma 0`) achieves zero origin Jacobian and input-reversible curl. -/
theorem swiglu_input_reversible_orientable_curl_and_zero_origin_jacobian {d : ℕ}
    (sigma dsigma : ℝ → ℝ) (h0 : sigma 0 = 0) (hd0 : 0 < dsigma 0)
    (w_d w_g w_u x u v : Fin d → ℝ)
    (hgate0 : dotProduct w_g x = 0)
    (hup_pos : 0 < dotProduct w_u x)
    (hwedge_pos : 0 < dotProduct w_d u * dotProduct w_g v - dotProduct w_d v * dotProduct w_g u) :
    (∀ z : Fin d → ℝ, gluUnitJacobianApply sigma dsigma w_d w_g w_u 0 z = 0) ∧
    gluUnitSkewCurl sigma dsigma w_d w_g w_u (-x) u v =
      - gluUnitSkewCurl sigma dsigma w_d w_g w_u x u v ∧
    0 < gluUnitSkewCurl sigma dsigma w_d w_g w_u x u v ∧
    gluUnitSkewCurl sigma dsigma w_d w_g w_u (-x) u v < 0 := by
  have horigin : ∀ z : Fin d → ℝ, gluUnitJacobianApply sigma dsigma w_d w_g w_u 0 z = 0 :=
    fun z => by unfold gluUnitJacobianApply; simp [dotProduct_zero, h0]
  have hgate_neg : dotProduct w_g (-x) = 0 := by rw [dotProduct_neg, hgate0, neg_zero]
  have hcurl_eval : ∀ y : Fin d → ℝ, dotProduct w_g y = 0 →
      gluUnitSkewCurl sigma dsigma w_d w_g w_u y u v =
        (1 / 2 : ℝ) * dotProduct w_u y * dsigma 0 *
          (dotProduct w_d u * dotProduct w_g v - dotProduct w_d v * dotProduct w_g u) := by
    intro y hy
    unfold gluUnitSkewCurl gluUnitJacobianApply
    rw [hy, h0, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul,
      dotProduct_comm u w_d, dotProduct_comm v w_d]; ring
  have hx_val := hcurl_eval x hgate0
  have hnx_val := hcurl_eval (-x) hgate_neg
  have hodd : gluUnitSkewCurl sigma dsigma w_d w_g w_u (-x) u v =
      - gluUnitSkewCurl sigma dsigma w_d w_g w_u x u v := by
    rw [hnx_val, hx_val, dotProduct_neg]; ring
  have hpos_x : 0 < gluUnitSkewCurl sigma dsigma w_d w_g w_u x u v := by
    rw [hx_val]; exact mul_pos (mul_pos (mul_pos (by norm_num) hup_pos) hd0) hwedge_pos
  exact ⟨horigin, hodd, hpos_x, by linarith⟩

/-- Symmetric potential MLP `-Wᵀ diag(D) W` has identically zero Jacobian curl. -/
theorem symmetricPotentialMLP_jacobian_zero_curl {m d : ℕ}
    (W : Matrix (Fin m) (Fin d) ℝ) (diagD : Fin m → ℝ) :
    let J := -(Wᵀ * Matrix.diagonal diagD * W)
    Jᵀ = J ∧ J - Jᵀ = 0 := by
  intro J
  have hsymm : Jᵀ = J := by
    dsimp only [J]
    rw [Matrix.transpose_neg, Matrix.transpose_mul, Matrix.transpose_mul,
      Matrix.transpose_transpose, Matrix.diagonal_transpose, Matrix.mul_assoc]
  exact ⟨hsymm, sub_eq_zero.mpr hsymm.symm⟩

/-- At `50%` of `SwiGLU`'s parameter budget, `SymmetricPotentialMLP` gives `1.5×` wider hidden dimension. -/
theorem symmetricPotentialMLP_compact50_rank_per_param_advantage
    (d k : ℕ) (hk : 1 ≤ k) :
    let m := 2 * k
    let m_sym := 3 * k
    2 * symPotentialParamCount d m_sym = swigluParamCount d m ∧
    m < m_sym ∧
    2 * m_sym = 3 * m := by
  intro m m_sym; unfold symPotentialParamCount swigluParamCount
  exact ⟨by ring, by omega, by ring⟩

/-- Tying fraction `ρ_sym ∈ (0, 1]` of FFN weights reduces synaptic associative DoF. -/
theorem symmetric_ffn_dof_reduction_vs_unconstrained_swiglu
    (m d ρ_sym κ_bits : ℝ)
    (hm : 0 < m) (hd : 0 < d) (hρ0 : 0 < ρ_sym) (hκ : 0 < κ_bits) :
    let dof_swiglu := 3 * m * d
    let dof_portham := (3 - ρ_sym) * m * d
    dof_portham < dof_swiglu ∧
    κ_bits * dof_portham < κ_bits * dof_swiglu := by
  dsimp only
  have hdof_lt : (3 - ρ_sym) * m * d < 3 * m * d := by nlinarith [mul_pos hρ0 (mul_pos hm hd)]
  exact ⟨hdof_lt, mul_lt_mul_of_pos_left hdof_lt hκ⟩

/-- `SwiGLU` quadratic ray blowup `Θ(t²)` vs. `RelSiLU-GLU` global linear bound `O(t)`. -/
theorem swiglu_quadratic_ray_blowup_vs_relsilu_linear_bound
    (g u τ t : ℝ) (hg : 0 < g) (hu : 0 < u) (hτ : 0 < τ) (ht : 0 < t) :
    (1 / 2 : ℝ) * g * u * t ^ 2 ≤ siluReal (t * g) * (t * u) ∧
    (∀ z : ℝ, |relSiluReal τ z| ≤ τ) ∧
    |relSiluReal τ (t * g) * (t * u)| ≤ τ * u * t := by
  have htg_pos : 0 < t * g := mul_pos ht hg
  have hexp_le1 : Real.exp (-(t * g)) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have hden_pos : 0 < 1 + Real.exp (-(t * g)) := by linarith [Real.exp_pos (-(t * g))]
  have hsilu_lb : (1 / 2 : ℝ) * (t * g) ≤ siluReal (t * g) := by
    unfold siluReal silu
    rw [mul_comm (1 / 2 : ℝ), mul_one_div, div_le_div_iff₀ (by norm_num : (0 : ℝ) < 2) hden_pos]
    nlinarith
  have htu_nonneg : 0 ≤ t * u := le_of_lt (mul_pos ht hu)
  have hquad : (1 / 2 : ℝ) * g * u * t ^ 2 ≤ siluReal (t * g) * (t * u) := by
    calc (1 / 2 : ℝ) * g * u * t ^ 2 = ((1 / 2 : ℝ) * (t * g)) * (t * u) := by ring
      _ ≤ siluReal (t * g) * (t * u) := mul_le_mul_of_nonneg_right hsilu_lb htu_nonneg
  have hcap : ∀ z : ℝ, |relSiluReal τ z| ≤ τ := by
    intro z; unfold relSiluReal relSilu silu
    have hden_z : 1 < 1 + Real.exp (-z) := by linarith [Real.exp_pos (-z)]
    have hsilu_abs : |z / (1 + Real.exp (-z))| ≤ |z| := by
      rw [abs_div, abs_of_pos (by linarith : 0 < 1 + Real.exp (-z))]
      exact div_le_self (abs_nonneg z) (le_of_lt hden_z)
    have hsq_pos : 0 < Real.sqrt (1 + (z / τ) ^ 2) := Real.sqrt_pos.mpr (by positivity)
    rw [abs_div, abs_of_pos hsq_pos, div_le_iff₀ hsq_pos]
    have hz_eq : |z| = τ * Real.sqrt ((z / τ) ^ 2) := by
      rw [Real.sqrt_sq_eq_abs, abs_div, abs_of_pos hτ]; field_simp [ne_of_gt hτ]
    exact le_trans hsilu_abs (hz_eq ▸ mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (by linarith)) (le_of_lt hτ))
  have hlin : |relSiluReal τ (t * g) * (t * u)| ≤ τ * u * t := by
    rw [abs_mul, abs_of_pos (mul_pos ht hu)]
    calc |relSiluReal τ (t * g)| * (t * u) ≤ τ * (t * u) :=
          mul_le_mul_of_nonneg_right (hcap (t * g)) htu_nonneg
      _ = τ * u * t := by ring
  exact ⟨hquad, hcap, hlin⟩

/-- Unbounded `SwiGLU` `u`-Jacobian vs. `cSwiGLU` strict `< τ` global Lipschitz gate. -/
theorem swiglu_unbounded_up_jacobian_vs_cswiglu_global_lipschitz_gate
    (M g τ : ℝ) (hM : 0 < M) (hτ : 0 < τ) :
    (∃ g_big : ℝ, 0 < g_big ∧ M < g_big / (1 + Real.exp (-g_big))) ∧
    (|(g / (1 + Real.exp (-g))) / Real.sqrt (1 + g ^ 2 / τ ^ 2)| < τ) := by
  refine ⟨?_, ?_⟩
  · let g_big := 2 * (M + 1)
    have hg_pos : 0 < g_big := by dsimp [g_big]; linarith
    refine ⟨g_big, hg_pos, ?_⟩
    have hexp_lt1 : Real.exp (-g_big) < 1 := Real.exp_lt_one_iff.mpr (by linarith)
    have hgt : g_big / 2 < g_big / (1 + Real.exp (-g_big)) :=
      div_lt_div_of_pos_left hg_pos (by positivity) (by linarith)
    have hhalf : g_big / 2 = M + 1 := by dsimp [g_big]; ring
    linarith
  · have hτ2 : 0 < τ ^ 2 := pow_pos hτ 2
    have hden_exp : 1 < 1 + Real.exp (-g) := by linarith [Real.exp_pos (-g)]
    have hsilu_le : |g / (1 + Real.exp (-g))| ≤ |g| := by
      rw [abs_div, abs_of_pos (by linarith : 0 < 1 + Real.exp (-g))]
      exact div_le_self (abs_nonneg g) (le_of_lt hden_exp)
    have hrad_pos : 0 < 1 + g ^ 2 / τ ^ 2 := by
      linarith [div_nonneg (sq_nonneg g) (le_of_lt hτ2)]
    have hsqrt_pos : 0 < Real.sqrt (1 + g ^ 2 / τ ^ 2) := Real.sqrt_pos.mpr hrad_pos
    rw [abs_div, abs_of_pos hsqrt_pos]
    have hle1 := div_le_div_of_nonneg_right hsilu_le (le_of_lt hsqrt_pos)
    have hlt2 : |g| / Real.sqrt (1 + g ^ 2 / τ ^ 2) < τ := by
      rw [div_lt_iff₀ hsqrt_pos]
      have hsq_lt : |g| ^ 2 < (τ * Real.sqrt (1 + g ^ 2 / τ ^ 2)) ^ 2 := by
        rw [sq_abs, mul_pow, Real.sq_sqrt (le_of_lt hrad_pos)]
        have hrhs : τ ^ 2 * (1 + g ^ 2 / τ ^ 2) = τ ^ 2 + g ^ 2 := by field_simp [ne_of_gt hτ2]
        linarith
      nlinarith [abs_nonneg g, mul_pos hτ hsqrt_pos]
    exact lt_of_le_of_lt hle1 hlt2

/-- Simultaneous nonzero parity breaking, linear ray cap, and `< τ` gate bound for `cSwiGLU`. -/
theorem cswiglu_simultaneous_parity_expressivity_and_lipschitz_consistency
    (g u τ : ℝ) (hτ : 0 < τ) (hg : g ≠ 0) (hu : u ≠ 0) :
    let cswiglu : ℝ → ℝ → ℝ := fun x y =>
      ((x / (1 + Real.exp (-x))) / Real.sqrt (1 + x ^ 2 / τ ^ 2)) * y
    let even_part := cswiglu g u + cswiglu (-g) (-u)
    (even_part = (g * u) / Real.sqrt (1 + g ^ 2 / τ ^ 2)) ∧
    (even_part ≠ 0) ∧
    (|even_part| ≤ τ * |u|) := by
  dsimp only
  have hτ2 : 0 < τ ^ 2 := pow_pos hτ 2
  have hrad_pos : 0 < 1 + g ^ 2 / τ ^ 2 := by linarith [div_nonneg (sq_nonneg g) (le_of_lt hτ2)]
  have hsqrt_pos : 0 < Real.sqrt (1 + g ^ 2 / τ ^ 2) := Real.sqrt_pos.mpr hrad_pos
  have hsilu_diff : g / (1 + Real.exp (-g)) - (-g) / (1 + Real.exp g) = g := by
    have hd1 : 1 + Real.exp (-g) ≠ 0 := ne_of_gt (by linarith [Real.exp_pos (-g)])
    have hd2 : 1 + Real.exp g ≠ 0 := ne_of_gt (by linarith [Real.exp_pos g])
    have hexp_mul : Real.exp (-g) * Real.exp g = 1 := by rw [← Real.exp_add]; simp
    field_simp [hd1, hd2]
    have hprod : (1 + Real.exp (-g)) * (1 + Real.exp g) =
        1 + Real.exp g + Real.exp (-g) + Real.exp (-g) * Real.exp g := by ring
    rw [hprod, hexp_mul]; ring
  have heven :
      ((g / (1 + Real.exp (-g))) / Real.sqrt (1 + g ^ 2 / τ ^ 2)) * u +
        (((-g) / (1 + Real.exp (-(-g)))) / Real.sqrt (1 + (-g) ^ 2 / τ ^ 2)) * (-u) =
        (g * u) / Real.sqrt (1 + g ^ 2 / τ ^ 2) := by
    simp only [neg_neg]
    have hsq_neg : (-g) ^ 2 = g ^ 2 := by ring
    rw [hsq_neg]
    calc ((g / (1 + Real.exp (-g))) / Real.sqrt (1 + g ^ 2 / τ ^ 2)) * u +
          (((-g) / (1 + Real.exp g)) / Real.sqrt (1 + g ^ 2 / τ ^ 2)) * (-u)
          = ((g / (1 + Real.exp (-g)) - (-g) / (1 + Real.exp g)) * u) / Real.sqrt (1 + g ^ 2 / τ ^ 2) := by ring
      _ = (g * u) / Real.sqrt (1 + g ^ 2 / τ ^ 2) := by rw [hsilu_diff]
  refine ⟨heven, by rw [heven]; exact div_ne_zero (mul_ne_zero hg hu) (ne_of_gt hsqrt_pos), ?_⟩
  rw [heven, abs_div, abs_mul, abs_of_pos hsqrt_pos, div_le_iff₀ hsqrt_pos]
  have hg_lt : |g| ≤ τ * Real.sqrt (1 + g ^ 2 / τ ^ 2) := by
    have hsq_le : |g| ^ 2 ≤ (τ * Real.sqrt (1 + g ^ 2 / τ ^ 2)) ^ 2 := by
      rw [sq_abs, mul_pow, Real.sq_sqrt (le_of_lt hrad_pos)]
      have hrhs : τ ^ 2 * (1 + g ^ 2 / τ ^ 2) = τ ^ 2 + g ^ 2 := by field_simp [ne_of_gt hτ2]
      linarith
    nlinarith [abs_nonneg g, mul_pos hτ hsqrt_pos]
  calc |g| * |u| ≤ (τ * Real.sqrt (1 + g ^ 2 / τ ^ 2)) * |u| :=
        mul_le_mul_of_nonneg_right hg_lt (abs_nonneg u)
    _ = τ * |u| * Real.sqrt (1 + g ^ 2 / τ ^ 2) := by ring

/-- **`cSwiGLU` (`relSilu`) Strict `< τ` Gate Cap & Exact Helmholtz Sink Partition Completeness**:
For any `τ > 0` and `(g, u) ∈ ℝ²`, the canonical `relSilu τ g` gate is strictly bounded by `< τ`
(giving global linear Lipschitz bound `|relSilu τ g * u| ≤ τ * |u|`), while adjoining the learnable
Helmholtz sink `exp(b_sink) > 0` to any `N`-token score vector `scores : Fin N → ℝ` guarantees a
strictly positive partition denominator and exact grand-canonical normalization
`(∑ i, p_tok i) + p_sink = 1`. -/
theorem cswiglu_lipschitz_tail_vs_helmholtz_sink_partition_completeness {N : ℕ}
    (τ g u b_sink : ℝ) (scores : Fin N → ℝ) (hτ : 0 < τ) :
    let Z_tot := (∑ j : Fin N, Real.exp (scores j)) + Real.exp b_sink
    let p_tok : Fin N → ℝ := fun i => Real.exp (scores i) / Z_tot
    let p_sink : ℝ := Real.exp b_sink / Z_tot
    (|relSilu τ g| < τ ∧ |relSilu τ g * u| ≤ τ * |u|) ∧
    ((∀ i : Fin N, 0 < p_tok i) ∧ 0 < p_sink ∧ (∑ i : Fin N, p_tok i) + p_sink = 1) := by
  dsimp only
  have hgate_lt : |relSilu τ g| < τ := by
    unfold relSilu silu
    rw [div_pow]
    exact (swiglu_unbounded_up_jacobian_vs_cswiglu_global_lipschitz_gate 1 g τ zero_lt_one hτ).2
  have hlip : |relSilu τ g * u| ≤ τ * |u| := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right (le_of_lt hgate_lt) (abs_nonneg u)
  have hctx_nn : 0 ≤ ∑ j : Fin N, Real.exp (scores j) :=
    Finset.sum_nonneg fun j _ => le_of_lt (Real.exp_pos (scores j))
  have hsink_pos : 0 < Real.exp b_sink := Real.exp_pos b_sink
  have hZ_pos : 0 < (∑ j : Fin N, Real.exp (scores j)) + Real.exp b_sink := by linarith
  refine ⟨⟨hgate_lt, hlip⟩, ⟨fun i => div_pos (Real.exp_pos (scores i)) hZ_pos,
    div_pos hsink_pos hZ_pos, ?_⟩⟩
  rw [← Finset.sum_div, ← add_div, div_self (ne_of_gt hZ_pos)]

/-! ## 3. `√d` Width Spikes, Walsh–Hadamard Incoherence, & Bilateral `bcSwiGLU` -/

/-- One-sided `cSwiGLU` (`|g_τ| ≤ τ`) still permits Cauchy–Schwarz linear branch spikes
`|⟨w_u, x⟩| ≤ c_w √d₁` on the `RMSNorm` sphere `‖x‖₂² = d₁`, growing strictly as width increases `d₁ < d₂`. -/
theorem one_sided_cswiglu_sqrt_d_width_spike_law
    (tau c_w g_tau : ℝ) {d1 d2 : ℕ}
    (w_u x : Fin d1 → ℝ)
    (htau : 0 < tau) (hcw : 0 < c_w) (hg : |g_tau| ≤ tau)
    (hw : normSq w_u ≤ c_w ^ 2) (hx : normSq x ≤ (d1 : ℝ))
    (hlt : d1 < d2) :
    (|g_tau * dotProduct w_u x| ≤ tau * c_w * Real.sqrt (d1 : ℝ)) ∧
    (tau * c_w * Real.sqrt (d1 : ℝ) < tau * c_w * Real.sqrt (d2 : ℝ)) := by
  refine ⟨?_, mul_lt_mul_of_pos_left
    (Real.sqrt_lt_sqrt (Nat.cast_nonneg d1) (Nat.cast_lt.mpr hlt)) (mul_pos htau hcw)⟩
  have hcs_sq : (dotProduct w_u x) ^ 2 ≤ (c_w * Real.sqrt (d1 : ℝ)) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg d1)]
    exact le_trans (cauchy_schwarz_fin w_u x)
      (mul_le_mul hw hx (normSq_nonneg x) (sq_nonneg c_w))
  have hdot_abs : |dotProduct w_u x| ≤ c_w * Real.sqrt (d1 : ℝ) := by
    have hrhs_nn : 0 ≤ c_w * Real.sqrt (d1 : ℝ) :=
      mul_nonneg (le_of_lt hcw) (Real.sqrt_nonneg _)
    calc
      |dotProduct w_u x| = Real.sqrt ((dotProduct w_u x) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
      _ ≤ Real.sqrt ((c_w * Real.sqrt (d1 : ℝ)) ^ 2) := Real.sqrt_le_sqrt hcs_sq
      _ = c_w * Real.sqrt (d1 : ℝ) := Real.sqrt_sq hrhs_nn
  rw [abs_mul, mul_assoc]
  exact mul_le_mul hg hdot_abs (abs_nonneg _) (le_of_lt htau)

/-- Uniform quantizer zero-erasure deadzone `|a_i| < M / (2 B)`. -/
theorem uniform_quantizer_deadzone_erasure_theorem
    (M a_i : ℝ) (B1 B2 : ℝ)
    (hM : 0 < M) (hB1 : 0 < B1) (hB_lt : B1 < B2)
    (hDead : |a_i| < M / (2 * B1)) :
    let delta1 := M / B1
    |a_i| / delta1 < 1 / 2 ∧ M / (2 * B2) < M / (2 * B1) := by
  dsimp only
  have hdelta1 : 0 < M / B1 := div_pos hM hB1
  constructor
  · rw [div_lt_iff₀ hdelta1, show (1 / 2 : ℝ) * (M / B1) = M / (2 * B1) by ring]; exact hDead
  · exact div_lt_div_of_pos_left hM (by linarith) (by linarith)

/-- Exact functional invariance `(W_down * Hᵀ) *ᵥ (H *ᵥ a) = W_down *ᵥ a` of orthogonal Hadamard ports. -/
theorem orthogonal_hadamard_port_exact_functional_invariance
    {d m : Type*} [Fintype m] [DecidableEq m]
    (W_down : Matrix d m ℝ) (H : Matrix m m ℝ) (a : m → ℝ)
    (hOrth : Hᵀ * H = 1) :
    (W_down * Hᵀ) *ᵥ (H *ᵥ a) = W_down *ᵥ a := by
  rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, hOrth, Matrix.mul_one]

/-- `1/√m`-incoherent Hadamard ports reduce 1-sparse channel spikes to `|s| / √m < |s|`. -/
theorem incoherent_hadamard_spike_crest_reduction_by_sqrt_m
    {m : Type*} [Fintype m] [DecidableEq m]
    (H : Matrix m m ℝ) (j0 : m) (s : ℝ)
    (hm_gt1 : 1 < (Fintype.card m : ℝ)) (hs : s ≠ 0)
    (hInc : ∀ i j, |H i j| ≤ 1 / Real.sqrt (Fintype.card m : ℝ)) :
    (∀ i, |(H *ᵥ (s • Pi.single j0 (1 : ℝ))) i| ≤ |s| / Real.sqrt (Fintype.card m : ℝ)) ∧
    |s| / Real.sqrt (Fintype.card m : ℝ) < |s| := by
  constructor
  · intro i
    have hmv : (H *ᵥ (s • Pi.single j0 (1 : ℝ))) i = s * H i j0 := by
      rw [Matrix.mulVec_smul, Matrix.mulVec_single_one]; rfl
    rw [hmv, abs_mul]
    simpa [div_eq_mul_inv] using mul_le_mul_of_nonneg_left (hInc i j0) (abs_nonneg s)
  · have hsqrt_gt1 : 1 < Real.sqrt (Fintype.card m : ℝ) := by
      rw [← Real.sqrt_one]; exact Real.sqrt_lt_sqrt (by norm_num) hm_gt1
    exact div_lt_self (abs_pos.mpr hs) hsqrt_gt1

/-- Block-diagonal tiled Hadamard ports preserve exact readout and reduce tile spikes by `√|b|`. -/
theorem block_diagonal_hadamard_port_invariance_and_tile_spike_reduction
    {d t b : Type*} [Fintype t] [Fintype b] [DecidableEq b]
    (W : t → Matrix d b ℝ) (H_b : Matrix b b ℝ) (a : t → b → ℝ)
    (j0 : b) (s : ℝ)
    (hOrth : H_bᵀ * H_b = 1) (hb_gt1 : 1 < (Fintype.card b : ℝ)) (hs : s ≠ 0)
    (hInc : ∀ i j, |H_b i j| ≤ 1 / Real.sqrt (Fintype.card b : ℝ)) :
    (∑ k : t, (W k * H_bᵀ) *ᵥ (H_b *ᵥ a k)) = (∑ k : t, W k *ᵥ a k) ∧
    (∀ i : b, |(H_b *ᵥ (s • Pi.single j0 (1 : ℝ))) i| ≤ |s| / Real.sqrt (Fintype.card b : ℝ)) ∧
    |s| / Real.sqrt (Fintype.card b : ℝ) < |s| := by
  have hTile := incoherent_hadamard_spike_crest_reduction_by_sqrt_m H_b j0 s hb_gt1 hs hInc
  exact ⟨Finset.sum_congr rfl fun k _ =>
    orthogonal_hadamard_port_exact_functional_invariance (W k) H_b (a k) hOrth, hTile.1, hTile.2⟩

/-- Bilateral `bcSwiGLU` enforces dimension-free `|g_τ * cLinear u τ_u| ≤ τ_g * τ_u`. -/
theorem bilateral_cswiglu_dimension_free_linf_bound_and_odd_parity
    (u tau_u g_tau tau_g : ℝ)
    (htau_u : 0 < tau_u) (hg : |g_tau| ≤ tau_g) :
    cLinear (-u) tau_u = - cLinear u tau_u ∧
    |cLinear u tau_u| < tau_u ∧
    |g_tau * cLinear u tau_u| ≤ tau_g * tau_u := by
  have hsq_pos : 0 < 1 + (u / tau_u) ^ 2 := by positivity
  have hsqrt_pos : 0 < Real.sqrt (1 + (u / tau_u) ^ 2) := Real.sqrt_pos.mpr hsq_pos
  refine ⟨?_, ?_, ?_⟩
  · unfold cLinear; rw [show (-u / tau_u) ^ 2 = (u / tau_u) ^ 2 by ring, neg_div]
  · unfold cLinear
    rw [abs_div, abs_of_nonneg (le_of_lt hsqrt_pos), div_lt_iff₀ hsqrt_pos]
    have hlt_sq : (|u| / tau_u) ^ 2 < 1 + (u / tau_u) ^ 2 := by rw [div_pow, sq_abs, ← div_pow]; linarith
    have h_abs_div : |u| / tau_u < Real.sqrt (1 + (u / tau_u) ^ 2) := by
      calc |u| / tau_u = Real.sqrt ((|u| / tau_u) ^ 2) :=
            (Real.sqrt_sq (div_nonneg (abs_nonneg u) (le_of_lt htau_u))).symm
        _ < Real.sqrt (1 + (u / tau_u) ^ 2) := Real.sqrt_lt_sqrt (sq_nonneg _) hlt_sq
    linarith [(div_lt_iff₀ htau_u).mp h_abs_div]
  · rw [abs_mul]
    have hcl_le : |cLinear u tau_u| ≤ tau_u := by
      unfold cLinear
      rw [abs_div, abs_of_nonneg (le_of_lt hsqrt_pos), div_le_iff₀ hsqrt_pos]
      have hle_sq : (|u| / tau_u) ^ 2 ≤ 1 + (u / tau_u) ^ 2 := by rw [div_pow, sq_abs, ← div_pow]; linarith
      have h_abs_le : |u| / tau_u ≤ Real.sqrt (1 + (u / tau_u) ^ 2) := by
        calc |u| / tau_u = Real.sqrt ((|u| / tau_u) ^ 2) :=
              (Real.sqrt_sq (div_nonneg (abs_nonneg u) (le_of_lt htau_u))).symm
          _ ≤ Real.sqrt (1 + (u / tau_u) ^ 2) := Real.sqrt_le_sqrt hle_sq
      linarith [(div_le_iff₀ htau_u).mp h_abs_le]
    exact mul_le_mul hg hcl_le (abs_nonneg _) (le_trans (abs_nonneg g_tau) hg)

/-! ## 4. Transcendental-Free Mixed-Parity Gates & Kahan Max-Scaling -/

/-- **Universal `Even × Odd` Algebraic `rsqrt` & Cayley–Stereographic `XOR` Gates**. -/
theorem universal_even_times_odd_bilinear_gate_algebraic_rsqrt_and_cayley_xor
    (Φ Ψ : ℝ → ℝ) (Mg Mu τ g u : ℝ)
    (hEven : ∀ x, Φ (-x) = Φ x) (hOdd : ∀ x, Ψ (-x) = -Ψ x)
    (hMg : 0 ≤ Mg) (hBg : ∀ x, |Φ x| ≤ Mg) (hBu : ∀ x, |Ψ x| ≤ Mu)
    (hτ : 0 < τ) :
    let ψ_alg : ℝ → ℝ := fun z => (τ * z) / Real.sqrt (τ ^ 2 + z ^ 2)
    let φ_cay : ℝ → ℝ := fun z => (z ^ 2 - τ ^ 2) / (z ^ 2 + τ ^ 2)
    (Φ (-g) * Ψ (-u) = -(Φ g * Ψ u) ∧ |Φ g * Ψ u| ≤ Mg * Mu) ∧
    (ψ_alg (-u) = -ψ_alg u ∧ |ψ_alg u| < τ) ∧
    (φ_cay (-g) = φ_cay g ∧ |φ_cay g| ≤ 1 ∧ φ_cay 0 = -1 ∧ φ_cay (2 * τ) = 3 / 5) := by
  dsimp only
  have hτ_ne : τ ≠ 0 := ne_of_gt hτ
  have hden_pos : 0 < τ ^ 2 + u ^ 2 := by positivity
  have hsqrt_pos : 0 < Real.sqrt (τ ^ 2 + u ^ 2) := Real.sqrt_pos.mpr hden_pos
  have hgden_pos : 0 < g ^ 2 + τ ^ 2 := by positivity
  refine ⟨⟨by rw [hEven, hOdd]; ring, by rw [abs_mul]; exact mul_le_mul (hBg g) (hBu u) (abs_nonneg _) hMg⟩,
    ⟨by rw [show (-u) ^ 2 = u ^ 2 by ring]; ring, ?_⟩,
    ⟨by ring, ?_, by field_simp [hτ_ne]; ring, by field_simp [hτ_ne]; ring⟩⟩
  · have hu_lt : |u| < Real.sqrt (τ ^ 2 + u ^ 2) := by
      rw [← Real.sqrt_sq_eq_abs]
      exact Real.sqrt_lt_sqrt (sq_nonneg u) (by linarith [sq_pos_of_pos hτ])
    have habs_eq : |τ * u / Real.sqrt (τ ^ 2 + u ^ 2)| = τ * (|u| / Real.sqrt (τ ^ 2 + u ^ 2)) := by
      rw [abs_div, abs_mul, abs_of_pos hτ, abs_of_pos hsqrt_pos, mul_div_assoc]
    rw [habs_eq]
    exact mul_lt_of_lt_one_right hτ ((div_lt_one hsqrt_pos).mpr hu_lt)
  · rw [abs_div, abs_of_pos hgden_pos, div_le_one hgden_pos, abs_le]
    constructor <;> nlinarith

/-- **Kahan Max-Scaled Overflow-Free Algebraic & Stereographic Gates**:
Scaling by `max |z| τ` confines normalized squares strictly to `[1, 2]` while preserving exact outputs. -/
theorem max_scaled_algebraic_and_stereographic_gates_overflow_free_equivalence
    (u g τ : ℝ) (hτ : 0 < τ) :
    let mu := max |u| τ
    let mg := max |g| τ
    let us := u / mu
    let tus := τ / mu
    let gs := g / mg
    let tgs := τ / mg
    (1 ≤ tus ^ 2 + us ^ 2 ∧ tus ^ 2 + us ^ 2 ≤ 2) ∧
    ((τ * us) / Real.sqrt (tus ^ 2 + us ^ 2) = (τ * u) / Real.sqrt (τ ^ 2 + u ^ 2)) ∧
    ((gs ^ 2 - tgs ^ 2) / (gs ^ 2 + tgs ^ 2) = (g ^ 2 - τ ^ 2) / (g ^ 2 + τ ^ 2)) := by
  dsimp only
  have hmu_pos : 0 < max |u| τ := lt_of_lt_of_le hτ (le_max_right |u| τ)
  have hmu_ne : max |u| τ ≠ 0 := ne_of_gt hmu_pos
  have hmg_pos : 0 < max |g| τ := lt_of_lt_of_le hτ (le_max_right |g| τ)
  have hmg_ne : max |g| τ ≠ 0 := ne_of_gt hmg_pos
  have htus_le : τ / max |u| τ ≤ 1 := (div_le_one hmu_pos).mpr (le_max_right |u| τ)
  have htus_nn : 0 ≤ τ / max |u| τ := div_nonneg (le_of_lt hτ) (le_of_lt hmu_pos)
  have hus_abs_le : |u / max |u| τ| ≤ 1 := by
    rw [abs_div, abs_of_pos hmu_pos]; exact (div_le_one hmu_pos).mpr (le_max_left |u| τ)
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · rcases le_total |u| τ with hle | hge
    · rw [max_eq_right hle, div_self (ne_of_gt hτ)]; nlinarith [sq_nonneg (u / τ)]
    · have habs_ne : |u| ≠ 0 := ne_of_gt (lt_of_lt_of_le hτ hge)
      have hus_sq : (u / |u|) ^ 2 = 1 := by
        rw [div_pow, sq_abs, div_self (pow_ne_zero 2 (abs_ne_zero.mp habs_ne))]
      rw [max_eq_left hge, hus_sq]; nlinarith [sq_nonneg (τ / |u|)]
  · have h1 : (τ / max |u| τ) ^ 2 ≤ 1 := by nlinarith
    have h2 : (u / max |u| τ) ^ 2 ≤ 1 := by
      have hsq : |u / max |u| τ| ^ 2 ≤ 1 ^ 2 := pow_le_pow_left₀ (abs_nonneg _) hus_abs_le 2
      rwa [sq_abs, one_pow] at hsq
    linarith
  · have hsum_eq : (τ / max |u| τ) ^ 2 + (u / max |u| τ) ^ 2 = (τ ^ 2 + u ^ 2) / (max |u| τ) ^ 2 := by
      field_simp [hmu_ne]
    have hden_u_pos : 0 < τ ^ 2 + u ^ 2 := by positivity
    have hsqrt_pos : 0 < Real.sqrt (τ ^ 2 + u ^ 2) := Real.sqrt_pos.mpr hden_u_pos
    rw [hsum_eq, Real.sqrt_div (le_of_lt hden_u_pos), Real.sqrt_sq (le_of_lt hmu_pos)]
    field_simp [hmu_ne, ne_of_gt hsqrt_pos]
  · have hgden_pos : 0 < g ^ 2 + τ ^ 2 := by positivity
    field_simp [hmg_ne, ne_of_gt hgden_pos]

/-- **Dimension-Free Bound & Exact Parity Decomposition of `boundedMixedParityGLU`**
(`bounded_mixed_parity_glu` in `mini_conserver.py` / `bounded_parity_glu(mode="algebraic_mixed")`):
`F(g, u) = ½ (Ψ_{τ_g}(g) + Φ_{τ_g}(g)) Ψ_{τ_u}(u)` satisfies `|F(g, u)| < τ_g * τ_u` for all
`(g, u) ∈ ℝ²`, decomposes into nonzero `ℤ₂`-even part `F(g, u) + F(-g, -u) = Ψ_{τ_g}(g) Ψ_{τ_u}(u)`
(breaking pure oddness whenever `g ≠ 0` and `u ≠ 0`) and `ℤ₂`-odd part
`F(g, u) - F(-g, -u) = Φ_{τ_g}(g) Ψ_{τ_u}(u)`. -/
theorem boundedMixedParityGLU_bounds_and_parity_decomposition
    (τ_g τ_u g u : ℝ) (hτg : 0 < τ_g) (hτu : 0 < τ_u) :
    (boundedMixedParityGLU τ_g τ_u g u + boundedMixedParityGLU τ_g τ_u (-g) (-u) =
      algebraicSphericalGate τ_g g * algebraicSphericalGate τ_u u) ∧
    (boundedMixedParityGLU τ_g τ_u g u - boundedMixedParityGLU τ_g τ_u (-g) (-u) =
      algebraicEvenGate τ_g g * algebraicSphericalGate τ_u u) ∧
    (g ≠ 0 → u ≠ 0 →
      boundedMixedParityGLU τ_g τ_u g u + boundedMixedParityGLU τ_g τ_u (-g) (-u) ≠ 0) ∧
    (|boundedMixedParityGLU τ_g τ_u g u| < τ_g * τ_u) := by
  have hodd_g : algebraicSphericalGate τ_g (-g) = -algebraicSphericalGate τ_g g := by
    unfold algebraicSphericalGate; rw [show (-g) ^ 2 = g ^ 2 by ring]; ring
  have heven_g : algebraicEvenGate τ_g (-g) = algebraicEvenGate τ_g g := by
    unfold algebraicEvenGate; ring
  have hodd_u : algebraicSphericalGate τ_u (-u) = -algebraicSphericalGate τ_u u := by
    unfold algebraicSphericalGate; rw [show (-u) ^ 2 = u ^ 2 by ring]; ring
  have hsum :
      boundedMixedParityGLU τ_g τ_u g u + boundedMixedParityGLU τ_g τ_u (-g) (-u) =
        algebraicSphericalGate τ_g g * algebraicSphericalGate τ_u u := by
    unfold boundedMixedParityGLU
    rw [hodd_g, heven_g, hodd_u]; ring
  have hdiff :
      boundedMixedParityGLU τ_g τ_u g u - boundedMixedParityGLU τ_g τ_u (-g) (-u) =
        algebraicEvenGate τ_g g * algebraicSphericalGate τ_u u := by
    unfold boundedMixedParityGLU
    rw [hodd_g, heven_g, hodd_u]; ring
  have hdeng_pos : 0 < τ_g ^ 2 + g ^ 2 := by positivity
  have hdenu_pos : 0 < τ_u ^ 2 + u ^ 2 := by positivity
  have hsqrtg_pos : 0 < Real.sqrt (τ_g ^ 2 + g ^ 2) := Real.sqrt_pos.mpr hdeng_pos
  have hsqrtu_pos : 0 < Real.sqrt (τ_u ^ 2 + u ^ 2) := Real.sqrt_pos.mpr hdenu_pos
  have hpsig_lt : |algebraicSphericalGate τ_g g| < τ_g := by
    unfold algebraicSphericalGate
    have hg_lt : |g| < Real.sqrt (τ_g ^ 2 + g ^ 2) := by
      rw [← Real.sqrt_sq_eq_abs]
      exact Real.sqrt_lt_sqrt (sq_nonneg g) (by linarith [sq_pos_of_pos hτg])
    rw [abs_div, abs_mul, abs_of_pos hτg, abs_of_pos hsqrtg_pos, mul_div_assoc]
    exact mul_lt_of_lt_one_right hτg ((div_lt_one hsqrtg_pos).mpr hg_lt)
  have hpsiu_le : |algebraicSphericalGate τ_u u| ≤ τ_u := by
    unfold algebraicSphericalGate
    have hu_le : |u| ≤ Real.sqrt (τ_u ^ 2 + u ^ 2) := by
      rw [← Real.sqrt_sq_eq_abs]
      exact Real.sqrt_le_sqrt (by linarith [sq_pos_of_pos hτu])
    rw [abs_div, abs_mul, abs_of_pos hτu, abs_of_pos hsqrtu_pos, mul_div_assoc]
    exact mul_le_of_le_one_right (le_of_lt hτu) ((div_le_one hsqrtu_pos).mpr hu_le)
  have hphig_nn : 0 ≤ algebraicEvenGate τ_g g := by
    unfold algebraicEvenGate; positivity
  have hphig_lt : algebraicEvenGate τ_g g < τ_g := by
    unfold algebraicEvenGate
    rw [div_lt_iff₀ hdeng_pos]
    nlinarith [pow_pos hτg 3]
  refine ⟨hsum, hdiff, ?_, ?_⟩
  · intro hg0 hu0
    rw [hsum]
    unfold algebraicSphericalGate
    exact mul_ne_zero
      (div_ne_zero (mul_ne_zero (ne_of_gt hτg) hg0) (ne_of_gt hsqrtg_pos))
      (div_ne_zero (mul_ne_zero (ne_of_gt hτu) hu0) (ne_of_gt hsqrtu_pos))
  · unfold boundedMixedParityGLU
    rw [abs_mul, abs_mul, show |(1 / 2 : ℝ)| = 1 / 2 by norm_num]
    have hgate_lt :
        |(1 / 2 : ℝ)| * |algebraicSphericalGate τ_g g + algebraicEvenGate τ_g g| < τ_g := by
      rw [show |(1 / 2 : ℝ)| = 1 / 2 by norm_num]
      have htri := abs_add_le (algebraicSphericalGate τ_g g) (algebraicEvenGate τ_g g)
      rw [abs_of_nonneg hphig_nn] at htri
      linarith
    have hprod_le :
        (1 / 2 : ℝ) * |algebraicSphericalGate τ_g g + algebraicEvenGate τ_g g| *
            |algebraicSphericalGate τ_u u| ≤
          (1 / 2 : ℝ) * |algebraicSphericalGate τ_g g + algebraicEvenGate τ_g g| * τ_u :=
      mul_le_mul_of_nonneg_left hpsiu_le (by positivity)
    have hgate_lt' :
        (1 / 2 : ℝ) * |algebraicSphericalGate τ_g g + algebraicEvenGate τ_g g| < τ_g := by
      simpa [show |(1 / 2 : ℝ)| = 1 / 2 by norm_num] using hgate_lt
    exact lt_of_le_of_lt hprod_le (mul_lt_mul_of_pos_right hgate_lt' hτu)

/-- Softmax attention weights with rotary/linear position frames `R_Q, R_K`, arbitrary
sign-invariant additive score bias `B : Fin T → Fin T → ℝ` (`ALiBi`, log-volume `+log ΔΩ_j`,
causal/SWA masks), and zero-value Helmholtz sink logit `b_sink : ℝ`. -/
def biasedSinkAttentionWeights {T d dk : ℕ}
    (W_Q W_K : Matrix (Fin dk) (Fin d) ℝ)
    (R_Q R_K : Fin T → Matrix (Fin dk) (Fin dk) ℝ)
    (scale : ℝ) (B : Fin T → Fin T → ℝ) (b_sink : ℝ)
    (X : Fin T → Fin d → ℝ) (i j : Fin T) : ℝ :=
  let score := fun u v =>
    dotProduct (R_Q u *ᵥ (W_Q *ᵥ X u)) (R_K v *ᵥ (W_K *ᵥ X v)) / scale + B u v
  Real.exp (score i j) /
    ((∑ s : Fin T, Real.exp (score i s)) + Real.exp b_sink)

/-- Single-head softmax attention with position frames `R_Q, R_K`, sign-invariant additive score
bias `B : Fin T → Fin T → ℝ`, and zero-value Helmholtz sink `b_sink : ℝ`. -/
def biasedSinkAttentionHead {T d dk dv : ℕ}
    (W_Q W_K : Matrix (Fin dk) (Fin d) ℝ)
    (R_Q R_K : Fin T → Matrix (Fin dk) (Fin dk) ℝ)
    (W_V : Matrix (Fin dv) (Fin d) ℝ)
    (W_O : Matrix (Fin d) (Fin dv) ℝ)
    (scale : ℝ) (B : Fin T → Fin T → ℝ) (b_sink : ℝ)
    (X : Fin T → Fin d → ℝ) : Fin T → Fin d → ℝ :=
  fun i => W_O *ᵥ (∑ j : Fin T,
    biasedSinkAttentionWeights W_Q W_K R_Q R_K scale B b_sink X i j • (W_V *ᵥ X j))

/-- **Biased & Sink-Augmented Attention Preserves Exact `ℤ₂` Oddness**:
Single-head softmax attention with arbitrary rotary/linear position frames `R_Q, R_K` (including
the identity frame `s_{ij}(X) = ⟨W_Q x_i, W_K x_j⟩ / scale + B i j`), arbitrary sign-invariant
additive score biases `B : Fin T → Fin T → ℝ`, and zero-value Helmholtz sink bias `b_sink : ℝ` has
strictly `ℤ₂`-even attention weights (`A(-X) = A(X)`) and strictly `ℤ₂`-odd output
(`attn(-X) = -attn(X)`), and any finite composition of `ℤ₂`-odd residual layers remains `ℤ₂`-odd. -/
theorem attention_with_even_biases_is_z2_odd {T d dk dv : ℕ}
    (W_Q W_K : Matrix (Fin dk) (Fin d) ℝ)
    (R_Q R_K : Fin T → Matrix (Fin dk) (Fin dk) ℝ)
    (W_V : Matrix (Fin dv) (Fin d) ℝ)
    (W_O : Matrix (Fin d) (Fin dv) ℝ)
    (scale : ℝ) (B : Fin T → Fin T → ℝ) (b_sink : ℝ)
    (X : Fin T → Fin d → ℝ)
    (layers : List ((Fin T → Fin d → ℝ) → (Fin T → Fin d → ℝ)))
    (hlayers_odd : ∀ F ∈ layers, ∀ Y : Fin T → Fin d → ℝ, F (-Y) = -F Y) :
    let idFrame : Fin T → Matrix (Fin dk) (Fin dk) ℝ := fun _ => 1
    (∀ i j : Fin T,
      dotProduct (W_Q *ᵥ (-X i)) (W_K *ᵥ (-X j)) / scale + B i j =
        dotProduct (W_Q *ᵥ X i) (W_K *ᵥ X j) / scale + B i j) ∧
    (∀ i j : Fin T,
      biasedSinkAttentionWeights W_Q W_K R_Q R_K scale B b_sink (-X) i j =
        biasedSinkAttentionWeights W_Q W_K R_Q R_K scale B b_sink X i j) ∧
    (biasedSinkAttentionHead W_Q W_K idFrame idFrame W_V W_O scale B b_sink (-X) =
      -biasedSinkAttentionHead W_Q W_K idFrame idFrame W_V W_O scale B b_sink X) ∧
    (biasedSinkAttentionHead W_Q W_K R_Q R_K W_V W_O scale B b_sink (-X) =
      -biasedSinkAttentionHead W_Q W_K R_Q R_K W_V W_O scale B b_sink X) ∧
    (layers.foldl (fun Y F => F Y) (-X) = -layers.foldl (fun Y F => F Y) X) := by
  intro idFrame
  have hmv_neg : ∀ {m n : ℕ} (M : Matrix (Fin m) (Fin n) ℝ) (v : Fin n → ℝ),
      M *ᵥ (-v) = -(M *ᵥ v) := fun M v => by
    ext r; simp [Matrix.mulVec, dotProduct]
  have hscore_gen :
      ∀ (FQ FK : Fin T → Matrix (Fin dk) (Fin dk) ℝ) (u v : Fin T),
        dotProduct (FQ u *ᵥ (W_Q *ᵥ ((-X) u))) (FK v *ᵥ (W_K *ᵥ ((-X) v))) / scale + B u v =
          dotProduct (FQ u *ᵥ (W_Q *ᵥ X u)) (FK v *ᵥ (W_K *ᵥ X v)) / scale + B u v := by
    intro FQ FK u v
    simp only [Pi.neg_apply, hmv_neg, neg_dotProduct, dotProduct_neg, neg_neg]
  have hweights_gen :
      ∀ (FQ FK : Fin T → Matrix (Fin dk) (Fin dk) ℝ) (i j : Fin T),
        biasedSinkAttentionWeights W_Q W_K FQ FK scale B b_sink (-X) i j =
          biasedSinkAttentionWeights W_Q W_K FQ FK scale B b_sink X i j := by
    intro FQ FK i j
    unfold biasedSinkAttentionWeights
    simp only [hscore_gen FQ FK]
  have hhead_gen :
      ∀ (FQ FK : Fin T → Matrix (Fin dk) (Fin dk) ℝ),
        biasedSinkAttentionHead W_Q W_K FQ FK W_V W_O scale B b_sink (-X) =
          -biasedSinkAttentionHead W_Q W_K FQ FK W_V W_O scale B b_sink X := by
    intro FQ FK
    ext i c
    unfold biasedSinkAttentionHead
    have hsum_neg :
        (∑ j : Fin T,
          biasedSinkAttentionWeights W_Q W_K FQ FK scale B b_sink (-X) i j • (W_V *ᵥ ((-X) j))) =
        -(∑ j : Fin T,
          biasedSinkAttentionWeights W_Q W_K FQ FK scale B b_sink X i j • (W_V *ᵥ X j)) := by
      simp only [hweights_gen FQ FK, Pi.neg_apply, hmv_neg, smul_neg, Finset.sum_neg_distrib]
    change (W_O *ᵥ (∑ j : Fin T,
      biasedSinkAttentionWeights W_Q W_K FQ FK scale B b_sink (-X) i j • (W_V *ᵥ ((-X) j)))) c =
      -(W_O *ᵥ (∑ j : Fin T,
        biasedSinkAttentionWeights W_Q W_K FQ FK scale B b_sink X i j • (W_V *ᵥ X j))) c
    rw [hsum_neg, hmv_neg, Pi.neg_apply]
  refine ⟨fun i j => by rw [hmv_neg, hmv_neg, neg_dotProduct, dotProduct_neg, neg_neg],
    hweights_gen R_Q R_K, hhead_gen idFrame idFrame, hhead_gen R_Q R_K, ?_⟩
  have hstack :
      ∀ (ls : List ((Fin T → Fin d → ℝ) → (Fin T → Fin d → ℝ)))
        (Z : Fin T → Fin d → ℝ),
        (∀ F ∈ ls, ∀ Y : Fin T → Fin d → ℝ, F (-Y) = -F Y) →
        ls.foldl (fun Y F => F Y) (-Z) = -ls.foldl (fun Y F => F Y) Z := by
    intro ls
    induction ls with
    | nil => intro Z _; rfl
    | cons F Fs ih =>
        intro Z hls
        simp only [List.foldl_cons]
        rw [hls F (by simp) Z]
        exact ih (F Z) (fun G hG Y => hls G (List.mem_cons_of_mem F hG) Y)
  exact hstack layers X hlayers_odd

end

end Conserver
