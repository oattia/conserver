import Conserver.Core.LinearAlgebra

/-!
# Canonical Neural Block & Discrete Trajectory Specifications

**Monograph Alignment**: Chapter 2 (`ch02_mathematical_background.tex`, §2.6) &
Chapters 1, 3, 5, 8–10 (`ch01_introduction.tex`, `ch03_symmetry_and_conservation.tex`,
`ch05_unshared_depth.tex`, `ch08_parity_and_activations.tex`, `ch09_epistemic_calibration.tex`,
`ch10_attention_and_memory.tex`)
**Python Counterpart**: `mini_conserver/mini_conserver.py`, `conserver/linear_and_gates.py`,
`conserver/ffn_moe_and_block.py`, & `conserver/latent_attention.py`

This module defines the finite-dimensional `ℝ` mathematical specifications of the core neural
network operators analyzed across the monograph and implemented in `mini_conserver` and `conserver`:
1. **Normalization & Hypersphere Projection**: `rmsNorm`, `epistemicNorm` (`EpistemicNorm` floor
   `s₀²`), `rmsSphereProject`, `layerNorm`, and `adaLNZeroBlock`.
2. **Gated & Bounded Mixed-Parity Nonlinearities**: `silu`, soft-capped `relSilu` (`cSwiGLU`),
   `cLinear`, `algebraicSphericalGate`, `algebraicEvenGate`, `stereographicEvenGate`,
   `boundedMixedParityGLU` (matching `bounded_mixed_parity_glu` / `mode="algebraic_mixed"`), and
   standard `swiglu`.
3. **Stateless Orthogonal Tangent Residual Split**: `tangentPiSplit` (matching
   `apply_tangent_pisplit` in `mini_conserver.py` and `conserver/ffn_moe_and_block.py`).
4. **Scaled Dot-Product Attention & Trajectory Differences**: `attentionScore`, `attentionWeights`,
   `attentionHead`, `discreteVel`, and `discreteAcc`.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Normalization & Hyperspherical Projection Operators -/

/-- Root-Mean-Square Layer Normalization (`RMSNorm`):
`rmsNorm(ε, γ, x)_i = γ_i * x_i / √((1/d) ∑_j x_j² + ε)`. -/
def rmsNorm {d : ℕ} (eps : ℝ) (gamma x : Fin d → ℝ) : Fin d → ℝ :=
  fun i => gamma i * (x i / Real.sqrt ((∑ j : Fin d, (x j) ^ 2) / (d : ℝ) + eps))

/-- Epistemic Output Normalization (`EpistemicNorm` in `conserver/linear_and_gates.py`):
`epistemicNorm(s₀, γ, x)_i = γ_i * x_i / √((1/d) ∑_j x_j² + s₀²)`. -/
def epistemicNorm {d : ℕ} (s₀ : ℝ) (gamma x : Fin d → ℝ) : Fin d → ℝ :=
  rmsNorm (s₀ ^ 2) gamma x

/-- Exact radial RMS hypersphere projection `Π_RMS(x) = √(d / ‖x‖₂²) • x` (`ε = 0` limit on `S^{d-1}(√d)`). -/
def rmsSphereProject {d : ℕ} (x : Fin d → ℝ) : Fin d → ℝ :=
  Real.sqrt ((d : ℝ) / normSq x) • x

/-- Standard mean-centered, variance-normalized `LayerNorm` without affine parameters. -/
def layerNorm {d : ℕ} (eps : ℝ) (x : Fin d → ℝ) : Fin d → ℝ :=
  let mu := (∑ j : Fin d, x j) / (d : ℝ)
  fun i => (x i - mu) / Real.sqrt ((∑ j : Fin d, (x j - mu) ^ 2) / (d : ℝ) + eps)

/-- Diffusion Transformer `adaLN-Zero` residual block:
`x + α * sublayer((1 + γ) * LayerNorm_ε(x) + β)`. -/
def adaLNZeroBlock {d : ℕ}
    (eps : ℝ) (alpha gamma beta : Fin d → ℝ)
    (sublayer : (Fin d → ℝ) → (Fin d → ℝ))
    (x : Fin d → ℝ) : Fin d → ℝ :=
  x + alpha * sublayer ((1 + gamma) * layerNorm eps x + beta)

/-! ## 2. Gated Nonlinearities & FFN Parameter Counts -/

/-- Sigmoid Linear Unit (`SiLU` / Swish-1): `silu(z) = z / (1 + exp(-z))`. -/
def silu (z : ℝ) : ℝ :=
  z / (1 + Real.exp (-z))

/-- Alias for scalar `silu` used in ray-asymptotic bounds. -/
abbrev siluReal : ℝ → ℝ := silu

/-- Relativistic soft-capped `RelSiLU_τ(z) = silu(z) / √(1 + (z/τ)²)`. -/
def relSilu (τ z : ℝ) : ℝ :=
  silu z / Real.sqrt (1 + (z / τ) ^ 2)

/-- Alias for `relSilu`. -/
abbrev relSiluReal : ℝ → ℝ → ℝ := relSilu

/-- Lorentz soft-capped odd linear branch `cLinear(u, τ_u) = u / √(1 + (u / τ_u)²)`. -/
def cLinear (u tau_u : ℝ) : ℝ :=
  u / Real.sqrt (1 + (u / tau_u) ^ 2)

/-- Bounded algebraic odd gate `Ψ_τ(u) = τ u / √(τ² + u²) ∈ (-τ, τ)`
(`algebraic_spherical_gate` in `conserver/linear_and_gates.py`). -/
def algebraicSphericalGate (τ u : ℝ) : ℝ :=
  (τ * u) / Real.sqrt (τ ^ 2 + u ^ 2)

/-- Nonnegative rational even gate `Φ_τ(g) = τ g² / (τ² + g²) ∈ [0, τ)`. -/
def algebraicEvenGate (τ g : ℝ) : ℝ :=
  (τ * g ^ 2) / (τ ^ 2 + g ^ 2)

/-- Signed stereographic rational even gate `(g² - τ²) / (g² + τ²) ∈ [-1, 1]`
(`stereographic_even_gate` in `conserver/linear_and_gates.py`). -/
def stereographicEvenGate (τ g : ℝ) : ℝ :=
  (g ^ 2 - τ ^ 2) / (g ^ 2 + τ ^ 2)

/-- Default `Conserver` mixed-parity rational gated unit
`F(g, u) = ½ (Ψ_{τ_g}(g) + Φ_{τ_g}(g)) Ψ_{τ_u}(u)`
(`bounded_mixed_parity_glu` in `mini_conserver.py` and `bounded_parity_glu(mode="algebraic_mixed")`
in `conserver/linear_and_gates.py`). -/
def boundedMixedParityGLU (τ_g τ_u g u : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (algebraicSphericalGate τ_g g + algebraicEvenGate τ_g g) *
    algebraicSphericalGate τ_u u

/-- Stateless 1-stream Cauchy-braked orthogonal tangent residual split
`h + (1 - μ_eff) u_∥ + u_⊥` with `μ_eff = μ / (1 + (‖u‖₂² / ‖h‖₂²) / τ²)`
(`apply_tangent_pisplit` in `mini_conserver.py` and `conserver/ffn_moe_and_block.py`). -/
def tangentPiSplit {d : ℕ} (μ τ : ℝ) (h u : Fin d → ℝ) : Fin d → ℝ :=
  if normSq h = 0 then h + u
  else
    let u_par := (dotProduct h u / normSq h) • h
    let u_perp := u - u_par
    let μ_eff := μ / (1 + (normSq u / normSq h) / (τ ^ 2))
    h + (1 - μ_eff) • u_par + u_perp

/-- Standard 3-matrix `SwiGLU` FFN block: `W_down (silu(W_gate x) ⊙ (W_up x))`. -/
def swiglu {d m : ℕ}
    (W_gate W_up : Matrix (Fin m) (Fin d) ℝ)
    (W_down : Matrix (Fin d) (Fin m) ℝ)
    (x : Fin d → ℝ) : Fin d → ℝ :=
  W_down.mulVec (fun j => silu ((W_gate.mulVec x) j) * (W_up.mulVec x) j)

/-- Parameter count `3 d m` of an unconstrained 3-matrix `SwiGLU` block of hidden width `m`. -/
def swigluParamCount (d m : ℕ) : ℕ := 3 * d * m

/-- Parameter count `d m` of a weight-tied symmetric potential MLP `-Wᵀ σ(W x)` of hidden width `m`. -/
def symPotentialParamCount (d m : ℕ) : ℕ := d * m

/-! ## 3. Scaled Dot-Product Attention Operators -/

/-- Pre-softmax scaled dot-product attention score `⟨W_Q x_t, W_K x_s⟩ / √dk`. -/
def attentionScore {T d dk : ℕ}
    (W_Q W_K : Matrix (Fin dk) (Fin d) ℝ)
    (X : Fin T → Fin d → ℝ) (t s : Fin T) : ℝ :=
  dotProduct (W_Q.mulVec (X t)) (W_K.mulVec (X s)) / Real.sqrt (dk : ℝ)

/-- Row-stochastic softmax attention weights `A_{t,s} = exp(score_{t,s}) / ∑_{s'} exp(score_{t,s'})`. -/
def attentionWeights {T d dk : ℕ}
    (W_Q W_K : Matrix (Fin dk) (Fin d) ℝ)
    (X : Fin T → Fin d → ℝ) (t s : Fin T) : ℝ :=
  Real.exp (attentionScore W_Q W_K X t s) /
    ∑ s' : Fin T, Real.exp (attentionScore W_Q W_K X t s')

/-- Single-head scaled dot-product attention `t ↦ W_O (∑_s A_{t,s} • (W_V x_s))`. -/
def attentionHead {T d dk dv : ℕ}
    (W_Q W_K : Matrix (Fin dk) (Fin d) ℝ)
    (W_V : Matrix (Fin dv) (Fin d) ℝ)
    (W_O : Matrix (Fin d) (Fin dv) ℝ)
    (X : Fin T → Fin d → ℝ) : Fin T → Fin d → ℝ :=
  fun t => W_O.mulVec (∑ s : Fin T, attentionWeights W_Q W_K X t s • W_V.mulVec (X s))

/-! ## 4. Discrete Depth Trajectory Differences -/

/-- Forward discrete depth velocity `Δh_l = h_{l+1} - h_l` (`l : Fin L`). -/
def discreteVel {L d : ℕ} (h : Fin (L + 1) → (Fin d → ℝ)) (l : Fin L) : Fin d → ℝ :=
  h l.succ - h l.castSucc

/-- Centered second difference (streamline acceleration / curvature)
`Δ²h_k = h_{k+2} - 2 h_{k+1} + h_k` at interior node `k.castSucc.succ` (`k : Fin M`). -/
def discreteAcc {M d : ℕ} (h : Fin (M + 2) → (Fin d → ℝ)) (k : Fin M) : Fin d → ℝ :=
  h k.succ.succ - (2 : ℝ) • h k.castSucc.succ + h k.castSucc.castSucc

end

end Conserver
