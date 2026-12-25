import Conserver.Core.NeuralPrimitives

/-!
# Metric-Measure Bundle Automorphisms & Hurwitz Division-Algebra Ports

**Monograph Alignment**: Chapter 3 (*Free Coordinates vs. Locked Interfaces: Absorption and Error Floors*,
`ch03_symmetry_and_conservation.tex`, §3.4–§3.5) & Chapter 2 (`ch02_mathematical_background.tex`, §2.2–§2.6)
**Python Counterpart**: `conserver/batch_section.py` (`Section`) &
`conserver/linear_and_gates.py` (`ConserverLinear`)

## Overview
`Conserver` models token, patch, and node representations as sections carrying fiber states in
`ℝ^d` alongside log-volume weights, acted on by `(O(d) × ℝ_{>0} × ℝ_{log Z})` and base re-indexings:
1. **Softmax Logit-Shift & Partition Scaling**: Uniform additive logit shifts `z_j ↦ z_j + c`
   leave finite-support softmax distributions invariant, while scaling background partition weight
   `Z_bg ↦ κ Z_bg` monotonically shifts target mass.
2. **Jacobian–Partition Semidirect Group Law**: Base re-indexings `φ : X → X` with positive
   density factor `J : X → ℝ` compose associatively via `(φ₂, J₂, c₂) ⋆ (φ₁, J₁, c₁) =
   (φ₁ ∘ φ₂, (J₁ ∘ φ₂) J₂, c₂ + c₁)` and preserve weighted Boltzmann–Gibbs factors
   `exp((g · s)(x)) (dΩ / J(x)) = exp(c) (exp(s(φ x)) dΩ)`.
3. **Vertical Polar, Mirror Parity, & `RoPE` Homomorphism**: `ropeMat2` defines a group
   homomorphism `(ℝ, +) → SO(2)`, `-1 ∈ O(d)` embeds `ℤ₂` parity inside `O(d)`, and `CO(d)` closes
   under composition.
4. **Hurwitz Division-Algebra Ports (`ℝ, ℂ, ℍ`) & Gauss `3-GEMM`**: Four-square quaternion norm
   multiplicativity, non-commutativity `i ⋆ j = k ≠ -k = j ⋆ i` of `ℍ`, `U(1)` radial oddness, and
   Gauss's `3-GEMM` complex matrix multiplication `(K₁ - K₂, K₃ - K₁ - K₂) = (A X - B Y, A Y + B X)`.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Softmax Logit-Shift Invariance & Jacobian–Partition Semidirect Law -/

/-- **Softmax Logit-Shift Invariance & Partition-Scaling Monotonicity**:
1. Shifting every logit `z j` on `Fin T` by `c : ℝ` leaves all softmax probabilities invariant.
2. Scaling positive background partition mass `Z_bg` by `0 < κ₁ < 1 < κ₂` strictly increases
   (`κ₁ < 1`) or decreases (`1 < κ₂`) foreground probability `E_sig / (E_sig + κ Z_bg)`. -/
theorem softmax_logit_shift_invariance_and_partition_law {T : ℕ}
    (z : Fin T → ℝ) (i : Fin T) (c E_sig Z_bg κ₁ κ₂ : ℝ)
    (hE : 0 < E_sig) (hZ : 0 < Z_bg)
    (hκ1_pos : 0 < κ₁) (hκ1_lt : κ₁ < 1) (hκ2_gt : 1 < κ₂) :
    (Real.exp (z i + c) / (∑ j : Fin T, Real.exp (z j + c)) =
      Real.exp (z i) / (∑ j : Fin T, Real.exp (z j))) ∧
    (E_sig / (E_sig + Z_bg) < E_sig / (E_sig + κ₁ * Z_bg)) ∧
    (E_sig / (E_sig + κ₂ * Z_bg) < E_sig / (E_sig + Z_bg)) := by
  refine ⟨?_, ?_, ?_⟩
  · have hsum : (∑ j : Fin T, Real.exp (z j + c)) = (∑ j : Fin T, Real.exp (z j)) * Real.exp c := by
      simp_rw [Real.exp_add]; rw [← Finset.sum_mul]
    rw [hsum, Real.exp_add, mul_div_mul_right _ _ (ne_of_gt (Real.exp_pos c))]
  · exact div_lt_div_of_pos_left hE (by positivity) (by nlinarith)
  · exact div_lt_div_of_pos_left hE (by positivity) (by nlinarith)

/-- Action of a Jacobian–partition automorphism `(φ, J, c)` on a log-density/logit field `s`:
`(g · s)(x) = s(φ(x)) + c + log J(x)`. -/
def radonNikodymAct {X : Type*} (φ : X → X) (J : X → ℝ) (c : ℝ) (s : X → ℝ) (x : X) : ℝ :=
  s (φ x) + c + Real.log (J x)

/-- Semidirect chain-rule multiplication `(φ₂, J₂, c₂) ⋆ (φ₁, J₁, c₁) = (φ₁ ∘ φ₂, (J₁ ∘ φ₂) * J₂, c₂ + c₁)`. -/
def radonNikodymComp {X : Type*}
    (g₂ g₁ : (X → X) × (X → ℝ) × ℝ) : (X → X) × (X → ℝ) × ℝ :=
  (g₁.1 ∘ g₂.1, fun x => g₁.2.1 (g₂.1 x) * g₂.2.1 x, g₂.2.2 + g₁.2.2)

/-- **Jacobian–Partition Semidirect Cocycle & Density Conservation**:
`radonNikodymComp` is associative, `radonNikodymAct` is a group action homomorphism on positive
densities `J > 0`, and `exp((g₁ · s)(x)) * (dΩ / J₁(x)) = exp(c₁) * (exp(s(φ₁ x)) * dΩ)`. -/
theorem radon_nikodym_semidirect_cocycle_unifies_partition_jacobian_laws {X : Type*}
    (g₁ g₂ g₃ : (X → X) × (X → ℝ) × ℝ)
    (s : X → ℝ) (x : X) (dΩ : ℝ)
    (hJ₁ : ∀ y : X, 0 < g₁.2.1 y) (hJ₂ : ∀ y : X, 0 < g₂.2.1 y) :
    (radonNikodymComp (radonNikodymComp g₃ g₂) g₁ =
      radonNikodymComp g₃ (radonNikodymComp g₂ g₁)) ∧
    (radonNikodymAct (g₁.1 ∘ g₂.1) (fun y => g₁.2.1 (g₂.1 y) * g₂.2.1 y) (g₂.2.2 + g₁.2.2) s x =
      radonNikodymAct g₂.1 g₂.2.1 g₂.2.2 (radonNikodymAct g₁.1 g₁.2.1 g₁.2.2 s) x) ∧
    (Real.exp (radonNikodymAct g₁.1 g₁.2.1 g₁.2.2 s x) * (dΩ / g₁.2.1 x) =
      Real.exp g₁.2.2 * (Real.exp (s (g₁.1 x)) * dΩ)) := by
  refine ⟨?_, ?_, ?_⟩
  · unfold radonNikodymComp
    ext y <;> simp [Function.comp_apply, mul_assoc, add_assoc]
  · unfold radonNikodymAct
    have h1 : g₁.2.1 (g₂.1 x) ≠ 0 := ne_of_gt (hJ₁ (g₂.1 x))
    have h2 : g₂.2.1 x ≠ 0 := ne_of_gt (hJ₂ x)
    simp only [Function.comp_apply]
    rw [Real.log_mul h1 h2]
    ring
  · unfold radonNikodymAct
    have hJx_pos : 0 < g₁.2.1 x := hJ₁ x
    have hJx_ne : g₁.2.1 x ≠ 0 := ne_of_gt hJx_pos
    rw [Real.exp_add, Real.exp_add, Real.exp_log hJx_pos]
    field_simp [hJx_ne]

/-! ## 2. Vertical Conformal-Orthogonal Group & `RoPE` Homomorphism -/

/-- **Vertical Polar Closure, Mirror Parity, & `RoPE` Homomorphism**:
`ropeMat2` maps `(ℝ, +) → SO(2)` homomorphically, `-1 ∈ O(d)` embeds `ℤ₂` mirror parity inside `O(d)`,
and `CO(d) = ℝ_{>0} × O(d)` closes under composition. -/
theorem bundle_automorphism_vertical_polar_parity_and_rope_holonomy_homomorphism {d : ℕ}
    (ω Δt₁ Δt₂ s₁ s₂ : ℝ)
    (R₁ R₂ : Matrix (Fin d) (Fin d) ℝ)
    (hR₁ : R₁ᵀ * R₁ = 1) (hR₂ : R₂ᵀ * R₂ = 1) (x : Fin d → ℝ) :
    (ropeMat2 0 = 1 ∧
      ropeMat2 (ω * (Δt₁ + Δt₂)) = ropeMat2 (ω * Δt₁) * ropeMat2 (ω * Δt₂)) ∧
    ((-1 : Matrix (Fin d) (Fin d) ℝ)ᵀ * (-1) = 1) ∧
    ((R₂ * R₁)ᵀ * (R₂ * R₁) = 1 ∧
      s₂ • (R₂ *ᵥ (s₁ • (R₁ *ᵥ x))) = (s₂ * s₁) • ((R₂ * R₁) *ᵥ x)) := by
  refine ⟨⟨?_, ?_⟩, ?_, ⟨?_, ?_⟩⟩
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [ropeMat2]
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [ropeMat2, mul_add, Real.cos_add, Real.sin_add, Matrix.mul_apply, Fin.sum_univ_two] <;>
      ring
  · simp
  · calc
      (R₂ * R₁)ᵀ * (R₂ * R₁) = R₁ᵀ * (R₂ᵀ * R₂) * R₁ := by
        simp [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = R₁ᵀ * R₁ := by rw [hR₂, Matrix.mul_one]
      _ = 1 := hR₁
  · rw [Matrix.mulVec_smul, smul_smul, Matrix.mulVec_mulVec]

/-! ## 3. Hurwitz Normed Division Algebras (`ℝ, ℂ, ℍ`) & Gauss `3-GEMM` -/

/-- **Hurwitz `ℍ` Norm Multiplicativity & Non-Commutativity, `U(1)` Parity, & Gauss `3-GEMM`**:
1. Quaternion multiplication `quatMul4` satisfies exact four-square norm multiplicativity
   `normSq (quatMul4 a b) = normSq a * normSq b` while being genuinely non-Abelian
   (`i ⋆ j = k ≠ -k = j ⋆ i`).
2. Radial `U(1)` activation `z ↦ φ(‖z‖²) z` preserves odd `ℤ₂` parity `f(-z) = -f(z)`.
3. Gauss's `3-GEMM` complex matrix product `K₁ = A X`, `K₂ = B Y`, `K₃ = (A + B)(X + Y)`
   recovers the imaginary block `K₃ - K₁ - K₂ = A Y + B X` alongside `K₁ - K₂ = A X - B Y`,
   whereas in the Cayley–Dickson decomposition `ℍ = ℂ ⊕ ℂ j` conjugation `j i = -i j` reverses sign
   (`(1 ⋆ j) ⋆ (i ⋆ j) = +i ≠ -i = -(1 ⋆ i)`), obstructing naive complex Gauss `a x - b y`. -/
theorem hurwitz_complex_quaternion_norm_multiplicativity_u1_parity_and_gauss_3gemm {r p s : ℕ}
    (a b : Fin 4 → ℝ) (φ : ℝ → ℝ) (z : Fin 2 → ℝ)
    (A B : Matrix (Fin r) (Fin p) ℝ) (X Y : Matrix (Fin p) (Fin s) ℝ) :
    let f_u1 : (Fin 2 → ℝ) → (Fin 2 → ℝ) := fun v => φ (normSq v) • v
    let q1 : Fin 4 → ℝ := ![1, 0, 0, 0]
    let qi : Fin 4 → ℝ := ![0, 1, 0, 0]
    let qj : Fin 4 → ℝ := ![0, 0, 1, 0]
    let K₁ := A * X
    let K₂ := B * Y
    let K₃ := (A + B) * (X + Y)
    (normSq (quatMul4 a b) = normSq a * normSq b ∧ quatMul4 qi qj ≠ quatMul4 qj qi) ∧
    (f_u1 (-z) = -f_u1 z) ∧
    (K₃ - K₁ - K₂ = A * Y + B * X ∧
      quatMul4 (quatMul4 q1 qj) (quatMul4 qi qj) ≠ -(quatMul4 q1 qi)) := by
  dsimp only
  refine ⟨⟨?_, ?_⟩, ?_, ⟨?_, ?_⟩⟩
  · simp [normSq, quatMul4, Fin.sum_univ_four]
    ring
  · intro heq
    have h3 := congr_fun heq 3
    simp [quatMul4] at h3
    norm_num at h3
  · have hn : normSq (-z) = normSq z := by
      unfold normSq; refine Finset.sum_congr rfl fun idx _ => by simp
    rw [hn]; ext idx; simp
  · rw [Matrix.add_mul, Matrix.mul_add, Matrix.mul_add]
    abel
  · intro heq
    have h1 := congr_fun heq 1
    simp [quatMul4] at h1
    norm_num at h1

end

end Conserver
