import Conserver.Part1Foundations.Ch04B_CovariantActionAndSymplecticGeometry
import Mathlib.Analysis.Complex.ExponentialBounds

/-!
# Damped Variational Momentum & Non-Conservative Curl Stability

**Monograph Alignment**: Chapter 5 (*Unshared Residual Stacks: Why Depth Momentum Washes Out and Precision Matters*,
`ch05_unshared_depth.tex`, §5.1–§5.2) & Chapter 6 (`ch06_loops_and_moe.tex`, §6.1)
**Python Counterpart**: `conserver/ffn_moe_and_block.py` & `conserver/conservation_diagnostics.py`

## Overview
Transformer sublayers (`Attention` + `SwiGLU`) have non-symmetric Jacobians `J ≠ Jᵀ` with nonzero
rotational curl `J - Jᵀ ≠ 0`:
1. **Exponentially Weighted Damped Variational Principle (`dampedVariationalAction`)**:
   Weighting discrete kinetic-minus-potential terms by `μ⁻ˡ` yields the damped momentum
   Euler–Lagrange equation `(q_{k+2} - q_{k+1}) - μ (q_{k+1} - q_k) = -∇V_{k+1}(q_{k+1})` and strict
   global action minimization on concave potentials.
2. **Non-Conservative Curl–Symplectic Identity (`dampedGeneralStep_omega_identity`)**:
   `ω(s₁, s₂) = μ ω((q₁, p₁), (q₂, p₂)) + ⟨q₁, (J - Jᵀ) q₂⟩` — showing why undamped `μ = 1`
   diverges linearly in phase-space area (`undamped_curl_linear_drift`) and spectrally by Vieta's
   root-product law (`undamped_curl_eigenvalue_instability`), whereas `0 ≤ μ < 1` enforces uniform
   boundedness `|ω_L| ≤ |ω_0| + B / (1 - μ)` across all depths `L`.
3. **Cayley Shadow-Hamiltonian Lyapunov Dissipation & Impulse-Conserving EMA/Nesterov**:
   Centered damping `μ = (1 - γ)/(1 + γ)` dissipates `H_shadow` monotonically, while EMA momentum
   shrinks uncorrelated jitter variance by `(1 - μ)/(1 + μ) < 1`.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Exponentially Weighted Damped Variational Principle -/

/-- Exponentially weighted discrete damped action `S[q] = ∑_{l=0}^M μ⁻ˡ ((1/2) ‖Δq_l‖² - V_l(q_l))`. -/
def dampedVariationalAction {M d : ℕ}
    (μ : ℝ) (V : Fin (M + 1) → (Fin d → ℝ) → ℝ)
    (q : Fin (M + 2) → (Fin d → ℝ)) : ℝ :=
  ∑ l : Fin (M + 1),
    (μ ^ (l : ℕ))⁻¹ * ((1 / 2 : ℝ) * normSq (discreteVel q l) - V l (q l.castSucc))

/-- Scaled damped Euler–Lagrange residual at interior layer `k : Fin M`. -/
def dampedVariationalELResidual {M d : ℕ}
    (μ : ℝ) (gradV : Fin (M + 1) → (Fin d → ℝ) → (Fin d → ℝ))
    (q : Fin (M + 2) → (Fin d → ℝ)) (k : Fin M) : Fin d → ℝ :=
  (μ ^ ((k : ℕ) + 1))⁻¹ •
    (-(discreteVel q k.succ - μ • discreteVel q k.castSucc) - gradV k.succ (q k.castSucc.succ))

/-- Exponentially weighted discrete summation by parts (`μ ≠ 0`). -/
theorem summation_by_parts_damped {M d : ℕ}
    {μ : ℝ} (hμ : μ ≠ 0)
    (q η : Fin (M + 2) → (Fin d → ℝ))
    (hη0 : η 0 = 0) (hηL : η (Fin.last (M + 1)) = 0) :
    (∑ l : Fin (M + 1), (μ ^ (l : ℕ))⁻¹ * dotProduct (discreteVel q l) (discreteVel η l)) =
      ∑ k : Fin M,
        (μ ^ ((k : ℕ) + 1))⁻¹ *
          dotProduct (-(discreteVel q k.succ - μ • discreteVel q k.castSucc)) (η k.castSucc.succ) := by
  have hsplit : ∀ l : Fin (M + 1),
      (μ ^ (l : ℕ))⁻¹ * dotProduct (discreteVel q l) (discreteVel η l) =
        (-(μ ^ (l : ℕ))⁻¹ * dotProduct (discreteVel q l) (η l.castSucc)) +
          ((μ ^ (l : ℕ))⁻¹ * dotProduct (discreteVel q l) (η l.succ)) := by
    intro l; simp only [discreteVel, dotProduct_sub]; ring
  simp_rw [hsplit]
  rw [sum_pairwise_rearrange_with_boundary
      (fun l u => -(μ ^ (l : ℕ))⁻¹ * dotProduct (discreteVel q l) u)
      (fun l u => (μ ^ (l : ℕ))⁻¹ * dotProduct (discreteVel q l) u) η]
  rw [hη0, hηL, dotProduct_zero, dotProduct_zero, mul_zero, mul_zero, add_zero, zero_add]
  refine Finset.sum_congr rfl fun k _ => ?_
  have hpow : (μ ^ (k.castSucc : ℕ))⁻¹ = (μ ^ ((k : ℕ) + 1))⁻¹ * μ := by
    have hk : (k.castSucc : ℕ) = (k : ℕ) := rfl
    rw [hk, pow_succ, mul_inv, mul_assoc, inv_mul_cancel₀ hμ, mul_one]
  have hpow_succ : (k.succ : ℕ) = (k : ℕ) + 1 := rfl
  rw [hpow, hpow_succ]
  simp only [dotProduct, Pi.neg_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul,
    Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => by ring

/-- First variation of `dampedVariationalAction` along fixed-endpoint `η`. -/
theorem dampedVariational_hasDerivAt {M d : ℕ}
    {μ : ℝ} (hμ : μ ≠ 0)
    (V : Fin (M + 1) → (Fin d → ℝ) → ℝ)
    (gradV : Fin (M + 1) → (Fin d → ℝ) → (Fin d → ℝ))
    (q η : Fin (M + 2) → (Fin d → ℝ))
    (hη0 : η 0 = 0) (hηL : η (Fin.last (M + 1)) = 0)
    (hV : ∀ l : Fin (M + 1), ∀ u : Fin d → ℝ,
      HasDerivAt (fun s : ℝ => V l (q l.castSucc + s • u))
        (dotProduct (gradV l (q l.castSucc)) u) 0) :
    HasDerivAt (fun s : ℝ => dampedVariationalAction μ V (fun i => q i + s • η i))
      (∑ k : Fin M, dotProduct (dampedVariationalELResidual μ gradV q k) (η k.castSucc.succ)) 0 := by
  unfold dampedVariationalAction
  have hsum : HasDerivAt
      (fun s : ℝ => ∑ l : Fin (M + 1),
        (μ ^ (l : ℕ))⁻¹ *
          ((1 / 2 : ℝ) * normSq (discreteVel (fun i => q i + s • η i) l) -
            V l (q l.castSucc + s • η l.castSucc)))
      (∑ l : Fin (M + 1),
        (μ ^ (l : ℕ))⁻¹ *
          (dotProduct (discreteVel q l) (discreteVel η l) -
            dotProduct (gradV l (q l.castSucc)) (η l.castSucc))) 0 := by
    refine HasDerivAt.fun_sum fun l _ => ?_
    have hkin : HasDerivAt
        (fun s : ℝ => (1 / 2 : ℝ) * normSq (discreteVel (fun i => q i + s • η i) l))
        (dotProduct (discreteVel q l) (discreteVel η l)) 0 := by
      refine (hasDerivAt_half_normSq (discreteVel q l) (discreteVel η l)).congr_of_eventuallyEq
        (Filter.Eventually.of_forall fun s => ?_)
      have hv : discreteVel (fun i => q i + s • η i) l = discreteVel q l + s • discreteVel η l := by
        ext j; simp [discreteVel]; ring
      dsimp only; rw [hv]
    exact (hkin.fun_sub (hV l (η l.castSucc))).const_mul (μ ^ (l : ℕ))⁻¹
  refine hsum.congr_deriv ?_
  have hsplit_sum :
      (∑ l : Fin (M + 1),
        (μ ^ (l : ℕ))⁻¹ *
          (dotProduct (discreteVel q l) (discreteVel η l) -
            dotProduct (gradV l (q l.castSucc)) (η l.castSucc))) =
      (∑ l : Fin (M + 1), (μ ^ (l : ℕ))⁻¹ * dotProduct (discreteVel q l) (discreteVel η l)) -
        ∑ l : Fin (M + 1), (μ ^ (l : ℕ))⁻¹ * dotProduct (gradV l (q l.castSucc)) (η l.castSucc) := by
    rw [← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl fun l _ => by ring
  rw [hsplit_sum, summation_by_parts_damped hμ q η hη0 hηL]
  have hpot_reidx :
      (∑ l : Fin (M + 1), (μ ^ (l : ℕ))⁻¹ * dotProduct (gradV l (q l.castSucc)) (η l.castSucc)) =
        ∑ k : Fin M,
          (μ ^ ((k : ℕ) + 1))⁻¹ * dotProduct (gradV k.succ (q k.castSucc.succ)) (η k.castSucc.succ) := by
    rw [Fin.sum_univ_succ, Fin.castSucc_zero, hη0, dotProduct_zero, mul_zero, zero_add]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hidx : k.succ.castSucc = k.castSucc.succ := by ext; simp
    have hps : (k.succ : ℕ) = (k : ℕ) + 1 := rfl
    rw [hidx, hps]
  rw [hpot_reidx, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp only [dampedVariationalELResidual, smul_dotProduct, smul_eq_mul, sub_dotProduct]; ring

/-- Damped Euler–Lagrange stationarity equivalence (`μ ≠ 0`). -/
theorem dampedVariational_euler_lagrange_iff {M d : ℕ}
    {μ : ℝ} (hμ : μ ≠ 0)
    (V : Fin (M + 1) → (Fin d → ℝ) → ℝ)
    (gradV : Fin (M + 1) → (Fin d → ℝ) → (Fin d → ℝ))
    (q : Fin (M + 2) → (Fin d → ℝ))
    (hV : ∀ l : Fin (M + 1), ∀ u : Fin d → ℝ,
      HasDerivAt (fun s : ℝ => V l (q l.castSucc + s • u))
        (dotProduct (gradV l (q l.castSucc)) u) 0) :
    (∀ η : Fin (M + 2) → (Fin d → ℝ), η 0 = 0 → η (Fin.last (M + 1)) = 0 →
      deriv (fun s : ℝ => dampedVariationalAction μ V (fun i => q i + s • η i)) 0 = 0) ↔
      ∀ k : Fin M, discreteVel q k.succ - μ • discreteVel q k.castSucc =
        -gradV k.succ (q k.castSucc.succ) := by
  have hw_ne : ∀ k : Fin M, (μ ^ ((k : ℕ) + 1))⁻¹ ≠ 0 :=
    fun k => inv_ne_zero (pow_ne_zero _ hμ)
  constructor
  · intro hstat k₀
    let r := dampedVariationalELResidual μ gradV q k₀
    let η := interiorBump k₀ r
    have hd := dampedVariational_hasDerivAt hμ V gradV q η
      (interiorBump_zero k₀ r) (interiorBump_last k₀ r) hV
    have h0 := hstat η (interiorBump_zero k₀ r) (interiorBump_last k₀ r)
    rw [hd.deriv] at h0
    have hbump :
        (∑ k : Fin M, dotProduct (dampedVariationalELResidual μ gradV q k) (η k.castSucc.succ)) =
          normSq r := by
      simp only [η, interiorBump_interior]
      have hite : ∀ k : Fin M,
          dotProduct (dampedVariationalELResidual μ gradV q k) (if k = k₀ then r else 0) =
            if k = k₀ then dotProduct (dampedVariationalELResidual μ gradV q k) r else 0 := by
        intro k; split_ifs <;> simp
      simp_rw [hite]; simp [r, normSq_eq_dotProduct]
    rw [hbump] at h0
    have hr0 : r = 0 := (normSq_eq_zero_iff r).mp h0
    have hinner : -(discreteVel q k₀.succ - μ • discreteVel q k₀.castSucc) -
        gradV k₀.succ (q k₀.castSucc.succ) = 0 :=
      (smul_eq_zero.mp hr0).resolve_left (hw_ne k₀)
    ext j
    have hj := congr_fun hinner j
    simp only [Pi.sub_apply, Pi.neg_apply, Pi.zero_apply] at hj ⊢; linarith
  · intro hel η hη0 hηL
    have hd := dampedVariational_hasDerivAt hμ V gradV q η hη0 hηL hV
    rw [hd.deriv]
    have hres0 : ∀ k : Fin M, dampedVariationalELResidual μ gradV q k = 0 := by
      intro k; unfold dampedVariationalELResidual; rw [hel k]; simp
    simp [hres0]

/-- Strict global optimality of damped momentum trajectories (`0 < μ`, concave `V_l`). -/
theorem dampedVariational_strict_global_min {M d : ℕ}
    {μ : ℝ} (hμ_pos : 0 < μ)
    (V : Fin (M + 1) → (Fin d → ℝ) → ℝ)
    (gradV : Fin (M + 1) → (Fin d → ℝ) → (Fin d → ℝ))
    {q η : Fin (M + 2) → (Fin d → ℝ)}
    (hconc : ∀ l : Fin (M + 1), ∀ x u : Fin d → ℝ, V l (x + u) ≤ V l x + dotProduct (gradV l x) u)
    (hel : ∀ k : Fin M, discreteVel q k.succ - μ • discreteVel q k.castSucc =
      -gradV k.succ (q k.castSucc.succ))
    (hη0 : η 0 = 0) (hηL : η (Fin.last (M + 1)) = 0) (hne : η ≠ 0) :
    dampedVariationalAction μ V q < dampedVariationalAction μ V (fun i => q i + η i) := by
  have hμ : μ ≠ 0 := hμ_pos.ne'
  have hw_pos : ∀ l : Fin (M + 1), 0 < (μ ^ (l : ℕ))⁻¹ :=
    fun l => inv_pos.mpr (pow_pos hμ_pos _)
  have hnorm_expand : ∀ a b : Fin d → ℝ,
      (1 / 2 : ℝ) * normSq (a + b) =
        (1 / 2 : ℝ) * normSq a + dotProduct a b + (1 / 2 : ℝ) * normSq b := by
    intro a b
    simp only [normSq, dotProduct, Pi.add_apply, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hvel_add : ∀ l : Fin (M + 1),
      discreteVel (fun i => q i + η i) l = discreteVel q l + discreteVel η l := by
    intro l; ext j; simp [discreteVel]; ring
  have hpot_bound : ∀ l : Fin (M + 1),
      (μ ^ (l : ℕ))⁻¹ * ((1 / 2 : ℝ) * normSq (discreteVel q l) - V l (q l.castSucc)) +
        (μ ^ (l : ℕ))⁻¹ * (dotProduct (discreteVel q l) (discreteVel η l) -
          dotProduct (gradV l (q l.castSucc)) (η l.castSucc)) +
        (μ ^ (l : ℕ))⁻¹ * ((1 / 2 : ℝ) * normSq (discreteVel η l)) ≤
      (μ ^ (l : ℕ))⁻¹ * ((1 / 2 : ℝ) * normSq (discreteVel (fun i => q i + η i) l) -
        V l (q l.castSucc + η l.castSucc)) := by
    intro l
    rw [hvel_add l, hnorm_expand]
    have hVle := hconc l (q l.castSucc) (η l.castSucc)
    have hw := le_of_lt (hw_pos l)
    nlinarith
  have hsum_le := Finset.sum_le_sum fun l (_ : l ∈ Finset.univ) => hpot_bound l
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib] at hsum_le
  have hfirst_zero :
      (∑ l : Fin (M + 1),
        (μ ^ (l : ℕ))⁻¹ * (dotProduct (discreteVel q l) (discreteVel η l) -
          dotProduct (gradV l (q l.castSucc)) (η l.castSucc))) = 0 := by
    have hsp :
        (∑ l : Fin (M + 1),
          (μ ^ (l : ℕ))⁻¹ * (dotProduct (discreteVel q l) (discreteVel η l) -
            dotProduct (gradV l (q l.castSucc)) (η l.castSucc))) =
        (∑ l : Fin (M + 1), (μ ^ (l : ℕ))⁻¹ * dotProduct (discreteVel q l) (discreteVel η l)) -
          ∑ l : Fin (M + 1), (μ ^ (l : ℕ))⁻¹ * dotProduct (gradV l (q l.castSucc)) (η l.castSucc) := by
      rw [← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl fun l _ => by ring
    rw [hsp, summation_by_parts_damped hμ q η hη0 hηL]
    have hpot_reidx :
        (∑ l : Fin (M + 1), (μ ^ (l : ℕ))⁻¹ * dotProduct (gradV l (q l.castSucc)) (η l.castSucc)) =
          ∑ k : Fin M,
            (μ ^ ((k : ℕ) + 1))⁻¹ * dotProduct (gradV k.succ (q k.castSucc.succ)) (η k.castSucc.succ) := by
      rw [Fin.sum_univ_succ, Fin.castSucc_zero, hη0, dotProduct_zero, mul_zero, zero_add]
      refine Finset.sum_congr rfl fun k _ => ?_
      have hidx : k.succ.castSucc = k.castSucc.succ := by ext; simp
      have hps : (k.succ : ℕ) = (k : ℕ) + 1 := rfl
      rw [hidx, hps]
    rw [hpot_reidx, ← Finset.sum_sub_distrib]
    refine Finset.sum_eq_zero fun k _ => by rw [hel k]; simp
  have hquad_pos :
      0 < ∑ l : Fin (M + 1), (μ ^ (l : ℕ))⁻¹ * ((1 / 2 : ℝ) * normSq (discreteVel η l)) := by
    have hkin_pos := kinetic_variation_pos_of_ne_zero hη0 hne
    obtain ⟨l₀, _, hl₀⟩ := Finset.exists_ne_zero_of_sum_ne_zero hkin_pos.ne'
    have hterm_pos : 0 < (μ ^ (l₀ : ℕ))⁻¹ * ((1 / 2 : ℝ) * normSq (discreteVel η l₀)) := by
      have hns_pos : 0 < normSq (discreteVel η l₀) :=
        lt_of_le_of_ne (normSq_nonneg _) (Ne.symm hl₀)
      exact mul_pos (hw_pos l₀) (by linarith)
    exact Finset.sum_pos'
      (fun l _ => mul_nonneg (le_of_lt (hw_pos l)) (by linarith [normSq_nonneg (discreteVel η l)]))
      ⟨l₀, Finset.mem_univ l₀, hterm_pos⟩
  unfold dampedVariationalAction
  linarith

/-! ## 2. Non-Conservative Curl–Symplectic Law, Vieta Instability, & Shadow Lyapunov Decay -/

/-- General damped linearized step `(q, p) ↦ (q + (μ p + J q), μ p + J q)`. -/
def dampedGeneralStep {d : ℕ}
    (μ : ℝ) (J : Matrix (Fin d) (Fin d) ℝ) (q p : Fin d → ℝ) : (Fin d → ℝ) × (Fin d → ℝ) :=
  let pNext := μ • p + J.mulVec q
  (q + pNext, pNext)

/-- Exact non-conservative curl–symplectic identity: `ω' = μ ω + ⟨q₁, (J - Jᵀ) q₂⟩`. -/
theorem dampedGeneralStep_omega_identity {d : ℕ}
    (μ : ℝ) (J : Matrix (Fin d) (Fin d) ℝ)
    (q₁ p₁ q₂ p₂ : Fin d → ℝ) :
    let s₁ := dampedGeneralStep μ J q₁ p₁
    let s₂ := dampedGeneralStep μ J q₂ p₂
    symplecticOmega s₁.1 s₁.2 s₂.1 s₂.2 =
      μ * symplecticOmega q₁ p₁ q₂ p₂ + dotProduct q₁ ((J - Jᵀ).mulVec q₂) := by
  dsimp only [dampedGeneralStep, symplecticOmega]
  set p₁' := μ • p₁ + J.mulVec q₁
  set p₂' := μ • p₂ + J.mulVec q₂
  have hdrift :
      dotProduct (q₁ + p₁') p₂' - dotProduct p₁' (q₂ + p₂') =
        dotProduct q₁ p₂' - dotProduct p₁' q₂ := by
    rw [add_dotProduct q₁ p₁' p₂', dotProduct_add p₁' q₂ p₂']; ring
  rw [hdrift]
  have htrans : dotProduct (J.mulVec q₁) q₂ = dotProduct q₁ (Jᵀ.mulVec q₂) := by
    rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.transpose_transpose, dotProduct_comm]
  simp only [p₁', p₂', dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct,
    smul_eq_mul, Matrix.sub_mulVec, dotProduct_sub, htrans]
  ring

/-- Exact conformal symplecticity `ω' = μ ω` when `Jᵀ = J`. -/
theorem dampedSymmStep_conformal_omega {d : ℕ}
    (μ : ℝ) {J : Matrix (Fin d) (Fin d) ℝ} (hJ : Jᵀ = J)
    (q₁ p₁ q₂ p₂ : Fin d → ℝ) :
    let s₁ := dampedGeneralStep μ J q₁ p₁
    let s₂ := dampedGeneralStep μ J q₂ p₂
    symplecticOmega s₁.1 s₁.2 s₂.1 s₂.2 = μ * symplecticOmega q₁ p₁ q₂ p₂ := by
  dsimp only
  rw [dampedGeneralStep_omega_identity, hJ, sub_self, Matrix.zero_mulVec, dotProduct_zero, add_zero]

/-- Undamped `μ = 1` suffers unbounded linear drift `ω L = ω 0 + L * c` under constant curl `c ≠ 0`. -/
theorem undamped_curl_linear_drift
    (ω : ℕ → ℝ) (c : ℝ)
    (hstep : ∀ l : ℕ, ω (l + 1) = 1 * ω l + c) (L : ℕ) :
    ω L = ω 0 + (L : ℝ) * c := by
  induction L with
  | zero => simp
  | succ k ih => rw [hstep k, one_mul, ih, Nat.cast_succ]; ring

/-- Uniform phase-space bound `|ω L| ≤ |ω 0| + B / (1 - μ)` across all `L` when `0 ≤ μ < 1`. -/
theorem damped_curl_uniform_bound
    (ω : ℕ → ℝ) {μ B : ℝ}
    (hμ0 : 0 ≤ μ) (hμ1 : μ < 1) (hB : 0 ≤ B)
    (hstep : ∀ l : ℕ, |ω (l + 1) - μ * ω l| ≤ B) (L : ℕ) :
    |ω L| ≤ μ ^ L * |ω 0| + (1 - μ ^ L) / (1 - μ) * B ∧
      |ω L| ≤ |ω 0| + B / (1 - μ) := by
  have h1m_pos : 0 < 1 - μ := by linarith
  have hexact : ∀ n : ℕ, |ω n| ≤ μ ^ n * |ω 0| + (1 - μ ^ n) / (1 - μ) * B := by
    intro n; induction n with
    | zero => simp
    | succ k ih =>
        have htri : |ω (k + 1)| ≤ |μ * ω k| + |ω (k + 1) - μ * ω k| := by
          calc
            |ω (k + 1)| = |μ * ω k + (ω (k + 1) - μ * ω k)| := by ring_nf
            _ ≤ |μ * ω k| + |ω (k + 1) - μ * ω k| := abs_add_le _ _
        rw [abs_mul, abs_of_nonneg hμ0] at htri
        have hmul_ih := mul_le_mul_of_nonneg_left ih hμ0
        have hcurl := hstep k
        have halg :
            μ * (μ ^ k * |ω 0| + (1 - μ ^ k) / (1 - μ) * B) + B =
              μ ^ (k + 1) * |ω 0| + (1 - μ ^ (k + 1)) / (1 - μ) * B := by
          field_simp [h1m_pos.ne']; ring
        linarith
  refine ⟨hexact L, ?_⟩
  have hpow_le : μ ^ L ≤ 1 := pow_le_one₀ hμ0 (le_of_lt hμ1)
  have ht1 : μ ^ L * |ω 0| ≤ 1 * |ω 0| := mul_le_mul_of_nonneg_right hpow_le (abs_nonneg _)
  have ht2 : (1 - μ ^ L) / (1 - μ) * B ≤ 1 / (1 - μ) * B := by
    have hpow_nn : 0 ≤ μ ^ L := pow_nonneg hμ0 L
    exact mul_le_mul_of_nonneg_right
      (div_le_div_of_nonneg_right (by linarith) (le_of_lt h1m_pos)) hB
  have hb_rew : 1 / (1 - μ) * B = B / (1 - μ) := by ring
  linarith [hexact L]

/-- Vieta spectral instability of undamped `μ = 1` momentum: for the `2×2` modal block
`[[2 + λ, -1], [1, 0]]` with characteristic roots `z₁ * z₂ = 1` and trace `z₁ + z₂ = 2 + λ`, any
non-real curl eigenvalue `Im(λ) = Im(z₁ + z₂) ≠ 0` forces `max(|z₁|², |z₂|²) > 1`. -/
theorem undamped_curl_eigenvalue_instability
    {z₁ z₂ : ℂ} (hprod : z₁ * z₂ = 1) (him : (z₁ + z₂).im ≠ 0) :
    1 < Complex.normSq z₁ ∨ 1 < Complex.normSq z₂ := by
  by_contra h
  rw [not_or, not_lt, not_lt] at h
  rcases h with ⟨h₁, h₂⟩
  have hmul : Complex.normSq z₁ * Complex.normSq z₂ = 1 := by
    rw [← Complex.normSq_mul, hprod, Complex.normSq_one]
  have hnn₁ : 0 ≤ Complex.normSq z₁ := Complex.normSq_nonneg z₁
  have hnn₂ : 0 ≤ Complex.normSq z₂ := Complex.normSq_nonneg z₂
  have heq₁ : Complex.normSq z₁ = 1 := by nlinarith
  have hnz₁ : z₁ ≠ 0 := left_ne_zero_of_mul_eq_one hprod
  have hconj_prod : z₁ * (starRingEnd ℂ) z₁ = 1 := by
    rw [Complex.mul_conj, heq₁, Complex.ofReal_one]
  have hz₂_eq : z₂ = (starRingEnd ℂ) z₁ := mul_left_cancel₀ hnz₁ (hprod.trans hconj_prod.symm)
  apply him; rw [hz₂_eq]; simp

/-- Exact single-step Shadow-Hamiltonian Lyapunov dissipation under Cayley damping. -/
theorem dampedShadowHamiltonian_lyapunov_step {d : ℕ}
    {A : Matrix (Fin d) (Fin d) ℝ} (hA : Aᵀ = A)
    {γ : ℝ} {hPrev hCurr hNext : Fin d → ℝ}
    (hstep : (1 + γ) • (hNext - hCurr) - (1 - γ) • (hCurr - hPrev) + A.mulVec hCurr = 0) :
    discreteShadowHamiltonian A hCurr hNext - discreteShadowHamiltonian A hPrev hCurr =
      -(γ / 2 : ℝ) * normSq (hNext - hPrev) := by
  have hA_eq : A.mulVec hCurr = -((hNext - hCurr) - (hCurr - hPrev)) - γ • (hNext - hPrev) := by
    ext j
    have hj := congr_fun hstep j
    simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, Pi.neg_apply, Pi.zero_apply,
      smul_eq_mul] at hj ⊢; linarith
  have hsum_vel : (hNext - hCurr) + (hCurr - hPrev) = hNext - hPrev := by ext j; simp
  have hkin_diff :
      normSq (hNext - hCurr) - normSq (hCurr - hPrev) =
        dotProduct ((hNext - hCurr) - (hCurr - hPrev)) (hNext - hPrev) := by
    rw [normSq_sub_normSq, hsum_vel]
  have hpot_diff :
      dotProduct hCurr (A.mulVec hNext) - dotProduct hPrev (A.mulVec hCurr) =
        dotProduct (A.mulVec hCurr) (hNext - hPrev) := by
    rw [dotProduct_mulVec_symm hA hCurr hNext, dotProduct_comm hPrev (A.mulVec hCurr),
        ← dotProduct_sub]
  unfold discreteShadowHamiltonian
  have hcomb :
      ((1 / 2 : ℝ) * normSq (hNext - hCurr) + (1 / 2 : ℝ) * dotProduct hCurr (A.mulVec hNext)) -
        ((1 / 2 : ℝ) * normSq (hCurr - hPrev) + (1 / 2 : ℝ) * dotProduct hPrev (A.mulVec hCurr)) =
      (1 / 2 : ℝ) * (normSq (hNext - hCurr) - normSq (hCurr - hPrev)) +
        (1 / 2 : ℝ) * (dotProduct hCurr (A.mulVec hNext) - dotProduct hPrev (A.mulVec hCurr)) := by ring
  rw [hcomb, hkin_diff, hpot_diff, hA_eq]
  set δ := hNext - hPrev
  have h1 : dotProduct (-(hNext - hCurr - (hCurr - hPrev)) - γ • δ) δ =
      -dotProduct (hNext - hCurr - (hCurr - hPrev)) δ - γ * normSq δ := by
    rw [sub_dotProduct, neg_dotProduct, smul_dotProduct, smul_eq_mul, ← normSq_eq_dotProduct]
  rw [h1]; ring

/-- Monotone Shadow-Hamiltonian decay for `0 ≤ γ`. -/
theorem dampedShadowHamiltonian_nonincreasing {d : ℕ}
    {A : Matrix (Fin d) (Fin d) ℝ} (hA : Aᵀ = A)
    {γ : ℝ} (hγ : 0 ≤ γ) {hPrev hCurr hNext : Fin d → ℝ}
    (hstep : (1 + γ) • (hNext - hCurr) - (1 - γ) • (hCurr - hPrev) + A.mulVec hCurr = 0) :
    discreteShadowHamiltonian A hCurr hNext ≤ discreteShadowHamiltonian A hPrev hCurr := by
  have hdiff := dampedShadowHamiltonian_lyapunov_step hA hstep
  have hnn : 0 ≤ (γ / 2 : ℝ) * normSq (hNext - hPrev) := mul_nonneg (by linarith) (normSq_nonneg _)
  linarith

/-! ## 3. Impulse-Conserving EMA Momentum & Nesterov Lookahead -/

/-- Impulse-conserving EMA momentum step `(q, p) ↦ (q + p', p')`, `p' = μ • p + ((1 - μ) * α) • u`. -/
def emaMomentumStep {d : ℕ}
    (μ α : ℝ) (u q p : Fin d → ℝ) : (Fin d → ℝ) × (Fin d → ℝ) :=
  let pNext := μ • p + ((1 - μ) * α) • u
  (q + pNext, pNext)

/-- Setting `μ = 0` recovers exact 1-step Euler `q + α • u`. -/
theorem emaMomentumStep_zero_eq_euler {d : ℕ}
    (α : ℝ) (u q p : Fin d → ℝ) :
    emaMomentumStep 0 α u q p = (q + α • u, α • u) := by
  ext j <;> simp [emaMomentumStep]

/-- Cumulative impulse sum `∑_{k < m} (1 - μ) μ^k = 1 - μ^m`. -/
theorem ema_impulse_sum_eq (μ : ℝ) (m : ℕ) :
    (∑ k ∈ Finset.range m, (1 - μ) * μ ^ k) = 1 - μ ^ m := by
  induction m with
  | zero => simp
  | succ n ih => rw [Finset.sum_range_succ, ih, pow_succ]; ring

/-- Uncorrelated jitter variance sum `∑_{k < m} ((1 - μ) μ^k)² = ((1 - μ)/(1 + μ)) (1 - μ^{2m})`. -/
theorem ema_jitter_variance_sum_eq {μ : ℝ} (hμ_neg1 : 1 + μ ≠ 0) (m : ℕ) :
    (∑ k ∈ Finset.range m, ((1 - μ) * μ ^ k) ^ 2) =
      ((1 - μ) / (1 + μ)) * (1 - μ ^ (2 * m)) := by
  induction m with
  | zero => simp
  | succ n ih =>
      rw [Finset.sum_range_succ, ih]
      have hp : μ ^ (2 * (n + 1)) = μ ^ (2 * n) * μ ^ 2 := by
        have hn : 2 * (n + 1) = 2 * n + 2 := by omega
        rw [hn, pow_add]
      have hp2 : (μ ^ n) ^ 2 = μ ^ (2 * n) := by rw [← pow_mul, mul_comm]
      rw [hp]; field_simp [hμ_neg1]; rw [hp2]; ring

/-- Strict jitter variance reduction `< (1 - μ)/(1 + μ) < 1` for `0 < μ < 1`. -/
theorem ema_jitter_variance_strict_reduction {μ : ℝ}
    (hμ0 : 0 < μ) (hμ1 : μ < 1) {m : ℕ} :
    (∑ k ∈ Finset.range m, ((1 - μ) * μ ^ k) ^ 2) < (1 - μ) / (1 + μ) ∧
      (1 - μ) / (1 + μ) < 1 := by
  have h1p : 0 < 1 + μ := by linarith
  rw [ema_jitter_variance_sum_eq h1p.ne' m]
  have hpow_pos : 0 < μ ^ (2 * m) := pow_pos hμ0 (2 * m)
  have hfac_pos : 0 < (1 - μ) / (1 + μ) := div_pos (by linarith) h1p
  constructor
  · calc
      ((1 - μ) / (1 + μ)) * (1 - μ ^ (2 * m)) < ((1 - μ) / (1 + μ)) * 1 :=
        mul_lt_mul_of_pos_left (by linarith) hfac_pos
      _ = (1 - μ) / (1 + μ) := mul_one _
  · rw [div_lt_one h1p]; linarith

/-- Nonlinear Nesterov depth-lookahead step evaluating `F` at `q + μ • p`. -/
def nesterovLookaheadStep {d : ℕ}
    (μ α : ℝ) (F : (Fin d → ℝ) → (Fin d → ℝ)) (q p : Fin d → ℝ) :
    (Fin d → ℝ) × (Fin d → ℝ) :=
  let qLook := q + μ • p
  let pNext := μ • p + ((1 - μ) * α) • F qLook
  (q + pNext, pNext)

/-- Exact `μ = 0` Euler nesting for `nesterovLookaheadStep`. -/
theorem nesterovLookaheadStep_zero_eq_euler {d : ℕ}
    (α : ℝ) (F : (Fin d → ℝ) → (Fin d → ℝ)) (q p : Fin d → ℝ) :
    nesterovLookaheadStep 0 α F q p = (q + α • F q, α • F q) := by
  ext j <;> simp [nesterovLookaheadStep]

/-- Linearized Nesterov lookahead step `(q, p) ↦ (q + p', p')` with `p' = μ p + J (q + μ p)`. -/
def nesterovLinearStep {d : ℕ}
    (μ : ℝ) (J : Matrix (Fin d) (Fin d) ℝ) (q p : Fin d → ℝ) :
    (Fin d → ℝ) × (Fin d → ℝ) :=
  let pNext := μ • p + J.mulVec (q + μ • p)
  (q + pNext, pNext)

/-- Exact symplectic 2-form evolution under linearized Nesterov lookahead. -/
theorem nesterovLinearStep_omega_identity {d : ℕ}
    (μ : ℝ) (J : Matrix (Fin d) (Fin d) ℝ)
    (q₁ p₁ q₂ p₂ : Fin d → ℝ) :
    let s₁ := nesterovLinearStep μ J q₁ p₁
    let s₂ := nesterovLinearStep μ J q₂ p₂
    symplecticOmega s₁.1 s₁.2 s₂.1 s₂.2 =
      μ * symplecticOmega q₁ p₁ q₂ p₂ +
        μ * (dotProduct q₁ (J.mulVec p₂) - dotProduct (J.mulVec p₁) q₂) +
        dotProduct q₁ ((J - Jᵀ).mulVec q₂) := by
  dsimp only [nesterovLinearStep, symplecticOmega]
  set p₁' := μ • p₁ + J.mulVec (q₁ + μ • p₁)
  set p₂' := μ • p₂ + J.mulVec (q₂ + μ • p₂)
  have hdrift :
      dotProduct (q₁ + p₁') p₂' - dotProduct p₁' (q₂ + p₂') =
        dotProduct q₁ p₂' - dotProduct p₁' q₂ := by
    rw [add_dotProduct q₁ p₁' p₂', dotProduct_add p₁' q₂ p₂']; ring
  rw [hdrift]
  have htrans : dotProduct (J.mulVec q₁) q₂ = dotProduct q₁ (Jᵀ.mulVec q₂) := by
    rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.transpose_transpose, dotProduct_comm]
  simp only [p₁', p₂', Matrix.mulVec_add, Matrix.mulVec_smul, dotProduct_add, add_dotProduct,
    dotProduct_smul, smul_dotProduct, smul_eq_mul, Matrix.sub_mulVec, dotProduct_sub, htrans]
  ring

end

end Conserver
