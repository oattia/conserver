import Conserver.Core.NeuralPrimitives

/-!
# Discrete Variational Calculus on Inference Trajectories

**Monograph Alignment**: Chapter 4 (*Backpropagation, Least Action, and Five Conserved Depth Quantities*,
`ch04_least_action_and_noether.tex`, §4.1–§4.2)
**Python Counterpart**: `conserver/conservation_diagnostics.py` (`fast_clock_action_and_costate`)

## Overview
A deep residual network defines a discrete trajectory `h₀, h₁, ..., h_{L}` in `ℝ^d`. This module
develops finite-dimensional calculus of variations on discrete depth trajectories:
1. **Discrete Green's Identities (`summation_by_parts_vel`, `summation_by_parts_acc`)**: First- and
   second-order summation-by-parts with explicit boundary Legendre momenta.
2. **Pairwise Discrete Euler–Lagrange Theorem (`pairwise_discrete_euler_lagrange_iff`)**: Interior
   stationarity holds if and only if `D₁ ℒ_{k+1} + D₂ ℒ_k = 0` at every interior node.
3. **Composite Kinetic–Potential–Curvature Action (`compositeAction`)**:
   `S[h] = ∑_l ((1/2) ‖Δh_l‖² - V(h_l)) + (λ/2) ∑_k ‖Δ²h_k‖²`, proving its 4th-order discrete
   Euler–Lagrange equation, second variation `δ²S[h; η]`, strict Dirichlet positivity `δ²S[η] > 0`,
   and global strict action minimization.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Zero-Boundary Extensions & Localized Interior Bump Perturbations -/

/-- Extends an interior trajectory field `c : Fin M → (Fin d → ℝ)` by `0` at endpoints `0` and `last (M + 1)`. -/
def zeroExtendInterior {M d : ℕ} (c : Fin M → (Fin d → ℝ)) : Fin (M + 2) → (Fin d → ℝ) :=
  Fin.cases 0 (fun j : Fin (M + 1) => Fin.lastCases 0 c j)

@[simp]
lemma zeroExtendInterior_zero {M d : ℕ} (c : Fin M → (Fin d → ℝ)) :
    zeroExtendInterior c 0 = 0 := by
  simp [zeroExtendInterior]

@[simp]
lemma zeroExtendInterior_last {M d : ℕ} (c : Fin M → (Fin d → ℝ)) :
    zeroExtendInterior c (Fin.last (M + 1)) = 0 := by
  unfold zeroExtendInterior
  rw [← Fin.succ_last, Fin.cases_succ, Fin.lastCases_last]

@[simp]
lemma zeroExtendInterior_interior {M d : ℕ} (c : Fin M → (Fin d → ℝ)) (k : Fin M) :
    zeroExtendInterior c k.castSucc.succ = c k := by
  simp [zeroExtendInterior]

/-- Localized interior perturbation supported at a single interior layer `k₀ : Fin M`. -/
def interiorBump {M d : ℕ} [DecidableEq (Fin M)]
    (k₀ : Fin M) (v : Fin d → ℝ) : Fin (M + 2) → (Fin d → ℝ) :=
  zeroExtendInterior (fun k => if k = k₀ then v else 0)

@[simp]
lemma interiorBump_zero {M d : ℕ} [DecidableEq (Fin M)] (k₀ : Fin M) (v : Fin d → ℝ) :
    interiorBump k₀ v 0 = 0 :=
  zeroExtendInterior_zero _

@[simp]
lemma interiorBump_last {M d : ℕ} [DecidableEq (Fin M)] (k₀ : Fin M) (v : Fin d → ℝ) :
    interiorBump k₀ v (Fin.last (M + 1)) = 0 :=
  zeroExtendInterior_last _

@[simp]
lemma interiorBump_interior {M d : ℕ} [DecidableEq (Fin M)]
    (k₀ k : Fin M) (v : Fin d → ℝ) :
    interiorBump k₀ v k.castSucc.succ = if k = k₀ then v else 0 :=
  zeroExtendInterior_interior _ k

/-! ## 2. Discrete Summation-by-Parts & Pairwise Euler–Lagrange Theorem -/

/-- Exact discrete index-rearrangement identity retaining endpoint boundary terms. -/
theorem sum_pairwise_rearrange_with_boundary {M : ℕ} {E : Type*}
    (A B : Fin (M + 1) → E → ℝ)
    (η : Fin (M + 2) → E) :
    (∑ l : Fin (M + 1), (A l (η l.castSucc) + B l (η l.succ))) =
      A 0 (η 0) + B (Fin.last M) (η (Fin.last (M + 1))) +
        ∑ k : Fin M, (A k.succ (η k.castSucc.succ) + B k.castSucc (η k.castSucc.succ)) := by
  rw [Finset.sum_add_distrib]
  have hs1 : (∑ l : Fin (M + 1), A l (η l.castSucc)) =
      A 0 (η 0) + ∑ k : Fin M, A k.succ (η k.castSucc.succ) := by
    rw [Fin.sum_univ_succ, Fin.castSucc_zero]
    congr 1
  have hs2 : (∑ l : Fin (M + 1), B l (η l.succ)) =
      (∑ k : Fin M, B k.castSucc (η k.castSucc.succ)) +
        B (Fin.last M) (η (Fin.last (M + 1))) := by
    rw [Fin.sum_univ_castSucc]
    have hlast : (Fin.last M).succ = Fin.last (M + 1) := by ext; simp
    rw [hlast]
  rw [hs1, hs2, Finset.sum_add_distrib]
  ring

/-- First-order discrete summation by parts: `∑ l, ⟨Δh_l, Δη_l⟩ = - ∑ k, ⟨Δ²h_k, η_{k+1}⟩`. -/
theorem summation_by_parts_vel {M d : ℕ}
    (h η : Fin (M + 2) → (Fin d → ℝ))
    (hη0 : η 0 = 0) (hηL : η (Fin.last (M + 1)) = 0) :
    (∑ l : Fin (M + 1), dotProduct (discreteVel h l) (discreteVel η l)) =
      - ∑ k : Fin M, dotProduct (discreteAcc h k) (η k.castSucc.succ) := by
  have hsplit : ∀ l : Fin (M + 1),
      dotProduct (discreteVel h l) (discreteVel η l) =
        (-dotProduct (discreteVel h l) (η l.castSucc)) +
          dotProduct (discreteVel h l) (η l.succ) := by
    intro l
    simp only [discreteVel, dotProduct_sub]
    ring
  simp_rw [hsplit]
  rw [sum_pairwise_rearrange_with_boundary
      (fun l u => -dotProduct (discreteVel h l) u)
      (fun l u => dotProduct (discreteVel h l) u) η]
  rw [hη0, hηL, dotProduct_zero, dotProduct_zero, neg_zero, add_zero, zero_add,
      ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  have hidx1 : k.succ.castSucc = k.castSucc.succ := by ext; simp
  simp only [discreteVel, discreteAcc, hidx1, dotProduct, Pi.add_apply, Pi.sub_apply,
    Pi.smul_apply, smul_eq_mul, ← Finset.sum_neg_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => by ring

/-- Second-order discrete Green's identity:
`∑ k, ⟨c_k, Δ²η_k⟩ = ∑ k, ⟨Δ²(zeroExtendInterior c)_k, η_{k+1}⟩`. -/
theorem summation_by_parts_acc {M d : ℕ}
    (c : Fin M → (Fin d → ℝ))
    (η : Fin (M + 2) → (Fin d → ℝ))
    (hη0 : η 0 = 0) (hηL : η (Fin.last (M + 1)) = 0) :
    (∑ k : Fin M, dotProduct (c k) (discreteAcc η k)) =
      ∑ k : Fin M, dotProduct (discreteAcc (zeroExtendInterior c) k) (η k.castSucc.succ) := by
  let C := zeroExtendInterior c
  have hC0 : C 0 = 0 := zeroExtendInterior_zero c
  have hCL : C (Fin.last (M + 1)) = 0 := zeroExtendInterior_last c
  have hgreen1 := summation_by_parts_vel C η hη0 hηL
  have hgreen2 := summation_by_parts_vel η C hC0 hCL
  have hsym : (∑ l : Fin (M + 1), dotProduct (discreteVel C l) (discreteVel η l)) =
      (∑ l : Fin (M + 1), dotProduct (discreteVel η l) (discreteVel C l)) :=
    Finset.sum_congr rfl fun l _ => dotProduct_comm _ _
  have heq : (∑ k : Fin M, dotProduct (discreteAcc η k) (C k.castSucc.succ)) =
      ∑ k : Fin M, dotProduct (discreteAcc C k) (η k.castSucc.succ) := by
    linarith [hgreen1, hgreen2, hsym]
  rw [← heq]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp only [C, zeroExtendInterior_interior, dotProduct_comm]

/-- General pairwise discrete action `S[h] = ∑ l : Fin L, ℒ_l(h_l, h_{l+1})`. -/
def pairwiseAction {L d : ℕ}
    (ℒ : Fin L → (Fin d → ℝ) → (Fin d → ℝ) → ℝ)
    (h : Fin (L + 1) → (Fin d → ℝ)) : ℝ :=
  ∑ l : Fin L, ℒ l (h l.castSucc) (h l.succ)

/-- **Pairwise First-Variation Formula (with Discrete Legendre Boundary Momenta)**. -/
theorem pairwiseAction_hasDerivAt_with_boundary {M d : ℕ}
    (ℒ : Fin (M + 1) → (Fin d → ℝ) → (Fin d → ℝ) → ℝ)
    (h η : Fin (M + 2) → (Fin d → ℝ))
    (D₁ D₂ : Fin (M + 1) → ((Fin d → ℝ) →L[ℝ] ℝ))
    (hℒ : ∀ l : Fin (M + 1),
      HasFDerivAt (fun p : (Fin d → ℝ) × (Fin d → ℝ) => ℒ l p.1 p.2)
        ((D₁ l).comp (ContinuousLinearMap.fst ℝ (Fin d → ℝ) (Fin d → ℝ)) +
         (D₂ l).comp (ContinuousLinearMap.snd ℝ (Fin d → ℝ) (Fin d → ℝ)))
        (h l.castSucc, h l.succ)) :
    HasDerivAt (fun s : ℝ => pairwiseAction ℒ (fun i => h i + s • η i))
      (D₁ 0 (η 0) + D₂ (Fin.last M) (η (Fin.last (M + 1))) +
        ∑ k : Fin M, (D₁ k.succ + D₂ k.castSucc) (η k.castSucc.succ)) 0 := by
  unfold pairwiseAction
  have hsum : HasDerivAt
      (fun s : ℝ => ∑ l : Fin (M + 1), ℒ l (h l.castSucc + s • η l.castSucc) (h l.succ + s • η l.succ))
      (∑ l : Fin (M + 1), (D₁ l (η l.castSucc) + D₂ l (η l.succ))) 0 := by
    refine HasDerivAt.fun_sum fun l _ => ?_
    have hc1 : HasDerivAt (fun s : ℝ => h l.castSucc + s • η l.castSucc) (η l.castSucc) 0 := by
      simpa using (hasDerivAt_const (0 : ℝ) (h l.castSucc)).fun_add
        ((hasDerivAt_id (0 : ℝ)).smul_const (η l.castSucc))
    have hc2 : HasDerivAt (fun s : ℝ => h l.succ + s • η l.succ) (η l.succ) 0 := by
      simpa using (hasDerivAt_const (0 : ℝ) (h l.succ)).fun_add
        ((hasDerivAt_id (0 : ℝ)).smul_const (η l.succ))
    have hpair : HasDerivAt
        (fun s : ℝ => (h l.castSucc + s • η l.castSucc, h l.succ + s • η l.succ))
        (η l.castSucc, η l.succ) 0 := hc1.prodMk hc2
    have hpt0 : (h l.castSucc + (0 : ℝ) • η l.castSucc, h l.succ + (0 : ℝ) • η l.succ) =
        (h l.castSucc, h l.succ) := by simp
    have hf := (hpt0.symm ▸ hℒ l).comp_hasDerivAt (0 : ℝ) hpair
    simpa [Function.comp_def] using hf
  refine hsum.congr_deriv ?_
  rw [sum_pairwise_rearrange_with_boundary (fun l u => D₁ l u) (fun l u => D₂ l u) η]
  rfl

/-- **General Pairwise Discrete Euler–Lagrange Theorem**:
Fixed-endpoint stationarity holds iff `D₁ k.succ + D₂ k.castSucc = 0` at every interior node `k`. -/
theorem pairwise_discrete_euler_lagrange_iff {M d : ℕ}
    (ℒ : Fin (M + 1) → (Fin d → ℝ) → (Fin d → ℝ) → ℝ)
    (h : Fin (M + 2) → (Fin d → ℝ))
    (D₁ D₂ : Fin (M + 1) → ((Fin d → ℝ) →L[ℝ] ℝ))
    (hℒ : ∀ l : Fin (M + 1),
      HasFDerivAt (fun p : (Fin d → ℝ) × (Fin d → ℝ) => ℒ l p.1 p.2)
        ((D₁ l).comp (ContinuousLinearMap.fst ℝ (Fin d → ℝ) (Fin d → ℝ)) +
         (D₂ l).comp (ContinuousLinearMap.snd ℝ (Fin d → ℝ) (Fin d → ℝ)))
        (h l.castSucc, h l.succ)) :
    (∀ η : Fin (M + 2) → (Fin d → ℝ), η 0 = 0 → η (Fin.last (M + 1)) = 0 →
      deriv (fun s : ℝ => pairwiseAction ℒ (fun i => h i + s • η i)) 0 = 0) ↔
      ∀ k : Fin M, D₁ k.succ + D₂ k.castSucc = 0 := by
  constructor
  · intro hstat k₀
    ext v
    let η := interiorBump k₀ v
    have hd := pairwiseAction_hasDerivAt_with_boundary ℒ h η D₁ D₂ hℒ
    have h0 := hstat η (interiorBump_zero k₀ v) (interiorBump_last k₀ v)
    rw [hd.deriv] at h0
    dsimp only [η] at h0
    rw [interiorBump_zero, interiorBump_last, map_zero, map_zero, add_zero, zero_add] at h0
    simp only [interiorBump_interior, apply_ite (D₁ _ + D₂ _), map_zero,
      Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte] at h0
    simpa using h0
  · intro hel η hη0 hηL
    have hd := pairwiseAction_hasDerivAt_with_boundary ℒ h η D₁ D₂ hℒ
    rw [hd.deriv, hη0, hηL, map_zero, map_zero, add_zero, zero_add]
    simp [hel]

/-! ## 3. Composite Kinetic–Potential–Curvature Action & Global Optimality -/

/-- Composite discrete depth action:
`S[h] = ∑_{l=0}^M ((1/2) ‖h_{l+1} - h_l‖² - V(h_l)) + (λ/2) ∑_{k=0}^{M-1} ‖h_{k+2} - 2 h_{k+1} + h_k‖²`. -/
def compositeAction {M d : ℕ}
    (V : (Fin d → ℝ) → ℝ) (lam : ℝ)
    (h : Fin (M + 2) → (Fin d → ℝ)) : ℝ :=
  (∑ l : Fin (M + 1), ((1 / 2 : ℝ) * normSq (h l.succ - h l.castSucc) - V (h l.castSucc))) +
    (lam / 2 : ℝ) * ∑ k : Fin M,
      normSq (h k.succ.succ - (2 : ℝ) • h k.castSucc.succ + h k.castSucc.castSucc)

/-- Composite 4th-order Discrete Euler–Lagrange residual at interior node `k : Fin M`:
`-Δ²h_k - ∇V(h_{k+1}) + λ Δ²(zeroExtendInterior(Δ²h))_k`. -/
def compositeELResidual {M d : ℕ}
    (gradV : (Fin d → ℝ) → (Fin d → ℝ)) (lam : ℝ)
    (h : Fin (M + 2) → (Fin d → ℝ)) (k : Fin M) : Fin d → ℝ :=
  -discreteAcc h k - gradV (h k.castSucc.succ) +
    lam • discreteAcc (zeroExtendInterior (discreteAcc h)) k

/-- Directional derivative of `(1/2) * normSq (x + s • u)` at `s₀ : ℝ` is `⟨x + s₀ • u, u⟩`. -/
lemma hasDerivAt_half_normSq_at {d : ℕ} (x u : Fin d → ℝ) (s₀ : ℝ) :
    HasDerivAt (fun s : ℝ => (1 / 2 : ℝ) * normSq (x + s • u))
      (dotProduct (x + s₀ • u) u) s₀ := by
  unfold normSq
  have hsum : HasDerivAt (fun s : ℝ => ∑ j : Fin d, (x j + s * u j) ^ 2)
      (∑ j : Fin d, 2 * (x j + s₀ * u j) * u j) s₀ := by
    refine HasDerivAt.fun_sum fun j _ => ?_
    have hlin : HasDerivAt (fun s : ℝ => x j + s * u j) (u j) s₀ := by
      have hm := (hasDerivAt_id s₀).mul_const (u j)
      have ha := (hasDerivAt_const s₀ (x j)).fun_add hm
      exact ha.congr_deriv (by ring)
    have hsq := hlin.fun_mul hlin
    simp only [← sq] at hsq
    refine hsq.congr_deriv ?_
    ring
  have hhalf := hsum.const_mul (1 / 2 : ℝ)
  refine (hhalf.congr_of_eventuallyEq (Filter.Eventually.of_forall fun s => ?_)).congr_deriv ?_
  · simp [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  · simp only [dotProduct, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => by ring

/-- Directional derivative of `(1/2) * normSq (x + s • u)` at `0` is `dotProduct x u`. -/
lemma hasDerivAt_half_normSq {d : ℕ} (x u : Fin d → ℝ) :
    HasDerivAt (fun s : ℝ => (1 / 2 : ℝ) * normSq (x + s • u)) (dotProduct x u) 0 := by
  simpa using hasDerivAt_half_normSq_at x u 0

/-- First variation of `compositeAction` along any fixed-endpoint perturbation `η`. -/
theorem compositeAction_hasDerivAt {M d : ℕ}
    (V : (Fin d → ℝ) → ℝ) (gradV : (Fin d → ℝ) → (Fin d → ℝ)) (lam : ℝ)
    (h η : Fin (M + 2) → (Fin d → ℝ))
    (hη0 : η 0 = 0) (hηL : η (Fin.last (M + 1)) = 0)
    (hV : ∀ l : Fin (M + 1), ∀ u : Fin d → ℝ,
      HasDerivAt (fun s : ℝ => V (h l.castSucc + s • u)) (dotProduct (gradV (h l.castSucc)) u) 0) :
    HasDerivAt (fun s : ℝ => compositeAction V lam (fun i => h i + s • η i))
      (∑ k : Fin M, dotProduct (compositeELResidual gradV lam h k) (η k.castSucc.succ)) 0 := by
  have hkin_pot : HasDerivAt
      (fun s : ℝ => ∑ l : Fin (M + 1),
        ((1 / 2 : ℝ) * normSq ((h l.succ + s • η l.succ) - (h l.castSucc + s • η l.castSucc)) -
          V (h l.castSucc + s • η l.castSucc)))
      (∑ l : Fin (M + 1),
        (dotProduct (discreteVel h l) (discreteVel η l) -
          dotProduct (gradV (h l.castSucc)) (η l.castSucc))) 0 := by
    refine HasDerivAt.fun_sum fun l _ => ?_
    have hkin1 : HasDerivAt
        (fun s : ℝ => (1 / 2 : ℝ) * normSq ((h l.succ + s • η l.succ) - (h l.castSucc + s • η l.castSucc)))
        (dotProduct (discreteVel h l) (discreteVel η l)) 0 := by
      refine (hasDerivAt_half_normSq (discreteVel h l) (discreteVel η l)).congr_of_eventuallyEq
        (Filter.Eventually.of_forall fun s => ?_)
      have hv : (h l.succ + s • η l.succ) - (h l.castSucc + s • η l.castSucc) =
          discreteVel h l + s • discreteVel η l := by
        ext j; simp [discreteVel]; ring
      dsimp only
      rw [hv]
    exact hkin1.fun_sub (hV l (η l.castSucc))
  have hcurv : HasDerivAt
      (fun s : ℝ => ∑ k : Fin M,
        (1 / 2 : ℝ) * normSq ((h k.succ.succ + s • η k.succ.succ) -
          (2 : ℝ) • (h k.castSucc.succ + s • η k.castSucc.succ) +
          (h k.castSucc.castSucc + s • η k.castSucc.castSucc)))
      (∑ k : Fin M, dotProduct (discreteAcc h k) (discreteAcc η k)) 0 := by
    refine HasDerivAt.fun_sum fun k _ => ?_
    refine (hasDerivAt_half_normSq (discreteAcc h k) (discreteAcc η k)).congr_of_eventuallyEq
      (Filter.Eventually.of_forall fun s => ?_)
    have ha : (h k.succ.succ + s • η k.succ.succ) -
        (2 : ℝ) • (h k.castSucc.succ + s • η k.castSucc.succ) +
        (h k.castSucc.castSucc + s • η k.castSucc.castSucc) =
        discreteAcc h k + s • discreteAcc η k := by
      ext j; simp [discreteAcc]; ring
    dsimp only
    rw [ha]
  have hcurv_scaled : HasDerivAt
      (fun s : ℝ => (lam / 2 : ℝ) * ∑ k : Fin M,
        normSq ((h k.succ.succ + s • η k.succ.succ) -
          (2 : ℝ) • (h k.castSucc.succ + s • η k.castSucc.succ) +
          (h k.castSucc.castSucc + s • η k.castSucc.castSucc)))
      (lam * ∑ k : Fin M, dotProduct (discreteAcc h k) (discreteAcc η k)) 0 := by
    have hsc := hcurv.const_mul lam
    refine hsc.congr_of_eventuallyEq (Filter.Eventually.of_forall fun s => ?_)
    simp only [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => by ring
  have htot := hkin_pot.fun_add hcurv_scaled
  refine htot.congr_deriv ?_
  rw [Finset.sum_sub_distrib, summation_by_parts_vel h η hη0 hηL,
      summation_by_parts_acc (discreteAcc h) η hη0 hηL]
  have hpot_reidx :
      (∑ l : Fin (M + 1), dotProduct (gradV (h l.castSucc)) (η l.castSucc)) =
        ∑ k : Fin M, dotProduct (gradV (h k.castSucc.succ)) (η k.castSucc.succ) := by
    rw [Fin.sum_univ_succ, Fin.castSucc_zero, hη0, dotProduct_zero, zero_add]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hidx : k.succ.castSucc = k.castSucc.succ := by ext; simp
    rw [hidx]
  rw [hpot_reidx, Finset.mul_sum]
  simp only [compositeELResidual, ← Finset.sum_neg_distrib, ← Finset.sum_sub_distrib,
    ← Finset.sum_add_distrib, dotProduct, Pi.add_apply, Pi.sub_apply, Pi.neg_apply,
    Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => by ring

/-- **Composite Discrete Euler–Lagrange Stationarity Theorem**. -/
theorem compositeAction_euler_lagrange_iff {M d : ℕ}
    (V : (Fin d → ℝ) → ℝ) (gradV : (Fin d → ℝ) → (Fin d → ℝ)) (lam : ℝ)
    (h : Fin (M + 2) → (Fin d → ℝ))
    (hV : ∀ l : Fin (M + 1), ∀ u : Fin d → ℝ,
      HasDerivAt (fun s : ℝ => V (h l.castSucc + s • u)) (dotProduct (gradV (h l.castSucc)) u) 0) :
    (∀ η : Fin (M + 2) → (Fin d → ℝ), η 0 = 0 → η (Fin.last (M + 1)) = 0 →
      deriv (fun s : ℝ => compositeAction V lam (fun i => h i + s • η i)) 0 = 0) ↔
      ∀ k : Fin M, compositeELResidual gradV lam h k = 0 := by
  constructor
  · intro hstat k₀
    let r := compositeELResidual gradV lam h k₀
    let η := interiorBump k₀ r
    have hd := compositeAction_hasDerivAt V gradV lam h η
      (interiorBump_zero k₀ r) (interiorBump_last k₀ r) hV
    have h0 := hstat η (interiorBump_zero k₀ r) (interiorBump_last k₀ r)
    rw [hd.deriv] at h0
    have hbump_sum :
        (∑ k : Fin M, dotProduct (compositeELResidual gradV lam h k) (η k.castSucc.succ)) =
          normSq r := by
      simp only [η, interiorBump_interior]
      have hite : ∀ k : Fin M,
          dotProduct (compositeELResidual gradV lam h k) (if k = k₀ then r else 0) =
            if k = k₀ then dotProduct (compositeELResidual gradV lam h k) r else 0 := by
        intro k; split_ifs <;> simp
      simp_rw [hite]
      simp [r, normSq_eq_dotProduct]
    rw [hbump_sum] at h0
    exact (normSq_eq_zero_iff r).mp h0
  · intro hel η hη0 hηL
    have hd := compositeAction_hasDerivAt V gradV lam h η hη0 hηL hV
    rw [hd.deriv]
    simp [hel]

/-! ## 4. Dirichlet Positivity (`δ²S > 0`) & Global Strict Action Minimization -/

/-- **Discrete Dirichlet / Poincaré Positivity Lemma**:
Any nonzero perturbation `η ≠ 0` anchored at `η 0 = 0` has strictly positive kinetic energy. -/
theorem kinetic_variation_pos_of_ne_zero {L d : ℕ}
    {η : Fin (L + 1) → (Fin d → ℝ)}
    (hη0 : η 0 = 0) (hne : η ≠ 0) :
    0 < ∑ l : Fin L, normSq (η l.succ - η l.castSucc) := by
  have hnonneg : 0 ≤ ∑ l : Fin L, normSq (η l.succ - η l.castSucc) :=
    Finset.sum_nonneg fun l _ => normSq_nonneg _
  refine lt_of_le_of_ne hnonneg ?_
  intro hzero
  apply hne
  have hstep : ∀ l : Fin L, η l.succ = η l.castSucc := by
    intro l
    have hl0 : normSq (η l.succ - η l.castSucc) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => normSq_nonneg _).mp
        hzero.symm l (Finset.mem_univ l)
    exact sub_eq_zero.mp ((normSq_eq_zero_iff _).mp hl0)
  ext i j
  have hi : η i = 0 := by
    refine Fin.induction hη0 ?_ i
    intro l ih
    rw [hstep l, ih]
  simp [hi]

/-- Second-variation quadratic form `δ²S[h; η]` of `compositeAction V lam`. -/
def compositeSecondVariation {M d : ℕ}
    (hessV : Fin M → (Fin d → ℝ) → ℝ) (lam : ℝ)
    (η : Fin (M + 2) → (Fin d → ℝ)) : ℝ :=
  (∑ l : Fin (M + 1), normSq (η l.succ - η l.castSucc)) -
    (∑ k : Fin M, hessV k (η k.castSucc.succ)) +
    lam * (∑ k : Fin M, normSq (discreteAcc η k))

/-- Exact second derivative `d²/ds²|_{s=0} compositeAction V lam (h + s • η)`. -/
theorem compositeAction_hasSecondDerivAt {M d : ℕ}
    (V : (Fin d → ℝ) → ℝ)
    (gradV : (Fin d → ℝ) → (Fin d → ℝ))
    (hessV : Fin M → (Fin d → ℝ) → ℝ)
    (lam : ℝ)
    (h η : Fin (M + 2) → (Fin d → ℝ))
    (hη0 : η 0 = 0)
    (hV1 : ∀ k : Fin M, ∀ s : ℝ,
      HasDerivAt (fun t : ℝ => V (h k.castSucc.succ + t • η k.castSucc.succ))
        (dotProduct (gradV (h k.castSucc.succ + s • η k.castSucc.succ)) (η k.castSucc.succ)) s)
    (hV2 : ∀ k : Fin M,
      HasDerivAt
        (fun s : ℝ =>
          dotProduct (gradV (h k.castSucc.succ + s • η k.castSucc.succ)) (η k.castSucc.succ))
        (hessV k (η k.castSucc.succ)) 0) :
    ∃ g : ℝ → ℝ,
      (∀ s : ℝ, HasDerivAt (fun t : ℝ => compositeAction V lam (fun i => h i + t • η i)) (g s) s) ∧
      HasDerivAt g (compositeSecondVariation hessV lam η) 0 := by
  let g : ℝ → ℝ := fun s =>
    (∑ l : Fin (M + 1), dotProduct (discreteVel h l + s • discreteVel η l) (discreteVel η l)) -
      (∑ k : Fin M,
        dotProduct (gradV (h k.castSucc.succ + s • η k.castSucc.succ)) (η k.castSucc.succ)) +
      lam * (∑ k : Fin M, dotProduct (discreteAcc h k + s • discreteAcc η k) (discreteAcc η k))
  refine ⟨g, ?_, ?_⟩
  · intro s₀
    have hkin : HasDerivAt
        (fun t : ℝ => ∑ l : Fin (M + 1),
          (1 / 2 : ℝ) * normSq ((h l.succ + t • η l.succ) - (h l.castSucc + t • η l.castSucc)))
        (∑ l : Fin (M + 1),
          dotProduct (discreteVel h l + s₀ • discreteVel η l) (discreteVel η l)) s₀ := by
      refine HasDerivAt.fun_sum fun l _ => ?_
      refine (hasDerivAt_half_normSq_at (discreteVel h l) (discreteVel η l) s₀).congr_of_eventuallyEq
        (Filter.Eventually.of_forall fun t => ?_)
      have hv : (h l.succ + t • η l.succ) - (h l.castSucc + t • η l.castSucc) =
          discreteVel h l + t • discreteVel η l := by
        ext j; simp [discreteVel]; ring
      dsimp only
      rw [hv]
    have hpot : HasDerivAt
        (fun t : ℝ => ∑ l : Fin (M + 1), V (h l.castSucc + t • η l.castSucc))
        (∑ k : Fin M,
          dotProduct (gradV (h k.castSucc.succ + s₀ • η k.castSucc.succ)) (η k.castSucc.succ))
        s₀ := by
      have hsplit : (fun t : ℝ => ∑ l : Fin (M + 1), V (h l.castSucc + t • η l.castSucc)) =
          (fun t : ℝ => V (h 0) + ∑ k : Fin M, V (h k.castSucc.succ + t • η k.castSucc.succ)) := by
        ext t
        rw [Fin.sum_univ_succ, Fin.castSucc_zero, hη0, smul_zero, add_zero]
        congr 1
      rw [hsplit]
      have hsum_k := HasDerivAt.fun_sum fun k (_ : k ∈ Finset.univ) => hV1 k s₀
      simpa using (hasDerivAt_const s₀ (V (h 0))).fun_add hsum_k
    have hcurv : HasDerivAt
        (fun t : ℝ => (lam / 2 : ℝ) * ∑ k : Fin M,
          normSq ((h k.succ.succ + t • η k.succ.succ) -
            (2 : ℝ) • (h k.castSucc.succ + t • η k.castSucc.succ) +
            (h k.castSucc.castSucc + t • η k.castSucc.castSucc)))
        (lam * ∑ k : Fin M,
          dotProduct (discreteAcc h k + s₀ • discreteAcc η k) (discreteAcc η k)) s₀ := by
      have hsum_c : HasDerivAt
          (fun t : ℝ => ∑ k : Fin M,
            (1 / 2 : ℝ) * normSq ((h k.succ.succ + t • η k.succ.succ) -
              (2 : ℝ) • (h k.castSucc.succ + t • η k.castSucc.succ) +
              (h k.castSucc.castSucc + t • η k.castSucc.castSucc)))
          (∑ k : Fin M,
            dotProduct (discreteAcc h k + s₀ • discreteAcc η k) (discreteAcc η k)) s₀ := by
        refine HasDerivAt.fun_sum fun k _ => ?_
        refine (hasDerivAt_half_normSq_at (discreteAcc h k) (discreteAcc η k) s₀).congr_of_eventuallyEq
          (Filter.Eventually.of_forall fun t => ?_)
        have ha : (h k.succ.succ + t • η k.succ.succ) -
            (2 : ℝ) • (h k.castSucc.succ + t • η k.castSucc.succ) +
            (h k.castSucc.castSucc + t • η k.castSucc.castSucc) =
            discreteAcc h k + t • discreteAcc η k := by
          ext j; simp [discreteAcc]; ring
        dsimp only
        rw [ha]
      refine (hsum_c.const_mul lam).congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => ?_)
      simp only [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => by ring
    have hcomb := (hkin.fun_sub hpot).fun_add hcurv
    refine hcomb.congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => ?_)
    simp [compositeAction, Finset.sum_sub_distrib]
  · have hd1 : HasDerivAt
        (fun s : ℝ => ∑ l : Fin (M + 1),
          dotProduct (discreteVel h l + s • discreteVel η l) (discreteVel η l))
        (∑ l : Fin (M + 1), normSq (η l.succ - η l.castSucc)) 0 := by
      refine HasDerivAt.fun_sum fun l _ => ?_
      have hlin :
          (fun s : ℝ => dotProduct (discreteVel h l + s • discreteVel η l) (discreteVel η l)) =
          (fun s : ℝ => dotProduct (discreteVel h l) (discreteVel η l) +
            s * normSq (η l.succ - η l.castSucc)) := by
        ext s
        simp only [discreteVel, add_dotProduct, smul_dotProduct, smul_eq_mul, normSq_eq_dotProduct]
      rw [hlin]
      have hm := (hasDerivAt_id (0 : ℝ)).mul_const (normSq (η l.succ - η l.castSucc))
      simpa using (hasDerivAt_const (0 : ℝ)
        (dotProduct (discreteVel h l) (discreteVel η l))).fun_add hm
    have hd2 : HasDerivAt
        (fun s : ℝ => ∑ k : Fin M,
          dotProduct (gradV (h k.castSucc.succ + s • η k.castSucc.succ)) (η k.castSucc.succ))
        (∑ k : Fin M, hessV k (η k.castSucc.succ)) 0 :=
      HasDerivAt.fun_sum fun k _ => hV2 k
    have hd3 : HasDerivAt
        (fun s : ℝ => lam * ∑ k : Fin M,
          dotProduct (discreteAcc h k + s • discreteAcc η k) (discreteAcc η k))
        (lam * ∑ k : Fin M, normSq (discreteAcc η k)) 0 := by
      refine (HasDerivAt.fun_sum fun k _ => ?_).const_mul lam
      have hlin :
          (fun s : ℝ => dotProduct (discreteAcc h k + s • discreteAcc η k) (discreteAcc η k)) =
          (fun s : ℝ => dotProduct (discreteAcc h k) (discreteAcc η k) +
            s * normSq (discreteAcc η k)) := by
        ext s
        simp only [add_dotProduct, smul_dotProduct, smul_eq_mul, normSq_eq_dotProduct]
      rw [hlin]
      have hm := (hasDerivAt_id (0 : ℝ)).mul_const (normSq (discreteAcc η k))
      simpa using (hasDerivAt_const (0 : ℝ)
        (dotProduct (discreteAcc h k) (discreteAcc η k))).fun_add hm
    exact (hd1.fun_sub hd2).fun_add hd3

/-- Strict second-variation positivity (`0 < δ²S[η]`) for concave `V` (`hessV ≤ 0`) and `lam ≥ 0`. -/
theorem compositeSecondVariation_pos_of_concave {M d : ℕ}
    (hessV : Fin M → (Fin d → ℝ) → ℝ) {lam : ℝ}
    {η : Fin (M + 2) → (Fin d → ℝ)}
    (hlam : 0 ≤ lam)
    (hconc : ∀ k : Fin M, hessV k (η k.castSucc.succ) ≤ 0)
    (hη0 : η 0 = 0) (hne : η ≠ 0) :
    0 < compositeSecondVariation hessV lam η := by
  unfold compositeSecondVariation
  have hkin_pos : 0 < ∑ l : Fin (M + 1), normSq (η l.succ - η l.castSucc) :=
    kinetic_variation_pos_of_ne_zero hη0 hne
  have hpot_nonpos : (∑ k : Fin M, hessV k (η k.castSucc.succ)) ≤ 0 :=
    Finset.sum_nonpos fun k _ => hconc k
  have hcurv_nonneg : 0 ≤ lam * ∑ k : Fin M, normSq (discreteAcc η k) :=
    mul_nonneg hlam (Finset.sum_nonneg fun _ _ => normSq_nonneg _)
  linarith

/-- **Fourth-Order Curvature Stabilization Threshold (`β < 2 + 4 λ`)**:
On a `3`-node Dirichlet interior spike `η : Fin 3 → Fin d → ℝ` (`η 0 = 0`, `η 2 = 0`, `η 1 ≠ 0`),
kinetic energy contributes `2 ‖η₁‖²` and streamline curvature contributes `4 λ ‖η₁‖²`, keeping
`compositeSecondVariation hessV lam η > 0` even against mildly non-concave potentials `hessV 0 (η 1) ≤
β * normSq (η 1)` whenever `β < 2 + 4 * lam`. -/
theorem compositeSecondVariation_pos_of_dominated {d : ℕ}
    (hessV : Fin 1 → (Fin d → ℝ) → ℝ) (lam β : ℝ)
    (η : Fin 3 → (Fin d → ℝ))
    (hη0 : η 0 = 0) (hη2 : η 2 = 0) (hη1 : η 1 ≠ 0)
    (hhess : hessV 0 (η 1) ≤ β * normSq (η 1))
    (hstab : β < 2 + 4 * lam) :
    0 < compositeSecondVariation hessV lam η := by
  unfold compositeSecondVariation
  have h1_pos : 0 < normSq (η 1) :=
    lt_of_le_of_ne (normSq_nonneg (η 1)) (Ne.symm ((normSq_eq_zero_iff (η 1)).not.mpr hη1))
  have hkin : (∑ l : Fin 2, normSq (η l.succ - η l.castSucc)) = 2 * normSq (η 1) := by
    rw [Fin.sum_univ_two]
    change normSq (η 1 - η 0) + normSq (η 2 - η 1) = 2 * normSq (η 1)
    rw [hη0, hη2, sub_zero, zero_sub]
    have hneg : normSq (-η 1) = normSq (η 1) := by
      unfold normSq; refine Finset.sum_congr rfl fun i _ => by simp
    rw [hneg]; ring
  have hcurv : (∑ k : Fin 1, normSq (discreteAcc η k)) = 4 * normSq (η 1) := by
    rw [Fin.sum_univ_one]
    have hacc : discreteAcc η 0 = -(2 : ℝ) • η 1 := by
      unfold discreteAcc
      change η 2 - (2 : ℝ) • η 1 + η 0 = -(2 : ℝ) • η 1
      rw [hη0, hη2, add_zero, zero_sub, neg_smul]
    rw [hacc]
    unfold normSq; rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring
  have hpot : (∑ k : Fin 1, hessV k (η k.castSucc.succ)) = hessV 0 (η 1) := by
    rw [Fin.sum_univ_one]; rfl
  rw [hkin, hcurv, hpot]
  nlinarith [mul_lt_mul_of_pos_right hstab h1_pos]

/-- **Global Strict Action Minimization for Concave `V` and `lam ≥ 0`**:
Any Euler–Lagrange stationary trajectory `h` strictly minimizes `compositeAction V lam` over all
distinct fixed-endpoint trajectories `h + η` (`η ≠ 0`). -/
theorem compositeAction_strict_global_min {M d : ℕ}
    (V : (Fin d → ℝ) → ℝ) (gradV : (Fin d → ℝ) → (Fin d → ℝ)) {lam : ℝ}
    {h η : Fin (M + 2) → (Fin d → ℝ)}
    (hlam : 0 ≤ lam)
    (hconc : ∀ x u : Fin d → ℝ, V (x + u) ≤ V x + dotProduct (gradV x) u)
    (hel : ∀ k : Fin M, compositeELResidual gradV lam h k = 0)
    (hη0 : η 0 = 0) (hηL : η (Fin.last (M + 1)) = 0) (hne : η ≠ 0) :
    compositeAction V lam h < compositeAction V lam (fun i => h i + η i) := by
  have hnorm_expand : ∀ a b : Fin d → ℝ,
      (1 / 2 : ℝ) * normSq (a + b) =
        (1 / 2 : ℝ) * normSq a + dotProduct a b + (1 / 2 : ℝ) * normSq b := by
    intro a b
    simp only [normSq, dotProduct, Pi.add_apply, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hkin_eq :
      (∑ l : Fin (M + 1),
        (1 / 2 : ℝ) * normSq ((h l.succ + η l.succ) - (h l.castSucc + η l.castSucc))) =
      (∑ l : Fin (M + 1), (1 / 2 : ℝ) * normSq (discreteVel h l)) +
        (∑ l : Fin (M + 1), dotProduct (discreteVel h l) (discreteVel η l)) +
        (1 / 2 : ℝ) * (∑ l : Fin (M + 1), normSq (η l.succ - η l.castSucc)) := by
    have hstep : ∀ l : Fin (M + 1),
        (h l.succ + η l.succ) - (h l.castSucc + η l.castSucc) =
          discreteVel h l + discreteVel η l := by
      intro l; ext j; simp [discreteVel]; ring
    simp_rw [hstep, hnorm_expand, Finset.sum_add_distrib, Finset.mul_sum, discreteVel]
  have hcurv_eq :
      (lam / 2 : ℝ) * (∑ k : Fin M,
        normSq ((h k.succ.succ + η k.succ.succ) -
          (2 : ℝ) • (h k.castSucc.succ + η k.castSucc.succ) +
          (h k.castSucc.castSucc + η k.castSucc.castSucc))) =
      (lam / 2 : ℝ) * (∑ k : Fin M, normSq (discreteAcc h k)) +
        lam * (∑ k : Fin M, dotProduct (discreteAcc h k) (discreteAcc η k)) +
        (lam / 2 : ℝ) * (∑ k : Fin M, normSq (discreteAcc η k)) := by
    have hstep : ∀ k : Fin M,
        (h k.succ.succ + η k.succ.succ) -
          (2 : ℝ) • (h k.castSucc.succ + η k.castSucc.succ) +
          (h k.castSucc.castSucc + η k.castSucc.castSucc) =
          discreteAcc h k + discreteAcc η k := by
      intro k; ext j; simp [discreteAcc]; ring
    simp_rw [hstep]
    have h2 : ∀ k : Fin M,
        (lam / 2 : ℝ) * normSq (discreteAcc h k + discreteAcc η k) =
          (lam / 2 : ℝ) * normSq (discreteAcc h k) +
            lam * dotProduct (discreteAcc h k) (discreteAcc η k) +
            (lam / 2 : ℝ) * normSq (discreteAcc η k) := by
      intro k
      have := hnorm_expand (discreteAcc h k) (discreteAcc η k)
      linear_combination lam * this
    rw [Finset.mul_sum]
    simp_rw [h2, Finset.sum_add_distrib, ← Finset.mul_sum]
  have hpot_le :
      (∑ l : Fin (M + 1), V (h l.castSucc + η l.castSucc)) ≤
        (∑ l : Fin (M + 1), V (h l.castSucc)) +
          ∑ k : Fin M, dotProduct (gradV (h k.castSucc.succ)) (η k.castSucc.succ) := by
    have h1 : (∑ l : Fin (M + 1), V (h l.castSucc + η l.castSucc)) ≤
        ∑ l : Fin (M + 1), (V (h l.castSucc) + dotProduct (gradV (h l.castSucc)) (η l.castSucc)) :=
      Finset.sum_le_sum fun l _ => hconc (h l.castSucc) (η l.castSucc)
    rw [Finset.sum_add_distrib] at h1
    have hreidx : (∑ l : Fin (M + 1), dotProduct (gradV (h l.castSucc)) (η l.castSucc)) =
        ∑ k : Fin M, dotProduct (gradV (h k.castSucc.succ)) (η k.castSucc.succ) := by
      rw [Fin.sum_univ_succ, Fin.castSucc_zero, hη0, dotProduct_zero, zero_add]
      refine Finset.sum_congr rfl fun k _ => ?_
      have hidx : k.succ.castSucc = k.castSucc.succ := by ext; simp
      rw [hidx]
    linarith
  have hfirst_order_zero :
      (∑ l : Fin (M + 1), dotProduct (discreteVel h l) (discreteVel η l)) -
        (∑ k : Fin M, dotProduct (gradV (h k.castSucc.succ)) (η k.castSucc.succ)) +
        lam * (∑ k : Fin M, dotProduct (discreteAcc h k) (discreteAcc η k)) = 0 := by
    rw [summation_by_parts_vel h η hη0 hηL, summation_by_parts_acc (discreteAcc h) η hη0 hηL]
    have hlin_comb :
        (- ∑ k : Fin M, dotProduct (discreteAcc h k) (η k.castSucc.succ)) -
          (∑ k : Fin M, dotProduct (gradV (h k.castSucc.succ)) (η k.castSucc.succ)) +
          lam * (∑ k : Fin M,
            dotProduct (discreteAcc (zeroExtendInterior (discreteAcc h)) k) (η k.castSucc.succ)) =
        ∑ k : Fin M, dotProduct (compositeELResidual gradV lam h k) (η k.castSucc.succ) := by
      rw [Finset.mul_sum]
      simp only [compositeELResidual, ← Finset.sum_neg_distrib, ← Finset.sum_sub_distrib,
        ← Finset.sum_add_distrib, dotProduct, Pi.add_apply, Pi.sub_apply, Pi.neg_apply,
        Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => by ring
    rw [hlin_comb]
    simp [hel]
  have hkin_pos : 0 < ∑ l : Fin (M + 1), normSq (η l.succ - η l.castSucc) :=
    kinetic_variation_pos_of_ne_zero hη0 hne
  have hcurv_nonneg : 0 ≤ (lam / 2 : ℝ) * ∑ k : Fin M, normSq (discreteAcc η k) :=
    mul_nonneg (by linarith) (Finset.sum_nonneg fun _ _ => normSq_nonneg _)
  unfold compositeAction
  simp only [Finset.sum_sub_distrib] at *
  dsimp only [discreteVel, discreteAcc] at *
  linarith

end

end Conserver
