import Conserver.Part1Foundations.Ch04A_DiscreteActionCalculus

/-!
# Covariant Streamline Action, Shadow Hamiltonians, & Symplectic Duality

**Monograph Alignment**: Chapter 4 (*Backpropagation, Least Action, and Five Conserved Depth Quantities*,
`ch04_least_action_and_noether.tex`, §4.1–§4.3) & Chapter 2 (`ch02_mathematical_background.tex`, §2.7)
**Python Counterpart**: `conserver/conservation_diagnostics.py` (`verify_cotangent_symplectic_duality`)

## Overview
When inter-layer frames rotate along orthogonal connections `Q_k ∈ O(d)`, ordinary second differences
`Δ²h_k` generalize to **covariant discrete curvature** `∇²_Q h_k = Δh_{k+1} - Q_k Δh_k`:
1. **`O(d)`-Covariant Composite Action (`survivingCompositeAction`)**: `O(d)` gauge invariance
   under `(h_i, Q_k) ↦ (R h_i, R Q_k Rᵀ)`, covariant summation by parts, Euler–Lagrange stationarity,
   and strict global minimization on quadratic concave potentials.
2. **Discrete Shadow Hamiltonian & Symplectic Euler**: Second-order variational steps conserve a
   discrete Shadow Hamiltonian `H_shadow` with zero finite-step drift and preserve the canonical
   symplectic 2-form `ω`.
3. **Vorticity-Weighted Speed-Variance Functional (`genericOMDefect`)**: Non-negativity, monotonicity
   under vorticity weights `vort_l ≥ 0`, and constant-speed characterization.
4. **Cotangent Symplectic Duality of Backpropagation**: Reverse-mode automatic differentiation (`VJP`)
   is the exact cotangent pullback of forward pushforward (`JVP`), conserving both the canonical
   1-form `⟨p, δh⟩` and symplectic 2-form `⟨δ₁p, δ₂h⟩ - ⟨δ₂p, δ₁h⟩`.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. `O(d)`-Covariant Connection Curvature & Composite Action -/

/-- Covariant discrete streamline acceleration under inter-layer connection `Q_k`:
`∇²_Q h_k = Δh_{k+1} - Q_k Δh_k`. -/
def covariantAcc {M d : ℕ}
    (Q : Fin M → Matrix (Fin d) (Fin d) ℝ)
    (h : Fin (M + 2) → (Fin d → ℝ)) (k : Fin M) : Fin d → ℝ :=
  discreteVel h k.succ - (Q k).mulVec (discreteVel h k.castSucc)

/-- `O(d)`-covariant composite discrete action combining kinetic, potential, and covariant curvature terms. -/
def survivingCompositeAction {M d : ℕ}
    (Q : Fin M → Matrix (Fin d) (Fin d) ℝ)
    (V : (Fin d → ℝ) → ℝ) (lamCurv : ℝ)
    (h : Fin (M + 2) → (Fin d → ℝ)) : ℝ :=
  (∑ l : Fin (M + 1), ((1 / 2 : ℝ) * normSq (discreteVel h l) - V (h l.castSucc))) +
    (lamCurv / 2 : ℝ) * ∑ k : Fin M, normSq (covariantAcc Q h k)

/-- When `Q = fun _ => 1`, `covariantAcc` reduces identically to `discreteAcc`. -/
theorem covariantAcc_eq_discreteAcc_of_one {M d : ℕ}
    (h : Fin (M + 2) → (Fin d → ℝ)) (k : Fin M) :
    covariantAcc (fun _ => (1 : Matrix (Fin d) (Fin d) ℝ)) h k = discreteAcc h k := by
  ext j
  have hidx : k.succ.castSucc = k.castSucc.succ := by ext; simp
  simp only [covariantAcc, Matrix.one_mulVec, discreteVel, discreteAcc, hidx,
    Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  ring

/-- When `Q = fun _ => 1`, `survivingCompositeAction` coincides with `compositeAction`. -/
theorem survivingCompositeAction_eq_compositeAction_of_one {M d : ℕ}
    (V : (Fin d → ℝ) → ℝ) (lamCurv : ℝ)
    (h : Fin (M + 2) → (Fin d → ℝ)) :
    survivingCompositeAction (fun _ => (1 : Matrix (Fin d) (Fin d) ℝ)) V lamCurv h =
      compositeAction V lamCurv h := by
  unfold survivingCompositeAction compositeAction
  congr 2
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [covariantAcc_eq_discreteAcc_of_one]
  rfl

/-- Exact `O(d)` basis-rotation invariance under `(h_i, Q_k) ↦ (R h_i, R Q_k Rᵀ)`. -/
theorem survivingCompositeAction_orthogonal_invariant {M d : ℕ}
    (Q : Fin M → Matrix (Fin d) (Fin d) ℝ)
    (V : (Fin d → ℝ) → ℝ) (lamCurv : ℝ)
    (h : Fin (M + 2) → (Fin d → ℝ))
    (R : Matrix (Fin d) (Fin d) ℝ)
    (hRtR : Rᵀ * R = 1)
    (hV : ∀ x : Fin d → ℝ, V (R.mulVec x) = V x) :
    survivingCompositeAction (fun k => R * Q k * Rᵀ) V lamCurv (fun i => R.mulVec (h i)) =
      survivingCompositeAction Q V lamCurv h := by
  have hvel : ∀ l : Fin (M + 1),
      discreteVel (fun i => R.mulVec (h i)) l = R.mulVec (discreteVel h l) := by
    intro l; simp only [discreteVel, Matrix.mulVec_sub]
  have hacc : ∀ k : Fin M,
      covariantAcc (fun k => R * Q k * Rᵀ) (fun i => R.mulVec (h i)) k =
        R.mulVec (covariantAcc Q h k) := by
    intro k
    simp only [covariantAcc, hvel]
    have hconj : (R * Q k * Rᵀ).mulVec (R.mulVec (discreteVel h k.castSucc)) =
        R.mulVec ((Q k).mulVec (discreteVel h k.castSucc)) := by
      rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, Matrix.mul_assoc, hRtR,
          Matrix.mul_one, ← Matrix.mulVec_mulVec]
    rw [hconj, ← Matrix.mulVec_sub]
  unfold survivingCompositeAction
  have hs1 :
      (∑ l : Fin (M + 1),
        ((1 / 2 : ℝ) * normSq (discreteVel (fun i => R.mulVec (h i)) l) -
          V (R.mulVec (h l.castSucc)))) =
      ∑ l : Fin (M + 1), ((1 / 2 : ℝ) * normSq (discreteVel h l) - V (h l.castSucc)) := by
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [hvel l, normSq_orthogonal_invariant R hRtR, hV]
  have hs2 :
      (∑ k : Fin M,
        normSq (covariantAcc (fun k => R * Q k * Rᵀ) (fun i => R.mulVec (h i)) k)) =
      ∑ k : Fin M, normSq (covariantAcc Q h k) := by
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [hacc k, normSq_orthogonal_invariant R hRtR]
  rw [hs1, hs2]

/-- Edge covariant momentum flux induced by interior curvature duals `c : Fin M → (Fin d → ℝ)`. -/
def covariantEdgeFlux {M d : ℕ}
    (Q : Fin M → Matrix (Fin d) (Fin d) ℝ)
    (c : Fin M → (Fin d → ℝ)) : Fin (M + 1) → (Fin d → ℝ) :=
  fun l => Fin.cases 0 c l - Fin.lastCases 0 (fun k => (Q k)ᵀ.mulVec (c k)) l

/-- Formal adjoint `(∇²_Q)* c` at interior node `k : Fin M` under fixed-endpoint perturbations. -/
def covariantAccAdjoint {M d : ℕ}
    (Q : Fin M → Matrix (Fin d) (Fin d) ℝ)
    (c : Fin M → (Fin d → ℝ)) (k : Fin M) : Fin d → ℝ :=
  -(covariantEdgeFlux Q c k.succ - covariantEdgeFlux Q c k.castSucc)

/-- Exact interior Euler–Lagrange residual of `survivingCompositeAction`. -/
def covariantCompositeELResidual {M d : ℕ}
    (Q : Fin M → Matrix (Fin d) (Fin d) ℝ)
    (gradV : (Fin d → ℝ) → (Fin d → ℝ)) (lamCurv : ℝ)
    (h : Fin (M + 2) → (Fin d → ℝ)) (k : Fin M) : Fin d → ℝ :=
  -discreteAcc h k - gradV (h k.castSucc.succ) +
    lamCurv • covariantAccAdjoint Q (covariantAcc Q h) k

/-- Covariant summation-by-parts identity for `covariantAcc Q` against fixed-endpoint `η`. -/
theorem summation_by_parts_covariantAcc {M d : ℕ}
    (Q : Fin M → Matrix (Fin d) (Fin d) ℝ)
    (c : Fin M → (Fin d → ℝ))
    (η : Fin (M + 2) → (Fin d → ℝ))
    (hη0 : η 0 = 0) (hηL : η (Fin.last (M + 1)) = 0) :
    (∑ k : Fin M, dotProduct (c k) (covariantAcc Q η k)) =
      ∑ k : Fin M, dotProduct (covariantAccAdjoint Q c k) (η k.castSucc.succ) := by
  let w := covariantEdgeFlux Q c
  have hflux :
      (∑ k : Fin M, dotProduct (c k) (covariantAcc Q η k)) =
        ∑ l : Fin (M + 1), dotProduct (w l) (discreteVel η l) := by
    have h1 : (∑ l : Fin (M + 1), dotProduct (Fin.cases 0 c l) (discreteVel η l)) =
        ∑ k : Fin M, dotProduct (c k) (discreteVel η k.succ) := by
      rw [Fin.sum_univ_succ]; simp
    have h2 :
        (∑ l : Fin (M + 1),
          dotProduct (Fin.lastCases 0 (fun k => (Q k)ᵀ.mulVec (c k)) l) (discreteVel η l)) =
        ∑ k : Fin M, dotProduct (c k) ((Q k).mulVec (discreteVel η k.castSucc)) := by
      rw [Fin.sum_univ_castSucc]
      simp only [Fin.lastCases_last, zero_dotProduct, add_zero, Fin.lastCases_castSucc]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [Matrix.dotProduct_mulVec, Matrix.mulVec_transpose]
    simp only [w, covariantEdgeFlux, sub_dotProduct, Finset.sum_sub_distrib, h1, h2,
      covariantAcc, dotProduct_sub]
  rw [hflux]
  have hsplit : ∀ l : Fin (M + 1),
      dotProduct (w l) (discreteVel η l) =
        (-dotProduct (w l) (η l.castSucc)) + dotProduct (w l) (η l.succ) := by
    intro l; simp only [discreteVel, dotProduct_sub]; ring
  simp_rw [hsplit]
  rw [sum_pairwise_rearrange_with_boundary
      (fun l u => -dotProduct (w l) u)
      (fun l u => dotProduct (w l) u) η]
  rw [hη0, hηL, dotProduct_zero, dotProduct_zero, neg_zero, add_zero, zero_add]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp only [covariantAccAdjoint, w, neg_sub, sub_dotProduct]
  ring

/-- First variation of `survivingCompositeAction` along any fixed-endpoint perturbation `η`. -/
theorem survivingCompositeAction_hasDerivAt {M d : ℕ}
    (Q : Fin M → Matrix (Fin d) (Fin d) ℝ)
    (V : (Fin d → ℝ) → ℝ) (gradV : (Fin d → ℝ) → (Fin d → ℝ)) (lamCurv : ℝ)
    (h η : Fin (M + 2) → (Fin d → ℝ))
    (hη0 : η 0 = 0) (hηL : η (Fin.last (M + 1)) = 0)
    (hV : ∀ l : Fin (M + 1), ∀ u : Fin d → ℝ,
      HasDerivAt (fun s : ℝ => V (h l.castSucc + s • u)) (dotProduct (gradV (h l.castSucc)) u) 0) :
    HasDerivAt (fun s : ℝ => survivingCompositeAction Q V lamCurv (fun i => h i + s • η i))
      (∑ k : Fin M, dotProduct (covariantCompositeELResidual Q gradV lamCurv h k) (η k.castSucc.succ)) 0 := by
  have hkin_pot : HasDerivAt
      (fun s : ℝ => ∑ l : Fin (M + 1),
        ((1 / 2 : ℝ) * normSq (discreteVel (fun i => h i + s • η i) l) -
          V (h l.castSucc + s • η l.castSucc)))
      (∑ l : Fin (M + 1),
        (dotProduct (discreteVel h l) (discreteVel η l) -
          dotProduct (gradV (h l.castSucc)) (η l.castSucc))) 0 := by
    refine HasDerivAt.fun_sum fun l _ => ?_
    have hkin1 : HasDerivAt
        (fun s : ℝ => (1 / 2 : ℝ) * normSq (discreteVel (fun i => h i + s • η i) l))
        (dotProduct (discreteVel h l) (discreteVel η l)) 0 := by
      refine (hasDerivAt_half_normSq (discreteVel h l) (discreteVel η l)).congr_of_eventuallyEq
        (Filter.Eventually.of_forall fun s => ?_)
      have hv : discreteVel (fun i => h i + s • η i) l = discreteVel h l + s • discreteVel η l := by
        ext j; simp [discreteVel]; ring
      dsimp only
      rw [hv]
    exact hkin1.fun_sub (hV l (η l.castSucc))
  have hcurv : HasDerivAt
      (fun s : ℝ => ∑ k : Fin M,
        (1 / 2 : ℝ) * normSq (covariantAcc Q (fun i => h i + s • η i) k))
      (∑ k : Fin M, dotProduct (covariantAcc Q h k) (covariantAcc Q η k)) 0 := by
    refine HasDerivAt.fun_sum fun k _ => ?_
    refine (hasDerivAt_half_normSq (covariantAcc Q h k) (covariantAcc Q η k)).congr_of_eventuallyEq
      (Filter.Eventually.of_forall fun s => ?_)
    have ha : covariantAcc Q (fun i => h i + s • η i) k =
        covariantAcc Q h k + s • covariantAcc Q η k := by
      have hv1 : discreteVel (fun i => h i + s • η i) k.succ =
          discreteVel h k.succ + s • discreteVel η k.succ := by ext j; simp [discreteVel]; ring
      have hv0 : discreteVel (fun i => h i + s • η i) k.castSucc =
          discreteVel h k.castSucc + s • discreteVel η k.castSucc := by ext j; simp [discreteVel]; ring
      simp only [covariantAcc, hv1, hv0, Matrix.mulVec_add, Matrix.mulVec_smul]
      ext j; simp; ring
    dsimp only
    rw [ha]
  have hcurv_scaled : HasDerivAt
      (fun s : ℝ => (lamCurv / 2 : ℝ) * ∑ k : Fin M,
        normSq (covariantAcc Q (fun i => h i + s • η i) k))
      (lamCurv * ∑ k : Fin M, dotProduct (covariantAcc Q h k) (covariantAcc Q η k)) 0 := by
    refine (hcurv.const_mul lamCurv).congr_of_eventuallyEq (Filter.Eventually.of_forall fun s => ?_)
    simp only [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => by ring
  have htot := hkin_pot.fun_add hcurv_scaled
  refine htot.congr_deriv ?_
  rw [Finset.sum_sub_distrib, summation_by_parts_vel h η hη0 hηL,
      summation_by_parts_covariantAcc Q (covariantAcc Q h) η hη0 hηL]
  have hpot_reidx :
      (∑ l : Fin (M + 1), dotProduct (gradV (h l.castSucc)) (η l.castSucc)) =
        ∑ k : Fin M, dotProduct (gradV (h k.castSucc.succ)) (η k.castSucc.succ) := by
    rw [Fin.sum_univ_succ, Fin.castSucc_zero, hη0, dotProduct_zero, zero_add]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hidx : k.succ.castSucc = k.castSucc.succ := by ext; simp
    rw [hidx]
  rw [hpot_reidx, Finset.mul_sum]
  simp only [covariantCompositeELResidual, ← Finset.sum_neg_distrib, ← Finset.sum_sub_distrib,
    ← Finset.sum_add_distrib, dotProduct, Pi.add_apply, Pi.sub_apply, Pi.neg_apply,
    Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => by ring

/-- Discrete Euler–Lagrange stationarity equivalence for `survivingCompositeAction`. -/
theorem survivingCompositeAction_euler_lagrange_iff {M d : ℕ}
    (Q : Fin M → Matrix (Fin d) (Fin d) ℝ)
    (V : (Fin d → ℝ) → ℝ) (gradV : (Fin d → ℝ) → (Fin d → ℝ)) (lamCurv : ℝ)
    (h : Fin (M + 2) → (Fin d → ℝ))
    (hV : ∀ l : Fin (M + 1), ∀ u : Fin d → ℝ,
      HasDerivAt (fun s : ℝ => V (h l.castSucc + s • u)) (dotProduct (gradV (h l.castSucc)) u) 0) :
    (∀ η : Fin (M + 2) → (Fin d → ℝ), η 0 = 0 → η (Fin.last (M + 1)) = 0 →
      deriv (fun s : ℝ => survivingCompositeAction Q V lamCurv (fun i => h i + s • η i)) 0 = 0) ↔
      ∀ k : Fin M, covariantCompositeELResidual Q gradV lamCurv h k = 0 := by
  constructor
  · intro hstat k₀
    let r := covariantCompositeELResidual Q gradV lamCurv h k₀
    let η := interiorBump k₀ r
    have hd := survivingCompositeAction_hasDerivAt Q V gradV lamCurv h η
      (interiorBump_zero k₀ r) (interiorBump_last k₀ r) hV
    have h0 := hstat η (interiorBump_zero k₀ r) (interiorBump_last k₀ r)
    rw [hd.deriv] at h0
    have hbump :
        (∑ k : Fin M, dotProduct (covariantCompositeELResidual Q gradV lamCurv h k) (η k.castSucc.succ)) =
          normSq r := by
      simp only [η, interiorBump_interior]
      have hite : ∀ k : Fin M,
          dotProduct (covariantCompositeELResidual Q gradV lamCurv h k) (if k = k₀ then r else 0) =
            if k = k₀ then dotProduct (covariantCompositeELResidual Q gradV lamCurv h k) r else 0 := by
        intro k; split_ifs <;> simp
      simp_rw [hite]
      simp [r, normSq_eq_dotProduct]
    rw [hbump] at h0
    exact (normSq_eq_zero_iff r).mp h0
  · intro hel η hη0 hηL
    have hd := survivingCompositeAction_hasDerivAt Q V gradV lamCurv h η hη0 hηL hV
    rw [hd.deriv]
    simp [hel]

/-- Second-variation quadratic form `δ²S[h; η]` of `survivingCompositeAction`. -/
def survivingSecondVariation {M d : ℕ}
    (Q : Fin M → Matrix (Fin d) (Fin d) ℝ)
    (hessV : Fin (M + 1) → Matrix (Fin d) (Fin d) ℝ) (lamCurv : ℝ)
    (η : Fin (M + 2) → (Fin d → ℝ)) : ℝ :=
  (∑ l : Fin (M + 1), normSq (discreteVel η l)) -
    (∑ l : Fin (M + 1), dotProduct (η l.castSucc) ((hessV l).mulVec (η l.castSucc))) +
    lamCurv * (∑ k : Fin M, normSq (covariantAcc Q η k))

/-- Strict second-variation positivity (`δ²S[h; η] > 0`) for concave `V` and `lamCurv ≥ 0`. -/
theorem survivingCompositeAction_second_variation_pos {M d : ℕ}
    (Q : Fin M → Matrix (Fin d) (Fin d) ℝ)
    (hessV : Fin (M + 1) → Matrix (Fin d) (Fin d) ℝ)
    {lamCurv : ℝ} {η : Fin (M + 2) → (Fin d → ℝ)}
    (hlam : 0 ≤ lamCurv)
    (hconc : ∀ l : Fin (M + 1), ∀ u : Fin d → ℝ, dotProduct u ((hessV l).mulVec u) ≤ 0)
    (hη0 : η 0 = 0)
    (hnz : ∃ k : Fin M, η k.castSucc.succ ≠ 0) :
    0 < survivingSecondVariation Q hessV lamCurv η := by
  have hne : η ≠ 0 := by
    rcases hnz with ⟨k, hk⟩
    intro hzero; apply hk; simp [hzero]
  have hkin_pos : 0 < ∑ l : Fin (M + 1), normSq (discreteVel η l) :=
    kinetic_variation_pos_of_ne_zero hη0 hne
  have hpot_nonpos :
      (∑ l : Fin (M + 1), dotProduct (η l.castSucc) ((hessV l).mulVec (η l.castSucc))) ≤ 0 :=
    Finset.sum_nonpos fun l _ => hconc l (η l.castSucc)
  have hcurv_nonneg : 0 ≤ lamCurv * ∑ k : Fin M, normSq (covariantAcc Q η k) :=
    mul_nonneg hlam (Finset.sum_nonneg fun _ _ => normSq_nonneg _)
  unfold survivingSecondVariation
  linarith

/-- Quadratic concave potential `V(x) = -(1/2) ⟨x, A x⟩`. -/
def quadConcavePot {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) (x : Fin d → ℝ) : ℝ :=
  -(1 / 2 : ℝ) * dotProduct x (A.mulVec x)

/-- Directional derivative of `quadConcavePot A` for symmetric `Aᵀ = A` is `⟨-A x, u⟩`. -/
lemma hasDerivAt_quadConcavePot {d : ℕ}
    {A : Matrix (Fin d) (Fin d) ℝ} (hAsym : Aᵀ = A) (x u : Fin d → ℝ) :
    HasDerivAt (fun s : ℝ => quadConcavePot A (x + s • u)) (dotProduct (-A.mulVec x) u) 0 := by
  have hpoly : (fun s : ℝ => quadConcavePot A (x + s • u)) =
      fun s : ℝ => quadConcavePot A x + s * dotProduct (-A.mulVec x) u +
        s ^ 2 * (-(1 / 2 : ℝ) * dotProduct u (A.mulVec u)) := by
    ext s
    have hsym_xu : dotProduct x (A.mulVec u) = dotProduct (A.mulVec x) u :=
      dotProduct_mulVec_symm hAsym x u
    have hsym_ux : dotProduct u (A.mulVec x) = dotProduct (A.mulVec x) u := dotProduct_comm _ _
    simp only [quadConcavePot, Matrix.mulVec_add, Matrix.mulVec_smul,
      add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul,
      hsym_xu, hsym_ux, neg_dotProduct]
    ring
  rw [hpoly]
  have hd1 := (hasDerivAt_const (0 : ℝ) (quadConcavePot A x)).fun_add
    ((hasDerivAt_id (0 : ℝ)).mul_const (dotProduct (-A.mulVec x) u))
  have hsq := ((hasDerivAt_id (0 : ℝ)).fun_mul (hasDerivAt_id (0 : ℝ))).mul_const
    (-(1 / 2 : ℝ) * dotProduct u (A.mulVec u))
  simp only [← sq] at hsq
  exact (hd1.fun_add hsq).congr_deriv (by simp)

/-- Global strict optimality of stationary trajectories for quadratic concave potentials. -/
theorem survivingCompositeAction_quad_strict_global_min {M d : ℕ}
    (Q : Fin M → Matrix (Fin d) (Fin d) ℝ)
    {A : Matrix (Fin d) (Fin d) ℝ} {lamCurv : ℝ}
    {h h' : Fin (M + 2) → (Fin d → ℝ)}
    (hAsym : Aᵀ = A)
    (hApsd : ∀ u : Fin d → ℝ, 0 ≤ dotProduct u (A.mulVec u))
    (hlam : 0 ≤ lamCurv)
    (hstat : ∀ η : Fin (M + 2) → (Fin d → ℝ), η 0 = 0 → η (Fin.last (M + 1)) = 0 →
      deriv (fun s : ℝ =>
        survivingCompositeAction Q (quadConcavePot A) lamCurv (fun i => h i + s • η i)) 0 = 0)
    (h0_eq : h' 0 = h 0)
    (hL_eq : h' (Fin.last (M + 1)) = h (Fin.last (M + 1)))
    (hne : h' ≠ h) :
    survivingCompositeAction Q (quadConcavePot A) lamCurv h <
      survivingCompositeAction Q (quadConcavePot A) lamCurv h' := by
  let η : Fin (M + 2) → (Fin d → ℝ) := fun i => h' i - h i
  have hη0 : η 0 = 0 := sub_eq_zero.mpr h0_eq
  have hηL : η (Fin.last (M + 1)) = 0 := sub_eq_zero.mpr hL_eq
  have hη_ne : η ≠ 0 := by
    intro hz; apply hne; ext i j
    have hi := congr_fun hz i
    simp only [η, Pi.zero_apply] at hi
    exact sub_eq_zero.mp (congr_fun hi j)
  have hh' : h' = fun i => h i + η i := by ext i j; simp [η]
  have hel : ∀ k : Fin M, covariantCompositeELResidual Q (fun x => -A.mulVec x) lamCurv h k = 0 :=
    (survivingCompositeAction_euler_lagrange_iff Q (quadConcavePot A) (fun x => -A.mulVec x)
      lamCurv h (fun l u => hasDerivAt_quadConcavePot hAsym (h l.castSucc) u)).mp hstat
  have hnorm_expand : ∀ a b : Fin d → ℝ,
      (1 / 2 : ℝ) * normSq (a + b) =
        (1 / 2 : ℝ) * normSq a + dotProduct a b + (1 / 2 : ℝ) * normSq b := by
    intro a b
    simp only [normSq, dotProduct, Pi.add_apply, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hkin_eq :
      (∑ l : Fin (M + 1), (1 / 2 : ℝ) * normSq (discreteVel (fun i => h i + η i) l)) =
        (∑ l : Fin (M + 1), (1 / 2 : ℝ) * normSq (discreteVel h l)) +
          (∑ l : Fin (M + 1), dotProduct (discreteVel h l) (discreteVel η l)) +
          (1 / 2 : ℝ) * (∑ l : Fin (M + 1), normSq (discreteVel η l)) := by
    have hstep : ∀ l : Fin (M + 1),
        discreteVel (fun i => h i + η i) l = discreteVel h l + discreteVel η l := by
      intro l; ext j; simp [discreteVel]; ring
    simp_rw [hstep, hnorm_expand, Finset.sum_add_distrib, Finset.mul_sum]
  have hcurv_eq :
      (lamCurv / 2 : ℝ) * (∑ k : Fin M, normSq (covariantAcc Q (fun i => h i + η i) k)) =
        (lamCurv / 2 : ℝ) * (∑ k : Fin M, normSq (covariantAcc Q h k)) +
          lamCurv * (∑ k : Fin M, dotProduct (covariantAcc Q h k) (covariantAcc Q η k)) +
          (lamCurv / 2 : ℝ) * (∑ k : Fin M, normSq (covariantAcc Q η k)) := by
    have hstep : ∀ k : Fin M,
        covariantAcc Q (fun i => h i + η i) k = covariantAcc Q h k + covariantAcc Q η k := by
      intro k
      have hv1 : discreteVel (fun i => h i + η i) k.succ =
          discreteVel h k.succ + discreteVel η k.succ := by ext j; simp [discreteVel]; ring
      have hv0 : discreteVel (fun i => h i + η i) k.castSucc =
          discreteVel h k.castSucc + discreteVel η k.castSucc := by ext j; simp [discreteVel]; ring
      simp only [covariantAcc, hv1, hv0, Matrix.mulVec_add]; ext j; simp; ring
    simp_rw [hstep]
    have h2 : ∀ k : Fin M,
        (lamCurv / 2 : ℝ) * normSq (covariantAcc Q h k + covariantAcc Q η k) =
          (lamCurv / 2 : ℝ) * normSq (covariantAcc Q h k) +
            lamCurv * dotProduct (covariantAcc Q h k) (covariantAcc Q η k) +
            (lamCurv / 2 : ℝ) * normSq (covariantAcc Q η k) := by
      intro k
      have := hnorm_expand (covariantAcc Q h k) (covariantAcc Q η k)
      linear_combination lamCurv * this
    rw [Finset.mul_sum]
    simp_rw [h2, Finset.sum_add_distrib, ← Finset.mul_sum]
  have hpot_le :
      (∑ l : Fin (M + 1), quadConcavePot A (h l.castSucc + η l.castSucc)) ≤
        (∑ l : Fin (M + 1), quadConcavePot A (h l.castSucc)) +
          ∑ k : Fin M, dotProduct (-A.mulVec (h k.castSucc.succ)) (η k.castSucc.succ) := by
    have hpt : ∀ x u : Fin d → ℝ,
        quadConcavePot A (x + u) ≤ quadConcavePot A x + dotProduct (-A.mulVec x) u := by
      intro x u
      have hsym_xu : dotProduct x (A.mulVec u) = dotProduct (A.mulVec x) u :=
        dotProduct_mulVec_symm hAsym x u
      have hsym_ux : dotProduct u (A.mulVec x) = dotProduct (A.mulVec x) u := dotProduct_comm _ _
      have huu : 0 ≤ dotProduct u (A.mulVec u) := hApsd u
      simp only [quadConcavePot, Matrix.mulVec_add, add_dotProduct, dotProduct_add,
        hsym_xu, hsym_ux, neg_dotProduct]; linarith
    have h1 : (∑ l : Fin (M + 1), quadConcavePot A (h l.castSucc + η l.castSucc)) ≤
        ∑ l : Fin (M + 1),
          (quadConcavePot A (h l.castSucc) + dotProduct (-A.mulVec (h l.castSucc)) (η l.castSucc)) :=
      Finset.sum_le_sum fun l _ => hpt (h l.castSucc) (η l.castSucc)
    rw [Finset.sum_add_distrib] at h1
    have hreidx :
        (∑ l : Fin (M + 1), dotProduct (-A.mulVec (h l.castSucc)) (η l.castSucc)) =
          ∑ k : Fin M, dotProduct (-A.mulVec (h k.castSucc.succ)) (η k.castSucc.succ) := by
      rw [Fin.sum_univ_succ, Fin.castSucc_zero, hη0, dotProduct_zero, zero_add]; congr 1
    linarith
  have hfirst_zero :
      (∑ l : Fin (M + 1), dotProduct (discreteVel h l) (discreteVel η l)) -
        (∑ k : Fin M, dotProduct (-A.mulVec (h k.castSucc.succ)) (η k.castSucc.succ)) +
        lamCurv * (∑ k : Fin M, dotProduct (covariantAcc Q h k) (covariantAcc Q η k)) = 0 := by
    rw [summation_by_parts_vel h η hη0 hηL,
        summation_by_parts_covariantAcc Q (covariantAcc Q h) η hη0 hηL]
    have hlin :
        (- ∑ k : Fin M, dotProduct (discreteAcc h k) (η k.castSucc.succ)) -
          (∑ k : Fin M, dotProduct (-A.mulVec (h k.castSucc.succ)) (η k.castSucc.succ)) +
          lamCurv * (∑ k : Fin M,
            dotProduct (covariantAccAdjoint Q (covariantAcc Q h) k) (η k.castSucc.succ)) =
        ∑ k : Fin M,
          dotProduct (covariantCompositeELResidual Q (fun x => -A.mulVec x) lamCurv h k)
            (η k.castSucc.succ) := by
      rw [Finset.mul_sum]
      simp only [covariantCompositeELResidual, ← Finset.sum_neg_distrib, ← Finset.sum_sub_distrib,
        ← Finset.sum_add_distrib, dotProduct, Pi.add_apply, Pi.sub_apply, Pi.neg_apply,
        Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => by ring
    rw [hlin]; simp [hel]
  have hkin_pos : 0 < ∑ l : Fin (M + 1), normSq (discreteVel η l) :=
    kinetic_variation_pos_of_ne_zero hη0 hη_ne
  have hcurv_nonneg : 0 ≤ (lamCurv / 2 : ℝ) * ∑ k : Fin M, normSq (covariantAcc Q η k) :=
    mul_nonneg (by linarith) (Finset.sum_nonneg fun _ _ => normSq_nonneg _)
  rw [hh']
  unfold survivingCompositeAction
  simp only [Finset.sum_sub_distrib] at *
  linarith

/-! ## 2. Discrete Shadow Hamiltonian, Symplectic Euler, & GENERIC Vorticity Screening -/

/-- Exact **Discrete Legendre Shadow Hamiltonian** `H_shadow(u, v) = (1/2) ‖v - u‖² + (1/2) ⟨u, A v⟩`. -/
def discreteShadowHamiltonian {d : ℕ}
    (A : Matrix (Fin d) (Fin d) ℝ) (u v : Fin d → ℝ) : ℝ :=
  (1 / 2 : ℝ) * normSq (v - u) + (1 / 2 : ℝ) * dotProduct u (A.mulVec v)

/-- Single-step Shadow-Hamiltonian conservation along Störmer–Verlet steps (`Aᵀ = A`). -/
theorem discreteShadowHamiltonian_conserved_step {d : ℕ}
    {A : Matrix (Fin d) (Fin d) ℝ} (hA : Aᵀ = A)
    {hPrev hCurr hNext : Fin d → ℝ}
    (hstep : (hNext - (2 : ℝ) • hCurr + hPrev) + A.mulVec hCurr = 0) :
    discreteShadowHamiltonian A hCurr hNext = discreteShadowHamiltonian A hPrev hCurr := by
  have hacc_eq : (hNext - hCurr) - (hCurr - hPrev) = -A.mulVec hCurr := by
    ext j
    have hj := congr_fun hstep j
    simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, Pi.neg_apply, Pi.zero_apply,
      smul_eq_mul] at hj ⊢
    linarith
  have hsum_vel : (hNext - hCurr) + (hCurr - hPrev) = hNext - hPrev := by ext j; simp
  have hkin_diff :
      normSq (hNext - hCurr) - normSq (hCurr - hPrev) =
        -dotProduct (A.mulVec hCurr) (hNext - hPrev) := by
    rw [normSq_sub_normSq, hacc_eq, hsum_vel, neg_dotProduct]
  have hpot_diff :
      dotProduct hCurr (A.mulVec hNext) - dotProduct hPrev (A.mulVec hCurr) =
        dotProduct (A.mulVec hCurr) (hNext - hPrev) := by
    rw [dotProduct_mulVec_symm hA hCurr hNext, dotProduct_comm hPrev (A.mulVec hCurr),
        ← dotProduct_sub]
  unfold discreteShadowHamiltonian
  linarith

/-- Trajectory-wide Shadow-Hamiltonian conservation across all layers `l₁, l₂`. -/
theorem discreteShadowHamiltonian_conserved_trajectory {M d : ℕ}
    {A : Matrix (Fin d) (Fin d) ℝ} (hA : Aᵀ = A)
    {h : Fin (M + 2) → (Fin d → ℝ)}
    (hel : ∀ k : Fin M, discreteAcc h k + A.mulVec (h k.castSucc.succ) = 0)
    (l₁ l₂ : Fin (M + 1)) :
    discreteShadowHamiltonian A (h l₁.castSucc) (h l₁.succ) =
      discreteShadowHamiltonian A (h l₂.castSucc) (h l₂.succ) := by
  have h_to_zero : ∀ l : Fin (M + 1),
      discreteShadowHamiltonian A (h l.castSucc) (h l.succ) =
        discreteShadowHamiltonian A (h 0) (h (Fin.succ 0)) := by
    intro l
    refine Fin.induction ?_ ?_ l
    · rw [Fin.castSucc_zero]
    · intro k ih
      have hidx : k.succ.castSucc = k.castSucc.succ := by ext; simp
      rw [hidx]
      exact (discreteShadowHamiltonian_conserved_step hA (hel k)).trans ih
  exact (h_to_zero l₁).trans (h_to_zero l₂).symm

/-- Canonical symplectic 2-form `ω((dq₁, dp₁), (dq₂, dp₂)) = ⟨dq₁, dp₂⟩ - ⟨dp₁, dq₂⟩`. -/
def symplecticOmega {d : ℕ} (dq₁ dp₁ dq₂ dp₂ : Fin d → ℝ) : ℝ :=
  dotProduct dq₁ dp₂ - dotProduct dp₁ dq₂

/-- Symplectic Euler / Störmer–Verlet step `(q, p) ↦ (q + (p - A q), p - A q)`. -/
def symplecticEulerStep {d : ℕ}
    (A : Matrix (Fin d) (Fin d) ℝ) (q p : Fin d → ℝ) : (Fin d → ℝ) × (Fin d → ℝ) :=
  (q + (p - A.mulVec q), p - A.mulVec q)

/-- Exact symplecticity of `symplecticEulerStep A` when `Aᵀ = A`. -/
theorem symplecticEulerStep_preserves_omega {d : ℕ}
    {A : Matrix (Fin d) (Fin d) ℝ} (hA : Aᵀ = A)
    (q₁ p₁ q₂ p₂ : Fin d → ℝ) :
    let s₁ := symplecticEulerStep A q₁ p₁
    let s₂ := symplecticEulerStep A q₂ p₂
    symplecticOmega s₁.1 s₁.2 s₂.1 s₂.2 = symplecticOmega q₁ p₁ q₂ p₂ := by
  dsimp only [symplecticEulerStep, symplecticOmega]
  set p₁' := p₁ - A.mulVec q₁
  set p₂' := p₂ - A.mulVec q₂
  have hdrift :
      dotProduct (q₁ + p₁') p₂' - dotProduct p₁' (q₂ + p₂') =
        dotProduct q₁ p₂' - dotProduct p₁' q₂ := by
    rw [add_dotProduct, dotProduct_add]; ring
  rw [hdrift]
  have hsym : dotProduct q₁ (A.mulVec q₂) = dotProduct (A.mulVec q₁) q₂ :=
    dotProduct_mulVec_symm hA q₁ q₂
  simp only [p₁', p₂', dotProduct_sub, sub_dotProduct, hsym]
  ring

/-- Vorticity-weighted speed-variance functional `∑ l, (sqrtSpeed l - sBar)² / (1 + vort l)`. -/
def genericOMDefect {L : ℕ} (sqrtSpeed vort : Fin L → ℝ) (sBar : ℝ) : ℝ :=
  ∑ l : Fin L, (sqrtSpeed l - sBar) ^ 2 / (1 + vort l)

/-- Non-negativity `0 ≤ genericOMDefect` for `0 ≤ vort l`. -/
theorem genericOMDefect_nonneg {L : ℕ}
    {sqrtSpeed vort : Fin L → ℝ} (hvort : ∀ l : Fin L, 0 ≤ vort l) (sBar : ℝ) :
    0 ≤ genericOMDefect sqrtSpeed vort sBar := by
  unfold genericOMDefect
  refine Finset.sum_nonneg fun l _ => ?_
  exact div_nonneg (sq_nonneg _) (by linarith [hvort l])

/-- Antotonicity of `genericOMDefect` in non-negative weights `vort₁ ≤ vort₂`. -/
theorem genericOMDefect_antitone_vort {L : ℕ}
    (sqrtSpeed : Fin L → ℝ) {vort₁ vort₂ : Fin L → ℝ} (sBar : ℝ)
    (hvort₁ : ∀ l : Fin L, 0 ≤ vort₁ l)
    (hle : ∀ l : Fin L, vort₁ l ≤ vort₂ l) :
    genericOMDefect sqrtSpeed vort₂ sBar ≤ genericOMDefect sqrtSpeed vort₁ sBar := by
  unfold genericOMDefect
  refine Finset.sum_le_sum fun l _ => ?_
  exact div_le_div_of_nonneg_left (sq_nonneg _) (by linarith [hvort₁ l]) (by linarith [hle l])

/-- `genericOMDefect = 0` iff `sqrtSpeed l = sBar` across every layer `l`. -/
theorem genericOMDefect_eq_zero_iff {L : ℕ}
    {sqrtSpeed vort : Fin L → ℝ} (hvort : ∀ l : Fin L, 0 ≤ vort l) (sBar : ℝ) :
    genericOMDefect sqrtSpeed vort sBar = 0 ↔ ∀ l : Fin L, sqrtSpeed l = sBar := by
  unfold genericOMDefect
  have hterm_nonneg : ∀ l : Fin L, 0 ≤ (sqrtSpeed l - sBar) ^ 2 / (1 + vort l) :=
    fun l => div_nonneg (sq_nonneg _) (by linarith [hvort l])
  constructor
  · intro hzero l
    have hl := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => hterm_nonneg i).mp
      hzero l (Finset.mem_univ l)
    have hden_pos : 0 < 1 + vort l := by linarith [hvort l]
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp ((div_eq_zero_iff.mp hl).resolve_right hden_pos.ne'))
  · intro hall; simp [hall]

/-! ## 3. Cotangent Symplectic Duality of Backpropagation -/

/-- **Cotangent Liouville & Symplectic Invariance of `JVP ↔ VJP`**:
For any rectangular Jacobian `J : Matrix (Fin m) (Fin n) ℝ`, reverse-mode VJP (`p_in = Jᵀ p_out`)
and forward-mode JVP (`δh_out = J δh`) preserve the Liouville 1-form `⟨p, δh⟩`, the canonical
symplectic 2-form `⟨δ₁p, δ₂h⟩ - ⟨δ₂p, δ₁h⟩`, and equivariant charge pairings (`J * ξ_in = ξ_out * J`). -/
theorem cotangent_liouville_symplectic_invariance_of_backpropagation_duality {m n : ℕ}
    (J : Matrix (Fin m) (Fin n) ℝ)
    (h δ₁h δ₂h : Fin n → ℝ)
    (p_out δ₁p_out δ₂p_out : Fin m → ℝ)
    (ξ_in : Matrix (Fin n) (Fin n) ℝ) (ξ_out : Matrix (Fin m) (Fin m) ℝ)
    (hEqv : J * ξ_in = ξ_out * J) :
    let p_in : Fin n → ℝ := Jᵀ *ᵥ p_out
    let δ₁p_in : Fin n → ℝ := Jᵀ *ᵥ δ₁p_out
    let δ₂p_in : Fin n → ℝ := Jᵀ *ᵥ δ₂p_out
    let δ₁h_out : Fin m → ℝ := J *ᵥ δ₁h
    let δ₂h_out : Fin m → ℝ := J *ᵥ δ₂h
    (dotProduct p_in δ₁h = dotProduct p_out δ₁h_out) ∧
    (dotProduct δ₁p_in δ₂h - dotProduct δ₂p_in δ₁h =
      dotProduct δ₁p_out δ₂h_out - dotProduct δ₂p_out δ₁h_out) ∧
    (dotProduct p_in (ξ_in *ᵥ h) = dotProduct p_out (ξ_out *ᵥ (J *ᵥ h))) := by
  dsimp only
  have hpair : ∀ (p : Fin m → ℝ) (v : Fin n → ℝ),
      dotProduct (Jᵀ *ᵥ p) v = dotProduct p (J *ᵥ v) := by
    intro p v
    rw [Matrix.mulVec_transpose, ← Matrix.dotProduct_mulVec]
  refine ⟨hpair p_out δ₁h, ?_, ?_⟩
  · rw [hpair δ₁p_out δ₂h, hpair δ₂p_out δ₁h]
  · rw [hpair p_out (ξ_in *ᵥ h), Matrix.mulVec_mulVec, hEqv, ← Matrix.mulVec_mulVec]

end

end Conserver
