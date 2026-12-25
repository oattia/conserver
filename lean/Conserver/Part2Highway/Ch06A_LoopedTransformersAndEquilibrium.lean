import Conserver.Part2Highway.Ch05A_UnsharedDepthGaugeAndLegendre
import Mathlib.Analysis.Complex.ExponentialBounds

/-!
# Looped Transformers, Equilibrium `JFB`, & Certified Halting

**Monograph Alignment**: Chapter 6 (*Looped Reasoning, Sparse Expert Routing, and Leak-Free Sequence Pooling*,
`ch06_loops_and_moe.tex`, §6.1, §6.4)
**Python Counterpart**: `conserver/model.py` (`Conserver` recurrent loop & spherical anchor interpolation)

## Overview
Once weights are tied across depth (`g = k_core / L_eff < 1`), depth gauge freedom locks:
1. **Autonomous Weight-Tying Obstructions (`autonomous_weight_tying_breaks_trajectory_gauge`,
   `autonomous_weight_tying_breaks_end_to_end_map`)**: Shared single-stream weights cannot absorb
   inter-step momentum either trajectory-wise or end-to-end.
2. **Symmetric Periodic Collapse vs. Cyclic Automata (`symmetric_periodic_imp_sq_eq_one`,
   `portHamiltonian_lyapunov_and_cyclic_automaton`)**: Purely symmetric operators `Tᵀ = T` satisfy
   `T^m = I ⟹ T² = I` (no period-`≥ 3` state machines), requiring skew-symmetric rotational ports
   `J = S ⊕ Ω_rot` closed by `(k - 1) + 1` macro-closure.
3. **`JFB` Ascent Counterexample vs. Contractive `K`-Step BPTT & Spherical Interpolation**:
   Non-normal contractive shear loops can point `1`-step `JFB` uphill, whereas contractive
   symmetric closure guarantees `K = 1` strict descent, full `no_grad` warmup dominance, spherical
   norm restitution, certified Banach halting, and zero-parameter self-speculative loop drafting.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Autonomous Weight-Tying Obstructions & Depth Gauge Continuum -/

/-- Shared weights `W_0 = W_1 = W` cannot absorb nonzero cross-step momentum `C 1 0 ≠ 0`. -/
theorem autonomous_weight_tying_breaks_trajectory_gauge {d : ℕ}
    {C : ℕ → ℕ → ℝ} {W : Matrix (Fin d) (Fin d) ℝ}
    (hC00 : C 0 0 = 1) (hC10 : C 1 0 ≠ 0) (hC11 : C 1 1 = 1) (hW : W ≠ 0) :
    ¬ ∃ W_tilde : Matrix (Fin d) (Fin d) ℝ,
        ∀ x : Fin d → ℝ,
          singleStreamAffineTraj (fun _ => W_tilde) (fun _ => 0) x 1 =
            coupledAffineTraj C (fun _ => W) (fun _ => 0) x 1 ∧
          singleStreamAffineTraj (fun _ => W_tilde) (fun _ => 0) x 2 =
            coupledAffineTraj C (fun _ => W) (fun _ => 0) x 2 := by
  rintro ⟨W_tilde, hmatch⟩
  have hW_eq : W_tilde = W := by
    ext i j
    have hx := (hmatch (Pi.single j 1)).1
    rw [coupledAffineTraj_succ] at hx
    have hi := congr_fun hx i
    simp only [singleStreamAffineTraj, zero_add, Finset.sum_range_one, coupledAffineTraj_zero,
      hC00, one_smul, add_zero, Pi.add_apply, Matrix.mulVec_single_one, Matrix.col_apply] at hi
    linarith
  have hzero : W = 0 := by
    ext i j
    have hx := (hmatch (Pi.single j 1)).2
    have hstep1 : coupledAffineTraj C (fun _ => W) (fun _ => 0) (Pi.single j 1) 1 =
        Pi.single j 1 + W.mulVec (Pi.single j 1) := by
      rw [coupledAffineTraj_succ]; simp [zero_add, hC00]
    rw [hW_eq, coupledAffineTraj_succ] at hx
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, zero_add, coupledAffineTraj_zero,
      hstep1, hC11, one_smul, add_zero] at hx
    have hi := congr_fun hx i
    simp only [singleStreamAffineTraj, add_zero, Pi.add_apply, Pi.smul_apply, smul_eq_mul,
      Matrix.mulVec_single_one, Matrix.col_apply] at hi
    exact (mul_eq_zero.mp (by linarith : C 1 0 * W i j = 0)).resolve_left hC10
  exact hW hzero

/-- Even at the final output `L = 2` alone, no shared symmetric single-stream `(I + W̃)²` can realize
the negative real eigenvalue `(-μ) • x` produced by 2-step momentum. -/
theorem autonomous_weight_tying_breaks_end_to_end_map {d : ℕ}
    {μ : ℝ} (hμ : 0 < μ)
    {x : Fin d → ℝ} (hx : x ≠ 0)
    {W_tilde : Matrix (Fin d) (Fin d) ℝ} (hSym : W_tildeᵀ = W_tilde) :
    let C : ℕ → ℕ → ℝ := fun l j =>
      if l = 0 ∧ j = 0 then 1
      else if l = 1 ∧ j = 0 then μ
      else if l = 1 ∧ j = 1 then 1
      else 0
    singleStreamAffineTraj (fun _ => W_tilde) (fun _ => 0) x 2 ≠
      coupledAffineTraj C (fun _ => (-1 : Matrix (Fin d) (Fin d) ℝ)) (fun _ => 0) x 2 := by
  intro C heq
  have hcoup :
      coupledAffineTraj C (fun _ => (-1 : Matrix (Fin d) (Fin d) ℝ)) (fun _ => 0) x 2 =
        (-μ) • x := by
    have h1 : coupledAffineTraj C (fun _ => (-1 : Matrix (Fin d) (Fin d) ℝ)) (fun _ => 0) x 1 = 0 := by
      rw [coupledAffineTraj_succ]; simp [C, Matrix.neg_mulVec, Matrix.one_mulVec]
    rw [coupledAffineTraj_succ]
    simp [Finset.sum_range_succ, C, h1, Matrix.neg_mulVec, Matrix.one_mulVec, neg_smul]
  have hsing :
      singleStreamAffineTraj (fun _ => W_tilde) (fun _ => 0) x 2 =
        ((1 + W_tilde) * (1 + W_tilde)).mulVec x := by
    simp only [singleStreamAffineTraj, add_zero, ← Matrix.mulVec_mulVec, Matrix.add_mulVec,
      Matrix.mulVec_add, Matrix.one_mulVec]
  rw [hcoup, hsing] at heq
  have h1sym : (1 + W_tilde)ᵀ = 1 + W_tilde := by rw [Matrix.transpose_add, Matrix.transpose_one, hSym]
  have hpsd : 0 ≤ dotProduct x (((1 + W_tilde) * (1 + W_tilde)).mulVec x) := by
    rw [← Matrix.mulVec_mulVec, ← h1sym, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose,
        h1sym, ← normSq_eq_dotProduct]
    exact normSq_nonneg _
  rw [heq, dotProduct_smul, smul_eq_mul, ← normSq_eq_dotProduct] at hpsd
  have hpos : 0 < normSq x :=
    lt_of_le_of_ne (normSq_nonneg x) (Ne.symm ((normSq_eq_zero_iff x).not.mpr hx))
  nlinarith

/-- Depth gauge-freedom fraction `g(k_core, L_eff) = k_core / L_eff`. -/
def depthGaugeFraction (k_core L_eff : ℕ) : ℝ :=
  (k_core : ℝ) / (L_eff : ℝ)

/-- Strict monotonicity and boundary values of `depthGaugeFraction k L_eff` for `1 ≤ k₁ < k₂ ≤ L_eff`. -/
theorem gauge_continuum_k_core_monotonicity_and_endpoints
    {k₁ k₂ L_eff : ℕ} (hk1 : 1 ≤ k₁) (hlt : k₁ < k₂) (hk2 : k₂ ≤ L_eff) :
    0 < depthGaugeFraction k₁ L_eff ∧
    depthGaugeFraction k₁ L_eff < depthGaugeFraction k₂ L_eff ∧
    depthGaugeFraction k₂ L_eff ≤ 1 ∧
    depthGaugeFraction L_eff L_eff = 1 := by
  have hL_pos : (0 : ℝ) < (L_eff : ℝ) := by exact_mod_cast (by omega : 0 < L_eff)
  have hk1_pos : (0 : ℝ) < (k₁ : ℝ) := by exact_mod_cast (by omega : 0 < k₁)
  have hk_lt : (k₁ : ℝ) < (k₂ : ℝ) := by exact_mod_cast hlt
  have hk2_le : (k₂ : ℝ) ≤ (L_eff : ℝ) := by exact_mod_cast hk2
  unfold depthGaugeFraction
  exact ⟨div_pos hk1_pos hL_pos, div_lt_div_of_pos_right hk_lt hL_pos,
    (div_le_one hL_pos).mpr hk2_le, div_self (ne_of_gt hL_pos)⟩

/-- Within-pass linear gauge absorption vs. cross-pass bilinear degree-`2` non-absorption on `ℝ^d`:
a within-pass linear readout `(W₂ * G_read * J₁_inv) *ᵥ (J₁_step *ᵥ h₀)` absorbs invertible step
maps identically, whereas a cross-pass bilinear map `x ↦ ⟨u, x⟩ • (W *ᵥ x)` scales quadratically
(`f (2 • x) = 4 • f x`) and cannot be represented by any single linear matrix `W_lin`. -/
theorem looped_cross_pass_bilinear_degree_obstruction {d m : ℕ}
    (W₂ W : Matrix (Fin m) (Fin d) ℝ)
    (G_read J₁_step J₁_inv : Matrix (Fin d) (Fin d) ℝ)
    (hInv : J₁_inv * J₁_step = 1)
    (h₀ x₀ u : Fin d → ℝ)
    (hu : dotProduct u x₀ ≠ 0) (hWx : W *ᵥ x₀ ≠ 0) :
    let crossMap : (Fin d → ℝ) → (Fin m → ℝ) := fun x => (dotProduct u x) • (W *ᵥ x)
    ((W₂ * G_read * J₁_inv).mulVec (J₁_step.mulVec h₀) = (W₂ * G_read).mulVec h₀) ∧
    (∀ x : Fin d → ℝ, crossMap ((2 : ℝ) • x) = (4 : ℝ) • crossMap x) ∧
    (¬ ∃ W_lin : Matrix (Fin m) (Fin d) ℝ, ∀ x : Fin d → ℝ, crossMap x = W_lin *ᵥ x) := by
  intro crossMap
  have hquad : ∀ x : Fin d → ℝ, crossMap ((2 : ℝ) • x) = (4 : ℝ) • crossMap x := by
    intro x; dsimp [crossMap]
    rw [dotProduct_smul, Matrix.mulVec_smul, smul_eq_mul, smul_smul, smul_smul]
    congr 1; ring
  refine ⟨?_, hquad, ?_⟩
  · rw [Matrix.mulVec_mulVec, Matrix.mul_assoc (W₂ * G_read) J₁_inv J₁_step, hInv, Matrix.mul_one]
  · rintro ⟨W_lin, hlin⟩
    have h2 := hquad x₀
    rw [hlin ((2 : ℝ) • x₀), hlin x₀, Matrix.mulVec_smul] at h2
    have hzero : crossMap x₀ = 0 := by
      rw [hlin x₀]; ext i
      have hi := congr_fun h2 i
      simp only [Pi.smul_apply, smul_eq_mul, Pi.zero_apply] at hi ⊢
      linarith
    rcases smul_eq_zero.mp hzero with hu0 | hw0
    · exact hu hu0
    · exact hWx hw0

/-! ## 2. Symmetric Periodic Collapse, Cyclic Shift Automata, & `(k-1)+1` Macro-Closure -/

/-- Every complex eigenvalue of a real symmetric matrix `Jᵀ = J` has zero imaginary part. -/
theorem symmetric_operator_real_eigenvalues {d : ℕ}
    {J : Matrix (Fin d) (Fin d) ℝ} (hJ : Jᵀ = J)
    {v : Fin d → ℂ} (hv : v ≠ 0) {z : ℂ}
    (heig : (J.map Complex.ofReal).mulVec v = z • v) :
    z.im = 0 := by
  let S_norm : ℝ := ∑ i : Fin d, Complex.normSq (v i)
  have hS_pos : 0 < S_norm := by
    obtain ⟨i₀, hi₀⟩ := Function.ne_iff.mp hv
    exact Finset.sum_pos' (fun i _ => Complex.normSq_nonneg (v i))
      ⟨i₀, Finset.mem_univ i₀, Complex.normSq_pos.mpr hi₀⟩
  have hquad_eig :
      (∑ i : Fin d, (starRingEnd ℂ) (v i) * ((J.map Complex.ofReal).mulVec v) i) =
        z * (S_norm : ℂ) := by
    rw [heig]
    simp only [Pi.smul_apply, smul_eq_mul, S_norm, Complex.ofReal_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← mul_assoc, mul_comm ((starRingEnd ℂ) (v i)) z, mul_assoc,
        mul_comm ((starRingEnd ℂ) (v i)) (v i), Complex.mul_conj]
  have hquad_conj :
      (starRingEnd ℂ) (∑ i : Fin d, (starRingEnd ℂ) (v i) * ((J.map Complex.ofReal).mulVec v) i) =
        ∑ i : Fin d, (starRingEnd ℂ) (v i) * ((J.map Complex.ofReal).mulVec v) i := by
    simp only [Matrix.mulVec, dotProduct, Matrix.map_apply, map_sum, map_mul,
      RingHomCompTriple.comp_apply, RingHom.id_apply, Complex.conj_ofReal, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
    have hij : J i j = J j i := by simpa [Matrix.transpose_apply] using congr_arg (fun M => M j i) hJ
    rw [hij]; ring
  rw [hquad_eig, map_mul, Complex.conj_ofReal] at hquad_conj
  have him := congr_arg Complex.im hquad_conj
  simp only [Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, mul_zero,
    Complex.conj_im, neg_mul] at him
  exact (mul_eq_zero.mp (by linarith : z.im * S_norm = 0)).resolve_right hS_pos.ne'

/-- Non-negative quadratic form of even powers `(T ^ 2) ^ k` when `Tᵀ = T`. -/
lemma symm_sq_pow_quad_nonneg {d : ℕ}
    {T : Matrix (Fin d) (Fin d) ℝ} (hT : Tᵀ = T) (k : ℕ) (u : Fin d → ℝ) :
    0 ≤ dotProduct u (((T ^ 2) ^ k).mulVec u) := by
  have hpow_sym : ∀ n : ℕ, (T ^ n)ᵀ = T ^ n := by
    intro n; induction n with
    | zero => simp
    | succ r ih => rw [pow_succ, Matrix.transpose_mul, hT, ih, ← pow_succ', pow_succ]
  have h_rewrite_pow : (T ^ 2) ^ k = (T ^ k)ᵀ * (T ^ k) := by
    rw [hpow_sym k, ← pow_add, ← pow_mul, mul_comm 2 k, Nat.mul_two]
  rw [h_rewrite_pow, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
      Matrix.vecMul_transpose, ← normSq_eq_dotProduct]
  exact normSq_nonneg _

/-- **Universal Periodic Symmetry Collapse**: `Tᵀ = T` and `T ^ m = 1` (`m > 0`) imply `T ^ 2 = 1`. -/
theorem symmetric_periodic_imp_sq_eq_one {d : ℕ}
    {T : Matrix (Fin d) (Fin d) ℝ} (hT : Tᵀ = T)
    {m : ℕ} (hm : 0 < m) (hpm : T ^ m = 1) :
    T ^ 2 = 1 := by
  set A := T ^ 2
  have hAm : A ^ m = 1 := by dsimp only [A]; rw [← pow_mul, mul_comm, pow_mul, hpm, one_pow]
  have htele : (A - 1) * (∑ k ∈ Finset.range m, A ^ k) = 0 := by
    have hmul : ∀ n : ℕ, (A - 1) * (∑ k ∈ Finset.range n, A ^ k) = A ^ n - 1 := by
      intro n; induction n with
      | zero => simp
      | succ r ih => rw [Finset.sum_range_succ, Matrix.mul_add, ih, sub_mul, one_mul, ← pow_succ']; abel
    rw [hmul m, hAm, sub_self]
  have hvec_zero : ∀ x : Fin d → ℝ, (A - 1).mulVec x = 0 := by
    intro x
    set u := (A - 1).mulVec x
    have hsum0 : dotProduct u ((∑ k ∈ Finset.range m, A ^ k).mulVec u) = 0 := by
      have hprod : (∑ k ∈ Finset.range m, A ^ k).mulVec u =
          ((∑ k ∈ Finset.range m, A ^ k) * (A - 1)).mulVec x := by dsimp only [u]; rw [Matrix.mulVec_mulVec]
      have hcomm : (∑ k ∈ Finset.range m, A ^ k) * (A - 1) = (A - 1) * (∑ k ∈ Finset.range m, A ^ k) := by
        rw [Finset.sum_mul, Finset.mul_sum]
        refine Finset.sum_congr rfl fun k _ => by rw [mul_sub, sub_mul, mul_one, one_mul, ← pow_succ, ← pow_succ']
      rw [hprod, hcomm, htele, Matrix.zero_mulVec, dotProduct_zero]
    rcases Nat.exists_eq_succ_of_ne_zero hm.ne' with ⟨m', rfl⟩
    rw [Finset.sum_range_succ', pow_zero, Matrix.add_mulVec, Matrix.one_mulVec,
        dotProduct_add, ← normSq_eq_dotProduct, Matrix.sum_mulVec] at hsum0
    have htail_nn : 0 ≤ dotProduct u (∑ k ∈ Finset.range m', (A ^ (k + 1)).mulVec u) := by
      have hdist : dotProduct u (∑ k ∈ Finset.range m', (A ^ (k + 1)).mulVec u) =
          ∑ k ∈ Finset.range m', dotProduct u ((A ^ (k + 1)).mulVec u) := by
        simp only [dotProduct, Finset.sum_apply, Finset.mul_sum]; exact Finset.sum_comm
      rw [hdist]
      exact Finset.sum_nonneg fun k _ => symm_sq_pow_quad_nonneg hT (k + 1) u
    have hu0 : normSq u = 0 := by linarith [normSq_nonneg u]
    exact (normSq_eq_zero_iff u).mp hu0
  ext i j
  have hj := congr_fun (hvec_zero (Pi.single j 1)) i
  simp only [Pi.zero_apply, Matrix.mulVec_single_one, Matrix.col_apply, Matrix.sub_apply] at hj
  linarith

/-- Canonical `m`-state cyclic shift permutation `σ_m(i) = (i + 1) mod m`. -/
def cyclicShiftEquiv (m : ℕ) [NeZero m] : Equiv.Perm (Fin m) where
  toFun i := ⟨(i.val + 1) % m, Nat.mod_lt _ (NeZero.pos m)⟩
  invFun i := ⟨(i.val + m - 1) % m, Nat.mod_lt _ (NeZero.pos m)⟩
  left_inv i := by
    ext; dsimp only
    have hm : 0 < m := NeZero.pos m
    rcases Nat.eq_or_lt_of_le (Nat.succ_le_of_lt i.isLt) with htop | hlt
    · have hi : i.val + 1 = m := by omega
      rw [hi, Nat.mod_self, zero_add, Nat.mod_eq_of_lt (Nat.sub_lt hm Nat.one_pos)]; omega
    · rw [Nat.mod_eq_of_lt hlt]
      have hsub : i.val + 1 + m - 1 = i.val + m := by omega
      rw [hsub, Nat.add_mod_right, Nat.mod_eq_of_lt i.isLt]
  right_inv i := by
    ext; dsimp only
    have hm : 0 < m := NeZero.pos m
    by_cases h0 : i.val = 0
    · rw [h0, zero_add, Nat.mod_eq_of_lt (Nat.sub_lt hm Nat.one_pos), Nat.sub_add_cancel hm, Nat.mod_self]
    · have hrew : i.val + m - 1 = (i.val - 1) + m := by omega
      rw [hrew, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega : i.val - 1 < m)]
      have h2 : i.val - 1 + 1 = i.val := by omega
      rw [h2, Nat.mod_eq_of_lt i.isLt]

/-- Permutation matrix `P_cyc` of `cyclicShiftEquiv m`. -/
def cyclicShiftMatrix (m : ℕ) [NeZero m] : Matrix (Fin m) (Fin m) ℝ :=
  Matrix.of fun i j => if j = (cyclicShiftEquiv m).symm i then 1 else 0

lemma cyclicShiftMatrix_pow_mulVec (m : ℕ) [NeZero m] (k : ℕ) (x : Fin m → ℝ) :
    ((cyclicShiftMatrix m) ^ k).mulVec x = fun i => x (((cyclicShiftEquiv m) ^ k).symm i) := by
  induction k with
  | zero => ext i; simp; rfl
  | succ r ih =>
      rw [pow_succ', ← Matrix.mulVec_mulVec, ih]
      ext i
      simp only [cyclicShiftMatrix, Matrix.mulVec, dotProduct, Matrix.of_apply, ite_mul,
        one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
      rw [pow_succ', Equiv.Perm.mul_def, Equiv.symm_trans_apply]

/-- Isometry and minimal period `m ≥ 3` (`P_cyc ^ m = 1`, `P_cyc ^ 2 ≠ 1`) of `cyclicShiftMatrix`. -/
theorem cyclicShiftMatrix_isometry_and_period (m : ℕ) [NeZero m] (hm3 : 3 ≤ m) :
    (∀ x : Fin m → ℝ, normSq ((cyclicShiftMatrix m).mulVec x) = normSq x) ∧
    (cyclicShiftMatrix m) ^ m = 1 ∧
    (cyclicShiftMatrix m) ^ 2 ≠ 1 := by
  have hisom : ∀ x : Fin m → ℝ, normSq ((cyclicShiftMatrix m).mulVec x) = normSq x := by
    intro x
    have h1 := cyclicShiftMatrix_pow_mulVec m 1 x
    rw [pow_one] at h1; rw [h1]; unfold normSq
    exact Equiv.sum_comp (cyclicShiftEquiv m).symm (fun j => (x j) ^ 2)
  have hpow_m : (cyclicShiftMatrix m) ^ m = 1 := by
    ext i j
    have hv := congr_fun (cyclicShiftMatrix_pow_mulVec m m (Pi.single j 1)) i
    simp only [Matrix.mulVec_single_one, Matrix.col_apply] at hv
    rw [hv, Matrix.one_apply]
    have hperm_m : (((cyclicShiftEquiv m) ^ m).symm i).val = i.val := by
      have hval : ∀ k : ℕ, ∀ a : Fin m, (((cyclicShiftEquiv m) ^ k) a).val = (a.val + k) % m := by
        intro k; induction k with
        | zero => intro a; simp [Nat.mod_eq_of_lt a.isLt]
        | succ r ihr =>
            intro a
            have happ : ∀ b : Fin m, (cyclicShiftEquiv m b).val = (b.val + 1) % m := fun _ => rfl
            rw [pow_succ', Equiv.Perm.mul_def, Equiv.trans_apply, happ, ihr a,
                Nat.add_mod, Nat.mod_mod, ← Nat.add_mod, add_assoc]
      let b := ((cyclicShiftEquiv m) ^ m).symm i
      have hb : ((cyclicShiftEquiv m) ^ m) b = i := Equiv.apply_symm_apply _ i
      have hbv := hval m b
      rw [hb, Nat.add_mod_right, Nat.mod_eq_of_lt b.isLt] at hbv
      exact hbv.symm
    rw [Fin.ext hperm_m, Pi.single_apply, eq_comm]
  have hsq_ne : (cyclicShiftMatrix m) ^ 2 ≠ 1 := by
    intro hsq
    let i2 : Fin m := ⟨2, by omega⟩
    let j0 : Fin m := ⟨0, by omega⟩
    have hv := congr_fun (cyclicShiftMatrix_pow_mulVec m 2 (Pi.single j0 1)) i2
    rw [hsq, Matrix.one_mulVec] at hv
    have hlhs : (Pi.single j0 (1 : ℝ) : Fin m → ℝ) i2 = 0 := by
      rw [Pi.single_eq_of_ne]; intro heq
      have hveq := congr_arg Fin.val heq; dsimp [i2, j0] at hveq; omega
    have hrhs_idx : ((cyclicShiftEquiv m) ^ 2).symm i2 = j0 := by
      apply ((cyclicShiftEquiv m) ^ 2).injective
      rw [Equiv.apply_symm_apply, sq, Equiv.Perm.mul_def, Equiv.trans_apply]
      ext
      have h1lt : 1 < m := by omega
      have h2lt : 2 < m := by omega
      simp [cyclicShiftEquiv, i2, j0, Nat.mod_eq_of_lt h1lt, Nat.mod_eq_of_lt h2lt]
    rw [hlhs, hrhs_idx, Pi.single_eq_same] at hv
    norm_num at hv
  exact ⟨hisom, hpow_m, hsq_ne⟩

/-- No symmetric step `1 + α • S` (`Sᵀ = S`) can realize `cyclicShiftMatrix m` for `m ≥ 3`. -/
theorem symmetric_step_ne_cyclicShiftMatrix {m : ℕ} [NeZero m] (hm3 : 3 ≤ m)
    (α : ℝ) {S : Matrix (Fin m) (Fin m) ℝ} (hS : Sᵀ = S) :
    (1 : Matrix (Fin m) (Fin m) ℝ) + α • S ≠ cyclicShiftMatrix m := by
  intro heq
  have hT_sym : ((1 : Matrix (Fin m) (Fin m) ℝ) + α • S)ᵀ = 1 + α • S := by
    rw [Matrix.transpose_add, Matrix.transpose_one, Matrix.transpose_smul, hS]
  have hcm := cyclicShiftMatrix_isometry_and_period m hm3
  have hpm : ((1 : Matrix (Fin m) (Fin m) ℝ) + α • S) ^ m = 1 := by rw [heq]; exact hcm.2.1
  have hsq := symmetric_periodic_imp_sq_eq_one hT_sym (by omega) hpm
  rw [heq] at hsq; exact hcm.2.2 hsq

/-- Port-Hamiltonian direct sum `J = S ⊕ Ω_rot` unites bulk Lyapunov decay with cyclic tracking. -/
theorem portHamiltonian_lyapunov_and_cyclic_automaton {d_S m : ℕ} [NeZero m] (hm3 : 3 ≤ m)
    {γ : ℝ} (hγ0 : 0 < γ) (hγ1 : γ < 1)
    (x_S : Fin d_S → ℝ) (x_Ω : Fin m → ℝ) :
    let x_S' := (1 - γ) • x_S
    let x_Ω' := (cyclicShiftMatrix m).mulVec x_Ω
    normSq x_S' = (1 - γ) ^ 2 * normSq x_S ∧
      normSq x_S' ≤ normSq x_S ∧
      (x_S ≠ 0 → normSq x_S' < normSq x_S) ∧
      normSq x_Ω' = normSq x_Ω ∧
      (cyclicShiftMatrix m) ^ m = 1 ∧
      (cyclicShiftMatrix m) ^ 2 ≠ 1 := by
  have hcm := cyclicShiftMatrix_isometry_and_period m hm3
  have hns : normSq ((1 - γ) • x_S) = (1 - γ) ^ 2 * normSq x_S := by
    simp only [normSq, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by ring
  have hsq_lt : (1 - γ) ^ 2 < 1 := by nlinarith
  refine ⟨hns, by rw [hns]; nlinarith [normSq_nonneg x_S], ?_, hcm.1 x_Ω, hcm.2.1, hcm.2.2⟩
  intro hx; rw [hns]
  have hpos : 0 < normSq x_S :=
    lt_of_le_of_ne (normSq_nonneg x_S) (Ne.symm ((normSq_eq_zero_iff x_S).not.mpr hx))
  nlinarith

/-- `(k - 1) + 1` Macro-Closure Hurwitz theorem: skew-symmetric curl cancels out of energy dissipation. -/
theorem macro_closure_skew_curl_cancellation_and_hurwitz {k_pre d : ℕ}
    (S Ω : Fin k_pre → Matrix (Fin d) (Fin d) ℝ)
    (D_close Ω_close : Matrix (Fin d) (Fin d) ℝ)
    (β : Fin k_pre → ℝ) (γ_close μ_margin : ℝ)
    (hSkew : ∀ i, (Ω i).transpose = -(Ω i))
    (hSkew_c : Ω_close.transpose = -Ω_close)
    (hSymBound : ∀ i v, dotProduct v ((S i).mulVec v) ≤ β i * normSq v)
    (hCloseDiss : ∀ v, γ_close * normSq v ≤ dotProduct v (D_close.mulVec v))
    (hMargin : (∑ i : Fin k_pre, β i) + μ_margin ≤ γ_close)
    (v : Fin d → ℝ) :
    let J_macro := (∑ i : Fin k_pre, (S i + Ω i)) + (-D_close + Ω_close)
    dotProduct v (J_macro.mulVec v) ≤ -μ_margin * normSq v ∧
    (0 < μ_margin → v ≠ 0 → dotProduct v (J_macro.mulVec v) < 0) := by
  intro J_macro
  have hmul_sum :
      (∑ i : Fin k_pre, (S i + Ω i)).mulVec v =
        ∑ i : Fin k_pre, ((S i).mulVec v + (Ω i).mulVec v) := by
    ext j
    simp only [Matrix.mulVec, dotProduct, Finset.sum_apply, Matrix.sum_apply, Matrix.add_apply,
      Pi.add_apply, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun c _ => by ring
  have hdot_sum :
      dotProduct v ((∑ i : Fin k_pre, (S i + Ω i)).mulVec v) =
        ∑ i : Fin k_pre, dotProduct v ((S i).mulVec v) := by
    rw [hmul_sum, dotProduct_sum]
    refine Finset.sum_congr rfl fun i _ => by
      rw [dotProduct_add, skew_symmetric_quad_form_zero (Ω i) (hSkew i) v]; ring
  have hdot_close :
      dotProduct v ((-D_close + Ω_close).mulVec v) = -dotProduct v (D_close.mulVec v) := by
    rw [Matrix.add_mulVec, Matrix.neg_mulVec, dotProduct_add, dotProduct_neg,
      skew_symmetric_quad_form_zero Ω_close hSkew_c v]; ring
  have htot :
      dotProduct v (J_macro.mulVec v) =
        (∑ i : Fin k_pre, dotProduct v ((S i).mulVec v)) - dotProduct v (D_close.mulVec v) := by
    change dotProduct v (((∑ i : Fin k_pre, (S i + Ω i)) + (-D_close + Ω_close)).mulVec v) = _
    rw [Matrix.add_mulVec, dotProduct_add, hdot_sum, hdot_close]; ring
  have hsum_le :
      (∑ i : Fin k_pre, dotProduct v ((S i).mulVec v)) ≤ (∑ i : Fin k_pre, β i) * normSq v := by
    rw [Finset.sum_mul]; exact Finset.sum_le_sum fun i _ => hSymBound i v
  have hc_ge := hCloseDiss v
  have hvn := normSq_nonneg v
  refine ⟨by nlinarith, fun hμ hv_ne => ?_⟩
  have hv_pos : 0 < normSq v :=
    lt_of_le_of_ne hvn (Ne.symm ((normSq_eq_zero_iff v).not.mpr hv_ne))
  nlinarith

/-- Nonlinear `r`-pass macro-closure contraction `‖M^[r] x - M^[r] y‖² ≤ ρ^r ‖x - y‖²`. -/
theorem macro_closure_nonlinear_contraction {d : ℕ}
    (F_pre F_close : (Fin d → ℝ) → (Fin d → ℝ))
    (L_pre γ_close ρ : ℝ)
    (hL : 0 ≤ L_pre) (hγ : 0 ≤ γ_close) (hρ : γ_close * L_pre ≤ ρ)
    (hLipPre : ∀ u v, normSq (F_pre u - F_pre v) ≤ L_pre * normSq (u - v))
    (hLipClose : ∀ u v, normSq (F_close u - F_close v) ≤ γ_close * normSq (u - v)) :
    ∀ (r : ℕ) (x y : Fin d → ℝ),
      normSq (((F_close ∘ F_pre)^[r]) x - ((F_close ∘ F_pre)^[r]) y) ≤ ρ ^ r * normSq (x - y) := by
  have hρ_nn : 0 ≤ ρ := le_trans (mul_nonneg hγ hL) hρ
  have h1 : ∀ u v, normSq ((F_close ∘ F_pre) u - (F_close ∘ F_pre) v) ≤ ρ * normSq (u - v) := by
    intro u v
    calc
      normSq (F_close (F_pre u) - F_close (F_pre v))
          ≤ γ_close * normSq (F_pre u - F_pre v) := hLipClose _ _
      _ ≤ γ_close * (L_pre * normSq (u - v)) := mul_le_mul_of_nonneg_left (hLipPre u v) hγ
      _ = (γ_close * L_pre) * normSq (u - v) := by ring
      _ ≤ ρ * normSq (u - v) := mul_le_mul_of_nonneg_right hρ (normSq_nonneg _)
  intro r; induction r with
  | zero => intro x y; simp
  | succ n ih =>
    intro x y
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply']
    calc
      normSq ((F_close ∘ F_pre) (((F_close ∘ F_pre)^[n]) x) -
              (F_close ∘ F_pre) (((F_close ∘ F_pre)^[n]) y))
          ≤ ρ * normSq (((F_close ∘ F_pre)^[n]) x - ((F_close ∘ F_pre)^[n]) y) := h1 _ _
      _ ≤ ρ * (ρ ^ n * normSq (x - y)) := mul_le_mul_of_nonneg_left (ih x y) hρ_nn
      _ = ρ ^ (n + 1) * normSq (x - y) := by ring

/-! ## 3. `JFB` Equilibrium Backprop, Spherical Restitution, & Certified Halting -/

/-- Non-normal `2×2` shear loop Jacobian `!![1/2, 0; 2, 1/2]` (`λ = 1/2 < 1`, `λ_max(S) = 3/2 > 1`). -/
def nonNormalLoopJac : Matrix (Fin 2) (Fin 2) ℝ :=
  !![(1 / 2 : ℝ), 0; 2, (1 / 2 : ℝ)]

/-- Non-normal contractive shear loop causes `1-step JFB` to point strictly uphill (`⟨g_true, g_jfb⟩ = -1 < 0`). -/
theorem nonnormal_contractive_loop_jfb_ascent_counterexample :
    let J := nonNormalLoopJac
    let N := J - (1 / 2 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ)
    let g_true : Fin 2 → ℝ := ![1, 1]
    let g_jfb : Fin 2 → ℝ := ![-(3 / 2 : ℝ), (1 / 2 : ℝ)]
    N * N = 0 ∧
    dotProduct g_true (J.mulVec g_true) = 3 ∧
    normSq g_true < dotProduct g_true (J.mulVec g_true) ∧
    ((1 : Matrix (Fin 2) (Fin 2) ℝ) - J.transpose).mulVec g_true = g_jfb ∧
    dotProduct g_true g_jfb = -1 ∧
    dotProduct g_true g_jfb < 0 := by
  intro J N g_true g_jfb
  have hnilp : N * N = 0 := by
    ext i j; fin_cases i <;> fin_cases j <;>
      simp [N, J, nonNormalLoopJac, Matrix.mul_apply, Fin.sum_univ_two]
  have hquad : dotProduct g_true (J.mulVec g_true) = 3 := by
    simp [g_true, J, nonNormalLoopJac, Matrix.mulVec, dotProduct, Fin.sum_univ_two]; norm_num
  have hns : normSq g_true = 2 := by simp [normSq, g_true, Fin.sum_univ_two]; norm_num
  have himp : ((1 : Matrix (Fin 2) (Fin 2) ℝ) - J.transpose).mulVec g_true = g_jfb := by
    ext i; fin_cases i <;>
      simp [g_true, g_jfb, J, nonNormalLoopJac, Matrix.mulVec, dotProduct, Fin.sum_univ_two] <;> norm_num
  have hascent : dotProduct g_true g_jfb = -1 := by
    simp [g_true, g_jfb, dotProduct, Fin.sum_univ_two]; norm_num
  exact ⟨hnilp, hquad, by linarith, himp, hascent, by linarith⟩

/-- Contractive closure (`‖A_K g‖² ≤ ρ_K² ‖g‖²`, `ρ_K < 1`) guarantees strict descent for `K = 1` `JFB`. -/
theorem port_hamiltonian_truncated_bptt_certified_descent {d : ℕ}
    (A_K : (Fin d → ℝ) → (Fin d → ℝ)) (g_true : Fin d → ℝ) (ρ_K : ℝ)
    (hg : g_true ≠ 0) (hρ0 : 0 ≤ ρ_K) (hρ1 : ρ_K < 1)
    (hcontract : normSq (A_K g_true) ≤ ρ_K ^ 2 * normSq g_true) :
    let g_bptt := g_true - A_K g_true
    (1 - ρ_K) * normSq g_true ≤ dotProduct g_true g_bptt ∧
    0 < dotProduct g_true g_bptt ∧
    normSq (g_bptt - g_true) ≤ ρ_K ^ 2 * normSq g_true := by
  intro g_bptt
  have hg_pos : 0 < normSq g_true :=
    lt_of_le_of_ne (normSq_nonneg g_true) (Ne.symm ((normSq_eq_zero_iff g_true).not.mpr hg))
  have hcs : dotProduct g_true (A_K g_true) ≤ ρ_K * normSq g_true := by
    by_cases hρz : ρ_K = 0
    · subst hρz
      have hz_eq : normSq (A_K g_true) = 0 := le_antisymm (by simpa using hcontract) (normSq_nonneg _)
      simp [(normSq_eq_zero_iff _).mp hz_eq]
    · have hρ_pos : 0 < ρ_K := lt_of_le_of_ne hρ0 (Ne.symm hρz)
      have hdiff_nn : 0 ≤ normSq (ρ_K • g_true - A_K g_true) := normSq_nonneg _
      have hexp : normSq (ρ_K • g_true - A_K g_true) =
          ρ_K ^ 2 * normSq g_true - 2 * ρ_K * dotProduct g_true (A_K g_true) + normSq (A_K g_true) := by
        unfold normSq dotProduct
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun i _ => by simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
      have h2 : (2 * ρ_K) * dotProduct g_true (A_K g_true) ≤ (2 * ρ_K) * (ρ_K * normSq g_true) := by
        linarith [hdiff_nn, hexp, hcontract]
      exact le_of_mul_le_mul_left h2 (by linarith)
  have hlb : (1 - ρ_K) * normSq g_true ≤ dotProduct g_true g_bptt := by
    dsimp only [g_bptt]; rw [dotProduct_sub, ← normSq_eq_dotProduct]; linarith [hcs]
  have hpos : 0 < dotProduct g_true g_bptt := lt_of_lt_of_le (mul_pos (by linarith) hg_pos) hlb
  have herr : normSq (g_bptt - g_true) ≤ ρ_K ^ 2 * normSq g_true := by
    have hsub : g_bptt - g_true = -(A_K g_true) := by dsimp only [g_bptt]; ext i; simp
    have hneg_ns : normSq (-(A_K g_true)) = normSq (A_K g_true) := by unfold normSq; simp
    rw [hsub, hneg_ns]; exact hcontract
  exact ⟨hlb, hpos, herr⟩

/-- Pass-scheduled loop applying `F_expressive` for `r < r₀` and `F_contract` for `r ≥ r₀`. -/
def passScheduledLoop {X : Type*}
    (r₀ : ℕ) (F_expressive F_contract : X → X) (x₀ : X) : ℕ → X
  | 0 => x₀
  | r + 1 =>
      let prev := passScheduledLoop r₀ F_expressive F_contract x₀ r
      if r < r₀ then F_expressive prev else F_contract prev

/-- Pass-scheduled closure preserves `100%` shallow expressivity while contracting for `r ≥ r₀`. -/
theorem pass_scheduled_asymptotic_closure {d : ℕ}
    (r₀ : ℕ) (F_exp F_con : (Fin d → ℝ) → (Fin d → ℝ))
    (x₀ x_star : Fin d → ℝ) (ρ : ℝ) (hρ : 0 ≤ ρ)
    (hCon : ∀ u, normSq (F_con u - x_star) ≤ ρ * normSq (u - x_star)) :
    (∀ r : ℕ, r ≤ r₀ → passScheduledLoop r₀ F_exp F_con x₀ r = (F_exp^[r]) x₀) ∧
    (∀ k : ℕ,
      normSq (passScheduledLoop r₀ F_exp F_con x₀ (r₀ + k) - x_star) ≤
        ρ ^ k * normSq ((F_exp^[r₀]) x₀ - x_star)) := by
  have hshallow : ∀ r : ℕ, r ≤ r₀ → passScheduledLoop r₀ F_exp F_con x₀ r = (F_exp^[r]) x₀ := by
    intro r hr; induction r with
    | zero => simp [passScheduledLoop]
    | succ n ih =>
      have hn_lt : n < r₀ := by omega
      simp only [passScheduledLoop, hn_lt, ↓reduceIte, ih (by omega), Function.iterate_succ_apply']
  refine ⟨hshallow, ?_⟩
  intro k; induction k with
  | zero => simp [hshallow r₀ (le_refl r₀)]
  | succ m ih =>
    have hge : ¬ (r₀ + m < r₀) := by omega
    rw [Nat.add_succ, passScheduledLoop]; simp only [hge, ↓reduceIte]
    calc
      normSq (F_con (passScheduledLoop r₀ F_exp F_con x₀ (r₀ + m)) - x_star)
          ≤ ρ * normSq (passScheduledLoop r₀ F_exp F_con x₀ (r₀ + m) - x_star) := hCon _
      _ ≤ ρ * (ρ ^ m * normSq ((F_exp^[r₀]) x₀ - x_star)) := mul_le_mul_of_nonneg_left ih hρ
      _ = ρ ^ (m + 1) * normSq ((F_exp^[r₀]) x₀ - x_star) := by ring

/-- Full `no_grad` warmup (`r_2 > r_1`) on a `gamma`-contractive loop `F` (`F x_star = x_star`)
strictly tightens `L_g`-Lipschitz `1`-step JFB gradient bias `‖G(F^[r] x₀) - G(x*)‖₂²`. -/
theorem jfb_truncated_forward_warmup_bias_vs_full_warmup {d m : ℕ}
    (F : (Fin d → ℝ) → (Fin d → ℝ))
    (G : (Fin d → ℝ) → (Fin m → ℝ))
    (x₀ x_star : Fin d → ℝ) (gamma L_g : ℝ) {r_1 r_2 : ℕ}
    (hg0 : 0 < gamma) (hg1 : gamma < 1) (hLg : 0 < L_g)
    (hne : x₀ ≠ x_star)
    (hCon : ∀ x : Fin d → ℝ, normSq (F x - x_star) ≤ gamma * normSq (x - x_star))
    (hLip : ∀ x : Fin d → ℝ, normSq (G x - G x_star) ≤ L_g * normSq (x - x_star))
    (hr : r_1 < r_2) :
    normSq (G (F^[r_2] x₀) - G x_star) ≤ L_g * gamma ^ r_2 * normSq (x₀ - x_star) ∧
    L_g * gamma ^ r_2 * normSq (x₀ - x_star) < L_g * gamma ^ r_1 * normSq (x₀ - x_star) := by
  have hiter : ∀ k : ℕ, normSq (F^[k] x₀ - x_star) ≤ gamma ^ k * normSq (x₀ - x_star) := by
    intro k; induction k with
    | zero => simp
    | succ k ih =>
        rw [Function.iterate_succ_apply']
        calc normSq (F (F^[k] x₀) - x_star)
            ≤ gamma * normSq (F^[k] x₀ - x_star) := hCon _
          _ ≤ gamma * (gamma ^ k * normSq (x₀ - x_star)) := mul_le_mul_of_nonneg_left ih (le_of_lt hg0)
          _ = gamma ^ (k + 1) * normSq (x₀ - x_star) := by rw [pow_succ']; ring
  have hd0_pos : 0 < normSq (x₀ - x_star) :=
    lt_of_le_of_ne (normSq_nonneg _)
      (Ne.symm ((normSq_eq_zero_iff _).not.mpr (sub_ne_zero.mpr hne)))
  refine ⟨?_, ?_⟩
  · calc normSq (G (F^[r_2] x₀) - G x_star)
        ≤ L_g * normSq (F^[r_2] x₀ - x_star) := hLip _
      _ ≤ L_g * (gamma ^ r_2 * normSq (x₀ - x_star)) :=
          mul_le_mul_of_nonneg_left (hiter r_2) (le_of_lt hLg)
      _ = L_g * gamma ^ r_2 * normSq (x₀ - x_star) := by ring
  · have hpow_lt : gamma ^ r_2 < gamma ^ r_1 := pow_lt_pow_right_of_lt_one₀ hg0 hg1 hr
    nlinarith [mul_lt_mul_of_pos_left (mul_lt_mul_of_pos_right hpow_lt hd0_pos) hLg]

/-- Spherical `JFB` radial norm restitution & distributed `all_reduce` router-bias mean consensus:
local worker updates `b_local w` diverge under heterogeneous rank loads (`load r₁ ≠ load r₂`),
whereas `all_reduce` synchronization `b_sync` equals the exact cross-worker mean `(∑ w, b_local w) / W`
while keeping every worker's router bias identical. -/
theorem spherical_jfb_norm_preservation_and_ddp_allreduce_router_bias_consensus {d W : ℕ}
    (hW : 1 ≤ W)
    (u h₀ : Fin d → ℝ) (R α b_init η target : ℝ)
    (load : Fin W → ℝ) (r₁ r₂ : Fin W)
    (hu : normSq u = R ^ 2) (hh₀ : normSq h₀ = R ^ 2)
    (hdot_lt : dotProduct u h₀ < R ^ 2)
    (hα_pos : 0 < α) (hα_lt1 : α < 1)
    (h_b_pos : 0 < normSq ((1 - α) • u + α • h₀))
    (hη : η ≠ 0) (hload_ne : load r₁ ≠ load r₂) :
    let b_euc : Fin d → ℝ := (1 - α) • u + α • h₀
    let b_sph : Fin d → ℝ := (R / Real.sqrt (normSq b_euc)) • b_euc
    let b_local : Fin W → ℝ := fun w => b_init + η * (target - load w)
    let load_sync : ℝ := (∑ w : Fin W, load w) / (W : ℝ)
    let b_sync : ℝ := b_init + η * (target - load_sync)
    (normSq b_euc < R ^ 2 ∧ normSq b_sph = R ^ 2) ∧
    (b_local r₁ ≠ b_local r₂) ∧
    ((∑ w : Fin W, b_local w) / (W : ℝ) = b_sync) := by
  dsimp only
  set b_euc : Fin d → ℝ := (1 - α) • u + α • h₀
  have hW_ne : (W : ℝ) ≠ 0 := ne_of_gt (Nat.cast_pos.mpr (lt_of_lt_of_le zero_lt_one hW))
  have hb_exp :
      normSq b_euc = (1 - α) ^ 2 * R ^ 2 + α ^ 2 * R ^ 2 + 2 * α * (1 - α) * dotProduct u h₀ := by
    dsimp [b_euc]
    rw [normSq_eq_dotProduct, dotProduct_add, add_dotProduct, add_dotProduct,
      dotProduct_smul, smul_dotProduct, smul_dotProduct, dotProduct_smul,
      dotProduct_smul, smul_dotProduct, smul_dotProduct, dotProduct_smul,
      dotProduct_comm h₀ u, ← normSq_eq_dotProduct u, ← normSq_eq_dotProduct h₀, hu, hh₀]
    simp only [smul_eq_mul]; ring
  have hb_lt : normSq b_euc < R ^ 2 := by
    have h1ma : 0 < 1 - α := by linarith
    have hcoef_pos : 0 < 2 * α * (1 - α) := by positivity
    have hmul_lt := mul_lt_mul_of_pos_left hdot_lt hcoef_pos
    have hid : (1 - α) ^ 2 * R ^ 2 + α ^ 2 * R ^ 2 + 2 * α * (1 - α) * R ^ 2 = R ^ 2 := by ring
    linarith
  have hb_sph_eq : normSq ((R / Real.sqrt (normSq b_euc)) • b_euc) = R ^ 2 := by
    have hscale : ∀ (c : ℝ) (z : Fin d → ℝ), normSq (c • z) = c ^ 2 * normSq z := by
      intro c z; unfold normSq; rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring
    rw [hscale, div_pow, Real.sq_sqrt (le_of_lt h_b_pos), div_mul_cancel₀ _ (ne_of_gt h_b_pos)]
  refine ⟨⟨hb_lt, hb_sph_eq⟩, ?_, ?_⟩
  · intro heq
    have hl0 : load r₂ - load r₁ = 0 :=
      (mul_eq_zero.mp (by linarith : η * (load r₂ - load r₁) = 0)).resolve_left hη
    exact hload_ne (by linarith)
  · have hsum_loc :
        (∑ w : Fin W, (b_init + η * (target - load w))) =
          (W : ℝ) * (b_init + η * target) - η * (∑ w : Fin W, load w) := by
      calc
        (∑ w : Fin W, (b_init + η * (target - load w)))
            = ∑ w : Fin W, ((b_init + η * target) - η * load w) :=
                Finset.sum_congr rfl fun _ _ => by ring
        _ = (∑ _w : Fin W, (b_init + η * target)) - ∑ w : Fin W, η * load w :=
                Finset.sum_sub_distrib _ _
        _ = (W : ℝ) * (b_init + η * target) - η * (∑ w : Fin W, load w) := by
                rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
                    ← Finset.mul_sum]
    rw [hsum_loc]
    field_simp [hW_ne]
    ring

/-- Contractive Banach halting certificate `dist(x, x*) ≤ dist(x, F x) / (1 - ρ)` vs. `90°` swirl non-halting. -/
theorem contractive_closure_halting_bound_vs_swirl_nonhalting {X : Type*}
    (dist_fn : X → X → ℝ) (F : X → X) (x x_star : X) (ρ : ℝ)
    (hρ1 : ρ < 1)
    (htri : dist_fn x x_star ≤ dist_fn x (F x) + dist_fn (F x) x_star)
    (hcon : dist_fn (F x) x_star ≤ ρ * dist_fn x x_star)
    (x₀ : Fin 2 → ℝ) (hx₀ : x₀ ≠ 0) (r : ℕ) :
    dist_fn x x_star ≤ dist_fn x (F x) / (1 - ρ) ∧
    let S := planarRot2D 0 1
    normSq (S^[r + 1] x₀ - S^[r] x₀) = 2 * normSq x₀ ∧
    0 < normSq (S^[r + 1] x₀ - S^[r] x₀) := by
  have h1ρ : 0 < 1 - ρ := by linarith
  have hcert : dist_fn x x_star ≤ dist_fn x (F x) / (1 - ρ) := by
    rw [le_div_iff₀ h1ρ]; linarith [htri, hcon]
  refine ⟨hcert, ?_⟩
  intro S
  have hstep_norm : ∀ u : Fin 2 → ℝ, normSq (S u - u) = 2 * normSq u := by
    intro u; unfold normSq
    simp only [Fin.sum_univ_two, S, planarRot2D, Pi.sub_apply, Matrix.cons_val_zero,
      Matrix.cons_val_one]; ring
  have hiso : ∀ u : Fin 2 → ℝ, normSq (S u) = normSq u := by
    intro u; unfold normSq
    simp only [Fin.sum_univ_two, S, planarRot2D, Matrix.cons_val_zero,
      Matrix.cons_val_one]; ring
  have hiter_iso : ∀ k : ℕ, normSq (S^[k] x₀) = normSq x₀ := by
    intro k; induction k with
    | zero => rfl
    | succ n ih => rw [Function.iterate_succ_apply', hiso, ih]
  have heq : normSq (S^[r + 1] x₀ - S^[r] x₀) = 2 * normSq x₀ := by
    rw [Function.iterate_succ_apply', hstep_norm (S^[r] x₀), hiter_iso r]
  have hx_pos : 0 < normSq x₀ :=
    lt_of_le_of_ne (normSq_nonneg x₀) (Ne.symm ((normSq_eq_zero_iff x₀).not.mpr hx₀))
  exact ⟨heq, by linarith⟩

/-- Zero-parameter self-speculative contractive loop draft error bound `(ρ^r / (1 - ρ)) dist(x₀, F x₀)`,
derived directly from triangle inequality + `ρ`-contraction without an assumed a-priori bound. -/
theorem self_speculative_contractive_loop_draft_bound {X : Type*}
    (dist_fn : X → X → ℝ) (F : X → X) (x₀ x_star : X) (ρ : ℝ)
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hd₀ : 0 ≤ dist_fn x₀ (F x₀))
    (htri : dist_fn x₀ x_star ≤ dist_fn x₀ (F x₀) + dist_fn (F x₀) x_star)
    (hcon : ∀ x : X, dist_fn (F x) x_star ≤ ρ * dist_fn x x_star) :
    let d₀ := dist_fn x₀ (F x₀)
    (dist_fn x₀ x_star ≤ d₀ / (1 - ρ)) ∧
    (∀ r : ℕ, dist_fn (F^[r] x₀) x_star ≤ (ρ ^ r / (1 - ρ)) * d₀) ∧
    (∀ r : ℕ, (ρ ^ (r + 1) / (1 - ρ)) * d₀ ≤ (ρ ^ r / (1 - ρ)) * d₀) := by
  dsimp only
  have h1ρ : 0 < 1 - ρ := by linarith
  have hapriori : dist_fn x₀ x_star ≤ dist_fn x₀ (F x₀) / (1 - ρ) := by
    rw [le_div_iff₀ h1ρ]; linarith [htri, hcon x₀]
  have hiter : ∀ k : ℕ, dist_fn (F^[k] x₀) x_star ≤ ρ ^ k * dist_fn x₀ x_star := by
    intro k; induction k with
    | zero => simp
    | succ k ih =>
        rw [Function.iterate_succ_apply']
        calc dist_fn (F (F^[k] x₀)) x_star
            ≤ ρ * dist_fn (F^[k] x₀) x_star := hcon _
          _ ≤ ρ * (ρ ^ k * dist_fn x₀ x_star) := mul_le_mul_of_nonneg_left ih hρ0
          _ = ρ ^ (k + 1) * dist_fn x₀ x_star := by rw [pow_succ']; ring
  refine ⟨hapriori, ?_, ?_⟩
  · intro r
    calc
      dist_fn (F^[r] x₀) x_star ≤ ρ ^ r * dist_fn x₀ x_star := hiter r
      _ ≤ ρ ^ r * (dist_fn x₀ (F x₀) / (1 - ρ)) := mul_le_mul_of_nonneg_left hapriori (pow_nonneg hρ0 r)
      _ = (ρ ^ r / (1 - ρ)) * dist_fn x₀ (F x₀) := by ring
  · intro r
    have hpow_le : ρ ^ (r + 1) ≤ ρ ^ r := by
      rw [pow_succ]; exact mul_le_of_le_one_right (pow_nonneg hρ0 r) (le_of_lt hρ1)
    exact mul_le_mul_of_nonneg_right
      (div_le_div_of_nonneg_right hpow_le (le_of_lt h1ρ)) hd₀

end

end Conserver
