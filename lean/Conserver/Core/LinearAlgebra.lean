import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.Normed.Algebra.MatrixExponential
import Mathlib.Analysis.Matrix.Normed
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.UnitaryGroup
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.Calculus.FDeriv.Comp
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Analysis.Calculus.FDeriv.Prod
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Gradient.Basic

/-!
# Core Linear-Algebraic, Orthogonal, & Division-Algebra Primitives

**Monograph Alignment**: Chapter 2 (*A Visual Primer: Vectors, Coordinate Frames, Cells, and Transport*,
`ch02_mathematical_background.tex`, §2.1–§2.6) & Chapter 3 (`ch03_symmetry_and_conservation.tex`, §3.4–§3.5)
**Python Counterpart**: `conserver/linear_and_gates.py`, `conserver/orthogonal_retraction.py`,
`conserver/geometric_positions.py`, & `mini_conserver/mini_conserver.py`

This module centralizes the finite-dimensional Euclidean, Stiefel/orthogonal, Frobenius,
Lie-exponential, Hurwitz division-algebra (`ℝ, ℂ, ℍ`), planar `SO(2)` rotary, and Householder
reflection primitives used throughout Parts I–VII of the `Conserver` formalization.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Finite-Dimensional Euclidean Inner Products, Norms, & Cauchy–Schwarz -/

/-- Squared Euclidean norm `‖x‖₂² = ∑ j, (x j)²` on a fiber `Fin d → ℝ`. -/
def normSq {d : ℕ} (x : Fin d → ℝ) : ℝ :=
  ∑ j : Fin d, (x j) ^ 2

/-- `normSq x` equals the standard Euclidean dot product `x ⬝ᵥ x`. -/
lemma normSq_eq_dotProduct {d : ℕ} (x : Fin d → ℝ) :
    normSq x = dotProduct x x := by
  simp only [normSq, dotProduct, sq]

/-- Non-negativity of the squared Euclidean norm `0 ≤ normSq x`. -/
lemma normSq_nonneg {d : ℕ} (x : Fin d → ℝ) : 0 ≤ normSq x :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

/-- Definiteness of the squared Euclidean norm: `normSq x = 0 ↔ x = 0`. -/
lemma normSq_eq_zero_iff {d : ℕ} (x : Fin d → ℝ) :
    normSq x = 0 ↔ x = 0 := by
  constructor
  · intro h
    ext j
    have hj : (x j) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)).mp h j (Finset.mem_univ j)
    exact sq_eq_zero_iff.mp hj
  · rintro rfl
    simp [normSq]

/-- Difference of squared Euclidean norms: `‖a‖² - ‖b‖² = ⟨a - b, a + b⟩`. -/
lemma normSq_sub_normSq {d : ℕ} (a b : Fin d → ℝ) :
    normSq a - normSq b = dotProduct (a - b) (a + b) := by
  simp only [normSq, dotProduct, Pi.sub_apply, Pi.add_apply, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => by ring

/-- Exact Pythagorean identity for orthogonal linear combinations `a • x + b • y` (`x ⬝ᵥ y = 0`). -/
theorem normSq_smul_add_orth {d : ℕ}
    (x y : Fin d → ℝ) (a b : ℝ) (horth : dotProduct x y = 0) :
    normSq (a • x + b • y) = a ^ 2 * normSq x + b ^ 2 * normSq y := by
  unfold normSq
  have hexp :
      (∑ j : Fin d, (a * x j + b * y j) ^ 2) =
        a ^ 2 * (∑ j : Fin d, (x j) ^ 2) +
          (2 * a * b) * (∑ j : Fin d, x j * y j) +
          b ^ 2 * (∑ j : Fin d, (y j) ^ 2) := by
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hxy : (∑ j : Fin d, x j * y j) = 0 := horth
  change (∑ j : Fin d, (a * x j + b * y j) ^ 2) = _
  rw [hexp, hxy]
  ring

/-- Exact Pythagorean identity for any finite sum of pairwise orthogonal vectors in `ℝ^d`. -/
theorem normSq_sum_pairwise_orthogonal {k d : ℕ}
    (v : Fin k → Fin d → ℝ)
    (horth : ∀ i j : Fin k, i ≠ j → dotProduct (v i) (v j) = 0) :
    normSq (∑ i : Fin k, v i) = ∑ i : Fin k, normSq (v i) := by
  rw [normSq_eq_dotProduct, sum_dotProduct]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [dotProduct_sum, Finset.sum_eq_single i]
  · exact (normSq_eq_dotProduct (v i)).symm
  · intro j _ hji
    exact horth i j (Ne.symm hji)
  · intro hi_mem
    exact False.elim (hi_mem (Finset.mem_univ i))

/-- Finite-dimensional Cauchy–Schwarz inequality `(⟨u, v⟩)² ≤ normSq u * normSq v`, proved
algebraically via Lagrange's bivariate sum-of-squares identity. -/
theorem cauchy_schwarz_fin {d : ℕ} (u v : Fin d → ℝ) :
    (dotProduct u v) ^ 2 ≤ normSq u * normSq v := by
  have hnonneg :
      0 ≤ ∑ i : Fin d, ∑ j : Fin d, (u i * v j - u j * v i) ^ 2 :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg _
  have hid :
      (∑ i : Fin d, ∑ j : Fin d, (u i * v j - u j * v i) ^ 2) =
        2 * (normSq u * normSq v - (dotProduct u v) ^ 2) := by
    have hexp :
        (∑ i : Fin d, ∑ j : Fin d, (u i * v j - u j * v i) ^ 2) =
          (∑ i : Fin d, ∑ j : Fin d, (u i) ^ 2 * (v j) ^ 2) -
          2 * (∑ i : Fin d, ∑ j : Fin d, (u i * v i) * (u j * v j)) +
          (∑ i : Fin d, ∑ j : Fin d, (u j) ^ 2 * (v i) ^ 2) := by
      simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    have hs1 :
        (∑ i : Fin d, ∑ j : Fin d, (u i) ^ 2 * (v j) ^ 2) = normSq u * normSq v := by
      unfold normSq
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
    have hs3 :
        (∑ i : Fin d, ∑ j : Fin d, (u j) ^ 2 * (v i) ^ 2) = normSq u * normSq v := by
      rw [Finset.sum_comm]
      exact hs1
    have hs2 :
        (∑ i : Fin d, ∑ j : Fin d, (u i * v i) * (u j * v j)) = (dotProduct u v) ^ 2 := by
      unfold dotProduct
      rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
    rw [hexp, hs1, hs2, hs3]
    ring
  linarith

/-- Elementary sum-of-powers vs. power-of-sum inequality on any `Finset` of nonnegative reals:
`∑ i ∈ s, f(i)^m ≤ (∑ i ∈ s, f(i))^m` for `m ≥ 1`. -/
lemma sum_pow_le_pow_sum_of_nonneg {ι : Type*} (s : Finset ι) (f : ι → ℝ)
    (hf : ∀ i ∈ s, 0 ≤ f i) :
    ∀ m : ℕ, 1 ≤ m → (∑ i ∈ s, (f i) ^ m) ≤ (∑ i ∈ s, f i) ^ m := by
  intro m hm
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hm
  induction k with
  | zero => simp
  | succ k ih =>
      have hk1 : 1 ≤ k + 1 := Nat.le_add_left 1 k
      have ih_k := ih hk1
      have hsum_nn : 0 ≤ ∑ j ∈ s, f j := Finset.sum_nonneg hf
      calc
        (∑ i ∈ s, (f i) ^ (k + 1 + 1))
            = ∑ i ∈ s, (f i) ^ (k + 1) * f i :=
                Finset.sum_congr rfl fun i _ => pow_succ (f i) (k + 1)
        _ ≤ ∑ i ∈ s, (f i) ^ (k + 1) * (∑ j ∈ s, f j) := by
                refine Finset.sum_le_sum fun i hi => ?_
                have hle : f i ≤ ∑ j ∈ s, f j := Finset.single_le_sum hf hi
                exact mul_le_mul_of_nonneg_left hle (pow_nonneg (hf i hi) (k + 1))
        _ = (∑ i ∈ s, (f i) ^ (k + 1)) * (∑ j ∈ s, f j) := (Finset.sum_mul _ _ _).symm
        _ ≤ (∑ j ∈ s, f j) ^ (k + 1) * (∑ j ∈ s, f j) :=
                mul_le_mul_of_nonneg_right ih_k hsum_nn
        _ = (∑ j ∈ s, f j) ^ (k + 1 + 1) := (pow_succ _ _).symm

/-! ## 2. Matrix–Vector Identities, Isometries, & Skew-Symmetric Generators -/

/-- Matrix–vector multiplication distributes over finite sums. -/
lemma mulVec_sum {m n ι : Type*} [Fintype n] [Fintype ι]
    (M : Matrix m n ℝ) (f : ι → (n → ℝ)) :
    M.mulVec (∑ s : ι, f s) = ∑ s : ι, M.mulVec (f s) := by
  ext i
  simp only [Matrix.mulVec, dotProduct, Finset.sum_apply, Finset.mul_sum]
  exact Finset.sum_comm

/-- For a symmetric matrix `Aᵀ = A`, `⟨u, A v⟩ = ⟨A u, v⟩`. -/
lemma dotProduct_mulVec_symm {d : ℕ}
    {A : Matrix (Fin d) (Fin d) ℝ} (hA : Aᵀ = A) (u v : Fin d → ℝ) :
    dotProduct u (A.mulVec v) = dotProduct (A.mulVec u) v := by
  rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, hA]

/-- Any skew-symmetric matrix `Ω` (`Ωᵀ = -Ω`) has identically zero quadratic form `⟨v, Ω v⟩ = 0`. -/
lemma skew_symmetric_quad_form_zero {d : ℕ}
    (Ω : Matrix (Fin d) (Fin d) ℝ) (hSkew : Ω.transpose = -Ω) (v : Fin d → ℝ) :
    dotProduct v (Ω.mulVec v) = 0 := by
  have h1 : dotProduct v (Ω.mulVec v) = dotProduct (Ω.transpose.mulVec v) v := by
    rw [Matrix.dotProduct_mulVec, Matrix.mulVec_transpose]
  rw [hSkew] at h1
  have h2 : dotProduct ((-Ω).mulVec v) v = -dotProduct v (Ω.mulVec v) := by
    rw [Matrix.neg_mulVec, neg_dotProduct, dotProduct_comm]
  linarith

/-- Isometry of Stiefel / orthogonal transformations: `Qᵀ * Q = 1 → normSq (Q x) = normSq x`. -/
theorem normSq_orthogonal_invariant {d : ℕ}
    (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1) (x : Fin d → ℝ) :
    normSq (Q.mulVec x) = normSq x := by
  rw [normSq_eq_dotProduct, normSq_eq_dotProduct,
      Matrix.dotProduct_mulVec, Matrix.vecMul_mulVec, hQ, Matrix.vecMul_one]

/-- Subgroup corollary for `Q ∈ Matrix.orthogonalGroup (Fin d) ℝ`. -/
theorem normSq_orthogonalGroup_invariant {d : ℕ}
    (Q : Matrix.orthogonalGroup (Fin d) ℝ) (x : Fin d → ℝ) :
    normSq (Q.val.mulVec x) = normSq x :=
  normSq_orthogonal_invariant Q.val Q.prop.1 x

/-! ## 3. Frobenius Geometry & Smooth `GL(n, ℝ)` Lie Paths -/

/-- Frobenius inner product `⟨A, B⟩_F = ∑ i, ∑ j, A i j * B i j` on finite matrices. -/
def frobInner {m n : Type*} [Fintype m] [Fintype n] (A B : Matrix m n ℝ) : ℝ :=
  ∑ i : m, ∑ j : n, A i j * B i j

/-- Squared Frobenius norm `‖M‖_F² = ∑ i, ∑ j, (M i j)²` on finite matrices. -/
def frobNormSq {m n : Type*} [Fintype m] [Fintype n] (M : Matrix m n ℝ) : ℝ :=
  ∑ i : m, ∑ j : n, (M i j) ^ 2

/-- `frobNormSq M` equals `frobInner M M`. -/
lemma frobNormSq_eq_frobInner_self {m n : Type*} [Fintype m] [Fintype n]
    (M : Matrix m n ℝ) :
    frobNormSq M = frobInner M M := by
  simp only [frobNormSq, frobInner, sq]

/-- Trace identity `‖M‖_F² = tr(Mᵀ M)`. -/
lemma frobNormSq_eq_trace_transpose_mul {m n : Type*} [Fintype m] [Fintype n]
    (M : Matrix m n ℝ) :
    frobNormSq M = Matrix.trace (Mᵀ * M) := by
  simp only [frobNormSq, Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply, sq]
  exact Finset.sum_comm

/-- Definiteness of the squared Frobenius norm: `‖M‖_F² = 0 ↔ M = 0`. -/
lemma frobNormSq_eq_zero_iff {m n : Type*} [Fintype m] [Fintype n]
    (M : Matrix m n ℝ) :
    frobNormSq M = 0 ↔ M = 0 := by
  constructor
  · intro h
    ext i j
    have hi : ∑ j' : n, (M i j') ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)).mp
        h i (Finset.mem_univ i)
    have hij : (M i j) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)).mp hi j (Finset.mem_univ j)
    exact sq_eq_zero_iff.mp hij
  · rintro rfl
    simp [frobNormSq]

/-- Smooth 1-parameter `GL(n, ℝ)` Lie subgroup `s ↦ exp(s S)` valued in matrix units. -/
def matExpUnit {n : ℕ} (S : Matrix (Fin n) (Fin n) ℝ) (s : ℝ) :
    (Matrix (Fin n) (Fin n) ℝ)ˣ :=
  open scoped Matrix.Norms.Operator in
  { val := NormedSpace.exp (s • S)
    inv := NormedSpace.exp (s • (-S))
    val_inv := by
      rw [← Matrix.exp_add_of_commute _ _ (by simp [Commute, SemiconjBy, smul_neg]),
          smul_neg, add_neg_cancel, NormedSpace.exp_zero]
    inv_val := by
      rw [← Matrix.exp_add_of_commute _ _ (by simp [Commute, SemiconjBy, smul_neg]),
          smul_neg, neg_add_cancel, NormedSpace.exp_zero] }

@[simp]
lemma matExpUnit_zero_val {n : ℕ} (S : Matrix (Fin n) (Fin n) ℝ) :
    (matExpUnit S 0).val = 1 := by
  simp [matExpUnit]

@[simp]
lemma matExpUnit_zero_inv {n : ℕ} (S : Matrix (Fin n) (Fin n) ℝ) :
    ((matExpUnit S 0)⁻¹).val = 1 := by
  change NormedSpace.exp ((0 : ℝ) • (-S)) = 1
  simp

set_option backward.isDefEq.respectTransparency false in
/-- Derivative of `s ↦ exp(s S)` at `s = 0` is the Lie algebra generator `S`. -/
theorem hasDerivAt_matExpUnit {n : ℕ} (S : Matrix (Fin n) (Fin n) ℝ) :
    HasDerivAt (fun s : ℝ => (matExpUnit S s).val) S 0 := by
  open scoped Matrix.Norms.Operator in
  simpa [matExpUnit] using hasDerivAt_exp_smul_const S (0 : ℝ)

set_option backward.isDefEq.respectTransparency false in
/-- Derivative of the inverse curve `s ↦ exp(-s S)` at `s = 0` is `-S`. -/
theorem hasDerivAt_matExpUnit_inv {n : ℕ} (S : Matrix (Fin n) (Fin n) ℝ) :
    HasDerivAt (fun s : ℝ => ((matExpUnit S s)⁻¹).val) (-S) 0 := by
  open scoped Matrix.Norms.Operator in
  change HasDerivAt (fun s : ℝ => NormedSpace.exp (s • (-S))) (-S) 0
  simpa using hasDerivAt_exp_smul_const (-S) (0 : ℝ)

set_option backward.isDefEq.respectTransparency false in
/-- Entrywise scalar derivative of `matExpUnit S` at `s = 0`. -/
lemma hasDerivAt_matExpUnit_apply {n : ℕ} (S : Matrix (Fin n) (Fin n) ℝ) (i j : Fin n) :
    HasDerivAt (fun s : ℝ => (matExpUnit S s).val i j) (S i j) 0 := by
  open scoped Matrix.Norms.Operator in
  have hR : HasDerivAt (fun s : ℝ => NormedSpace.exp (s • S)) S 0 :=
    by simpa using hasDerivAt_exp_smul_const S (0 : ℝ)
  let rowCLM : Matrix (Fin n) (Fin n) ℝ →L[ℝ] (Fin n → ℝ) := ContinuousLinearMap.proj i
  let colCLM : (Fin n → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj j
  have hrow : HasDerivAt (fun s : ℝ => NormedSpace.exp (s • S) i) (S i) 0 :=
    (rowCLM.hasFDerivAt).comp_hasDerivAt 0 hR
  exact (colCLM.hasFDerivAt).comp_hasDerivAt 0 hrow

/-- Entrywise scalar derivative of `(matExpUnit S ·)⁻¹` at `s = 0`. -/
lemma hasDerivAt_matExpUnit_inv_apply {n : ℕ} (S : Matrix (Fin n) (Fin n) ℝ) (i j : Fin n) :
    HasDerivAt (fun s : ℝ => ((matExpUnit S s)⁻¹).val i j) ((-S) i j) 0 :=
  hasDerivAt_matExpUnit_apply (-S) i j

/-! ## 4. Canonical `SO(2)` Rotations, Complex `ℂ ↪ ℝ^{2×2}`, & Quaternion `ℍ ↪ ℝ^{4×4}` -/

/-- Canonical 45-degree planar rotation matrix `Q_{π/4} ∈ O(2)` witnessing basis-symmetry breaking
whenever an operator only respects coordinate permutations (`B_d`) rather than `O(d)`. -/
def rot45 : Matrix (Fin 2) (Fin 2) ℝ :=
  !![1 / Real.sqrt 2, -(1 / Real.sqrt 2);
     1 / Real.sqrt 2,   1 / Real.sqrt 2]

lemma inv_sqrt_two_sq : (1 / Real.sqrt 2) * (1 / Real.sqrt 2) = (1 / 2 : ℝ) := by
  have hsq : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have hne : Real.sqrt 2 ≠ 0 := Real.sqrt_ne_zero'.mpr (by norm_num)
  field_simp [hne]
  linarith

lemma inv_sqrt_two_sq' : (Real.sqrt 2)⁻¹ * (Real.sqrt 2)⁻¹ = (1 / 2 : ℝ) := by
  simpa [one_div] using inv_sqrt_two_sq

/-- `rot45` satisfies `rot45ᵀ * rot45 = 1`. -/
theorem rot45_transpose_mul_self : rot45ᵀ * rot45 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [rot45, Matrix.mul_apply, Fin.sum_univ_two] <;>
    linarith [inv_sqrt_two_sq']

/-- `rot45` satisfies `rot45 * rot45ᵀ = 1`. -/
theorem rot45_mul_transpose_self : rot45 * rot45ᵀ = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [rot45, Matrix.mul_apply, Fin.sum_univ_two] <;>
    linarith [inv_sqrt_two_sq']

/-- `rot45` belongs to `Matrix.orthogonalGroup (Fin 2) ℝ`. -/
theorem rot45_mem_orthogonalGroup : rot45 ∈ Matrix.orthogonalGroup (Fin 2) ℝ :=
  ⟨rot45_transpose_mul_self, rot45_mul_transpose_self⟩

/-- Planar `2×2` trigonometric `SO(2)` rotation matrix `R(θ) = [[cos θ, -sin θ], [sin θ, cos θ]]`
used for `RoPE` phase connections and `SO(2)` gauge transport. -/
def ropeMat2 (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![Real.cos θ, -Real.sin θ; Real.sin θ, Real.cos θ]

/-- Alias for `ropeMat2` when interpreted as an inter-layer `SO(2)` gauge rotation (`Ch. 13`). -/
abbrev gaugeRot2D : ℝ → Matrix (Fin 2) (Fin 2) ℝ := ropeMat2

/-- Infinitesimal skew-symmetric generator `J = [[0, -1], [1, 0]] ∈ 𝔰𝔬(2)` of `ropeMat2`. -/
def rotGen2 : Matrix (Fin 2) (Fin 2) ℝ := !![0, -1; 1, 0]

/-- Vector-form planar `2×2` linear rotation `(x₀, x₁) ↦ (c x₀ - s x₁, s x₀ + c x₁)`. -/
def planarRot2D (c s : ℝ) (x : Fin 2 → ℝ) : Fin 2 → ℝ :=
  ![c * x 0 - s * x 1, s * x 0 + c * x 1]

/-- Exact composition rule of `2×2` rotary blocks:
`R(c₁, s₁) (R(c₂, s₂) x) = R(c₁ c₂ - s₁ s₂, s₁ c₂ + c₁ s₂) x`. -/
theorem planarRot2D_comp (c₁ s₁ c₂ s₂ : ℝ) (x : Fin 2 → ℝ) :
    planarRot2D c₁ s₁ (planarRot2D c₂ s₂ x) =
      planarRot2D (c₁ * c₂ - s₁ * s₂) (s₁ * c₂ + c₁ * s₂) x := by
  ext i
  fin_cases i <;> simp [planarRot2D] <;> ring

/-- Every pair of `2×2` rotary transitions commutes identically (`SO(2)` is Abelian). -/
theorem planarRot2D_comm (c₁ s₁ c₂ s₂ : ℝ) (x : Fin 2 → ℝ) :
    planarRot2D c₁ s₁ (planarRot2D c₂ s₂ x) =
      planarRot2D c₂ s₂ (planarRot2D c₁ s₁ x) := by
  rw [planarRot2D_comp, planarRot2D_comp]
  congr 1 <;> ring

/-- Direct sum of `m` independent `2×2` rotary blocks (`SO(2)^m` torus). -/
def blockDiagPlanarRot {m : ℕ} (c s : Fin m → ℝ)
    (X : Fin m → Fin 2 → ℝ) : Fin m → Fin 2 → ℝ :=
  fun b => planarRot2D (c b) (s b) (X b)

/-- Any `m`-block direct sum of `2×2` rotary transitions commutes identically. -/
theorem blockDiagPlanarRot_comm {m : ℕ} (c₁ s₁ c₂ s₂ : Fin m → ℝ)
    (X : Fin m → Fin 2 → ℝ) :
    blockDiagPlanarRot c₁ s₁ (blockDiagPlanarRot c₂ s₂ X) =
      blockDiagPlanarRot c₂ s₂ (blockDiagPlanarRot c₁ s₁ X) := by
  ext b i
  exact congr_fun (planarRot2D_comm (c₁ b) (s₁ b) (c₂ b) (s₂ b) (X b)) i

/-- Canonical `2×2` real matrix embedding of complex multiplication `a + i b ↦ [[a, -b], [b, a]]`
(`SO(2)`-equivariant Schur commutant block used in `ComplexBandLinear` and
`ConserverLinear(algebra="complex_band")`). -/
def complexMat2 (a b : ℝ) : Matrix (Fin 2) (Fin 2) ℝ := !![a, -b; b, a]

/-- Alias for `complexMat2` when viewed as a `Complex-MLA` projection block. -/
abbrev complexProj2 : ℝ → ℝ → Matrix (Fin 2) (Fin 2) ℝ := complexMat2

/-- Anti-complex (`SO(2)`-conjugating) `2×2` real matrix block `[[c, d], [d, -c]]`. -/
def antiComplexProj2 (c d : ℝ) : Matrix (Fin 2) (Fin 2) ℝ := !![c, d; d, -c]

/-- Hamilton quaternion product `a ⋆ b` on `Fin 4 → ℝ` (`Spin(4) ≅ SU(2)_L × SU(2)_R` fiber algebra). -/
def quatMul4 (a b : Fin 4 → ℝ) : Fin 4 → ℝ :=
  ![a 0 * b 0 - a 1 * b 1 - a 2 * b 2 - a 3 * b 3,
    a 0 * b 1 + a 1 * b 0 + a 2 * b 3 - a 3 * b 2,
    a 0 * b 2 - a 1 * b 3 + a 2 * b 0 + a 3 * b 1,
    a 0 * b 3 + a 1 * b 2 - a 2 * b 1 + a 3 * b 0]

/-- Canonical `4×4` real matrix embedding of left quaternion multiplication `x ↦ q ⋆ x`
(`ConserverLinear(algebra="quaternion")` & quaternionic polar retraction). -/
def quatRealBlock4 (a₀ a₁ a₂ a₃ : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  !![a₀, -a₁, -a₂, -a₃;
     a₁,  a₀, -a₃,  a₂;
     a₂,  a₃,  a₀, -a₁;
     a₃, -a₂,  a₁,  a₀]

/-! ## 5. Householder Reflections & Non-Abelian `S₃` Generators -/

/-- Generalized Householder state transition `H_{β, k}(x) = x - (β * ⟨k, x⟩) • k`
(`β ∈ (0, 1)` contracting contraction vs. `β = 2` involutive `O(d)` reflection). -/
def householderStep {d : ℕ} (β : ℝ) (k x : Fin d → ℝ) : Fin d → ℝ :=
  x - (β * dotProduct k x) • k

/-- Elementary `O(d)` unit-vector Householder reflection `H(v) x = x - 2 ⟨v, x⟩ v`. -/
def householderReflectVec {d : ℕ} (v x : Fin d → ℝ) : Fin d → ℝ :=
  x - (2 * dotProduct v x) • v

/-- Symmetric dot-product form `H(v) z = z - 2 ⟨z, v⟩ v` used in incremental double-reflection laws. -/
def householderReflect {d : ℕ} (v z : Fin d → ℝ) : Fin d → ℝ :=
  z - (2 * dotProduct z v) • v

/-- Non-commuting `3×3` transposition matrix swapping coordinates `0 ↔ 1` (`S₃` generator). -/
def swap01Mat3 : Matrix (Fin 3) (Fin 3) ℝ := !![0, 1, 0; 1, 0, 0; 0, 0, 1]

/-- Non-commuting `3×3` transposition matrix swapping coordinates `1 ↔ 2` (`S₃` generator). -/
def swap12Mat3 : Matrix (Fin 3) (Fin 3) ℝ := !![1, 0, 0; 0, 0, 1; 0, 1, 0]

end

end Conserver
