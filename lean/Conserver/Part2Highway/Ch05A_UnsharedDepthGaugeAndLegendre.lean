import Conserver.Part1Foundations.Ch04B_CovariantActionAndSymplecticGeometry

/-!
# Unshared Depth Gauge Absorption, Reversible Legendre Bijection, & Layer Pruning

**Monograph Alignment**: Chapter 5 (*Unshared Residual Stacks: Why Depth Momentum Washes Out and Precision Matters*,
`ch05_unshared_depth.tex`, §5.1–§5.2)
**Python Counterpart**: `conserver/ffn_moe_and_block.py` (`ConserverBlock`)

## Overview
Why do multi-stream depth-mixing skip connections often wash out on standard dense unshared
Transformers (`g = 1, χ = 0`)?
1. **Linear & Nonlinear Unshared Depth Gauge Absorption (`linearDepthGauge_absorption_theorem`,
   `nonlinear_wide_residual_absorbs_arbitrary_skip_coefficients`, `dense_ssm_depth_gauge_absorption`)**:
   Any invertible lower-triangular depth filter `C_{l,j}` or orthogonal-subspace weighted sum is
   absorbed into downstream unshared weights `W̃_l`.
2. **Untied Velocity Embedding Confound (`untied_velocity_embedding_doubles_initial_feature_span`)**:
   Shows how an untied initial velocity table spans a second independent token-embedding table.
3. **`O(1)`-Memory Algebraic Reversibility & Discrete Legendre Bijection (`discreteLegendre_multistep_equiv`)**:
   Maps `(q_{l-1}, q_l)` pairs linear-bijectively onto `(q_l, p_l = q_l - q_{l-1})` with clamped
   backward rounding sensitivity `1 / (1 - μ_max)`.
4. **Gauge-Folded Layer Pruning (`gauge_folded_layer_pruning_eliminates_linear_and_curl_drift`)**:
   Offline weight folding `W_fold = W_next (I + J_l)` eliminates linear scaling and curl drift when
   pruning unshared layers.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Unshared Linear & Nonlinear Depth Gauge Absorption (`g = 1`) -/

/-- Trajectory of an `L`-step affine residual network coupled across depth by lower-triangular filter `C`. -/
def coupledAffineTraj {d : ℕ}
    (C : ℕ → ℕ → ℝ) (W : ℕ → Matrix (Fin d) (Fin d) ℝ) (b : ℕ → (Fin d → ℝ))
    (x : Fin d → ℝ) : ℕ → (Fin d → ℝ)
  | 0 => x
  | l + 1 =>
      coupledAffineTraj C W b x l +
        ∑ j ∈ (Finset.range (l + 1)).attach,
          have _ : j.1 < l + 1 := Finset.mem_range.mp j.2
          C l j.1 • ((W j.1).mulVec (coupledAffineTraj C W b x j.1) + b j.1)
termination_by l => l

lemma coupledAffineTraj_succ {d : ℕ}
    (C : ℕ → ℕ → ℝ) (W : ℕ → Matrix (Fin d) (Fin d) ℝ) (b : ℕ → (Fin d → ℝ))
    (x : Fin d → ℝ) (l : ℕ) :
    coupledAffineTraj C W b x (l + 1) =
      coupledAffineTraj C W b x l +
        ∑ j ∈ Finset.range (l + 1),
          C l j • ((W j).mulVec (coupledAffineTraj C W b x j) + b j) := by
  rw [coupledAffineTraj]
  exact congr_arg _ (Finset.sum_attach (Finset.range (l + 1))
    (fun j => C l j • ((W j).mulVec (coupledAffineTraj C W b x j) + b j)))

@[simp]
lemma coupledAffineTraj_zero {d : ℕ}
    (C : ℕ → ℕ → ℝ) (W : ℕ → Matrix (Fin d) (Fin d) ℝ) (b : ℕ → (Fin d → ℝ))
    (x : Fin d → ℝ) :
    coupledAffineTraj C W b x 0 = x := by
  rw [coupledAffineTraj]

/-- Trajectory of a standard single-stream (`C = I`) unshared-weight affine residual network. -/
def singleStreamAffineTraj {d : ℕ}
    (W_tilde : ℕ → Matrix (Fin d) (Fin d) ℝ) (b_tilde : ℕ → (Fin d → ℝ))
    (x : Fin d → ℝ) : ℕ → (Fin d → ℝ)
  | 0 => x
  | l + 1 =>
      singleStreamAffineTraj W_tilde b_tilde x l +
        ((W_tilde l).mulVec (singleStreamAffineTraj W_tilde b_tilde x l) + b_tilde l)

/-- Exact prefix Jacobian `M_l = ∂q_l/∂x` of `coupledAffineTraj`. -/
def coupledPrefixJac {d : ℕ}
    (C : ℕ → ℕ → ℝ) (W : ℕ → Matrix (Fin d) (Fin d) ℝ) : ℕ → Matrix (Fin d) (Fin d) ℝ
  | 0 => 1
  | l + 1 =>
      coupledPrefixJac C W l +
        ∑ j ∈ (Finset.range (l + 1)).attach,
          have _ : j.1 < l + 1 := Finset.mem_range.mp j.2
          C l j.1 • (W j.1 * coupledPrefixJac C W j.1)
termination_by l => l

lemma coupledPrefixJac_succ {d : ℕ}
    (C : ℕ → ℕ → ℝ) (W : ℕ → Matrix (Fin d) (Fin d) ℝ) (l : ℕ) :
    coupledPrefixJac C W (l + 1) =
      coupledPrefixJac C W l +
        ∑ j ∈ Finset.range (l + 1), C l j • (W j * coupledPrefixJac C W j) := by
  rw [coupledPrefixJac]
  exact congr_arg _ (Finset.sum_attach (Finset.range (l + 1))
    (fun j => C l j • (W j * coupledPrefixJac C W j)))

@[simp]
lemma coupledPrefixJac_zero {d : ℕ}
    (C : ℕ → ℕ → ℝ) (W : ℕ → Matrix (Fin d) (Fin d) ℝ) :
    coupledPrefixJac C W 0 = 1 := by
  rw [coupledPrefixJac]

/-- Exact prefix affine offset `c_l = q_l(0)` of `coupledAffineTraj`. -/
def coupledPrefixBias {d : ℕ}
    (C : ℕ → ℕ → ℝ) (W : ℕ → Matrix (Fin d) (Fin d) ℝ) (b : ℕ → (Fin d → ℝ)) :
    ℕ → (Fin d → ℝ)
  | 0 => 0
  | l + 1 =>
      coupledPrefixBias C W b l +
        ∑ j ∈ (Finset.range (l + 1)).attach,
          have _ : j.1 < l + 1 := Finset.mem_range.mp j.2
          C l j.1 • ((W j.1).mulVec (coupledPrefixBias C W b j.1) + b j.1)
termination_by l => l

lemma coupledPrefixBias_succ {d : ℕ}
    (C : ℕ → ℕ → ℝ) (W : ℕ → Matrix (Fin d) (Fin d) ℝ) (b : ℕ → (Fin d → ℝ)) (l : ℕ) :
    coupledPrefixBias C W b (l + 1) =
      coupledPrefixBias C W b l +
        ∑ j ∈ Finset.range (l + 1),
          C l j • ((W j).mulVec (coupledPrefixBias C W b j) + b j) := by
  rw [coupledPrefixBias]
  exact congr_arg _ (Finset.sum_attach (Finset.range (l + 1))
    (fun j => C l j • ((W j).mulVec (coupledPrefixBias C W b j) + b j)))

@[simp]
lemma coupledPrefixBias_zero {d : ℕ}
    (C : ℕ → ℕ → ℝ) (W : ℕ → Matrix (Fin d) (Fin d) ℝ) (b : ℕ → (Fin d → ℝ)) :
    coupledPrefixBias C W b 0 = 0 := by
  rw [coupledPrefixBias]

/-- Exact affine representation `coupledAffineTraj C W b x l = M_l x + c_l`. -/
theorem coupledAffineTraj_eq_jac_add_bias {d : ℕ}
    (C : ℕ → ℕ → ℝ) (W : ℕ → Matrix (Fin d) (Fin d) ℝ) (b : ℕ → (Fin d → ℝ))
    (x : Fin d → ℝ) (l : ℕ) :
    coupledAffineTraj C W b x l =
      (coupledPrefixJac C W l).mulVec x + coupledPrefixBias C W b l := by
  induction l using Nat.strong_induction_on with
  | ind n ih =>
      rcases n with _ | k
      · simp
      · rw [coupledAffineTraj_succ, coupledPrefixJac_succ, coupledPrefixBias_succ,
            ih k (Nat.lt_succ_self k), Matrix.add_mulVec, Matrix.sum_mulVec]
        have hsum :
            (∑ j ∈ Finset.range (k + 1),
              C k j • ((W j).mulVec (coupledAffineTraj C W b x j) + b j)) =
            (∑ j ∈ Finset.range (k + 1), (C k j • (W j * coupledPrefixJac C W j)).mulVec x) +
              ∑ j ∈ Finset.range (k + 1),
                C k j • ((W j).mulVec (coupledPrefixBias C W b j) + b j) := by
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun j hj => ?_
          rw [ih j (Finset.mem_range.mp hj), Matrix.mulVec_add,
              Matrix.smul_mulVec, Matrix.mulVec_mulVec]
          ext i; simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
        rw [hsum]; ext i; simp only [Pi.add_apply]; ring

/-- Explicit gauge-absorbed single-stream layer weights `W̃_l = (∑_{j≤l} C_{l,j} W_j M_j) M_l⁻¹`. -/
def gaugeAbsorbedWeight {d : ℕ}
    (C : ℕ → ℕ → ℝ) (W : ℕ → Matrix (Fin d) (Fin d) ℝ)
    (M_inv : ℕ → Matrix (Fin d) (Fin d) ℝ) (l : ℕ) : Matrix (Fin d) (Fin d) ℝ :=
  (∑ j ∈ Finset.range (l + 1), C l j • (W j * coupledPrefixJac C W j)) * M_inv l

/-- Explicit gauge-absorbed single-stream layer biases `b̃_l`. -/
def gaugeAbsorbedBias {d : ℕ}
    (C : ℕ → ℕ → ℝ) (W : ℕ → Matrix (Fin d) (Fin d) ℝ) (b : ℕ → (Fin d → ℝ))
    (M_inv : ℕ → Matrix (Fin d) (Fin d) ℝ) (l : ℕ) : Fin d → ℝ :=
  (∑ j ∈ Finset.range (l + 1),
    C l j • ((W j).mulVec (coupledPrefixBias C W b j) + b j)) -
    (gaugeAbsorbedWeight C W M_inv l).mulVec (coupledPrefixBias C W b l)

/-- **Linear Depth Gauge Absorption Theorem (Unshared Weights `g = 1`)**:
Whenever prefix transition matrices `M_l` admit left inverses `M_inv l * M_l = 1`, the single-stream
network `(W̃, b̃)` reproduces `coupledAffineTraj` identically at every layer `l ≤ L`. -/
theorem linearDepthGauge_absorption_theorem {d : ℕ}
    (C : ℕ → ℕ → ℝ) (W : ℕ → Matrix (Fin d) (Fin d) ℝ) (b : ℕ → (Fin d → ℝ))
    (M_inv : ℕ → Matrix (Fin d) (Fin d) ℝ)
    {L : ℕ} (hinv : ∀ l < L, M_inv l * coupledPrefixJac C W l = 1)
    (x : Fin d → ℝ) :
    ∀ l ≤ L,
      singleStreamAffineTraj (gaugeAbsorbedWeight C W M_inv) (gaugeAbsorbedBias C W b M_inv) x l =
        coupledAffineTraj C W b x l := by
  intro l hl
  induction l with
  | zero => simp [singleStreamAffineTraj]
  | succ k ih =>
      have hkL : k < L := Nat.lt_of_succ_le hl
      have ih_k := ih (Nat.le_of_lt hkL)
      simp only [singleStreamAffineTraj]
      rw [ih_k, coupledAffineTraj_eq_jac_add_bias C W b x k]
      unfold gaugeAbsorbedBias
      have hmul :
          (gaugeAbsorbedWeight C W M_inv k).mulVec
              ((coupledPrefixJac C W k).mulVec x + coupledPrefixBias C W b k) +
            ((∑ j ∈ Finset.range (k + 1),
                C k j • ((W j).mulVec (coupledPrefixBias C W b j) + b j)) -
              (gaugeAbsorbedWeight C W M_inv k).mulVec (coupledPrefixBias C W b k)) =
          (gaugeAbsorbedWeight C W M_inv k).mulVec ((coupledPrefixJac C W k).mulVec x) +
            ∑ j ∈ Finset.range (k + 1),
              C k j • ((W j).mulVec (coupledPrefixBias C W b j) + b j) := by
        rw [Matrix.mulVec_add]; ext i; simp only [Pi.add_apply, Pi.sub_apply]; ring
      rw [hmul]
      have hjac :
          (gaugeAbsorbedWeight C W M_inv k).mulVec ((coupledPrefixJac C W k).mulVec x) =
            (∑ j ∈ Finset.range (k + 1), C k j • (W j * coupledPrefixJac C W j)).mulVec x := by
        unfold gaugeAbsorbedWeight
        rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, hinv k hkL, Matrix.mul_one]
      rw [hjac, coupledAffineTraj_eq_jac_add_bias C W b x (k + 1),
          coupledPrefixJac_succ, coupledPrefixBias_succ, Matrix.add_mulVec]
      ext i; simp only [Pi.add_apply]; ring

/-- Rank-`L` linear projector `G = ∑_k (c_k / normSq u_k) u_k u_kᵀ` acting on `z ∈ ℝ^d`. -/
def subspaceWeightedReadout {L d : ℕ}
    (c : Fin L → ℝ) (u : Fin L → Fin d → ℝ) (z : Fin d → ℝ) : Fin d → ℝ :=
  ∑ k : Fin L, ((c k / normSq (u k)) * dotProduct (u k) z) • u k

/-- **Nonlinear Wide-Stream Depth Absorption Theorem (`L ≤ d`)**:
Pairwise orthogonal nonzero nonlinear sublayer writes `u_j` allow a single linear readout from the
unweighted residual sum `∑ j, u_j` to reconstruct any weighted skip combination `∑ k, c_k • u_k`. -/
theorem nonlinear_wide_residual_absorbs_arbitrary_skip_coefficients {L d : ℕ}
    (c : Fin L → ℝ) (u : Fin L → Fin d → ℝ)
    (hne : ∀ j : Fin L, u j ≠ 0)
    (horth : ∀ j k : Fin L, j ≠ k → dotProduct (u j) (u k) = 0) :
    subspaceWeightedReadout c u (∑ j : Fin L, u j) = ∑ k : Fin L, (c k) • u k := by
  unfold subspaceWeightedReadout
  refine Finset.sum_congr rfl fun k _ => ?_
  have hdot : dotProduct (u k) (∑ j : Fin L, u j) = normSq (u k) := by
    rw [dotProduct_sum, Finset.sum_eq_single k]
    · exact (normSq_eq_dotProduct (u k)).symm
    · intro j _ hjk; exact horth k j (Ne.symm hjk)
    · intro hk_mem; exact False.elim (hk_mem (Finset.mem_univ k))
  have hns_ne : normSq (u k) ≠ 0 := (normSq_eq_zero_iff (u k)).not.mpr (hne k)
  rw [hdot, div_mul_cancel₀ (c k) hns_ne]

/-- **Dense Unshared SSM/Attention Depth Gauge Absorption (`g = 1, χ = 0`)**:
`(W_in * A_inv) *ᵥ (A *ᵥ h) = W_in *ᵥ h` whenever `A_inv * A = 1`. -/
theorem dense_ssm_depth_gauge_absorption {d m : ℕ}
    (W_in : Matrix (Fin m) (Fin d) ℝ)
    (A A_inv : Matrix (Fin d) (Fin d) ℝ)
    (hInv : A_inv * A = 1)
    (h : Fin d → ℝ) :
    (W_in * A_inv).mulVec (A.mulVec h) = W_in.mulVec h := by
  rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, hInv, Matrix.mul_one]

/-- **Untied Velocity Embedding Capacity Confound**:
`vel_init = "embed"` (`V₀ = E_v`) spans two independent token tables `(E_x, E_v)` from `E_x + μ • E_v`. -/
theorem untied_velocity_embedding_doubles_initial_feature_span {d : ℕ}
    (E_x E_v : Fin d → ℝ) (μ₁ μ₂ : ℝ) (hμ : μ₁ ≠ μ₂) :
    (∀ μ : ℝ, E_x + μ • (0 : Fin d → ℝ) = E_x) ∧
    let r₁ := E_x + μ₁ • E_v
    let r₂ := E_x + μ₂ • E_v
    ((μ₁ - μ₂)⁻¹ • (r₁ - r₂) = E_v) ∧
    (r₁ - (μ₁ * (μ₁ - μ₂)⁻¹) • (r₁ - r₂) = E_x) := by
  have hne : μ₁ - μ₂ ≠ 0 := sub_ne_zero.mpr hμ
  refine ⟨fun _ => by simp, ?_, ?_⟩
  · ext i; simp only [Pi.smul_apply, Pi.sub_apply, Pi.add_apply, smul_eq_mul]; field_simp [hne]; ring
  · ext i; simp only [Pi.smul_apply, Pi.sub_apply, Pi.add_apply, smul_eq_mul]; field_simp [hne]; ring

/-- **Pre-Norm Branch Projection vs. Post-Norm Highway Collapse**:
Under `rmsSphereProject` (`0 < normSq z → normSq (rmsSphereProject z) = d`), Pre-Norm highway
updates `(h + rmsSphereProject u) - h = rmsSphereProject u` preserve exact bounded branch increments
of norm `d` while letting carrier scale `c • h` (`1 < c`) grow strictly (`normSq h < normSq (c • h)`),
whereas Post-Norm `rmsSphereProject (c • z)` collapses all positive radial scales `c > 0` onto the
same vector `rmsSphereProject z` of constant squared norm `d`. -/
theorem branch_vs_highway_postnorm_dichotomy {d : ℕ}
    (h u z : Fin d → ℝ) (c : ℝ)
    (hh : 0 < normSq h) (hu : 0 < normSq u) (hz : 0 < normSq z) (hc : 1 < c) :
    ((h + rmsSphereProject u) - h = rmsSphereProject u ∧
      normSq (rmsSphereProject u) = (d : ℝ) ∧
      normSq h < normSq (c • h)) ∧
    (rmsSphereProject (c • z) = rmsSphereProject z ∧
      normSq (rmsSphereProject z) = (d : ℝ)) := by
  have hc_pos : 0 < c := lt_trans zero_lt_one hc
  have hsc : ∀ (s : ℝ) (v : Fin d → ℝ), normSq (s • v) = s ^ 2 * normSq v := by
    intro s v; unfold normSq; rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring
  have hproj_norm : ∀ v : Fin d → ℝ, 0 < normSq v → normSq (rmsSphereProject v) = (d : ℝ) := by
    intro v hv
    unfold rmsSphereProject
    rw [hsc, Real.sq_sqrt (div_nonneg (Nat.cast_nonneg d) (le_of_lt hv)),
        div_mul_cancel₀ _ (ne_of_gt hv)]
  have hproj_scale : rmsSphereProject (c • z) = rmsSphereProject z := by
    unfold rmsSphereProject
    rw [hsc, smul_smul]
    congr 1
    have hrew : (d : ℝ) / (c ^ 2 * normSq z) = ((d : ℝ) / normSq z) / (c ^ 2) :=
      div_mul_eq_div_div_swap (d : ℝ) (c ^ 2) (normSq z)
    rw [hrew, Real.sqrt_div (div_nonneg (Nat.cast_nonneg d) (le_of_lt hz)),
        Real.sqrt_sq (le_of_lt hc_pos), div_mul_cancel₀ _ (ne_of_gt hc_pos)]
  refine ⟨⟨add_sub_cancel_left h _, hproj_norm u hu, ?_⟩, ⟨hproj_scale, hproj_norm z hz⟩⟩
  rw [hsc]
  have hc2 : 1 < c ^ 2 := by nlinarith
  nlinarith

/-! ## 2. `O(1)`-Memory Algebraic Reversibility & Discrete Legendre Bijection -/

/-- Forward interior momentum block `(q, p) ↦ (q + (μ • p + F q), μ • p + F q)`. -/
def forwardReversibleMomentum {d : ℕ}
    (μ : ℝ) (F : (Fin d → ℝ) → (Fin d → ℝ)) (qp : (Fin d → ℝ) × (Fin d → ℝ)) :
    (Fin d → ℝ) × (Fin d → ℝ) :=
  let pNext := μ • qp.2 + F qp.1
  (qp.1 + pNext, pNext)

/-- Exact 1-step algebraic inverse reconstructing `(q, p)` from `(qNext, pNext)` without storing `q`. -/
def inverseReversibleMomentum {d : ℕ}
    (μ : ℝ) (F : (Fin d → ℝ) → (Fin d → ℝ)) (qpNext : (Fin d → ℝ) × (Fin d → ℝ)) :
    (Fin d → ℝ) × (Fin d → ℝ) :=
  let q := qpNext.1 - qpNext.2
  let p := μ⁻¹ • (qpNext.2 - F q)
  (q, p)

/-- Exact left inverse (`μ ≠ 0`) for any nonlinear sublayer `F`. -/
theorem reversibleMomentum_left_inverse {d : ℕ}
    {μ : ℝ} (hμ : μ ≠ 0) (F : (Fin d → ℝ) → (Fin d → ℝ))
    (qp : (Fin d → ℝ) × (Fin d → ℝ)) :
    inverseReversibleMomentum μ F (forwardReversibleMomentum μ F qp) = qp := by
  rcases qp with ⟨q, p⟩
  dsimp only [forwardReversibleMomentum, inverseReversibleMomentum]
  rw [add_sub_cancel_right, add_sub_cancel_right, inv_smul_smul₀ hμ]

/-- Exact right inverse (`μ ≠ 0`) on phase space `ℝ^d × ℝ^d`. -/
theorem reversibleMomentum_right_inverse {d : ℕ}
    {μ : ℝ} (hμ : μ ≠ 0) (F : (Fin d → ℝ) → (Fin d → ℝ))
    (qpNext : (Fin d → ℝ) × (Fin d → ℝ)) :
    forwardReversibleMomentum μ F (inverseReversibleMomentum μ F qpNext) = qpNext := by
  rcases qpNext with ⟨qNext, pNext⟩
  dsimp only [forwardReversibleMomentum, inverseReversibleMomentum]
  rw [smul_inv_smul₀ hμ, sub_add_cancel, sub_add_cancel]

/-- Clamped reversible backward rounding error bound `|u_pert - u_exact| ≤ |ε| / (1 - μ_max)`. -/
theorem reversible_backward_clamped_error_bound
    (dq p ε μ μ_max : ℝ)
    (hμ_le : μ ≤ μ_max) (hmax1 : μ_max < 1) :
    let u_exact := (dq - μ * p) / (1 - μ)
    let u_pert := ((dq + ε) - μ * p) / (1 - μ)
    |u_pert - u_exact| ≤ |ε| / (1 - μ_max) := by
  intro u_exact u_pert
  have h1m_pos : 0 < 1 - μ := by linarith
  have h1max_pos : 0 < 1 - μ_max := by linarith
  have hdiff : u_pert - u_exact = ε / (1 - μ) := by
    simp only [u_pert, u_exact]; field_simp [ne_of_gt h1m_pos]; ring
  rw [hdiff, abs_div, abs_of_pos h1m_pos]
  exact div_le_div_of_nonneg_left (abs_nonneg ε) h1max_pos (by linarith)

/-- Backward momentum cotangent accumulation across `m` downstream layers at initialization. -/
def adjointMomentumCotangent {d : ℕ} (μ : ℝ) (gq : Fin d → ℝ) : ℕ → (Fin d → ℝ)
  | 0 => 0
  | k + 1 => μ • (gq + adjointMomentumCotangent μ gq k)

/-- Impulse-normalized forward gain `(1 - μ) * α` cancels backward `(1 - μ)⁻¹` cotangent accumulation. -/
theorem adjointMomentum_normalized_grad_scale {d : ℕ}
    (μ α : ℝ) (gq : Fin d → ℝ) (m : ℕ) :
    ((1 - μ) * α) • (gq + adjointMomentumCotangent μ gq m) =
      ((1 - μ ^ (m + 1)) * α) • gq := by
  have hgeom_id : ∀ n : ℕ, (1 - μ) * (∑ k ∈ Finset.range n, μ ^ k) = 1 - μ ^ n := by
    intro n; induction n with
    | zero => simp
    | succ r ihr => rw [Finset.sum_range_succ, mul_add, ihr, pow_succ]; ring
  have hsum : ∀ n : ℕ,
      gq + adjointMomentumCotangent μ gq n =
        (∑ k ∈ Finset.range (n + 1), μ ^ k) • gq := by
    intro n; induction n with
    | zero => simp [adjointMomentumCotangent]
    | succ k ih =>
        simp only [adjointMomentumCotangent]
        rw [ih, Finset.sum_range_succ' _ (k + 1)]
        have hmul_s : (∑ x ∈ Finset.range (k + 1), μ ^ (x + 1)) =
            μ * ∑ x ∈ Finset.range (k + 1), μ ^ x := by
          rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun x _ => by rw [pow_succ]; ring
        rw [hmul_s, pow_zero]
        ext j; simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
  rw [hsum m, smul_smul]
  congr 1
  calc
    (1 - μ) * α * ∑ k ∈ Finset.range (m + 1), μ ^ k
        = ((1 - μ) * ∑ k ∈ Finset.range (m + 1), μ ^ k) * α := by ring
    _ = (1 - μ ^ (m + 1)) * α := by rw [hgeom_id (m + 1)]

/-- Algebraic `(1 - μ)` cancellation reconstructing `μ (p - uSc)` from `(qPrev, q, qNext)`. -/
theorem reversible_backward_logit_grad_cancellation {d : ℕ}
    (μ : ℝ) (qPrev q uSc : Fin d → ℝ) :
    let p := q - qPrev
    let pNext := μ • p + (1 - μ) • uSc
    let qNext := q + pNext
    (μ * (1 - μ)) • (p - uSc) = μ • ((2 : ℝ) • q - qPrev - qNext) := by
  ext j; simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring

/-- Boundary `l = 1` (`p₁ = 0`) case of backward `(1 - μ)` cancellation. -/
theorem reversible_backward_first_interior_grad_cancellation {d : ℕ}
    (μ : ℝ) (q uSc : Fin d → ℝ) :
    let pNext := (1 - μ) • uSc
    let qNext := q + pNext
    (μ * (1 - μ)) • (0 - uSc) = μ • (q - qNext) := by
  ext j; simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, Pi.zero_apply, smul_eq_mul]; ring

/-- Exact `ℝ`-linear bijection `Λ(q_prev, q) = (q, q - q_prev)` between Lagrangian pairs and phase space. -/
def discreteLegendreLinearEquiv (d : ℕ) :
    ((Fin d → ℝ) × (Fin d → ℝ)) ≃ₗ[ℝ] ((Fin d → ℝ) × (Fin d → ℝ)) where
  toFun qp := (qp.2, qp.2 - qp.1)
  map_add' a b := by (ext i <;> simp); ring
  map_smul' c a := by (ext i <;> simp [Pi.smul_apply, smul_eq_mul]); ring
  invFun hn := (hn.1 - hn.2, hn.1)
  left_inv a := by rcases a with ⟨qPrev, q⟩; ext i <;> simp
  right_inv b := by rcases b with ⟨q, p⟩; ext i <;> simp

/-- Multi-step Hamiltonian recurrence `(q_{l+1}, p_{l+1}) = (q_l + G_l(q_l, p_l), G_l(q_l, p_l))`. -/
def hamiltonianMultiStep {d : ℕ}
    (G : ℕ → (Fin d → ℝ) → (Fin d → ℝ) → (Fin d → ℝ))
    (q0 p0 : Fin d → ℝ) : ℕ → (Fin d → ℝ) × (Fin d → ℝ)
  | 0 => (q0, p0)
  | l + 1 =>
      let s := hamiltonianMultiStep G q0 p0 l
      let pNext := G l s.1 s.2
      (s.1 + pNext, pNext)

/-- Multi-step zero-extra-HBM Lagrangian pair recurrence storing only `(q_{l-1}, q_l)`. -/
def lagrangianPairMultiStep {d : ℕ}
    (G : ℕ → (Fin d → ℝ) → (Fin d → ℝ) → (Fin d → ℝ))
    (qPrev0 q0 : Fin d → ℝ) : ℕ → (Fin d → ℝ) × (Fin d → ℝ)
  | 0 => (qPrev0, q0)
  | l + 1 =>
      let pair := lagrangianPairMultiStep G qPrev0 q0 l
      let hp := discreteLegendreLinearEquiv d pair
      let pNext := G l hp.1 hp.2
      (pair.2, pair.2 + pNext)

/-- Exact trajectory equivalence between `lagrangianPairMultiStep` and `hamiltonianMultiStep`. -/
theorem discreteLegendre_multistep_equiv {d : ℕ}
    (G : ℕ → (Fin d → ℝ) → (Fin d → ℝ) → (Fin d → ℝ))
    (qPrev0 q0 : Fin d → ℝ) (l : ℕ) :
    discreteLegendreLinearEquiv d (lagrangianPairMultiStep G qPrev0 q0 l) =
      hamiltonianMultiStep G q0 (q0 - qPrev0) l := by
  induction l with
  | zero => rfl
  | succ k ih =>
      simp only [lagrangianPairMultiStep, hamiltonianMultiStep]
      rw [ih]
      set s := hamiltonianMultiStep G q0 (q0 - qPrev0) k
      have hfst : (lagrangianPairMultiStep G qPrev0 q0 k).2 = s.1 := by
        simpa [discreteLegendreLinearEquiv] using congr_arg Prod.fst ih
      rw [hfst]
      ext i
      · rfl
      · simp [discreteLegendreLinearEquiv]

/-- Cotangent pullback identity `⟨gq, δq⟩ + ⟨gp, δq - δq_prev⟩ = ⟨-gp, δq_prev⟩ + ⟨gq + gp, δq⟩`. -/
theorem discreteLegendre_adjoint_equivalence {d : ℕ}
    (gq gp δqPrev δq : Fin d → ℝ) :
    dotProduct gq δq + dotProduct gp (δq - δqPrev) =
      dotProduct (-gp) δqPrev + dotProduct (gq + gp) δq := by
  simp only [dotProduct, Pi.sub_apply, Pi.neg_apply, Pi.add_apply, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => by ring

/-! ## 3. Structured Layer Pruning: Zero-FLOP Gauge-Folded Weight Absorption -/

/-- Offline weight folding `W_fold = W_next * (1 + J_l)` eliminates linear scaling and curl drift
when pruning an unshared layer (`ShortGPT`). -/
theorem gauge_folded_layer_pruning_eliminates_linear_and_curl_drift {m d : ℕ}
    (W_next : Matrix (Fin m) (Fin d) ℝ) (J_l : Matrix (Fin d) (Fin d) ℝ)
    (x_l ξ : Fin d → ℝ)
    (huncorr : dotProduct ((W_next * J_l).mulVec x_l) (W_next.mulVec ξ) = 0)
    (hdrift_ne : (W_next * J_l).mulVec x_l ≠ 0) :
    let x_next := ((1 : Matrix (Fin d) (Fin d) ℝ) + J_l).mulVec x_l + ξ
    let W_fold := W_next * ((1 : Matrix (Fin d) (Fin d) ℝ) + J_l)
    let err_naive := W_next.mulVec x_next - W_next.mulVec x_l
    let err_fold := W_next.mulVec x_next - W_fold.mulVec x_l
    err_fold = W_next.mulVec ξ ∧
    normSq err_naive = normSq ((W_next * J_l).mulVec x_l) + normSq err_fold ∧
    normSq err_fold < normSq err_naive := by
  intro x_next W_fold err_naive err_fold
  have hfold_eq : err_fold = W_next.mulVec ξ := by
    dsimp only [err_fold, x_next, W_fold]
    rw [Matrix.mulVec_add, Matrix.mulVec_mulVec]; ext i; simp
  have hnaive_eq : err_naive = (W_next * J_l).mulVec x_l + W_next.mulVec ξ := by
    dsimp only [err_naive, x_next]
    rw [Matrix.mulVec_add, Matrix.add_mulVec, Matrix.one_mulVec, Matrix.mulVec_add,
      ← Matrix.mulVec_mulVec]
    ext i; simp only [Pi.add_apply, Pi.sub_apply]; ring
  have hpyth : normSq err_naive = normSq ((W_next * J_l).mulVec x_l) + normSq err_fold := by
    rw [hnaive_eq, hfold_eq]
    simpa [one_pow, one_mul, one_smul] using
      normSq_smul_add_orth ((W_next * J_l).mulVec x_l) (W_next.mulVec ξ) 1 1 huncorr
  have hdr_pos : 0 < normSq ((W_next * J_l).mulVec x_l) :=
    lt_of_le_of_ne (normSq_nonneg _) (Ne.symm ((normSq_eq_zero_iff _).not.mpr hdrift_ne))
  exact ⟨hfold_eq, hpyth, by linarith [hpyth, hdr_pos]⟩

end

end Conserver
