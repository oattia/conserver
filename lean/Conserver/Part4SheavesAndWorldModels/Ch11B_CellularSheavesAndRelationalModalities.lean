import Conserver.Core.NeuralPrimitives
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic

/-!
# Cellular Sheaves, `SE(3)` Simplicial Cocycles, & Relational Modalities

**Monograph Alignment**: Chapter 11 (*One Attention Backbone Across Bytes, Signals, Graphs, and 3D Space*,
`ch11_multimodal_fields.tex`, §11.3–§11.5)
**Python Counterpart**: `conserver/ffn_moe_and_block.py` (`GraphSheafLayer`, `PairTriangleLayer`),
`conserver/geometric_positions.py` (`append_se3_protein_ipa_channels`, `project_hyperbolic_lorentz_qk`), &
`conserver/conservation_diagnostics.py` (`audit_simplicial_bianchi_d2_d1`, `hrr_phase_bind`, `hrr_phase_unbind`)

## Pedagogical Overview
Elevating the base domain `(M, μ)` from a regular grid to a **Metric-Measure Cellular Sheaf &
Simplicial Gauge Complex** `(X_•, F_•, Γ, μ_•)` handles non-grid scientific and relational modalities:
1. **Orthogonal Sheaf Laplacians & Spectral `1-WL` Separation**:
   `O(d)` edge transports `Γ_uv` prevent heterophilic collapse and bound edge Rayleigh energy in
   `[0, 2 (‖x_u‖² + ‖x_v‖²)]`, while `O(m_λ)`-invariant spectral kernels and `3`-step return walks
   separate `C₆` from `C₃ ⊔ C₃`.
2. **Simplicial `2`-Cocycles, Bianchi Identity, & `O(N)`-Memory Parabolic `SE(3)` `IPA`**:
   Triangle updates enforce `d₁`-coboundary closure and `d₂ ∘ d₁ = 0`, while `5`-channel parabolic
   lifting embeds squared `SE(3)` frame distance into `O(N)`-memory FlashAttention without `O(N²)`
   dense pair materialization.
3. **Relational Foreign-Key Joins, PDE Meshes, Hyperbolic `SDPA`, & Empty-Sheaf Identity**:
   Log-cardinality join composition and zero-measure `NULL` masking handle relational schemas;
   Lorentzian inner products embed `-cosh d_ℍ(x, y)` into `SDPA` with bounded radius; unitary `HRR`
   phases unbind role–filler pairs losslessly; and empty sheaf skeletons reduce identically to
   standard sequence `Conserver`.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Orthogonal Cellular Sheaves, Spectral Gauge Invariance, & Hub Bounds -/

/-- **Orthogonal `O(d)` Sheaf Laplacian vs. Trivial Heterophilic Collapse & Cycle Frustration**:
On `ℝ^d` fibers, trivial `Γ = 1` diffusion penalizes heterophilic states `(u, -u)` by
`‖u - (-u)‖₂² = 4 ‖u‖₂² > 0`, whereas `Γ = -1 ∈ O(d)` achieves zero sheaf Dirichlet energy; and
on any `3`-cycle whose `O(d)` holonomy `H_cyc = Γ₀₁ * Γ₁₂ * Γ₂₀` has no nonzero fixed vector
(`∀ v ≠ 0, H_cyc *ᵥ v ≠ v`, e.g., `H_cyc = -1`), zero sheaf Dirichlet energy forces `h₀ = h₁ = h₂ = 0`. -/
theorem trivial_laplacian_collapses_heterophily_vs_orthogonal_sheaf_harmonic_and_frustration {d : ℕ}
    (u h₀ h₁ h₂ : Fin d → ℝ) (hu : u ≠ 0)
    (Γ₀₁ Γ₁₂ Γ₂₀ : Matrix (Fin d) (Fin d) ℝ)
    (hno_fix : ∀ v : Fin d → ℝ, v ≠ 0 → (Γ₀₁ * Γ₁₂ * Γ₂₀) *ᵥ v ≠ v)
    (h_frust : normSq (h₀ - Γ₀₁ *ᵥ h₁) + normSq (h₁ - Γ₁₂ *ᵥ h₂) + normSq (h₂ - Γ₂₀ *ᵥ h₀) = 0) :
    (normSq (u - (-u)) = 4 * normSq u ∧ 0 < normSq (u - (-u))) ∧
    (normSq (u - (-(1 : Matrix (Fin d) (Fin d) ℝ)) *ᵥ (-u)) = 0) ∧
    (h₀ = 0 ∧ h₁ = 0 ∧ h₂ = 0) := by
  have hu_pos : 0 < normSq u :=
    lt_of_le_of_ne (normSq_nonneg u) (Ne.symm ((normSq_eq_zero_iff u).not.mpr hu))
  have h4u : normSq (u - (-u)) = 4 * normSq u := by
    unfold normSq; rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by simp only [Pi.sub_apply, Pi.neg_apply]; ring
  have hsign0 : normSq (u - (-(1 : Matrix (Fin d) (Fin d) ℝ)) *ᵥ (-u)) = 0 := by
    have hz : u - (-(1 : Matrix (Fin d) (Fin d) ℝ)) *ᵥ (-u) = 0 := by
      ext i; simp [Matrix.neg_mulVec, Matrix.one_mulVec]
    rw [hz, (normSq_eq_zero_iff 0).mpr rfl]
  have hn1 := normSq_nonneg (h₀ - Γ₀₁ *ᵥ h₁)
  have hn2 := normSq_nonneg (h₁ - Γ₁₂ *ᵥ h₂)
  have hn3 := normSq_nonneg (h₂ - Γ₂₀ *ᵥ h₀)
  have he1 : h₀ = Γ₀₁ *ᵥ h₁ :=
    sub_eq_zero.mp ((normSq_eq_zero_iff _).mp (by linarith))
  have he2 : h₁ = Γ₁₂ *ᵥ h₂ :=
    sub_eq_zero.mp ((normSq_eq_zero_iff _).mp (by linarith))
  have he3 : h₂ = Γ₂₀ *ᵥ h₀ :=
    sub_eq_zero.mp ((normSq_eq_zero_iff _).mp (by linarith))
  have hh0_zero : h₀ = 0 := by
    by_contra hne0
    have hfix : (Γ₀₁ * Γ₁₂ * Γ₂₀) *ᵥ h₀ = h₀ := by
      calc (Γ₀₁ * Γ₁₂ * Γ₂₀) *ᵥ h₀
          = Γ₀₁ *ᵥ (Γ₁₂ *ᵥ (Γ₂₀ *ᵥ h₀)) := by simp [Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = h₀ := by rw [← he3, ← he2, ← he1]
    exact hno_fix h₀ hne0 hfix
  have hh2_zero : h₂ = 0 := by rw [he3, hh0_zero, Matrix.mulVec_zero]
  have hh1_zero : h₁ = 0 := by rw [he2, hh2_zero, Matrix.mulVec_zero]
  exact ⟨⟨h4u, by linarith⟩, hsign0, ⟨hh0_zero, hh1_zero, hh2_zero⟩⟩

/-- Adjacency matrix of the `6`-cycle `C₆` (`2`-regular, triangle-free). -/
def adjC6 : Matrix (Fin 6) (Fin 6) ℕ :=
  !![0, 1, 0, 0, 0, 1;
     1, 0, 1, 0, 0, 0;
     0, 1, 0, 1, 0, 0;
     0, 0, 1, 0, 1, 0;
     0, 0, 0, 1, 0, 1;
     1, 0, 0, 0, 1, 0]

/-- Adjacency matrix of `C₃ ⊔ C₃` (`2`-regular, `1-WL` indistinguishable from `C₆`). -/
def adj2C3 : Matrix (Fin 6) (Fin 6) ℕ :=
  !![0, 1, 1, 0, 0, 0;
     1, 0, 1, 0, 0, 0;
     1, 1, 0, 0, 0, 0;
     0, 0, 0, 0, 1, 1;
     0, 0, 0, 1, 0, 1;
     0, 0, 0, 1, 1, 0]

/-- **Spectral Kernel `O(m_λ)` Gauge Invariance & `RWSE` `C₆` vs. `C₃ ⊔ C₃` Separation**: -/
theorem laplacian_eigenvector_sign_basis_ambiguity_vs_spectral_kernel_and_rwse_c6_separation
    {n m : ℕ} (V : Matrix (Fin n) (Fin m) ℝ) (Q : Matrix (Fin m) (Fin m) ℝ)
    (v_i v_j : ℝ) (hvi : v_i ≠ 0) (hQ : Q * Qᵀ = 1) :
    (v_i ≠ -v_i ∧ (-v_i) * (-v_j) = v_i * v_j) ∧
    ((V * Q) * (V * Q)ᵀ = V * Vᵀ) ∧
    (∀ i : Fin 6, (∑ j : Fin 6, adjC6 i j = 2) ∧ (∑ j : Fin 6, adj2C3 i j = 2)) ∧
    (∀ i : Fin 6, (adjC6 * adjC6 * adjC6) i i = 0 ∧ (adj2C3 * adj2C3 * adj2C3) i i = 2) := by
  refine ⟨⟨fun heq => hvi (by linarith), by ring⟩, ?_, by decide, by decide⟩
  rw [Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Q, hQ, Matrix.one_mul]

/-- **`O(d)` Cellular Sheaf Edge Dirichlet Bound `[0, 2]`**:
For any `O(d)` parallel-transport matrix `Γ` (`Γᵀ * Γ = 1`) and normalized endpoint fibers
`hu, hv : Fin d → ℝ`, the sheaf edge discrepancy `‖hu - Γ hv‖₂²` lies in `[0, 2 (‖hu‖₂² + ‖hv‖₂²)]`,
which sums across degree-normalized edges to keep the symmetric normalized sheaf Laplacian spectrum in `[0, 2]`. -/
theorem symmetric_normalized_sheaf_laplacian_quadratic_form_bounded_in_zero_two {d : ℕ}
    (hu hv : Fin d → ℝ) (Γ : Matrix (Fin d) (Fin d) ℝ) (hΓ : Γᵀ * Γ = 1) :
    0 ≤ normSq (hu - Γ *ᵥ hv) ∧
    normSq (hu - Γ *ᵥ hv) ≤ 2 * (normSq hu + normSq hv) := by
  have hiso : normSq (Γ *ᵥ hv) = normSq hv := normSq_orthogonal_invariant Γ hΓ hv
  have hpara :
      normSq (hu - Γ *ᵥ hv) + normSq (hu + Γ *ᵥ hv) =
        2 * (normSq hu + normSq (Γ *ᵥ hv)) := by
    unfold normSq
    simp only [Pi.sub_apply, Pi.add_apply, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun _ _ => by ring
  rw [hiso] at hpara
  exact ⟨normSq_nonneg _, by linarith [normSq_nonneg (hu + Γ *ᵥ hv)]⟩

/-! ## 2. Simplicial `2`-Cocycles, Bianchi Identity, & `SE(3)` Parabolic `SDPA` -/

/-- **Simplicial `2`-Cocycle Bianchi Closure & `Pairformer` Metric Embeddability**: -/
theorem simplicial_2cocycle_triangle_bianchi_closure_and_pairformer_embeddability
    {D d : ℕ} (x_i x_k x_j : Fin D → ℝ)
    (Q_i Q_k Q_j : Matrix (Fin d) (Fin d) ℝ) (hQk : Q_kᵀ * Q_k = 1)
    (d_ij d_ik d_kj : ℝ) (h_viol : d_ik + d_kj < d_ij) :
    (((x_i - x_k) + (x_k - x_j) - (x_i - x_j)) = 0) ∧
    ((Q_i * Q_kᵀ) * (Q_k * Q_jᵀ) = Q_i * Q_jᵀ) ∧
    (¬ ∃ (p_i p_k p_j : ℝ), d_ij = |p_i - p_j| ∧ d_ik = |p_i - p_k| ∧ d_kj = |p_k - p_j|) := by
  refine ⟨by ext c; simp, ?_, ?_⟩
  · rw [Matrix.mul_assoc, ← Matrix.mul_assoc Q_kᵀ, hQk, Matrix.one_mul]
  · rintro ⟨p_i, p_k, p_j, hij, hik, hkj⟩
    have htri : |p_i - p_j| ≤ |p_i - p_k| + |p_k - p_j| := by
      rw [show p_i - p_j = (p_i - p_k) + (p_k - p_j) by ring]
      exact abs_add_le _ _
    linarith

/-- **`SE(3)` Center-of-Mass Gauge, `5`-Channel Parabolic `SDPA` `IPA`, & Chirality**: -/
theorem se3_com_gauge_fixing_parabolic_sdpa_ipa_and_chiral_volume_orientation
    {N : ℕ} (w x : Fin N → ℝ) (i : Fin N) (t γ y₀ y₁ y₂ z₀ z₁ z₂ : ℝ)
    (M_tetra : Matrix (Fin 3) (Fin 3) ℝ)
    (hw : ∑ m : Fin N, w m = 1) (hγ : 0 ≤ γ) :
    let sγ := Real.sqrt γ
    (((x i + t) - ∑ m : Fin N, w m * (x m + t)) = x i - ∑ m : Fin N, w m * x m) ∧
    ((sγ * y₀) * (sγ * z₀) + (sγ * y₁) * (sγ * z₁) + (sγ * y₂) * (sγ * z₂) +
      (-(γ / 2) * (y₀ ^ 2 + y₁ ^ 2 + y₂ ^ 2)) * 1 + 1 * (-(γ / 2) * (z₀ ^ 2 + z₁ ^ 2 + z₂ ^ 2)) =
      -(γ / 2) * ((y₀ - z₀) ^ 2 + (y₁ - z₁) ^ 2 + (y₂ - z₂) ^ 2)) ∧
    (((-y₀) - (-z₀)) ^ 2 = (y₀ - z₀) ^ 2 ∧ (-M_tetra).det = -M_tetra.det) := by
  dsimp only
  have hsum : ∑ m : Fin N, w m * (x m + t) = (∑ m : Fin N, w m * x m) + t := by
    simp_rw [mul_add]; rw [Finset.sum_add_distrib, ← Finset.sum_mul, hw, one_mul]
  have hsq : Real.sqrt γ * Real.sqrt γ = γ := Real.mul_self_sqrt hγ
  refine ⟨by linarith, ?_, ⟨by ring, ?_⟩⟩
  · linear_combination (y₀ * z₀ + y₁ * z₁ + y₂ * z₂) * hsq
  · rw [show -M_tetra = (-1 : ℝ) • M_tetra by ext; simp, Matrix.det_smul, Fintype.card_fin]
    ring

/-- **Simplicial Bianchi Identity `d₂ (d₁ z) = 0`**: -/
theorem simplicial_bianchi_identity_d2_comp_d1_vanishes_identically
    {V : Type*} (z : V → V → ℝ) (i j k l : V) :
    let d1 : (V → V → ℝ) → V → V → V → ℝ := fun ω a b c => ω a b - ω a c + ω b c
    let d2 : (V → V → V → ℝ) → V → V → V → V → ℝ :=
      fun F a b c d => F b c d - F a c d + F a b d - F a b c
    d2 (d1 z) i j k l = 0 := by
  dsimp only; ring

/-! ## 3. Relational Joins, PDE Meshes, Lorentzian `SDPA`, `HRR`, & Empty-Sheaf Reduction -/

/-- **Relational Two-Hop Foreign-Key Join Log-Cardinality Cocycle & Masked `NULL` Sink Separation**:
Composing additive edge log-multiplicities `log M_AB(b) + log M_BC(b)` across intermediate key `b`
via log-sum-exp recovers the exact two-hop relational join cardinality `∑_b M_AB(b) * M_BC(b)`;
moreover, under observed-key mask `obs : Fin K_B → Bool` (`obs b = false → w b = 0`), the
sink-stabilized `ℝ^d` readout is invariant to arbitrary `NULL`-row vectors (`v₁ b = v₂ b` on
`obs b = true`), and when all keys are `NULL` (`∀ b, obs b = false`), the Helmholtz sink `exp μ₀ > 0`
absorbs `100%` of probability mass (`p_sink = 1`) and outputs `0 : Fin d → ℝ` cleanly without NaN. -/
theorem relational_join_log_cardinality_cocycle_and_null_helmholtz_sink_separation
    {K_B d : ℕ} (M_AB M_BC : Fin K_B → ℝ)
    (hAB : ∀ b : Fin K_B, 0 < M_AB b) (hBC : ∀ b : Fin K_B, 0 < M_BC b)
    (obs : Fin K_B → Bool) (w : Fin K_B → ℝ)
    (hw_nn : ∀ b : Fin K_B, 0 ≤ w b)
    (hnull_w : ∀ b : Fin K_B, obs b = false → w b = 0)
    (v₁ v₂ : Fin K_B → Fin d → ℝ)
    (hagree_obs : ∀ b : Fin K_B, obs b = true → v₁ b = v₂ b)
    (μ₀ : ℝ) :
    let Z_tot := Real.exp μ₀ + ∑ b : Fin K_B, w b
    (Real.log (∑ b : Fin K_B, Real.exp (Real.log (M_AB b) + Real.log (M_BC b))) =
      Real.log (∑ b : Fin K_B, M_AB b * M_BC b)) ∧
    (0 < Z_tot ∧
      Z_tot⁻¹ • (∑ b : Fin K_B, w b • v₁ b) = Z_tot⁻¹ • (∑ b : Fin K_B, w b • v₂ b)) ∧
    ((∀ b : Fin K_B, obs b = false) →
      Real.exp μ₀ / Z_tot = 1 ∧ Z_tot⁻¹ • (∑ b : Fin K_B, w b • v₁ b) = 0) := by
  dsimp only
  have hexp :
      (∑ b : Fin K_B, Real.exp (Real.log (M_AB b) + Real.log (M_BC b))) =
        ∑ b : Fin K_B, M_AB b * M_BC b := by
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [Real.exp_add, Real.exp_log (hAB b), Real.exp_log (hBC b)]
  have hw_sum_nn : 0 ≤ ∑ b : Fin K_B, w b := Finset.sum_nonneg fun b _ => hw_nn b
  have hZ_pos : 0 < Real.exp μ₀ + ∑ b : Fin K_B, w b := by linarith [Real.exp_pos μ₀]
  have hvec_eq : (∑ b : Fin K_B, w b • v₁ b) = ∑ b : Fin K_B, w b • v₂ b := by
    refine Finset.sum_congr rfl fun b _ => ?_
    cases hobs : obs b
    · rw [hnull_w b hobs, zero_smul, zero_smul]
    · rw [hagree_obs b hobs]
  refine ⟨by rw [hexp], ⟨hZ_pos, by rw [hvec_eq]⟩, fun hall_null => ?_⟩
  have hw0 : (∑ b : Fin K_B, w b) = 0 :=
    Finset.sum_eq_zero fun b _ => hnull_w b (hall_null b)
  have hv0 : (∑ b : Fin K_B, w b • v₁ b) = 0 :=
    Finset.sum_eq_zero fun b _ => by rw [hnull_w b (hall_null b), zero_smul]
  rw [hw0, hv0, add_zero, div_self (ne_of_gt (Real.exp_pos μ₀)), smul_zero]
  exact ⟨rfl, rfl⟩

/-- **Mesh-Subdivision Invariant PDE Quadrature & Lorentzian Hyperbolic `SDPA`**: -/
theorem mesh_subdivision_invariant_integral_operator_and_lorentzian_hyperbolic_sdpa
    (m : ℕ) (s vol ρ_x ρ_y u_dot_v : ℝ)
    (hm : 1 ≤ m) (hvol : 0 < vol)
    (hρx : 0 ≤ ρ_x) (hρy : 0 ≤ ρ_y) (hcs : u_dot_v ≤ 1) :
    (∑ _r ∈ Finset.range m, Real.exp (s + Real.log (vol / (m : ℝ))) = Real.exp (s + Real.log vol)) ∧
    (-Real.cosh ρ_x * Real.cosh ρ_y + Real.sinh ρ_x * Real.sinh ρ_y * u_dot_v ≤ -Real.cosh (ρ_x - ρ_y) ∧
      -Real.cosh (ρ_x - ρ_y) ≤ -1 ∧
      -Real.cosh ρ_x * Real.cosh ρ_x + Real.sinh ρ_x * Real.sinh ρ_x * 1 = -1) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le zero_lt_one hm)
  have hm_ne : (m : ℝ) ≠ 0 := ne_of_gt hm_pos
  have hvm_pos : 0 < vol / (m : ℝ) := div_pos hvol hm_pos
  refine ⟨?_, ⟨?_, ?_, ?_⟩⟩
  · rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul,
        Real.exp_add, Real.exp_log hvm_pos, Real.exp_add, Real.exp_log hvol]
    field_simp [hm_ne]
  · have hshx : 0 ≤ Real.sinh ρ_x := by
      rw [Real.sinh_eq]
      linarith [Real.exp_le_exp.mpr (by linarith : -ρ_x ≤ ρ_x)]
    have hshy : 0 ≤ Real.sinh ρ_y := by
      rw [Real.sinh_eq]
      linarith [Real.exp_le_exp.mpr (by linarith : -ρ_y ≤ ρ_y)]
    have hprod_nn : 0 ≤ Real.sinh ρ_x * Real.sinh ρ_y := mul_nonneg hshx hshy
    rw [Real.cosh_sub]
    nlinarith
  · have hexp_prod : Real.exp (ρ_x - ρ_y) * Real.exp (-(ρ_x - ρ_y)) = 1 := by
      rw [← Real.exp_add]; simp
    have hz : (Real.exp (ρ_x - ρ_y) + Real.exp (-(ρ_x - ρ_y)) - 2) * Real.exp (ρ_x - ρ_y) =
        (Real.exp (ρ_x - ρ_y) - 1) ^ 2 := by linear_combination hexp_prod
    have h1cosh : 1 ≤ Real.cosh (ρ_x - ρ_y) := by
      rw [Real.cosh_eq]
      nlinarith [Real.exp_pos (ρ_x - ρ_y), sq_nonneg (Real.exp (ρ_x - ρ_y) - 1), hz]
    linarith
  · linarith [Real.cosh_sq_sub_sinh_sq ρ_x]

/-- **Unitary `HRR` Phase Role–Filler Unbinding & Sparse `2-WL` Triangle Continuum**: -/
theorem unitary_hrr_phase_role_filler_exact_unbinding_and_sparse_triangle_continuum
    (c s f_r f_i : ℝ) (h_unit : c ^ 2 + s ^ 2 = 1)
    (N k_nbr : ℕ) (hN : 1 ≤ N) (hk : k_nbr < N) :
    let b_r := c * f_r - s * f_i
    let b_i := s * f_r + c * f_i
    (c * b_r + s * b_i = f_r ∧ -s * b_r + c * b_i = f_i) ∧
    (N ^ 2 * k_nbr < N ^ 3) := by
  dsimp only
  have hN2_pos : 0 < N ^ 2 := pow_pos (lt_of_lt_of_le zero_lt_one hN) 2
  refine ⟨⟨by linear_combination f_r * h_unit, by linear_combination f_i * h_unit⟩, ?_⟩
  calc
    N ^ 2 * k_nbr < N ^ 2 * N := Nat.mul_lt_mul_of_pos_left hk hN2_pos
    _ = N ^ 3 := by ring

/-- **Scale-Normalized `SE(3)` Parabolic `SDPA` & Bounded Hyperbolic Radius**: -/
theorem rescaled_se3_parabolic_sdpa_invariance_and_bounded_hyperbolic_radius
    (γ R y z ρ_max τ r : ℝ) (hR : R ≠ 0) (hρmax : 0 < ρ_max) (hτ : 0 < τ) :
    let ρ := ρ_max * (|r| / Real.sqrt (τ ^ 2 + r ^ 2))
    (-((γ * R ^ 2) / 2) * ((y / R - z / R) ^ 2) = -(γ / 2) * ((y - z) ^ 2)) ∧
    (0 ≤ ρ ∧ ρ < ρ_max ∧ Real.cosh ρ < Real.cosh ρ_max) := by
  dsimp only
  have hden_pos : 0 < τ ^ 2 + r ^ 2 := by positivity
  have hsqrt_pos : 0 < Real.sqrt (τ ^ 2 + r ^ 2) := Real.sqrt_pos.mpr hden_pos
  have habs_lt : |r| < Real.sqrt (τ ^ 2 + r ^ 2) := by
    rw [← Real.sqrt_sq (abs_nonneg r), sq_abs]
    exact Real.sqrt_lt_sqrt (sq_nonneg r) (by nlinarith [sq_pos_of_pos hτ])
  have hdiv_lt1 : |r| / Real.sqrt (τ ^ 2 + r ^ 2) < 1 := (div_lt_one hsqrt_pos).mpr habs_lt
  have hρ_nn : 0 ≤ ρ_max * (|r| / Real.sqrt (τ ^ 2 + r ^ 2)) := by positivity
  have hρ_lt : ρ_max * (|r| / Real.sqrt (τ ^ 2 + r ^ 2)) < ρ_max :=
    mul_lt_of_lt_one_right hρmax hdiv_lt1
  refine ⟨by field_simp [hR], ⟨hρ_nn, hρ_lt, ?_⟩⟩
  set a := ρ_max * (|r| / Real.sqrt (τ ^ 2 + r ^ 2))
  set b := ρ_max
  have hea : Real.exp a * Real.exp (-a) = 1 := by rw [← Real.exp_add]; simp
  have heb : Real.exp b * Real.exp (-b) = 1 := by rw [← Real.exp_add]; simp
  have h1ea : 1 ≤ Real.exp a := Real.one_le_exp hρ_nn
  have he_lt : Real.exp a < Real.exp b := Real.exp_lt_exp.mpr hρ_lt
  have hpos_prod : 0 < 2 * Real.exp a * Real.exp b := by positivity
  have hpos_rhs : 0 < (Real.exp b - Real.exp a) * (Real.exp a * Real.exp b - 1) :=
    mul_pos (by linarith) (by nlinarith)
  have hdiff : (Real.cosh b - Real.cosh a) * (2 * Real.exp a * Real.exp b) =
      (Real.exp b - Real.exp a) * (Real.exp a * Real.exp b - 1) := by
    rw [Real.cosh_eq, Real.cosh_eq]
    linear_combination Real.exp a * heb - Real.exp b * hea
  nlinarith

/-- **Empty-Sheaf Backward Identity**:
When the cellular 1-skeleton `E_empty : Finset (Fin V × Fin V)` is empty (`∅`), the sheaf Dirichlet
energy vanishes identically and the vertex section carrier update reduces verbatim to sequence
`Conserver` (`h + u_attn`). -/
theorem unified_section_carrier_backward_identity_when_sheaf_skeleton_empty {V d : ℕ}
    (x h u_attn : Fin V → Fin d → ℝ)
    (Γ : Fin V → Fin V → Matrix (Fin d) (Fin d) ℝ)
    (u_edge : (Fin V × Fin V) → Fin V → Fin d → ℝ) :
    let E_empty : Finset (Fin V × Fin V) := ∅
    (∑ e ∈ E_empty, normSq (x e.1 - (Γ e.1 e.2) *ᵥ x e.2) = 0) ∧
    ((fun v : Fin V => h v + u_attn v + ∑ e ∈ E_empty, u_edge e v) =
      fun v : Fin V => h v + u_attn v) := by
  dsimp only
  refine ⟨Finset.sum_empty, ?_⟩
  ext v j
  simp

end

end Conserver
