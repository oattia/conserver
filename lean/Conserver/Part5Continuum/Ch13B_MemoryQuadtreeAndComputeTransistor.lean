import Conserver.Part4SheavesAndWorldModels.Ch12_LatentWorldModels

/-!
# Memory, Quadtree, & Rational Adaptive Compute Continuums

**Monograph Alignment**: Chapter 13 (*Fast Matrix Shortcuts, Exact Solvers, and the Compute Transistor*,
`ch13_shortcuts_vs_exact.tex`, §13.2–§13.4)
**Python Counterpart**: `conserver/linear_and_gates.py` (`endogenous_compute_gate`,
`decompose_par_orth_2pass`) & `conserver/ffn_moe_and_block.py` (`ConserverFFN`)

## Pedagogical Overview
Every remaining `Conserver` subsystem admits a smooth, strictly monotonic compute-to-expressivity
continuum governed by a rational adaptive compute gate:
1. **Gram-Pseudoinverse Memory, Damped Neumann `WY-Gram`, & Kahan–Parlett Orthogonalization**:
   Sequential `DeltaNet` suffers correlated-key interference `⟨k₂, k₁⟩ e₂`, whereas in the
   linearly-independent under-capacity regime (`N ≤ d`), the `O(N³ + N² d)` Gram pseudoinverse
   `Vᵀ (K Kᵀ)⁻¹ K` achieves zero interference and is approximated on Tensor Cores by `K`-step damped
   Neumann iteration (`ρ^(K+1)` error, `FP32` residual subtraction) and 2-pass Kahan–Parlett
   re-orthogonalization.
2. **Quadtree Cosh-Sandwich, Rank-`r` Cumulant Splatting, & Cycling Subspace Liouville**:
   `1`st-order patch coalescing underestimates inhomogeneous regions by Jensen's gap; subdividing to
   `|δ| ≤ δ_max` obeys an exact `cosh` sandwich, rank-`r` Gaussian cumulants interpolate `0 → d`, and
   cycling rotated `M = d / B` micro-batch subspaces eliminates the `B < d` Dual-Gram blindspot
   (whereas fixed coordinate slices miss off-block cross-correlations).
3. **Curvature-Adaptive Routing, Rational Adaptive Compute Gate, & Boltzmann Threshold MoE**:
   Curvature-adaptive routing strictly dominates uniform fast/exact policies; the rational gate
   `g(δ², λ) = δ² / (δ² + λ)` freezes converged tokens, contracts `JFB` states within radius `R`,
   and allocates more compute when epistemic unfamiliarity `p_sink` rises; and Boltzmann threshold
   routing `p_e ≥ τ_C` globally maximizes net variational utility across `[0, 1]^E`.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Associative Gram-Pseudoinverse, Neumann `WY-Gram`, & Kahan–Parlett -/

/-- **Correlated-Key `DeltaNet` Interference vs. Under-Capacity (`N ≤ d`) Gram-Pseudoinverse Memory**:
After writing `(k₁, v₁)` so `S₁ *ᵥ k₁ = v₁`, a second sequential rank-1 `DeltaNet` update on a
non-orthogonal unit key `k₂` (`⟨k₂, k₁⟩ ≠ 0`) with nonzero residual `e₂ = v₂ - S₁ *ᵥ k₂ ≠ 0`
overwrites `k₁` readout by `⟨k₂, k₁⟩ • e₂ ≠ 0`, whereas for any `N ≤ d` linearly independent keys
(`IsUnit (K * Kᵀ).det`), `S_exact = Vᵀ (K Kᵀ)⁻¹ K` recalls all `N` values simultaneously (`S_exact * Kᵀ = Vᵀ`). -/
theorem correlated_key_deltanet_interference_vs_exact_gram_pseudoinverse_memory {N d : ℕ}
    (S₁ : Matrix (Fin d) (Fin d) ℝ) (k₁ k₂ v₁ v₂ : Fin d → ℝ)
    (hS₁ : S₁ *ᵥ k₁ = v₁) (hk₂_unit : dotProduct k₂ k₂ = 1)
    (hcorr : dotProduct k₂ k₁ ≠ 0) (he₂ : v₂ - S₁ *ᵥ k₂ ≠ 0)
    (K V : Matrix (Fin N) (Fin d) ℝ) (hGram : IsUnit (K * Kᵀ).det) :
    let e₂ := v₂ - S₁ *ᵥ k₂
    let S₂_apply := fun x : Fin d → ℝ => S₁ *ᵥ x + (dotProduct k₂ x) • e₂
    let S_exact : Matrix (Fin d) (Fin d) ℝ := Vᵀ * (K * Kᵀ)⁻¹ * K
    (S₂_apply k₂ = v₂ ∧ S₂_apply k₁ - v₁ = (dotProduct k₂ k₁) • e₂ ∧ S₂_apply k₁ ≠ v₁) ∧
    (S_exact * Kᵀ = Vᵀ) := by
  dsimp only
  refine ⟨⟨?_, ?_, ?_⟩, ?_⟩
  · rw [hk₂_unit, one_smul]; ext j; simp
  · rw [hS₁, add_sub_cancel_left]
  · intro heq
    have h0 : (dotProduct k₂ k₁) • (v₂ - S₁ *ᵥ k₂) = 0 := by
      rw [hS₁] at heq
      ext j; have hj := congr_fun heq j
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply] at hj ⊢
      linarith
    rcases smul_eq_zero.mp h0 with hc0 | he0
    · exact hcorr hc0
    · exact he₂ he0
  · calc
      (Vᵀ * (K * Kᵀ)⁻¹ * K) * Kᵀ
          = Vᵀ * ((K * Kᵀ)⁻¹ * (K * Kᵀ)) := by simp [Matrix.mul_assoc]
      _ = Vᵀ * (1 : Matrix (Fin N) (Fin N) ℝ) := by rw [Matrix.nonsing_inv_mul (K * Kᵀ) hGram]
      _ = Vᵀ := Matrix.mul_one _

/-- **Matrix Neumann `WY-Gram` Geometric Identity, Nilpotent `c`-Step Exactness, & `ρ^(K+1)` Decay**:
For any `c × c` matrix `M`, `(1 - M) * ∑_{k ≤ K1} M^k = 1 - M^(K1 + 1)` (so strictly lower-triangular
chunk `WY` matrices `M ^ c = 0` invert `(1 - M)` **exactly** in `c` steps), and for damped spectral
radius `0 < ρ < 1`, truncation error decays strictly as `ρ^(K2 + 1) < ρ^(K1 + 1)` (`K1 < K2`). -/
theorem damped_neumann_wy_gram_geometric_convergence {c K1 K2 : ℕ}
    (M N_nil : Matrix (Fin c) (Fin c) ℝ) (hnil : N_nil ^ c = 0)
    (rho : ℝ)
    (hrho0 : 0 < rho) (hrho1 : rho < 1) (hK : K1 < K2) :
    ((1 - M) * (∑ k ∈ Finset.range (K1 + 1), M ^ k) = 1 - M ^ (K1 + 1)) ∧
    ((1 - N_nil) * (∑ k ∈ Finset.range c, N_nil ^ k) = 1) ∧
    ((1 - rho) * (∑ k ∈ Finset.range (K1 + 1), rho ^ k) = 1 - rho ^ (K1 + 1) ∧
      rho ^ (K2 + 1) < rho ^ (K1 + 1)) := by
  have hmat_geom : ∀ (A : Matrix (Fin c) (Fin c) ℝ) (n : ℕ),
      (1 - A) * (∑ k ∈ Finset.range n, A ^ k) = 1 - A ^ n := by
    intro A n
    induction n with
    | zero => simp
    | succ n ih =>
        rw [Finset.sum_range_succ, Matrix.mul_add, ih, Matrix.sub_mul, Matrix.one_mul, ← pow_succ']
        abel
  refine ⟨hmat_geom M (K1 + 1), ?_, ⟨by linarith [geom_sum_mul_neg rho (K1 + 1)],
    pow_lt_pow_right_of_lt_one₀ hrho0 hrho1 (Nat.succ_lt_succ hK)⟩⟩
  rw [hmat_geom N_nil c, hnil, sub_zero]

/-- **1-Pass Classical Gram–Schmidt Loss vs. 2-Pass Kahan–Parlett Cancellation**
(`decompose_par_orth_2pass` in `conserver/linear_and_gates.py`):
When decomposing `u = α • q + v_perp` (`‖q‖₂ = 1`, `⟨q, v_perp⟩ = 0`) with 1st-pass rounding vector
`e₁` and 2nd-pass rounding vector `e₂` (`‖e₂‖₂ ≤ u_mach * ‖v₁‖₂`), `v₁ = (u - ⟨q, u⟩ q) + e₁` leaves
residual `⟨q, v₁⟩ = ⟨q, e₁⟩`, whereas re-projecting `v₁` cancels `⟨q, e₁⟩` identically and Cauchy–Schwarz
bounds `|⟨q, v₂⟩| ≤ √(normSq e₂) ≤ u_mach * √(normSq v₁) < u_mach * √(normSq u)` whenever `normSq v₁ < normSq u`. -/
theorem cgs_single_pass_orthogonality_loss_vs_kahan_parlett_two_pass_cancellation {d : ℕ}
    (q v_perp e₁ e₂ : Fin d → ℝ) (α u_mach : ℝ)
    (hq : dotProduct q q = 1) (hperp : dotProduct q v_perp = 0)
    (hu_mach : 0 < u_mach)
    (hshrink : normSq (v_perp + e₁) < normSq (α • q + v_perp))
    (he₂_bd : Real.sqrt (normSq e₂) ≤ u_mach * Real.sqrt (normSq (v_perp + e₁))) :
    let u : Fin d → ℝ := α • q + v_perp
    let v₁ : Fin d → ℝ := (u - (dotProduct q u) • q) + e₁
    let v₂_exact : Fin d → ℝ := v₁ - (dotProduct q v₁) • q
    let v₂ : Fin d → ℝ := v₂_exact + e₂
    (dotProduct q v₁ = dotProduct q e₁) ∧
    (dotProduct q v₂_exact = 0) ∧
    (|dotProduct q v₂| ≤ Real.sqrt (normSq e₂) ∧
      |dotProduct q v₂| ≤ u_mach * Real.sqrt (normSq v₁) ∧
      u_mach * Real.sqrt (normSq v₁) < u_mach * Real.sqrt (normSq u)) := by
  dsimp only
  have hqu : dotProduct q (α • q + v_perp) = α := by
    rw [dotProduct_add, dotProduct_smul, hq, hperp, smul_eq_mul, mul_one, add_zero]
  have hu_proj : (α • q + v_perp) - (dotProduct q (α • q + v_perp)) • q = v_perp := by
    rw [hqu]; ext i; simp
  have hqv₁ : dotProduct q (v_perp + e₁) = dotProduct q e₁ := by
    rw [dotProduct_add, hperp, zero_add]
  rw [hu_proj]
  have hqv₂_ex : dotProduct q ((v_perp + e₁) - (dotProduct q (v_perp + e₁)) • q) = 0 := by
    rw [dotProduct_sub, dotProduct_smul, hq, smul_eq_mul, mul_one, sub_self]
  have hqv₂ :
      dotProduct q (((v_perp + e₁) - (dotProduct q (v_perp + e₁)) • q) + e₂) =
        dotProduct q e₂ := by
    rw [dotProduct_add, hqv₂_ex, zero_add]
  have hq_ns : normSq q = 1 := by rwa [normSq_eq_dotProduct]
  have hcs_sq : (dotProduct q e₂) ^ 2 ≤ (Real.sqrt (normSq e₂)) ^ 2 := by
    rw [Real.sq_sqrt (normSq_nonneg e₂)]
    have hcs := cauchy_schwarz_fin q e₂
    rw [hq_ns, one_mul] at hcs
    exact hcs
  have hcs_abs : |dotProduct q e₂| ≤ Real.sqrt (normSq e₂) := by
    have h1 : |dotProduct q e₂| ≤ |Real.sqrt (normSq e₂)| := sq_le_sq.mp hcs_sq
    rwa [abs_of_nonneg (Real.sqrt_nonneg _)] at h1
  have hsqrt_lt : Real.sqrt (normSq (v_perp + e₁)) < Real.sqrt (normSq (α • q + v_perp)) :=
    Real.sqrt_lt_sqrt (normSq_nonneg _) hshrink
  rw [hqv₂]
  exact ⟨hqv₁, hqv₂_ex, ⟨hcs_abs, le_trans hcs_abs he₂_bd, mul_lt_mul_of_pos_left hsqrt_lt hu_mach⟩⟩

/-- **Mixed-Precision `FP32` Neumann Residual Refinement & Augmented `Fin d ⊕ Fin 1` `SDPA` Sink Scale**:
Exact `FP32` residual subtraction (`δ_sub = 0`) eliminates the `BF16` subtraction bias `δ_sub` at
the damped Neumann fixed point `(1 + G_tc) α = y`, while adjoining `b_sink * √Dh` in `Fin d ⊕ Fin 1`
algebraically cancels `1 / √Dh` under `dotProduct` on both context keys `(k, 0)` and the sink key `(0, 1)`. -/
theorem mixed_precision_neumann_refinement_and_zero_rounding_sdpa_sink_scale {c d : ℕ}
    (G_tc : Matrix (Fin c) (Fin c) ℝ) (y α_fp α_bf δ_sub : Fin c → ℝ)
    (ω Dh b_sink : ℝ) (q k : Fin d → ℝ)
    (hω : ω ≠ 0) (hDh : 0 < Dh)
    (hfp_fixed : α_fp + ω • (y - α_fp - G_tc *ᵥ α_fp) = α_fp)
    (hbf_fixed : α_bf + ω • (y - α_bf - G_tc *ᵥ α_bf + δ_sub) = α_bf) :
    let s_dh := Real.sqrt Dh
    let scale := 1 / s_dh
    let q_aug : Fin d ⊕ Fin 1 → ℝ := Sum.elim q (fun _ => b_sink * s_dh)
    let k_ctx_aug : Fin d ⊕ Fin 1 → ℝ := Sum.elim k (fun _ => 0)
    let k_sink_aug : Fin d ⊕ Fin 1 → ℝ := Sum.elim 0 (fun _ => 1)
    ((1 + G_tc) *ᵥ α_fp = y) ∧
    ((1 + G_tc) *ᵥ α_bf = y + δ_sub) ∧
    (scale * dotProduct q_aug k_ctx_aug = dotProduct q k / s_dh) ∧
    (scale * dotProduct q_aug k_sink_aug = b_sink) := by
  dsimp only
  have hfp_res : y - α_fp - G_tc *ᵥ α_fp = 0 := by
    have h0 : ω • (y - α_fp - G_tc *ᵥ α_fp) = 0 := by
      ext i; have hi := congr_fun hfp_fixed i
      simp only [Pi.add_apply, Pi.zero_apply] at hi ⊢; linarith
    exact (smul_eq_zero.mp h0).resolve_left hω
  have hfp_eq : (1 + G_tc) *ᵥ α_fp = y := by
    rw [Matrix.add_mulVec, Matrix.one_mulVec]
    ext i; have hi := congr_fun hfp_res i
    simp only [Pi.sub_apply, Pi.add_apply, Pi.zero_apply] at hi ⊢; linarith
  have hbf_res : y - α_bf - G_tc *ᵥ α_bf + δ_sub = 0 := by
    have h0 : ω • (y - α_bf - G_tc *ᵥ α_bf + δ_sub) = 0 := by
      ext i; have hi := congr_fun hbf_fixed i
      simp only [Pi.add_apply, Pi.zero_apply] at hi ⊢; linarith
    exact (smul_eq_zero.mp h0).resolve_left hω
  have hbf_eq : (1 + G_tc) *ᵥ α_bf = y + δ_sub := by
    rw [Matrix.add_mulVec, Matrix.one_mulVec]
    ext i; have hi := congr_fun hbf_res i
    simp only [Pi.sub_apply, Pi.add_apply, Pi.zero_apply] at hi ⊢; linarith
  have hs_ne : Real.sqrt Dh ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hDh)
  refine ⟨hfp_eq, hbf_eq, ?_, ?_⟩
  · unfold dotProduct
    rw [Fintype.sum_sum_type, Fin.sum_univ_one]
    simp only [Sum.elim_inl, Sum.elim_inr, mul_zero, add_zero]
    ring
  · unfold dotProduct
    rw [Fintype.sum_sum_type, Fin.sum_univ_one]
    simp only [Sum.elim_inl, Sum.elim_inr, Pi.zero_apply, mul_zero, Finset.sum_const_zero,
      zero_add, mul_one]
    field_simp [hs_ne]

/-! ## 2. Quadtree Cumulant Splatting & Cycling-Subspace Liouville Continuums -/

/-- **Full-Rank `d × d` Covariance Liouville vs. `B < d` Single-Batch Subspace Blindspot**: -/
theorem full_rank_spd_liouville_invariance_vs_small_batch_rank_blindspot {B d : ℕ}
    (hBd : B < d) (v : Fin d → ℝ) (hv : ∀ j : Fin d, 0 < v j)
    (Cov R : Matrix (Fin d) (Fin d) ℝ) (hRtR : Rᵀ * R = 1) (hRRt : R * Rᵀ = 1) :
    let hd_pos : 0 < d := lt_of_le_of_lt (Nat.zero_le B) hBd
    let last_idx : Fin d := ⟨d - 1, Nat.sub_lt hd_pos zero_lt_one⟩
    let Z_collapsed : Matrix (Fin B) (Fin d) ℝ :=
      Matrix.of (fun i j => if i.val = j.val then (1 : ℝ) else 0)
    ((∀ i : Fin B, Z_collapsed i last_idx = 0) ∧ Z_collapsed * Z_collapsedᵀ = 1) ∧
    ((∑ j : Fin d, (v j - 1 - Real.log (v j)) / 2 = 0) ↔ (∀ j : Fin d, v j = 1)) ∧
    (Matrix.trace (Rᵀ * Cov * R) = Matrix.trace Cov ∧ (Rᵀ * Cov * R).det = Cov.det) := by
  dsimp only
  refine ⟨⟨?_, ?_⟩, ?_, ⟨?_, ?_⟩⟩
  · intro i
    simp only [Matrix.of_apply, ite_eq_right_iff, one_ne_zero]
    omega
  · ext i k
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, Matrix.one_apply]
    let i_in_d : Fin d := ⟨i.val, lt_trans i.isLt hBd⟩
    have hsum :
        (∑ j : Fin d, (if i.val = j.val then (1 : ℝ) else 0) *
            (if k.val = j.val then (1 : ℝ) else 0)) =
          (if i.val = i_in_d.val then (1 : ℝ) else 0) *
            (if k.val = i_in_d.val then (1 : ℝ) else 0) := by
      refine Finset.sum_eq_single i_in_d ?_ ?_
      · intro j _ hj_ne
        have hval_ne : i.val ≠ j.val := fun h => hj_ne (Fin.ext h.symm)
        simp [hval_ne]
      · intro hnot; exact False.elim (hnot (Finset.mem_univ i_in_d))
    rw [hsum]
    by_cases hik : i = k
    · subst hik; simp [i_in_d]
    · have hval : k.val ≠ i.val := fun h => hik (Fin.ext h.symm)
      simp [hik, i_in_d, hval]
  · constructor
    · intro hsum0 j
      have hterm_nn : ∀ m : Fin d, 0 ≤ (v m - 1 - Real.log (v m)) / 2 :=
        fun m => (liouville_log_volume_prevents_collapse_and_selects_isotropy (v m) (hv m)).1
      have hall0 := (Finset.sum_eq_zero_iff_of_nonneg (fun m _ => hterm_nn m)).mp hsum0 j (Finset.mem_univ j)
      exact (liouville_log_volume_prevents_collapse_and_selects_isotropy (v j) (hv j)).2.1.mp hall0
    · intro hall1; refine Finset.sum_eq_zero fun j _ => ?_; rw [hall1 j]; simp
  · calc
      Matrix.trace (Rᵀ * Cov * R) = Matrix.trace (R * (Rᵀ * Cov)) := Matrix.trace_mul_comm _ _
      _ = Matrix.trace ((R * Rᵀ) * Cov) := by simp [Matrix.mul_assoc]
      _ = Matrix.trace Cov := by rw [hRRt, Matrix.one_mul]
  · have hdet1 : Rᵀ.det * R.det = 1 := by rw [← Matrix.det_mul, hRtR, Matrix.det_one]
    rw [Matrix.det_mul, Matrix.det_mul]
    calc
      Rᵀ.det * Cov.det * R.det = Cov.det * (Rᵀ.det * R.det) := by ring
      _ = Cov.det * 1 := by rw [hdet1]
      _ = Cov.det := mul_one _

/-- **Eigen-Subspace Liouville Completeness vs. `1×1` Diagonal Off-Block Blindspot**:
In an eigen-aligned or Hadamard-mixed subspace partition, vanishing Liouville potential across `M`
blocks of size `B` uniquely forces all `M * B` eigenvalues `v m b = 1`; conversely, `Cov_corr =
[[1, 1], [1, 1]]` has unit `1×1` coordinate variances yet `det = 0`, showing that cross-channel
correlations require multi-channel Cholesky/log-det blocks (or orthogonal mixing) rather than scalar
marginal variances alone. -/
theorem cycling_subspace_liouville_eliminates_blindspot_in_d_div_B_steps {M B : ℕ}
    (v : Fin M → Fin B → ℝ) (hv : ∀ m b, 0 < v m b) :
    let Cov_corr : Matrix (Fin 2) (Fin 2) ℝ := !![1, 1; 1, 1]
    ((∑ m : Fin M, ∑ b : Fin B, (v m b - 1 - Real.log (v m b)) / 2 = 0) ↔
      (∀ m : Fin M, ∀ b : Fin B, v m b = 1)) ∧
    (Cov_corr 0 0 = 1 ∧ Cov_corr 1 1 = 1 ∧ Cov_corr.det = 0) := by
  dsimp only
  refine ⟨?_, ⟨rfl, rfl, ?_⟩⟩
  · constructor
    · intro hsum0 m b
      have hinner_nn : ∀ m' : Fin M, 0 ≤ ∑ b' : Fin B, (v m' b' - 1 - Real.log (v m' b')) / 2 :=
        fun m' => Finset.sum_nonneg fun b' _ =>
          (liouville_log_volume_prevents_collapse_and_selects_isotropy (v m' b') (hv m' b')).1
      have hm0 := (Finset.sum_eq_zero_iff_of_nonneg (fun m' _ => hinner_nn m')).mp
        hsum0 m (Finset.mem_univ m)
      have hb0 := (Finset.sum_eq_zero_iff_of_nonneg fun b' _ =>
        (liouville_log_volume_prevents_collapse_and_selects_isotropy (v m b') (hv m b')).1).mp
        hm0 b (Finset.mem_univ b)
      exact (liouville_log_volume_prevents_collapse_and_selects_isotropy (v m b) (hv m b)).2.1.mp hb0
    · intro hall1
      refine Finset.sum_eq_zero fun m _ => Finset.sum_eq_zero fun b _ => ?_
      rw [hall1 m b]; simp
  · simp [Matrix.det_fin_two]

/-- **Inhomogeneous Patch Coalescing Jensen Gap vs. `2nd`-Order Cumulant Splatting**: -/
theorem inhomogeneous_patch_coalescing_jensen_gap_vs_second_order_cumulant
    (ω s_bar δ : ℝ) (hω : 0 < ω) (hδ : δ ≠ 0) :
    let Z_exact := ω * Real.exp (s_bar + δ) + ω * Real.exp (s_bar - δ)
    let Z_first_order := 2 * ω * Real.exp s_bar
    let Z_second_cumulant := 2 * ω * Real.exp (s_bar + δ ^ 2 / 2)
    (Z_exact - Z_first_order =
      ω * Real.exp s_bar * (Real.exp (δ / 2) - Real.exp (-(δ / 2))) ^ 2) ∧
    (Z_first_order < Z_exact) ∧
    (Z_first_order < Z_second_cumulant) := by
  dsimp only
  have hes : 0 < Real.exp s_bar := Real.exp_pos s_bar
  have hsq_id :
      (Real.exp (δ / 2) - Real.exp (-(δ / 2))) ^ 2 = Real.exp δ + Real.exp (-δ) - 2 := by
    have hprod : Real.exp (δ / 2) * Real.exp (-(δ / 2)) = 1 := by rw [← Real.exp_add]; simp
    have hpos_sq : (Real.exp (δ / 2)) ^ 2 = Real.exp δ := by rw [pow_two, ← Real.exp_add]; ring_nf
    have hneg_sq : (Real.exp (-(δ / 2))) ^ 2 = Real.exp (-δ) := by rw [pow_two, ← Real.exp_add]; ring_nf
    calc
      (Real.exp (δ / 2) - Real.exp (-(δ / 2))) ^ 2
          = (Real.exp (δ / 2)) ^ 2 - 2 * (Real.exp (δ / 2) * Real.exp (-(δ / 2))) +
              (Real.exp (-(δ / 2))) ^ 2 := by ring
      _ = Real.exp δ + Real.exp (-δ) - 2 := by rw [hpos_sq, hneg_sq, hprod]; ring
  have hid :
      ω * Real.exp (s_bar + δ) + ω * Real.exp (s_bar - δ) - 2 * ω * Real.exp s_bar =
        ω * Real.exp s_bar * (Real.exp (δ / 2) - Real.exp (-(δ / 2))) ^ 2 := by
    rw [hsq_id, sub_eq_add_neg s_bar δ, Real.exp_add, Real.exp_add]; ring
  have hdiff_ne : Real.exp (δ / 2) - Real.exp (-(δ / 2)) ≠ 0 := by
    intro h0
    have hinj := Real.exp_injective (sub_eq_zero.mp h0)
    exact hδ (by linarith)
  have hgap_pos : 0 < ω * Real.exp s_bar * (Real.exp (δ / 2) - Real.exp (-(δ / 2))) ^ 2 :=
    mul_pos (mul_pos hω hes) (sq_pos_of_ne_zero hdiff_ne)
  have hcum_lt : 2 * ω * Real.exp s_bar < 2 * ω * Real.exp (s_bar + δ ^ 2 / 2) := by
    have hδ2 : 0 < δ ^ 2 / 2 := div_pos (sq_pos_of_ne_zero hδ) (by norm_num)
    nlinarith [mul_lt_mul_of_pos_left (Real.exp_lt_exp.mpr (by linarith : s_bar < s_bar + δ ^ 2 / 2))
      (by positivity : 0 < 2 * ω)]
  exact ⟨hid, by linarith, hcum_lt⟩

/-- **Adaptive Quadtree Patch Coalescing Cosh-Sandwich Continuum**: -/
theorem adaptive_quadtree_patch_coalescing_cosh_sandwich_continuum
    (ω s_bar δ δ_max δ₁ δ₂ : ℝ) (hω : 0 < ω)
    (hδ_le : |δ| ≤ δ_max) (hδ₁_nn : 0 ≤ δ₁) (hδ_lt : δ₁ < δ₂) :
    let Z_coal := 2 * ω * Real.exp s_bar
    let Z_exact := ω * Real.exp (s_bar + δ) + ω * Real.exp (s_bar - δ)
    let Z_upper := (Real.exp δ_max + Real.exp (-δ_max)) * ω * Real.exp s_bar
    (Z_coal ≤ Z_exact ∧ Z_exact ≤ Z_upper) ∧
    (Real.exp (0 : ℝ) + Real.exp (-(0 : ℝ)) = 2) ∧
    (Real.exp δ₁ + Real.exp (-δ₁) < Real.exp δ₂ + Real.exp (-δ₂)) := by
  dsimp only
  have hes : 0 < Real.exp s_bar := Real.exp_pos s_bar
  have hωes : 0 < ω * Real.exp s_bar := mul_pos hω hes
  have hcosh_symm : Real.exp δ + Real.exp (-δ) = Real.exp |δ| + Real.exp (-|δ|) := by
    rcases le_total 0 δ with hnn | hnp
    · rw [abs_of_nonneg hnn]
    · rw [abs_of_nonpos hnp]; simp [add_comm]
  have hcosh_diff : ∀ a b : ℝ,
      (Real.exp b + Real.exp (-b)) - (Real.exp a + Real.exp (-a)) =
        (Real.exp b - Real.exp a) * (1 - Real.exp (-(b + a))) := by
    intro a b
    have h1 : Real.exp b * Real.exp (-(b + a)) = Real.exp (-a) := by rw [← Real.exp_add]; ring_nf
    have h2 : Real.exp a * Real.exp (-(b + a)) = Real.exp (-b) := by rw [← Real.exp_add]; ring_nf
    calc
      (Real.exp b + Real.exp (-b)) - (Real.exp a + Real.exp (-a))
          = Real.exp b - Real.exp a - Real.exp b * Real.exp (-(b + a)) +
              Real.exp a * Real.exp (-(b + a)) := by rw [h1, h2]; ring
      _ = (Real.exp b - Real.exp a) * (1 - Real.exp (-(b + a))) := by ring
  have hrew :
      ω * Real.exp (s_bar + δ) + ω * Real.exp (s_bar - δ) =
        (Real.exp |δ| + Real.exp (-|δ|)) * (ω * Real.exp s_bar) := by
    calc
      ω * Real.exp (s_bar + δ) + ω * Real.exp (s_bar - δ)
          = (Real.exp δ + Real.exp (-δ)) * (ω * Real.exp s_bar) := by
              rw [sub_eq_add_neg, Real.exp_add, Real.exp_add]; ring
      _ = (Real.exp |δ| + Real.exp (-|δ|)) * (ω * Real.exp s_bar) := by rw [hcosh_symm]
  have hlow : 2 * ω * Real.exp s_bar ≤ ω * Real.exp (s_bar + δ) + ω * Real.exp (s_bar - δ) := by
    have hd := hcosh_diff 0 |δ|
    simp only [Real.exp_zero, neg_zero, add_zero] at hd
    have he_ge : 1 ≤ Real.exp |δ| := Real.one_le_exp (abs_nonneg δ)
    have he_neg_le : Real.exp (-|δ|) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith [abs_nonneg δ])
    have hge2 : 2 ≤ Real.exp |δ| + Real.exp (-|δ|) := by
      linarith [mul_nonneg (by linarith : 0 ≤ Real.exp |δ| - 1) (by linarith : 0 ≤ 1 - Real.exp (-|δ|))]
    rw [hrew]; nlinarith [mul_le_mul_of_nonneg_right hge2 (le_of_lt hωes)]
  have hhigh :
      ω * Real.exp (s_bar + δ) + ω * Real.exp (s_bar - δ) ≤
        (Real.exp δ_max + Real.exp (-δ_max)) * ω * Real.exp s_bar := by
    have hd := hcosh_diff |δ| δ_max
    have he_le : Real.exp |δ| ≤ Real.exp δ_max := Real.exp_le_exp.mpr hδ_le
    have he_neg : Real.exp (-(δ_max + |δ|)) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith [abs_nonneg δ])
    have hcosh_le : Real.exp |δ| + Real.exp (-|δ|) ≤ Real.exp δ_max + Real.exp (-δ_max) := by
      linarith [mul_nonneg (by linarith : 0 ≤ Real.exp δ_max - Real.exp |δ|)
        (by linarith : 0 ≤ 1 - Real.exp (-(δ_max + |δ|)))]
    rw [hrew]; linarith [mul_le_mul_of_nonneg_right hcosh_le (le_of_lt hωes)]
  have hstrict : Real.exp δ₁ + Real.exp (-δ₁) < Real.exp δ₂ + Real.exp (-δ₂) := by
    have hd := hcosh_diff δ₁ δ₂
    have he_lt : Real.exp δ₁ < Real.exp δ₂ := Real.exp_lt_exp.mpr hδ_lt
    have he_neg_lt : Real.exp (-(δ₂ + δ₁)) < 1 := Real.exp_lt_one_iff.mpr (by linarith)
    linarith [mul_pos (by linarith : 0 < Real.exp δ₂ - Real.exp δ₁)
      (by linarith : 0 < 1 - Real.exp (-(δ₂ + δ₁)))]
  exact ⟨⟨hlow, hhigh⟩, by simp; norm_num, hstrict⟩

/-- **`O(r d)` Rank-`r` Gaussian Cumulant Splatting Monotonic Continuum**: -/
theorem rank_r_gaussian_cumulant_splatting_monotonic_continuum {d : ℕ}
    (ω s_bar : ℝ) (hω : 0 < ω) (lam : Fin d → ℝ) (hlam : ∀ j : Fin d, 0 ≤ lam j)
    (F₁ F₂ : Finset (Fin d)) (hsub : F₁ ⊆ F₂) :
    let S₁ := ∑ j ∈ F₁, lam j
    let S₂ := ∑ j ∈ F₂, lam j
    let S_full := ∑ j : Fin d, lam j
    let Z₀ := 2 * ω * Real.exp s_bar
    let Z₁ := 2 * ω * Real.exp (s_bar + S₁ / 2)
    let Z₂ := 2 * ω * Real.exp (s_bar + S₂ / 2)
    let Z_full := 2 * ω * Real.exp (s_bar + S_full / 2)
    Z₀ ≤ Z₁ ∧ Z₁ ≤ Z₂ ∧ Z₂ ≤ Z_full := by
  dsimp only
  have hS₁_nn : 0 ≤ ∑ j ∈ F₁, lam j := Finset.sum_nonneg (fun j _ => hlam j)
  have hS₁₂ : ∑ j ∈ F₁, lam j ≤ ∑ j ∈ F₂, lam j :=
    Finset.sum_le_sum_of_subset_of_nonneg hsub (fun j _ _ => hlam j)
  have hS₂f : ∑ j ∈ F₂, lam j ≤ ∑ j : Fin d, lam j :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ F₂) (fun j _ _ => hlam j)
  have h2ω : 0 ≤ 2 * ω := by positivity
  exact ⟨mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (by linarith)) h2ω,
    mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (by linarith)) h2ω,
    mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (by linarith)) h2ω⟩

/-! ## 3. Curvature-Adaptive Routing, Rational Adaptive Compute Gate, & Variable-`k` MoE -/

/-- **Curvature-Adaptive Compute Routing Strictly Dominates Uniform Policies**:
Routing fraction `1 - p` of low-curvature tokens (error `ε_smooth ≥ 0`) to a fast branch of cost
`C_fast` and fraction `p` of high-curvature tokens (where fast approximation incurs `Δ_err > 0`) to
an exact branch of cost `C_exact > C_fast` strictly reduces error vs. uniform-fast (`err_adaptive <
err_uniform_fast`) and strictly reduces FLOPs vs. uniform-exact (`cost_adaptive < C_exact`). -/
theorem curvature_adaptive_compute_routing_strict_dominance
    (p C_fast C_exact ε_smooth Δ_err : ℝ)
    (hp_pos : 0 < p) (hp_lt : p < 1)
    (hCe : C_fast < C_exact) (hε_nn : 0 ≤ ε_smooth) (hΔ : 0 < Δ_err) :
    let err_uniform_fast := (1 - p) * ε_smooth + p * (ε_smooth + Δ_err)
    let err_adaptive := (1 - p) * ε_smooth + p * 0
    let cost_adaptive := (1 - p) * C_fast + p * C_exact
    (err_adaptive < err_uniform_fast ∧ err_uniform_fast - err_adaptive = p * (ε_smooth + Δ_err)) ∧
    (C_exact - cost_adaptive = (1 - p) * (C_exact - C_fast) ∧ cost_adaptive < C_exact) := by
  dsimp only
  have hp_err : 0 < p * (ε_smooth + Δ_err) := mul_pos hp_pos (by linarith)
  exact ⟨⟨by linarith, by ring⟩,
    ⟨by ring, by linarith [mul_pos (by linarith : 0 < 1 - p) (by linarith : 0 < C_exact - C_fast)]⟩⟩

/-- **Rational Adaptive Compute Gate Variational Optimality, Monotonicity, & Ball Preservation**:
`g* = δ² / (δ² + λ₁)` uniquely minimizes `(1 - g)² δ² + λ₁ g²` via exact square completion, freezes
converged tokens (`g = 0` at `δ² = 0`), increases strictly when epistemic unfamiliarity `p` lowers
`λ_eff(p) = λ₀ (1 - p)`, and preserves any norm bound `|·| ≤ R`. -/
theorem endogenous_compute_gate_monotonicity_and_selective_jfb_contraction
    (δ_sq lam₁ lam₂ lam₀ p₁ p₂ h_cur h_jfb R g : ℝ)
    (hδ : 0 < δ_sq) (hlam₁ : 0 < lam₁) (hlam₁₂ : lam₁ < lam₂)
    (hlam₀ : 0 < lam₀) (hp₁₂ : p₁ < p₂) (hp₂ : p₂ < 1)
    (hc : |h_cur| ≤ R) (hj : |h_jfb| ≤ R) :
    let gate : ℝ → ℝ → ℝ := fun d l => d / (d + l)
    let g₁ := gate δ_sq lam₁
    let lam_eff : ℝ → ℝ := fun p => lam₀ * (1 - p)
    ((1 - g) ^ 2 * δ_sq + lam₁ * g ^ 2 =
      (lam₁ * δ_sq) / (δ_sq + lam₁) + (δ_sq + lam₁) * (g - g₁) ^ 2) ∧
    (gate 0 lam₁ = 0 ∧ 0 < g₁ ∧ g₁ < 1 ∧ gate δ_sq lam₂ < gate δ_sq lam₁) ∧
    (gate δ_sq (lam_eff p₁) < gate δ_sq (lam_eff p₂)) ∧
    (|(1 - g₁) * h_cur + g₁ * h_jfb| ≤ R) := by
  dsimp only
  have hden1 : 0 < δ_sq + lam₁ := by linarith
  have hden1_ne : δ_sq + lam₁ ≠ 0 := ne_of_gt hden1
  have hvar :
      (1 - g) ^ 2 * δ_sq + lam₁ * g ^ 2 =
        (lam₁ * δ_sq) / (δ_sq + lam₁) + (δ_sq + lam₁) * (g - δ_sq / (δ_sq + lam₁)) ^ 2 := by
    field_simp [hden1_ne]; ring
  have hg1_pos : 0 < δ_sq / (δ_sq + lam₁) := div_pos hδ hden1
  have hg1_lt1 : δ_sq / (δ_sq + lam₁) < 1 := (div_lt_one hden1).mpr (by linarith)
  have hleff2_pos : 0 < lam₀ * (1 - p₂) := mul_pos hlam₀ (by linarith)
  have hleff_lt : lam₀ * (1 - p₂) < lam₀ * (1 - p₁) := mul_lt_mul_of_pos_left (by linarith) hlam₀
  refine ⟨hvar, ⟨by simp, hg1_pos, hg1_lt1, div_lt_div_of_pos_left hδ hden1 (by linarith)⟩,
    div_lt_div_of_pos_left hδ (by linarith [hleff2_pos]) (by linarith [hleff_lt]), ?_⟩
  have h1mg : 0 ≤ 1 - δ_sq / (δ_sq + lam₁) := by linarith
  have hg1_nn : 0 ≤ δ_sq / (δ_sq + lam₁) := le_of_lt hg1_pos
  calc
    |(1 - δ_sq / (δ_sq + lam₁)) * h_cur + (δ_sq / (δ_sq + lam₁)) * h_jfb|
        ≤ |(1 - δ_sq / (δ_sq + lam₁)) * h_cur| + |(δ_sq / (δ_sq + lam₁)) * h_jfb| := abs_add_le _ _
    _ = (1 - δ_sq / (δ_sq + lam₁)) * |h_cur| + (δ_sq / (δ_sq + lam₁)) * |h_jfb| := by
          rw [abs_mul, abs_mul, abs_of_nonneg h1mg, abs_of_nonneg hg1_nn]
    _ ≤ (1 - δ_sq / (δ_sq + lam₁)) * R + (δ_sq / (δ_sq + lam₁)) * R :=
          add_le_add (mul_le_mul_of_nonneg_left hc h1mg) (mul_le_mul_of_nonneg_left hj hg1_nn)
    _ = R := by ring

/-- **Variational Marginal Utility Optimality of Boltzmann-Threshold Variable-`k` MoE**: -/
theorem variational_moe_marginal_utility_selects_boltzmann_threshold_experts {E : ℕ}
    (p a : Fin E → ℝ) (τ_C : ℝ)
    (ha₀ : ∀ e : Fin E, 0 ≤ a e) (ha₁ : ∀ e : Fin E, a e ≤ 1) :
    let a_star : Fin E → ℝ := fun e => if τ_C ≤ p e then 1 else 0
    (∑ e : Fin E, a e * (p e - τ_C)) ≤ ∑ e : Fin E, a_star e * (p e - τ_C) := by
  dsimp only
  apply Finset.sum_le_sum
  intro e _
  have h0 := ha₀ e
  have h1 := ha₁ e
  by_cases h : τ_C ≤ p e
  · simp only [h, ↓reduceIte, one_mul]; nlinarith
  · simp only [h, ↓reduceIte, zero_mul]; nlinarith

end

end Conserver
