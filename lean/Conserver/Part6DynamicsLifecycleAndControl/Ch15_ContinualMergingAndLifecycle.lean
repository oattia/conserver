import Conserver.Part6DynamicsLifecycleAndControl.Ch14A_SpectralWaterFillingAndGaugeMuon

/-!
# Continual Learning, `OrthoMerge`, Model Growth, & Rank-Compression Plasticity

**Monograph Alignment**: Chapter 15 (*Lifelong Consolidation, Model Merging, Zero-Jump Growth, and Plasticity Renewal*,
`ch15_continual_and_merging.tex`, §15.1–§15.6)
**Python Counterpart**: `conserver/continual_and_growth.py` (`nullspace_sleep_`,
`diagnose_plasticity`, `widen_model_2x`) &
`conserver/distributed_and_robustness.py` (`orthomerge_transport_and_interpolate`,
`cauchy_weiszfeld_robust_mean`, `fit_stiefel_port_bridge`)

## Pedagogical Overview
How does a learning system acquire new knowledge continually, merge forks, unlearn prohibited facts,
expand capacity, and avoid rank saturation across an open-ended lifecycle?
1. **Wake–Sleep Nullspace Consolidation, Post-NS `PI-Muon`, & Machine Unlearning**:
   Pre-Newton–Schulz gradient projection breaks orthogonality even for unit-norm inputs (`-42/125 < 0`),
   whereas post-NS `piHalfSpaceProject` and under-saturated multi-layer nullspace sleep
   (`W - η G P_⊥`) preserve prior key–value mappings, pair with `O(d)`-equivariant Cauchy–Weiszfeld
   IRLS aggregation, and support targeted nullspace unlearning.
2. **Superposition Interference & Rank-Compression Plasticity Reset**:
   Overcomplete frames `F > d` incur unavoidable Welch interference `F(F - d)/d > 0`, and sequential
   nullspace sleep eventually saturates all `d` modes (`P_senescent = 0`); distilling onto an active
   rank-`r*` subspace (`r* < d`) restores `d - r* > 0` orthogonal dimensions of fresh plasticity.
3. **Geodesic `OrthoMerge`, Wreath MoE Merging, Distillation, Port Bridges, & Isometric Growth**:
   Euclidean weight averaging collapses under `O(d)` gauge drift, `S_K` MoE permutations, and at the
   `θ = π` antipode; Procrustes/Lie `OrthoMerge`, logit/Gram distillation, closed-form `R_B R_Aᵀ`
   port bridges, and `1/√2 ± Δ_anti` nullspace expansion achieve zero-defect model composition and growth.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Post-NS `PI-Muon`, Wake–Sleep Consolidation, Unlearning, & Cauchy IRLS -/

/-- One step of cubic Newton–Schulz on `2×2` diagonal singular values. -/
def cubicNewtonSchulzDiag2 (x : Fin 2 → ℝ) : Fin 2 → ℝ :=
  fun i => (3 / 2 : ℝ) * x i - (1 / 2 : ℝ) * (x i) ^ 3

/-- **Pre-`NS` Projection Failure Inside the Unit Frobenius Basin vs. `Post-NS PI-Muon` Non-Forgetting**:
Even for a unit-norm gradient `g_B_perp = ![4/5, -3/5]` (`normSq = 1`, strictly inside the `[0, 1]`
Newton–Schulz convergence basin) orthogonal to `g_A2 = ![3, 4]`, cubic Newton–Schulz rotates it into
a negative inner product `-42 / 125 < 0`, whereas applying `piHalfSpaceProject` *after* polar
retraction guarantees `0 ≤ ⟨piHalfSpaceProject U G_A, G_A⟩`. -/
theorem cubic_newton_schulz_breaks_pre_projection_vs_post_ns_pi_muon_nonforgetting
    {d : ℕ} (U G_A W_orth : Fin d → ℝ) (hGA : G_A ≠ 0) (horth : dotProduct G_A W_orth = 0) :
    let g_B_perp : Fin 2 → ℝ := ![(4 / 5 : ℝ), -(3 / 5 : ℝ)]
    let g_A2 : Fin 2 → ℝ := ![(3 : ℝ), 4]
    normSq g_B_perp = 1 ∧
    dotProduct g_B_perp g_A2 = 0 ∧
    dotProduct (cubicNewtonSchulzDiag2 g_B_perp) g_A2 = -(42 / 125 : ℝ) ∧
    dotProduct (cubicNewtonSchulzDiag2 g_B_perp) g_A2 < 0 ∧
    0 ≤ dotProduct (piHalfSpaceProject U G_A) G_A ∧
    dotProduct (piHalfSpaceProject U G_A) W_orth = dotProduct U W_orth := by
  intro g_B_perp g_A2
  have hnorm1 : normSq g_B_perp = 1 := by
    simp [g_B_perp, normSq, Fin.sum_univ_two]; norm_num
  have hpre0 : dotProduct g_B_perp g_A2 = 0 := by
    simp [g_B_perp, g_A2, dotProduct, Fin.sum_univ_two]; norm_num
  have hns_val : dotProduct (cubicNewtonSchulzDiag2 g_B_perp) g_A2 = -(42 / 125 : ℝ) := by
    simp only [g_B_perp, g_A2, cubicNewtonSchulzDiag2, dotProduct, Fin.sum_univ_two,
      Matrix.cons_val_zero, Matrix.cons_val_one]
    norm_num
  have hGA_ne : normSq G_A ≠ 0 :=
    ne_of_gt (lt_of_le_of_ne (normSq_nonneg G_A) (Ne.symm ((normSq_eq_zero_iff G_A).not.mpr hGA)))
  have hpost_nonneg : 0 ≤ dotProduct (piHalfSpaceProject U G_A) G_A := by
    unfold piHalfSpaceProject
    split_ifs with hlt
    · rw [sub_dotProduct, smul_dotProduct, ← normSq_eq_dotProduct, smul_eq_mul,
        div_mul_cancel₀ _ hGA_ne, sub_self]
    · exact not_lt.mp hlt
  have hpost_orth : dotProduct (piHalfSpaceProject U G_A) W_orth = dotProduct U W_orth := by
    unfold piHalfSpaceProject
    split_ifs with hlt
    · rw [sub_dotProduct, smul_dotProduct, horth, smul_eq_mul, mul_zero, sub_zero]
    · rfl
  exact ⟨hnorm1, hpre0, hns_val, by linarith [hns_val], hpost_nonneg, hpost_orth⟩

/-- **Under-Saturated Wake–Sleep Nullspace Consolidation & Lossless KV Eviction**:
When `P_perp` annihilates prior keys (`P_perp * K_oldᵀ = 0`) and `N_new ≤ rank(P_perp)` new keys
have nonsingular projected Gram `K_new * P_perp * K_newᵀ`, the nullspace update absorbs `(K_new, V_new)`
with zero residual while leaving `W_sleep * K_oldᵀ = V_oldᵀ` untouched. -/
theorem wake_sleep_continual_consolidation_zero_forgetting_and_kv_eviction
    {d N_old N_new : ℕ}
    (W₀ P_perp : Matrix (Fin d) (Fin d) ℝ)
    (K_old V_old : Matrix (Fin N_old) (Fin d) ℝ)
    (K_new V_new : Matrix (Fin N_new) (Fin d) ℝ)
    (hold : W₀ * K_oldᵀ = V_oldᵀ)
    (hnull : P_perp * K_oldᵀ = 0)
    (hGram : IsUnit (K_new * P_perp * K_newᵀ).det) :
    let E_new := V_newᵀ - W₀ * K_newᵀ
    let G_proj := K_new * P_perp * K_newᵀ
    let W_sleep := W₀ + E_new * G_proj⁻¹ * K_new * P_perp
    (W_sleep * K_oldᵀ = V_oldᵀ) ∧
    (W_sleep * K_newᵀ = V_newᵀ) ∧
    (V_newᵀ - W_sleep * K_newᵀ = 0) := by
  dsimp only
  set E_new := V_newᵀ - W₀ * K_newᵀ
  set G_proj := K_new * P_perp * K_newᵀ
  have hG_inv : G_proj⁻¹ * G_proj = 1 := Matrix.nonsing_inv_mul G_proj hGram
  have hsleep_new : (W₀ + E_new * G_proj⁻¹ * K_new * P_perp) * K_newᵀ = V_newᵀ := by
    rw [Matrix.add_mul]
    have hproj : (E_new * G_proj⁻¹ * K_new * P_perp) * K_newᵀ = E_new := by
      calc
        (E_new * G_proj⁻¹ * K_new * P_perp) * K_newᵀ
            = E_new * (G_proj⁻¹ * (K_new * P_perp * K_newᵀ)) := by simp [Matrix.mul_assoc]
        _ = E_new * (G_proj⁻¹ * G_proj) := rfl
        _ = E_new * (1 : Matrix (Fin N_new) (Fin N_new) ℝ) := by rw [hG_inv]
        _ = E_new := Matrix.mul_one _
    rw [hproj]; dsimp [E_new]; abel
  refine ⟨?_, hsleep_new, by rw [hsleep_new, sub_self]⟩
  rw [Matrix.add_mul]
  have hzero : (E_new * G_proj⁻¹ * K_new * P_perp) * K_oldᵀ = 0 := by
    calc
      (E_new * G_proj⁻¹ * K_new * P_perp) * K_oldᵀ
          = (E_new * G_proj⁻¹ * K_new) * (P_perp * K_oldᵀ) := by simp [Matrix.mul_assoc]
      _ = (E_new * G_proj⁻¹ * K_new) * (0 : Matrix (Fin d) (Fin N_old) ℝ) := by rw [hnull]
      _ = 0 := Matrix.mul_zero _
  rw [hzero, add_zero, hold]

/-- Specification of one nonlinear `Conserver` block (`act`, `W_down`, `combine`) paired with its
nullspace-projected sleep update `(G, P_perp, η)`. -/
structure SleepBlockSpec (d m : ℕ) where
  act : (Fin d → ℝ) → (Fin m → ℝ)
  W_down : Matrix (Fin d) (Fin m) ℝ
  combine : (Fin d → ℝ) → (Fin d → ℝ) → (Fin d → ℝ)
  G : Matrix (Fin d) (Fin m) ℝ
  P_perp : Matrix (Fin m) (Fin m) ℝ
  η : ℝ

/-- Single-block forward evaluation before nullspace sleep. -/
def SleepBlockSpec.evalPre {d m : ℕ} (b : SleepBlockSpec d m) (h : Fin d → ℝ) : Fin d → ℝ :=
  b.combine h (b.W_down *ᵥ b.act h)

/-- Single-block forward evaluation after nullspace-projected sleep `W_down - η • (G * P_perp)`. -/
def SleepBlockSpec.evalPost {d m : ℕ} (b : SleepBlockSpec d m) (h : Fin d → ℝ) : Fin d → ℝ :=
  b.combine h ((b.W_down - b.η • (b.G * b.P_perp)) *ᵥ b.act h)

/-- Inductive anchor-nullspace condition along a multi-layer nonlinear stack `List (SleepBlockSpec d m)`. -/
def AllAnchorsInNullspace {d m : ℕ} : List (SleepBlockSpec d m) → (Fin d → ℝ) → Prop
  | [], _ => True
  | b :: bs, h => b.P_perp *ᵥ b.act h = 0 ∧ AllAnchorsInNullspace bs (b.evalPre h)

/-- **Multi-Layer Nonlinear Nullspace-Projected Gradient Sleep Exact Invariance & Frobenius Descent**:
1. Across an arbitrary-depth `L`-layer nonlinear stack `blocks : List (SleepBlockSpec d m)` (with
   arbitrary nonlinear gate/activation `act` and carrier merger `combine` such as `tangentPiSplit`),
   simultaneously updating **all** `L` write-down matrices `W_down_l ← W_down_l - η_l • (G_l * P_perp_l)`
   leaves the end-to-end multi-layer trajectory identically unchanged whenever each layer's anchor
   hidden activation lies in `ker(P_perp_l)`.
2. For any symmetric idempotent projector `P_perp`, the projected matrix update `G * P_perp` has
   nonnegative Frobenius inner product `frobInner G (G * P_perp) = frobNormSq (G * P_perp) ≥ 0`. -/
theorem multilayer_nullspace_projected_gradient_sleep_exact_invariance_and_descent {d m : ℕ}
    (blocks : List (SleepBlockSpec d m)) (h₀ : Fin d → ℝ)
    (hall_null : AllAnchorsInNullspace blocks h₀)
    (G : Matrix (Fin d) (Fin m) ℝ) (P_perp : Matrix (Fin m) (Fin m) ℝ)
    (hSym : P_perpᵀ = P_perp) (hIdem : P_perp * P_perp = P_perp) :
    (blocks.foldl (fun h b => b.evalPost h) h₀ = blocks.foldl (fun h b => b.evalPre h) h₀) ∧
    (frobInner G (G * P_perp) = frobNormSq (G * P_perp) ∧ 0 ≤ frobNormSq (G * P_perp)) := by
  have hstack : ∀ (bs : List (SleepBlockSpec d m)) (h : Fin d → ℝ),
      AllAnchorsInNullspace bs h →
      bs.foldl (fun x b => b.evalPost x) h = bs.foldl (fun x b => b.evalPre x) h := by
    intro bs
    induction bs with
    | nil => intro h _; rfl
    | cons b rest ih =>
        intro h ⟨hb0, hrest⟩
        have hstep : b.evalPost h = b.evalPre h := by
          unfold SleepBlockSpec.evalPost SleepBlockSpec.evalPre
          rw [Matrix.sub_mulVec, Matrix.smul_mulVec, ← Matrix.mulVec_mulVec, hb0,
              Matrix.mulVec_zero, smul_zero, sub_zero]
        simp only [List.foldl_cons, hstep]
        exact ih (b.evalPre h) hrest
  refine ⟨hstack blocks h₀ hall_null, ?_,
    Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _⟩
  have hfrob_tr : ∀ A B : Matrix (Fin d) (Fin m) ℝ, frobInner A B = Matrix.trace (Aᵀ * B) := by
    intro A B
    simp only [frobInner, Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]
    exact Finset.sum_comm
  rw [hfrob_tr, frobNormSq_eq_trace_transpose_mul]
  calc Matrix.trace (Gᵀ * (G * P_perp))
      = Matrix.trace (Gᵀ * (G * (P_perp * P_perp))) := by rw [hIdem]
    _ = Matrix.trace ((Gᵀ * G * P_perp) * P_perp) := by simp [Matrix.mul_assoc]
    _ = Matrix.trace (P_perp * (Gᵀ * G * P_perp)) := Matrix.trace_mul_comm _ P_perp
    _ = Matrix.trace (P_perpᵀ * (Gᵀ * G * P_perp)) := by rw [hSym]
    _ = Matrix.trace ((G * P_perp)ᵀ * (G * P_perp)) := by
          simp [Matrix.transpose_mul, Matrix.mul_assoc]

/-- **Covariant Nullspace Machine Unlearning on Retain-Orthogonal Subspaces**
(under-saturated regime `N_fgt ≤ rank(P_perp)` where `K_fgt * P_perp * K_fgtᵀ` is nonsingular): -/
theorem covariant_nullspace_machine_unlearning_zero_collateral_damage
    {d N_ret N_fgt : ℕ}
    (W P_perp : Matrix (Fin d) (Fin d) ℝ)
    (K_ret : Matrix (Fin N_ret) (Fin d) ℝ)
    (K_fgt V_neutral : Matrix (Fin N_fgt) (Fin d) ℝ)
    (hnull : P_perp * K_retᵀ = 0)
    (hGram : IsUnit (K_fgt * P_perp * K_fgtᵀ).det) :
    let h_ret := W * K_retᵀ
    let G_fgt := K_fgt * P_perp * K_fgtᵀ
    let W_unlearn := W + (V_neutralᵀ - W * K_fgtᵀ) * G_fgt⁻¹ * K_fgt * P_perp
    (W_unlearn * K_fgtᵀ = V_neutralᵀ) ∧
    (W_unlearn * K_retᵀ = h_ret) := by
  have h := wake_sleep_continual_consolidation_zero_forgetting_and_kv_eviction
    W P_perp K_ret (W * K_retᵀ)ᵀ K_fgt V_neutral (by simp) hnull hGram
  exact ⟨h.2.1, by simpa using h.1⟩

/-- One step of Lorentzian / Cauchy–Weiszfeld IRLS (`w_i = 1 / (1 + ‖v_i - μ‖² / τ²)`). -/
def cauchyIrlsStep {m d : ℕ}
    (V : Fin m → (Fin d → ℝ)) (μ : Fin d → ℝ) (τ : ℝ) : Fin d → ℝ :=
  let w : Fin m → ℝ := fun i => 1 / (1 + normSq (V i - μ) / (τ ^ 2))
  let W_sum : ℝ := ∑ i : Fin m, w i
  fun k => (∑ i : Fin m, w i * V i k) / W_sum

/-- Exact median of 3 real numbers. -/
def median3 (a b c : ℝ) : ℝ := max (min a b) (min (max a b) c)

/-- **`O(d)`-Equivariant Cauchy–Weiszfeld IRLS, Outlier Weight Decay, & Coordinate-Median Breakage**:
For `1 ≤ m` workers and scale `τ > 0`, Cauchy–Weiszfeld IRLS has strictly positive weight sum
`W_sum > 0`, attenuates outlier weights strictly below `τ² / ‖V_i - μ‖₂²`, and commutes identically
with every `R ∈ O(d)`, whereas coordinatewise median breaks `SO(2)` equivariance. -/
theorem cauchy_weiszfeld_irls_orthogonal_equivariance_vs_coord_median_breakage {m d : ℕ}
    (hm : 1 ≤ m) (R : Matrix (Fin d) (Fin d) ℝ) (hR : Rᵀ * R = 1)
    (V : Fin m → (Fin d → ℝ)) (μ : Fin d → ℝ) (τ : ℝ) (hτ : 0 < τ)
    (i₀ : Fin m) (hvi : 0 < normSq (V i₀ - μ)) :
    let w : Fin m → ℝ := fun i => 1 / (1 + normSq (V i - μ) / (τ ^ 2))
    (0 < ∑ i : Fin m, w i ∧ w i₀ < τ ^ 2 / normSq (V i₀ - μ)) ∧
    (cauchyIrlsStep (fun i => R *ᵥ V i) (R *ᵥ μ) τ = R *ᵥ cauchyIrlsStep V μ τ) ∧
    (let R2 : Matrix (Fin 2) (Fin 2) ℝ := !![(3 / 5 : ℝ), (4 / 5 : ℝ); -(4 / 5 : ℝ), (3 / 5 : ℝ)]
     let v0 : Fin 2 → ℝ := ![1, 0]
     let v1 : Fin 2 → ℝ := ![0, 1]
     let v2 : Fin 2 → ℝ := ![0, 0]
     let med_raw : Fin 2 → ℝ := fun k => median3 (v0 k) (v1 k) (v2 k)
     let med_rot : Fin 2 → ℝ := fun k => median3 ((R2 *ᵥ v0) k) ((R2 *ᵥ v1) k) ((R2 *ᵥ v2) k)
     R2ᵀ * R2 = 1 ∧ med_rot 0 ≠ (R2 *ᵥ med_raw) 0) := by
  dsimp only
  have : Nonempty (Fin m) := Fin.pos_iff_nonempty.mp (lt_of_lt_of_le zero_lt_one hm)
  have hτ2 : 0 < τ ^ 2 := pow_pos hτ 2
  have hw_pos : ∀ i : Fin m, 0 < 1 / (1 + normSq (V i - μ) / (τ ^ 2)) := fun i =>
    div_pos one_pos (by linarith [div_nonneg (normSq_nonneg (V i - μ)) (le_of_lt hτ2)])
  have hw_sum_pos : 0 < ∑ i : Fin m, (1 / (1 + normSq (V i - μ) / (τ ^ 2))) :=
    Finset.sum_pos (fun i _ => hw_pos i) Finset.univ_nonempty
  have hw_decay : 1 / (1 + normSq (V i₀ - μ) / (τ ^ 2)) < τ ^ 2 / normSq (V i₀ - μ) := by
    have hden_pos : 0 < 1 + normSq (V i₀ - μ) / (τ ^ 2) :=
      by linarith [div_pos hvi hτ2]
    rw [div_lt_div_iff₀ hden_pos hvi]
    have hrhs : τ ^ 2 * (1 + normSq (V i₀ - μ) / (τ ^ 2)) = τ ^ 2 + normSq (V i₀ - μ) := by
      field_simp [ne_of_gt hτ2]
    linarith
  refine ⟨⟨hw_sum_pos, hw_decay⟩, ?_, ?_⟩
  · unfold cauchyIrlsStep; dsimp only
    have hw_eq : ∀ i : Fin m,
        (1 / (1 + normSq (R *ᵥ V i - R *ᵥ μ) / (τ ^ 2))) =
          (1 / (1 + normSq (V i - μ) / (τ ^ 2))) := fun i => by
      rw [← Matrix.mulVec_sub R (V i) μ, normSq_orthogonal_invariant R hR]
    simp_rw [hw_eq]
    set w : Fin m → ℝ := fun i => 1 / (1 + normSq (V i - μ) / (τ ^ 2))
    set W_sum : ℝ := ∑ i : Fin m, w i
    ext r; simp only [Matrix.mulVec, dotProduct]
    calc
      (∑ i : Fin m, w i * (∑ s : Fin d, R r s * V i s)) / W_sum
          = (∑ i : Fin m, ∑ s : Fin d, R r s * (w i * V i s)) / W_sum := by
              congr 1; refine Finset.sum_congr rfl fun i _ => ?_
              rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun _ _ => by ring
      _ = (∑ s : Fin d, R r s * (∑ i : Fin m, w i * V i s)) / W_sum := by
              rw [Finset.sum_comm]; congr 1
              refine Finset.sum_congr rfl fun s _ => (Finset.mul_sum _ _ _).symm
      _ = ∑ s : Fin d, R r s * ((∑ i : Fin m, w i * V i s) / W_sum) := by
              rw [Finset.sum_div]; refine Finset.sum_congr rfl fun _ _ => mul_div_assoc _ _ _
  · refine ⟨?_, ?_⟩
    · ext i j; fin_cases i <;> fin_cases j <;>
        simp [Matrix.mul_apply, Fin.sum_univ_two] <;> norm_num
    · simp [median3, Matrix.mulVec, dotProduct, Fin.sum_univ_two]; norm_num

/-! ## 2. Superposition Welch Bound & Rank-Compression Plasticity Reset -/

/-- **Superposition Overcomplete Welch-Frame Interference Inequality**: -/
theorem superposition_overcomplete_frame_interference_inequality {d : ℕ}
    (hd : 1 ≤ d) (F : ℝ) (lam : Fin d → ℝ)
    (hF_gt : (d : ℝ) < F) (htrace : ∑ k : Fin d, lam k = F) :
    let total_gram_sq := ∑ k : Fin d, (lam k) ^ 2
    let off_diag_interference := total_gram_sq - F
    (F ^ 2 / (d : ℝ) ≤ total_gram_sq) ∧
    (F * (F - (d : ℝ)) / (d : ℝ) ≤ off_diag_interference ∧ 0 < off_diag_interference) := by
  dsimp only
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le zero_lt_one hd)
  have hd_ne : (d : ℝ) ≠ 0 := ne_of_gt hd_pos
  have hF_pos : 0 < F := lt_trans hd_pos hF_gt
  have hvar_nn : 0 ≤ ∑ k : Fin d, (lam k - F / (d : ℝ)) ^ 2 :=
    Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hexp : ∑ k : Fin d, (lam k - F / (d : ℝ)) ^ 2 = (∑ k : Fin d, (lam k) ^ 2) - F ^ 2 / (d : ℝ) := by
    have h1 :
        ∑ k : Fin d, (lam k - F / (d : ℝ)) ^ 2 =
          (∑ k : Fin d, (lam k) ^ 2) - 2 * (F / (d : ℝ)) * (∑ k : Fin d, lam k) +
            ∑ _k : Fin d, (F / (d : ℝ)) ^ 2 := by
      simp only [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun _ _ => by ring
    rw [h1, htrace, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hd_ne]; ring
  have hge : F ^ 2 / (d : ℝ) ≤ ∑ k : Fin d, (lam k) ^ 2 := by linarith
  have hoff_ge : F * (F - (d : ℝ)) / (d : ℝ) ≤ (∑ k : Fin d, (lam k) ^ 2) - F := by
    linarith [show F ^ 2 / (d : ℝ) - F = F * (F - (d : ℝ)) / (d : ℝ) by field_simp [hd_ne]]
  have hoff_pos : 0 < F * (F - (d : ℝ)) / (d : ℝ) := div_pos (mul_pos hF_pos (by linarith)) hd_pos
  exact ⟨hge, hoff_ge, lt_of_lt_of_le hoff_pos hoff_ge⟩

/-- **Rank-Compression Plasticity Reset Over Arbitrary Fiber Dimension `d`**
(`diagnose_plasticity` in `conserver/continual_and_growth.py`):
Given an orthonormal basis `u : Fin d → Fin d → ℝ` (`∑_k u_k u_kᵀ = I_d`), occupying all `d` modes
annihilates the nullspace projector (`P_senescent = 0`, `trace = 0`), whereas distilling/compressing
onto an active subset `S_act : Finset (Fin d)` of rank `S_act.card < d` yields an orthogonal
projector `P_reborn = I_d - ∑_{k ∈ S_act} u_k u_kᵀ` of trace `d - S_act.card > 0` that preserves
every freed basis direction `j_free ∉ S_act` (`P_reborn *ᵥ u j_free = u j_free`, `normSq = 1`). -/
theorem phoenix_generational_reset_rank_compression_restores_nullspace_plasticity {d : ℕ}
    (u : Fin d → Fin d → ℝ)
    (hOrthonorm : ∀ i j : Fin d, dotProduct (u i) (u j) = if i = j then 1 else 0)
    (hComplete : (∑ k : Fin d, Matrix.vecMulVec (u k) (u k)) = 1)
    (S_act : Finset (Fin d)) (j_free : Fin d)
    (hj_free : j_free ∉ S_act) :
    let P_senescent : Matrix (Fin d) (Fin d) ℝ :=
      1 - ∑ k : Fin d, Matrix.vecMulVec (u k) (u k)
    let P_reborn : Matrix (Fin d) (Fin d) ℝ :=
      1 - ∑ k ∈ S_act, Matrix.vecMulVec (u k) (u k)
    (P_senescent = 0 ∧ (∀ g : Fin d → ℝ, P_senescent *ᵥ g = 0) ∧ Matrix.trace P_senescent = 0) ∧
    (S_act.card < d ∧
      0 < Matrix.trace P_reborn ∧
      Matrix.trace P_reborn = (d : ℝ) - (S_act.card : ℝ) ∧
      P_reborn *ᵥ (u j_free) = u j_free ∧
      normSq (P_reborn *ᵥ (u j_free)) = 1) := by
  dsimp only
  have hcard_lt : S_act.card < d := by
    have hlt := Finset.card_lt_card
      (Finset.ssubset_iff_subset_ne.mpr ⟨Finset.subset_univ S_act,
        fun heq => hj_free (heq ▸ Finset.mem_univ j_free)⟩)
    simpa [Fintype.card_fin] using hlt
  have hPsen : (1 : Matrix (Fin d) (Fin d) ℝ) - ∑ k : Fin d, Matrix.vecMulVec (u k) (u k) = 0 := by
    rw [hComplete, sub_self]
  have htr_rank1 : ∀ k : Fin d, Matrix.trace (Matrix.vecMulVec (u k) (u k)) = 1 := by
    intro k
    have hkk : dotProduct (u k) (u k) = 1 := by simpa using hOrthonorm k k
    simpa [Matrix.trace, Matrix.diag, Matrix.vecMulVec_apply, dotProduct] using hkk
  have htr_reborn :
      Matrix.trace ((1 : Matrix (Fin d) (Fin d) ℝ) - ∑ k ∈ S_act, Matrix.vecMulVec (u k) (u k)) =
        (d : ℝ) - (S_act.card : ℝ) := by
    rw [Matrix.trace_sub, Matrix.trace_one, Fintype.card_fin]
    have htr_sum :
        Matrix.trace (∑ k ∈ S_act, Matrix.vecMulVec (u k) (u k)) = (S_act.card : ℝ) := by
      unfold Matrix.trace Matrix.diag
      simp only [Matrix.sum_apply]
      rw [Finset.sum_comm]
      have h1 : ∀ k ∈ S_act, (∑ i : Fin d, Matrix.vecMulVec (u k) (u k) i i) = 1 :=
        fun k _ => htr_rank1 k
      rw [Finset.sum_congr rfl h1, Finset.sum_const, nsmul_eq_mul, mul_one]
    rw [htr_sum]
  have hact_zero :
      (∑ k ∈ S_act, Matrix.vecMulVec (u k) (u k)) *ᵥ (u j_free) = 0 := by
    ext r
    simp only [Matrix.mulVec, dotProduct, Matrix.sum_apply, Matrix.vecMulVec_apply,
      Finset.sum_mul, Pi.zero_apply]
    rw [Finset.sum_comm]
    have hinner : ∀ k ∈ S_act, ∑ c : Fin d, u k r * u k c * u j_free c = 0 := by
      intro k hk
      have hkj : k ≠ j_free := fun h => hj_free (h ▸ hk)
      have hdot0 : dotProduct (u k) (u j_free) = 0 := by simpa [hkj] using hOrthonorm k j_free
      calc
        (∑ c : Fin d, u k r * u k c * u j_free c)
            = u k r * dotProduct (u k) (u j_free) := by
                unfold dotProduct; rw [Finset.mul_sum]
                refine Finset.sum_congr rfl fun _ _ => by ring
        _ = 0 := by rw [hdot0, mul_zero]
    exact Finset.sum_eq_zero hinner
  have hPreb_u :
      ((1 : Matrix (Fin d) (Fin d) ℝ) - ∑ k ∈ S_act, Matrix.vecMulVec (u k) (u k)) *ᵥ (u j_free) =
        u j_free := by
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, hact_zero, sub_zero]
  have hnorm_u : normSq (u j_free) = 1 := by
    rw [normSq_eq_dotProduct]; simpa using hOrthonorm j_free j_free
  refine ⟨⟨hPsen, fun g => by rw [hPsen, Matrix.zero_mulVec], by rw [hPsen, Matrix.trace_zero]⟩,
    ⟨hcard_lt, ?_, htr_reborn, hPreb_u, by rw [hPreb_u, hnorm_u]⟩⟩
  rw [htr_reborn]
  have hcast : (S_act.card : ℝ) < (d : ℝ) := Nat.cast_lt.mpr hcard_lt
  linarith

/-! ## 3. `OrthoMerge`, Wreath MoE Merging, Distillation, Port Bridges, & Isometric Growth -/

/-- **Unshared `g = 1` Gauge-Drift Merge Collapse vs. Procrustes Transport**: -/
theorem unshared_gauge_merge_collapse_vs_procrustes_transport (θ : ℝ) (x : Fin 2 → ℝ) :
    let Q := gaugeRot2D θ
    let W1_A : Matrix (Fin 2) (Fin 2) ℝ := 1
    let W2_A : Matrix (Fin 2) (Fin 2) ℝ := 1
    let W1_B := Q
    let W2_B := Q.transpose
    let W_naive := ((1 / 2 : ℝ) • (W2_A + W2_B)) * ((1 / 2 : ℝ) • (W1_A + W1_B))
    let W1_B_aligned := Q.transpose * W1_B
    let W2_B_aligned := W2_B * Q
    let W_aligned_merge :=
      ((1 / 2 : ℝ) • (W2_A + W2_B_aligned)) * ((1 / 2 : ℝ) • (W1_A + W1_B_aligned))
    (W2_A * W1_A).mulVec x = x ∧
    (W2_B * W1_B).mulVec x = x ∧
    W_naive.mulVec x = ((1 + Real.cos θ) / 2) • x ∧
    (((1 / 2 : ℝ) • (W2_A + (gaugeRot2D Real.pi).transpose)) *
      ((1 / 2 : ℝ) • (W1_A + gaugeRot2D Real.pi))).mulVec x = 0 ∧
    (W2_B_aligned * W1_B_aligned).mulVec x = x ∧
    W_aligned_merge.mulVec x = x := by
  intro Q W1_A W2_A W1_B W2_B W_naive W1_B_aligned W2_B_aligned W_aligned_merge
  have hQtQ : ∀ φ : ℝ, (gaugeRot2D φ).transpose * gaugeRot2D φ = 1 := fun φ => by
    ext i j; fin_cases i <;> fin_cases j <;>
      simp [gaugeRot2D, ropeMat2, Matrix.mul_apply, Fin.sum_univ_two]
    · linarith [Real.sin_sq_add_cos_sq φ]
    · ring
    · ring
    · linarith [Real.sin_sq_add_cos_sq φ]
  have hnaive_mat : ∀ φ : ℝ,
      (((1 / 2 : ℝ) • (W2_A + (gaugeRot2D φ).transpose)) *
        ((1 / 2 : ℝ) • (W1_A + gaugeRot2D φ))) =
      ((1 + Real.cos φ) / 2) • (1 : Matrix (Fin 2) (Fin 2) ℝ) := fun φ => by
    ext i j; fin_cases i <;> fin_cases j <;>
      simp [W1_A, W2_A, gaugeRot2D, ropeMat2, Matrix.mul_apply, Fin.sum_univ_two]
    · linarith [Real.sin_sq_add_cos_sq φ]
    · ring
    · ring
    · linarith [Real.sin_sq_add_cos_sq φ]
  have hB1_id : W1_B_aligned = 1 := hQtQ θ
  have hB2_id : W2_B_aligned = 1 := hQtQ θ
  refine ⟨by simp [W1_A, W2_A], by dsimp [W1_B, W2_B, Q]; rw [hQtQ θ, Matrix.one_mulVec],
    by dsimp [W_naive, W1_B, W2_B, Q]; rw [hnaive_mat θ, Matrix.smul_mulVec, Matrix.one_mulVec],
    by rw [hnaive_mat Real.pi, Real.cos_pi]; norm_num,
    by rw [hB1_id, hB2_id, mul_one, Matrix.one_mulVec], ?_⟩
  dsimp only [W_aligned_merge]; rw [hB1_id, hB2_id]
  ext i; fin_cases i <;> simp [W1_A, W2_A, Matrix.mul_apply, Matrix.mulVec, dotProduct, Fin.sum_univ_two] <;> ring

/-- **Sparse MoE Expert-Permutation Naive Merge Collapse vs. Wreath `OrthoMerge`**:
When checkpoint `B` permutes `K` expert matrices `E_A : Fin K → Matrix (Fin d) (Fin d) ℝ` by
`σ : Equiv.Perm (Fin K)` (`E_B i = E_A (σ i)`), naive index-wise averaging distorts every slot `i`
where `E_A (σ i) *ᵥ x ≠ E_A i *ᵥ x`, whereas inverse-permutation alignment `E_B (σ⁻¹ i)` recovers
every expert matrix identically across all `K` slots. -/
theorem moe_expert_permutation_naive_merge_collapse_vs_wreath_orthomerge {K d : ℕ}
    (E_A : Fin K → Matrix (Fin d) (Fin d) ℝ)
    (σ : Equiv.Perm (Fin K)) (i₀ : Fin K) (x : Fin d → ℝ)
    (hne : (E_A (σ i₀)) *ᵥ x ≠ (E_A i₀) *ᵥ x) :
    let E_B : Fin K → Matrix (Fin d) (Fin d) ℝ := fun i => E_A (σ i)
    let naive_merge : Fin K → Matrix (Fin d) (Fin d) ℝ := fun i => (1 / 2 : ℝ) • (E_A i + E_B i)
    let aligned_merge : Fin K → Matrix (Fin d) (Fin d) ℝ :=
      fun i => (1 / 2 : ℝ) • (E_A i + E_B (σ.symm i))
    ((naive_merge i₀) *ᵥ x ≠ (E_A i₀) *ᵥ x) ∧
    (∀ i : Fin K, aligned_merge i = E_A i) := by
  dsimp only
  refine ⟨?_, ?_⟩
  · intro heq
    apply hne
    rw [Matrix.smul_mulVec, Matrix.add_mulVec] at heq
    ext r
    have hr := congr_fun heq r
    simp only [Pi.smul_apply, Pi.add_apply, smul_eq_mul] at hr
    linarith
  · intro i
    rw [Equiv.apply_symm_apply]
    ext r c; simp; ring

/-- **Linear `WiSE-FT` Chordal Shrinkage on `O(d)` vs. Geodesic `OrthoMerge` Norm Preservation**:
1. For **any** dimension `d`, orthogonal matrices `Q₀, Q₁ ∈ O(d)` (`Q₀ᵀ Q₀ = Q₁ᵀ Q₁ = 1`), weight
   `η ∈ (0, 1)`, and vector `v ∈ ℝ^d` where `Q₀ v ≠ Q₁ v`, linear `WiSE-FT` interpolation
   `((1 - η) Q₀ + η Q₁) v` shrinks squared norm by `η (1 - η) ‖Q₀ v - Q₁ v‖₂² > 0`.
2. On planar `SO(2)` modes (`θ` with `cos θ < 1`), midpoint averaging shrinks norm by `(1 + cos θ) / 2`,
   whereas geodesic `ropeMat2 (θ / 2)` preserves `normSq` identically. -/
theorem rlhf_wise_ft_chord_shrinkage_vs_geodesic_orthomerge_norm_preservation {d : ℕ}
    (Q₀ Q₁ : Matrix (Fin d) (Fin d) ℝ)
    (hQ₀ : Q₀ᵀ * Q₀ = 1) (hQ₁ : Q₁ᵀ * Q₁ = 1)
    (v : Fin d → ℝ) (hv_ne : Q₀ *ᵥ v ≠ Q₁ *ᵥ v)
    (η : ℝ) (hη0 : 0 < η) (hη1 : η < 1)
    (θ : ℝ) (hcos : Real.cos θ < 1) (x : Fin 2 → ℝ) (hx : 0 < normSq x) :
    let M_chord : Matrix (Fin d) (Fin d) ℝ := (1 - η) • Q₀ + η • Q₁
    let M_lin : Matrix (Fin 2) (Fin 2) ℝ := (1 / 2 : ℝ) • (1 + ropeMat2 θ)
    let M_geo : Matrix (Fin 2) (Fin 2) ℝ := ropeMat2 (θ / 2)
    (normSq (M_chord *ᵥ v) = normSq v - η * (1 - η) * normSq (Q₀ *ᵥ v - Q₁ *ᵥ v) ∧
      normSq (M_chord *ᵥ v) < normSq v) ∧
    (normSq (M_lin *ᵥ x) = ((1 + Real.cos θ) / 2) * normSq x ∧ normSq (M_lin *ᵥ x) < normSq x) ∧
    (normSq (M_geo *ᵥ x) = normSq x) := by
  dsimp only
  set a : Fin d → ℝ := Q₀ *ᵥ v
  set b : Fin d → ℝ := Q₁ *ᵥ v
  have ha_ns : normSq a = normSq v := normSq_orthogonal_invariant Q₀ hQ₀ v
  have hb_ns : normSq b = normSq v := normSq_orthogonal_invariant Q₁ hQ₁ v
  have hchord_vec : (((1 - η) • Q₀ + η • Q₁) *ᵥ v) = (1 - η) • a + η • b := by
    rw [Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.smul_mulVec]
  have hpara :
      (1 - η) * normSq a + η * normSq b - normSq ((1 - η) • a + η • b) =
        η * (1 - η) * normSq (a - b) := by
    unfold normSq
    simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul,
      Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun k _ => by ring
  have hchord_eq :
      normSq (((1 - η) • Q₀ + η • Q₁) *ᵥ v) = normSq v - η * (1 - η) * normSq (a - b) := by
    rw [hchord_vec]
    have hcomb : (1 - η) * normSq a + η * normSq b = normSq v := by rw [ha_ns, hb_ns]; ring
    linarith
  have hab_pos : 0 < normSq (a - b) :=
    lt_of_le_of_ne (normSq_nonneg _) (Ne.symm ((normSq_eq_zero_iff _).not.mpr (sub_ne_zero.mpr hv_ne)))
  have hpen_pos : 0 < η * (1 - η) * normSq (a - b) :=
    mul_pos (mul_pos hη0 (by linarith)) hab_pos
  have hlin_norm :
      normSq (((1 / 2 : ℝ) • (1 + ropeMat2 θ)) *ᵥ x) = ((1 + Real.cos θ) / 2) * normSq x := by
    unfold normSq ropeMat2
    simp only [Fin.sum_univ_two, Matrix.mulVec, dotProduct, Matrix.smul_apply, Matrix.add_apply,
      Matrix.one_apply, smul_eq_mul, Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one]
    norm_num
    nlinarith [Real.cos_sq_add_sin_sq θ, sq_nonneg (x 0), sq_nonneg (x 1)]
  have hgeo_norm : normSq (ropeMat2 (θ / 2) *ᵥ x) = normSq x := by
    unfold normSq ropeMat2
    simp only [Fin.sum_univ_two, Matrix.mulVec, dotProduct, Matrix.of_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one]
    nlinarith [Real.cos_sq_add_sin_sq (θ / 2), sq_nonneg (x 0), sq_nonneg (x 1)]
  exact ⟨⟨hchord_eq, by linarith⟩,
    ⟨hlin_norm, by rw [hlin_norm]; nlinarith [mul_lt_mul_of_pos_right (by linarith : (1 + Real.cos θ) / 2 < 1) hx]⟩,
    hgeo_norm⟩

/-- **Chordal SVD Antipodal Collapse (`θ = π`) vs. Exact `SO(2)` Lie Geodesic Continuity**: -/
theorem chordal_polar_antipodal_collapse_vs_lie_geodesic_continuity (η η₁ η₂ : ℝ) :
    ((1 / 2 : ℝ) • ((1 : Matrix (Fin 2) (Fin 2) ℝ) + ropeMat2 Real.pi) = 0) ∧
    ((ropeMat2 (η * Real.pi))ᵀ * ropeMat2 (η * Real.pi) = 1) ∧
    (ropeMat2 (η₁ * Real.pi) * ropeMat2 (η₂ * Real.pi) = ropeMat2 ((η₁ + η₂) * Real.pi)) := by
  refine ⟨?_, ?_, ?_⟩
  · ext i j; fin_cases i <;> fin_cases j <;> simp [ropeMat2, Real.cos_pi, Real.sin_pi]
  · ext i j; fin_cases i <;> fin_cases j <;>
      simp [ropeMat2, Matrix.mul_apply, Fin.sum_univ_two]
    · nlinarith [Real.cos_sq_add_sin_sq (η * Real.pi)]
    · ring
    · ring
    · nlinarith [Real.cos_sq_add_sin_sq (η * Real.pi)]
  · rw [show (η₁ + η₂) * Real.pi = η₁ * Real.pi + η₂ * Real.pi by ring]
    ext i j; fin_cases i <;> fin_cases j <;>
      simp [ropeMat2, Matrix.mul_apply, Fin.sum_univ_two, Real.cos_add, Real.sin_add] <;> ring

/-- **Knowledge Distillation Logit & Gram Gauge Invariance vs. Raw Hidden MSE**: -/
theorem knowledge_distillation_logit_gram_gauge_invariance_vs_hidden_mse {d : ℕ}
    (W_T R : Matrix (Fin d) (Fin d) ℝ) (hR_left : Rᵀ * R = 1)
    (h_T h₁ h₂ : Fin d → ℝ) (hne : R *ᵥ h_T ≠ h_T) :
    let h_S := R *ᵥ h_T
    let W_S := W_T * Rᵀ
    (W_S *ᵥ h_S = W_T *ᵥ h_T) ∧
    (dotProduct (R *ᵥ h₁) (R *ᵥ h₂) = dotProduct h₁ h₂) ∧
    (0 < normSq (h_S - h_T)) := by
  dsimp only
  refine ⟨by rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, hR_left, Matrix.mul_one],
    by rw [Matrix.dotProduct_mulVec, ← Matrix.vecMul_transpose, Matrix.vecMul_vecMul, hR_left, Matrix.vecMul_one], ?_⟩
  exact lt_of_le_of_ne (normSq_nonneg _) (Ne.symm ((normSq_eq_zero_iff _).not.mpr (sub_ne_zero.mpr hne)))

/-- **Cross-Agent Closed-Form Stiefel Procrustes Port Bridge**: -/
theorem cross_agent_stiefel_procrustes_port_bridge {d : ℕ}
    (R_A R_B : Matrix (Fin d) (Fin d) ℝ)
    (hRA_l : R_Aᵀ * R_A = 1) (hRA_r : R_A * R_Aᵀ = 1)
    (hRB_l : R_Bᵀ * R_B = 1)
    (z_sem : Fin d → ℝ) (hmis : R_A *ᵥ z_sem ≠ R_B *ᵥ z_sem) :
    let h_A := R_A *ᵥ z_sem
    let h_B := R_B *ᵥ z_sem
    let T_AB := R_B * R_Aᵀ
    (0 < normSq (h_A - h_B)) ∧
    (T_ABᵀ * T_AB = 1) ∧
    (T_AB *ᵥ h_A = h_B ∧ normSq (T_AB *ᵥ h_A - h_B) = 0) := by
  dsimp only
  have hT_orth : (R_B * R_Aᵀ)ᵀ * (R_B * R_Aᵀ) = 1 := by
    calc
      (R_B * R_Aᵀ)ᵀ * (R_B * R_Aᵀ)
          = R_A * (R_Bᵀ * R_B) * R_Aᵀ := by
              simp [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
      _ = R_A * R_Aᵀ := by rw [hRB_l, Matrix.mul_one]
      _ = 1 := hRA_r
  have hmap : (R_B * R_Aᵀ) *ᵥ (R_A *ᵥ z_sem) = R_B *ᵥ z_sem := by
    rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, hRA_l, Matrix.mul_one]
  exact ⟨lt_of_le_of_ne (normSq_nonneg _) (Ne.symm ((normSq_eq_zero_iff _).not.mpr (sub_ne_zero.mpr hmis))),
    hT_orth, ⟨hmap, by rw [hmap, sub_self]; simp [normSq]⟩⟩

/-- **Zero-Defect Isometric Nullspace Model Expansion & Instant Symmetry Breaking**
(`widen_model_2x` in `conserver/continual_and_growth.py`): -/
theorem isometric_nullspace_expansion_zero_step0_defect_and_instant_symmetry_breaking {m d : ℕ}
    (W_out Δ_anti : Matrix (Fin m) (Fin d) ℝ)
    (h : Fin d → ℝ) (g_out : Fin m → ℝ)
    (hBreak : Δ_antiᵀ *ᵥ g_out ≠ 0) :
    let s := 1 / Real.sqrt 2
    let h_left : Fin d → ℝ := s • h
    let h_right : Fin d → ℝ := s • h
    let W_left := s • W_out + Δ_anti
    let W_right := s • W_out - Δ_anti
    let p_left := W_leftᵀ *ᵥ g_out
    let p_right := W_rightᵀ *ᵥ g_out
    let p_naive_l := (s • W_out)ᵀ *ᵥ g_out
    let p_naive_r := (s • W_out)ᵀ *ᵥ g_out
    (normSq h_left + normSq h_right = normSq h) ∧
    (W_left *ᵥ h_left + W_right *ᵥ h_right = W_out *ᵥ h) ∧
    (p_naive_l - p_naive_r = 0 ∧
      p_left - p_right = (2 : ℝ) • (Δ_antiᵀ *ᵥ g_out) ∧
      p_left ≠ p_right) := by
  dsimp only
  set s := 1 / Real.sqrt 2
  have hs_sq : s ^ 2 = 1 / 2 := by
    dsimp [s]; rw [div_pow, one_pow, Real.sq_sqrt (by norm_num)]
  have h2s_sq : 2 * s ^ 2 = 1 := by linarith
  have hdiff : ((s • W_out + Δ_anti)ᵀ *ᵥ g_out) - ((s • W_out - Δ_anti)ᵀ *ᵥ g_out) =
      (2 : ℝ) • (Δ_antiᵀ *ᵥ g_out) := by
    rw [Matrix.transpose_add, Matrix.transpose_sub, Matrix.add_mulVec, Matrix.sub_mulVec]
    ext i; simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
  refine ⟨?_, ?_, ⟨sub_self _, hdiff, ?_⟩⟩
  · unfold normSq
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Pi.smul_apply, smul_eq_mul]
    calc
      (s * h i) ^ 2 + (s * h i) ^ 2 = (2 * s ^ 2) * (h i) ^ 2 := by ring
      _ = (h i) ^ 2 := by rw [h2s_sq, one_mul]
  · rw [Matrix.add_mulVec, Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.mulVec_smul, Matrix.mulVec_smul]
    ext i; simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    calc
      (s * (s * (W_out *ᵥ h) i) + s * (Δ_anti *ᵥ h) i) +
          (s * (s * (W_out *ᵥ h) i) - s * (Δ_anti *ᵥ h) i)
          = (2 * s ^ 2) * (W_out *ᵥ h) i := by ring
      _ = (W_out *ᵥ h) i := by rw [h2s_sq, one_mul]
  · intro heq
    have h0 : (2 : ℝ) • (Δ_antiᵀ *ᵥ g_out) = 0 := by rw [← hdiff, sub_eq_zero.mpr heq]
    exact hBreak ((smul_eq_zero.mp h0).resolve_left (by norm_num))

/-- Block-diagonal `SO(2)^k ⊂ SO(2 * k)` real-Schur normal-form rotation placing `ropeMat2 (φ b)`
on each planar coordinate pair `(2 * b, 2 * b + 1)` of `Fin (2 * k)`. -/
def blockSodRealSchur {k : ℕ} (φ : Fin k → ℝ) : Matrix (Fin (2 * k)) (Fin (2 * k)) ℝ :=
  Matrix.of fun i j =>
    if i.val / 2 = j.val / 2 then
      ropeMat2 (φ ⟨i.val / 2, by omega⟩) ⟨i.val % 2, by omega⟩ ⟨j.val % 2, by omega⟩
    else 0

/-- **Block-`SO(2 * k)` Antipodal Real-Schur Geodesic Norm Preservation (`OrthoMerge`)**:
Across arbitrary even dimensions `2 * k`, the chordal midpoint `(I + (-I)) / 2 = 0` collapses to
the zero matrix at the antipode `θ_b = π`, whereas the real-Schur geodesic path
`U * blockSodRealSchur (fun b => α * θ b) * Uᵀ` (and specifically `blockSodRealSchur (fun _ => α * π)`
at the antipodal midpoint `α = 1 / 2`) lies in `O(2 * k)`, obeys the additive Lie group law, and
preserves exact Euclidean norm `normSq` for all `α ∈ ℝ`. -/
theorem block_sod_antipodal_real_schur_geodesic_norm_preservation {k : ℕ}
    (θ φ₁ φ₂ : Fin k → ℝ) (α : ℝ)
    (U : Matrix (Fin (2 * k)) (Fin (2 * k)) ℝ)
    (hU_l : Uᵀ * U = 1) (hU_r : U * Uᵀ = 1)
    (x : Fin (2 * k) → ℝ) :
    let B_antipode := blockSodRealSchur (fun _ : Fin k => Real.pi)
    let G_schur := U * blockSodRealSchur (fun b : Fin k => α * θ b) * Uᵀ
    (B_antipode = (-1 : Matrix (Fin (2 * k)) (Fin (2 * k)) ℝ) ∧
      (1 / 2 : ℝ) • ((1 : Matrix (Fin (2 * k)) (Fin (2 * k)) ℝ) + B_antipode) = 0) ∧
    (blockSodRealSchur φ₁ * blockSodRealSchur φ₂ = blockSodRealSchur (φ₁ + φ₂)) ∧
    ((blockSodRealSchur (fun _ : Fin k => α * Real.pi))ᵀ *
        blockSodRealSchur (fun _ : Fin k => α * Real.pi) = 1 ∧
      normSq (blockSodRealSchur (fun _ : Fin k => (1 / 2 : ℝ) * Real.pi) *ᵥ x) = normSq x) ∧
    (G_schurᵀ * G_schur = 1 ∧ normSq (G_schur *ᵥ x) = normSq x) := by
  intro B_antipode G_schur
  have hrope_zero : ∀ r c : Fin 2, ropeMat2 0 r c = if r = c then 1 else 0 := by
    intro r c; fin_cases r <;> fin_cases c <;> simp [ropeMat2]
  have hrope_pi : ∀ r c : Fin 2, ropeMat2 Real.pi r c = -(if r = c then 1 else 0) := by
    intro r c; fin_cases r <;> fin_cases c <;> simp [ropeMat2, Real.cos_pi, Real.sin_pi]
  have hrope_trans : ∀ (θ' : ℝ) (r c : Fin 2), ropeMat2 θ' c r = ropeMat2 (-θ') r c := by
    intro θ' r c; fin_cases r <;> fin_cases c <;> simp [ropeMat2, Real.cos_neg, Real.sin_neg]
  have hrope_add : ∀ (θ₁ θ₂ : ℝ) (r c : Fin 2),
      ropeMat2 θ₁ r 0 * ropeMat2 θ₂ 0 c + ropeMat2 θ₁ r 1 * ropeMat2 θ₂ 1 c =
        ropeMat2 (θ₁ + θ₂) r c := by
    intro θ₁ θ₂ r c
    fin_cases r <;> fin_cases c <;> simp [ropeMat2, Real.cos_add, Real.sin_add] <;> ring
  have hzero : blockSodRealSchur (fun _ : Fin k => (0 : ℝ)) = 1 := by
    ext i j
    simp only [blockSodRealSchur, Matrix.of_apply, Matrix.one_apply]
    by_cases hdiv : i.val / 2 = j.val / 2
    · simp only [hdiv, ↓reduceIte, hrope_zero]
      have hrc_iff : (⟨i.val % 2, by omega⟩ : Fin 2) = ⟨j.val % 2, by omega⟩ ↔ i = j := by
        constructor
        · intro hrc
          have hmod : i.val % 2 = j.val % 2 := congr_arg Fin.val hrc
          exact Fin.ext (by omega)
        · rintro rfl; rfl
      simp only [hrc_iff]
    · have hne : i ≠ j := fun h => hdiv (congr_arg (fun z : Fin (2 * k) => z.val / 2) h)
      simp [hdiv, hne]
  have htrans : ∀ ψ : Fin k → ℝ, (blockSodRealSchur ψ)ᵀ = blockSodRealSchur (-ψ) := by
    intro ψ; ext i j
    simp only [Matrix.transpose_apply, blockSodRealSchur, Matrix.of_apply, Pi.neg_apply]
    by_cases hdiv : j.val / 2 = i.val / 2
    · simp only [hdiv, ↓reduceIte]
      exact hrope_trans _ _ _
    · have hdiv' : i.val / 2 ≠ j.val / 2 := fun h => hdiv h.symm
      simp [hdiv, hdiv']
  have hmul : ∀ ψ₁ ψ₂ : Fin k → ℝ,
      blockSodRealSchur ψ₁ * blockSodRealSchur ψ₂ = blockSodRealSchur (ψ₁ + ψ₂) := by
    intro ψ₁ ψ₂; ext i j
    simp only [Matrix.mul_apply, blockSodRealSchur, Matrix.of_apply, Pi.add_apply]
    by_cases hdiv : i.val / 2 = j.val / 2
    · let b : ℕ := j.val / 2
      let m₀ : Fin (2 * k) := ⟨2 * b, by omega⟩
      let m₁ : Fin (2 * k) := ⟨2 * b + 1, by omega⟩
      have hm01 : m₀ ≠ m₁ := by
        intro h; have hv := congr_arg Fin.val h; dsimp [m₀, m₁] at hv; omega
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ m₀),
          ← Finset.add_sum_erase _ _ (Finset.mem_erase.mpr ⟨hm01.symm, Finset.mem_univ m₁⟩)]
      rw [Finset.sum_eq_zero (fun m hm => by
        have hm_ne1 : m ≠ m₁ := (Finset.mem_erase.mp hm).1
        have hm_ne0 : m ≠ m₀ := (Finset.mem_erase.mp (Finset.mem_erase.mp hm).2).1
        have hm_div : m.val / 2 ≠ j.val / 2 := by
          intro hmb
          rcases (show m.val = 2 * (j.val / 2) ∨ m.val = 2 * (j.val / 2) + 1 by omega) with h0 | h1
          · exact hm_ne0 (Fin.ext h0)
          · exact hm_ne1 (Fin.ext h1)
        simp [hm_div])]
      rw [add_zero]
      have hm0_div : m₀.val / 2 = j.val / 2 := by dsimp [m₀]; omega
      have hm1_div : m₁.val / 2 = j.val / 2 := by dsimp [m₁]; omega
      have hmod0 : (⟨m₀.val % 2, by omega⟩ : Fin 2) = 0 := Fin.ext (by dsimp [m₀]; omega)
      have hmod1 : (⟨m₁.val % 2, by omega⟩ : Fin 2) = 1 := Fin.ext (by dsimp [m₁]; omega)
      simp only [hdiv, hm0_div, hm1_div, ↓reduceIte, hmod0, hmod1]
      exact hrope_add _ _ _ _
    · simp only [hdiv, ↓reduceIte]
      refine Finset.sum_eq_zero fun m _ => ?_
      by_cases him : i.val / 2 = m.val / 2
      · have hmj : m.val / 2 ≠ j.val / 2 := fun h => hdiv (him.trans h)
        simp [him, hmj]
      · simp [him]
  have horth : ∀ ψ : Fin k → ℝ, (blockSodRealSchur ψ)ᵀ * blockSodRealSchur ψ = 1 := by
    intro ψ
    rw [htrans ψ, hmul (-ψ) ψ, neg_add_cancel]
    exact hzero
  have hantipode : B_antipode = (-1 : Matrix (Fin (2 * k)) (Fin (2 * k)) ℝ) := by
    ext i j
    simp only [B_antipode, blockSodRealSchur, Matrix.of_apply, Matrix.neg_apply, Matrix.one_apply]
    by_cases hdiv : i.val / 2 = j.val / 2
    · simp only [hdiv, ↓reduceIte, hrope_pi]
      have hrc_iff : (⟨i.val % 2, by omega⟩ : Fin 2) = ⟨j.val % 2, by omega⟩ ↔ i = j := by
        constructor
        · intro hrc
          have hmod : i.val % 2 = j.val % 2 := congr_arg Fin.val hrc
          exact Fin.ext (by omega)
        · rintro rfl; rfl
      simp only [hrc_iff]
    · have hne : i ≠ j := fun h => hdiv (congr_arg (fun z : Fin (2 * k) => z.val / 2) h)
      simp [hdiv, hne]
  have hG_orth : G_schurᵀ * G_schur = 1 := by
    dsimp only [G_schur]
    calc
      (U * blockSodRealSchur (fun b => α * θ b) * Uᵀ)ᵀ *
          (U * blockSodRealSchur (fun b => α * θ b) * Uᵀ)
          = U * ((blockSodRealSchur (fun b => α * θ b))ᵀ *
              (Uᵀ * U) * blockSodRealSchur (fun b => α * θ b)) * Uᵀ := by
            simp [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
      _ = U * ((blockSodRealSchur (fun b => α * θ b))ᵀ *
            blockSodRealSchur (fun b => α * θ b)) * Uᵀ := by rw [hU_l, Matrix.mul_one]
      _ = U * Uᵀ := by rw [horth, Matrix.mul_one]
      _ = 1 := hU_r
  refine ⟨⟨hantipode, by rw [hantipode, add_neg_cancel, smul_zero]⟩,
    hmul φ₁ φ₂,
    ⟨horth _, normSq_orthogonal_invariant _ (horth _) x⟩,
    ⟨hG_orth, normSq_orthogonal_invariant G_schur hG_orth x⟩⟩

/-- **Paired-Router Dense-to-MoE Splitting: Exact Step-`0` Identity & Instant Symmetry Breaking**:
Splitting a dense expert `W_down *ᵥ h_ffn` into `2 * P` (`P ≥ 1`) paired experts with identical
pair router logits `(r_p, r_p)` and antisymmetric output perturbations `W_down ± Δ_p` yields equal
twin probabilities `π_plus p = π_minus p > 0` summing to `1`, preserves the exact step-`0` dense
output (`moe_out = W_down *ᵥ h_ffn`), and immediately separates both expert hidden/weight gradients
and twin router-logit gradients whenever `Δ_p` has nonzero projection onto `(g_out, h_ffn)`. -/
theorem paired_router_dense_to_moe_exact_step0_identity {P d m : ℕ}
    (hP : 1 ≤ P)
    (r : Fin P → ℝ)
    (W_down : Matrix (Fin d) (Fin m) ℝ)
    (Δ : Fin P → Matrix (Fin d) (Fin m) ℝ)
    (h_ffn : Fin m → ℝ) (g_out : Fin d → ℝ) :
    let Z_2P : ℝ := ∑ q : Fin P, (Real.exp (r q) + Real.exp (r q))
    let π_plus : Fin P → ℝ := fun p => Real.exp (r p) / Z_2P
    let π_minus : Fin P → ℝ := fun p => Real.exp (r p) / Z_2P
    let moe_out : Fin d → ℝ :=
      ∑ p : Fin P,
        (π_plus p • ((W_down + Δ p) *ᵥ h_ffn) + π_minus p • ((W_down - Δ p) *ᵥ h_ffn))
    (∀ p : Fin P, π_plus p = π_minus p ∧ 0 < π_plus p) ∧
    (∑ p : Fin P, (π_plus p + π_minus p) = 1) ∧
    (moe_out = W_down *ᵥ h_ffn) ∧
    (∀ p : Fin P, (Δ p)ᵀ *ᵥ g_out ≠ 0 →
      π_plus p • ((W_down + Δ p)ᵀ *ᵥ g_out) ≠ π_minus p • ((W_down - Δ p)ᵀ *ᵥ g_out)) ∧
    (∀ p : Fin P, dotProduct g_out ((Δ p) *ᵥ h_ffn) ≠ 0 →
      π_plus p * (dotProduct g_out ((W_down + Δ p) *ᵥ h_ffn) - dotProduct g_out moe_out) ≠
        π_minus p * (dotProduct g_out ((W_down - Δ p) *ᵥ h_ffn) - dotProduct g_out moe_out)) := by
  intro Z_2P π_plus π_minus moe_out
  have hP_nonempty : (Finset.univ : Finset (Fin P)).Nonempty := by
    have : Nonempty (Fin P) := ⟨⟨0, by omega⟩⟩
    exact Finset.univ_nonempty
  have hZ_pos : 0 < Z_2P :=
    Finset.sum_pos (fun q _ => add_pos (Real.exp_pos _) (Real.exp_pos _)) hP_nonempty
  have hZ_ne : Z_2P ≠ 0 := ne_of_gt hZ_pos
  have hπ_pos : ∀ p : Fin P, 0 < π_plus p := fun p => div_pos (Real.exp_pos _) hZ_pos
  have hsum1 : ∑ p : Fin P, (π_plus p + π_minus p) = 1 := by
    dsimp only [π_plus, π_minus]
    have hpull :
        (∑ p : Fin P, (Real.exp (r p) / Z_2P + Real.exp (r p) / Z_2P)) =
          (∑ p : Fin P, (Real.exp (r p) + Real.exp (r p))) / Z_2P := by
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun p _ => (add_div _ _ _).symm
    rw [hpull]
    exact div_self hZ_ne
  have hpair_cancel : ∀ p : Fin P,
      π_plus p • ((W_down + Δ p) *ᵥ h_ffn) + π_minus p • ((W_down - Δ p) *ᵥ h_ffn) =
        (π_plus p + π_minus p) • (W_down *ᵥ h_ffn) := by
    intro p
    have hpm : π_plus p = π_minus p := rfl
    rw [Matrix.add_mulVec, Matrix.sub_mulVec, hpm]
    ext i; simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
  have hmoe_eq : moe_out = W_down *ᵥ h_ffn := by
    dsimp only [moe_out]
    simp_rw [hpair_cancel]
    rw [← Finset.sum_smul, hsum1, one_smul]
  refine ⟨fun p => ⟨rfl, hπ_pos p⟩, hsum1, hmoe_eq, ?_, ?_⟩
  · intro p hΔ_ne heq
    have hdiff :
        π_plus p • ((W_down + Δ p)ᵀ *ᵥ g_out) - π_minus p • ((W_down - Δ p)ᵀ *ᵥ g_out) =
          (2 * π_plus p) • ((Δ p)ᵀ *ᵥ g_out) := by
      have hpm : π_minus p = π_plus p := rfl
      rw [hpm, Matrix.transpose_add, Matrix.transpose_sub, Matrix.add_mulVec, Matrix.sub_mulVec]
      ext j; simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
    have hz : (2 * π_plus p) • ((Δ p)ᵀ *ᵥ g_out) = 0 := by rw [← hdiff, sub_eq_zero.mpr heq]
    have h2π_ne : 2 * π_plus p ≠ 0 := ne_of_gt (by linarith [hπ_pos p])
    exact hΔ_ne ((smul_eq_zero.mp hz).resolve_left h2π_ne)
  · intro p hdot_ne heq
    have hdiff :
        π_plus p * (dotProduct g_out ((W_down + Δ p) *ᵥ h_ffn) - dotProduct g_out moe_out) -
          π_minus p * (dotProduct g_out ((W_down - Δ p) *ᵥ h_ffn) - dotProduct g_out moe_out) =
        (2 * π_plus p) * dotProduct g_out ((Δ p) *ᵥ h_ffn) := by
      have hpm : π_minus p = π_plus p := rfl
      rw [hpm, Matrix.add_mulVec, Matrix.sub_mulVec, dotProduct_add, dotProduct_sub]
      ring
    have h2π_ne : 2 * π_plus p ≠ 0 := ne_of_gt (by linarith [hπ_pos p])
    exact mul_ne_zero h2π_ne hdot_ne (by linarith)

end

end Conserver
