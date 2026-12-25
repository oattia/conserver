import Conserver.Part2Highway.Ch05B_DampedMomentumAndCurlStability

/-!
# Orthogonal Tangent Splitting (`PI-Split`), `FP32` Master Highway, & Wide `mHC` Buses

**Monograph Alignment**: Chapter 5 (*Unshared Residual Stacks: Why Depth Momentum Washes Out and Precision Matters*,
`ch05_unshared_depth.tex`, §5.3–§5.4)
**Python Counterpart**: `mini_conserver/mini_conserver.py` (`apply_tangent_pisplit`) &
`conserver/ffn_moe_and_block.py` (`apply_tangent_pisplit`, `ConserverBlock`)

## Overview
Parallel carry `c • h` along a scale-invariant `RMSNorm` carrier does zero first-order work on
task loss while inflating carrier norm:
1. **Stateless Tangent `PI-Split` (`tangentPiSplit`) & 2-Stream Momentum `PI-Split`**:
   Passes orthogonal updates `u_⊥` (`⟨h, u⟩ = 0`) unattenuated at `1×` while damping collinear
   carry `(1 - μ_eff) u_∥` with Cauchy surprise relaxation `μ_eff = μ / (1 + (‖u‖²/‖h‖²)/τ²)`.
2. **`FP32` Master Residual Stream vs. `BF16` Stagnation**: Keeping the highway in `FP32`
   prevents finite-mantissa `BF16` addition deadzones while `PI-Split` avoids amplifying
   orthogonal rounding noise.
3. **Birkhoff `mHC` + Port-Covariant `PI-Split`**: Doubly stochastic stream mixing conserves
   stream sums and contracts `ℓ₂` energy, while port-covariant `PI-Split` eliminates permutation
   phantom drift across `n` lanes.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. Stateless `tangentPiSplit`, Momentum `piSplitStep`, & Depth Scheduling -/

/-- **Exact Orthogonal Passthrough & Radial Damping of Stateless `tangentPiSplit`**:
1. At `μ = 0`, `tangentPiSplit 0 τ h u = h + u` for every `h, u ∈ ℝ^d`.
2. Whenever `⟨h, u⟩ = 0` (`u` is purely tangential to `h`), `tangentPiSplit μ τ h u = h + u` with
   zero attenuation for all `μ, τ`.
3. For a purely radial update `u = c • h` (`0 < normSq h`, `0 < c`, `0 < μ ≤ 1`, `0 < τ`),
   `normSq (tangentPiSplit μ τ h (c • h)) < normSq (h + c • h)`. -/
theorem tangentPiSplit_orthogonal_passthrough_and_radial_damping {d : ℕ}
    (μ τ c : ℝ) (h u : Fin d → ℝ)
    (hh : 0 < normSq h) (horth : dotProduct h u = 0)
    (hc : 0 < c) (hμ0 : 0 < μ) (hμ1 : μ ≤ 1) (hτ : 0 < τ) :
    (tangentPiSplit 0 τ h u = h + u) ∧
    (tangentPiSplit μ τ h u = h + u) ∧
    (normSq (tangentPiSplit μ τ h (c • h)) < normSq (h + c • h)) := by
  have hh_ne : normSq h ≠ 0 := ne_of_gt hh
  refine ⟨?_, ?_, ?_⟩
  · unfold tangentPiSplit
    split_ifs with hz
    · rfl
    · simp only [zero_div, sub_zero, one_smul]
      ext i; simp only [Pi.add_apply, Pi.sub_apply]; ring
  · unfold tangentPiSplit
    rw [ite_eq_right_iff.mpr fun hz => absurd hz hh_ne]
    simp only [horth, zero_div, zero_smul, sub_zero, smul_zero, add_zero]
  · unfold tangentPiSplit
    rw [ite_eq_right_iff.mpr fun hz => absurd hz hh_ne]
    dsimp only
    have hdot_ch : dotProduct h (c • h) = c * normSq h := by
      rw [dotProduct_smul, smul_eq_mul, ← normSq_eq_dotProduct]
    have hns_sc : ∀ s : ℝ, normSq (s • h) = s ^ 2 * normSq h := by
      intro s; unfold normSq; rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring
    have hupar : (dotProduct h (c • h) / normSq h) • h = c • h := by
      rw [hdot_ch, mul_div_cancel_right₀ c hh_ne]
    rw [hupar, sub_self, add_zero, hns_sc c]
    have hrat : (c ^ 2 * normSq h) / normSq h = c ^ 2 := mul_div_cancel_right₀ (c ^ 2) hh_ne
    rw [hrat]
    set μ_eff := μ / (1 + c ^ 2 / τ ^ 2)
    have hden_pos : 0 < 1 + c ^ 2 / τ ^ 2 := by positivity
    have hμeff_pos : 0 < μ_eff := div_pos hμ0 hden_pos
    have hμeff_le1 : μ_eff ≤ 1 := by
      have hge1 : 1 ≤ 1 + c ^ 2 / τ ^ 2 := by
        linarith [div_nonneg (sq_nonneg c) (le_of_lt (pow_pos hτ 2))]
      calc μ / (1 + c ^ 2 / τ ^ 2) ≤ μ / 1 :=
            div_le_div_of_nonneg_left (le_of_lt hμ0) one_pos hge1
        _ = μ := div_one μ
        _ ≤ 1 := hμ1
    have hvec1 : h + (1 - μ_eff) • (c • h) = (1 + (1 - μ_eff) * c) • h := by
      ext i; simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
    have hvec2 : h + c • h = (1 + c) • h := by
      ext i; simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
    rw [hvec1, hvec2, hns_sc, hns_sc]
    have h1_pos : 0 < 1 + (1 - μ_eff) * c := by nlinarith
    have hlt_coef : 1 + (1 - μ_eff) * c < 1 + c := by nlinarith
    have hsq_lt : (1 + (1 - μ_eff) * c) ^ 2 < (1 + c) ^ 2 := by nlinarith
    nlinarith

/-- Zero-parameter directional cosine braking gate setting `μ = 0` when `⟨p, u⟩ ≤ 0`. -/
def directionalBrakeGate {d : ℕ} (μBar : ℝ) (p u : Fin d → ℝ) : ℝ :=
  open Classical in
  if dotProduct p u ≤ 0 then 0 else μBar

/-- Orthogonal writes (`⟨p, u⟩ = 0`) trigger `directionalBrakeGate = 0` for exact 1-step Euler delivery. -/
theorem directionalBrakeGate_orthogonal_exact_step {d : ℕ}
    (μBar α : ℝ) {q p u : Fin d → ℝ}
    (horth : dotProduct p u = 0) :
    emaMomentumStep (directionalBrakeGate μBar p u) α u q p = (q + α • u, α • u) := by
  have hgate : directionalBrakeGate μBar p u = 0 := by unfold directionalBrakeGate; rw [horth]; simp
  rw [hgate]; exact emaMomentumStep_zero_eq_euler α u q p

/-- Parallel–Innovation Split (`piSplitStep`) applying momentum `μ` only to `uPar` and `1×` step to `u - uPar`. -/
def piSplitStep {d : ℕ}
    (μ α : ℝ) (u uPar q p : Fin d → ℝ) : (Fin d → ℝ) × (Fin d → ℝ) :=
  let pNext := μ • p + ((1 - μ) * α) • uPar
  let uOrth := u - uPar
  (q + pNext + α • uOrth, pNext)

/-- Exact Euler-plus-defect decomposition `q + α • u + μ • (p - α • uPar)`. -/
theorem piSplitStep_eq_euler_plus_defect {d : ℕ}
    (μ α : ℝ) (u uPar q p : Fin d → ℝ) :
    (piSplitStep μ α u uPar q p).1 = q + α • u + μ • (p - α • uPar) := by
  ext j; simp only [piSplitStep, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring

/-- Setting `μ = 0` yields `q + α • u` identically. -/
theorem piSplitStep_zero_eq_euler {d : ℕ}
    (α : ℝ) (u uPar q p : Fin d → ℝ) :
    (piSplitStep 0 α u uPar q p).1 = q + α • u := by
  rw [piSplitStep_eq_euler_plus_defect]; simp

/-- Orthogonal innovation (`uPar = 0`, `⟨p, u⟩ = 0`) delivers `α ‖u‖²` in 1 step with zero echo in `pNext`. -/
theorem piSplitStep_orthogonal_zero_echo {d : ℕ}
    (μ α : ℝ) {u q p : Fin d → ℝ}
    (horth : dotProduct p u = 0) :
    let s := piSplitStep μ α u 0 q p
    dotProduct (s.1 - q) u = α * normSq u ∧ dotProduct s.2 u = 0 := by
  dsimp only [piSplitStep]
  have hpNext : μ • p + ((1 - μ) * α) • (0 : Fin d → ℝ) = μ • p := by simp
  have huOrth : u - (0 : Fin d → ℝ) = u := by simp
  rw [hpNext, huOrth]
  constructor
  · have hsub : q + μ • p + α • u - q = μ • p + α • u := by
      ext j; simp [Pi.add_apply, Pi.sub_apply]; ring
    rw [hsub, add_dotProduct, smul_dotProduct, smul_dotProduct, horth, smul_eq_mul,
      mul_zero, zero_add, smul_eq_mul, normSq_eq_dotProduct]
  · rw [smul_dotProduct, horth, smul_eq_mul, mul_zero]

/-- Hard-threshold surprise-braked 1D parallel step. -/
def surpriseBrakedParallelStep (μ τ p_par u_par : ℝ) : ℝ :=
  if |u_par - p_par| ≤ τ then (1 - μ) * u_par + μ * p_par else u_par

/-- Hard-threshold surprise brake passes spikes `|u_par| > τ` with zero attenuation. -/
theorem surprise_braked_pisplit_spike_passthrough
    (μ τ u_par : ℝ) (hμ : 0 < μ) (hτ : 0 ≤ τ) (hspike : τ < |u_par|) :
    let unbraked := (1 - μ) * u_par
    let braked := surpriseBrakedParallelStep μ τ 0 u_par
    braked = u_par ∧
    (u_par - braked) ^ 2 = 0 ∧
    0 < (u_par - unbraked) ^ 2 ∧
    (∀ p u : ℝ, |u - p| ≤ τ → surpriseBrakedParallelStep μ τ p u = (1 - μ) * u + μ * p) := by
  intro unbraked braked
  have hcond : ¬ |u_par - 0| ≤ τ := by rw [sub_zero]; linarith
  have hbr : braked = u_par := by
    change surpriseBrakedParallelStep μ τ 0 u_par = u_par
    unfold surpriseBrakedParallelStep
    exact ite_eq_right_iff.mpr fun h => absurd h hcond
  have hu_ne : u_par ≠ 0 := by intro hz; rw [hz, abs_zero] at hspike; linarith
  have hunbr_pos : 0 < (u_par - unbraked) ^ 2 := by
    have heq : u_par - unbraked = μ * u_par := by simp [unbraked]; ring
    rw [heq]; exact sq_pos_of_ne_zero (mul_ne_zero (ne_of_gt hμ) hu_ne)
  exact ⟨hbr, by rw [hbr]; ring, hunbr_pos, fun p u hle => by simp [surpriseBrakedParallelStep, hle]⟩

/-- Smooth Cauchy surprise brake `1 / (1 + u² / (τ² ε))` strictly recovers large updates with `O(1/u)` tail. -/
theorem unbraked_pisplit_spike_attenuation_vs_surprise_brake_exact_recovery
    (u_spike μ τ ε : ℝ)
    (hu : 0 < u_spike) (hμ0 : 0 < μ) (hτ : 0 < τ) (hε : 0 < ε) :
    let brake : ℝ → ℝ := fun u => 1 / (1 + u ^ 2 / (τ ^ 2 * ε))
    let out_unbraked := (1 - μ) * u_spike
    let out_braked := (1 - μ * brake u_spike) * u_spike
    out_unbraked < u_spike ∧
    (out_unbraked < out_braked ∧ out_braked < u_spike) ∧
    (u_spike - out_braked < (μ * τ ^ 2 * ε) / u_spike) ∧
    μ * brake 0 = μ := by
  dsimp only
  have hden_pos : 0 < τ ^ 2 * ε := mul_pos (pow_pos hτ 2) hε
  have hrat_pos : 0 < u_spike ^ 2 / (τ ^ 2 * ε) := div_pos (pow_pos hu 2) hden_pos
  have h1rat_pos : 0 < 1 + u_spike ^ 2 / (τ ^ 2 * ε) := by linarith
  have hbr_pos : 0 < 1 / (1 + u_spike ^ 2 / (τ ^ 2 * ε)) := div_pos one_pos h1rat_pos
  have hbr_lt1 : 1 / (1 + u_spike ^ 2 / (τ ^ 2 * ε)) < 1 := by rw [div_lt_one h1rat_pos]; linarith
  refine ⟨by nlinarith [hu, hμ0], ⟨?_, by nlinarith [hu, mul_pos hμ0 hbr_pos]⟩, ?_, by simp⟩
  · have hμbr : μ * (1 / (1 + u_spike ^ 2 / (τ ^ 2 * ε))) < μ := by
      nlinarith [mul_lt_mul_of_pos_left hbr_lt1 hμ0]
    nlinarith [hu, hμbr]
  · have hrew : u_spike - (1 - μ * (1 / (1 + u_spike ^ 2 / (τ ^ 2 * ε)))) * u_spike =
        (μ * u_spike * (τ ^ 2 * ε)) / (τ ^ 2 * ε + u_spike ^ 2) := by
      field_simp [ne_of_gt hden_pos, ne_of_gt h1rat_pos]; ring
    rw [hrew]
    have hsum_pos : 0 < τ ^ 2 * ε + u_spike ^ 2 := by positivity
    rw [div_lt_div_iff₀ hsum_pos hu]
    have hexp : μ * u_spike * (τ ^ 2 * ε) * u_spike = μ * (τ ^ 2 * ε) * u_spike ^ 2 := by ring
    have hrhs : μ * τ ^ 2 * ε * (τ ^ 2 * ε + u_spike ^ 2) =
        μ * (τ ^ 2 * ε) ^ 2 + μ * (τ ^ 2 * ε) * u_spike ^ 2 := by ring
    have hpos_extra : 0 < μ * (τ ^ 2 * ε) ^ 2 := mul_pos hμ0 (pow_pos hden_pos 2)
    linarith [hexp, hrhs, hpos_extra]

/-- `PI-Split` enlarges MoE top-1 router margin by `(1 + μ)×` over unprojected momentum. -/
theorem pisplit_enlarges_moe_router_stability_margin {d : ℕ}
    (dw h η_perp : Fin d → ℝ) (m δ μ : ℝ)
    (hμ : 0 < μ)
    (hmargin : dotProduct dw h = m)
    (hjitter : dotProduct dw η_perp = -δ)
    (hband_lo : m / (1 + μ) < δ) (hband_hi : δ ≤ m) :
    let h_unproj := h + (1 + μ) • η_perp
    let h_pisplit := h + η_perp
    dotProduct dw h_unproj < 0 ∧
    0 ≤ dotProduct dw h_pisplit := by
  intro h_unproj h_pisplit
  have h1μ : 0 < 1 + μ := by linarith
  have hunp : dotProduct dw h_unproj = m - (1 + μ) * δ := by
    dsimp only [h_unproj]; rw [dotProduct_add, dotProduct_smul, smul_eq_mul, hmargin, hjitter]; ring
  have hpi : dotProduct dw h_pisplit = m - δ := by
    dsimp only [h_pisplit]; rw [dotProduct_add, hmargin, hjitter]; ring
  have hlt : m < δ * (1 + μ) := (div_lt_iff₀ h1μ).mp hband_lo
  exact ⟨by linarith [hunp, hlt], by linarith [hpi, hband_hi]⟩

/-- Coherent parallel streamline amplification `(1 + μ) • h + η_perp` protects MoE routing margins
where unmodified 1-stream `h + η_perp` flips. -/
theorem pisplit_streamline_amplifies_margin_over_1stream {d : ℕ}
    (dw h η_perp : Fin d → ℝ) (m δ μ : ℝ)
    (hmargin : dotProduct dw h = m)
    (hjitter : dotProduct dw η_perp = -δ)
    (hband_lo : m < δ) (hband_hi : δ ≤ (1 + μ) * m) :
    let h_1stream := h + η_perp
    let h_pisplit_par := (1 + μ) • h + η_perp
    dotProduct dw h_1stream < 0 ∧
    0 ≤ dotProduct dw h_pisplit_par := by
  intro h_1stream h_pisplit_par
  have h1 : dotProduct dw h_1stream = m - δ := by
    dsimp only [h_1stream]; rw [dotProduct_add, hmargin, hjitter]; ring
  have hp : dotProduct dw h_pisplit_par = (1 + μ) * m - δ := by
    dsimp only [h_pisplit_par]; rw [dotProduct_add, dotProduct_smul, smul_eq_mul, hmargin, hjitter]; ring
  exact ⟨by linarith [h1, hband_lo], by linarith [hp, hband_hi]⟩

/-- **Depth-Scheduled Polar `PI-Split`** (`L = L_eff - 1` indexing `0 .. L_eff - 1` in
`mini_conserver.py` and `conserver/ffn_moe_and_block.py`):
Linearly ramping `μ(l) = μ_max * (l / L)` gives shallow freedom at `l = 0`, identical first-order
task descent `⟨p, step(l) - h⟩ = ⟨p, u_perp⟩` across all `l`, and strict deep norm contraction at `l = L`. -/
theorem depth_scheduled_polar_pisplit_shallow_freedom_and_deep_echo_contraction {d : ℕ}
    (J_norm : Matrix (Fin d) (Fin d) ℝ) (h p_next u_perp : Fin d → ℝ)
    (c μ_max : ℝ) (L : ℕ) (hL : 1 ≤ L)
    (hScaleInv : J_norm *ᵥ h = 0)
    (hh_pos : 0 < normSq h) (horth : dotProduct h u_perp = 0)
    (hc_pos : 0 < c) (hμ_pos : 0 < μ_max) (hμ_le1 : μ_max ≤ 1) :
    let p : Fin d → ℝ := J_normᵀ *ᵥ p_next
    let μ : ℕ → ℝ := fun l => μ_max * ((l : ℝ) / (L : ℝ))
    let step : ℕ → Fin d → ℝ := fun l => h + ((1 - μ l) * c) • h + u_perp
    (μ 0 = 0 ∧ step 0 = h + c • h + u_perp) ∧
    (∀ l : ℕ, dotProduct p (step l - h) = dotProduct p u_perp) ∧
    (μ L = μ_max ∧ normSq (step L) < normSq (step 0)) := by
  dsimp only
  have hL_pos : (0 : ℝ) < (L : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le zero_lt_one hL)
  have hL_ne : (L : ℝ) ≠ 0 := ne_of_gt hL_pos
  have hph : dotProduct (J_normᵀ *ᵥ p_next) h = 0 := by
    rw [Matrix.mulVec_transpose, ← Matrix.dotProduct_mulVec, hScaleInv, dotProduct_zero]
  have hns_step : ∀ a : ℝ, normSq (h + a • h + u_perp) = (1 + a) ^ 2 * normSq h + normSq u_perp := by
    intro a
    have hcomb : h + a • h = (1 + a) • h := by
      ext i; simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
    rw [hcomb]
    simpa [one_pow, one_mul, one_smul] using normSq_smul_add_orth h u_perp (1 + a) 1 horth
  refine ⟨⟨by simp, by simp⟩, ?_, ⟨by field_simp [hL_ne], ?_⟩⟩
  · intro l
    have hsub : h + ((1 - μ_max * ((l : ℝ) / (L : ℝ))) * c) • h + u_perp - h =
        ((1 - μ_max * ((l : ℝ) / (L : ℝ))) * c) • h + u_perp := by
      ext i; simp only [Pi.add_apply, Pi.sub_apply]; ring
    rw [hsub, dotProduct_add, dotProduct_smul, hph, smul_eq_mul, mul_zero, zero_add]
  · have hμL : μ_max * ((L : ℝ) / (L : ℝ)) = μ_max := by field_simp [hL_ne]
    simp only [Nat.cast_zero, zero_div, mul_zero, sub_zero, one_mul, hμL]
    rw [hns_step ((1 - μ_max) * c), hns_step c]
    have ha_nonneg : 0 ≤ (1 - μ_max) * c := mul_nonneg (by linarith) (le_of_lt hc_pos)
    have ha_lt_c : (1 - μ_max) * c < c := by nlinarith
    have hsq_lt : (1 + (1 - μ_max) * c) ^ 2 < (1 + c) ^ 2 := by nlinarith
    nlinarith

/-! ## 2. `FP32` Master Residual Highway & Low-Bit Echo Rejection -/

/-- Finite-mantissa `BF16` addition deadzone around carrier `h`. -/
def bf16AddDeadzone (Δ h u : ℝ) : ℝ :=
  if |u| < Δ / 2 then h else h + u

/-- **`BF16` Residual Mantissa Stagnation vs. `FP32` Master Stream**:
Updates `|u₀| < Δ / 2` stagnate completely in `BF16` (`h_bf16 = h₀`), losing `L * |u₀|` signal. -/
theorem bf16_residual_mantissa_stagnation_vs_fp32_master_stream
    (L : ℕ) (Δ h₀ u₀ : ℝ) (hL : 0 < L) (hsub : |u₀| < Δ / 2) (hu_ne : u₀ ≠ 0) :
    let h_bf16 := (fun h => bf16AddDeadzone Δ h u₀)^[L] h₀
    let h_fp32 := (fun h => h + u₀)^[L] h₀
    (h_bf16 = h₀) ∧
    (h_fp32 = h₀ + (L : ℝ) * u₀) ∧
    (|h_fp32 - h_bf16| = (L : ℝ) * |u₀| ∧ 0 < |h_fp32 - h_bf16|) := by
  dsimp only
  have hstep_bf16 : ∀ h : ℝ, bf16AddDeadzone Δ h u₀ = h := fun h => by
    unfold bf16AddDeadzone; simp [hsub]
  have hit_bf16_all : ∀ n : ℕ, ∀ h : ℝ, (fun x => bf16AddDeadzone Δ x u₀)^[n] h = h := by
    intro n; induction n with
    | zero => intro h; rfl
    | succ k ih => intro h; simp only [Function.iterate_succ_apply]; rw [hstep_bf16, ih]
  have hit_bf16 : (fun h => bf16AddDeadzone Δ h u₀)^[L] h₀ = h₀ := hit_bf16_all L h₀
  have hit_fp32 : ∀ n : ℕ, ∀ h : ℝ, (fun x => x + u₀)^[n] h = h + (n : ℝ) * u₀ := by
    intro n; induction n with
    | zero => intro h; simp
    | succ k ih => intro h; simp only [Function.iterate_succ_apply, ih, Nat.cast_succ]; ring
  have hfp : (fun h => h + u₀)^[L] h₀ = h₀ + (L : ℝ) * u₀ := hit_fp32 L h₀
  have hdiff : |(h₀ + (L : ℝ) * u₀) - h₀| = (L : ℝ) * |u₀| := by
    have h1 : (h₀ + (L : ℝ) * u₀) - h₀ = (L : ℝ) * u₀ := by ring
    rw [h1, abs_mul, abs_of_nonneg (Nat.cast_nonneg L)]
  have hpos : 0 < (L : ℝ) * |u₀| := mul_pos (Nat.cast_pos.mpr hL) (abs_pos.mpr hu_ne)
  refine ⟨hit_bf16, hfp, ?_⟩
  rw [hit_bf16, hfp]; exact ⟨hdiff, by rwa [hdiff]⟩

/-- Low-bit quantizer step reduction (`relSilu` vs. `silu`) & orthogonal rounding-noise passthrough
via `tangentPiSplit` vs. unprojected momentum amplification. -/
theorem quantization_crest_factor_and_orthogonal_echo_rejection {d : ℕ}
    (g u τ t Q_max μ : ℝ) (h ε_Q : Fin d → ℝ)
    (hg : 0 < g) (hu : 0 < u) (hτ : 0 < τ) (hQ : 0 < Q_max) (hμ : 0 < μ)
    (ht : 2 * τ / g < t) (hh : 0 < normSq h) (horth : dotProduct h ε_Q = 0)
    (hε : ε_Q ≠ 0) :
    (|relSilu τ (t * g) * (t * u)| / Q_max < (silu (t * g) * (t * u)) / Q_max) ∧
    (tangentPiSplit μ τ h ε_Q = h + ε_Q) ∧
    (normSq ((1 + μ) • ε_Q) = (1 + μ) ^ 2 * normSq ε_Q ∧
      normSq ε_Q < normSq ((1 + μ) • ε_Q)) := by
  have ht_pos : 0 < t := lt_of_le_of_lt (div_nonneg (by linarith) (le_of_lt hg)) ht
  have hgt : 2 * τ < t * g := (div_lt_iff₀ hg).mp ht
  have htg_pos : 0 < t * g := mul_pos ht_pos hg
  have hexp_lt1 : Real.exp (-(t * g)) < 1 := Real.exp_lt_one_iff.mpr (by linarith)
  have hden_pos : 0 < 1 + Real.exp (-(t * g)) := by linarith [Real.exp_pos (-(t * g))]
  have hsilu_gt : (1 / 2 : ℝ) * (t * g) < silu (t * g) := by
    unfold silu
    rw [mul_comm (1 / 2 : ℝ), mul_one_div, div_lt_div_iff₀ (by norm_num : (0 : ℝ) < 2) hden_pos]
    nlinarith
  have hrel_le : |relSilu τ (t * g) * (t * u)| ≤ τ * u * t := by
    unfold relSilu silu
    have hrad_pos : 0 < 1 + (t * g / τ) ^ 2 := by positivity
    have hsqrt_pos : 0 < Real.sqrt (1 + (t * g / τ) ^ 2) := Real.sqrt_pos.mpr hrad_pos
    have hs_le : |t * g / (1 + Real.exp (-(t * g)))| ≤ t * g := by
      rw [abs_div, abs_of_pos htg_pos, abs_of_pos hden_pos]
      exact div_le_self (le_of_lt htg_pos) (by linarith [Real.exp_pos (-(t * g))])
    have hcap : |(t * g / (1 + Real.exp (-(t * g)))) / Real.sqrt (1 + (t * g / τ) ^ 2)| ≤ τ := by
      rw [abs_div, abs_of_pos hsqrt_pos, div_le_iff₀ hsqrt_pos]
      have hsq : (t * g) ^ 2 ≤ (τ * Real.sqrt (1 + (t * g / τ) ^ 2)) ^ 2 := by
        rw [mul_pow τ, Real.sq_sqrt (le_of_lt hrad_pos)]
        have hrhs : τ ^ 2 * (1 + (t * g / τ) ^ 2) = τ ^ 2 + (t * g) ^ 2 := by
          field_simp [ne_of_gt hτ]
        linarith [sq_nonneg τ]
      exact le_trans hs_le (by nlinarith [mul_pos hτ hsqrt_pos])
    rw [abs_mul, abs_of_pos (mul_pos ht_pos hu)]
    calc |(t * g / (1 + Real.exp (-(t * g)))) / Real.sqrt (1 + (t * g / τ) ^ 2)| * (t * u)
        ≤ τ * (t * u) := mul_le_mul_of_nonneg_right hcap (le_of_lt (mul_pos ht_pos hu))
      _ = τ * u * t := by ring
  have hnum_lt : |relSilu τ (t * g) * (t * u)| < silu (t * g) * (t * u) := by
    have hmid : τ * u * t < ((1 / 2 : ℝ) * (t * g)) * (t * u) := by
      have h1 := mul_lt_mul_of_pos_right hgt (mul_pos (mul_pos (by norm_num : (0 : ℝ) < 1 / 2) hu) ht_pos)
      linarith
    have hhi : ((1 / 2 : ℝ) * (t * g)) * (t * u) < silu (t * g) * (t * u) :=
      mul_lt_mul_of_pos_right hsilu_gt (mul_pos ht_pos hu)
    linarith
  have hpi : tangentPiSplit μ τ h ε_Q = h + ε_Q := by
    unfold tangentPiSplit
    rw [ite_eq_right_iff.mpr fun hz => absurd hz (ne_of_gt hh)]
    simp [horth]
  have hnorm_smul : normSq ((1 + μ) • ε_Q) = (1 + μ) ^ 2 * normSq ε_Q := by
    unfold normSq; rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring
  have hε_pos : 0 < normSq ε_Q :=
    lt_of_le_of_ne (normSq_nonneg ε_Q) (Ne.symm ((normSq_eq_zero_iff ε_Q).not.mpr hε))
  exact ⟨div_lt_div_of_pos_right hnum_lt hQ, hpi, hnorm_smul,
    by rw [hnorm_smul]; nlinarith [show 1 < (1 + μ) ^ 2 by nlinarith]⟩

/-! ## 3. Birkhoff `mHC` + Port-Covariant `PI-Split` Synthesis -/

/-- Doubly stochastic matrix predicate (Birkhoff polytope). -/
def IsDoublyStochastic {n : ℕ} (M : Matrix (Fin n) (Fin n) ℝ) : Prop :=
  (∀ i j, 0 ≤ M i j) ∧
  (∀ i, ∑ j : Fin n, M i j = 1) ∧
  (∀ j, ∑ i : Fin n, M i j = 1)

/-- Stream-mixing action `(M • S)_i = ∑_j M_{ij} S_j` across `n` residual streams in `ℝ^d`. -/
def mixStreams {n d : ℕ} (M : Matrix (Fin n) (Fin n) ℝ) (S : Fin n → Fin d → ℝ) :
    Fin n → Fin d → ℝ :=
  fun i k => ∑ j : Fin n, M i j * S j k

/-- Birkhoff doubly stochastic stream mixing conserves stream sums and contracts `ℓ₂` energy. -/
theorem birkhoff_mhc_mean_conservation_and_l2_contraction {n d : ℕ}
    (M : Matrix (Fin n) (Fin n) ℝ) (hDS : IsDoublyStochastic M)
    (S : Fin n → Fin d → ℝ) :
    (∀ k : Fin d, ∑ i : Fin n, mixStreams M S i k = ∑ j : Fin n, S j k) ∧
    (∑ i : Fin n, normSq (mixStreams M S i) ≤ ∑ j : Fin n, normSq (S j)) := by
  rcases hDS with ⟨hnn, hrow, hcol⟩
  refine ⟨?_, ?_⟩
  · intro k; unfold mixStreams; rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => by rw [← Finset.sum_mul, hcol j, one_mul]
  · have hcoord : ∀ (i : Fin n) (k : Fin d),
        (mixStreams M S i k) ^ 2 ≤ ∑ j : Fin n, M i j * (S j k) ^ 2 := by
      intro i k
      have hdiff_nn :
          0 ≤ ∑ j₁ : Fin n, ∑ j₂ : Fin n, M i j₁ * M i j₂ * (S j₁ k - S j₂ k) ^ 2 :=
        Finset.sum_nonneg fun j₁ _ => Finset.sum_nonneg fun j₂ _ =>
          mul_nonneg (mul_nonneg (hnn i j₁) (hnn i j₂)) (sq_nonneg _)
      have hid :
          (∑ j₁ : Fin n, ∑ j₂ : Fin n, M i j₁ * M i j₂ * (S j₁ k - S j₂ k) ^ 2) =
            2 * ((∑ j₁ : Fin n, M i j₁) * (∑ j₂ : Fin n, M i j₂ * (S j₂ k) ^ 2) -
                 (∑ j : Fin n, M i j * S j k) ^ 2) := by
        have hexp :
            (∑ j₁ : Fin n, ∑ j₂ : Fin n, M i j₁ * M i j₂ * (S j₁ k - S j₂ k) ^ 2) =
              (∑ j₁ : Fin n, ∑ j₂ : Fin n, (M i j₁ * (S j₁ k) ^ 2) * M i j₂) -
              2 * (∑ j₁ : Fin n, ∑ j₂ : Fin n, (M i j₁ * S j₁ k) * (M i j₂ * S j₂ k)) +
              (∑ j₁ : Fin n, ∑ j₂ : Fin n, M i j₁ * (M i j₂ * (S j₂ k) ^ 2)) := by
          simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun j₁ _ => Finset.sum_congr rfl fun j₂ _ => by ring
        have ht3 :
            (∑ j₁ : Fin n, ∑ j₂ : Fin n, M i j₁ * (M i j₂ * (S j₂ k) ^ 2)) =
              (∑ j₁ : Fin n, M i j₁) * (∑ j₂ : Fin n, M i j₂ * (S j₂ k) ^ 2) := by
          rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun j₁ _ => (Finset.mul_sum _ _ _).symm
        have ht1 :
            (∑ j₁ : Fin n, ∑ j₂ : Fin n, (M i j₁ * (S j₁ k) ^ 2) * M i j₂) =
              (∑ j₁ : Fin n, M i j₁) * (∑ j₂ : Fin n, M i j₂ * (S j₂ k) ^ 2) := by
          rw [Finset.sum_comm]
          have hswap :
              (∑ x : Fin n, ∑ y : Fin n, (M i y * (S y k) ^ 2) * M i x) =
                (∑ x : Fin n, ∑ y : Fin n, M i x * (M i y * (S y k) ^ 2)) :=
            Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => by ring
          rw [hswap, ht3]
        have ht2 :
            (∑ j₁ : Fin n, ∑ j₂ : Fin n, (M i j₁ * S j₁ k) * (M i j₂ * S j₂ k)) =
              (∑ j : Fin n, M i j * S j k) ^ 2 := by
          rw [sq, Finset.sum_mul]
          refine Finset.sum_congr rfl fun j₁ _ => (Finset.mul_sum _ _ _).symm
        rw [hexp, ht1, ht2, ht3]; ring
      rw [hrow i, one_mul] at hid; unfold mixStreams; linarith
    calc
      (∑ i : Fin n, normSq (mixStreams M S i))
          = ∑ i : Fin n, ∑ k : Fin d, (mixStreams M S i k) ^ 2 := rfl
      _ ≤ ∑ i : Fin n, ∑ k : Fin d, ∑ j : Fin n, M i j * (S j k) ^ 2 :=
          Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun k _ => hcoord i k
      _ = ∑ k : Fin d, ∑ j : Fin n, (∑ i : Fin n, M i j) * (S j k) ^ 2 := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun j _ => (Finset.sum_mul _ _ _).symm
      _ = ∑ k : Fin d, ∑ j : Fin n, (S j k) ^ 2 := by
          refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => by rw [hcol j, one_mul]
      _ = ∑ j : Fin n, normSq (S j) := by rw [Finset.sum_comm]; rfl

/-- **Sinkhorn Permutation Obstruction to Naive Lane-Wise Subtraction**:
Every permutation matrix `P_σ` (`σ : Equiv.Perm (Fin n)`) lies in the Birkhoff polytope
`IsDoublyStochastic P_σ` and acts as `(mixStreams P_σ S) i = S (σ i)`, so whenever `S (σ i₀) ≠ S i₀`,
naive lane-wise velocity `mixStreams P_σ S i₀ - S i₀` injects nonzero phantom drift `μ • (S (σ i₀) - S i₀) ≠ 0`,
whereas `P_σ`-covariant transport `mixStreams P_σ S i₀ - S (σ i₀)` is identically zero. -/
theorem naive_lanewise_pisplit_sinkhorn_permutation_obstruction {n d : ℕ}
    (σ : Equiv.Perm (Fin n)) (S : Fin n → Fin d → ℝ) (i₀ : Fin n) (μ : ℝ)
    (hs : S (σ i₀) ≠ S i₀) (hμ : μ ≠ 0) :
    let P : Matrix (Fin n) (Fin n) ℝ := Matrix.of fun i j => if σ i = j then 1 else 0
    IsDoublyStochastic P ∧
    (∀ i : Fin n, mixStreams P S i = S (σ i)) ∧
    (mixStreams P S i₀ - S i₀ ≠ 0 ∧ μ • (mixStreams P S i₀ - S i₀) ≠ 0) ∧
    (mixStreams P S i₀ - S (σ i₀) = 0) := by
  dsimp only
  set P : Matrix (Fin n) (Fin n) ℝ := Matrix.of fun i j => if σ i = j then 1 else 0
  have hmix : ∀ i : Fin n, mixStreams P S i = S (σ i) := by
    intro i; ext k; unfold mixStreams
    simp only [P, Matrix.of_apply, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq,
      Finset.mem_univ, ↓reduceIte]
  have hDS : IsDoublyStochastic P := by
    refine ⟨fun i j => ?_, fun i => ?_, fun j => ?_⟩
    · simp only [P, Matrix.of_apply]; split_ifs <;> norm_num
    · simp only [P, Matrix.of_apply, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
    · simp only [P, Matrix.of_apply]
      have hbij : (∑ i : Fin n, if σ i = j then (1 : ℝ) else 0) =
          ∑ x : Fin n, if x = j then (1 : ℝ) else 0 :=
        Equiv.sum_comp σ (fun x => if x = j then (1 : ℝ) else 0)
      rw [hbij]
      simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  refine ⟨hDS, hmix, ⟨?_, ?_⟩, ?_⟩
  · rw [hmix i₀]; exact sub_ne_zero.mpr hs
  · rw [hmix i₀]; exact smul_ne_zero hμ (sub_ne_zero.mpr hs)
  · rw [hmix i₀, sub_self]

/-- Collinear broadcast writeback inflates common-mode norm and degrades `mHC` diversity. -/
theorem mhc_collinear_writeback_common_mode_synchronization {d : ℕ}
    (s_bar u_perp s_a s_b : Fin d → ℝ)
    (β c_par V_disp : ℝ)
    (hs_pos : 0 < normSq s_bar)
    (horth : dotProduct s_bar u_perp = 0)
    (hβ : 0 < β) (hc : 0 < c_par) (hV : 0 < V_disp) :
    let u := c_par • s_bar + u_perp
    let s_bar_echo := s_bar + β • u
    let s_bar_orth := s_bar + β • u_perp
    ((s_a + β • u) - (s_b + β • u) = s_a - s_b) ∧
    (normSq s_bar_echo = (1 + β * c_par) ^ 2 * normSq s_bar + β ^ 2 * normSq u_perp) ∧
    (normSq s_bar_orth < normSq s_bar_echo) ∧
    (V_disp / (normSq s_bar_echo + V_disp) < V_disp / (normSq s_bar_orth + V_disp)) := by
  dsimp only
  have hexp_echo :
      normSq (s_bar + β • (c_par • s_bar + u_perp)) =
        (1 + β * c_par) ^ 2 * normSq s_bar + β ^ 2 * normSq u_perp := by
    have hlin : s_bar + β • (c_par • s_bar + u_perp) = (1 + β * c_par) • s_bar + β • u_perp := by
      ext j; simp [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
    rw [hlin, normSq_smul_add_orth s_bar u_perp (1 + β * c_par) β horth]
  have hexp_orth :
      normSq (s_bar + β • u_perp) = normSq s_bar + β ^ 2 * normSq u_perp := by
    have hlin : s_bar + β • u_perp = (1 : ℝ) • s_bar + β • u_perp := by ext j; simp
    rw [hlin, normSq_smul_add_orth s_bar u_perp 1 β horth]; ring
  have hβc : 0 < β * c_par := mul_pos hβ hc
  have hsq_gt : 1 < (1 + β * c_par) ^ 2 := by nlinarith
  have hnorm_lt : normSq (s_bar + β • u_perp) < normSq (s_bar + β • (c_par • s_bar + u_perp)) := by
    rw [hexp_orth, hexp_echo]; nlinarith [mul_lt_mul_of_pos_right hsq_gt hs_pos]
  refine ⟨by ext j; simp, hexp_echo, hnorm_lt, ?_⟩
  have hu_nn : 0 ≤ normSq u_perp := normSq_nonneg u_perp
  have hden_orth_pos : 0 < normSq (s_bar + β • u_perp) + V_disp := by
    rw [hexp_orth]; nlinarith [sq_nonneg β, hu_nn]
  exact div_lt_div_of_pos_left hV hden_orth_pos (by linarith)

/-- Port-covariant `mHC + PI-Split` is `S_k`-invariant and strictly improves diversity. -/
theorem port_covariant_mhc_pisplit_strict_deduplication_and_permutation_invariance {k d : ℕ}
    (S : Fin k → (Fin d → ℝ)) (α : Fin k → ℝ) (σ : Equiv.Perm (Fin k))
    (x_in u_perp : Fin d → ℝ) (c_par γ β V_disp : ℝ)
    (hx_pos : 0 < normSq x_in) (horth : dotProduct x_in u_perp = 0)
    (hc : 0 < c_par) (hγ0 : 0 < γ) (hγ1 : γ ≤ 1)
    (hβ : 0 < β) (hV : 0 < V_disp) :
    let u := c_par • x_in + u_perp
    let u_PI := ((1 - γ) * c_par) • x_in + u_perp
    let s_mhc := x_in + β • u
    let s_mhc_pi := x_in + β • u_PI
    ((∑ i : Fin k, α (σ i) • S (σ i)) = ∑ i : Fin k, α i • S i) ∧
    (normSq u_PI < normSq u ∧
      ∀ v : Fin d → ℝ, dotProduct v x_in = 0 → dotProduct v u_PI = dotProduct v u) ∧
    (V_disp / (normSq s_mhc + V_disp) < V_disp / (normSq s_mhc_pi + V_disp)) := by
  dsimp only
  have h1mγ_nn : 0 ≤ 1 - γ := by linarith
  have h1mγ_lt1 : 1 - γ < 1 := by linarith
  refine ⟨Equiv.sum_comp σ (fun i => α i • S i), ⟨?_, ?_⟩, ?_⟩
  · have hu_norm : normSq (c_par • x_in + u_perp) = c_par ^ 2 * normSq x_in + normSq u_perp := by
      simpa [one_pow, one_mul, one_smul] using normSq_smul_add_orth x_in u_perp c_par 1 horth
    have hupi_norm :
        normSq (((1 - γ) * c_par) • x_in + u_perp) =
          ((1 - γ) ^ 2 * c_par ^ 2) * normSq x_in + normSq u_perp := by
      have h1 := normSq_smul_add_orth x_in u_perp ((1 - γ) * c_par) 1 horth
      simpa [one_pow, one_mul, one_smul, mul_pow] using h1
    rw [hu_norm, hupi_norm]
    have hsq1 : (1 - γ) ^ 2 < 1 := by nlinarith [h1mγ_nn, h1mγ_lt1]
    have hc2x : 0 < c_par ^ 2 * normSq x_in := mul_pos (pow_pos hc 2) hx_pos
    nlinarith [mul_lt_mul_of_pos_right hsq1 hc2x]
  · intro v hvx; simp [dotProduct_add, dotProduct_smul, hvx]
  · have hmhc_norm :
        normSq (x_in + β • (c_par • x_in + u_perp)) =
          (1 + β * c_par) ^ 2 * normSq x_in + β ^ 2 * normSq u_perp := by
      have hlin : x_in + β • (c_par • x_in + u_perp) = (1 + β * c_par) • x_in + β • u_perp := by
        ext j; simp [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
      rw [hlin, normSq_smul_add_orth x_in u_perp (1 + β * c_par) β horth]
    have hpi_norm :
        normSq (x_in + β • (((1 - γ) * c_par) • x_in + u_perp)) =
          (1 + β * ((1 - γ) * c_par)) ^ 2 * normSq x_in + β ^ 2 * normSq u_perp := by
      have hlin : x_in + β • (((1 - γ) * c_par) • x_in + u_perp) =
          (1 + β * ((1 - γ) * c_par)) • x_in + β • u_perp := by
        ext j; simp [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
      rw [hlin, normSq_smul_add_orth x_in u_perp (1 + β * ((1 - γ) * c_par)) β horth]
    have hcoeff_lt : 1 + β * ((1 - γ) * c_par) < 1 + β * c_par :=
      by nlinarith [mul_pos hβ (mul_pos hγ0 hc)]
    have hcoeff_pos : 0 < 1 + β * ((1 - γ) * c_par) := by
      have hnn : 0 ≤ β * ((1 - γ) * c_par) :=
        mul_nonneg (le_of_lt hβ) (mul_nonneg h1mγ_nn (le_of_lt hc))
      linarith
    have hsq_lt : (1 + β * ((1 - γ) * c_par)) ^ 2 < (1 + β * c_par) ^ 2 := by
      nlinarith [hcoeff_lt, hcoeff_pos]
    have hnorm_lt :
        normSq (x_in + β • (((1 - γ) * c_par) • x_in + u_perp)) <
          normSq (x_in + β • (c_par • x_in + u_perp)) := by
      rw [hpi_norm, hmhc_norm]; nlinarith [mul_lt_mul_of_pos_right hsq_lt hx_pos]
    have hden_pi_pos :
        0 < normSq (x_in + β • (((1 - γ) * c_par) • x_in + u_perp)) + V_disp := by
      linarith [normSq_nonneg (x_in + β • (((1 - γ) * c_par) • x_in + u_perp))]
    exact div_lt_div_of_pos_left hV hden_pi_pos (by linarith)

/-- Row-stochastic Sinkhorn non-amplification & tightened `mHC + PI-Split` stability. -/
theorem port_covariant_mhc_pisplit_tightened_convex_stability_bound {k : ℕ}
    (w s : Fin k → ℝ) (M β_max E_par E_perp γ : ℝ)
    (hw_nn : ∀ j, 0 ≤ w j) (hw_sum : ∑ j, w j = 1)
    (hs_bd : ∀ j, |s j| ≤ M)
    (hβ : 0 < β_max) (hEpar : 0 < E_par)
    (hγ0 : 0 < γ) (hγ1 : γ ≤ 1) :
    (|∑ j, w j * s j| ≤ M) ∧
    (M + β_max * ((1 - γ) ^ 2 * E_par + E_perp) < M + β_max * (E_par + E_perp)) := by
  refine ⟨?_, ?_⟩
  · calc
      |∑ j, w j * s j| ≤ ∑ j, |w j * s j| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ j, w j * |s j| := Finset.sum_congr rfl fun j _ => by rw [abs_mul, abs_of_nonneg (hw_nn j)]
      _ ≤ ∑ j, w j * M := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hs_bd j) (hw_nn j)
      _ = (∑ j, w j) * M := by rw [← Finset.sum_mul]
      _ = M := by rw [hw_sum, one_mul]
  · have h1mγ_nn : 0 ≤ 1 - γ := by linarith
    have h1mγ_lt1 : (1 - γ) ^ 2 < 1 := by nlinarith
    have hE_lt : (1 - γ) ^ 2 * E_par + E_perp < E_par + E_perp := by
      nlinarith [mul_lt_mul_of_pos_right h1mγ_lt1 hEpar]
    nlinarith [mul_lt_mul_of_pos_left hE_lt hβ]

/-- Effective iso-token multi-lane capacity ordering `C_{1d} < C_{mHC} < C_{mHC + PI} ≤ B C₁`
grounded in orthogonal innovation preservation vs. `(1 - γ)²` parallel echo contraction on `ℝ^d`. -/
theorem port_covariant_mhc_pisplit_effective_capacity_dominance {d : ℕ}
    (h u_perp : Fin d → ℝ) (c_par C₁ B ρ_echo γ : ℝ)
    (hh : 0 < normSq h) (horth : dotProduct h u_perp = 0) (hc : c_par ≠ 0)
    (hC : 0 < C₁) (hB : 1 < B)
    (hρ0 : 0 < ρ_echo) (hρ1 : ρ_echo < 1)
    (hγ0 : 0 < γ) (hγ1 : γ ≤ 1) :
    let extra := (B - 1) * C₁
    let C_1d_pi := C₁
    let C_mhc := C₁ + (1 - ρ_echo) * extra
    let C_mhc_pi := C₁ + (1 - (1 - γ) ^ 2 * ρ_echo) * extra
    (normSq (((1 - γ) * c_par) • h + u_perp) < normSq (c_par • h + u_perp)) ∧
    (C_1d_pi < C_mhc ∧ C_mhc < C_mhc_pi ∧ C_mhc_pi ≤ B * C₁) := by
  dsimp only
  have hextra_pos : 0 < (B - 1) * C₁ := mul_pos (by linarith) hC
  have h1mρ_pos : 0 < 1 - ρ_echo := by linarith
  have h1mγ_nn : 0 ≤ 1 - γ := by linarith
  have h1mγ_sq_nn : 0 ≤ (1 - γ) ^ 2 := sq_nonneg (1 - γ)
  have h1mγ_sq_lt1 : (1 - γ) ^ 2 < 1 := by nlinarith
  have hn1 : normSq (((1 - γ) * c_par) • h + u_perp) =
      ((1 - γ) * c_par) ^ 2 * normSq h + normSq u_perp := by
    simpa [one_pow, one_mul, one_smul] using normSq_smul_add_orth h u_perp ((1 - γ) * c_par) 1 horth
  have hn2 : normSq (c_par • h + u_perp) = c_par ^ 2 * normSq h + normSq u_perp := by
    simpa [one_pow, one_mul, one_smul] using normSq_smul_add_orth h u_perp c_par 1 horth
  have hc2_pos : 0 < c_par ^ 2 * normSq h := mul_pos (sq_pos_of_ne_zero hc) hh
  refine ⟨by rw [hn1, hn2]; rw [mul_pow]; nlinarith [mul_lt_mul_of_pos_right h1mγ_sq_lt1 hc2_pos],
    by nlinarith [mul_pos h1mρ_pos hextra_pos], ?_, ?_⟩
  · have hρ_shrink : (1 - γ) ^ 2 * ρ_echo < ρ_echo := by
      nlinarith [mul_lt_mul_of_pos_right h1mγ_sq_lt1 hρ0]
    linarith [mul_lt_mul_of_pos_right (by linarith : 1 - ρ_echo < 1 - (1 - γ) ^ 2 * ρ_echo) hextra_pos]
  · have hwaste_nn : 0 ≤ ((1 - γ) ^ 2 * ρ_echo) * ((B - 1) * C₁) :=
      mul_nonneg (mul_nonneg h1mγ_sq_nn (le_of_lt hρ0)) (le_of_lt hextra_pos)
    nlinarith

end

end Conserver
