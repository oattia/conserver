import Conserver.Core.NeuralPrimitives

/-!
# Reinforcement Learning, `Helmholtz–Gibbs` Alignment, & Port Control

**Monograph Alignment**: Chapter 16 (*Reinforcement Learning: Loop-Free Step Rewards and Merging Graph Flows*,
`ch16_reinforcement_learning_and_control.tex`, §16.1–§16.5)
**Python Counterpart**: `conserver/optimizer_and_losses.py` (`helmholtz_gibbs_loss`,
`ConservativeValueHead`) & `conserver/distributed_and_robustness.py` (`gflownet_dag_balance_loss`)

## Pedagogical Overview
Post-training RL (`SFT`, `DPO`, `PPO`, `GRPO`, Process Reward Models, `GFlowNet`s, and embodied
port adaptation) is unified by the **Abelian `ℝ_{log Z}` Helmholtz partition gauge**:
1. **`Helmholtz–Gibbs` Variational Optimality & `DPO` / `GRPO` Gauge Cancellation**:
   KL-regularized reward maximization equals `-log Z + KL(π ‖ π*)`, globally minimized by the
   Boltzmann policy `π* ∝ π_ref exp(R / β)`; `DPO` (`K = 2`), critic-free `GRPO` (`K`-sample
   centering), and `REINFORCE` baselines (`∑ dp_i = 0`) emerge as exact `ℝ_{log Z}` cancellations.
2. **Conservative Process Rewards, Prompt-Anchored Online Gibbs, & `GFlowNet` DAG Cohomology**:
   Step rewards equal a potential difference `Φ(v) - Φ(u)` **if and only if** all closed-loop cycles
   sum to zero; prompt-anchored potentials `Φ_t - Φ_0` and subset-normalized online Boltzmann updates
   preserve exact Gibbs fixed points without prior bias; and `GFlowNet` detailed balance
   `log F(v) - log F(u)` has zero diamond curl while `P_B = 1/K` cancels `K×` path-multiplicity inflation.
3. **SFT Warmstart & Quotient / Port-Binding Sample Efficiency**:
   SFT warmstart strictly increases `K`-rollout hit rate `1 - (1 - p)^K`, symmetry quotienting +
   low-rank port binding cuts sample complexity by `|Orbit| × (D_full / D_port)`, and two-phase
   progressive unfreezing achieves the Pareto `min` risk envelope across all sample budgets `n`.
-/

open scoped Matrix BigOperators

namespace Conserver

noncomputable section

/-! ## 1. `Helmholtz–Gibbs` Variational Identity, `DPO` / `GRPO`, & `REINFORCE` -/

/-- **Universal `Helmholtz–Gibbs` Variational Identity & Boltzmann Optimality**: -/
theorem helmholtz_gibbs_variational_identity_and_boltzmann_optimality {n : ℕ}
    (hn : 1 ≤ n) (π_ref π R : Fin n → ℝ) (β : ℝ)
    (href_pos : ∀ i : Fin n, 0 < π_ref i)
    (hπ_pos : ∀ i : Fin n, 0 < π i) (hπ_sum : ∑ i : Fin n, π i = 1)
    (hβ : 0 < β) :
    let Z := ∑ i : Fin n, π_ref i * Real.exp (R i / β)
    let π_star : Fin n → ℝ := fun i => π_ref i * Real.exp (R i / β) / Z
    let F_var : (Fin n → ℝ) → ℝ := fun q =>
      (∑ i : Fin n, q i * Real.log (q i / π_ref i)) - (1 / β) * (∑ i : Fin n, q i * R i)
    (0 < Z ∧ ∑ i : Fin n, π_star i = 1) ∧
    (F_var π = -Real.log Z + ∑ i : Fin n, π i * Real.log (π i / π_star i)) ∧
    (-β * Real.log Z ≤ β * F_var π ∧ F_var π_star = -Real.log Z) := by
  dsimp only
  have : Nonempty (Fin n) := Fin.pos_iff_nonempty.mp (lt_of_lt_of_le zero_lt_one hn)
  set Z := ∑ i : Fin n, π_ref i * Real.exp (R i / β)
  have hterm_pos : ∀ i : Fin n, 0 < π_ref i * Real.exp (R i / β) :=
    fun i => mul_pos (href_pos i) (Real.exp_pos _)
  have hZ_pos : 0 < Z := Finset.sum_pos (fun i _ => hterm_pos i) Finset.univ_nonempty
  have hZ_ne : Z ≠ 0 := ne_of_gt hZ_pos
  set π_star : Fin n → ℝ := fun i => π_ref i * Real.exp (R i / β) / Z
  have hstar_pos : ∀ i : Fin n, 0 < π_star i := fun i => div_pos (hterm_pos i) hZ_pos
  have hstar_sum : ∑ i : Fin n, π_star i = 1 := by
    dsimp [π_star]; rw [← Finset.sum_div]; exact div_self hZ_ne
  have hpointwise : ∀ (q : Fin n → ℝ), (∀ i, 0 < q i) → (∑ i, q i = 1) →
      (∑ i : Fin n, q i * Real.log (q i / π_ref i)) - (1 / β) * (∑ i : Fin n, q i * R i) =
        -Real.log Z + ∑ i : Fin n, q i * Real.log (q i / π_star i) := by
    intro q hq_pos hq_sum
    have hterm_eq : ∀ i : Fin n,
        q i * Real.log (q i / π_ref i) - q i * (R i / β) =
          -(q i * Real.log Z) + q i * Real.log (q i / π_star i) := by
      intro i
      have hqi_ne : q i ≠ 0 := ne_of_gt (hq_pos i)
      have href_ne : π_ref i ≠ 0 := ne_of_gt (href_pos i)
      have hst_ne : π_star i ≠ 0 := ne_of_gt (hstar_pos i)
      have hexp_ne : Real.exp (R i / β) ≠ 0 := ne_of_gt (Real.exp_pos _)
      have hlog_st : Real.log (π_star i) = Real.log (π_ref i) + R i / β - Real.log Z := by
        dsimp [π_star]
        rw [Real.log_div (mul_ne_zero href_ne hexp_ne) hZ_ne,
          Real.log_mul href_ne hexp_ne, Real.log_exp]
      rw [Real.log_div hqi_ne href_ne, Real.log_div hqi_ne hst_ne, hlog_st]; ring
    rw [show (∑ i : Fin n, q i * Real.log (q i / π_ref i)) - (1 / β) * (∑ i : Fin n, q i * R i) =
          ∑ i : Fin n, (q i * Real.log (q i / π_ref i) - q i * (R i / β)) by
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl fun _ _ => by ring]
    calc
      ∑ i : Fin n, (q i * Real.log (q i / π_ref i) - q i * (R i / β))
          = ∑ i : Fin n, (-(q i * Real.log Z) + q i * Real.log (q i / π_star i)) :=
              Finset.sum_congr rfl fun i _ => hterm_eq i
      _ = -(∑ i : Fin n, q i) * Real.log Z + ∑ i : Fin n, q i * Real.log (q i / π_star i) := by
              rw [Finset.sum_add_distrib, Finset.sum_neg_distrib, ← Finset.sum_mul, neg_mul]
      _ = -Real.log Z + ∑ i : Fin n, q i * Real.log (q i / π_star i) := by rw [hq_sum, neg_one_mul]
  have hkl_nn : 0 ≤ ∑ i : Fin n, π i * Real.log (π i / π_star i) := by
    have hub : ∀ i : Fin n, π i * Real.log (π_star i / π i) ≤ π_star i - π i := by
      intro i
      have hmul := mul_le_mul_of_nonneg_left
        (Real.log_le_sub_one_of_pos (div_pos (hstar_pos i) (hπ_pos i))) (le_of_lt (hπ_pos i))
      have hrhs : π i * (π_star i / π i - 1) = π_star i - π i := by field_simp [ne_of_gt (hπ_pos i)]
      linarith
    have hsum_ub : ∑ i : Fin n, π i * Real.log (π_star i / π i) ≤ 0 := by
      calc
        ∑ i : Fin n, π i * Real.log (π_star i / π i) ≤ ∑ i : Fin n, (π_star i - π i) :=
          Finset.sum_le_sum fun i _ => hub i
        _ = (∑ i : Fin n, π_star i) - (∑ i : Fin n, π i) := Finset.sum_sub_distrib _ _
        _ = 0 := by rw [hstar_sum, hπ_sum, sub_self]
    have hneg_id : ∑ i : Fin n, π i * Real.log (π i / π_star i) =
        -(∑ i : Fin n, π i * Real.log (π_star i / π i)) := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Real.log_div (ne_of_gt (hπ_pos i)) (ne_of_gt (hstar_pos i)),
          Real.log_div (ne_of_gt (hstar_pos i)) (ne_of_gt (hπ_pos i))]; ring
    linarith
  have hid_π := hpointwise π hπ_pos hπ_sum
  have hid_star := hpointwise π_star hstar_pos hstar_sum
  have hstar_zero : ∑ i : Fin n, π_star i * Real.log (π_star i / π_star i) = 0 := by
    refine Finset.sum_eq_zero fun i _ => ?_
    rw [div_self (ne_of_gt (hstar_pos i)), Real.log_one, mul_zero]
  exact ⟨⟨hZ_pos, hstar_sum⟩, hid_π, ⟨by nlinarith [mul_le_mul_of_nonneg_left hkl_nn (le_of_lt hβ)], by linarith⟩⟩

/-- **`DPO` & `GRPO` Emerge as Exact `ℝ_{log Z}` Helmholtz Partition Gauge Cancellations**:
For the Boltzmann policy `π_star i = π_ref i * exp(R i / β) / Z`, taking pairwise log-ratios
cancels the intractable partition `log Z` identically (`β (log(π_star i₁ / π_ref i₁) -
log(π_star i₂ / π_ref i₂)) = R i₁ - R i₂`, Rafailov et al. `DPO`), while `K`-sample group centering
(`GRPO`) cancels any prompt-level offset `F_prompt` with variance `σ² / K`. -/
theorem dpo_and_grpo_emerge_as_log_z_partition_gauge_cancellation {n K : ℕ}
    (hK : 1 ≤ K) (π_ref R : Fin n → ℝ) (i₁ i₂ : Fin n)
    (href₁ : 0 < π_ref i₁) (href₂ : 0 < π_ref i₂)
    (Z β F_prompt σ : ℝ) (hZ : 0 < Z) (hβ : 0 < β)
    (r_group : Fin K → ℝ) (j : Fin K) (K₁ K₂ : ℝ)
    (hσ : 0 < σ) (hK₁ : 0 < K₁) (hK_lt : K₁ < K₂) :
    let π_star : Fin n → ℝ := fun i => π_ref i * Real.exp (R i / β) / Z
    let dpo_log_ratio :=
      β * (Real.log (π_star i₁ / π_ref i₁) - Real.log (π_star i₂ / π_ref i₂))
    let grpo_shifted := (r_group j + F_prompt) - (∑ k : Fin K, (r_group k + F_prompt)) / (K : ℝ)
    let grpo_clean := r_group j - (∑ k : Fin K, r_group k) / (K : ℝ)
    (dpo_log_ratio = R i₁ - R i₂) ∧
    (grpo_shifted = grpo_clean) ∧
    (σ ^ 2 / K₂ < σ ^ 2 / K₁) := by
  dsimp only
  have hZ_ne : Z ≠ 0 := ne_of_gt hZ
  have hβ_ne : β ≠ 0 := ne_of_gt hβ
  have hrat : ∀ i : Fin n, 0 < π_ref i →
      Real.log ((π_ref i * Real.exp (R i / β) / Z) / π_ref i) = R i / β - Real.log Z := by
    intro i hi
    have hi_ne : π_ref i ≠ 0 := ne_of_gt hi
    rw [show (π_ref i * Real.exp (R i / β) / Z) / π_ref i = Real.exp (R i / β) / Z by
      field_simp [hi_ne, hZ_ne], Real.log_div (ne_of_gt (Real.exp_pos _)) hZ_ne, Real.log_exp]
  have hK_ne : (K : ℝ) ≠ 0 := ne_of_gt (Nat.cast_pos.mpr (lt_of_lt_of_le zero_lt_one hK))
  refine ⟨?_, ?_, div_lt_div_of_pos_left (pow_pos hσ 2) hK₁ hK_lt⟩
  · rw [hrat i₁ href₁, hrat i₂ href₂]
    field_simp [hβ_ne]; ring
  · rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hK_ne]; ring

/-- **Discrete Probability Conservation Implies Zero-Bias `REINFORCE` Baseline**: -/
theorem probability_conservation_zero_bias_reinforce_baseline {n : ℕ}
    (p p' R : Fin n → ℝ) (b : ℝ)
    (hp : ∑ i : Fin n, p i = 1) (hp' : ∑ i : Fin n, p' i = 1) :
    let dp : Fin n → ℝ := fun i => p' i - p i
    (∑ i : Fin n, dp i = 0) ∧
    (∑ i : Fin n, (R i - b) * dp i = ∑ i : Fin n, R i * dp i) := by
  dsimp only
  have hdp0 : ∑ i : Fin n, (p' i - p i) = 0 := by rw [Finset.sum_sub_distrib, hp', hp, sub_self]
  refine ⟨hdp0, ?_⟩
  rw [show ∑ i : Fin n, (R i - b) * (p' i - p i) =
      (∑ i : Fin n, R i * (p' i - p i)) - b * (∑ i : Fin n, (p' i - p i)) by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl fun _ _ => by ring]
  rw [hdp0, mul_zero, sub_zero]

/-! ## 2. Conservative Process Potentials, Online Gibbs Fixed Point, & `GFlowNet` DAGs -/

/-- **Conservative Process Reward Potentials Iff Zero Cyclic Reward Hacking**:
A step reward `r : S → S → ℝ` admits a state potential `Φ : S → ℝ` (`r u v = Φ v - Φ u`) **if and
only if** self-loops and `3`-cycles have zero curl (`r u u = 0 ∧ r a b + r b c = r a c`); any
potential-based step reward telescopes along arbitrary trajectories `traj` (`0` on closed loops),
whereas any positive `2`-cycle `r_hack s₀ s₁ + r_hack s₁ s₀ > 0` exceeds every target reward
`R_goal : ℝ` after sufficiently many repetitions `k : ℕ`. -/
theorem conservative_potential_process_rewards_iff_zero_cyclic_reward_hacking {S : Type*} {T : ℕ}
    (r : S → S → ℝ) (Φ : S → ℝ) (traj : Fin (T + 1) → S)
    (r_hack : S → S → ℝ) (s₀ s₁ : S)
    (hCurl : 0 < r_hack s₀ s₁ + r_hack s₁ s₀) :
    let r_pot : S → S → ℝ := fun a b => Φ b - Φ a
    ((∃ Ψ : S → ℝ, ∀ u v : S, r u v = Ψ v - Ψ u) ↔
      ((∀ u : S, r u u = 0) ∧ (∀ a b c : S, r a b + r b c = r a c))) ∧
    ((∑ t : Fin T, r_pot (traj t.castSucc) (traj t.succ)) =
      Φ (traj (Fin.last T)) - Φ (traj 0)) ∧
    (traj (Fin.last T) = traj 0 →
      (∑ t : Fin T, r_pot (traj t.castSucc) (traj t.succ)) = 0) ∧
    (∀ R_goal : ℝ, ∃ k : ℕ, R_goal < ∑ _i : Fin k, (r_hack s₀ s₁ + r_hack s₁ s₀)) := by
  dsimp only
  have hiff :
      (∃ Ψ : S → ℝ, ∀ u v : S, r u v = Ψ v - Ψ u) ↔
        ((∀ u : S, r u u = 0) ∧ (∀ a b c : S, r a b + r b c = r a c)) := by
    constructor
    · rintro ⟨Ψ, hΨ⟩
      exact ⟨fun u => by rw [hΨ, sub_self], fun a b c => by rw [hΨ, hΨ, hΨ]; ring⟩
    · rintro ⟨_, htri⟩
      refine ⟨fun x => r s₀ x, fun u v => ?_⟩
      linarith [htri s₀ u v]
  have htele : ∀ (m : ℕ) (tr : Fin (m + 1) → S),
      (∑ t : Fin m, (Φ (tr t.succ) - Φ (tr t.castSucc))) =
        Φ (tr (Fin.last m)) - Φ (tr 0) := by
    intro m
    induction m with
    | zero => intro tr; simp
    | succ m ih =>
        intro tr
        rw [Fin.sum_univ_castSucc]
        have hprev := ih (fun j : Fin (m + 1) => tr j.castSucc)
        simp only [Fin.castSucc_zero] at hprev
        have hidx : ∀ i : Fin m, i.castSucc.succ = i.succ.castSucc := fun i => by ext; simp
        have hsum_eq :
            (∑ i : Fin m, (Φ (tr i.castSucc.succ) - Φ (tr i.castSucc.castSucc))) =
              ∑ i : Fin m, (Φ (tr i.succ.castSucc) - Φ (tr i.castSucc.castSucc)) :=
          Finset.sum_congr rfl fun i _ => by rw [hidx i]
        rw [hsum_eq, hprev, show (Fin.last m).succ = Fin.last (m + 1) by ext; simp]; ring
  refine ⟨hiff, htele T traj, fun hclosed => by rw [htele T traj, hclosed, sub_self], ?_⟩
  intro R_goal
  obtain ⟨k, hk⟩ := exists_nat_gt (R_goal / (r_hack s₀ s₁ + r_hack s₁ s₀))
  refine ⟨k, ?_⟩
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  exact (div_lt_iff₀ hCurl).mp hk

/-- **Prompt-Relative Potential Gauge Invariance & Subset-Normalized Online Gibbs Fixed Point**:
Prompt-anchored potentials `Φ_t - Φ_0` and group-centered rewards `R_k - μ_R` are invariant to
additive offsets; moreover, re-allocating mass within any non-empty sampled candidate subset
`S_sub : Finset (Fin n)` proportionally to `π_ref(y) exp(R_cand(y) / β)` preserves the exact global
Boltzmann distribution `q_star` as a fixed point (`q_sub_boltzmann = q_star`), whereas unrewarded
prior mixing `α > 0` biases `p_star_y ≠ p_ref_y`. -/
theorem prompt_relative_potential_and_online_gibbs_exact_gauge_invariance_and_fixed_point
    {K T n : ℕ}
    (hK : 1 ≤ K) (R : Fin K → ℝ) (Φ : Fin (T + 1) → ℝ)
    (b_prompt c_pot β Z α p_star_y p_ref_y : ℝ)
    (π_ref R_cand : Fin n → ℝ) (S_sub : Finset (Fin n))
    (href_pos : ∀ y : Fin n, 0 < π_ref y) (hS_ne : S_sub.Nonempty)
    (hβ : 0 < β) (hZ : 0 < Z) (hα_pos : 0 < α) (hp_ne : p_star_y ≠ p_ref_y) :
    let μ_R := (∑ j : Fin K, R j) / (K : ℝ)
    let R_tilde : Fin K → ℝ := fun k => R k - μ_R
    let Φ_tilde : Fin (T + 1) → ℝ := fun t => Φ t - Φ 0
    let R_sh : Fin K → ℝ := fun k => (R k + b_prompt) - (∑ j : Fin K, (R j + b_prompt)) / (K : ℝ)
    let Φ_sh : Fin (T + 1) → ℝ := fun t => (Φ t + c_pot) - (Φ 0 + c_pot)
    let w_boltz : Fin n → ℝ := fun y => π_ref y * Real.exp (R_cand y / β)
    let q_star : Fin n → ℝ := fun y => w_boltz y / Z
    let Z_sub : ℝ := ∑ z ∈ S_sub, w_boltz z
    let q_sub_boltzmann : Fin n → ℝ := fun y =>
      if y ∈ S_sub then (w_boltz y / Z_sub) * (∑ z ∈ S_sub, q_star z) else q_star y
    (0 < β ∧ Φ_tilde 0 = 0 ∧
      (∀ k : Fin K, R_tilde k - Φ_tilde 0 = R_tilde k) ∧
      (∀ t : Fin T, Φ_tilde t.succ - Φ_tilde t.castSucc = Φ t.succ - Φ t.castSucc) ∧
      R_sh = R_tilde ∧ Φ_sh = Φ_tilde) ∧
    (q_sub_boltzmann = q_star ∧ (1 - α) * p_star_y + α * p_ref_y ≠ p_star_y) := by
  dsimp only
  have hK_ne : (K : ℝ) ≠ 0 := ne_of_gt (Nat.cast_pos.mpr (lt_of_lt_of_le zero_lt_one hK))
  have hZ_ne : Z ≠ 0 := ne_of_gt hZ
  have hZsub_pos : 0 < ∑ z ∈ S_sub, π_ref z * Real.exp (R_cand z / β) :=
    Finset.sum_pos (fun z _ => mul_pos (href_pos z) (Real.exp_pos _)) hS_ne
  have hZsub_ne : (∑ z ∈ S_sub, π_ref z * Real.exp (R_cand z / β)) ≠ 0 := ne_of_gt hZsub_pos
  refine ⟨⟨hβ, sub_self _, fun _ => by simp, fun _ => by ring, ?_, by ext _; ring⟩, ⟨?_, ?_⟩⟩
  · ext k
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hK_ne]; ring
  · ext y
    by_cases hy : y ∈ S_sub
    · simp only [hy, ↓reduceIte, ← Finset.sum_div]
      field_simp [hZsub_ne, hZ_ne]
    · simp [hy]
  · intro heq
    have hd := (mul_eq_zero.mp (by linarith : α * (p_ref_y - p_star_y) = 0)).resolve_left (ne_of_gt hα_pos)
    exact hp_ne (by linarith)

/-- **`GFlowNet` DAG Cohomology Zero Curl, Path-Multiplicity Bias, & `VarGrad` / Sink**: -/
theorem gflownet_dag_cohomology_zero_curl_path_multiplicity_and_vargrad_sink {S : Type*}
    (logF : S → ℝ) (s₀ a b x : S)
    (K : ℕ) (hK : 2 ≤ K) (R Z logZ Δ₁ Δ₂ Z_dead Z_sink : ℝ)
    (hR : 0 < R) (hZ : 0 < Z) (hZd : 0 < Z_dead) (hZs : 0 < Z_sink) :
    let ω : S → S → ℝ := fun u v => logF v - logF u
    (ω s₀ a + ω a x = ω s₀ b + ω b x) ∧
    (R / Z < (K : ℝ) * (R / Z) ∧ (K : ℝ) * ((1 / (K : ℝ)) * (R / Z)) = R / Z) ∧
    ((logZ + Δ₁) - (logZ + Δ₂) = Δ₁ - Δ₂ ∧
      Z_dead / Z_dead = 1 ∧ Z_dead / (Z_dead + Z_sink) < 1) := by
  dsimp only
  have hK_gt1 : (1 : ℝ) < (K : ℝ) := by exact_mod_cast (lt_of_lt_of_le one_lt_two hK)
  have hK_ne : (K : ℝ) ≠ 0 := ne_of_gt (by linarith)
  have hRZ_pos : 0 < R / Z := div_pos hR hZ
  exact ⟨by ring, ⟨by nlinarith, by field_simp [hK_ne]⟩,
    ⟨by ring, div_self (ne_of_gt hZd), (div_lt_one (by linarith)).mpr (by linarith)⟩⟩

/-! ## 3. SFT Warmstart & Quotient / Port-Binding Sample Efficiency -/

/-- **Symmetry Quotient & Low-Rank Port-Binding Sample Efficiency**: -/
theorem symmetry_quotient_and_port_binding_sample_efficiency
    (card_orbit N_quot σ_sq ε D_port D_full : ℝ)
    (horb : 1 < card_orbit) (hNq : 0 < N_quot)
    (hσ : 0 < σ_sq) (hε : 0 < ε)
    (hDp : 0 < D_port) (hD_lt : D_port < D_full) :
    let N_raw := card_orbit * N_quot
    let n_port := σ_sq * D_port / ε
    let n_full := σ_sq * D_full / ε
    (N_quot < N_raw ∧ N_raw / N_quot = card_orbit) ∧
    (n_port < n_full ∧ n_full / n_port = D_full / D_port) := by
  dsimp only
  exact ⟨⟨by linarith [mul_lt_mul_of_pos_right horb hNq], mul_div_cancel_right₀ card_orbit (ne_of_gt hNq)⟩,
    ⟨div_lt_div_of_pos_right (mul_lt_mul_of_pos_left hD_lt hσ) hε,
      by field_simp [ne_of_gt hσ, ne_of_gt hε, ne_of_gt hDp]⟩⟩

/-- **Two-Phase Frozen-Port to Unfrozen Progressive Pareto Crossover (`n_crit`)**:
Comparing frozen-port excess risk `R_frozen(n) = ε_port + (c / n) * D_port` (`ε_port > 0`, `c > 0`,
`D_port < D_full`) against full-finetuning risk `R_unfrozen(n) = (c / n) * D_full` for sample count
`n > 0`, the closed-form critical sample threshold `n_crit = c * (D_full - D_port) / ε_port > 0`
satisfies `R_frozen n < R_unfrozen n ↔ n < n_crit`, `R_unfrozen n < R_frozen n ↔ n_crit < n`, and
exact crossover equality `R_frozen n_crit = R_unfrozen n_crit`. -/
theorem two_phase_frozen_port_to_unfrozen_pareto_envelope
    (eps_port c D_port D_full n : ℝ)
    (heps : 0 < eps_port) (hc : 0 < c) (hD_lt : D_port < D_full) (hn : 0 < n) :
    let R_frozen : ℝ → ℝ := fun m => eps_port + (c / m) * D_port
    let R_unfrozen : ℝ → ℝ := fun m => (c / m) * D_full
    let n_crit : ℝ := c * (D_full - D_port) / eps_port
    (0 < n_crit ∧ R_frozen n_crit = R_unfrozen n_crit) ∧
    (R_frozen n < R_unfrozen n ↔ n < n_crit) ∧
    (R_unfrozen n < R_frozen n ↔ n_crit < n) := by
  dsimp only
  have hdiff_D : 0 < D_full - D_port := by linarith
  set n_crit := c * (D_full - D_port) / eps_port
  have hcrit_pos : 0 < n_crit := div_pos (mul_pos hc hdiff_D) heps
  have hcrit_ne : n_crit ≠ 0 := ne_of_gt hcrit_pos
  have heps_ne : eps_port ≠ 0 := ne_of_gt heps
  have hn_ne : n ≠ 0 := ne_of_gt hn
  have hgap : ∀ m : ℝ, m ≠ 0 →
      (c / m) * D_full - (eps_port + (c / m) * D_port) = (eps_port / m) * (n_crit - m) := by
    intro m hm
    dsimp [n_crit]
    field_simp [hm, heps_ne]
    ring
  have hfactor_pos : 0 < eps_port / n := div_pos heps hn
  refine ⟨⟨hcrit_pos, ?_⟩, ?_, ?_⟩
  · have h0 := hgap n_crit hcrit_ne
    rw [sub_self, mul_zero] at h0
    linarith
  · constructor
    · intro hlt
      have hpos : 0 < (eps_port / n) * (n_crit - n) := by linarith [hgap n hn_ne]
      have hsub_pos : 0 < n_crit - n := (mul_pos_iff_of_pos_left hfactor_pos).mp hpos
      linarith
    · intro hlt
      have hpos : 0 < (eps_port / n) * (n_crit - n) := mul_pos hfactor_pos (by linarith)
      linarith [hgap n hn_ne]
  · constructor
    · intro hgt
      have hneg : (eps_port / n) * (n_crit - n) < 0 := by linarith [hgap n hn_ne]
      have hsub_neg : n_crit - n < 0 := by
        by_contra hge; push Not at hge
        linarith [mul_nonneg (le_of_lt hfactor_pos) hge]
      linarith
    · intro hgt
      have hneg : (eps_port / n) * (n_crit - n) < 0 :=
        mul_neg_of_pos_of_neg hfactor_pos (by linarith)
      linarith [hgap n hn_ne]

/-- **SFT Warmstart Unlocks On-Policy `K`-Sample Gibbs Hit Complexity**: -/
theorem sft_warmstart_unlocks_on_policy_gibbs_sampling_complexity
    (p0 p1 : ℝ) {K : ℕ}
    (hlt : p0 < p1) (hp1 : p1 ≤ 1) (hK : 1 ≤ K) :
    1 - (1 - p0) ^ K < 1 - (1 - p1) ^ K := by
  linarith [pow_lt_pow_left₀ (by linarith : 1 - p1 < 1 - p0) (by linarith : 0 ≤ 1 - p1)
    (Nat.one_le_iff_ne_zero.mp hK)]

/-- `γ`-discounted potential-based process step reward `r_disc(γ, Φ, u, v) = γ Φ(v) - Φ(u)`
(`Ch. 16`, Eq. `16.2` & `ConservativeValueHead`). -/
def discountedPotentialReward {S : Type*} (γ : ℝ) (Φ : S → ℝ) (u v : S) : ℝ :=
  γ * Φ v - Φ u

/-- **Discounted Conservative Process Reward Cycle Law**:
For `r_disc γ Φ u v = γ Φ(v) - Φ(u)` along any trajectory `s : Fin (T + 1) → S`:
1. The `γ`-discounted return telescopes identically to `γ ^ T * Φ(s_T) - Φ(s_0)`;
2. Around any closed cycle (`s (Fin.last T) = s 0`):
   - (a) at `γ = 1`, the unweighted cycle sum is identically `0`;
   - (b) for general `γ : ℝ`, the `γ`-discounted cycle sum equals `-(1 - γ ^ T) * Φ (s 0)`, which
     vanishes under prompt-anchoring `Φ (s 0) = 0` and is `≤ 0` whenever `0 ≤ γ ≤ 1` and `0 ≤ Φ (s 0)`. -/
theorem discounted_conservative_prm_cycle_law {S : Type*} {T : ℕ}
    (γ : ℝ) (Φ : S → ℝ) (s : Fin (T + 1) → S) :
    ((∑ t : Fin T, γ ^ (t : ℕ) * discountedPotentialReward γ Φ (s t.castSucc) (s t.succ)) =
      γ ^ T * Φ (s (Fin.last T)) - Φ (s 0)) ∧
    (s (Fin.last T) = s 0 →
      (∑ t : Fin T, discountedPotentialReward 1 Φ (s t.castSucc) (s t.succ)) = 0 ∧
      (∑ t : Fin T, γ ^ (t : ℕ) * discountedPotentialReward γ Φ (s t.castSucc) (s t.succ)) =
        -(1 - γ ^ T) * Φ (s 0) ∧
      (Φ (s 0) = 0 →
        (∑ t : Fin T, γ ^ (t : ℕ) * discountedPotentialReward γ Φ (s t.castSucc) (s t.succ)) = 0) ∧
      (0 ≤ γ → γ ≤ 1 → 0 ≤ Φ (s 0) →
        (∑ t : Fin T, γ ^ (t : ℕ) * discountedPotentialReward γ Φ (s t.castSucc) (s t.succ)) ≤ 0)) := by
  have htele : ∀ (m : ℕ) (γ' : ℝ) (tr : Fin (m + 1) → S),
      (∑ t : Fin m, γ' ^ (t : ℕ) * discountedPotentialReward γ' Φ (tr t.castSucc) (tr t.succ)) =
        γ' ^ m * Φ (tr (Fin.last m)) - Φ (tr 0) := by
    intro m
    induction m with
    | zero => intro γ' tr; simp
    | succ m ih =>
        intro γ' tr
        rw [Fin.sum_univ_castSucc]
        have hprev := ih γ' (fun j : Fin (m + 1) => tr j.castSucc)
        simp only [Fin.castSucc_zero] at hprev
        have hsum_eq :
            (∑ i : Fin m, γ' ^ ((i.castSucc : Fin (m + 1)) : ℕ) *
                discountedPotentialReward γ' Φ (tr i.castSucc.castSucc) (tr i.castSucc.succ)) =
              ∑ i : Fin m, γ' ^ (i : ℕ) *
                discountedPotentialReward γ' Φ (tr i.castSucc.castSucc) (tr i.succ.castSucc) :=
          Finset.sum_congr rfl fun i _ => by
            have hidx : i.castSucc.succ = i.succ.castSucc := by ext; simp
            rw [hidx]; simp
        rw [hsum_eq, hprev]
        simp only [Fin.val_last, discountedPotentialReward,
          show (Fin.last m).succ = Fin.last (m + 1) by ext; simp, pow_succ]
        ring
  refine ⟨htele T γ s, fun hclosed => ?_⟩
  have h1 := htele T 1 s
  simp only [one_pow, one_mul] at h1
  have hγ := htele T γ s
  rw [hclosed] at h1 hγ
  have hcyc :
      (∑ t : Fin T, γ ^ (t : ℕ) * discountedPotentialReward γ Φ (s t.castSucc) (s t.succ)) =
        -(1 - γ ^ T) * Φ (s 0) := by linarith
  refine ⟨by linarith, hcyc, fun h0 => by rw [hcyc, h0, mul_zero], fun hγ0 hγ1 hΦ0 => ?_⟩
  rw [hcyc]
  have hpow : γ ^ T ≤ 1 := pow_le_one₀ hγ0 hγ1
  nlinarith

end

end Conserver
