# Conserver — Companion Lean 4 Formalization

This directory contains the machine-checked Lean 4 (`v4.37.0` + `Mathlib v4.37.0`) formalization for *Conservation Laws for Deep Learning: Unifying Architectures and Dynamics Across Foundation and World Models* ([`../monograph/`](../monograph/), Book Chapters 1–19 and Appendix A), developed in one-to-one correspondence with the PyTorch implementations in [`../python/mini_conserver/`](../python/mini_conserver/README.md) and [`../python/conserver/`](../python/conserver/README.md).

Following Shannon's separation between concise geometric arguments in the main text and exhaustive formal derivations in the appendix, `lean/` verifies every formal definition, pure-gauge absorption identity, locked-interface error floor, finite-dimensional counterexample, discrete Noether conservation law, and IEEE-754 floating-point bound in the monograph from first principles. Both sides of the framework's scope boundary are proved explicitly: where adjacent learnable weights are unconstrained, coordinate transformations cancel identically (`IsGaugeAbsorbable`); where weight sharing, sparse routing, low-rank KV compression, resolution shifts, or low-bit quantization lock an interface, naive updates incur a strictly positive defect eliminated by the corresponding covariant operator.

---

## Verification Summary

| Property | Verified Status |
| :--- | :--- |
| **Lean source files** | **`37` `.lean` files** (`Conserver.lean`, `Conserver/ExportVectors.lean`, and `35` modules across `9` directories under `Conserver/`) |
| **Machine-checked declarations** | **`455` `theorem` and `lemma` declarations** alongside **`276` definitions and structures** (`def`, `abbrev`, `structure`) |
| **Unproven assumptions** | **`0 sorry`, `0 admit`, and zero custom axioms** (depends solely on Lean 4's standard kernel axioms `propext`, `Classical.choice`, and `Quot.sound`) |
| **Compiler and linter hygiene** | **`0` warnings** (`warningAsError = true` enforced across all targets in `lakefile.toml`) |
| **Chapter alignment** | **Exact `Ch01`–`Ch19` + `Appendix A` order** matching `monograph/chapters/ch01_introduction.tex` through `ch19_classical_and_nobel_paradigms.tex` and `appA_lean_guide.tex` |
| **Differential IEEE-754 Binary64 vectors** | **Deterministic `18`-significant-digit JSON export** (`lake exe export_vectors` writing `test_vectors.json`, verified in `FP64` and `FP32` by `../python/tests/test_lean_vectors.py`) |

---

## Directory Layout (`1`-to-`1` Chapter Organization)

The formalization is organized into the root library file `Conserver.lean`, the vector-export executable `Conserver/ExportVectors.lean`, and `9` modular directories under `Conserver/` aligned in sequential `01`–`19` chapter order with the seven parts of the monograph:

```text
lean/
├── lean-toolchain                             # Pins leanprover/lean4:v4.37.0
├── lakefile.toml                              # Package configuration (Conserver + export_vectors, Mathlib v4.37.0)
├── Conserver.lean                             # Root library target importing all 35 Conserver/* modules
├── test_vectors.json                          # Deterministic 18-digit IEEE-754 Binary64 v1/v2 parity vectors
└── Conserver/
    ├── Core/                                  # 2 files: LinearAlgebra.lean, NeuralPrimitives.lean
    ├── Part1Foundations/                      # 7 files: Ch01, Ch02, Ch03A, Ch03B, Ch04A, Ch04B, Ch04C (Ch. 1–4)
    ├── Part2Highway/                          # 6 files: Ch05A, Ch05B, Ch05C, Ch06A, Ch06B, Ch07 (Ch. 5–7)
    ├── Part3BlockInternals/                   # 6 files: Ch08, Ch09, Ch10A, Ch10B, Ch10C, Ch10D (Ch. 8–10)
    ├── Part4SheavesAndWorldModels/            # 3 files: Ch11A, Ch11B, Ch12 (Ch. 11–12)
    ├── Part5Continuum/                        # 2 files: Ch13A, Ch13B (Ch. 13)
    ├── Part6DynamicsLifecycleAndControl/      # 5 files: Ch14A, Ch14B, Ch15, Ch16, Ch17 (Ch. 14–17)
    ├── Part7SiliconAndClassical/              # 2 files: Ch18, Ch19 (Ch. 18–19)
    ├── Verification/                          # 2 files: FloatNumerics.lean, AxiomAudit.lean (Appendix A)
    └── ExportVectors.lean                     # 1 file:  lake exe export_vectors executable (Appendix A)
```

Multi-module chapters (`Ch03A`–`Ch03B`, `Ch04A`–`Ch04C`, `Ch05A`–`Ch05C`, `Ch06A`–`Ch06B`, `Ch10A`–`Ch10D`, `Ch11A`–`Ch11B`, `Ch13A`–`Ch13B`, and `Ch14A`–`Ch14B`) follow the internal section progression of their corresponding monograph chapters directly.

---

## Prerequisites, Building, Axiom Audit, and Vector Export

1. **Install `elan` (Lean version manager):** If `elan` is not yet installed, obtain it from [`leanprover/elan`](https://github.com/leanprover/elan). Running `lake` inside `lean/` automatically selects `leanprover/lean4:v4.37.0` (`lean-toolchain`) and `Mathlib` `v4.37.0` (`lake-manifest.json`).
2. **Fetch the precompiled Mathlib cache and compile all `37` files:**
   ```bash
   cd lean
   lake exe cache get
   lake build
   ```
   `lake build` compiles both default targets defined in `lakefile.toml`: the `Conserver` root library and the `export_vectors` executable, enforcing `warningAsError = true`.
3. **Run the standalone kernel axiom audit:**
   ```bash
   lake env lean Conserver/Verification/AxiomAudit.lean
   ```
   `AxiomAudit.lean` uses compile-time `#guard_msgs` and `#print axioms` checks to verify that flagship theorems across the formalization depend exclusively on `[propext, Classical.choice, Quot.sound]`.
4. **Export IEEE-754 Binary64 test vectors and verify Python parity:**
   ```bash
   lake exe export_vectors
   cd ../python && pytest tests/test_lean_vectors.py
   ```
   `lake exe export_vectors` deterministically evaluates pure Lean 4 Binary64 implementations (`FloatNumerics.lean`) and writes `18`-significant-digit reference outputs (`v1` and `v2` vector suites) to `lean/test_vectors.json`.

---

## Module-by-Module Index (Monograph ↔ Lean 4 ↔ PyTorch)

### Core Preliminaries (`Conserver/Core/`)
- `Conserver/Core/LinearAlgebra.lean` — **Chapter 2 (§2.1–§2.6) & Chapter 3 (§3.4–§3.5)**: Finite-dimensional Euclidean inner products and norms (`normSq`), Cauchy–Schwarz, Frobenius geometry (`frobInner`, `frobNormSq`), smooth `GL(n)` Lie paths (`matExpUnit`), `SO(2)` rotary blocks (`ropeMat2`, `planarRot2D`), Hurwitz division-algebra embeddings (`complexMat2`, `quatMul4`, `quatRealBlock4`), Householder reflections, and non-Abelian `S₃` generators.
- `Conserver/Core/NeuralPrimitives.lean` — **Chapter 2 (§2.6) & Chapters 1, 3, 5, 8–10**: Mathematical specifications over `ℝ` of `rmsNorm`, `epistemicNorm`, `rmsSphereProject`, `layerNorm`, `adaLNZeroBlock`, `silu`, `relSilu`, `cLinear`, `algebraicSphericalGate`, `algebraicEvenGate`, `stereographicEvenGate`, `boundedMixedParityGLU`, `tangentPiSplit`, `swiglu`, `attentionHead`, `discreteVel`, and `discreteAcc`.

### Part I: Foundations — Internal Symmetry, Backpropagation, and Conservation (`Conserver/Part1Foundations/`)
- `Ch01_IntroductionPreview.lean` — **Chapter 1 (`ch01_introduction.tex`, §1.1–§1.4)**: Master preview index re-exporting pure-gauge zero-defect sublevel invariance (`master_pure_gauge_zero_defect`) and covariant vs. naive step defect decomposition (`master_naive_vs_covariant_defect_identity`).
- `Ch02_MathematicalPrimer.lean` — **Chapter 2 (`ch02_mathematical_background.tex`, §2.1–§2.7)**: Visual and mathematical primer index covering Euclidean `O(d)` frames, discrete measure cells, Radon–Nikodym semidirect cocycles, Hurwitz division-algebra ports, planar rotary commutativity vs. path-ordered transport, and cotangent backpropagation duality.
- `Ch03A_GaugeAbsorptionAndBlockSymmetries.lean` — **Chapter 3 (`ch03_symmetry_and_conservation.tex`, §3.1–§3.3) & Chapter 1 (§1.2–§1.4)**: Gauge absorption (`IsGaugeAbsorbable`), unconditional covariant vs. naive defect identity, conformal polar factorization with unique scale recovery, `SwiGLU` / `Attention` / `RMSNorm` / `Adam` symmetries vs. `rot45` counterexamples, PeriNorm growth vs. hypersphere clamping, and Geometric Deep Learning sample crossover.
- `Ch03B_MetricMeasureBundleAndHurwitzPorts.lean` — **Chapter 3 (`ch03_symmetry_and_conservation.tex`, §3.4–§3.5) & Chapter 2 (§2.2–§2.6)**: Metric-Measure Bundle automorphisms, `Fin T` softmax shift invariance and Jacobian–partition semidirect cocycle (`radonNikodymAct`), vertical polar/parity + `RoPE` holonomy homomorphism, and Hurwitz `ℝ, ℂ, ℍ` division-algebra ports + matrix Gauss `3-GEMM` vs. non-commutative `ℍ` obstruction.
- `Ch04A_DiscreteActionCalculus.lean` — **Chapter 4 (`ch04_least_action_and_noether.tex`, §4.1–§4.2)**: Discrete summation by parts (1st and 2nd order), discrete Euler–Lagrange stationarity (`compositeAction_euler_lagrange_iff`), positive-definite second variation, and strict global minimality.
- `Ch04B_CovariantActionAndSymplecticGeometry.lean` — **Chapter 4 (`ch04_least_action_and_noether.tex`, §4.1–§4.3) & Chapter 2 (§2.7)**: `O(d)`-covariant streamline action, discrete shadow-Hamiltonian conservation, symplectic `2`-form preservation, vorticity-screened Onsager–Machlup defect, and cotangent JVP/VJP symplectic duality (`conserver/conservation_diagnostics.py`).
- `Ch04C_FastClockCostatesAndConservedCharges.lean` — **Chapter 4 (`ch04_least_action_and_noether.tex`, §4.1–§4.5)**: Fast-clock costate stationarity, nonlinear variable-width JVP/VJP cotangent duality, the five conserved depth charges (`SO(d)` angular momentum, `ℝ₊` zero-virial Gauss law yielding `PI-Split`, `ℝ_{log Z}` zero-sum current yielding the Helmholtz sink, `SO(2)` rotary helicity, autonomous Hamiltonian), gauge-fiber balance, and slow-clock Riemannian least action with scaled-Stiefel metric flattening.

### Part II: The Residual Highway Across Architectures (`Conserver/Part2Highway/`)
- `Ch05A_UnsharedDepthGaugeAndLegendre.lean` — **Chapter 5 (`ch05_unshared_depth.tex`, §5.1–§5.2)**: Linear and nonlinear `g = 1` depth-gauge absorption, dense SSM absorption, untied velocity-embedding span, `rmsSphereProject` Pre-Norm vs. Post-Norm dichotomy, `O(1)`-memory reversible momentum and discrete Legendre bijection, and zero-FLOP gauge-folded layer pruning.
- `Ch05B_DampedMomentumAndCurlStability.lean` — **Chapter 5 (`ch05_unshared_depth.tex`, §5.1–§5.2) & Chapter 6 (§6.1)**: Exponentially weighted damped variational action, curl–symplectic recurrence law, Vieta `μ = 1` unit-circle instability vs. `μ < 1` contractive stability, and EMA / Nesterov lookahead equivalence.
- `Ch05C_TangentSplitPrecisionAndWideBuses.lean` — **Chapter 5 (`ch05_unshared_depth.tex`, §5.3–§5.4)**: Stateless `tangentPiSplit` and 2-stream `PI-Split` orthogonal passthrough, Cauchy surprise braking, depth-scheduled polar `PI-Split`, `BF16` mantissa stagnation vs. `FP32` master highway, and arbitrary-`n` Birkhoff `mHC + PI-Split` permutation equivariance (`conserver/ffn_moe_and_block.py`).
- `Ch06A_LoopedTransformersAndEquilibrium.lean` — **Chapter 6 (`ch06_loops_and_moe.tex`, §6.1, §6.4)**: Weight-tying (`g < 1`) gauge locking, symmetric `2`-cycle collapse vs. skew-symmetric cyclic automata, `(k-1)+1` macro-step closure, `1`-step `JFB` certified descent, spherical norm restitution and `Fin W` DDP `all_reduce` router-bias consensus, and self-speculative loop drafting.
- `Ch06B_SparseMoEAndRenormalization.lean` — **Chapter 6 (`ch06_loops_and_moe.tex`, §6.2–§6.4)**: Effective gauge absorption `Γ_absorb = g(1 - χ)`, sparse routing churn `χ = 1 - k / N_E` permanent floor, hybrid sub-branch law, `1D` Wilsonian RG, and prefix-causal Multi-Scale RG Hourglass (`pushforward_rg`, `pullback_rg` in `conserver/batch_section.py`).
- `Ch07_DiffusionAndFlow.lean` — **Chapter 7 (`ch07_diffusion_and_flow.tex`, §7.1–§7.4)**: Smooth `AB2` vs. noisy-jump `PI-Split` trajectory dichotomy, closed-form churn-adaptive `λ_⊥* = S / (S + N)`, dimensionless coherence, `NFE` `K⁻² → K⁻⁴` scaling, conditional flow-matching bias–variance acceleration shrinkage, carry-dropout, orthogonal `PI-CFG`, and collinear-free predictor-corrector (`SpatialWorldHead`).

### Part III: Inside the Block — Gating, Calibration, Attention, and Memory (`Conserver/Part3BlockInternals/`)
- `Ch08_ParityGatesAndIncoherence.lean` — **Chapter 8 (`ch08_parity_and_activations.tex`, §8.1–§8.5)**: `ℤ₂` oddness of `rmsNorm`, linear maps, `attentionHead`, and sign-invariant biased sink attention, pure-oddness expressivity no-go, `cSwiGLU` / `bcSwiGLU`, Cauchy–Schwarz `√d` width spikes, Walsh–Hadamard incoherence, `boundedMixedParityGLU` dimension-free `< τ_g τ_u` bound and parity decomposition, and Kahan max-scaling (`mini_conserver/primitives.py`, `conserver/linear_and_gates.py`).
- `Ch09_EpistemicCalibrationAndRobustness.lean` — **Chapter 9 (`ch09_epistemic_calibration.tex`, §9.1–§9.4)**: Final `RMSNorm` OOD hallucination vs. `epistemicNorm`, equal-carrier-norm blindness vs. Helmholtz sink separation, `ℝ_{log Z}`-covariant Bayes abstention, `Fin D` Goodfellow `√D` `ℓ_∞` amplification vs. quotient ingress, non-expansive depth certification, `Fin d` orthogonal manifold purification, and `ℓ_∞` Tsipras impossibility.
- `Ch10A_BundleConnectionsAndSSM.lean` — **Chapter 10 (`ch10_attention_and_memory.tex`, §10.1, §10.3, §10.5)**: Unified bundle connections (`RoPE` relative shift, `ALiBi` log-decay, `xPos`, `Spin(4)` isoclinic quaternion inner-product holonomy and non-Abelian icosian `2I / A₅` generators, curved `O(d)` / `S₃` transport), `mod 2π` phase reduction, ZOH/Itô step coupling, skip-bus trichotomy, and fixed-state Pigeonhole no-go (`conserver/geometric_positions.py`).
- `Ch10B_ComplexMLAAndKVGauge.lean` — **Chapter 10 (`ch10_attention_and_memory.tex`, §10.2, §10.5)**: `MLA` / `GQA` / `CLA` gauge absorption vs. rank-bottleneck nullspace obstruction, `Complex-MLA` exact `SO(2)` Schur `iff` commutant (`ComplexBandLinear`), fused `FP32` precision, multiplicity banding, and unitary multiplicity-Hadamard KV folding (`conserver/latent_attention.py`).
- `Ch10C_AttentionSinksSWAAndLongContext.lean` — **Chapter 10 (`ch10_attention_and_memory.tex`, §10.4–§10.5) & Chapter 9 (§9.2)**: BOS nullspace sinks, `SWA` starvation vs. zero-value Helmholtz sink, semantic crowding, `QK-Norm` floor, `SWA` light-cone and anchor protection, Frozen-KV co-rotation, `H2O` `+log m` restitution, and extensive/clamped horizon Helmholtz sinks (`safe_sdpa`).
- `Ch10D_FastWeightAndInfiniteMemory.lean` — **Chapter 10 (`ch10_attention_and_memory.tex`, §10.4–§10.5)**: `DeltaNet` as matrix-key `PI-Split`, `ICL` as `1`-step fast-weight squared-loss gradient descent, two-tier `Surprise-Gated PI-Memory` (`reference_pi_memory`, `chunk_parallel_pi_memory`), post-write residual zero double-counting, `Finset` cardinality-bounded forward and window-buffered prefix-causal span landmarks, and shifted `FP64` prefix variance.

### Part IV: Beyond Uniform Token Grids — Cellular Sheaves and World Models (`Conserver/Part4SheavesAndWorldModels/`)
- `Ch11A_MultimodalSectionsAndSDPA.lean` — **Chapter 11 (`ch11_multimodal_fields.tex`, §11.1–§11.2, §11.5)**: Multimodal partition balance, rectangular connector rank-bottleneck obstruction, `+log ΔΩ` resolution/FPS invariance, `D`-dimensional quadtree centroid conservation, `1D` byte-latent ingress, Stiefel connectors, `3D` axial `Complex-MLA`, and `Fin d ⊕ Fin 2` `O(T)`-memory FlashAttention `SDPA` embedding (`conserver/batch_section.py`, `conserver/multimodal_ingresses.py`).
- `Ch11B_CellularSheavesAndRelationalModalities.lean` — **Chapter 11 (`ch11_multimodal_fields.tex`, §11.3–§11.5)**: `O(d)` cellular sheaf `[0, 2]` edge Dirichlet bound, `C₆` vs. `C₃ ⊔ C₃` `RWSE` separation (`GraphSheafLayer`), simplicial `2`-cocycles and `d₂ ∘ d₁ = 0` Bianchi identity (`PairTriangleLayer`), `5`-channel parabolic `SE(3)` `IPA`, two-hop foreign-key join multiplicity cocycle and `NULL` sink, PDE mesh quadrature, Lorentzian hyperbolic `SDPA`, unitary `HRR`, and empty-sheaf carrier identity.
- `Ch12_LatentWorldModels.lean` — **Chapter 12 (`ch12_latent_world_models.tex`, §12.1–§12.4)**: Decoder-free `JEPA` Weyl collapse vs. dimension-averaged Liouville volume barrier and Dual-Gram `O(B² d + B³)` spectral-moment speedup (`ContinuumPIJEPA`), `1`-step `OrthoEMA`, spherical `piJepaAutoStep` vs. spherical geodesics, skew Cayley and incremental double-Householder isometries, spatial section expressivity, quotient planning speedup, conditional fiber flow, and explicit `BinarySCM` Pearl causal non-identifiability.

### Part V: Fast Hardware Shortcuts and Dynamic Compute Allocation (`Conserver/Part5Continuum/`)
- `Ch13A_PolarRetractionsAndLieContinuum.lean` — **Chapter 13 (`ch13_shortcuts_vs_exact.tex`, §13.1–§13.2, §13.4)**: Weight-space `O(d³ / H)` amortization dominance, matrix Newton–Schulz defect and polar SVD Procrustes optimality, `e₀^(2^K)` Frobenius-normalized Newton–Schulz, Dyadic Padé–Halley quintic `(15/8, -10/8, 3/8)` derivative and super-unit `(1, √(7/3))` `BF16` basin, dyadic Schatten power telescope, and `O(K d)` Householder / `O(r² d + r³)` skew-Cayley Woodbury continuums (`conserver/orthogonal_retraction.py`).
- `Ch13B_MemoryQuadtreeAndComputeTransistor.lean` — **Chapter 13 (`ch13_shortcuts_vs_exact.tex`, §13.2–§13.4)**: Sequential `DeltaNet` interference vs. under-capacity (`N ≤ d`) Gram-pseudoinverse memory, damped Neumann `WY-Gram`, 2-pass Kahan–Parlett re-orthogonalization (`decompose_par_orth_2pass`), quadtree `cosh` sandwich and rank-`r` cumulant splatting, rotated eigen-subspace Liouville vs. coordinate off-block blindspot, curvature-adaptive routing, rational adaptive compute gate (`endogenous_compute_gate`), and Boltzmann threshold variable-`k` MoE.

### Part VI: Learning Dynamics, Lifelong Adaptation, Control, and Synthesis (`Conserver/Part6DynamicsLifecycleAndControl/`)
- `Ch14A_SpectralWaterFillingAndGaugeMuon.lean` — **Chapter 14 (`ch14_optimization_and_alignment.tex`, §14.1, §14.5)**: MIMO capacity `GL(d)` invariance, spectral co-ordering, KKT water-filling condensation and active root global optimality, Crooks constant thermodynamic speed, `SOAP → Muon` isotropic polar collapse (`ConserverOptimizer`, `KroneckerSOAPOptimizer`), half-space `PI-Momentum`, `Sp(q)` quaternionic polar closure, and matrix training-nullspace Grokking under weight decay.
- `Ch14B_SchedulesDiLoCoAndDataThermodynamics.lean` — **Chapter 14 (`ch14_optimization_and_alignment.tex`, §14.2–§14.5)**: Scale-invariant angular-momentum gradient clipping (`TwoClockScheduler`), `Diff⁺(τ)` schedules and `WSD` cooling, unanchored sharpening collapse vs. damped KL-anchored Gibbs contraction, bi-orthogonal `Gauge-DiLoCo` and full `ℤ₂ ≀ S_m` signed-permutation FFN gauge (`align_worker_coupled_ports_`), spherical `PI-Steering`, anchored epistemic data selection, Cauchy–Schwarz domain mixing, and Lorentzian redescending poison immunity.
- `Ch15_ContinualMergingAndLifecycle.lean` — **Chapter 15 (`ch15_continual_and_merging.tex`, §15.1–§15.6)**: Unit-basin pre-NS projection failure vs. post-NS `PI-Muon`, under-saturated `Wake–Sleep` nullspace consolidation (`nullspace_sleep_`), multi-layer projected sleep, nullspace unlearning, `O(d)`-equivariant Cauchy–Weiszfeld IRLS, Welch superposition bound, arbitrary-`d` rank-compression plasticity reset (`diagnose_plasticity`), geodesic real-Schur `OrthoMerge` and `Equiv.Perm (Fin K)` MoE merging, distillation gauge, Stiefel port bridges, `2×` isometric model expansion (`widen_model_2x`), and paired-router dense-to-MoE splitting.
- `Ch16_ReinforcementLearningAndControl.lean` — **Chapter 16 (`ch16_reinforcement_learning_and_control.tex`, §16.1–§16.5)**: `Helmholtz–Gibbs` variational optimality (`helmholtz_gibbs_loss`), Boltzmann log-ratio `DPO` and `GRPO` `ℝ_{log Z}` cancellation, zero-bias `REINFORCE` baseline, conservative and `γ`-discounted process reward cycle laws (`ConservativeValueHead`), prompt-anchored potential and subset-normalized online Boltzmann fixed point, `GFlowNet` DAG cohomology (`gflownet_dag_balance_loss`), SFT warmstart, and quotient / port-binding sample efficiency.
- `Ch17_ConserverMasterArchitecture.lean` — **Chapter 17 (`ch17_conserver_master_architecture.tex`, §17.1–§17.5)**: Gauge-aware Depth-`μP` (`α* = √(g / L_eff)`), dense washout vs. permanent MoE/loop scaling floor, two-axis `(N, r)` scaling and swirl U-turn, adaptive-depth sizing, `N^{1/3}` cubic non-crowding and `B_bus²` bus relaxation, general `(L, r, k, E)` iso-active-FLOP deconfounding law, cadence conditioning, and `μ = 0` zero-shock retrofit (`conserver/model.py`).

### Part VII: Silicon Co-Design and Historical Unification (`Conserver/Part7SiliconAndClassical/`)
- `Ch18_HardwareAndNumericCoDesign.lean` — **Chapter 18 (`ch18_hardware_and_numeric_codesign.tex`, §18.1–§18.4)**: `SpherINT` shared-exponent bit gain (`16,384×` at `κ = 1`, `1,024×` at `κ = 4`), `W`-bit binary-turn modular `RoPE`, Cartesian vs. polar systolic MACs, `B × B` transpose-commuting tile scales, HBM arithmetic-intensity roofline amplification across `R` SRAM loop passes, and explicit rank-1 nullspace tile `Sleep` updates (`conserver/fast_hardware_kernels.py`).
- `Ch19_ClassicalAndNobelParadigms.lean` — **Chapter 19 (`ch19_classical_and_nobel_paradigms.tex`, §19.1–§19.6)**: Second-order reversible cellular automata and `JFB` NCA, Hopfield Hebbian cross-talk vs. exact two-pattern orthogonalized Delta recall and vacuum sink (`grand_canonical_hopfield_retrieve`), Stiefel Parseval autoencoders (`StiefelParsevalAutoencoder`) and Boltzmann `log Z` cancellation, `Dropout` radial inflation and `RoPE` phase snapping, `BatchNorm` cross-sample coupling, and `Post-LN` / `Pre-LN` / `LSTM` decay vs. landmark recall floor.

### Computable Verification, Kernel Axiom Audit, and Root Targets (`Conserver/Verification/`, `Conserver/ExportVectors.lean`, & `Conserver.lean`)
- `Conserver/Verification/FloatNumerics.lean` — **Appendix A (`appA_lean_guide.tex`)**: Pure Lean 4 IEEE-754 Binary64 linear algebra, `Conserver` primitives (`epistemicNormF`, `boundedMixedParityGLUF`, `tangentPiSplitF`, `complexBandLinear2x2F`, `dyadicPolarQuinticStepF`, `binaryTurnRoPE2DF`), baseline layers (`rmsNormF`, `swigluF`, `attentionHeadF`, `layerNormF`, `adaLNZeroBlockF`), empirical moments, and discrete variational/symplectic evaluators.
- `Conserver/Verification/AxiomAudit.lean` — **Appendix A (`appA_lean_guide.tex`)**: Compile-time `#guard_msgs` and `#print axioms` verification ensuring zero non-standard axioms beyond `[propext, Classical.choice, Quot.sound]`.
- `Conserver/ExportVectors.lean` — **Appendix A (`appA_lean_guide.tex`)**: Executable `lake exe export_vectors` generating `test_vectors.json` (`18` significant decimal digits) for `FP64`/`FP32` parity testing in `../python/tests/test_lean_vectors.py`.
- `Conserver.lean` — **Appendix A (`appA_lean_guide.tex`)**: Root library module importing all `35` `Conserver/` library modules under one `lake build` target.