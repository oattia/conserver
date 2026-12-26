![The Conserver — Conservation Laws for Deep Learning](assets/conserver_banner.svg)

Every neural network passes arrays of numbers from one layer to the next, yet those numerical coordinates depend on local choices of basis axes, vector scales, logit offsets, and input cell weights. Whenever adjacent learnable weight matrices along a computational pathway are unshared, unconstrained, and rank-sufficient, gradient-based training can absorb invertible coordinate changes directly into surrounding weights without altering the learned function. Whenever a practical constraint locks an interface—through weight-shared recurrent loops, conditional sparse Mixture-of-Experts routing, low-rank key-value cache compression, test-time resolution shifts, continual weight consolidation, or four-bit block quantization—unaligned coordinate changes stop canceling and leave a calculable error floor.

`Conserver` is a unified deep learning architecture and learning-dynamics framework built around exact internal coordinate consistency across locked interfaces. Rather than treating normalization, gating, rotary position encodings, latent caches, multimodal tokenization, world-model rollouts, second-order optimization, continual learning, reinforcement learning, and low-bit quantization as separate recipes, `Conserver` derives each component from internal symmetries of the network's hidden representations and learning dynamics.

This repository pairs three artifacts in chapter-for-chapter correspondence:

1. **Book ([`book/Conservation_Laws_for_Deep_Learning.pdf`](book/Conservation_Laws_for_Deep_Learning.pdf))** — *Conservation Laws for Deep Learning: Unifying Architectures and Dynamics Across Foundation and World Models*, a 19-chapter monograph (`7` Parts and `Appendix A`) developing the theory from two-dimensional worked examples through multimodal cellular sheaves, latent world models, two-clock optimization, continual plasticity, reinforcement learning, and numerical hardware co-design.
2. **Lean 4 Formalization ([`lean/`](lean/README.md))** — A `37`-file machine-checked formalization (`Lean v4.37.0` + `Mathlib v4.37.0`) from first principles containing `455` `theorem` and `lemma` declarations alongside `276` definitions and structures, compiled with `0 sorry`, `0 admit`, zero custom axioms, and zero compiler warnings.
3. **PyTorch + Triton Implementation ([`python/`](python/README.md))** — Both a self-contained four-module pedagogical reference ([`python/mini_conserver/`](python/mini_conserver/README.md)) and the full multimodal production package ([`python/conserver/`](python/conserver/README.md)) with fused Triton GPU kernels ([`python/conserver/kernels/`](python/conserver/kernels/README.md)) and `13` comparative demos ([`python/demos/`](python/demos/README.md)).

---

## Cross-Modality Benchmark Summary

Across `26` official benchmark splits spanning `7` modalities—continuous audio, vision world models and flow, language recall and `4`-bit quantization, symbolic looped reasoning, heterophilic graphs, relational SQL databases, and `3D` protein structure—`Conserver` is evaluated head-to-head against `2025`–`2026` published baselines at matched or smaller parameter budgets (`3`-seed averages):

![Conserver Cross-Modality Benchmark Summary across 26 official evaluations and 7 modalities against 2025–2026 published baselines](assets/conserver_results_summary.png)

---

## Scope Boundaries: Pure-Gauge Absorption vs. Locked Interfaces

A central design principle of `Conserver` is distinguishing where internal coordinate consistency is load-bearing from where added architectural state washes out during training:

![Free Neighboring Layers vs. Shared Bottlenecks](assets/conserver_free_vs_bottleneck.png)

- **Free pure-gauge interfaces (simpler baselines tie):** Along unshared dense layer stacks (`g = 1`, routing churn `chi = 0`), inside unconstrained inner denoiser layers, or across uncompressed full-rank attention projections, unconstrained adjacent weights absorb internal basis rotations and multi-step velocity combinations. Once parameter counts, active FLOPs, normalization placement, and weight decay are matched, auxiliary depth-momentum streams and extra coordinate buffers converge to the same validation loss as standard single-stream layers.
- **Locked interfaces (conservation removes an error floor):** When weights are reused across `R` recurrent reasoning passes (`g = 1 / R`), routed conditionally across `N_E` sparse experts (`chi = 1 - k / N_E`), compressed into shared latent KV caches, evaluated zero-shot across `2x`–`16x` resolution or frame-rate changes, quantized to four-bit block integers, synchronized infrequently across distributed `DiLoCo` workers, consolidated continually without replay forgetting, or trained on cyclic and merging-DAG reward graphs, uncompensated coordinate drift creates a permanent Pythagorean defect floor. Enforcing the matching conservation condition eliminates that floor constructively.
- **Zero-shock checkpoint retrofitting:** Existing pretrained models can adopt `Conserver` invariants incrementally without retraining from scratch. Initializing radial highway damping at `pi_mu = 0.0`, folding orthogonal block Walsh–Hadamard transforms (`H_b^T H_b = I_b`) into adjacent linear layers, and initializing the attention sink bias large and negative makes the step-0 forward pass an exact mathematical identity.

---

## Composable Building Blocks

![Conserver Architecture at a Glance](assets/conserver_overview.svg)

Both the geometric blueprint aliases from the monograph (Table 17.1) and their canonical PyTorch implementation classes are exported directly from `conserver`:

| Blueprint Alias | Implementation Class | Core State / Interface | Enforced Invariance and Mechanism |
| :--- | :--- | :--- | :--- |
| `SheafSection` | `Section` | `(values, coords, log_vol, valid_mask)` | Cell-subdivision invariance via `+log(Delta Omega)` weights and leak-free causal `RG` pooling |
| `SheafAttention` | `ConserverAttention` | Single complex KV cache, fast weights, sink | `SO(2)` rotary `Complex-MLA`, `TurnU32` phase, `Spin(4)` transport, lifted `SDPA`, `PI-Memory` |
| `GaugeLinear` | `ConserverLinear` | `real`, `complex_band`, `complex_3gemm`, `quaternion` | Norm-multiplicative Hurwitz ports, Walsh–Hadamard incoherence, `EpistemicNorm` `<IDK>` readout |
| `ParityMoE` | `ConserverFFN` | Bounded parity gates + Boltzmann variable-`k` MoE | Overflow-free `(Even + Odd) * Odd` gates breaking `Z_2` oddness without `INT4` channel spikes |
| `SheafBlock` | `ConserverBlock` | `FP32` highway + `SheafAttention` + `ParityMoE` | Two-pass Kahan–Parlett `PI-Split`, `[0, 2]` cellular sheaf diffusion, anchored `JFB`, `compute_lambda` |
| `TwoClockEngine` | `ConserverOptimizer` | Stiefel matrix ports + vector/scalar states | Five-step quintic `Gauge-Muon`, post-polar `PI`, `Gauge-DiLoCo`, `OrthoMerge`, `Wake-Sleep`, `0`-curl RL |

Inside each `ConserverBlock` (`SheafBlock`), sublayer mechanics map directly to the seven internal symmetries preserved along the `FP32` residual highway:

![Inside One Conserver Block: Sublayer Mechanics and Seven Symmetries](assets/conserver_block.svg)

1. **`SheafSection` / `Section` (Metric-Measure Carrier):** Represents variable UTF-8 byte spans, continuous audio windows, adaptive `2D`/`3D` visual quadtrees, irregular graphs, chiral `SE(3)` molecular frames, and `NULL`-bearing SQL table rows inside one container `(values, coords, log_vol, valid_mask)`. Carrying additive log cell weights `log_vol = log(Delta Omega)` ensures that subdividing a patch or audio span leaves weighted section integrals and softmax attention partitions invariant, while `pushforward_rg` and `pullback_rg` support multi-scale sequence pooling with zero future-token leakage.
2. **`SheafAttention` / `ConserverAttention` (Bundle Connection and Two-Tier Memory):** Compresses keys and values into `SO(2)`-equivariant complex sub-bands (`Complex-MLA`) so rotary phase commutes directly with latent KV projections inside a single cache without an uncompressed auxiliary rotary key cache. Long-horizon phase uses exact `32`-bit modular integer turns (`TurnU32`), optional `Spin(4)` unit-quaternion prefix scans provide non-commutative state tracking, surprise-gated `PI-Memory` absorbs routine spans into fast weights while keeping novel spans as landmarks, and coordinate lifting executes exact Riemann quadrature plus a zero-value Helmholtz sink (`p_sink`) inside one `O(N)`-memory FlashAttention call.
3. **`GaugeLinear` / `ConserverLinear` (Division-Algebra Fiber Ports and Calibrated Readouts):** Implements norm-preserving Stiefel ports across `real`, `complex_band`, `complex_3gemm`, and `quaternion` algebras alongside multiplier-free block Walsh–Hadamard rotations (`H_b`) that disperse channel outliers prior to quantization. At readout, soft-floor `EpistemicNorm` prevents thermal-noise amplification on near-zero states and pairs with a shift-covariant `(V + 1)` `<IDK>` sink logit for single-pass calibrated abstention.
4. **`ParityMoE` / `ConserverFFN` (Bounded Parity-Breaking Feed-Forward and Variable-`k` MoE):** Standard bias-free normalization, linear maps, and attention layers are strictly odd under sign reflection (`f(-x) = -f(x)`), requiring an even component in the feed-forward gate for universal expressivity. `ConserverFFN` replaces quadratic `O(||x||^2)` `SwiGLU` gates with Kahan max-scaled rational `(Even + Odd) * Odd` gates (`bounded_mixed_parity_glu`) strictly bounded by `tau_g * tau_u`, paired with loss-free Boltzmann threshold variable-`k` expert routing for four-bit `SpherINT4` and `MXFP8` execution.
5. **`SheafBlock` / `ConserverBlock` (Tangent-Projected `Conserver` Block):** Composes `RMSNorm`, `SheafAttention`, optional `[0, 2]`-bounded `GraphSheafLayer` and `PairTriangleLayer`, and `ParityMoE` along a protected `FP32` highway. Two-pass Kahan–Parlett `PI-Split` damps collinear radial echo by `1 - pi_mu` while passing `100%` of perpendicular tangent updates; across recurrent passes, input-anchored spherical `JFB` contraction and parameter-free dynamic compute gating (`compute_lambda`) allocate serial depth per token.
6. **`TwoClockEngine` / `ConserverOptimizer` (Two-Clock Optimization and Lifecycle Engine):** Couples batched five-step dyadic Padé–Halley quintic `Gauge-Muon` retractions on Stiefel matrix ports with fused `AdamW` on vector/scalar states and post-polar `PI` momentum. Beyond single-run training, the slow-clock engine provides bi-orthogonal `Gauge-DiLoCo` worker alignment, geodesic `OrthoMerge` specialist composition, SVD-nullspace `Wake-Sleep` consolidation and unlearning, zero-jump `2x` width and `dense_to_moe` expansion, rank-compressing `Phoenix` plasticity resets, and zero-curl `Helmholtz-Gibbs` / merging-DAG reinforcement learning.

---

## Parameter-Free Dynamic Compute Allocation

Rather than training auxiliary router MLPs or separate halting heads, `Conserver` regulates test-time compute through a single closed-form gating law (`endogenous_compute_gate`) controlled by one scalar compute price `compute_lambda` (`lambda_C >= 0`). Analogous to a three-terminal transistor—where candidate update `Delta h_t` acts as the source, gated output `g_t^* * Delta h_t` as the drain, and relative token motion `delta_t^2 = ||Delta h_t||_2^2 / ||h_t||_2^2` against the sink-modulated threshold `lambda_eff = lambda_C * (1 - p_sink)` as the gate drive—the gate opening follows `g_t^* = delta_t^2 / (delta_t^2 + lambda_eff)`: settled tokens (`delta_t^2 << lambda_eff`) shut off automatically, while unfamiliar inputs (`p_sink -> 1`) lower `lambda_eff` to invest deeper compute before `<IDK>` abstention.

![Parameter-free dynamic compute gate: three-terminal transistor analogy and exact S-curve phase shift](assets/conserver_dynamic_compute_mechanism.png)

Across frozen checkpoints on `H200` and `B200` GPUs, sweeping the single dial `lambda_C` reproduces both smooth analog throttling and sharp step-function cutoffs across recurrent thinking depth, `Sudoku-Extreme` early halting, `Maze-Hard` loop shutoff, and variable-`k` `Sparse MoE` expert allocation:

![Dynamic compute scaling laws vs. measured GPU practice across loops and Sparse MoE](assets/conserver_dynamic_compute_practice.png)

---

## Repository Structure

```text
conserver/
├── README.md                          # Repository overview, scope boundaries, and three-pillar quickstart
├── LICENSE                            # Apache License, Version 2.0
├── assets/                            # Logo, hero banner, architecture, dynamic compute, and benchmark figures
├── book/                              # Companion 19-chapter monograph + Appendix A
│   └── Conservation_Laws_for_Deep_Learning.pdf
├── lean/                              # 37-file Lean 4 (v4.37.0 + Mathlib v4.37.0) formalization (0 sorry)
│   ├── README.md                      # Lean 4 build guide, axiom audit, and 37-module chapter index
│   ├── Conserver.lean                 # Root library target importing all 35 Conserver/* modules
│   ├── Conserver/                     # 9 chapter-aligned directories + ExportVectors.lean executable
│   └── test_vectors.json              # Deterministic 18-digit IEEE-754 Binary64 v1/v2 reference vectors
└── python/                            # Reference and production PyTorch + Triton implementation
    ├── README.md                      # Python package architecture, precision policy, and hyperparameter guide
    ├── mini_conserver/                # Self-contained 4-module pedagogical reference
    │   └── README.md                  # Walkthrough of mini_conserver (primitives, attention, model, optimizer)
    ├── conserver/                     # Full multimodal production package (13 core modules)
    │   ├── README.md                  # Module-by-module guide to the 13 conserver modules
    │   └── kernels/                   # Fused Triton GPU kernels (FlashSink, Hadamard, RoPE, Spin4, Gates)
    │       └── README.md              # Triton kernel specifications, dispatch contracts, and fallback paths
    └── demos/                         # 13 comparative demos and unified GPU Pareto campaign runner
        └── README.md                  # Guide to the 13 comparative scripts and benchmark metrics
```

### Sub-Directory Documentation Index

- [`lean/README.md`](lean/README.md) — Lean 4 toolchain setup, `lake build` and axiom audit commands, and complete `37`-file module index.
- [`python/README.md`](python/README.md) — Python package overview, precision policy (`BF16`/`FP32`/`FP64`/`TurnU32`), and theory-justified defaults.
- [`python/mini_conserver/README.md`](python/mini_conserver/README.md) — Minimal four-file reference implementation for reading the core `Conserver` algebra end to end.
- [`python/conserver/README.md`](python/conserver/README.md) — Production multimodal modules covering sheaves, `Complex-MLA`, `PI-Memory`, `ContinuumPIJEPA`, and lifecycle surgery.
- [`python/conserver/kernels/README.md`](python/conserver/kernels/README.md) — Custom Triton GPU kernels for zero-value sink FlashAttention, Walsh–Hadamard transforms, `TurnU32` `RoPE`, and `Spin(4)` scans.
- [`python/demos/README.md`](python/demos/README.md) — Reproducible comparative demos across infinite context, multimodal sheaves, `3D` chiral molecules, continual learning, `INT4`, `<IDK>` abstention, RL, and world models.
- [`book/Conservation_Laws_for_Deep_Learning.pdf`](book/Conservation_Laws_for_Deep_Learning.pdf) — Complete 19-chapter monograph (`Parts I–VII` and `Appendix A`).

---

## End-to-End Quickstart

### 1. Python Implementation and Comparative Demos (`python/`)

Install the package in editable mode (Python `>= 3.12`, PyTorch `>= 2.4`):

```bash
cd python && pip install -e ".[demos]"
```

From `python/`, run the 5-second self-contained pedagogical smoke check (`mini_conserver`):

```bash
python -m mini_conserver
```

Run all `13` comparative demos across modalities and learning paradigms (automatically parallelized across available GPUs, or executed sequentially on CPU/MPS; pass `--skip_pretrained` to run offline on `torch` alone without HuggingFace Hub extras):

```bash
python -m demos
```

Run the unified GPU Pareto-frontier and hardware-roofline benchmark suite:

```bash
python demos/run_gpu_pareto_campaign.py --scale full
```

### 2. Lean 4 Formalization and Reference Vector Export (`lean/`)

With [`elan`](https://github.com/leanprover/elan) installed, fetch the precompiled Mathlib cache, compile all `37` Lean source files (`0 sorry`, `0` warnings), run the standalone kernel axiom audit, and export IEEE-754 Binary64 reference vectors:

```bash
cd lean && lake exe cache get && lake build && lake exe export_vectors
lake env lean Conserver/Verification/AxiomAudit.lean
```

`lake exe export_vectors` evaluates pure Lean 4 IEEE-754 Binary64 reference implementations (`Conserver/Verification/FloatNumerics.lean` and `Conserver/ExportVectors.lean`) and writes deterministic `18`-significant-digit JSON reference vectors (`v1` and `v2` suites) to `lean/test_vectors.json` covering every primitive, block step, and discrete conservation diagnostic.

### 3. Companion Book (`book/`)

Read the complete 19-chapter monograph and Appendix A in [`book/Conservation_Laws_for_Deep_Learning.pdf`](book/Conservation_Laws_for_Deep_Learning.pdf).

---

## Three-Pillar Alignment (`Book` ↔ `Lean 4` ↔ `Python`)

| Part / Section | Book ([`book/Conservation_Laws_for_Deep_Learning.pdf`](book/Conservation_Laws_for_Deep_Learning.pdf)) | Lean 4 (`lean/Conserver/`) | Python (`python/conserver/`) |
| :--- | :--- | :--- | :--- |
| **Core Preliminaries** | Chapters 2–3 | `Core/` (`LinearAlgebra`, `NeuralPrimitives`) | `orthogonal_retraction.py`, `linear_and_gates.py` |
| **Part I: Foundations** | Chapters 1–4 (Symmetry, gauge absorption, Noether charges) | `Part1Foundations/` (`Ch01`–`Ch04C`, 7 files) | `batch_section.py`, `conservation_diagnostics.py` |
| **Part II: Residual Highway** | Chapters 5–7 (Unshared depth, loops, MoE, diffusion/flow) | `Part2Highway/` (`Ch05A`–`Ch07`, 6 files) | `ffn_moe_and_block.py`, `model.py`, `optimizer_and_losses.py` |
| **Part III: Block Internals** | Chapters 8–10 (Parity gates, `<IDK>` readout, `Complex-MLA`, memory) | `Part3BlockInternals/` (`Ch08`–`Ch10D`, 6 files) | `linear_and_gates.py`, `geometric_positions.py`, `latent_attention.py` |
| **Part IV: Sheaves & Worlds** | Chapters 11–12 (Multimodal cellular sheaves, `PI-JEPA` rollouts) | `Part4SheavesAndWorldModels/` (`Ch11A`–`Ch12`, 3 files) | `multimodal_ingresses.py`, `distributed_and_robustness.py` |
| **Part V: Continuum** | Chapter 13 (Quintic polar shortcuts, dynamic compute allocation) | `Part5Continuum/` (`Ch13A`–`Ch13B`, 2 files) | `orthogonal_retraction.py`, `model.py` |
| **Part VI: Dynamics & Control** | Chapters 14–17 (`Gauge-Muon`, `DiLoCo`, `Wake-Sleep`, RL, `Conserver`) | `Part6DynamicsLifecycleAndControl/` (`Ch14A`–`Ch17`, 5 files) | `optimizer_and_losses.py`, `continual_and_growth.py`, `model.py` |
| **Part VII: Silicon & History** | Chapters 18–19 (`SpherINT`, `TurnU32`, classical paradigms) | `Part7SiliconAndClassical/` (`Ch18`–`Ch19`, 2 files) | `fast_hardware_kernels.py`, `kernels/`, `conservation_diagnostics.py` |
| **Appendix A: Verification** | Appendix A | `Verification/` (`FloatNumerics`, `AxiomAudit`), `ExportVectors`, `Conserver.lean` | `mini_conserver/` (`python -m mini_conserver`) |

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
