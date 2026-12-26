# Conserver Python Workspace

This directory hosts the reference and production PyTorch workspace for the `Conserver` architecture, developed in one-to-one correspondence with Chapters 1 through 19 of the accompanying monograph and the machine-checked Lean 4 formalization in `../lean/Conserver/`. Every mathematical invariant verified in Lean—from tangent-projected `PI-Split` residual transport and overflow-free mixed-parity gates to `Complex-MLA` attention sinks, cellular sheaf Laplacians, and two-clock Stiefel optimization—maps directly to an inspectable Python operator.

## Workspace Layout

```text
python/
├── conserver/                        # Production multimodal package (13 core modules; Ch01..Ch19)
│   └── kernels/                      # 6 fused @triton.jit GPU kernel modules
├── mini_conserver/                   # Self-contained 4-module pedagogical reference (MiniConserver)
└── demos/                            # 13 controlled comparative demos and GPU Pareto suite
```

Detailed documentation for each subsystem lives in its own directory guide:

- [`conserver/README.md`](conserver/README.md) — Core 13-module package map (`177` public exports), end-to-end multimodal dataflow, tri-type numerical precision policy, and a 25-line runnable quickstart.
- [`conserver/kernels/README.md`](conserver/kernels/README.md) — Fused forward/backward `@triton.jit` GPU kernels, preserved conservation laws, and cross-architecture portability (`sm_80` to `sm_100`).
- [`mini_conserver/README.md`](mini_conserver/README.md) — Compact four-file educational walkthrough (`MiniSection`, `MiniStiefelLinear`, `MiniConserverAttention`, `MiniConserverFFN`, `MiniConserverBlock`, `MiniConserverOptimizer`, `MiniConserverConfig`, `MiniConserver`).
- [`demos/README.md`](demos/README.md) — Zero-confound comparative experiments across language, tokenizer-free byte/quadtree/SQL fields, chiral `SE(3)` molecules, continual learning, RL, and latent world models.

## Requirements and Installation

- **Python**: `>= 3.12`
- **PyTorch**: `>= 2.4` (no upper version cap; `conserver` and `mini_conserver` have zero other mandatory runtime dependencies)
- **Triton (optional, Linux CUDA GPUs)**: `>= 3.0` (`pip install -e ".[gpu]"`, or bundled with Linux CUDA PyTorch builds). When `triton` is installed on an NVIDIA GPU (Ampere `sm_80`, Hopper `sm_90`, or Blackwell `sm_100`), `conserver` dispatches memory-bound operators to fused `@triton.jit` kernels. On CPU, Apple MPS, or `FP64` verification inputs, every operator falls back automatically to an algebraically matching PyTorch path with zero configuration changes.
- **HuggingFace Hub & Modality Extras (optional, `demos`)**: `transformers>=4.40`, `datasets>=2.18`, `huggingface-hub>=0.22`, `numpy>=1.26`, `pillow>=10.0`, `pyarrow>=15.0`, and `soundfile>=0.12` are loaded lazily only when fetching live Hub checkpoints and datasets (`python -m demos --skip_pretrained` runs offline on `torch` alone).

Install the package in editable mode together with comparative-demo dependencies from `python/`:

```bash
pip install -e ".[demos]"
```

For a minimal runtime install with `torch` only, run `pip install -e .`.

## Five-Primitive Public Aliases (Monograph Table 17.1)

To keep code aligned with both the geometric terminology of the monograph and standard PyTorch module conventions, `conserver` exports the Five-Primitive public aliases alongside their canonical implementation classes:

| Monograph Primitive | Public Alias (`conserver`) | Canonical Implementation Class | Architectural Role |
| :--- | :--- | :--- | :--- |
| Metric-Measure Carrier | `SheafSection` | `Section` | Covariant `(values, coords, log_vol, valid_mask)` carrier across discrete and continuous domains |
| Bundle Connection & Memory | `SheafAttention` | `ConserverAttention` | Single-cache `Complex-MLA` + zero-value Helmholtz sink + `Spin(4)` scan + `PI-Memory` |
| Division-Algebra Fiber Port | `GaugeLinear` | `ConserverLinear` | Stiefel-maintained `real`, `complex_band`, `complex_3gemm`, and `quaternion` linear ports |
| Parity-Breaking Branch | `ParityMoE` | `ConserverFFN` | Overflow-free rational mixed-parity gates + loss-free Boltzmann variable-`k` Sparse MoE |
| Tangent-Projected Block | `SheafBlock` | `ConserverBlock` | `RMSNorm` + `SheafAttention` + optional `GraphSheafLayer` + `ParityMoE` + `FP32` `PI-Split` |
| Two-Clock Variational Engine | `TwoClockEngine` | `ConserverOptimizer` | Batched Stiefel `Gauge-Muon` on matrix ports + vectorized `_foreach` `AdamW` + post-polar `PI` |

## Quickstart and Comparative Demos

Run all commands below from the `python/` directory:

1. **Pedagogical smoke check (`mini_conserver`)** — Verifies forward, backward, `O(1)` streaming decode, and two-clock Stiefel optimization on the compact reference implementation:
   ```bash
   python -m mini_conserver
   ```

2. **Comparative demos and unified GPU Pareto suite (`demos`)** — Executes the 13 controlled mechanism comparisons (parallelized automatically across visible GPUs) or the multi-axis Pareto campaign:
   ```bash
   python -m demos
   python demos/run_gpu_pareto_campaign.py
   ```
   Pass `--scale full` to `demos/run_gpu_pareto_campaign.py` for full-horizon Pareto sweeps on dedicated GPU nodes.

## Comparative Demo Overview

| Script | Focus Area | Controlled Comparison |
| :--- | :--- | :--- |
| `01_infinite_horizon_and_surprise_memory.py` | Long-offset `TurnU32` phase, horizon-scaled sink, and `PI-Memory` | `TurnU32` + `Complex-MLA` + `PI-Memory` vs `BF16` `RoPE` and local sliding-window `MHA` |
| `02_tokenizer_free_multimodal_backbone.py` | Shared backbone over UTF-8 byte spans, vision quadtrees, and SQL | Causal byte-span pushforward/pullback and `NULL`-masked SQL vs uniform token pooling |
| `03_graphs_and_chiral_3d_molecules.py` | `>1-WL` cellular sheaf diffusion and `+500 A` chiral `SE(3)` geometry | `GraphSheaf` + `RWSE` and `SE(3)` IPA + chirality vs `1-WL` `GCN` and `O(3)` `EGNN` |
| `04_adaptive_latent_compute_and_spin4.py` | Weight-shared looped equilibrium and Banach contraction halting | Quaternion `Spin(4)` looped `Conserver` (`1Lx4`) vs looped `Llama-RoPE` (`1Lx4`) & `ALBERT` (`1Lx12`) |
| `05_continual_sleep_unlearning_and_rebirth.py` | Nullspace consolidation, retain-safe unlearning, and data poisoning | `nullspace_sleep_`, `covariant_nullspace_unlearn_`, `phoenix_rebirth`, and `Cauchy` CE vs `AdamW` |
| `06_hardware_precision_and_4bit_quantization.py` | `FP32` master precision, bounded parity gates, and `SpherINT4` / `MXFP8` | `BoundedParityGLU` + Hadamard `INT4` + loss-free MoE vs `BF16`-master `SwiGLU` + aux-loss MoE |
| `07_single_pass_calibrated_abstention.py` | `EpistemicNorm` scale floor and `(V + 1)` `<IDK>` abstention channel | Single-pass `<IDK>` abstention vs `RMSNorm` + `5`-sample voting & `MiniLM-SQuAD2` |
| `08_loop_immune_rl_and_dag_gflownet.py` | Exact potential process rewards and `Z`-free `VarGrad` DAG balance | `ConservativeValueHead` (`0` loop curl) + merging-DAG `VarGrad` vs step-PRM and explicit-`log Z` `GFlowNet` |
| `09_zero_spike_growth_and_worker_merging.py` | Zero-shock `2x` widening, `dense_to_moe`, and `OrthoMerge` | Exact step-0 function preservation + coupled gauge alignment vs noisy `Net2Net` + naive soup |
| `10_drift_free_world_models_and_flow_samplers.py` | Teacher-free `O(d)` `ContinuumPIJEPA` + `Liouville` and `2`-NFE flow | `32`-step drift-free rollout + straight-ray `orth_ab2` flow vs collapsing MLP `JEPA` + uniform Euler |
| `11_audio_image_video_field_invariance.py` | Continuous `16/32/48 kHz` audio, `2x2` image quadtrees, and `12/24 FPS` video | `+log(Delta Omega)` physical measure invariance + stationary cell compression vs uniform field tokens |
| `12_fp32_residual_highway_ablation.py` | `FP32` residual carrier vs `BF16` highway sub-ULP stagnation | Zero-confound twin `Conserver` ablation (`BF16` port GEMMs + `FP32` vs `BF16` highway) on `WikiText-2` |
| `13_discrete_diffusion_and_test_time_training.py` | Discrete masked diffusion (`MDLM` / `LLaDA`) & port-isolated `TTT` | `3`-step `MDLM` (`P(<MASK>)=0`) + `adapt_ports_ttt` (`0` trunk drift) vs bidirectional `D3PM`/`MaskGIT` & `DistilBERT` |

## Subsystem and Lean 4 Alignment (`Ch01`..`Ch19`)

| Subsystem | Python Modules (`conserver/`) | `../lean/Conserver/` Counterparts | Core Mathematical Property |
| :--- | :--- | :--- | :--- |
| Foundations & numeric primitives | `orthogonal_retraction.py`, `linear_and_gates.py` | `LinearAlgebra`, `NeuralPrimitives`, `FloatNumerics`, `Ch01`, `Ch02` | Exact IEEE-754 dyadic quintic coefficients, Kahan max-scaling, and primer matrix identities |
| Symmetry, least action, & charges | `batch_section.py`, `conservation_diagnostics.py` | `Ch03A`, `Ch03B`, `Ch04A`, `Ch04B`, `Ch04C` | Gauge absorption vs defect law, Hurwitz ports, cotangent VJP/JVP duality, and 5 Noether depth charges |
| Highway, loops, MoE, & flows | `ffn_moe_and_block.py`, `model.py`, `optimizer_and_losses.py` | `Ch05A`, `Ch05C`, `Ch06A`, `Ch06B`, `Ch07` | Two-pass Kahan-Parlett `PI-Split`, reversible Legendre, spherical loop anchor, causal RG, and `PI-CFG` flow |
| Bounded parity & epistemic calibration | `linear_and_gates.py`, `fast_hardware_kernels.py` | `Ch08`, `Ch09` | Overflow-free rational `(Even + Odd) * Odd` gates breaking `Z_2` oddness, `s0^2` floor, and `<IDK>` logit |
| Connections, `Complex-MLA`, & streaming | `geometric_positions.py`, `latent_attention.py` | `Ch10A`, `Ch10B`, `Ch10C`, `Ch10D` | `TurnU32` modular phase, `Spin(4)` holonomy, `SO(2)` rotary sub-bands, lifted sink SDPA, and `WY` `PI-Memory` |
| Multimodal sheaves & world models | `multimodal_ingresses.py`, `distributed_and_robustness.py` | `Ch11A`, `Ch11B`, `Ch12` | Resolution/FPS/SQL/mesh `+log(Delta Omega)` invariance, `[0, 2]` sheaf Laplacian, `ContinuumPIJEPA`, and `Liouville` |
| Retractions & dynamic compute | `orthogonal_retraction.py`, `model.py` | `Ch13A`, `Ch13B` | Schatten-32 quintic polar retraction, compact-`WY` double-Householder, and 5-axis `compute_lambda` gating |
| Optimization, lifecycle, RL, & master | `optimizer_and_losses.py`, `continual_and_growth.py`, `model.py` | `Ch14A`, `Ch14B`, `Ch15`, `Ch16`, `Ch17` | Water-filling, batched `Gauge-Muon`, `Gauge-DiLoCo`, `OrthoMerge`, `Wake-Sleep`, `Helmholtz-Gibbs` RL, and retrofit |
| Silicon kernels & classical paradigms | `fast_hardware_kernels.py`, `kernels/`, `conservation_diagnostics.py` | `Ch18`, `Ch19`, `ExportVectors`, `AxiomAudit` | Flash zero-value sink, tiled CE, `SpherINT4`, `MXFP8`, grouped MoE, Stiefel Parseval AE, and Modern Hopfield |

## Numerical Precision Summary

Rather than applying blanket `FP32` upcasting or running sensitive subtractions in `BF16`, precision boundaries follow the condition-number and conservation structure proved in `../lean/Conserver/`:

1. **Low-precision bulk fiber ports (`BF16`, `FP16`, `MXFP8`, `SpherINT4`)**: Stiefel linear projections (`real` and `quaternion`), Flash zero-value-sink SDPA tiles, Walsh-Hadamard rotations, and Kahan max-scaled rational parity gates have bounded condition numbers and execute directly in the port or autocast dtype (`complex_band` retracts its unitary sub-bands in `FP32`—preserving `FP32` `SO(2)` rotary commutativity to `~1e-7`—while dispatching half-precision inputs to Tensor-Core GEMMs).
2. **Protected `FP32` highway, master weights, and cancellations**: `Section.values` highway additions, two-pass Kahan-Parlett `PI-Split` orthogonal subtractions, `Section` `+log_vol` reductions, `ConserverOptimizer` master weights and momentum states, dyadic quintic polar retractions, and `chunk_parallel_pi_memory` triangular solves accumulate in `FP32` (or `FP64` when inputs are `FP64`).
3. **Exact modular phase and `FP64` spectral/manifold solvers**: Long-horizon rotary phase uses exact 32-bit `TurnU32` modular integer turns (`Ch18`), while `RWSE` graph walks, `OrthoMerge` real-Schur `SO(d)` geodesics, `Liouville` covariance guards, `nullspace_sleep_` spans, and `KroneckerSOAPOptimizer` eigensolvers run in `FP64`.

## Theory-Justified Default Hyperparameters

| Parameter | Default | Justification |
| :--- | :--- | :--- |
| `pi_mu` | `0.5` | Contracts collinear radial echo modes by `1 - mu = 0.5` per sublayer while preserving `100%` of orthogonal tangent transport (`Ch05C`). |
| `pi_tau` | `2.0` | `2 sigma` signal-to-carrier Cauchy braking threshold (`ExportVectors.lean`). |
| `tau_g`, `tau_u` | `4.0`, `4.0` | `4 sigma` unit-RMS linear range and crest-factor `kappa = 4` `SpherINT` block bound (`Ch08`, `Ch18`). |
| `epistemic_s0` | `0.25` | Shifts unit-RMS denominators by `< 3.1%` (`s0^2 = 0.0625`) while quenching `||h|| -> 0` null states to uniform logits (`Ch09`). |
| `spherical_anchor_alpha` | `0.15` | Guarantees spherical loop contraction rate `rho = 1 - alpha = 0.85 < 1` (`Ch06A`). |
