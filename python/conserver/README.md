# `conserver` Core Package

The `conserver` package is the production multimodal PyTorch implementation of the `Conserver` architecture. Rather than assembling ad hoc stabilization heuristics around an unconstrained residual stream, `conserver` organizes representation transport, attention caching, nonlinear gating, task readouts, and parameter updates around explicit geometric conservation laws established in Chapters 1 through 19 of the monograph and verified in `../../lean/Conserver/`.

## Module-by-Module Map (`Ch01`..`Ch19` and `lean/Conserver/`)

The package consists of 13 chapter-aligned core modules (`orthogonal_retraction.py` through `model.py`), re-exported together with the Table 17.1 public aliases in `__init__.py` (`177` public exports), plus the 6-module fused GPU subpackage [`kernels/`](kernels/README.md) (`18` exports):

| # | Module | Monograph & `lean/Conserver/` Counterparts | Core Exports and Responsibility |
| :--- | :--- | :--- | :--- |
| 1 | `orthogonal_retraction.py` | `Ch13A`, `Ch14A`, `FloatNumerics` | Exact IEEE-754 dyadic Newton-Schulz quintic polar retractions (`15/8, -10/8, 3/8`), complex/quaternion Stiefel retractions, Kahan `safe_unit_normalize`, and two-pass `proj_null_2pass` |
| 2 | `linear_and_gates.py` | `Ch03A`, `Ch03B`, `Ch08`, `Ch09`, `Ch10B`, `Ch13B` | `ConserverLinear` (`GaugeLinear`) across `real`, `complex_band`, `complex_3gemm`, and `quaternion` ports; `RMSNorm`; `EpistemicNorm`; max-scaled rational parity gates; Walsh-Hadamard transforms; and `endogenous_compute_gate` |
| 3 | `geometric_positions.py` | `Ch10A`, `Ch11B`, `Ch18`, `FloatNumerics` | Exact 32-bit modular `TurnU32` phase, `BandedRotaryEmbedding`, `Spin4Connection`, Shepperd `rotmat_to_quat`, chiral `SE(3)` canonical frames and IPA channels, `l=1..4` Racah spherical harmonics and 3-body Legendre invariants, dihedral/bond-angle invariants, Lorentz hyperbolic QK, and `RWSE` / Laplacian graph features |
| 4 | `batch_section.py` | `Ch03B`, `Ch06B`, `Ch11A`, `Ch11B` | Metric-measure `Section` (`SheafSection`) carrier, `TokenIngress`, `ByteSpanIngress`, `build_grid_edges_2d`, causal `pushforward_rg` / `pullback_rg` hourglasses, and multi-hop relational join cardinality |
| 5 | `multimodal_ingresses.py` | `Ch11A`, `Ch11B`, `Ch13B` | `AudioFieldIngress`, `ImageQuadtreeIngress`, `QuadtreeFieldIngress`, `VideoTubeletIngress`, `SimplexMeshIngress`, and `RelationalTableIngress` with `+log(Delta Omega)` physical cell measure |
| 6 | `latent_attention.py` | `Ch10A`, `Ch10B`, `Ch10C`, `Ch10D`, `Ch11A` | `ConserverAttention` (`SheafAttention`) with single-cache `Complex-MLA`, zero-value Helmholtz sink, associative `Spin(4)` scan, chunk-parallel `WY` `PI-Memory` (with recurrent `pi_memory_state` / `return_pi_memory_state` streaming), INT4 Hadamard KV helpers, and `O(1)` `SurpriseStreamCache` |
| 7 | `ffn_moe_and_block.py` | `Ch05A`, `Ch05C`, `Ch06A`, `Ch06B`, `Ch11B`, `Ch13B` | `ConserverFFN` (`ParityMoE`) with Hadamard rotation and Boltzmann variable-`k` Sparse MoE, `[0, 2]` `GraphSheafLayer`, `PairTriangleLayer`, `apply_tangent_pisplit`, reversible Legendre steps, and `ConserverBlock` (`SheafBlock`, supporting chunk-recurrent `pi_memory_state`) |
| 8 | `optimizer_and_losses.py` | `Ch04C`, `Ch07`, `Ch12`, `Ch13A`, `Ch14A`, `Ch14B`, `Ch16` | `ConserverOptimizer` (`TwoClockEngine`), `TwoClockScheduler`, `ConserverEMA`, `stablemax_cross_entropy`, `subs_log_probs` / `compute_subs_nelbo_loss`, `helmholtz_gibbs_loss`, `ConservativeValueHead`, `ConserverGFlowNetHead` / `gflownet_subtb_loss` / `gflownet_back_forth_mh_step` / `GFlowNetReplayBuffer`, `SpatialWorldHead` (`JEPA` + `PI-CFG` `orth_ab2` flow), `SE3FrameHead`, and `costate_mpc_plan` |
| 9 | `continual_and_growth.py` | `Ch05A`, `Ch15`, `Ch17` | `WakeQuarantineBuffer`, `nullspace_sleep_`, `covariant_nullspace_unlearn_`, `margin_gibbs_unlearn_loss`, `capture_linear_input_svd_spectra`, `slice_qr_fp64_nullspace_bases`, `step_relative_l2sp_ttt_`, `phoenix_rebirth`, `widen_model_2x`, `expand_dense_to_moe`, `prune_gauge_folded_layers`, and `retrofit_pretrained_checkpoint_` |
| 10 | `distributed_and_robustness.py` | `Ch12`, `Ch13A`, `Ch13B`, `Ch14A`, `Ch14B`, `Ch15`, `Ch16` | `Gauge-DiLoCo` (`align_worker_coupled_ports_`, `diloco_outer_step`), geodesic `orthomerge_transport_and_interpolate`, `ContinuumPIJEPA`, `liouville_volume_guard`, `KroneckerSOAPOptimizer`, `gflownet_dag_balance_loss`, and `cauchy_redescending_ce_loss` |
| 11 | `conservation_diagnostics.py` | `Ch04A`..`Ch04C`, `Ch11B`, `Ch14A`, `Ch19`, `ExportVectors` | All trajectory/matrix diagnostics, symplectic cotangent checks, 5 discrete Noether depth charges, spectral `waterfill_active_root`, `StiefelParsevalAutoencoder`, and `grand_canonical_hopfield_retrieve` |
| 12 | `fast_hardware_kernels.py` | `Ch10C`, `Ch13B`, `Ch18` | `flash_attn_zero_value_sink`, `fused_compact_pisplit`, `fused_grand_canonical_tiled_ce`, `SpherINTLinear` (wrapping both `ConserverLinear` and `nn.Linear`), `apply_spherint_ptq_`, `quantize_per_head_kv_hadamard_int4`, `MXFP8Linear`, `grouped_moe_dispatch`, and `enable_fast_hardware_kernels_` |
| 13 | `model.py` | `Ch06A`, `Ch09`, `Ch17` | `ConserverConfig`, `freeze_unused_trunk_params_`, and master `Conserver` model uniting RG hourglasses, Pass-0 spherically anchored `JFB` loops, dynamic compute gating (`compute_lambda`), `<IDK>` abstention, masked diffusion / port `TTT`, and streaming decode |

### Transparent Integration of `conserver/kernels/`

Core modules never hard-code a GPU dependency. Instead, `linear_and_gates.py`, `latent_attention.py`, `ffn_moe_and_block.py`, and `fast_hardware_kernels.py` check lightweight capability guards (`HAS_TRITON` and `can_run_triton_*` from [`kernels/`](kernels/README.md)) on every call. When tensors reside on CUDA in `BF16`, `FP16`, or `FP32` within supported tile dimensions, execution routes automatically to single-pass `@triton.jit` forward and backward kernels; on CPU, Apple MPS, or `FP64` Lean-parity checks, execution falls through seamlessly to the reference PyTorch operators. Calling `enable_fast_hardware_kernels_(model)` additionally activates module-level fast flags across an instantiated `Conserver` backbone.

## End-to-End Architecture Dataflow

```text
Raw Modalities (tokens, UTF-8 spans, audio, 2D quadtrees, 3D video, meshes, SQL)
   │
   ▼
Section / SheafSection (values [FP32 highway], coords, log_vol, valid_mask, optional SE(3)/chiral)
   │   [optional causal pushforward_rg coarsening]
   ▼
Looped ConserverBlock / SheafBlock stack (loop_steps, jfb_steps, spherical_anchor_alpha, lambda_c)
   ├── RMSNorm -> ConserverAttention (Complex-MLA + log_vol + zero-value sink + Spin(4) + PI-Memory)
   ├── [optional] GraphSheafLayer ([0, 2] Spin(4) sheaf Laplacian) & PairTriangleLayer
   ├── RMSNorm -> ConserverFFN / ParityMoE (Hadamard ports + rational mixed-parity GLU / Boltzmann MoE)
   └── Protected FP32 2-pass Kahan-Parlett PI-Split highway update
   │   [optional causal pullback_rg restitution]
   ▼
EpistemicNorm (s0^2 floor) ──► Task Heads: lm_head (+ <IDK>), ConservativeValueHead, SpatialWorldHead, SE3FrameHead
   │
   ▼
ConserverOptimizer / TwoClockEngine (Stiefel Gauge-Muon + _foreach AdamW) & Continual / Distributed Lifecycle
```

1. **Multimodal Ingress into `Section` (`SheafSection`)**:
   Instead of forcing continuous fields and relational tables into uniform 1D token assumptions, every modality enters as a discrete metric-measure section `Section(values, coords, log_vol, valid_mask)` (optionally carrying `se3_pos`, `se3_quat`, and pseudoscalar `chiral_sign`). Variable-size UTF-8 spans, coalesced image quadtree cells, resampled audio frames, 3D mesh simplices, and SQL joins record their physical cell measure in `log_vol = log(Delta Omega)` so downstream attention sums approximate resolution- and sample-rate-invariant Riemann integrals. When `rg_group_size > 1`, `pushforward_rg` coarsens the section before the inner trunk and `pullback_rg` restores fine-grain residuals afterward.

2. **`ConserverBlock` (`SheafBlock`), `PI-Split` Highway, and Anchored `JFB` Loops**:
   Inside each `ConserverBlock`, `Section.values` stays on an unnormalized `FP32` residual highway while `RMSNorm` projects branch inputs onto `S^{d-1}(sqrt(d))`:
   - *Connection and Memory*: `ConserverAttention` compresses keys and values into a single shared `Complex-MLA` latent cache (`kv_rank`) whose rotary sub-bands use `SO(2)`-commuting `complex_band` projections (`[W, R(theta)] = 0`), eliminating split-RoPE cache duplication. Attention logits incorporate `+log_vol` measure bias and a learnable zero-value Helmholtz sink `b_sink` (recording idle-head mass `p_sink`), alongside optional `Spin(4)` parallel-transport scans, chunk-parallel `WY` `PI-Memory` (`use_pi_memory`), and constant-memory `SurpriseStreamCache` eviction with `+log m_evict` centroid restitution.
   - *Relational Geometry*: When graph edges or pairwise features are supplied, `GraphSheafLayer` applies a cellular sheaf Laplacian whose spectrum lies strictly in `[0, 2]` (enabling heterophilic separation beyond `1-WL` without oversmoothing), and `PairTriangleLayer` updates sparse triangle relations.
   - *Parity-Breaking FFN and MoE*: `ConserverFFN` applies optional orthonormal Walsh-Hadamard input/hidden rotations (`hadamard_ffn`) across Stiefel `ConserverLinear` ports, breaks `Z_2` sign-flip oddness without quadratic `SwiGLU` outlier spikes via max-scaled rational `(Even + Odd) * Odd` gates (`tau_g`, `tau_u`), or routes tokens across `num_experts > 1` via auxiliary-loss-free Boltzmann variable-`k` Sparse MoE.
   - *Tangent Highway, Loops, and Dynamic Compute Allocation*: Each sublayer update `u` merges into carrier `h` through `apply_tangent_pisplit`, which uses two-pass Kahan-Parlett orthogonalization to damp collinear radial echo by `1 - mu_eff` while transmitting `100%` of tangent innovation `u_perp`. Across `loop_steps > 1`, Pass-0 spherical anchoring (`spherical_anchor_alpha`) ensures Banach contraction (`rho = 1 - alpha < 1`), Jacobian-Free Backpropagation differentiates the final `jfb_steps` passes in constant activation memory, and the scalar price `compute_lambda` (`lambda_c`) gates active loops, MoE experts, sheaf edges, triangle pairs, and `PI-Memory` along one continuous Pareto frontier.

3. **`EpistemicNorm` and Modular Task Heads**:
   Standard `RMSNorm` with a tiny `1e-6` epsilon amplifies radial noise when an out-of-distribution hidden vector approaches zero norm. At the final trunk readout, `EpistemicNorm` replaces that microscopic epsilon with a calibrated variance floor `s0^2` (`epistemic_s0 = 0.25`), smoothly quenching near-null states toward uniform predictions while perturbing unit-RMS states by less than `3.1%`:
   - *Language and Calibrated Abstention*: `lm_head` maps normalized states to `vocab_size` logits; when `use_abstain_logit=True`, `compute_covariant_abstain_logit` appends a shift-covariant `(V + 1)` `<IDK>` logit driven by the mean Helmholtz attention-sink mass `p_sink` (`logsumexp(z) + log(p_sink / (1 - p_sink)) + b_idk`).
   - *Loop-Immune Value Potentials and World Heads*: `ConservativeValueHead` parameterizes scalar state potentials `Phi(s)` so process advantages `Phi(s') - Phi(s)` sum identically to zero around any closed trajectory loop (`Ch16`). `SpatialWorldHead` and `ContinuumPIJEPA` combine teacher-free `SO(d)` Cayley dynamics, `liouville_volume_guard` anti-collapse barriers, and churn-adaptive `orth_ab2` flow sampling (`Ch07`, `Ch12`), while `SE3FrameHead` predicts rigid `SE(3)` molecular updates.

4. **`ConserverOptimizer` (`TwoClockEngine`) and Continual / Distributed Lifecycle**:
   - *Two-Clock Variational Optimization*: Passing `model.named_parameters()` to `ConserverOptimizer` partitions trainable tensors automatically into matrix/complex/quaternion fiber ports (`muon` group) and embeddings, task heads, and scalar parameters (`adam` group). Matrix ports advance via batched Stiefel `Gauge-Muon` steps—combining pre/post-polar two-pass `PI` halfspace momentum projection (`pi_halfspace_project`) with IEEE-754 dyadic quintic polar retractions and maintained Stiefel port synchronization—while non-matrix parameters advance via vectorized `_foreach` `AdamW`, coordinated across warmup-stable-decay cooling by `TwoClockScheduler`.
   - *Lifecycle and Distributed Scaling*: `continual_and_growth.py` provides `WakeQuarantineBuffer` staging, zero-forgetting `nullspace_sleep_` consolidation, retain-safe `covariant_nullspace_unlearn_`, rank-restoring `phoenix_rebirth`, exact step-0 `widen_model_2x` and `expand_dense_to_moe` growth, and `retrofit_pretrained_checkpoint_`. For multi-worker training and model merging, `distributed_and_robustness.py` provides coupled-port `Gauge-DiLoCo` (`align_worker_coupled_ports_`, `diloco_outer_step`), geodesic `orthomerge_transport_and_interpolate` on `SO(d)`, `KroneckerSOAPOptimizer`, and outlier-resistant `cauchy_redescending_ce_loss`.

## Tri-Type Numerical Precision Design

`conserver` assigns every tensor and accumulator to one of three numerical regimes matched to its condition number and algebraic group (`Ch05C`, `Ch08`..`Ch11`, `Ch13A`, `Ch18`):

| Precision Tier | Representative Formats | Assigned Operators and State | Conservation Reason |
| :--- | :--- | :--- | :--- |
| **Type I — Highway, Master Weights, & Cancellations** | `FP32` (or `FP64` in verification mode) | `Section.values` residual highway, 2-pass Kahan-Parlett `PI-Split`, `log_vol` reductions, `ConserverOptimizer` master weights & momentum, dyadic quintic polar steps, `PI-Memory` solves, `complex_band` unitary retractions | Prevents `BF16` sublayer update stagnation (`1 + 1e-3 == 1`), catastrophic cancellation in `<h, u_perp>`, and `SO(2)` rotary commutator drift |
| **Type II — Bulk Stiefel & Hadamard Fiber Ports** | `BF16`, `FP16`, `MXFP8`, `SpherINT4` | `ConserverLinear` (`real`, `quaternion`), `MXFP8Linear`, `SpherINTLinear`, Flash zero-value-sink SDPA tiles, Walsh-Hadamard blocks, max-scaled rational parity gates | Orthogonal/Stiefel condition number `kappa = 1` and Hadamard crest factor `kappa <= 4` bound quantization error without dynamic-range spikes |
| **Type III — Modular Phase & Spectral Solvers** | `TurnU32` (`uint32` turns) and `FP64` | `TurnU32` / `BandedRotaryEmbedding(use_binary_turns=True)` phase; `FP64` `RWSE` graph walks, `OrthoMerge` real-Schur `SO(d)` geodesics, `Liouville` barriers, `nullspace_sleep_` spans | Eliminates floating-point `2 pi` modulo precision loss at million-token offsets and preserves spectral/nullspace orthogonality |

## Runnable 25-Line Quickstart

```python
import torch
import torch.nn.functional as F
from conserver import Conserver, ConserverConfig, ConserverOptimizer

cfg = ConserverConfig(
    vocab_size=4096,
    d_model=128,
    n_layers=4,
    n_heads=4,
    d_ff=352,
    kv_rank=32,
    rot_dim=16,
    use_binary_turns=True,
    hadamard_ffn=True,
    use_abstain_logit=True,
    loop_steps=2,
)
model = Conserver(cfg)
optimizer = ConserverOptimizer(model.named_parameters(), lr_muon=0.02, lr_adam=3e-3)

tokens = torch.randint(0, cfg.vocab_size, (2, 64))
logits = model(tokens, is_causal=True, compute_lambda=0.05)  # (2, 64, vocab_size + 1)
loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size + 1), tokens[:, 1:].reshape(-1))
loss.backward()
optimizer.step()
```
