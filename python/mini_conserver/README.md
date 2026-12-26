# Mini-Conserver: Pedagogical PyTorch Reference

`mini_conserver` is a self-contained, pure-PyTorch reference implementation of the `Conserver` language-model architecture and two-clock variational optimizer. While the full `conserver/` package spans 13 core modules and custom `@triton.jit` GPU kernels to support multimodal cellular sheaves, variable-`k` Sparse MoE routing, continual learning, distributed synchronization, and low-bit hardware formats, `mini_conserver` isolates the core sequence backbone into four focused modules (`1,420` lines of implementation code across `model.py`, `attention.py`, `primitives.py`, and `optimizer.py`, plus the `144`-line verification script and `60`-line package index) designed to be read end-to-end in 15 minutes.

## Purpose and Scope

When studying a new architecture, production kernel dispatch paths, custom autograd wrappers, and multi-device collectives can obscure the underlying linear algebra. Following the pedagogical ethos of `nanoGPT`, `mini_conserver` depends only on standard `torch` operations—zero custom Triton or C++ extensions and zero third-party runtime packages—so every forward and optimizer step can be inspected directly with standard Python debugging tools.

Compactness here does not mean mathematical approximation:

- **Exact Lean 4 numerical parity**: Core primitives (`RMSNorm`, `EpistemicNorm`, `bounded_mixed_parity_glu`, `apply_tangent_pisplit`, and 5-step Schatten-32 `dyadic_polar_retract`) implement the exact rational, Kahan-Parlett, and dyadic formulas formalized in `../../lean`, matching `lean/test_vectors.json` (`ExportVectors.lean`) to `1e-13` maximum absolute error in `FP64` and `2e-6` in `FP32`.
- **Principled mixed-precision boundaries**: All matrix multiplies and elementwise gates—`MiniStiefelLinear`, `ComplexBandLinear`, `BandedRoPE` rotations, `MiniConserverAttention` `Q @ K^T` and `P @ V` products, `MiniConserverFFN` Kahan max-scaled rational gates, and `BF16` 5-step quintic polar iterations—execute natively in the layer's low-precision dtype (`BF16`, `FP16`, `FP32`, or `FP64`) without upcasting GEMM operands. Scalar reductions (`_reduction_dtype`: `RMSNorm`, `EpistemicNorm`, attention `softmax`/`logsumexp`, and scalar Frobenius norms), the `MiniConserverBlock` residual highway (`apply_tangent_pisplit`), and `MiniConserverOptimizer` master weights use `FP32` (or `FP64` when inputs are `FP64`), while `BandedRoPE` wraps positional phases in `FP64`.

---

## Package Organization and 15-Minute Reading Order

Read the package top-down from the full language model to its underlying geometric primitives, optimizer, and executable checks. Throughout the walkthrough below, `B` denotes batch size, `T` sequence length, `D = d_model` hidden width, `H = n_heads` attention head count, `d_h = D // H` per-head width, `kv_rank` compressed latent KV width, `rot_dim` per-head rotary width (`nope_dim = d_h - rot_dim`), `d_ff` feed-forward intermediate width, and `V = vocab_size` token vocabulary size.

| Order | Module | Lines | Core Classes & Functions | Primary Responsibility |
| :--- | :--- | ---: | :--- | :--- |
| **1** | `model.py` | `272` | `MiniConserverConfig`, `MiniConserverFFN`, `MiniConserverBlock`, `MiniConserver` | Pre-norm Conserver blocks, `FP32` residual highway, anchored `JFB` loops, `EpistemicNorm` + `<IDK>` readout |
| **2** | `attention.py` | `414` | `MiniStiefelLinear`, `ComplexBandLinear`, `BandedRoPE`, `MiniConserverAttention` | Orthonormal/unitary linear ports, `FP64`-wrapped rotary bands, single-cache `Complex-MLA`, zero-value sink `b_sink` |
| **3** | `primitives.py` | `442` | `MiniSection`, `RMSNorm`, `EpistemicNorm`, `bounded_mixed_parity_glu`, `apply_tangent_pisplit`, `dyadic_polar_retract` | Covariant token carrier, norms, overflow-safe rational gates, 2-pass tangent split, 5-step SVD-free polar retraction |
| **4** | `optimizer.py` | `292` | `MiniConserverOptimizer` | Two-clock matrix Stiefel `Gauge-Muon` + scalar/embedding `AdamW`, 2-pass `pi_momentum`, angular gradient clipping |
| **5** | `__main__.py` | `144` | `run_smoke_verification` | Deterministic 8-step next-token training loop and 4 architectural invariance checks (`python -m mini_conserver`) |

`__init__.py` (`60` lines) re-exports all 17 public classes and helper functions across these modules.

### 1. `model.py` (`272` lines) — Top-Level `MiniConserver` and Conserver Blocks

Start in `MiniConserver.forward` to trace a batch of `input_ids` of shape `(B, T)` through the network:

1. **Embedding and `FP32` highway promotion**: Token embeddings `(B, T, D)` are scaled by `sqrt(D)`, promoted to `FP32` when stored in `BF16` or `FP16`, and wrapped in a uniform `MiniSection` (`coords = 0..T-1`, `log_vol = 0`, `valid_mask = True`). Each block's output projections (`o_proj` and `w_down`) initialize their scalar `gain` to `1 / (loop_steps * sqrt(2 * n_layers))` so cumulative residual updates remain `O(1)` across depth and recurrent passes; keeping the carrier in `FP32` prevents small depth-scaled updates from rounding down to zero.
2. **Pre-norm Conserver block (`MiniConserverBlock`)**: Each Conserver block normalizes the carrier with `RMSNorm`, runs `MiniConserverAttention` to produce an update `u_attn` of shape `(B, T, D)`, and merges it onto the `FP32` carrier via `apply_tangent_pisplit`. A second `RMSNorm` feeds `MiniConserverFFN`—which mirrors the two-branch `SwiGLU` layout (`w_gate`, `w_up`, `w_down` using `MiniStiefelLinear`) while replacing unbounded `SiLU(g) * u` with `bounded_mixed_parity_glu`—followed by a second `apply_tangent_pisplit` merge.
3. **Anchored weight-shared `JFB` loops (`loop_steps`, `jfb_steps`)**: When `loop_steps > 1`, `MiniConserver` applies its `n_layers` stack repeatedly to refine latent representations without adding parameters. Warmup passes (`loop_idx < loop_steps - jfb_steps`) execute under `torch.no_grad()` to hold activation memory constant, and only the final `jfb_steps` passes record autograd graphs (Jacobian-Free Backpropagation). After each pass, `spherical_anchor_alpha` (`0.15` by default) blends `(1 - alpha) * h + alpha * h0_sph` and re-applies `RMSNorm` so recurrent iterations contract reliably and retain input-token identity.
4. **Calibrated readout and `<IDK>` abstention**: `EpistemicNorm` maps final features `(B, T, D)` into the weight-tied `lm_head` to form `vocab_logits` of shape `(B, T, V)`. Setting `use_abstain_logit=True` appends a `(V + 1)`-th `<IDK>` logit equal to `logsumexp(vocab_logits) + logit(mean_p_sink) + abstain_bias` of shape `(B, T, V + 1)`. Adding any constant `+c` to all `V` vocabulary logits shifts `logsumexp(vocab_logits)` by `+c` as well, keeping softmax abstention probability invariant under logit translation while coupling `<IDK>` directly to mean attention-sink mass.

### 2. `attention.py` (`414` lines) — Orthogonal Ports and Single-Cache `Complex-MLA`

Standard Multi-Head Latent Attention (`MLA`) compresses keys and values into a low-rank latent vector, but an arbitrary real projection matrix `W` does not commute with 2D rotary position embeddings (`RoPE`): rotating before projection differs from rotating after projection. Traditional `MLA` works around this non-commutativity by maintaining a separate unshared rotary key cache alongside the compressed latent cache.

`attention.py` resolves that tension algebraically in four components:

- **`MiniStiefelLinear`**: Bias-free linear projection whose effective weight `dyadic_polar_retract(weight) * gain` separates orthonormal row/column directions (`Q @ Q^T = I` or `Q^T @ Q = I`) from a learnable scalar `gain`, preventing singular-value collapse or growth across deep or looped Conserver blocks.
- **`ComplexBandLinear` and `BandedRoPE`**: A `2 x 2` planar rotation `[[cos theta, -sin theta], [sin theta, cos theta]]` commutes with a `2 x 2` real matrix if and only if that matrix has the complex-multiplication form `[[a, -b], [b, a]]`. `BandedRoPE` groups rotary channels into shared-frequency bands—computing `pos * inv_freq` and wrapping into `[-pi, pi]` in `FP64` so large token offsets do not lose mantissa precision—while `ComplexBandLinear` restricts weights within each band to complex unitary blocks (`w_real + i * w_imag` retracted via Hermitian polar iteration). Consequently, `k_up_rot(RoPE(c))` equals `RoPE(k_up_rot(c))`.
- **Single-cache `MiniConserverAttention`**: Input `x` of shape `(B, T, D)` compresses through `kv_down` into `c_raw` of shape `(B, T, kv_rank)`. Rotating the rotary slice by `+theta(t)` produces `c_tilde_rot`, the single vector needed in a streaming KV cache: applying `k_up_rot(c_tilde_rot)` yields position-rotated keys `(B, H, T, rot_dim)` directly, while inverse-rotating `c_tilde_rot` by `-theta(t)` recovers the unrotated latent feeding non-positional keys `k_up_nope` `(B, H, T, nope_dim)` and values `v_up` `(B, H, T, d_h)`.
- **Measure weighting and zero-value sink (`b_sink`)**: Scaled dot-product scores `(B, H, T, T)` add key `log_vol` `(B, 1, 1, T)` so merged or variable-measure tokens contribute proportionally to `exp(log_vol)`. Before softmax, one learnable scalar column `b_sink` per head (`(H,)`) is appended to form probabilities `(B, H, T, T + 1)` whose `(T + 1)`-th value vector is implicitly zero: when no context token matches a query, heads route unused mass `p_sink` of shape `(B, H, T)` into the zero sink rather than dumping spurious weight onto initial tokens.

### 3. `primitives.py` (`442` lines) — Carrier, Bounded Gates, `PI-Split`, and Polar Retraction

`primitives.py` implements the stateless mathematical operators shared by the model and optimizer:

- **`MiniSection`**: Bundles token features `values` `(B, T, D)` with positional `coords` `(B, T)`, log-measure weights `log_vol` `(B, T)`, and padding `valid_mask` `(B, T)`, providing `measure_weights()` to convert masked log-volumes into normalized per-sequence weights summing to `1`.
- **`RMSNorm` and `EpistemicNorm`**: Pre-sublayer `RMSNorm` normalizes by `rsqrt(mean(x^2) + 1e-5)`. At the final readout, tiny `eps = 1e-5` would amplify numerical noise in near-zero hidden vectors (`x -> 0`) by `~300x` into spurious logit confidence. `EpistemicNorm` replaces `eps` with a finite baseline floor `s0^2` (`s0 = 0.25`, `s0^2 = 0.0625`), leaving unit-RMS states nearly unchanged while shrinking weak or uncertain states smoothly toward zero logits (uniform token probabilities).
- **`bounded_mixed_parity_glu`**: Combines the odd curve `algebraic_spherical_gate(u) = tau * u / sqrt(tau^2 + u^2)` in `(-tau, +tau)` and the nonnegative even curve `algebraic_even_gate(g) = tau * g^2 / (tau^2 + g^2)` in `[0, tau)` into `0.5 * (odd(g) + even(g)) * odd(u)`. Dividing numerator and denominator by `max(|x|, tau)` first keeps intermediate squares in `[0, 1]`, avoiding `exp` calls and preventing `FP16` overflow even at `|x| = 65000` while bounding every FFN activation strictly inside `(-tau_g * tau_u, +tau_g * tau_u)` (`(-16, +16)` at default `tau_g = tau_u = 4.0`).
- **Two-pass `apply_tangent_pisplit`**: Standard residual addition `h + u` accumulates components parallel to `h` across depth. On an `FP32` (or `FP64`) accumulator, `apply_tangent_pisplit` runs two Kahan-Parlett Gram-Schmidt passes to split `u = u_parallel + u_perp` accurately even when `||u|| >> ||h||`. Perpendicular angular updates `u_perp` pass at full weight, while radial drift `u_parallel` is damped by `1 - mu / (1 + (||u||^2 / ||h||^2) / tau^2)` (recovering ordinary `h + u` in the limits `mu = 0` or `||h|| -> 0`).
- **5-step Schatten-32 `dyadic_polar_retract`**: Projects real matrices `(rows, cols)` and paired complex matrices `(w_real, w_imag)` onto closest orthonormal rows or columns without `torch.linalg.svd`. Four normalized Gram-squaring steps (`G -> G^2 -> G^4 -> G^8`) evaluate the Schatten-32 upper bound `||(X X^T)^8||_F^(1/16)` within `~2%` of `sigma_max(X)`, placing all singular values safely in `(0, 1]`. Five steps of the dyadic quintic polynomial `p(s) = (15/8) s - (10/8) s^3 + (3/8) s^5` then snap singular values cubically onto `1.0`.

### 4. `optimizer.py` (`292` lines) — Two-Clock `MiniConserverOptimizer`

`MiniConserverOptimizer` partitions `model.named_parameters()` automatically by tensor geometry:

- **`"muon"` clock (`lr_muon = 0.02`)**: Covers 2D non-embedding weights (`MiniStiefelLinear.weight`) and paired complex weights (`ComplexBandLinear.w_real`, `w_imag`). Before accumulating momentum and again after 5-step real or joint Hermitian polar retraction, two Kahan-Parlett half-space projection passes (`pi_momentum=True`) remove any component pointing uphill against the current gradient (`<v, g> < 0`). Rectangular updates scale by `sqrt(max(1, rows / cols))` for uniform RMS step size across aspect ratios.
- **`"adam"` clock (`lr_adam = 3e-3`)**: Covers token embeddings (`embed`, `lm_head`), 1D normalization scales, scalar `gain` parameters, `b_sink`, and `abstain_bias` with bias-corrected `AdamW`.
- **Shared angular clipping and `FP32` master weights**: Both groups share scale-invariant global angular gradient clipping based on `sqrt(sum(||W||_F^2 * ||grad||_F^2)) <= max_ang_norm`, and automatically maintain `FP32` master parameter copies whenever model weights reside in `BF16` or `FP16`.

### 5. `__main__.py` (`144` lines) — Executable Walkthrough and Invariance Checks

Running `python -m mini_conserver` trains a 2-layer, 2-loop `MiniConserver` for 8 deterministic steps and verifies Stiefel orthogonality, `Complex-MLA` rotary commutation, `EpistemicNorm` zero-signal quenching, and `<IDK>` shift invariance.

---

## What `mini_conserver` Includes vs. Full `conserver/`

| Capability Area | Implemented in `mini_conserver/` | Reserved for Full `conserver/` |
| :--- | :--- | :--- |
| **Token Carrier** | `MiniSection` (`values`, `coords`, `log_vol`, `valid_mask`) + normalized `measure_weights()` | Full `Section` (`SheafSection`) with causal RG pushforward/pullback hourglass and UTF-8 byte-span ingress |
| **Norms & Calibration** | Pre-sublayer `RMSNorm`, `s0^2`-floored `EpistemicNorm`, and shift-covariant `(V + 1)` `<IDK>` abstention | Tiled cross-entropy + `<IDK>` kernels and `SpatialWorldHead` with `v_cond`-orthogonal `PI-CFG` flow sampling |
| **FFN & Routing** | Dense `MiniConserverFFN` with overflow-safe `bounded_mixed_parity_glu` | Loss-free Boltzmann sparse variable-`k` MoE (`ParityMoE`), grouped MoE dispatch, and 5-axis `compute_lambda` gate |
| **Residual Highway** | Two-pass Kahan-Parlett `apply_tangent_pisplit` on an `FP32`-protected residual stream | Fused compact `PI-Split` kernel and reversible Legendre / symplectic depth integration |
| **Orthogonal Ports** | 5-step Schatten-32 `dyadic_polar_retract` on real (`MiniStiefelLinear`) and complex (`ComplexBandLinear`) ports | 3D batched real, complex `3-GEMM`, and quaternion `Sp(q)` ports plus compact-`WY` double-Householder maps |
| **Attention & Memory** | Single-cache `Complex-MLA`, `FP64`-wrapped `BandedRoPE`, `+log_vol` measure bias, and zero-value sink `b_sink` | Modular integer `TurnU32` phase, `Spin(4)` associative scan, two-tier `WY` `PI-Memory`, and `O(1)` `SurpriseStreamCache` |
| **Recurrence & Modalities** | Weight-shared `JFB` loops (`loop_steps`, `jfb_steps`) with `torch.no_grad()` warmup and spherical input anchor | Banach contraction halting; audio, 2D image quadtree, 3D video tubelet, `GraphSheafLayer`, chiral `SE(3)` IPA, SQL, and `ContinuumPIJEPA` + `Liouville` |
| **Lifecycle & Hardware** | Two-clock `MiniConserverOptimizer` (real/complex `Gauge-Muon` + `AdamW` + angular clip + `FP32` master weights) | Continual `Nullspace Sleep` / unlearning, `Phoenix` rebirth, `2x` growth, `Gauge-DiLoCo`, `OrthoMerge`, `Helmholtz-Gibbs` RL, `SpherINT` / `MXFP8`, and fused `@triton.jit` GPU kernels |

---

## Running `mini_conserver`

### 1. Deterministic Smoke Run and Invariance Checks

From the repository root (with `torch>=2.4` installed), run the built-in walkthrough:

```bash
cd python && python -m mini_conserver
```

Expected deterministic output (`torch.manual_seed(42)`):

```text
mini_conserver smoke verification passed: initial_loss=7.6630, final_loss=5.3235
```

After the 8-step next-token loop (`B=4`, `T=32`, `vocab_size=128`, `d_model=64`, `n_layers=2`, `loop_steps=2`), `run_smoke_verification()` executes four built-in invariance assertions:

1. **Stiefel row orthogonality**: Checks that 5-step `dyadic_polar_retract(kv_down.weight)` satisfies `||Q @ Q^T - I||_max < 1e-5` without `torch.linalg.svd`.
2. **Single-cache `Complex-MLA` rotary commutation**: Checks that `k_up_rot(RoPE(c))` matches `RoPE(k_up_rot(c))` (`max_abs_err < 1e-5`), confirming that a single rotated latent vector suffices for key reconstruction.
3. **`EpistemicNorm` zero-signal quenching**: Checks that `out_norm(torch.zeros(2, 4, d_model))` evaluates identically to `0.0` across all channels rather than magnifying epsilon-scale noise.
4. **Shift-invariant `<IDK>` abstention probability**: Checks that offsetting `vocab_logits` by `+12.5` shifts the `(V + 1)`-th `<IDK>` logit equally and leaves softmax `P(<IDK>)` unchanged (`max_abs_diff < 1e-6`).

### 2. Minimal 20-Line Training Example

```python
import torch
import torch.nn.functional as F
from mini_conserver import MiniConserver, MiniConserverConfig, MiniConserverOptimizer

torch.manual_seed(0)
cfg = MiniConserverConfig(
    vocab_size=256, d_model=128, n_layers=4, n_heads=4,
    d_ff=256, kv_rank=64, rot_dim=16, loop_steps=2, jfb_steps=1,
)
model = MiniConserver(cfg)
optimizer = MiniConserverOptimizer(model.named_parameters(), lr_muon=0.02, lr_adam=3e-3)
tokens = torch.randint(0, cfg.vocab_size, (4, 64))   # (B=4, T=64) input token IDs
targets = torch.roll(tokens, shifts=-1, dims=-1)     # (B=4, T=64) next-token targets

for step in range(10):
    optimizer.zero_grad()
    logits = model(tokens)                           # (B=4, T=64, V=256) vocabulary logits
    loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1))
    loss.backward()
    optimizer.step()
```
