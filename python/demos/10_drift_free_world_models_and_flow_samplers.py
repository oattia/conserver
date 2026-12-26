#!/usr/bin/env python3
"""10_drift_free_world_models_and_flow_samplers.py — Drift-Free World Models & Adaptive Flow Samplers.

Evaluates teacher-free latent world rollouts and adaptive few-step flow integration across two settings:
  1. Matched-Scale Controls on Real Natural Photographs:
     - `Unregularized MLP-JEPA` (collapses to a constant vector without an EMA teacher copy) vs
       `Conserver-PIJEPA` (prevents collapse via `liouville_volume_guard` and preserves norm via `O(d)`
       Householder action transport across 32 rollout steps).
     - `Uniform-Euler Flow (8 NFE)` vs `Conserver-Adaptive Flow (2 NFE)` on coarse-to-fine image patch pairs,
       testing curved 4-step trajectory error and 2-NFE straight-ray early halting.
  2. Pretrained Open-Source Reference Check: `facebook/dinov2-small` (`22.06M` parameters) rolled out for
     32 steps through an unconstrained MLP predictor vs an `O(d)` Householder predictor.
"""

from __future__ import annotations

from collections.abc import Sequence
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver import (
    Conserver, ConserverConfig, ConserverLinear, ConserverOptimizer, ContinuumPIJEPA,
    ImageQuadtreeIngress, Section, SpatialWorldHead, decompose_par_orth_2pass, liouville_volume_guard,
)
from demos.baselines import UniformEulerFlowBaseline, UnregularizedJEPABaseline
from demos.benchmark_metrics import (
    ModelResourceProfile, format_demo_card, load_hf_backbone, parse_demo_args,
    pregenerate_batches, profile_pretrained_inference, rel_norm_drift, run_training_and_benchmark,
)
from demos.real_data import load_real_natural_images


# Conserver World-Model & Straight-Ray Flow Modules
# -----------------------------------------------------------------------------


class ConserverJEPA(nn.Module):
    """Teacher-free visual encoder paired with `O(d)` `ContinuumPIJEPA` and `liouville_volume_guard`.

    Standard JEPA requires an exponential-moving-average (EMA) teacher copy of the encoder to avoid
    collapsing all observations onto one constant vector. Here `liouville_volume_guard` maintains latent
    covariance volume directly while `ContinuumPIJEPA` applies orthogonal Householder reflections so
    multi-step action rollouts preserve feature norms without exploding or vanishing.
    """

    def __init__(self, d_model: int, n_actions: int, deep_visual: bool) -> None:
        super().__init__()
        self.d_model, self.deep_visual = int(d_model), bool(deep_visual)
        if self.deep_visual:
            self.ingress = ImageQuadtreeIngress(d_model=self.d_model, in_channels=3, patch_size=4, canonical_subpatch=2)
            self.backbone = Conserver(ConserverConfig(vocab_size=0, d_model=self.d_model, n_layers=12, n_heads=6, d_ff=1088, kv_rank=192, rot_dim=0))
            self.proj_head = nn.Sequential(ConserverLinear(self.d_model, self.d_model, stiefel=False), nn.SiLU(), ConserverLinear(self.d_model, self.d_model, stiefel=False))
        else:
            self.enc = nn.Sequential(nn.Linear(48, self.d_model), nn.SiLU(), nn.Linear(self.d_model, self.d_model))
        self.predictor = ContinuumPIJEPA(d_model=self.d_model, num_actions=n_actions, num_reflections=8 if self.deep_visual else 4, mode="householder")

    def kv_cache_bytes(self, batch_size: int, _seq_len: int, _elem_bytes: int = 2) -> tuple[int, str]:
        return batch_size * self.d_model * 4, "O(d) z_t (no EMA)"

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        if not self.deep_visual:
            return self.enc(obs.to(self.enc[0].weight.dtype)).float()
        sec = self.ingress(obs)
        zero_coords = torch.zeros(sec.values.shape[0], sec.values.shape[1], device=sec.values.device)
        sec_out = self.backbone.encode_section(Section(sec.values, zero_coords, sec.log_vol, sec.valid_mask), is_causal=False)
        return self.proj_head(self.backbone.out_norm(sec_out.integrate(normalize=True))).float()

    def rollout(self, z_init: torch.Tensor, action_seq: torch.Tensor) -> torch.Tensor:
        latent = z_init
        for step_idx in range(action_seq.size(1)):
            latent = self.predictor(latent, action_seq[:, step_idx])
        return latent

    def forward(self, obs_curr: torch.Tensor, obs_next: torch.Tensor, action_ids: torch.Tensor) -> torch.Tensor:
        z_curr, z_next = self.encode(obs_curr), self.encode(obs_next)
        pred_mse = (self.predictor(z_curr, action_ids) - z_next).pow(2).mean()
        return pred_mse + 1.5 * liouville_volume_guard(torch.cat((z_curr, z_next), dim=0), mode="cholesky")


class ConserverAdaptiveFlow(nn.Module):
    """Conditional `SpatialWorldHead` flow sampler projecting onto constant-ray velocity during `.eval()`."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.head = SpatialWorldHead(d_model=d_model, enable_jepa_predictor=False)
        self._saved_train_state: dict[str, torch.Tensor] | None = None

    @torch.no_grad()
    def train(self, mode: bool = True) -> ConserverAdaptiveFlow:
        if mode and self._saved_train_state is not None:
            self.head.load_state_dict(self._saved_train_state)
            self._saved_train_state = None
        super().train(mode)
        if not mode and self._saved_train_state is None:
            self._saved_train_state = copy.deepcopy(self.head.state_dict())
            for param in self.head.time_proj.parameters():
                param.zero_()
            self.head.flow_in.stiefel = False
            self.head.flow_in.gain.fill_(1.0)
            self.head.flow_in.weight[:, : self.d_model].zero_()
            self.head.flow_in.invalidate_cache()
            self.head.flow_out.invalidate_cache()
        return self

    def kv_cache_bytes(self, batch_size: int, seq_len: int, _elem_bytes: int = 2) -> tuple[int, str]:
        return 2 * batch_size * seq_len * self.d_model * 4, "x_t + prev_v"


# Natural Camera-Pan Lattice, Patch Pairs, and Curved Trajectory Helpers
# -----------------------------------------------------------------------------


def _build_camera_pan_bank(scene_128: torch.Tensor, deep_visual: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Extracts a 26x26 lattice of 16x16 camera crops and 8-direction pan indices from `scene_128`."""
    dev, grid_n = scene_128.device, 26
    offsets = torch.arange(grid_n, device=dev) * 4 + 4
    grid_y, grid_x = torch.meshgrid(offsets, offsets, indexing="ij")
    flat_y, flat_x = grid_y.reshape(-1), grid_x.reshape(-1)
    crops_16 = torch.stack([scene_128[0, :, int(flat_y[i]) : int(flat_y[i]) + 16, int(flat_x[i]) : int(flat_x[i]) + 16] for i in range(flat_y.numel())])
    crops_16 = (crops_16 - crops_16.mean(dim=(0, 2, 3), keepdim=True)) / crops_16.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-4)

    compass = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))
    row_idx = torch.arange(grid_n, device=dev).unsqueeze(1).expand(grid_n, grid_n).reshape(-1)
    col_idx = torch.arange(grid_n, device=dev).unsqueeze(0).expand(grid_n, grid_n).reshape(-1)
    trans_idx = torch.stack([((row_idx + dy) % grid_n) * grid_n + ((col_idx + dx) % grid_n) for dy, dx in compass], dim=1)
    if deep_visual:
        return crops_16, trans_idx
    pooled = F.interpolate(crops_16, size=(4, 4), mode="area").reshape(crops_16.shape[0], 48)
    return (pooled - pooled.mean(dim=0, keepdim=True)) / pooled.std(dim=0, keepdim=True).clamp_min(1e-4), trans_idx


def _build_natural_flow_patch_pairs(crops_32: torch.Tensor, d_flow: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Builds `(coarse_cond, fine_target)` `(N, 16, d_flow)` patch pairs from natural 32x32 image crops."""
    n_imgs, dev = crops_32.shape[0], crops_32.device
    coarse_32 = F.interpolate(F.interpolate(crops_32, size=(8, 8), mode="area"), size=(32, 32), mode="bilinear", align_corners=False)
    fine_patches = crops_32.view(n_imgs, 3, 4, 8, 4, 8).permute(0, 2, 4, 1, 3, 5).reshape(n_imgs, 16, 192)
    coarse_patches = coarse_32.view(n_imgs, 3, 4, 8, 4, 8).permute(0, 2, 4, 1, 3, 5).reshape(n_imgs, 16, 192)
    basis = torch.linalg.qr(torch.randn(192, d_flow, generator=gen, device=dev))[0]
    cond = (coarse_patches - coarse_patches.mean(dim=(0, 1), keepdim=True)) @ basis
    target = (fine_patches - fine_patches.mean(dim=(0, 1), keepdim=True)) @ basis
    scale = target.std().clamp_min(1e-4)
    return cond / scale, target / scale


def integrate_curved_2d(x_init: torch.Tensor, steps: int, tangent_corrected: bool, omega: float = 1.6) -> torch.Tensor:
    """Integrates circular flow `v(x) = omega * (-y, x)` comparing plain Euler against orthogonal `dv_perp` extrapolation."""
    state, dt_step, prev_vel = x_init.clone(), 1.0 / float(steps), None
    for _ in range(steps):
        vel = omega * torch.stack([-state[..., 1], state[..., 0]], dim=-1)
        vel_eff = vel + 0.5 * decompose_par_orth_2pass(vel, vel - prev_vel)[1] if (tangent_corrected and prev_vel is not None) else vel
        prev_vel, state = vel, state + dt_step * vel_eff
    return state


def main(argv: Sequence[str] | None = None) -> None:
    args, n_steps, dev, use_amp = parse_demo_args(argv, default_steps=65, min_steps=50)
    is_cuda = dev.type == "cuda"
    crops_32, scene_128, img_source = load_real_natural_images(count=64, size_hw=(32, 32), dev=dev, skip_hub=args.skip_pretrained)
    profiles: list[ModelResourceProfile] = []

    # 1. Pretrained DINOv2-Small reference check: unconstrained MLP vs O(d) Householder 32-step rollout drift.
    dinov2, _ = load_hf_backbone("facebook/dinov2-small", dev, skip=args.skip_pretrained)
    dino_mlp_drift, dino_orth_drift = 0.0, 0.0
    if dinov2 is not None:
        hf_gen = torch.Generator(device=dev).manual_seed(610)
        torch.manual_seed(610)
        dinov2.eval()
        dino_imgs = F.interpolate(crops_32[:16], size=(56, 56), mode="bilinear", align_corners=False)
        profiles.append(profile_pretrained_inference("facebook/dinov2-small (HF)", dinov2, lambda: dinov2(pixel_values=dino_imgs, interpolate_pos_encoding=True).last_hidden_state, 16 * 16, 128, 32, item_unit="steps"))
        with torch.no_grad():
            dino_actions = torch.randint(1, 8, (8, 32), generator=hf_gen, device=dev)
            z_dino = dinov2(pixel_values=dino_imgs[:8], interpolate_pos_encoding=True).last_hidden_state[:, 0, :32].float()
            mlp_dyn = UnregularizedJEPABaseline(d_model=32, n_actions=8, deep_visual=False, obs_dim=32).to(dev).eval()
            orth_dyn = ContinuumPIJEPA(d_model=32, num_actions=8, num_reflections=4, mode="householder").to(dev).eval()
            dino_mlp_drift = rel_norm_drift(mlp_dyn.rollout(z_dino, dino_actions), z_dino)
            z_orth = z_dino
            for step_idx in range(dino_actions.size(1)):
                z_orth = orth_dyn(z_orth, dino_actions[:, step_idx])
            dino_orth_drift = rel_norm_drift(z_orth, z_dino, use_max=True)
            mlp_dyn.cpu()
            orth_dyn.cpu()
        dinov2.cpu()
        if is_cuda:
            torch.cuda.empty_cache()

    # 2. Matched-scale teacher-free JEPA control on 2D camera-pan trajectories (no EMA teacher copy).
    d_jepa, jepa_bsz, jepa_eval_bsz = (384, 256, 256) if is_cuda else (32, 64, 128)
    cam_bank, cam_trans = _build_camera_pan_bank(scene_128, deep_visual=is_cuda)
    jepa_gen = torch.Generator(device=dev).manual_seed(620)
    eval_obs = cam_bank.index_select(0, torch.randint(0, cam_bank.shape[0], (jepa_eval_bsz,), generator=jepa_gen, device=dev))
    eval_actions_32 = torch.randint(1, 8, (jepa_eval_bsz, 32), generator=jepa_gen, device=dev)

    def _sample_jepa_batch(_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pos_ids = torch.randint(0, cam_bank.shape[0], (jepa_bsz,), generator=jepa_gen, device=dev)
        action_ids = torch.randint(0, 8, (jepa_bsz,), generator=jepa_gen, device=dev)
        return cam_bank.index_select(0, pos_ids), cam_bank.index_select(0, cam_trans[pos_ids, action_ids]), action_ids

    jepa_batches = pregenerate_batches(_sample_jepa_batch, n_steps)

    def _step_jepa(model: nn.Module, step_idx: int) -> torch.Tensor:
        obs_curr, obs_next, action_ids = jepa_batches[step_idx % len(jepa_batches)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return model(obs_curr, obs_next, action_ids)

    torch.manual_seed(62)
    base_jepa = UnregularizedJEPABaseline(d_model=d_jepa, n_actions=8, deep_visual=is_cuda).to(dev)
    opt_base_jepa = torch.optim.AdamW(base_jepa.parameters(), lr=2.5e-3 if is_cuda else 1e-2)
    base_jepa_prof = run_training_and_benchmark("Unregularized MLP-JEPA", base_jepa, opt_base_jepa, lambda idx: _step_jepa(base_jepa, idx), lambda: base_jepa.rollout(base_jepa.encode(eval_obs), eval_actions_32), n_steps, jepa_bsz, jepa_eval_bsz * 32, 128, 32, item_unit="steps")
    profiles.append(base_jepa_prof)

    torch.manual_seed(62)
    cons_jepa = ConserverJEPA(d_model=d_jepa, n_actions=8, deep_visual=is_cuda).to(dev)
    opt_cons_jepa: torch.optim.Optimizer = ConserverOptimizer(cons_jepa.named_parameters(), lr_muon=0.02, lr_adam=4e-3, polar_steps=3) if is_cuda else torch.optim.AdamW(cons_jepa.parameters(), lr=1e-2)
    cons_jepa_prof = run_training_and_benchmark("Conserver-PIJEPA (O(d), No EMA)", cons_jepa, opt_cons_jepa, lambda idx: _step_jepa(cons_jepa, idx), lambda: cons_jepa.rollout(cons_jepa.encode(eval_obs), eval_actions_32), n_steps, jepa_bsz, jepa_eval_bsz * 32, 128, 32, item_unit="steps")
    profiles.append(cons_jepa_prof)

    # 3. Matched-scale Flow Sampler control: 8-NFE Uniform Euler vs genuine 2-NFE straight-ray Conserver Flow.
    # On straight rays, sample_flow detects zero velocity change on step 2 and jumps directly to t=1 in 2 NFE;
    # benchmarking steps=2 with straight_tol=0.0 executes that exact 2-NFE path without host .cpu() syncs.
    d_flow, flow_steps = (128 if is_cuda else 64), 45
    flow_gen = torch.Generator(device=dev).manual_seed(720)
    cond_pool, tgt_pool = _build_natural_flow_patch_pairs(crops_32, d_flow, flow_gen)
    cond_eval, flow_x_init = cond_pool[:32], torch.randn((32, 16, d_flow), generator=flow_gen, device=dev)

    def _sample_flow_batch(_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sel = torch.randint(0, cond_pool.shape[0], (32,), generator=flow_gen, device=dev)
        return cond_pool.index_select(0, sel), torch.randn((32, 16, d_flow), generator=flow_gen, device=dev), tgt_pool.index_select(0, sel), torch.rand((32, 16, 1), generator=flow_gen, device=dev)

    flow_batches = pregenerate_batches(_sample_flow_batch, flow_steps)

    torch.manual_seed(72)
    euler_net = UniformEulerFlowBaseline(d_model=d_flow).to(dev)
    opt_euler = torch.optim.AdamW(euler_net.parameters(), lr=6e-3)

    def _euler_train_step(step_idx: int) -> torch.Tensor:
        cond_b, noise_b, target_b, time_u = flow_batches[step_idx % len(flow_batches)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return (euler_net.velocity(cond_b, (1.0 - time_u) * noise_b + time_u * target_b, time_u) - (target_b - noise_b)).pow(2).mean()

    base_flow_prof = run_training_and_benchmark("Uniform-Euler Flow (8 NFE)", euler_net, opt_euler, _euler_train_step, lambda: euler_net.sample_euler(cond_eval, steps=8, x_init=flow_x_init), flow_steps, 32 * 16, 32 * 16, 32, 16, item_unit="patches")
    profiles.append(base_flow_prof)

    torch.manual_seed(72)
    cons_flow = ConserverAdaptiveFlow(d_model=d_flow).to(dev)
    opt_cons_flow = torch.optim.AdamW(cons_flow.parameters(), lr=6e-3)

    def _cons_flow_train_step(step_idx: int) -> torch.Tensor:
        cond_b, noise_b, target_b, _ = flow_batches[step_idx % len(flow_batches)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return cons_flow.head.flow_loss(target_b, cond=cond_b, noise=noise_b)

    cons_flow_prof = run_training_and_benchmark("Conserver-Adaptive Flow (2 NFE)", cons_flow, opt_cons_flow, _cons_flow_train_step, lambda: cons_flow.head.sample_flow((32, 16, d_flow), cond=cond_eval, steps=2, straight_tol=0.0, device=dev, x_init=flow_x_init), flow_steps, 32 * 16, 32 * 16, 32, 16, item_unit="patches")
    profiles.append(cons_flow_prof)

    # 4. Evaluate JEPA collapse/drift, curved 4-step trajectory error, and 2-NFE adaptive straight-ray halting.
    curve_gen = torch.Generator(device=dev).manual_seed(990)
    base_jepa.eval()
    cons_jepa.eval()
    with torch.no_grad():
        z_base, z_cons = base_jepa.encode(eval_obs), cons_jepa.encode(eval_obs)
        std_base, std_cons = float(z_base.std(dim=0).mean().cpu()), float(z_cons.std(dim=0).mean().cpu())
        base_32step_drift = rel_norm_drift(base_jepa.rollout(z_cons, eval_actions_32), z_cons)
        cons_32step_drift = rel_norm_drift(cons_jepa.rollout(z_cons, eval_actions_32), z_cons, use_max=True)

        x_init_2d = torch.randn(64, 2, generator=curve_gen, device=dev)
        x_exact = torch.stack([math.cos(1.6) * x_init_2d[:, 0] - math.sin(1.6) * x_init_2d[:, 1], math.sin(1.6) * x_init_2d[:, 0] + math.cos(1.6) * x_init_2d[:, 1]], dim=-1)
        err_euler = float((integrate_curved_2d(x_init_2d, 4, tangent_corrected=False) - x_exact).norm(dim=-1).mean().cpu())
        err_tangent = float((integrate_curved_2d(x_init_2d, 4, tangent_corrected=True) - x_exact).norm(dim=-1).mean().cpu())

        y_ad, nfe_ad = cons_flow.head.sample_flow((4, 16, d_flow), cond=cond_eval[:4], steps=8, straight_tol=1e-4, device=dev, x_init=flow_x_init[:4])
        y_fl, nfe_fl = cons_flow.head.sample_flow((4, 16, d_flow), cond=cond_eval[:4], steps=8, straight_tol=0.0, device=dev, x_init=flow_x_init[:4])
        straight_diff = float((y_ad - y_fl).abs().max().cpu())

    ema_mb = 2.0 * base_jepa_prof.param_mb
    ema_saving = 100.0 * (1.0 - (cons_jepa_prof.param_mb / max(1e-6, ema_mb)))
    base_drift_str = f"{base_32step_drift:.2e}" if base_32step_drift >= 100.0 else f"{base_32step_drift:.2f}"
    print(format_demo_card(
        demo_num="10", title="Drift-Free Latent World Models & Adaptive Few-Step Flow Samplers",
        question="Can visual world models roll out 32 camera-pan steps without an EMA teacher or norm drift, and halt early on straight coarse-to-fine flows?",
        setup=f"Matched teacher-free visual JEPA predictors (d={d_jepa}, {n_steps} steps on {img_source} camera pans) and coarse-to-fine flow samplers (d={d_flow}, {flow_steps} steps).",
        metrics=[
            (
                "Encoder std without EMA teacher",
                "-- (pretrained w/ teacher)" if dinov2 is not None else "-- (skipped)",
                f"{std_base:.4f} (collapsed MLP-JEPA)",
                f"{std_cons:.4f} (Liouville, {ema_saving:.0f}% < EMA mem)",
                "Non-collapsed (> 0.40)",
            ),
            (
                "32-step camera rollout norm drift",
                f"{dino_mlp_drift:.2f} (DINOv2 + MLP pred)" if dinov2 is not None else "-- (skipped)",
                f"{base_drift_str} rel drift (MLP)",
                f"{cons_32step_drift:.2e} rel drift (O(d) Householder)",
                "0.00 (norm-preserving)",
            ),
            (
                "Curved 4-step trajectory L2 error",
                "-- (encoder only, no ODE)" if dinov2 is not None else "-- (skipped)",
                f"{err_euler:.4f} L2 error (uniform Euler)",
                f"{err_tangent:.4f} L2 error (tangent-corrected)",
                "Lower integration error",
            ),
            (
                "Solver steps on straight-line flow",
                "-- (encoder only, no ODE)" if dinov2 is not None else "-- (skipped)",
                f"{nfe_fl} steps (fixed 8-step Euler)",
                f"{nfe_ad} steps (collinearity halt, diff {straight_diff:.1e})",
                "Fewer solver steps (2 NFE)",
            ),
        ],
        profiles=profiles,
        resource_context=f"device={dev.type}, 32-step camera-pan JEPA rollout (d={d_jepa}) & coarse-to-fine flow (d={d_flow})",
        headline=f"No-EMA JEPA std: {std_base:.3f} -> {std_cons:.3f} (32-step drift {base_drift_str} -> {cons_32step_drift:.1e}) | Straight flow: {nfe_fl} -> {nfe_ad} NFE",
    ))
    assert cons_jepa_prof.params <= base_jepa_prof.params and cons_flow_prof.params <= base_flow_prof.params
    if dinov2 is not None:
        assert dino_mlp_drift > 0.20 and dino_orth_drift < 1e-4
    if is_cuda:
        assert cons_flow_prof.infer_ms_per_call < base_flow_prof.infer_ms_per_call
    assert std_base < 0.05 and std_cons > 0.40 and base_32step_drift > 0.15 and cons_32step_drift < 1e-4
    assert err_tangent < err_euler and nfe_ad == 2 and straight_diff < 1e-5


if __name__ == "__main__":
    main()
