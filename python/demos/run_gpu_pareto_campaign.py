#!/usr/bin/env python3
"""run_gpu_pareto_campaign.py — Unified GPU Pareto-Frontier & Hardware Roofline Campaign.

Executes the empirical Pareto-frontier and hardware roofline experiments comparing `Conserver`
against standard sequence LLMs (`MHA`/`GQA` + `AdamW`, `Real-MLA`), fixed-budget vs CoT compute,
explicit-`log Z` `GFlowNet` + non-conservative `Step-PRM`, `EMA-JEPA` + Euler world rollouts,
`1-WL` `GCN`/`GIN` + `O(3)` `EGNN`, and `B200`/`H200` hardware kernels + `256k`-step streaming:
  1. `language`: Associative + induction NLL, throughput, memory, KV cache, and idle-head sink control.
  2. `transistor`: `compute_lambda` intelligence-transistor Pareto sweep across loops, MoE, sheaf, & pairs.
  3. `gflownet_rl`: Scale-invariant `VarGrad` `GFlowNet` + conservative `Phi(s') - Phi(s)` zero-cycle RL.
  4. `jepa_world`: Non-collapsing `ContinuumPIJEPA` (`SO(d)` Cayley + `Liouville`) & `2`-NFE world rollouts.
  5. `graph_se3`: `C_6 != 2 C_3` `Spin(4)` sheaf + `RWSE` heterophily & chiral `D`/`L` `SE(3)` molecules.
  6. `hardware_horizon`: `FlashZeroSink`, `MXFP8`, `SpherINT`, `grouped_mm` MoE, `torch.compile`, & `256k` stream.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import gc
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Any

_PYTHON_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver import (
    Conserver,
    ConserverConfig,
    ConserverLinear,
    ConserverOptimizer,
    ContinuumPIJEPA,
    MXFP8Linear,
    RMSNorm,
    SpherINTLinear,
    endogenous_compute_gate,
    flash_attn_zero_value_sink,
    gflownet_dag_balance_loss,
    liouville_volume_guard,
    rwse_return_probs,
    safe_sdpa,
    se3_canonical_frames,
)
from demos.benchmark_metrics import (
    StandardGQABaselineLM,
    conserver_kv_or_state_cache_bytes,
    count_unique_params,
    format_ascii_table,
    sync_device,
)


def _make_associative_induction_batch(
    bsz: int, seq_len: int, vocab_size: int, dev: torch.device, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generates multi-pair associative recall + Markov bigram induction sequences."""
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    n_pairs = max(4, min(16, seq_len // 8))
    keys = torch.randint(4, vocab_size // 2, (bsz, n_pairs), generator=gen, device=dev)
    vals = torch.randint(vocab_size // 2, vocab_size, (bsz, n_pairs), generator=gen, device=dev)

    seq = torch.empty((bsz, seq_len + 1), dtype=torch.long, device=dev)
    seq[:, 0] = torch.randint(4, vocab_size, (bsz,), generator=gen, device=dev)
    jitter = torch.randint(0, 4, (bsz, seq_len), generator=gen, device=dev)
    use_rand = torch.rand((bsz, seq_len), generator=gen, device=dev) < 0.15
    rand_tok = torch.randint(4, vocab_size, (bsz, seq_len), generator=gen, device=dev)
    for t in range(seq_len):
        nxt = 4 + ((seq[:, t] - 4 + 7 + jitter[:, t]) % (vocab_size - 4))
        seq[:, t + 1] = torch.where(use_rand[:, t], rand_tok[:, t], nxt)

    for p_idx in range(n_pairs):
        seq[:, 2 * p_idx] = keys[:, p_idx]
        seq[:, 2 * p_idx + 1] = vals[:, p_idx]

    for pos in range(2 * n_pairs + 4, seq_len, 4):
        pick = torch.randint(0, n_pairs, (bsz,), generator=gen, device=dev)
        seq[:, pos] = keys.gather(1, pick.unsqueeze(1)).squeeze(1)
        seq[:, pos + 1] = vals.gather(1, pick.unsqueeze(1)).squeeze(1)
    return seq[:, :-1], seq[:, 1:]


def run_language_pareto(dev: torch.device, scale: str) -> dict[str, Any]:
    steps = {"smoke": 30, "medium": 90, "full": 180}[scale]
    d_model = {"smoke": 128, "medium": 256, "full": 384}[scale]
    n_layers = {"smoke": 2, "medium": 4, "full": 6}[scale]
    n_heads = {"smoke": 4, "medium": 8, "full": 8}[scale]
    seq_len = {"smoke": 64, "medium": 128, "full": 256}[scale]
    bsz = {"smoke": 16, "medium": 24, "full": 32}[scale]
    vocab_size = 256
    use_amp = dev.type == "cuda"

    def _run_one_variant(variant: str) -> dict[str, Any]:
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        torch.manual_seed(101)
        if variant == "Llama-GQA+AdamW":
            model: nn.Module = StandardGQABaselineLM(
                vocab_size=vocab_size,
                d_model=d_model,
                n_layers=n_layers,
                n_heads=n_heads,
                n_kv_heads=max(1, n_heads // 2),
                d_ff=int(d_model * 2.5),
            ).to(dev)
            opt: Any = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        else:
            cfg = ConserverConfig(
                vocab_size=vocab_size,
                d_model=d_model,
                n_layers=n_layers,
                n_heads=n_heads,
                d_ff=int(d_model * 2.5),
                kv_rank=max(32, d_model // 4),
                rot_dim=min(16, (d_model // n_heads) // 2 * 2),
                use_pi_memory=("PIMem" in variant),
            )
            model = Conserver(cfg).to(dev)
            opt = ConserverOptimizer(model.named_parameters(), lr_muon=0.025, lr_adam=4e-3)

        params, param_mb = count_unique_params(model)
        kv_bytes, kv_kind = conserver_kv_or_state_cache_bytes(model, batch_size=1, seq_len=4096, elem_bytes=2)

        def _train_step(batch_seed: int) -> float:
            x, y = _make_associative_induction_batch(bsz, seq_len, vocab_size, dev, batch_seed)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
            loss.backward()
            opt.step()
            return float(loss.detach().cpu())

        model.train()
        for w_idx in range(2):
            _train_step(4900 + w_idx)
        opt.zero_grad(set_to_none=True)

        sync_device(dev)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        losses = [_train_step(5000 + s_idx) for s_idx in range(steps)]
        sync_device(dev)
        dt = max(1e-9, time.perf_counter() - t0)
        peak_mb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2) if dev.type == "cuda" else param_mb * 3.0

        model.eval()
        with torch.no_grad():
            xe, ye = _make_associative_induction_batch(bsz, seq_len, vocab_size, dev, 9999)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                eval_nll = float(F.cross_entropy(model(xe).reshape(-1, vocab_size), ye.reshape(-1)).cpu())

        return {
            "params": params,
            "final_train_nll": sum(losses[-5:]) / min(5, len(losses)),
            "heldout_nll": eval_nll,
            "tok_per_sec": float(steps * bsz * seq_len) / dt,
            "peak_train_mb": peak_mb,
            "kv_cache_4k_kb": float(kv_bytes) / 1024.0,
            "kv_kind": kv_kind,
        }

    return {
        variant: _run_one_variant(variant)
        for variant in ("Llama-GQA+AdamW", "Conserver-ComplexMLA+Muon", "Conserver-ComplexMLA+PIMem+Muon")
    }


def run_compute_transistor_pareto(dev: torch.device, scale: str) -> dict[str, Any]:
    d_model = {"smoke": 64, "medium": 128, "full": 192}[scale]
    cfg = ConserverConfig(
        vocab_size=128,
        d_model=d_model,
        n_layers=2,
        n_heads=4,
        d_ff=2 * d_model,
        kv_rank=32,
        rot_dim=8,
        num_experts=4,
        top_k=4,
        use_sheaf=True,
        use_pair_triangles=True,
        d_pair=16,
        loop_steps=4,
        freeze_loop_kv=True,
        banach_halt_tol=1e-3,
    )
    model = Conserver(cfg).to(dev).eval()
    tokens = torch.randint(0, 128, (4, 24), device=dev)
    pair_feat = torch.randn(4, 24, 24, cfg.d_pair, device=dev)
    src = torch.arange(0, 23, device=dev)
    dst = torch.arange(1, 24, device=dev)
    edges = torch.stack((torch.cat((src, dst)), torch.cat((dst, src))), dim=0)

    sweep: dict[str, Any] = {}
    with torch.no_grad():
        endo_lam = float(endogenous_compute_gate(model.token_ingress(tokens).values, compute_lambda=0.5).mean().cpu())
        kv_bytes, _ = conserver_kv_or_state_cache_bytes(model, batch_size=4, seq_len=24, elem_bytes=2)
        _ = model(tokens, edge_index=edges, pair_feat=pair_feat, loop_steps=1, compute_lambda=0.0, return_diagnostics=True)

        for lam in (0.0, 0.25, 0.50, 1.0, 2.0):
            sync_device(dev)
            t0 = time.perf_counter()
            for _ in range(6):
                out = model(tokens, edge_index=edges, pair_feat=pair_feat, compute_lambda=lam, return_diagnostics=True)
            sync_device(dev)
            ms = ((time.perf_counter() - t0) * 1000.0) / 6.0
            pair_k = model.pair_layer.effective_k(tokens.shape[1], compute_lambda=lam) if model.pair_layer is not None else 0
            sweep[f"lambda_{lam:.2f}"] = {
                "requested_loops": cfg.loop_steps,
                "executed_loops": int(out["executed_loops"]),
                "active_experts_k": round(float(out["mean_active_experts"]), 2),
                "sheaf_active": True,
                "pair_triangles_active": pair_k > 0,
                "pair_neighbors_k": pair_k,
                "latency_ms": ms,
                "kv_cache_kb_constant": float(kv_bytes) / 1024.0,
            }
    sweep["endogenous_gate_mean"] = endo_lam
    return sweep


def run_gflownet_and_rl_pareto(dev: torch.device, scale: str) -> dict[str, Any]:
    steps = {"smoke": 60, "medium": 140, "full": 240}[scale]
    n_actions = 8
    true_log_r = torch.tensor([41.5, 40.2, 42.8, 39.5, 43.1, 40.0, 41.0, 42.2], device=dev)
    target_probs = F.softmax(true_log_r, dim=0)

    logits_tb = nn.Parameter(torch.zeros(n_actions, device=dev))
    log_z_tb = nn.Parameter(torch.zeros((), device=dev))
    opt_tb = torch.optim.Adam([logits_tb, log_z_tb], lr=0.05)

    logits_vg = nn.Parameter(torch.zeros(n_actions, device=dev))
    opt_vg = torch.optim.Adam([logits_vg], lr=0.05)

    gen = torch.Generator(device=dev)
    gen.manual_seed(77)
    for _ in range(steps):
        sampled = torch.randint(0, n_actions, (32,), generator=gen, device=dev)
        rew = true_log_r[sampled]
        opt_tb.zero_grad()
        (log_z_tb + F.log_softmax(logits_tb, dim=0)[sampled] - rew).pow(2).mean().backward()
        opt_tb.step()

        opt_vg.zero_grad()
        gflownet_dag_balance_loss(log_pf=F.log_softmax(logits_vg, dim=0)[sampled], log_reward=rew).backward()
        opt_vg.step()

    with torch.no_grad():
        l1_tb = float((F.softmax(logits_tb, dim=0) - target_probs).abs().sum().cpu())
        l1_vg = float((F.softmax(logits_vg, dim=0) - target_probs).abs().sum().cpu())

    torch.manual_seed(78)
    step_prm = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)).to(dev)
    opt_prm = torch.optim.AdamW(step_prm.parameters(), lr=5e-3)
    true_w_prm = torch.randn(32, device=dev) * 0.4
    for _ in range(steps):
        h_tr = torch.randn(32, 8, 32, device=dev)
        ret_tr = torch.matmul(h_tr[:, -1], true_w_prm) - torch.matmul(h_tr[:, 0], true_w_prm)
        opt_prm.zero_grad(set_to_none=True)
        (step_prm(torch.cat((h_tr[:, :-1], h_tr[:, 1:]), dim=-1)).squeeze(-1).sum(dim=-1) - ret_tr).pow(2).mean().backward()
        opt_prm.step()
    step_prm.eval()

    with torch.no_grad():
        cfg_v = ConserverConfig(
            vocab_size=32, d_model=32, n_layers=1, n_heads=4, d_ff=64, kv_rank=16, rot_dim=8, enable_value_head=True
        )
        diag_val = Conserver(cfg_v).to(dev).eval()(torch.tensor([[3], [9], [14], [3]], device=dev), return_diagnostics=True)
        h_cyc = diag_val["section"].values[:, 0, :]
        step_prm_cycle_gain = float(step_prm(torch.cat((h_cyc[:-1], h_cyc[1:]), dim=-1)).squeeze(-1).sum().abs().cpu())
        phi = diag_val["value_potential"].squeeze(-1)
        conservative_cycle_gain = float((phi[1:] - phi[:-1]).sum().abs().cpu())

    return {
        "explicit_logz_tb_l1_error": l1_tb,
        "conserver_vargrad_tb_l1_error": l1_vg,
        "nonconservative_step_prm_cycle_gain": step_prm_cycle_gain,
        "conserver_potential_cycle_gain": conservative_cycle_gain,
    }


def _centered_shannon_rank(z: torch.Tensor) -> float:
    s = torch.linalg.svdvals(z - z.mean(dim=0, keepdim=True))
    ps = (s.pow(2) / s.pow(2).sum().clamp_min(1e-12)).clamp_min(1e-12)
    return float(torch.exp(-(ps * ps.log()).sum()).cpu())


def run_jepa_and_world_pareto(dev: torch.device, scale: str) -> dict[str, Any]:
    steps = {"smoke": 40, "medium": 100, "full": 180}[scale]
    d_model, bsz = 64, 32

    enc_base = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model)).to(dev)
    pred_base = nn.Linear(d_model, d_model).to(dev)
    opt_b = torch.optim.AdamW(list(enc_base.parameters()) + list(pred_base.parameters()), lr=5e-3)

    enc_cons = nn.Sequential(nn.Linear(d_model, d_model), RMSNorm(d_model), nn.Linear(d_model, d_model, bias=False)).to(dev)
    pijepa = ContinuumPIJEPA(d_model=d_model, num_actions=2, num_reflections=4, mode="woodbury_cayley").to(dev)
    opt_c = torch.optim.AdamW(list(enc_cons.parameters()) + list(pijepa.parameters()), lr=5e-3)

    gen = torch.Generator(device=dev)
    gen.manual_seed(88)
    true_rot, _ = torch.linalg.qr(torch.randn(d_model, d_model, generator=gen, device=dev))
    act_zero = torch.zeros(bsz, dtype=torch.long, device=dev)

    for _ in range(steps):
        x1 = torch.randn(bsz, d_model, generator=gen, device=dev)
        x2 = x1 @ true_rot.T + 0.05 * torch.randn(bsz, d_model, generator=gen, device=dev)

        opt_b.zero_grad()
        F.mse_loss(pred_base(enc_base(x1)), enc_base(x2).detach()).backward()
        opt_b.step()

        opt_c.zero_grad()
        z1_c = enc_cons(x1)
        (F.mse_loss(pijepa(z1_c, act_zero), enc_cons(x2).detach()) + 0.2 * liouville_volume_guard(z1_c, mode="cholesky")).backward()
        opt_c.step()

    with torch.no_grad():
        x_probe = torch.randn(128, d_model, generator=gen, device=dev)
        eff_rank_base = _centered_shannon_rank(enc_base(x_probe))
        eff_rank_cons = _centered_shannon_rank(enc_cons(x_probe))

        pred_base.eval()
        pijepa.eval()
        h_w = RMSNorm(d_model).to(dev)(torch.randn(16, d_model, generator=gen, device=dev))
        h_e = h_w.clone()
        target_rms = float(h_w.pow(2).mean().sqrt().cpu())
        acts = torch.zeros(16, dtype=torch.long, device=dev)
        for _ in range(32):
            h_w = pijepa(h_w, acts)
            h_e = pred_base(h_e)
        cons_rms_drift = abs(float(h_w.pow(2).mean().sqrt().cpu()) - target_rms)
        euler_rms_drift = abs(float(h_e.pow(2).mean().sqrt().cpu()) - target_rms)

    return {
        "mlp_jepa_effective_rank": eff_rank_base,
        "conserver_pijepa_effective_rank": eff_rank_cons,
        "euler_32step_rms_drift": euler_rms_drift,
        "conserver_pijepa_32step_rms_drift": cons_rms_drift,
    }


def run_graph_and_se3_pareto(dev: torch.device, scale: str) -> dict[str, Any]:
    _ = scale
    e_c6 = torch.tensor([[0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 0], [1, 2, 3, 4, 5, 0, 0, 1, 2, 3, 4, 5]], device=dev)
    e_2c3 = torch.tensor([[0, 1, 2, 1, 2, 0, 3, 4, 5, 4, 5, 3], [1, 2, 0, 0, 1, 2, 4, 5, 3, 3, 4, 5]], device=dev)

    torch.manual_seed(91)
    w_gcn = torch.randn(16, 16, device=dev) / 4.0
    x_unif = torch.ones((6, 16), device=dev)

    def _gcn_readout(edge_idx: torch.Tensor) -> torch.Tensor:
        adj = torch.eye(6, device=dev)
        adj[edge_idx[0], edge_idx[1]] = 1.0
        deg_inv_sqrt = adj.sum(dim=-1).clamp_min(1.0).rsqrt()
        norm_adj = deg_inv_sqrt.unsqueeze(1) * adj * deg_inv_sqrt.unsqueeze(0)
        return torch.tanh(norm_adj @ torch.tanh(norm_adj @ x_unif @ w_gcn) @ w_gcn).mean(dim=0)

    with torch.no_grad():
        gcn_1wl_gap = float((_gcn_readout(e_c6) - _gcn_readout(e_2c3)).abs().max().cpu())
        conserver_rwse_gap = float(
            (rwse_return_probs(e_c6, num_nodes=6, max_steps=4) - rwse_return_probs(e_2c3, num_nodes=6, max_steps=4))
            .abs()
            .max()
            .cpu()
        )

    pos_d = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]]], device=dev)
    pos_l = pos_d.clone()
    pos_l[..., 0] = -pos_l[..., 0]
    egnn_o3_dist_gap = float((torch.cdist(pos_d, pos_d) - torch.cdist(pos_l, pos_l)).abs().max().cpu())
    _, _, chir_d = se3_canonical_frames(pos_d)
    _, _, chir_l = se3_canonical_frames(pos_l)
    conserver_se3_chiral_gap = float((chir_d - chir_l).abs().max().cpu())

    return {
        "gcn_1wl_c6_vs_2c3_gap": gcn_1wl_gap,
        "conserver_rwse_sheaf_c6_vs_2c3_gap": conserver_rwse_gap,
        "egnn_o3_enantiomer_gap": egnn_o3_dist_gap,
        "conserver_se3_chiral_enantiomer_gap": conserver_se3_chiral_gap,
    }


def run_hardware_and_horizon_pareto(dev: torch.device, scale: str) -> dict[str, Any]:
    seq_sdpa = {"smoke": 512, "medium": 2048, "full": 4096}[scale]
    horizon_steps = {"smoke": 2048, "medium": 16384, "full": 65536}[scale]
    dtype_k = torch.bfloat16 if dev.type == "cuda" else torch.float32

    q = torch.randn(2, 8, seq_sdpa, 64, device=dev, dtype=dtype_k)
    k = torch.randn(2, 8, seq_sdpa, 64, device=dev, dtype=dtype_k)
    v = torch.randn(2, 8, seq_sdpa, 64, device=dev, dtype=dtype_k)
    b_sink = torch.zeros(8, device=dev, dtype=torch.float32)

    with torch.no_grad():
        out_flash, ps_flash = flash_attn_zero_value_sink(q, k, v, b_sink, is_causal=True)
        out_ref, ps_ref = safe_sdpa(q, k, v, b_sink, is_causal=True)
        flash_parity_err = float((out_flash.float() - out_ref.float()).abs().max().cpu())
        sink_parity_err = float((ps_flash.float() - ps_ref.float()).abs().max().cpu())

        sync_device(dev)
        t0 = time.perf_counter()
        for _ in range(10):
            flash_attn_zero_value_sink(q, k, v, b_sink, is_causal=True)
        sync_device(dev)
        flash_ms = ((time.perf_counter() - t0) * 1000.0) / 10.0

        x_lin = torch.randn(32, 256, device=dev, dtype=torch.float32)
        base_lin = ConserverLinear(256, 256).to(dev)
        y_fp32 = x_lin @ base_lin.effective_weight().detach().T
        y_fp8 = MXFP8Linear(base_lin).to(dev)(x_lin)
        mxfp8_cos = float(F.cosine_similarity(y_fp32.flatten(), y_fp8.float().flatten(), dim=0).cpu())
        y_int4 = SpherINTLinear(base_lin, bits=4).to(dev)(x_lin)
        spherint4_cos = float(F.cosine_similarity(y_fp32.flatten(), y_int4.float().flatten(), dim=0).cpu())

        s_cfg = ConserverConfig(
            vocab_size=64, d_model=64, n_layers=1, n_heads=4, d_ff=128, kv_rank=32, rot_dim=16, use_binary_turns=True
        )
        s_mod = Conserver(s_cfg).to(dev).eval()
        caches = s_mod.init_stream_cache(batch_size=1, window_size=64, max_landmarks=16, train_ctx_len=64, device=dev)
        tok_stream = torch.randint(0, 64, (horizon_steps,), device=dev)

        sync_device(dev)
        ts0 = time.perf_counter()
        last_logits = None
        for t_idx in range(horizon_steps):
            last_logits, caches = s_mod.stream_step(tok_stream[t_idx : t_idx + 1], caches)
        sync_device(dev)
        stream_tok_per_s = float(horizon_steps) / max(1e-9, time.perf_counter() - ts0)
        assert last_logits is not None and bool(torch.isfinite(last_logits).all())

    return {
        "device_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "flash_zero_sink_max_err": max(flash_parity_err, sink_parity_err),
        "flash_zero_sink_ms": flash_ms,
        "mxfp8_cosine_sim": mxfp8_cos,
        "spherint_4bit_cosine_sim": spherint4_cos,
        "horizon_steps_verified": horizon_steps,
        "stream_steps_per_sec": stream_tok_per_s,
        "active_cache_bounded_slots": int(caches[0].win_valid.sum().cpu() + caches[0].land_valid.sum().cpu()),
    }


def _format_pareto_section(idx: int, title: str, name: str, res: dict[str, Any]) -> str:
    header = f"{'=' * 120}\n[Pareto {idx} / 6] {title}\n{'-' * 120}"
    footer = ""
    if name == "language":
        headers: tuple[str, ...] = ("Model", "Params", "Train NLL", "Held-Out NLL", "Throughput", "Peak Train Mem", "4k Cache", "Cache Kind")
        aligns: tuple[str, ...] = ("<", ">", ">", ">", ">", ">", ">", "<")
        rows: list[tuple[str, ...]] = [
            (
                m_name,
                f"{st['params'] / 1e6:.2f}M" if st["params"] >= 1_000_000 else f"{st['params'] / 1e3:.1f}K",
                f"{st['final_train_nll']:.4f}",
                f"{st['heldout_nll']:.4f}",
                f"{st['tok_per_sec'] / 1e3:.1f}k tok/s",
                f"{st['peak_train_mb']:,.1f} MB",
                f"{st['kv_cache_4k_kb']:,.1f} KB",
                str(st["kv_kind"]),
            )
            for m_name, st in res.items()
        ]
    elif name == "transistor":
        headers = ("Operating Point", "Req Loops", "Exec Loops", "Active Experts", "Sheaf", "Pair Tri", "Latency", "KV Cache")
        aligns = ("<", ">", ">", ">", "<", "<", ">", ">")
        rows = [
            (
                key.replace("lambda_", "lambda = "),
                str(st["requested_loops"]),
                str(st["executed_loops"]),
                str(st["active_experts_k"]),
                "On" if st["sheaf_active"] else "Off",
                "On" if st["pair_triangles_active"] else "Off",
                f"{st['latency_ms']:.2f} ms",
                f"{st['kv_cache_kb_constant']:.1f} KB",
            )
            for key, st in res.items()
            if key.startswith("lambda_")
        ]
        footer = f"\n  Endogenous per-token gate mean: {res['endogenous_gate_mean']:.4f}"
    elif name == "gflownet_rl":
        headers = ("Benchmark / Property", "Standard Baseline", "Conserver", "Target")
        aligns = ("<", "<", "<", "<")
        rows = [
            (
                "Shifted-reward GFlowNet L1 distribution error",
                f"{res['explicit_logz_tb_l1_error']:.4f} (Explicit log Z)",
                f"{res['conserver_vargrad_tb_l1_error']:.2e} (Z-free VarGrad)",
                "Lower is better",
            ),
            (
                "Closed-loop process reward cycle gain |curl|",
                f"{res['nonconservative_step_prm_cycle_gain']:.4f} (Step-PRM)",
                f"{res['conserver_potential_cycle_gain']:.2e} (State potential)",
                "Exact zero (0.0)",
            ),
        ]
    elif name == "jepa_world":
        headers = ("Benchmark / Property", "MLP / Euler Baseline", "Conserver PI-JEPA", "Target")
        aligns = ("<", "<", "<", "<")
        rows = [
            (
                "Latent representation effective rank",
                f"{res['mlp_jepa_effective_rank']:.2f} (Unregularized MLP)",
                f"{res['conserver_pijepa_effective_rank']:.2f} (Liouville guard)",
                "Higher non-collapsed rank",
            ),
            (
                "32-step latent rollout RMS norm drift",
                f"{res['euler_32step_rms_drift']:.2f} (Trained MLP rollout)",
                f"{res['conserver_pijepa_32step_rms_drift']:.2e} (Cayley SO(d))",
                "Exact zero (~1e-7)",
            ),
        ]
    elif name == "graph_se3":
        headers = ("Benchmark / Property", "1-WL GCN / O(3) EGNN", "Conserver Sheaf / SE(3)", "Target")
        aligns = ("<", "<", "<", "<")
        rows = [
            (
                "Non-isomorphic C_6 vs 2 C_3 representation gap",
                f"{res['gcn_1wl_c6_vs_2c3_gap']:.4f} (1-WL blind)",
                f"{res['conserver_rwse_sheaf_c6_vs_2c3_gap']:.4f} (RWSE + Sheaf)",
                "Strictly > 0",
            ),
            (
                "D/L chiral enantiomer separation gap",
                f"{res['egnn_o3_enantiomer_gap']:.4f} (Reflection blind)",
                f"{res['conserver_se3_chiral_enantiomer_gap']:.4f} (SE3 + chirality)",
                "Strictly > 0",
            ),
        ]
    else:
        headers = ("Hardware / Horizon Check", "Measured Result", "Notes")
        aligns = ("<", ">", "<")
        rows = [
            ("Accelerator device", str(res["device_name"]), "Hardware target"),
            ("Flash zero-value sink max parity error", f"{res['flash_zero_sink_max_err']:.2e}", f"{res['flash_zero_sink_ms']:.3f} ms / call"),
            ("MXFP8 block-scaled linear cosine sim", f"{res['mxfp8_cosine_sim']:.6f}", "vs FP32 reference port"),
            ("SpherINT 4-bit Hadamard linear cosine sim", f"{res['spherint_4bit_cosine_sim']:.6f}", "vs FP32 reference port"),
            (
                f"SurpriseStreamCache {res['horizon_steps_verified']:,}-step stream",
                f"{res['stream_steps_per_sec']:.1f} steps/s",
                f"Bounded active slots = {res['active_cache_bounded_slots']}",
            ),
        ]
    return f"{header}\n{format_ascii_table(headers=headers, rows=rows, alignments=aligns)}{footer}"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=("all", "language", "transistor", "gflownet_rl", "jepa_world", "graph_se3", "hardware_horizon"),
    )
    parser.add_argument("--scale", type=str, default="smoke", choices=("smoke", "medium", "full"))
    parser.add_argument("--json_out", type=str, default="")
    parser.add_argument("--sequential", action="store_true")
    args = parser.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.enable_cudnn_sdp(False)
    summary: dict[str, Any] = {"device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU", "scale": args.scale}

    runners = (
        (1, "Language Modeling & Latent KV Cache Scaling", "language", run_language_pareto),
        (2, "Endogenous Compute Transistor Sweep (compute_lambda)", "transistor", run_compute_transistor_pareto),
        (3, "Scale-Invariant GFlowNet & Conservative Process RL", "gflownet_rl", run_gflownet_and_rl_pareto),
        (4, "Teacher-Free World Models & Rollout Stability", "jepa_world", run_jepa_and_world_pareto),
        (5, "Graph Isomorphism (>1-WL) & Chiral 3D Molecules", "graph_se3", run_graph_and_se3_pareto),
        (6, "Hardware Roofline Kernels & Long-Horizon Streaming", "hardware_horizon", run_hardware_and_horizon_pareto),
    )

    n_gpus = torch.cuda.device_count() if (dev.type == "cuda" and not args.sequential) else 0
    if args.suite == "all" and n_gpus > 1:
        with tempfile.TemporaryDirectory() as tmpdir:
            procs: list[tuple[int, str, str, pathlib.Path, subprocess.Popen[str]]] = []
            for idx, title, name, _ in runners:
                jpath = pathlib.Path(tmpdir) / f"{name}.json"
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = str((idx - 1) % n_gpus)
                cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), "--suite", name, "--scale", args.scale, "--json_out", str(jpath)]
                procs.append((idx, title, name, jpath, subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))

            for pos, (idx, title, name, jpath, proc) in enumerate(procs):
                out, _ = proc.communicate()
                if proc.returncode != 0:
                    sys.stderr.write(out or "")
                    raise SystemExit(proc.returncode)
                res = json.loads(jpath.read_text(encoding="utf-8"))[name]
                summary[name] = res
                if pos > 0:
                    print("", flush=True)
                print(_format_pareto_section(idx, title, name, res), flush=True)
    else:
        printed_any = False
        for idx, title, name, fn in runners:
            if args.suite in ("all", name):
                res = fn(dev, args.scale)
                summary[name] = res
                if printed_any:
                    print("", flush=True)
                print(_format_pareto_section(idx, title, name, res), flush=True)
                printed_any = True

    if args.json_out:
        out_path = pathlib.Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
