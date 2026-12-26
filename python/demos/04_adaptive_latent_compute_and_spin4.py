#!/usr/bin/env python3
"""04_adaptive_latent_compute_and_spin4.py — Weight-Shared Looped Recurrence, Spin(4) Scan & Banach Halting.

Evaluates 3D rigid-body attitude tracking across the 60 rotational orientations of the chiral icosahedral
group `I^+` (`SO(3)` subgroup isomorphic to `A_5`, `|I^+| = 60`, modeling a rigid `C_60` fullerene cage or
spacecraft frame driven by non-commuting 120-degree face-axis, 72-degree vertex-axis, 180-degree edge-axis,
and coasting attitude commands) across three weight-shared looped Transformer paradigms:
  1. Open-Source HF Reference: `albert/albert-base-v2` (`11.68M` params, `1` weight-shared layer group
     looped `12/12` fixed passes on every input with a `12`-pass K+V cache and closed-form ridge probe).
  2. Matched-Scale Looped Baseline: `LoopedLlamaRoPEBaseline` (`1` weight-shared `RoPE` + `SwiGLU` layer
     looped `4/4` fixed passes, commutative planar `RoPE`, and `4`-pass K+V recomputation).
  3. `Looped Conserver`: Weight-shared quaternion recurrent core (`1` layer looped up to `4` passes with
     `Spin(4)` parallel associative quaternion scan, frozen pass-0 `Complex-MLA` KV cache, and certified
     Banach contraction early halting on settled coasting trajectories).
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import permutations

import torch
import torch.nn.functional as F

from conserver import Conserver, ConserverConfig, ConserverOptimizer
from demos.baselines import LoopedLlamaRoPEBaseline
from demos.benchmark_metrics import (
    ModelResourceProfile,
    format_demo_card,
    hf_or_skip,
    load_hf_backbone,
    parse_demo_args,
    pregenerate_batches,
    profile_pretrained_inference,
    run_training_and_benchmark,
)


# 60-State SO(3) Icosahedral Rotation Group (I^+ ~= A_5)
# -----------------------------------------------------------------------------


def build_icosahedral_attitude_table() -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    """Builds the 60-state `SO(3)` icosahedral Cayley table and 4 physical command generators."""
    even_perms = [
        perm for perm in permutations(range(5))
        if sum(1 for i in range(5) for j in range(i + 1, 5) if perm[i] > perm[j]) % 2 == 0
    ]
    perm_to_id = {perm: idx for idx, perm in enumerate(even_perms)}
    cayley_table = torch.zeros((60, 60), dtype=torch.long)
    for row_idx, left_p in enumerate(even_perms):
        for col_idx, right_p in enumerate(even_perms):
            cayley_table[row_idx, col_idx] = perm_to_id[tuple(left_p[right_p[k]] for k in range(5))]
    generators = (
        perm_to_id[(0, 1, 2, 3, 4)], perm_to_id[(1, 2, 0, 3, 4)],
        perm_to_id[(1, 2, 3, 4, 0)], perm_to_id[(1, 0, 3, 2, 4)],
    )
    return cayley_table, generators


def _rollout_attitudes(cayley_table: torch.Tensor, commands: torch.Tensor) -> torch.Tensor:
    batch_size, seq_len = commands.shape
    attitudes = torch.zeros((batch_size, seq_len), device=commands.device, dtype=torch.long)
    cur_state = torch.zeros((batch_size,), device=commands.device, dtype=torch.long)
    for step_t in range(seq_len):
        cur_state = cayley_table[cur_state, commands[:, step_t]]
        attitudes[:, step_t] = cur_state
    return attitudes


def sample_attitude_trajectories(
    cayley_table: torch.Tensor, generator_ids: torch.Tensor, batch_size: int, seq_len: int,
    dev: torch.device, gen: torch.Generator | None = None, coast_frac: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Samples non-commuting 3D attitude commands and exact cumulative `SO(3)` orientations."""
    commands = generator_ids[torch.randint(0, int(generator_ids.numel()), (batch_size, seq_len), generator=gen, device=dev)]
    if coast_frac > 0.0 and seq_len > 1:
        is_coast = torch.rand((batch_size, 1), generator=gen, device=dev) < coast_frac
        commands = torch.cat((commands[:, :1], torch.where(is_coast, generator_ids[0].expand(batch_size, seq_len - 1), commands[:, 1:])), dim=1)
    return commands, _rollout_attitudes(cayley_table, commands)


def build_coasting_attitude_batch(
    cayley_table: torch.Tensor, generator_ids: torch.Tensor, batch_size: int, seq_len: int, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Builds settled coasting trajectories (one initial turn followed by `0`-deg coast holds)."""
    commands = generator_ids[0].expand(batch_size, seq_len).clone()
    commands[:, 0] = generator_ids[torch.arange(batch_size, device=dev) % int(generator_ids.numel())]
    return commands, _rollout_attitudes(cayley_table, commands)


def _fmt_param_tag(params: int) -> str:
    return f"{params / 1e6:.2f}M" if params >= 1_000_000 else f"{params / 1e3:.1f}K"


# Paradigm-Matched Looped Training, Ridge Probe & Banach Halting Verification
# -----------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    is_cuda = torch.cuda.is_available()
    args, n_steps, dev, use_amp = parse_demo_args(
        argv, default_steps=(400 if is_cuda else 340), min_steps=240, extra_int_args=(("--seq_len", 6),)
    )
    cayley_table, generators = build_icosahedral_attitude_table()
    cayley_table, generator_ids = cayley_table.to(dev), torch.tensor(generators, device=dev, dtype=torch.long)

    eval_gen, train_gen = torch.Generator(device=dev).manual_seed(42), torch.Generator(device=dev).manual_seed(104)
    eval_cmds, eval_attitudes = sample_attitude_trajectories(cayley_table, generator_ids, 512, args.seq_len, dev, eval_gen)
    coast_cmds, coast_attitudes = build_coasting_attitude_batch(cayley_table, generator_ids, 16, args.seq_len, dev)
    train_batches = pregenerate_batches(
        lambda _: sample_attitude_trajectories(cayley_table, generator_ids, 128, args.seq_len, dev, train_gen, coast_frac=0.15), n_steps
    )

    if dev.type == "cuda":
        d_llama, n_heads_llama, d_ff_llama, lr_llama = 960, 12, 2624, 1.5e-3
        d_cons, n_heads_cons, d_ff_cons, kv_rank_cons, rot_cons, coast_tol = 2016, 84, 4992, 256, 8, 0.65
    else:
        d_llama, n_heads_llama, d_ff_llama, lr_llama = 128, 4, 256, 3e-3
        d_cons, n_heads_cons, d_ff_cons, kv_rank_cons, rot_cons, coast_tol = 256, 16, 448, 64, 8, 0.90
    lr_muon, lr_adam = 0.04, 2.2e-2

    profiles: list[ModelResourceProfile] = []
    hf_prof: ModelResourceProfile | None = None
    hf_active_passes, hf_coast_passes, acc_hf = 0, 0, 0.0
    hf_model, _ = load_hf_backbone("albert/albert-base-v2", dev, skip=args.skip_pretrained, masked_lm=False)
    if hf_model is not None:
        hf_prof = profile_pretrained_inference(
            "albert/albert-base-v2 (HF)", hf_model, lambda: hf_model(eval_cmds[:128]),
            128 * args.seq_len, 64, 512, item_unit="tok", use_cuda_graph=False,
        )
        profiles.append(hf_prof)
        with torch.no_grad():
            hf_active_passes = len(hf_model(eval_cmds[:8], output_hidden_states=True).hidden_states) - 1
            hf_coast_passes = len(hf_model(coast_cmds[:8], output_hidden_states=True).hidden_states) - 1
            tr_cmds, tr_atts = train_batches[0]
            h_tr = hf_model(tr_cmds).last_hidden_state[:, -1].float()
            x_tr = torch.cat((h_tr, torch.ones((h_tr.size(0), 1), device=dev)), dim=-1)
            w_ridge = torch.linalg.solve(x_tr.T @ x_tr + torch.eye(x_tr.size(1), device=dev), x_tr.T @ F.one_hot(tr_atts[:, -1], 60).float())
            h_ev = hf_model(eval_cmds).last_hidden_state[:, -1].float()
            x_ev = torch.cat((h_ev, torch.ones((h_ev.size(0), 1), device=dev)), dim=-1)
            acc_hf = float(((x_ev @ w_ridge).argmax(dim=-1) == eval_attitudes[:, -1]).float().mean().cpu())
        hf_model.cpu()

    # Weight-shared 4-pass RoPE baseline: commutative planar rotations without Spin(4) scan or KV freeze.
    torch.manual_seed(7)
    base_model = LoopedLlamaRoPEBaseline(60, d_llama, n_heads_llama, d_ff_llama, loop_steps=4).to(dev)
    opt_base = torch.optim.AdamW(base_model.parameters(), lr=lr_llama, weight_decay=0.01)

    def _base_train(step_idx: int) -> torch.Tensor:
        batch_cmds, batch_targets = train_batches[step_idx % len(train_batches)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return F.cross_entropy(base_model(batch_cmds).reshape(-1, 60), batch_targets.reshape(-1))

    base_prof = run_training_and_benchmark(
        "Looped Llama-RoPE (1L x 4 Fixed)", base_model, opt_base, _base_train,
        lambda: base_model(eval_cmds[:128]), n_steps, 128 * args.seq_len, 128 * args.seq_len, 64, 512, item_unit="tok", use_cuda_graph=False,
    )
    profiles.append(base_prof)

    # Weight-shared quaternion Spin(4) core freezes pass-0 Complex-MLA KV and halts early via Banach bound.
    torch.manual_seed(7)
    cons_cfg = ConserverConfig(
        vocab_size=60, d_model=d_cons, n_heads=n_heads_cons, n_layers=1, d_ff=d_ff_cons, kv_rank=kv_rank_cons,
        rot_dim=rot_cons, use_spin4_scan=True, loop_steps=4, jfb_steps=4, freeze_loop_kv=True,
        spherical_anchor_alpha=0.10, algebra="quaternion",
    )
    conserver_model = Conserver(cons_cfg).to(dev)
    opt_cons = ConserverOptimizer(conserver_model.named_parameters(), lr_muon=lr_muon, lr_adam=lr_adam, weight_decay=0.0, polar_steps=3)

    def _cons_train(step_idx: int) -> torch.Tensor:
        batch_cmds, batch_targets = train_batches[step_idx % len(train_batches)]
        calibrate_halt = step_idx % 8 == 7
        active_loops = None if calibrate_halt else (4, 3, 4, 2)[step_idx % 4]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = conserver_model(batch_cmds, loop_steps=active_loops, halt_tol=(coast_tol if calibrate_halt else 0.0)).float()
            return F.cross_entropy(logits.reshape(-1, 60), batch_targets.reshape(-1))

    cons_prof = run_training_and_benchmark(
        "Looped Conserver (1L x 4 Spin4)", conserver_model, opt_cons, _cons_train,
        lambda: conserver_model(eval_cmds[:128]), n_steps, 128 * args.seq_len, 128 * args.seq_len, 64, 512, item_unit="tok", use_cuda_graph=False,
    )
    profiles.append(cons_prof)

    with torch.no_grad():
        acc_base = float((base_model(eval_cmds)[:, -1].argmax(dim=-1) == eval_attitudes[:, -1]).float().mean().cpu())
        acc_cons = float((conserver_model(eval_cmds)[:, -1, :60].argmax(dim=-1) == eval_attitudes[:, -1]).float().mean().cpu())
        strict_out = conserver_model(coast_cmds, halt_tol=0.0, return_diagnostics=True)
        coast_out = conserver_model(coast_cmds, halt_tol=coast_tol, return_diagnostics=True)
        assert isinstance(strict_out, dict) and isinstance(coast_out, dict)
        loops_strict, loops_settled = int(strict_out["executed_loops"]), int(coast_out["executed_loops"])
        strict_logits, coast_logits = strict_out["logits"], coast_out["logits"]
        assert isinstance(strict_logits, torch.Tensor) and isinstance(coast_logits, torch.Tensor)
        acc_coast_full = float((strict_logits[:, -1, :60].argmax(dim=-1) == coast_attitudes[:, -1]).float().mean().cpu())
        acc_coast = float((coast_logits[:, -1, :60].argmax(dim=-1) == coast_attitudes[:, -1]).float().mean().cpu())

    kv_ratio = base_prof.kv_state_cache_kb / max(1e-6, cons_prof.kv_state_cache_kb)
    print(
        format_demo_card(
            demo_num="04",
            title="Weight-Shared Looped Recurrence, Spin(4) Scan & Banach Halting",
            question=(
                "Can a weight-shared quaternion Spin(4) looped core outperform matched 4-pass RoPE and 12-pass ALBERT "
                "on non-commuting 60-state SO(3) attitudes while halting early with a frozen pass-0 KV cache?"
            ),
            setup=(
                f"Weight-shared 1Lx4 models (Looped Llama-RoPE d={d_llama} vs Looped Conserver quaternion d={d_cons}) "
                f"trained {n_steps} steps on {args.seq_len}-step SO(3) icosahedral maneuvers alongside ALBERT-base-v2."
            ),
            hf_label=f"ALBERT 1Lx12 [{_fmt_param_tag(hf_prof.params)}]" if hf_prof is not None else "",
            baseline_label=f"Llama-RoPE 1Lx4 [{_fmt_param_tag(base_prof.params)}]",
            conserver_label=f"Conserver 1Lx4 [{_fmt_param_tag(cons_prof.params)}]",
            metrics=[
                ("60-state SO(3) attitude acc", hf_or_skip(hf_prof, f"{acc_hf * 100:.1f}% (12-pass ridge)"), f"{acc_base * 100:.1f}% (4-pass RoPE)", f"{acc_cons * 100:.1f}% (4-pass Spin4)", ">= 85% & > RoPE"),
                ("Coasting recurrent passes", hf_or_skip(hf_prof, f"{hf_coast_passes}/{hf_active_passes} passes (0% halt)"), "4/4 passes (0% halt)", f"{loops_settled}/{loops_strict} passes ({acc_coast * 100:.0f}% acc)", "< 4 passes"),
                ("512-tok recurrent KV cache", hf_or_skip(hf_prof, f"{hf_prof.kv_state_cache_kb:,.0f} KB (12-pass K+V)" if hf_prof else ""), f"{base_prof.kv_state_cache_kb:,.0f} KB (4-pass K+V)", f"{cons_prof.kv_state_cache_kb:,.0f} KB (frozen, {kv_ratio:.0f}x less)", "< Looped RoPE"),
            ],
            profiles=profiles,
            resource_context=f"device={dev.type}, attitude B=128 T={args.seq_len}, KV cache @ B=64 T=512 BF16",
            headline=f"SO(3) attitude acc: {acc_base * 100:.1f}% (1Lx4 RoPE) -> {acc_cons * 100:.1f}% (1Lx4 Spin4) | Coasting Banach halt: {loops_settled}/{loops_strict} passes ({kv_ratio:.0f}x smaller KV)",
        )
    )
    assert cons_prof.params <= base_prof.params and (hf_prof is None or base_prof.params <= hf_prof.params)
    assert hf_prof is None or (cons_prof.params >= int(0.94 * hf_prof.params) and hf_coast_passes == 12 and acc_hf < 0.25)
    assert acc_cons >= 0.85 and acc_cons > acc_base + 0.20 and cons_prof.kv_state_cache_kb * 6.0 <= base_prof.kv_state_cache_kb
    assert loops_strict == 4 and loops_settled < 4 and acc_coast >= acc_coast_full - 0.05 and acc_coast >= 0.80


if __name__ == "__main__":
    main()
