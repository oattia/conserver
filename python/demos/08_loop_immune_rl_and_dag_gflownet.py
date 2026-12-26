#!/usr/bin/env python3
"""08_loop_immune_rl_and_dag_gflownet.py — Loop-Immune RL Credit Assignment & DAG Flows.

Evaluates closed-loop algebraic paraphrase reward curl (`s_0 -> s_1 -> s_2 -> s_3 -> s_0`) on
`openai/gsm8k` derivation steps and `+15.0 k_B T` eukaryotic `TATA`-box (`TATAAA`) regulatory DNA
merging-DAG `GFlowNet` sampling across `EleutherAI/pythia-14m` (`14.07M`), matched unconstrained
`Step-PRM` and explicit-`log Z` baselines, and `Conserver` `ConservativeValueHead` + `VarGrad`.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver import (
    ConservativeValueHead, Conserver, ConserverConfig, ConserverOptimizer, Section, gflownet_dag_balance_loss,
)
from demos.baselines import GFlowNetPolicyArm, UnconstrainedStepPRMBaseline
from demos.benchmark_metrics import (
    ModelResourceProfile, format_demo_card, load_hf_causal_lm, parse_demo_args,
    pregenerate_batches, profile_pretrained_inference, run_training_and_benchmark,
)
from demos.real_data import load_real_gsm8k_step_trajectories_and_dna_dag


# Potential-Based Process Reward Head and Pretrained Cycle Probe
# -----------------------------------------------------------------------------


class ConserverPRMWrapper(nn.Module):
    """Scores steps as exact potential differences `Phi(s_{t+1}) - Phi(s_t)` so closed loops sum to zero."""

    def __init__(self, d_model: int = 64, use_backbone: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.backbone: Conserver | None = (
            Conserver(ConserverConfig(vocab_size=0, d_model=d_model, n_heads=8, n_layers=4, d_ff=1808, kv_rank=128, rot_dim=16))
            if use_backbone
            else None
        )
        self.head = ConservativeValueHead(d_model=d_model)

    def kv_cache_bytes(self, batch_size: int, _seq_len: int, _elem_bytes: int = 2) -> tuple[int, str]:
        return batch_size * 4, "scalar Phi(s_t)"

    def step_rewards(self, step_trajectories: torch.Tensor) -> torch.Tensor:
        if self.backbone is not None:
            batch_size, seq_len, _ = step_trajectories.shape
            n_states = batch_size * seq_len
            zeros = torch.zeros((n_states, 1), dtype=torch.float32, device=step_trajectories.device)
            valid = torch.ones((n_states, 1), dtype=torch.bool, device=step_trajectories.device)
            sec = Section(step_trajectories.reshape(n_states, 1, self.d_model), zeros, zeros, valid, is_uniform_valid=True)
            encoded = self.backbone(sec, is_causal=False)
            assert isinstance(encoded, torch.Tensor)
            state_features = (step_trajectories + encoded.float().view(batch_size, seq_len, self.d_model)) * (1.0 / math.sqrt(2.0))
        else:
            state_features = step_trajectories
        return self.head.step_rewards(state_features)


def _prm_return_mse(prm_model: Any, batch: tuple[torch.Tensor, torch.Tensor], use_amp: bool) -> torch.Tensor:
    step_trajectories, episode_returns = batch
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        return (prm_model.step_rewards(step_trajectories).float().sum(dim=-1) - episode_returns).pow(2).mean()


def _probe_pretrained_pythia_curl(
    hf_model: Any, hf_tokenizer: Any, skip_hub: bool, device: torch.device
) -> tuple[ModelResourceProfile, float, list[str]]:
    """Profiles `Pythia-14m` and measures reward curl around closed algebraic paraphrase cycles."""
    prompt = "Multiplying 18 books per rack by 4 racks gives 72 books in the physics collection."
    bench_ids = hf_tokenizer(prompt, return_tensors="pt").input_ids[:, :8].to(device).expand(64, -1).contiguous()
    hf_profile = profile_pretrained_inference(
        "EleutherAI/pythia-14m (HF)", hf_model, lambda: hf_model(bench_ids).logits, 64 * 7, 64, 8, item_unit="steps"
    )
    hf_model.eval()
    d_hf = int(hf_model.config.hidden_size)
    cycle_groups = (
        ("Step 1: Assume 3x + 6 = 21.", "Step 2: Equivalently, 6 + 3x = 21.", "Step 3: Factoring, 3(x + 2) = 21.", "Step 1: Assume 3x + 6 = 21."),
        ("Step 1: Given a/b = 4 at b = 5.", "Step 2: Multiplying gives a = 4 * b.", "Step 3: Five scaled by four equals a.", "Step 1: Given a/b = 4 at b = 5."),
    )
    with torch.no_grad():
        last_hidden = lambda txt: hf_model(hf_tokenizer(txt, return_tensors="pt").input_ids.to(device), output_hidden_states=True).hidden_states[-1][0, -1, :].float()
        cycle_states = torch.stack([torch.stack([last_hidden(step_text) for step_text in group], dim=0) for group in cycle_groups], dim=0)
    hf_model.cpu()

    hf_trajectories, hf_returns, _, _, _, _ = load_real_gsm8k_step_trajectories_and_dna_dag(d_model=d_hf, n_trajs=32, dev=device, skip_hub=skip_hub)
    torch.manual_seed(808)
    hf_step_prm = UnconstrainedStepPRMBaseline(d_model=d_hf, use_backbone=False).to(device)
    torch.manual_seed(808)
    hf_cons_prm = ConserverPRMWrapper(d_model=d_hf, use_backbone=False).to(device)
    opt_step, opt_cons = torch.optim.AdamW(hf_step_prm.parameters(), lr=4e-3), torch.optim.AdamW(hf_cons_prm.parameters(), lr=4e-3)
    for step_idx in range(20):
        offset = (step_idx * 16) % 32
        batch_hf = (hf_trajectories[offset : offset + 16], hf_returns[offset : offset + 16])
        for model, opt in ((hf_step_prm, opt_step), (hf_cons_prm, opt_cons)):
            opt.zero_grad(set_to_none=True)
            _prm_return_mse(model, batch_hf, use_amp=False).backward()
            opt.step()

    hf_step_prm.eval()
    hf_cons_prm.eval()
    with torch.no_grad():
        hf_cycle_curl = float(hf_step_prm.step_rewards(cycle_states).sum(dim=-1).abs().mean().cpu())
        hf_cons_curl = float(hf_cons_prm.step_rewards(cycle_states).sum(dim=-1).abs().max().cpu())
    hf_step_prm.cpu()
    hf_cons_prm.cpu()
    notes = [
        f"Pythia-14m paraphrase-cycle |curl| (Step 1 -> Step 2 -> Step 3 -> Step 1): Step-PRM = {hf_cycle_curl:.4f} vs ConservativeValueHead = {hf_cons_curl:.2e} (exact telescoping cancellation)."
    ]
    return hf_profile, hf_cycle_curl, notes


# Main Comparative Experiment
# -----------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    args, n_steps, dev, use_amp = parse_demo_args(argv, default_steps=50, min_steps=35)
    is_cuda = dev.type == "cuda"
    d_model = 512 if is_cuda else 64

    all_trajectories, all_returns, paraphrase_cycles, tata_log_rewards, tata_in_degrees, data_src = (
        load_real_gsm8k_step_trajectories_and_dna_dag(d_model=d_model, n_trajs=128, dev=dev, skip_hub=args.skip_pretrained)
    )
    train_trajectories, train_returns = all_trajectories[:96], all_returns[:96]
    eval_trajectories = all_trajectories[64:]

    profiles: list[ModelResourceProfile] = []
    hf_lm, hf_tok = load_hf_causal_lm("EleutherAI/pythia-14m", dev, skip=args.skip_pretrained)
    if hf_lm is not None and hf_tok is not None:
        hf_prof, hf_cycle_curl, pretrained_notes = _probe_pretrained_pythia_curl(hf_lm, hf_tok, args.skip_pretrained, dev)
        profiles.append(hf_prof)
    else:
        hf_prof, hf_cycle_curl, pretrained_notes = None, 0.0, ["Skipped (--skip_pretrained)"]

    # 1. Process reward credit assignment on GSM8K step chains.
    # An unconstrained transition MLP r(s_t, s_{t+1}) accumulates nonzero reward around closed
    # paraphrase loops, letting RL policies farm reward without progress; ConservativeValueHead
    # parameterizes an exact state potential Phi(s) whose step differences telescope around any loop.
    prm_gen = torch.Generator().manual_seed(810)
    prm_batches = pregenerate_batches(
        lambda _: (
            lambda idx: (train_trajectories.index_select(0, idx), train_returns.index_select(0, idx))
        )(torch.randint(0, train_trajectories.size(0), (32,), generator=prm_gen).to(dev)),
        n_steps,
    )
    n_step_edges = eval_trajectories.size(1) - 1

    torch.manual_seed(81)
    step_prm = UnconstrainedStepPRMBaseline(d_model=d_model, use_backbone=is_cuda).to(dev)
    base_prm_prof = run_training_and_benchmark(
        "Unconstrained Step-PRM" if is_cuda else f"Unconstrained Step-PRM ({d_model}d)",
        step_prm, torch.optim.AdamW(step_prm.parameters(), lr=1.5e-3 if is_cuda else 5e-3),
        lambda s_idx: _prm_return_mse(step_prm, prm_batches[s_idx % len(prm_batches)], use_amp),
        lambda: step_prm.step_rewards(eval_trajectories), n_steps, 32 * n_step_edges, 64 * n_step_edges,
        64, eval_trajectories.size(1), item_unit="steps",
    )
    profiles.append(base_prm_prof)

    torch.manual_seed(81)
    cons_prm = ConserverPRMWrapper(d_model=d_model, use_backbone=is_cuda).to(dev)
    opt_cons_prm: Any = (
        ConserverOptimizer(cons_prm.named_parameters(), lr_muon=0.01, lr_adam=2e-3, polar_steps=3)
        if is_cuda
        else torch.optim.AdamW(cons_prm.parameters(), lr=5e-3)
    )
    cons_prm_prof = run_training_and_benchmark(
        "Conserver ConservativeValueHead" if is_cuda else f"ConservativeValueHead ({d_model}d)",
        cons_prm, opt_cons_prm,
        lambda s_idx: _prm_return_mse(cons_prm, prm_batches[s_idx % len(prm_batches)], use_amp),
        lambda: cons_prm.step_rewards(eval_trajectories), n_steps, 32 * n_step_edges, 64 * n_step_edges,
        64, eval_trajectories.size(1), item_unit="steps",
    )
    profiles.append(cons_prm_prof)

    step_prm.eval()
    cons_prm.eval()
    with torch.no_grad():
        curl_baseline = float(step_prm.step_rewards(paraphrase_cycles).sum(dim=-1).abs().mean().cpu())
        curl_conserver = float(cons_prm.step_rewards(paraphrase_cycles).sum(dim=-1).abs().max().cpu())

    # 2. Regulatory TATA-box DNA merging-DAG GFlowNet under a +15 k_B T energy offset.
    # Shifting log-rewards by +15 k_B T stalls a scalar log_Z parameter at standard step sizes;
    # VarGrad cancels additive reward constants across trajectories while correcting DAG path counts.
    n_motifs = int(tata_log_rewards.numel())
    log_in_degrees = torch.log(tata_in_degrees)
    fixed_context = torch.ones((1, 16), device=dev)

    torch.manual_seed(82)
    explicit_logz_policy = GFlowNetPolicyArm(d_ctx=16, n_trajs=n_motifs, use_explicit_logz=True, hidden_dim=64).to(dev)

    def _explicit_logz_loss(_step: int) -> torch.Tensor:
        path_log_pf = F.log_softmax(explicit_logz_policy(fixed_context).squeeze(0) + log_in_degrees, dim=0) - log_in_degrees
        assert explicit_logz_policy.log_z is not None
        return 0.5 * (explicit_logz_policy.log_z + path_log_pf - tata_log_rewards).pow(2).mean()

    exp_gf_prof = run_training_and_benchmark(
        "GFlowNet Explicit-logZ", explicit_logz_policy, torch.optim.Adam(explicit_logz_policy.parameters(), lr=0.05),
        _explicit_logz_loss, lambda: explicit_logz_policy(fixed_context), n_steps, n_motifs, n_motifs, 64, 1, item_unit="trajs",
    )
    profiles.append(exp_gf_prof)

    torch.manual_seed(82)
    vargrad_policy = GFlowNetPolicyArm(d_ctx=16, n_trajs=n_motifs, use_explicit_logz=False, hidden_dim=64).to(dev)

    def _vargrad_loss(_step: int) -> torch.Tensor:
        path_log_pf = F.log_softmax(vargrad_policy(fixed_context).squeeze(0) + log_in_degrees, dim=0) - log_in_degrees
        return gflownet_dag_balance_loss(path_log_pf, tata_log_rewards, in_degrees=tata_in_degrees)

    vg_gf_prof = run_training_and_benchmark(
        "Conserver VarGrad GFlowNet", vargrad_policy, torch.optim.Adam(vargrad_policy.parameters(), lr=0.05),
        _vargrad_loss, lambda: vargrad_policy(fixed_context), n_steps, n_motifs, n_motifs, 64, 1, item_unit="trajs",
    )
    profiles.append(vg_gf_prof)

    with torch.no_grad():
        target_probs = F.softmax(tata_log_rewards, dim=0)
        explicit_l1_err = float((F.softmax(explicit_logz_policy(fixed_context).squeeze(0) + log_in_degrees, dim=0) - target_probs).abs().sum().cpu())
        vargrad_l1_err = float((F.softmax(vargrad_policy(fixed_context).squeeze(0) + log_in_degrees, dim=0) - target_probs).abs().sum().cpu())

    curl_prefix = f"Pythia-14m={hf_cycle_curl:.2f}, StepPRM={curl_baseline:.2f}" if hf_prof is not None else f"{curl_baseline:.3f}"

    print(
        format_demo_card(
            demo_num="08",
            title="Loop-Immune Process RL & Scale-Invariant DAG GFlowNet",
            question="How do we prevent RL process reward models from farming positive reward around closed algebraic paraphrase loops, and keep regulatory DNA GFlowNet sampling accurate under +15 k_B T offsets?",
            setup=f"Matched {d_model}d PRM models ({n_steps} steps on B=32 T={eval_trajectories.size(1)}) and 8-motif TATA-box (TATAAA) PWM merging-DAG GFlowNets on {data_src}.",
            metrics=[
                (
                    "Net reward around GSM8K paraphrase cycle",
                    f"{hf_cycle_curl:.4f} (Pythia + Step-PRM)" if hf_prof is not None else "-- (skipped)",
                    f"{curl_baseline:.4f} (Unconstrained Step-PRM)",
                    f"{curl_conserver:.2e} (ConservativeValueHead)",
                    "Exact zero (< 1e-5)",
                ),
                (
                    "TATA-box DNA DAG L1 (+15 k_B T offset)",
                    "-- (causal LM, no DAG GFN)" if hf_prof is not None else "-- (skipped)",
                    f"{explicit_l1_err:.4f} (Explicit log Z)",
                    f"{vargrad_l1_err:.4f} (Z-free VarGrad)",
                    "> 4x lower L1 error",
                ),
            ],
            profiles=profiles,
            resource_context=f"device={dev.type}, GSM8K PRM scoring & 8-motif TATA-box DAG, state cache @ B=64",
            headline=f"Loop |curl|: {curl_prefix} -> {curl_conserver:.1e} | TATA-DAG L1: {explicit_l1_err:.2f} -> {vargrad_l1_err:.3f}",
        )
    )
    assert cons_prm_prof.params <= base_prm_prof.params and vg_gf_prof.params <= exp_gf_prof.params
    if hf_prof is not None:
        assert base_prm_prof.params <= hf_prof.params
    assert curl_baseline > 1e-2 and curl_conserver < 1e-5 and vargrad_l1_err < 0.25 * explicit_l1_err


if __name__ == "__main__":
    main()
