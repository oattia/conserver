#!/usr/bin/env python3
"""06_hardware_precision_and_4bit_quantization.py — Hardware Precision, Outliers, & `4`-Bit Serving.

Evaluates `BF16` vs `FP32` master-weight stagnation, `INT4` FFN quantization error on `WikiText-2`,
native `FP16` stability under `350`-sigma bursts, and `92%` `WikiText-2` + `8%` `GSM8K` `MoE` routing.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
import copy
import hashlib
import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver import (
    Conserver, ConserverConfig, ConserverFFN, ConserverOptimizer, bounded_parity_glu, fast_block_walsh_hadamard,
)
from demos.baselines import LlamaSwiGLUMoEBaseline, SwiGLUAuxMoELayer
from demos.benchmark_metrics import (
    ModelResourceProfile, eval_causal_nll, format_demo_card, load_hf_causal_lm, make_amp_ce_step,
    parse_demo_args, pregenerate_batches, profile_pretrained_inference, run_training_and_benchmark,
)
from demos.real_data import load_real_wikitext_tokens

_FALLBACK_GSM8K_FORMULAS: tuple[str, ...] = (
    "<< 18 * 4 = 72 >> << 72 + 14 = 86 >> << 86 - 6 = 80 >> #### 80", "<< 24 * 5 = 120 >> << 15 * 4 = 60 >> << 120 + 60 = 180 >> #### 180",
    "<< 3 * 45 = 135 >> << 135 + 65 = 200 >> << 200 / 8 = 25 >> #### 25", "<< 65 * 3 = 195 >> << 80 * 2 = 160 >> << 195 + 160 = 355 >> #### 355",
    "<< 12 * 6 = 72 >> << 72 / 4 = 18 >> << 18 + 12 = 30 >> #### 30", "<< 40 * 3 = 120 >> << 120 - 45 = 75 >> << 75 / 5 = 15 >> #### 15",
)


# Quantization, Data Preparation, and Pretrained Probe Helpers
# -----------------------------------------------------------------------------


def quantize_int4_rel_err(activations: torch.Tensor, use_hadamard: bool) -> float:
    """Computes symmetric per-token `INT4` (`[-7, 7]`) relative L2 round-trip error."""
    act_fp32 = activations.float()
    rotated = fast_block_walsh_hadamard(act_fp32, block_size=None) if use_hadamard else act_fp32
    scale = (rotated.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-12)
    dequantized = torch.clamp(torch.round(rotated / scale), -7.0, 7.0) * scale
    reconstructed = fast_block_walsh_hadamard(dequantized, block_size=None) if use_hadamard else dequantized
    return float((reconstructed - act_fp32).norm().cpu() / act_fp32.norm().clamp_min(1e-12).cpu())


def _capture_module_input(module: nn.Module, forward_fn: Callable[[], Any]) -> torch.Tensor:
    """Captures the first positional input tensor passed to `module` during `forward_fn()`."""
    captured: list[torch.Tensor] = []
    handle = module.register_forward_pre_hook(lambda _mod, inputs: captured.append(inputs[0].detach().float()))
    try:
        forward_fn()
    finally:
        handle.remove()
    return captured[0]


def _load_real_gsm8k_formula_spans(
    vocab_offset: int, math_vocab: int, seq_len: int, n_sequences: int, device: torch.device, skip_hub: bool
) -> tuple[torch.Tensor, str]:
    """Encodes `openai/gsm8k` arithmetic equation spans into `[vocab_offset, vocab_offset + math_vocab)`."""
    formula_texts: list[str] = []
    source = "embedded GSM8K arithmetic formulas"
    if not skip_hub:
        try:
            from datasets import load_dataset

            for row in load_dataset("openai/gsm8k", "main", split="train[:240]"):
                eqs = re.findall(r"<<[^>]+>>|####\s*[0-9]+|[0-9]+\s*[\+\-\*/=]\s*[0-9]+", str(row.get("answer", "")))
                if eqs:
                    formula_texts.append(" ".join(eqs))
            if len(formula_texts) >= 32:
                source = "openai/gsm8k (arithmetic equation spans)"
        except Exception:
            pass
    if len(formula_texts) < 16:
        formula_texts = list(_FALLBACK_GSM8K_FORMULAS) * 24

    tokens = re.findall(r"<<|>>|####|[0-9]+|[\+\-\*/=\.]|[a-z]+", " ".join(formula_texts).lower())
    usable = min(96, max(24, math_vocab))
    n_freq, n_hash = max(16, (3 * usable) // 4), max(1, usable - max(16, (3 * usable) // 4))
    vocab_map = {tok: vocab_offset + idx for idx, (tok, _) in enumerate(Counter(tokens).most_common(n_freq))}
    token_ids = [
        vocab_map[tok] if tok in vocab_map else vocab_offset + n_freq + (int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=2).digest(), "little") % n_hash)
        for tok in tokens
    ]
    needed = n_sequences * max(6, seq_len // 2) + seq_len + 8
    if len(token_ids) < needed:
        token_ids = (token_ids * ((needed // max(1, len(token_ids))) + 2))[:needed]
    stream = torch.tensor(token_ids, dtype=torch.long)
    stride = max(1, (stream.numel() - seq_len) // max(1, n_sequences))
    return torch.stack([stream[i * stride : i * stride + seq_len] for i in range(n_sequences)], dim=0).to(device), source


def _sample_skewed_real_batch(
    wiki_train: torch.Tensor, math_train: torch.Tensor, batch_size: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mixes `92%` real `WikiText-2` general English spans with `8%` rare `GSM8K` formula spans."""
    is_rare_domain = (torch.rand((batch_size, 1), generator=generator) > 0.92).to(wiki_train.device)
    wiki_indices = torch.randint(0, wiki_train.size(0), (batch_size,), generator=generator).to(wiki_train.device)
    math_indices = torch.randint(0, math_train.size(0), (batch_size,), generator=generator).to(math_train.device)
    batch_spans = torch.where(is_rare_domain, math_train.index_select(0, math_indices), wiki_train.index_select(0, wiki_indices))
    return batch_spans[:, :-1], batch_spans[:, 1:]


def _probe_pretrained_stories15m(
    hf_model: Any, hf_tokenizer: Any, rare_eval_tokens: torch.Tensor, device: torch.device
) -> tuple[ModelResourceProfile, float, float, bool]:
    """Profiles `llama2.c-stories15M` and tests Layer-2 MLP `INT4` outliers and native `FP16` overflow."""
    hf_profile = profile_pretrained_inference(
        "Xenova/llama2.c-stories15M (HF)", hf_model, lambda: hf_model(rare_eval_tokens[:32]).logits, 32 * 32, 64, 512, use_cuda_graph=False
    )
    hf_model.eval()
    layer2_mlp = hf_model.model.layers[2].mlp
    prose_text = "Thermodynamics describes how thermal energy converts into mechanical work across physical systems. Floating-point formats trade exponent range against mantissa precision across sixteen and thirty-two bits."
    prose_ids = hf_tokenizer(prose_text, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        mlp_inputs = _capture_module_input(layer2_mlp, lambda: hf_model(prose_ids))
        gate_pre = layer2_mlp.gate_proj(mlp_inputs.to(layer2_mlp.gate_proj.weight.dtype)).float()
        up_pre = layer2_mlp.up_proj(mlp_inputs.to(layer2_mlp.up_proj.weight.dtype)).float()
        hf_int4_err = quantize_int4_rel_err(F.silu(gate_pre) * up_pre, use_hadamard=False)
        hf_had_int4_err = quantize_int4_rel_err(bounded_parity_glu(gate_pre, up_pre), use_hadamard=True)
        hf_drop_pct = 100.0 * (hf_int4_err - hf_had_int4_err) / max(1e-12, hf_int4_err)

        w_hf = layer2_mlp.gate_proj.weight.detach().float()
        hf_step = 5e-5 * torch.ones_like(w_hf)
        hf_bf16_stag = float(((w_hf.bfloat16() - hf_step.bfloat16()) == w_hf.bfloat16()).float().mean().cpu())
        mlp_fp16 = copy.deepcopy(layer2_mlp).to(device=device, dtype=torch.float16).eval()
        burst_hidden = (torch.randn((2, 8, int(hf_model.config.hidden_size)), generator=torch.Generator().manual_seed(606)) * 350.0).to(device, torch.float16)
        hf_fp16_finite = bool(torch.isfinite(mlp_fp16(burst_hidden)).all().cpu())
        mlp_fp16.cpu()
    hf_model.cpu()
    return hf_profile, hf_bf16_stag, hf_int4_err, hf_fp16_finite


# Main Comparative Experiment
# -----------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    args, n_steps, dev, use_amp = parse_demo_args(argv, default_steps=75, min_steps=50)
    is_cuda = dev.type == "cuda"
    vocab_size, d_model, n_heads, n_layers = (384, 512, 8, 3) if is_cuda else (256, 64, 4, 2)
    d_exp_base, d_ff_cons, kv_rank, rot_dim = (624, 640, 256, 16) if is_cuda else (128, 128, 32, 8)

    wiki_spans, wiki_src = load_real_wikitext_tokens(32, 33, 96, dev, skip_hub=args.skip_pretrained)
    math_spans, math_src = _load_real_gsm8k_formula_spans(32, vocab_size - 32, 37, 48, dev, skip_hub=args.skip_pretrained)
    wiki_train, wiki_val = wiki_spans[:64], wiki_spans[64:]
    math_train, math_val = math_spans[:, :33].contiguous(), math_spans[:, 4:37].contiguous()
    rare_eval_tokens, rare_eval_targets, wiki_eval_tokens = math_val[:, :-1], math_val[:, 1:], wiki_val[:16, :-1]

    profiles: list[ModelResourceProfile] = []
    hf_lm, hf_tok = load_hf_causal_lm("Xenova/llama2.c-stories15M", dev, skip=args.skip_pretrained)
    if hf_lm is not None and hf_tok is not None:
        hf_prof, hf_bf16_stag, hf_int4_err, hf_fp16_finite = _probe_pretrained_stories15m(hf_lm, hf_tok, rare_eval_tokens, dev)
        profiles.append(hf_prof)
    else:
        hf_prof, hf_bf16_stag, hf_int4_err, hf_fp16_finite = None, 0.0, 0.0, False

    # 1. Master-weight precision underflow and native FP16 activation bursts.
    # Direct BF16 weight updates underflow to zero when step sizes fall below half a BF16 ULP, and
    # quadratic SwiGLU products overflow FP16 range (65,504) on 350-sigma bursts; FP32 master weights
    # and rational BoundedParityGLU keep updates active and activations bounded.
    prec_gen = torch.Generator().manual_seed(60)
    master_weights = (torch.randn((256, 256), generator=prec_gen, dtype=torch.float32) * 0.05).to(dev)
    fine_step = 5e-5 * torch.randn((256, 256), generator=prec_gen, dtype=torch.float32).sign().to(dev)
    bf16_stagnant_frac = float(((master_weights.bfloat16() - fine_step.bfloat16()) == master_weights.bfloat16()).float().mean().cpu())
    fp32_stagnant_frac = float(((master_weights - fine_step) == master_weights).float().mean().cpu())

    torch.manual_seed(12)
    swiglu_ffn = SwiGLUAuxMoELayer(d_model=d_model, d_exp=d_exp_base, num_experts=4, top_k=2).to(dev, torch.float16).eval()
    torch.manual_seed(12)
    conserver_ffn = ConserverFFN(d_model=d_model, d_ff=d_ff_cons, num_experts=4, top_k=2).to(dev).eval()
    burst_input = (torch.randn((2, 16, d_model), generator=torch.Generator().manual_seed(612)) * 350.0).to(dev, torch.float16)
    with torch.no_grad():
        swiglu_finite = bool(torch.isfinite(swiglu_ffn(burst_input)[0]).all().cpu())
        cons_finite = bool(torch.isfinite(conserver_ffn(burst_input)).all().cpu())

    # 2. Skewed-domain MoE routing (92% WikiText-2 English + 8% GSM8K arithmetic).
    # Auxiliary load-balancing penalties push rare 8% math tokens out of specialized experts;
    # Conserver's loss-free router balances expert load via dual biases without gradient interference.
    moe_gen = torch.Generator().manual_seed(624)
    moe_batches = pregenerate_batches(lambda _: _sample_skewed_real_batch(wiki_train, math_train, 32, moe_gen), n_steps)

    torch.manual_seed(12)
    baseline_model = LlamaSwiGLUMoEBaseline(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_exp=d_exp_base).to(dev)

    def _baseline_moe_step(step_idx: int) -> torch.Tensor:
        batch_tokens, batch_targets = moe_batches[step_idx % len(moe_batches)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            baseline_logits, aux_loss = baseline_model(batch_tokens)
            return F.cross_entropy(baseline_logits.reshape(-1, vocab_size), batch_targets.reshape(-1)) + 0.2 * aux_loss

    base_prof = run_training_and_benchmark(
        "Llama-SwiGLU-MoE (Aux-Loss)", baseline_model, torch.optim.AdamW(baseline_model.parameters(), lr=2e-3 if is_cuda else 4e-3),
        _baseline_moe_step, lambda: baseline_model(rare_eval_tokens[:32])[0], n_steps, 32 * 32, 32 * 32, 64, 512, use_cuda_graph=False,
    )
    profiles.append(base_prof)

    torch.manual_seed(12)
    cons_cfg = ConserverConfig(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff_cons, kv_rank=kv_rank, rot_dim=rot_dim, num_experts=4, top_k=2, hadamard_ffn=True, tie_embeddings=False)
    conserver_model = Conserver(cons_cfg).to(dev)
    opt_conserver = ConserverOptimizer(
        conserver_model.named_parameters(), lr_muon=0.025 if is_cuda else 0.03,
        lr_adam=4e-3 if is_cuda else 6e-3, weight_decay=0.0, max_ang_norm=0.0, polar_steps=3,
    )
    cons_prof = run_training_and_benchmark(
        "Conserver-MoE (Loss-Free)", conserver_model, opt_conserver,
        make_amp_ce_step(conserver_model, moe_batches, vocab_size, use_amp),
        lambda: conserver_model(rare_eval_tokens[:32]), n_steps, 32 * 32, 32 * 32, 64, 512, use_cuda_graph=False,
    )
    profiles.append(cons_prof)

    nll_base = eval_causal_nll(lambda tok: baseline_model(tok)[0], rare_eval_tokens, rare_eval_targets, vocab_size)
    nll_cons = eval_causal_nll(conserver_model, rare_eval_tokens, rare_eval_targets, vocab_size)

    # 3. Post-training INT4 activation quantization on real WikiText-2 English tokens.
    # Hadamard channel rotation spreads localized features evenly across INT4 quantization bins.
    baseline_model.eval()
    conserver_model.eval()
    with torch.no_grad():
        assert baseline_model.custom_ffns is not None
        last_base_moe: SwiGLUAuxMoELayer = baseline_model.custom_ffns[-1]  # type: ignore[assignment]
        base_ffn_in = _capture_module_input(last_base_moe, lambda: baseline_model(wiki_eval_tokens))
        scratch_int4_err = quantize_int4_rel_err(last_base_moe.pre_down_activations(base_ffn_in), use_hadamard=False)

        last_cons_ffn = conserver_model.blocks[-1].ffn
        cons_ffn_in = _capture_module_input(last_cons_ffn, lambda: conserver_model(wiki_eval_tokens)).reshape(-1, d_model)
        if last_cons_ffn.hadamard_in and last_cons_ffn.hadamard_block_in >= 2:
            cons_ffn_in = fast_block_walsh_hadamard(cons_ffn_in, block_size=last_cons_ffn.hadamard_block_in)
        w_gate, w_up, _ = last_cons_ffn._effective_moe_weights(apply_gain=False)
        cons_pre_down = bounded_parity_glu(torch.einsum("nd,efd->nef", cons_ffn_in, w_gate.float()), torch.einsum("nd,efd->nef", cons_ffn_in, w_up.float()), tau_g=last_cons_ffn.tau_g, tau_u=last_cons_ffn.tau_u)
        had_int4_err = quantize_int4_rel_err(cons_pre_down, use_hadamard=True)

    print(
        format_demo_card(
            demo_num="06",
            title="Hardware Precision, 4-Bit Quantization & Loss-Free MoE",
            question="How do unbounded SwiGLU gates, BF16 master weights, and auxiliary MoE balancing losses affect 4-bit quantization on real English text, FP16 overflow, and rare-domain accuracy?",
            setup=f"Matched {n_layers}-layer 4-expert top-2 MoE models (d_model={d_model}, B=32, T=32, {n_steps} steps) trained on 92% {wiki_src} + 8% {math_src}.",
            metrics=[
                (
                    "Weight stagnation (5e-5 BF16 vs FP32)",
                    f"{hf_bf16_stag * 100:.1f}% frozen (BF16 weights)" if hf_prof is not None else "-- (skipped)",
                    f"{bf16_stagnant_frac * 100:.1f}% frozen (BF16 master)",
                    f"{fp32_stagnant_frac * 100:.1f}% frozen (FP32 master)",
                    "0.0% frozen weights",
                ),
                (
                    "FFN INT4 error on WikiText-2 English",
                    f"{hf_int4_err:.3f} (Layer-2 SwiGLU)" if hf_prof is not None else "-- (skipped)",
                    f"{scratch_int4_err:.3f} (Trained SwiGLU)",
                    f"{had_int4_err:.3f} (Hadamard + ParityGLU)",
                    "Lower INT4 error",
                ),
                (
                    "Native FP16 finiteness (350s burst)",
                    f"{hf_fp16_finite} (SwiGLU -> NaN)" if hf_prof is not None else "-- (skipped)",
                    f"{swiglu_finite} (SwiGLU -> NaN)",
                    f"{cons_finite} (BoundedParityGLU)",
                    "Finite output (True)",
                ),
                (
                    "Rare GSM8K formula NLL (8% MoE)",
                    "-- (dense, no MoE)" if hf_prof is not None else "-- (skipped)",
                    f"{nll_base:.3f} (0.2*aux SwiGLU MoE)",
                    f"{nll_cons:.3f} (Loss-free MoE)",
                    "Lower rare-domain NLL",
                ),
            ],
            profiles=profiles,
            resource_context=f"device={dev.type}, train & infer B=32 T=32, KV cache @ B=64 T=512 BF16",
            headline=f"BF16 stag: {bf16_stagnant_frac * 100:.0f}% -> 0% | WikiText INT4 err: {scratch_int4_err:.3f} -> {had_int4_err:.3f} | FP16 350s finite: False -> True | Rare GSM8K NLL: {nll_base:.2f} -> {nll_cons:.2f}",
        )
    )
    assert cons_prof.params <= base_prof.params and (hf_prof is None or base_prof.params <= hf_prof.params)
    assert bf16_stagnant_frac > 0.5 and fp32_stagnant_frac == 0.0
    assert (not swiglu_finite) and cons_finite and had_int4_err < scratch_int4_err and nll_cons < nll_base


if __name__ == "__main__":
    main()
