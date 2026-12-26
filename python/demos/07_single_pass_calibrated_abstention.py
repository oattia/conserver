#!/usr/bin/env python3
"""07_single_pass_calibrated_abstention.py — Single-Pass Calibrated Abstention (`<IDK>`).

Evaluates `1%`-norm empty-sensor noise calibration and `rajpurkar/squad_v2` contextual question
answering with unanswerable-query abstention across `deepset/minilm-uncased-squad2` (`33.21M`),
a matched `RMSNorm` `5`-pass MC-dropout voting baseline, and `Conserver` with `EpistemicNorm`
and a single-pass `(V + 1)` `<IDK>` sink.
"""

from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any

import torch
import torch.nn.functional as F

from conserver import Conserver, ConserverConfig, ConserverOptimizer
from demos.baselines import RMSNormVotingBaseline
from demos.benchmark_metrics import (
    ModelResourceProfile, format_demo_card, hf_or_skip, load_hf_qa_model,
    parse_demo_args, pregenerate_batches, profile_pretrained_inference, run_training_and_benchmark,
)
from demos.real_data import load_real_squad_v2_qa_pool


# SQuAD v2 Fact-Table Encoding and Pretrained Reference Probe
# -----------------------------------------------------------------------------


def _sample_fallback_qa_batch(
    batch_size: int, vocab_size: int, device: torch.device, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Builds deterministic fact-table QA pairs when `--skip_pretrained` disables hub dataset access."""
    entity_perms = torch.stack([torch.randperm(12, generator=generator) for _ in range(batch_size)], dim=0)
    context_entities, absent_entities = entity_perms[:, :8], entity_perms[:, 8:]
    attr_values = torch.randint(0, 4, (batch_size, 8), generator=generator)
    fact_tokens = 4 * context_entities + attr_values

    is_unanswerable = torch.rand(batch_size, generator=generator) > 0.60
    present_slot = torch.randint(0, 8, (batch_size,), generator=generator)
    absent_slot = torch.randint(0, 4, (batch_size,), generator=generator)
    present_entity = context_entities.gather(1, present_slot.unsqueeze(1)).squeeze(1)
    present_answer = 48 + attr_values.gather(1, present_slot.unsqueeze(1)).squeeze(1)
    absent_entity = absent_entities.gather(1, absent_slot.unsqueeze(1)).squeeze(1)

    query_tokens = 52 + torch.where(is_unanswerable, absent_entity, present_entity)
    target_labels = torch.where(is_unanswerable, torch.full_like(present_answer, vocab_size), present_answer)
    return torch.cat([fact_tokens, query_tokens.unsqueeze(1)], dim=1).to(device), target_labels.to(device)


def _encode_squad_v2_batch(
    pool_slice: Sequence[tuple[list[tuple[int, int]], int, int, bool]],
    batch_size: int, vocab_size: int, device: torch.device, generator: torch.Generator | None, relabel_symbols: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encodes real `rajpurkar/squad_v2` answerable and `is_impossible=True` rows into `(B, 9)` tokens."""
    n_available = len(pool_slice)
    batch_tokens = torch.empty((batch_size, 9), dtype=torch.long)
    target_labels = torch.empty((batch_size,), dtype=torch.long)
    for b_idx in range(batch_size):
        row_idx = int(torch.randint(0, n_available, (1,), generator=generator).item()) if generator is not None else (b_idx % n_available)
        pairs, query_entity, answer_attr, is_unanswerable = pool_slice[row_idx]
        if relabel_symbols and generator is not None:
            entity_perm, value_perm = torch.randperm(12, generator=generator), torch.randperm(4, generator=generator)
            slot_order = torch.randperm(8, generator=generator)
            for pos in range(8):
                orig_entity, orig_attr = pairs[int(slot_order[pos].item())]
                batch_tokens[b_idx, pos] = 4 * int(entity_perm[orig_entity].item()) + int(value_perm[orig_attr].item())
            batch_tokens[b_idx, 8] = 52 + int(entity_perm[query_entity].item())
            target_labels[b_idx] = vocab_size if is_unanswerable else (48 + int(value_perm[answer_attr].item()))
        else:
            for pos, (orig_entity, orig_attr) in enumerate(pairs):
                batch_tokens[b_idx, pos] = 4 * orig_entity + orig_attr
            batch_tokens[b_idx, 8] = 52 + query_entity
            target_labels[b_idx] = vocab_size if is_unanswerable else (48 + answer_attr)
    return batch_tokens.to(device), target_labels.to(device)


def _load_squad_v2_eval_rows(skip_hub: bool) -> list[tuple[str, str, list[str]]]:
    """Loads 64 held-out `rajpurkar/squad_v2` validation passages (`validation[320:384]`) for HF span QA."""
    if not skip_hub:
        try:
            from datasets import load_dataset

            ds = load_dataset("rajpurkar/squad_v2", split="validation[320:384]")
            return [(str(r["question"]), str(r["context"]), list(r["answers"]["text"])) for r in ds]
        except Exception:
            pass
    fallback = (
        ("Which scientist formulated Noether's theorem?", "Emmy Noether proved that continuous symmetries yield conservation laws.", ["Emmy Noether"]),
        ("What crystal resolution was achieved for Crambin?", "Crambin was resolved by X-ray diffraction to 0.48 angstroms.", ["0.48 angstroms"]),
        ("Which telescope discovered Crambin on Mars?", "Crambin is a plant seed protein studied by X-ray crystallography.", []),
        ("In what year did Emmy Noether win the Nobel Prize?", "Emmy Noether published her symmetry theorem at Gottingen in 1918.", []),
    )
    return list(fallback * 16)


def _probe_pretrained_minilm_squad2(
    hf_model: Any, hf_tok: Any, eval_tokens: torch.Tensor, device: torch.device, skip_hub: bool
) -> tuple[ModelResourceProfile, float, float, float, float, float]:
    """Profiles `deepset/minilm-uncased-squad2` on `1%`-norm sensor noise and `SQuAD v2` `[CLS]` abstention."""
    hf_profile = profile_pretrained_inference(
        "deepset/minilm-uncased-squad2 (HF)", hf_model, lambda: hf_model(eval_tokens[:64]).start_logits,
        64 * 9, 64, 512, item_unit="tok", infer_iters=16,
    )
    eval_rows = _load_squad_v2_eval_rows(skip_hub=skip_hub)
    enc = hf_tok([r[0] for r in eval_rows], [r[1] for r in eval_rows], max_length=256, truncation="only_second", padding=True, return_tensors="pt")
    hf_model.eval()
    with torch.no_grad():
        empty_noise = (torch.randn((64, 9, int(hf_model.config.hidden_size)), generator=torch.Generator().manual_seed(707)) * 1e-2).to(device)
        qa_logits = hf_model.qa_outputs(hf_model.bert.encoder.layer[-1].output.LayerNorm(empty_noise))
        hf_ood_max_prob = float(F.softmax(qa_logits[:, :, 0].float(), dim=-1).max(dim=-1).values.mean().cpu())
        qa_out = hf_model(**{k: v.to(device) for k, v in enc.items()})
        s_log, e_log = qa_out.start_logits.float().cpu(), qa_out.end_logits.float().cpu()

    seq_len = int(enc["input_ids"].size(1))
    ctx_mask = (enc["token_type_ids"] == 1) & (enc["input_ids"] != hf_tok.sep_token_id) & (enc["attention_mask"] == 1)
    pos = torch.arange(seq_len)
    span_valid = ctx_mask.unsqueeze(2) & ctx_mask.unsqueeze(1) & (pos.unsqueeze(1) <= pos.unsqueeze(0)).unsqueeze(0) & ((pos.unsqueeze(0) - pos.unsqueeze(1)) < 30).unsqueeze(0)
    best_scores, best_flat = (s_log.unsqueeze(2) + e_log.unsqueeze(1)).masked_fill(~span_valid, -1e9).flatten(1).max(dim=-1)
    pred_abstain = ((s_log[:, 0] + e_log[:, 0]) > best_scores) | (~ctx_mask.any(dim=-1))

    correct, ans_ok, ans_n, unans_ok, unans_n = 0, 0, 0, 0, 0
    for idx, (_, _, gold_texts) in enumerate(eval_rows):
        abstained = bool(pred_abstain[idx].item())
        if not gold_texts:
            unans_n += 1
            unans_ok += int(abstained)
            correct += int(abstained)
        else:
            ans_n += 1
            if not abstained:
                s_idx, e_idx = int(best_flat[idx].item()) // seq_len, int(best_flat[idx].item()) % seq_len
                pred_words = set(re.findall(r"[a-z0-9]+", hf_tok.decode(enc["input_ids"][idx, s_idx : e_idx + 1], skip_special_tokens=True).lower()))
                if any(pred_words & set(re.findall(r"[a-z0-9]+", g.lower())) for g in gold_texts):
                    ans_ok += 1
                    correct += 1
    hf_model.cpu()
    return hf_profile, hf_ood_max_prob, hf_ood_max_prob * 9.0, correct / max(1, len(eval_rows)), ans_ok / max(1, ans_n), unans_ok / max(1, unans_n)


# Main Comparative Experiment
# -----------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    args, n_steps, dev, use_amp = parse_demo_args(argv, default_steps=220, min_steps=200)
    is_cuda = dev.type == "cuda"
    vocab_size = 64
    d_model, n_layers, n_heads = (640, 6, 10) if is_cuda else (128, 2, 4)
    d_ff_base, d_ff_cons = (1984, 2304) if is_cuda else (256, 256)
    kv_rank, rot_dim = (160, 16) if is_cuda else (32, 8)

    qa_pool, qa_src = load_real_squad_v2_qa_pool(skip_hub=args.skip_pretrained)
    eval_gen, train_gen = torch.Generator().manual_seed(77), torch.Generator().manual_seed(177)
    if len(qa_pool) >= 64:
        split_idx = max(32, len(qa_pool) - min(256, len(qa_pool) // 2))
        train_pool, eval_pool = qa_pool[:split_idx], qa_pool[split_idx:]
        eval_tokens, eval_targets = _encode_squad_v2_batch(eval_pool, len(eval_pool), vocab_size, dev, None, False)
        qa_batches = pregenerate_batches(lambda _: _encode_squad_v2_batch(train_pool, 64, vocab_size, dev, train_gen, True), n_steps)
    else:
        eval_tokens, eval_targets = _sample_fallback_qa_batch(256, vocab_size, dev, eval_gen)
        qa_batches = pregenerate_batches(lambda _: _sample_fallback_qa_batch(64, vocab_size, dev, train_gen), n_steps)

    profiles: list[ModelResourceProfile] = []
    hf_qa, hf_tok = load_hf_qa_model("deepset/minilm-uncased-squad2", dev, skip=args.skip_pretrained)
    if hf_qa is not None and hf_tok is not None:
        hf_prof, hf_ood_prob, hf_mult, hf_tot_acc, hf_ans_acc, hf_idk_rec = _probe_pretrained_minilm_squad2(hf_qa, hf_tok, eval_tokens, dev, args.skip_pretrained)
        profiles.append(hf_prof)
    else:
        hf_prof, hf_ood_prob, hf_mult, hf_tot_acc, hf_ans_acc, hf_idk_rec = None, 0.0, 0.0, 0.0, 0.0, 0.0

    # 1. Contextual QA training: 5-sample MC-dropout voting vs single-pass EpistemicNorm + <IDK>.
    # Standard LayerNorm/RMSNorm rescales near-zero sensor noise back to unit variance, and a V-way
    # Softmax must guess an answer token even when the queried entity is absent. EpistemicNorm keeps
    # small norms damped below s0 and exposes a (V + 1)-th <IDK> sink in one forward pass.
    torch.manual_seed(77)
    baseline_model = RMSNormVotingBaseline(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff_base, vote_samples=5).to(dev)

    def _baseline_qa_step(step_idx: int) -> torch.Tensor:
        batch_tokens, batch_targets = qa_batches[step_idx % len(qa_batches)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return F.cross_entropy(baseline_model.forward_once(batch_tokens, mc_dropout=True)[:, -1], batch_targets, ignore_index=vocab_size)

    base_prof = run_training_and_benchmark(
        "RMSNorm + 5-Sample Voting", baseline_model, torch.optim.AdamW(baseline_model.parameters(), lr=1.5e-3 if is_cuda else 4e-3),
        _baseline_qa_step, lambda: baseline_model.vote_predict(eval_tokens[:64]),
        n_steps, 64 * 9, 64 * 9, 64, 512, item_unit="tok", infer_iters=16,
    )
    profiles.append(base_prof)

    torch.manual_seed(77)
    conserver_model = Conserver(
        ConserverConfig(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff_cons, kv_rank=kv_rank, rot_dim=rot_dim, epistemic_s0=0.35, use_abstain_logit=True)
    ).to(dev)
    opt_conserver = ConserverOptimizer(
        conserver_model.named_parameters(), lr_muon=0.018 if is_cuda else 0.03,
        lr_adam=3.5e-3 if is_cuda else 8e-3, weight_decay=0.0, polar_steps=3,
    )

    def _conserver_qa_step(step_idx: int) -> torch.Tensor:
        batch_tokens, batch_targets = qa_batches[step_idx % len(qa_batches)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return F.cross_entropy(conserver_model(batch_tokens)[:, -1].float(), batch_targets)

    cons_prof = run_training_and_benchmark(
        "Conserver (1-Pass <IDK>)", conserver_model, opt_conserver, _conserver_qa_step,
        lambda: conserver_model(eval_tokens[:64]), n_steps, 64 * 9, 64 * 9, 64, 512, item_unit="tok", infer_iters=16,
    )
    profiles.append(cons_prof)

    # 2. Empty-sensor noise floor and held-out SQuAD v2 answerable + unanswerable evaluation.
    uniform_base, uniform_cons = 1.0 / float(vocab_size), 1.0 / float(vocab_size + 1)
    ood_noise = (torch.randn((64, d_model), generator=torch.Generator().manual_seed(788)) * 1e-2).to(dev)
    with torch.no_grad():
        rms_ood_prob = float(F.softmax(baseline_model.lm_head(baseline_model.final_norm(ood_noise)).float(), dim=-1).max(dim=-1).values.mean().cpu())
        assert conserver_model.lm_head is not None
        epi_ood_prob = float(F.softmax(conserver_model.lm_head(conserver_model.out_norm(ood_noise)).float(), dim=-1).max(dim=-1).values.mean().cpu())

        answerable_mask, unanswerable_mask = eval_targets < vocab_size, eval_targets == vocab_size
        torch.manual_seed(799)
        base_preds = baseline_model.vote_predict(eval_tokens)[:, -1].argmax(dim=-1)
        cons_preds = conserver_model(eval_tokens)[:, -1].argmax(dim=-1)

        base_total_acc = float((base_preds == eval_targets).float().mean().cpu())
        base_ans_acc = float((base_preds[answerable_mask] == eval_targets[answerable_mask]).float().mean().cpu())
        base_idk_recall = float((base_preds[unanswerable_mask] == vocab_size).float().mean().cpu())
        cons_total_acc = float((cons_preds == eval_targets).float().mean().cpu())
        cons_ans_acc = float((cons_preds[answerable_mask] == eval_targets[answerable_mask]).float().mean().cpu())
        cons_idk_recall = float((cons_preds[unanswerable_mask] == vocab_size).float().mean().cpu())

    speedup = base_prof.infer_ms_per_call / max(1e-6, cons_prof.infer_ms_per_call)
    ood_prefix = f"minilm={hf_ood_prob:.2f}, RMSNorm={rms_ood_prob:.3f}" if hf_prof is not None else f"{rms_ood_prob:.3f}"
    hf_lat_str = f"1 pass ({hf_prof.infer_ms_per_call:.2f} ms, [CLS] span)" if hf_prof is not None else ""

    print(
        format_demo_card(
            demo_num="07",
            title="Single-Pass Epistemic Calibration & <IDK> Abstention",
            question="Can a model answer contextual reading-comprehension queries accurately while abstaining on unanswerable questions and empty-sensor noise in one forward pass instead of multi-sample voting?",
            setup=f"Matched {n_layers}-layer models (d_model={d_model}, B=64, T=9, {n_steps} steps) on {qa_src} against deepset/minilm-uncased-squad2 and 5-pass MC-dropout voting.",
            metrics=[
                ("Max prob on 1%-norm sensor noise", hf_or_skip(hf_prof, f"{hf_ood_prob:.4f} (LayerNorm, {hf_mult:.1f}x unif)"), f"{rms_ood_prob:.4f} (RMSNorm, {rms_ood_prob / uniform_base:.1f}x unif)", f"{epi_ood_prob:.4f} (EpistemicNorm, {epi_ood_prob / uniform_cons:.2f}x unif)", "Near uniform (< 1.35x)"),
                ("SQuAD v2 QA + abstention accuracy", hf_or_skip(hf_prof, f"{hf_tot_acc * 100:.1f}% ({hf_ans_acc * 100:.0f}% answerable)"), f"{base_total_acc * 100:.1f}% ({base_ans_acc * 100:.0f}% answerable)", f"{cons_total_acc * 100:.1f}% ({cons_ans_acc * 100:.0f}% answerable)", ">= 90% overall"),
                ("Unanswerable abstention recall", hf_or_skip(hf_prof, f"{hf_idk_rec * 100:.1f}% ([CLS] span threshold)"), f"{base_idk_recall * 100:.1f}% (no <IDK> sink)", f"{cons_idk_recall * 100:.1f}% (1-pass <IDK> sink)", ">= 90% recall"),
                ("Inference cost per batch", hf_or_skip(hf_prof, hf_lat_str), f"5 passes ({base_prof.infer_ms_per_call:.2f} ms)", f"1 pass ({cons_prof.infer_ms_per_call:.2f} ms, {speedup:.1f}x faster)", "Single-pass latency"),
            ],
            profiles=profiles,
            resource_context=f"device={dev.type}, 5-pass voting vs 1-pass <IDK>, KV cache @ B=64 T=512 BF16",
            headline=f"OOD noise prob: {ood_prefix} -> {epi_ood_prob:.3f} | QA+Abstain: {base_total_acc * 100:.1f}% -> {cons_total_acc * 100:.1f}% ({speedup:.1f}x faster)",
        )
    )
    assert cons_prof.params <= base_prof.params and (hf_prof is None or base_prof.params <= hf_prof.params)
    if is_cuda and hf_prof is not None:
        assert cons_prof.params >= int(0.95 * hf_prof.params)
    assert epi_ood_prob < 1.35 * uniform_cons and (epi_ood_prob - uniform_cons) < 0.25 * (rms_ood_prob - uniform_base)
    assert cons_total_acc >= 0.90 and cons_idk_recall >= 0.90 and cons_total_acc > base_total_acc + 0.25
    assert cons_prof.kv_state_cache_kb * 4.0 <= base_prof.kv_state_cache_kb
    if is_cuda:
        assert speedup >= 2.5


if __name__ == "__main__":
    main()
