"""Benchmarking, matched-scale baselines, HuggingFace loading, and hardware profiling for `demos/`.

Start here when reading how `demos/01_*.py` through `12_*.py` evaluate models fairly.
Every demo compares three tiers side by side:
  1. Pretrained Open-Source Reference: a widely used HuggingFace checkpoint (`SmolLM2`,
     `DINOv2`, `ESM-2`, `DistilHuBERT`, `llama2.c`) evaluated zero-shot under `torch.no_grad()`
     to ground each experiment in real open-source representations without conflating
     trillion-token pretraining with architecture.
  2. Matched-Scale Standard Baseline: a conventional Transformer, GNN, or ODE baseline
     (`LlamaMHABaselineLM`, `StandardGQABaselineLM`, etc.) trained on the exact same
     pre-generated batches, step budget, and parameter scale as `Conserver`.
  3. `Conserver`: the geometric/conservative architecture at matched parameter budget.

Across all three tiers, this module profiles five hardware and memory dimensions:
  - Model size: deduplicated parameter count and parameter storage (`MiB`, `1024^2` bytes).
  - Training speed: synchronized step latency (`ms/step`) and throughput (`items/s`),
    using side-effect-free `CUDAGraph` replay on GPU to strip Python dispatch noise.
  - Inference speed: synchronized `torch.no_grad()` latency (`ms/call`) and throughput.
  - Peak memory: isolated training and inference memory (`MiB`) excluding resident peer models.
  - Streaming state cache: autoregressive KV or recurrent state footprint (`KiB`, `1024` bytes).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
import contextlib
import copy
from dataclasses import dataclass
import io
import logging
import math
import os
import textwrap
import time
from typing import Any
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver import (
    BandedRotaryEmbedding,
    Conserver,
    ConserverAttention,
    RMSNorm,
    apply_banded_rope,
)

__all__ = (
    "LlamaMHABaselineLM",
    "MetricRow",
    "ModelResourceProfile",
    "StandardGQABaselineLM",
    "average_model_weights",
    "conserver_kv_or_state_cache_bytes",
    "count_unique_params",
    "eval_causal_nll",
    "format_ascii_table",
    "format_demo_card",
    "format_resource_comparison",
    "hf_or_skip",
    "load_hf_backbone",
    "load_hf_causal_lm",
    "load_hf_qa_model",
    "make_amp_ce_step",
    "materialize_conserver_ports_",
    "parse_demo_args",
    "pregenerate_batches",
    "profile_pretrained_inference",
    "rel_frob_drift",
    "rel_l2_drift",
    "rel_norm_drift",
    "run_training_and_benchmark",
    "sync_device",
)


# ---------------------------------------------------------------------------
# Matched-Scale Baseline Models & Result Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MetricRow:
    """Single controlled metric row comparing a matched standard baseline against `Conserver`."""

    check: str
    scratch_baseline: str
    conserver: str
    target: str
    open_source_hf: str = ""


@dataclass(frozen=True)
class ModelResourceProfile:
    """Measured size, speed, isolated peak memory, and streaming cache footprint for one model."""

    name: str
    params: int
    param_mb: float
    train_ms_per_step: float
    train_items_per_sec: float
    infer_ms_per_call: float
    infer_items_per_sec: float
    train_peak_mb: float
    infer_peak_mb: float
    kv_state_cache_kb: float
    cache_kind: str
    item_unit: str


class LlamaMHABaselineLM(nn.Module):
    """Matched-scale `Llama`-style `RMSNorm` + `RoPE` `MHA` + `SwiGLU` causal baseline.

    Keeps the residual stream `h` in `FP32` while casting normalized inputs to each linear
    layer's weight dtype (`BF16` under autocast or `FP32` on CPU). Giving the baseline the
    same clean `FP32` residual highway ensures that differences vs. `Conserver` come from
    attention, gating, or optimizer geometry rather than accidental low-precision underflow.
    Subclasses can pass `ffn_builder` (e.g., an auxiliary-loss `MoE` block) to swap out the
    dense `SwiGLU` MLP without duplicating the `RoPE` attention stack.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        norm_eps: float = 1e-5,
        norm_affine: bool = True,
        emb_std: float | None = None,
        ffn_builder: Callable[[], nn.Module] | None = None,
        cache_label: str = "MHA K+V",
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.head_dim = d_model // n_heads
        self.cache_label = cache_label

        self.emb = nn.Embedding(vocab_size, d_model)
        if emb_std is not None:
            nn.init.normal_(self.emb.weight, std=emb_std)
        self.rope = BandedRotaryEmbedding(self.head_dim)

        self.attn_norms = nn.ModuleList(
            [RMSNorm(d_model, eps=norm_eps, elementwise_affine=norm_affine) for _ in range(n_layers)]
        )
        self.q_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])
        self.k_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])
        self.v_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])
        self.o_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])

        self.ffn_norms = nn.ModuleList(
            [RMSNorm(d_model, eps=norm_eps, elementwise_affine=norm_affine) for _ in range(n_layers)]
        )
        if ffn_builder is None:
            self.gate_projs = nn.ModuleList([nn.Linear(d_model, d_ff, bias=False) for _ in range(n_layers)])
            self.up_projs = nn.ModuleList([nn.Linear(d_model, d_ff, bias=False) for _ in range(n_layers)])
            self.down_projs = nn.ModuleList([nn.Linear(d_ff, d_model, bias=False) for _ in range(n_layers)])
            self.custom_ffns: nn.ModuleList | None = None
        else:
            self.gate_projs = nn.ModuleList()
            self.up_projs = nn.ModuleList()
            self.down_projs = nn.ModuleList()
            self.custom_ffns = nn.ModuleList([ffn_builder() for _ in range(n_layers)])

        self.final_norm = RMSNorm(d_model, eps=norm_eps, elementwise_affine=norm_affine)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def kv_cache_bytes(self, batch_size: int, seq_len: int, elem_bytes: int = 2) -> tuple[int, str]:
        """Standard MHA stores separate `K` and `V` tensors of width `d_model` at every layer."""
        total_bytes = 2 * self.n_layers * batch_size * seq_len * self.d_model * elem_bytes
        return total_bytes, self.cache_label

    def rope_cos_sin(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len = ids.shape
        positions = torch.arange(seq_len, device=ids.device, dtype=torch.float32)
        coords = positions.unsqueeze(0).expand(batch_size, -1)  # (B, T)
        return self.rope.cos_sin(coords)

    def project_qkv(
        self, idx: int, h: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = h.shape
        proj_dtype = self.q_projs[idx].weight.dtype
        normed_x = self.attn_norms[idx](h).to(proj_dtype)  # (B, T, D)

        q_raw = self.q_projs[idx](normed_x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k_raw = self.k_projs[idx](normed_x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v_heads = self.v_projs[idx](normed_x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q_heads = apply_banded_rope(q_raw, cos_t, sin_t)  # (B, H, T, D_h)
        k_heads = apply_banded_rope(k_raw, cos_t, sin_t)  # (B, H, T, D_h)
        return q_heads, k_heads, v_heads

    def forward_mha_residual(self, idx: int, h: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = h.shape
        q_heads, k_heads, v_heads = self.project_qkv(idx, h, cos_t, sin_t)
        attn_scale = 1.0 / math.sqrt(float(self.head_dim))
        attn_heads = F.scaled_dot_product_attention(q_heads, k_heads, v_heads, is_causal=True, scale=attn_scale)
        attn_merged = attn_heads.transpose(1, 2).reshape(batch_size, seq_len, -1)  # (B, T, D)
        return h + self.o_projs[idx](attn_merged).float()

    def forward_swiglu_residual(self, idx: int, h: torch.Tensor) -> torch.Tensor:
        ffn_dtype = self.gate_projs[idx].weight.dtype
        normed_ffn = self.ffn_norms[idx](h).to(ffn_dtype)
        gated_hidden = F.silu(self.gate_projs[idx](normed_ffn)) * self.up_projs[idx](normed_ffn)  # (B, T, d_ff)
        return h + self.down_projs[idx](gated_hidden).float()

    def forward_logits(self, h: torch.Tensor) -> torch.Tensor:
        head_dtype = self.lm_head.weight.dtype
        return self.lm_head(self.final_norm(h).to(head_dtype)).float()

    def forward(self, ids: torch.Tensor, emb_dropout: float = 0.0) -> torch.Tensor:
        h = self.emb(ids).float()
        if emb_dropout > 0.0:
            h = F.dropout(h, p=emb_dropout, training=True)
        cos_t, sin_t = self.rope_cos_sin(ids)
        for idx in range(self.n_layers):
            h = self.forward_mha_residual(idx, h, cos_t, sin_t)
            h = self.forward_swiglu_residual(idx, h)
        return self.forward_logits(h)


class StandardGQABaselineLM(nn.Module):
    """Matched-scale `Llama`-style Pre-LN Grouped-Query Attention (`GQA`) + `SwiGLU` baseline.

    Shares `n_kv_heads` key/value heads across `n_heads` query heads (`rep = n_heads // n_kv_heads`)
    and ties `lm_head.weight` to `embed.weight`, mirroring modern memory-reduced open-source LMs
    so `Complex-MLA` KV compression is benchmarked against a strong `GQA` baseline rather than
    only uncompressed `MHA`.
    """

    def __init__(
        self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, n_kv_heads: int, d_ff: int
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        kv_width = n_kv_heads * self.head_dim

        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, mean=0.0, std=1.0 / math.sqrt(float(d_model)))
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "an": RMSNorm(d_model),
                        "wq": nn.Linear(d_model, d_model, bias=False),
                        "wk": nn.Linear(d_model, kv_width, bias=False),
                        "wv": nn.Linear(d_model, kv_width, bias=False),
                        "wo": nn.Linear(d_model, d_model, bias=False),
                        "fn": RMSNorm(d_model),
                        "wg": nn.Linear(d_model, d_ff, bias=False),
                        "wu": nn.Linear(d_model, d_ff, bias=False),
                        "wd": nn.Linear(d_ff, d_model, bias=False),
                    }
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def kv_cache_bytes(self, batch_size: int, seq_len: int, elem_bytes: int = 2) -> tuple[int, str]:
        """GQA caches `K` and `V` only for `n_kv_heads` shared groups per layer."""
        kv_width = self.n_kv_heads * self.head_dim
        return 2 * self.n_layers * batch_size * seq_len * kv_width * elem_bytes, "GQA K+V"

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = ids.shape
        h = self.embed(ids)  # (B, T, D)
        kv_repeats = self.n_heads // self.n_kv_heads

        for blk in self.layers:
            normed_attn = blk["an"](h)
            q_heads = blk["wq"](normed_attn).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k_kv = blk["wk"](normed_attn).view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v_kv = blk["wv"](normed_attn).view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

            k_heads = k_kv.repeat_interleave(kv_repeats, dim=1)  # (B, H, T, D_h)
            v_heads = v_kv.repeat_interleave(kv_repeats, dim=1)  # (B, H, T, D_h)
            attn_out = (
                F.scaled_dot_product_attention(q_heads, k_heads, v_heads, is_causal=True)
                .transpose(1, 2)
                .contiguous()
                .view(batch_size, seq_len, self.d_model)
            )
            h = h + blk["wo"](attn_out)

            normed_ffn = blk["fn"](h)
            swiglu_act = F.silu(blk["wg"](normed_ffn)) * blk["wu"](normed_ffn)
            h = h + blk["wd"](swiglu_act)

        return self.lm_head(self.norm(h))


# ---------------------------------------------------------------------------
# CLI Arguments, Batch Pre-Generation, & Dimensionless Drift Probes
# ---------------------------------------------------------------------------


def sync_device(dev: torch.device) -> None:
    """Flushes asynchronous CUDA kernels on `dev` so `perf_counter()` measures true GPU completion."""
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def pregenerate_batches(
    batch_fn: Callable[[int], Any],
    count: int,
) -> list[Any]:
    """Materializes `count` batches ahead of time so timed training loops measure pure model compute.

    Pre-generating batches also guarantees that the matched baseline and `Conserver` see the
    exact same sequence of `(x, y)` tensors without RNG divergence or host data-loader jitter.
    """
    return [batch_fn(idx) for idx in range(max(1, int(count)))]


def parse_demo_args(
    argv: Sequence[str] | None,
    default_steps: int,
    min_steps: int,
    extra_int_args: Sequence[tuple[str, int]] = (),
) -> tuple[argparse.Namespace, int, torch.device, bool]:
    """Parses standard demo CLI flags (`--steps`, `--skip_pretrained`) and resolves hardware precision.

    Returns `(args, n_steps, dev, use_amp)`. Passing `--skip_pretrained` lets any demo run
    completely offline on a laptop CPU in seconds using embedded real-world data excerpts.
    """
    _quiet_hf()
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=default_steps)
    parser.add_argument("--skip_pretrained", action="store_true")
    for flag, default_val in extra_int_args:
        parser.add_argument(flag, type=int, default=default_val)
    args = parser.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_steps = max(min_steps, int(args.steps))
    return args, n_steps, dev, dev.type == "cuda"


def hf_or_skip(active: object, text: str) -> str:
    """Formats an Open-Source HF metric cell or a calm skip notice when `--skip_pretrained` is set."""
    is_active = active is not None and active is not False
    return text if is_active else "Skipped (--skip_pretrained)"


def rel_l2_drift(ref: torch.Tensor, alt: torch.Tensor) -> float:
    """Dimensionless relative L2 vector drift `mean(||ref - alt||_2) / mean(||ref||_2)`.

    Normalizing by the reference norm removes arbitrary hidden-width scaling so representation
    drift can be compared directly across models with different `d_model` or layer norms.
    """
    numer = (ref - alt).norm(dim=-1).mean().cpu()
    denom = ref.norm(dim=-1).mean().clamp_min(1e-8).cpu()
    return float(numer / denom)


def rel_frob_drift(cur: torch.Tensor, ref: torch.Tensor) -> float:
    """Dimensionless Frobenius drift `||cur - ref||_F / ||ref||_F` across whole matrices or batches."""
    numer = (cur - ref).norm().cpu()
    denom = ref.norm().clamp_min(1e-8).cpu()
    return float(numer / denom)


def rel_norm_drift(z_end: torch.Tensor, z_ref: torch.Tensor, use_max: bool = False) -> float:
    """Relative Euclidean norm drift `| ||z_end||_2 - ||z_ref||_2 | / mean(||z_ref||_2)` over rollouts.

    In latent world-model rollouts, orthogonal transitions preserve `||z||_2` whereas unconstrained
    explicit steps either explode outward or collapse toward zero over many horizons.
    """
    norm_gap = (z_end.norm(dim=-1) - z_ref.norm(dim=-1)).abs()
    numer = norm_gap.max().cpu() if use_max else norm_gap.mean().cpu()
    denom = z_ref.norm(dim=-1).mean().clamp_min(1e-8).cpu()
    return float(numer / denom)


@torch.no_grad()
def average_model_weights(model_a: nn.Module, model_b: nn.Module) -> nn.Module:
    """Returns an evaluation-mode 50/50 Euclidean parameter average `(theta_a + theta_b) / 2`.

    Serves as the naive weight-space merge baseline against `OrthoMerge` geodesic transport:
    averaging two orthogonal matrices in ambient Euclidean space shrinks singular values inside
    the unit ball whenever the two workers sit in different head or FFN gauges.
    """
    merged = copy.deepcopy(model_a)
    for param_a, param_b, param_merged in zip(model_a.parameters(), model_b.parameters(), merged.parameters()):
        param_merged.data.copy_(0.5 * (param_a.data.float() + param_b.data.float()))
    for mod in merged.modules():
        if hasattr(mod, "invalidate_cache"):
            mod.invalidate_cache()
    return merged.eval()


@torch.no_grad()
def materialize_conserver_ports_(model: Conserver) -> None:
    """Folds Stiefel retractions and scalar gains into raw `.weight` matrices for gauge-rotation probes.

    During training, `ConserverLinear` computes `gain * polar(weight)` on the fly. Baking that
    effective matrix directly into `.weight` (and disabling re-projection) lets Demo 09 apply
    arbitrary `O(d)` basis rotations directly to `.weight` without re-triggering polar retraction.
    """
    for blk in model.blocks:
        ports = (blk.attn.v_up, blk.attn.o_proj, blk.ffn.w_gate, blk.ffn.w_up, blk.ffn.w_down)
        for port in ports:
            effective_w = port.effective_weight().detach().clone()
            port.stiefel = False
            port.gain.fill_(1.0)
            port.weight.copy_(effective_w)
            port.invalidate_cache()


def make_amp_ce_step(
    logits_fn: Callable[[torch.Tensor], torch.Tensor],
    batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    vocab_size: int,
    use_amp: bool,
) -> Callable[[int], torch.Tensor]:
    """Builds a `BF16`-autocast cross-entropy step closure over pre-generated `(x, y)` batches.

    Slices `logits[..., :vocab_size]` (ignoring any extra `<IDK>` abstention column when evaluating
    standard token NLL) and upcasts logits to `FP32` so log-softmax never suffers `BF16` rounding.
    """

    def _step(step_idx: int) -> torch.Tensor:
        xb, yb = batches[step_idx % len(batches)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = logits_fn(xb)[..., :vocab_size].float()
            return F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))

    return _step


@torch.no_grad()
def eval_causal_nll(
    logits_fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    y: torch.Tensor,
    vocab_size: int,
) -> float:
    """Evaluates mean next-token cross-entropy NLL in `FP32` over `(x, y)`."""
    logits = logits_fn(x)[..., :vocab_size].float()
    return float(F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1)).cpu())


# ---------------------------------------------------------------------------
# Pretrained HuggingFace Loading
# ---------------------------------------------------------------------------


def _quiet_hf() -> None:
    """Silences verbose Hub download bars and unauthenticated-token warnings so demo tables stay readable."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_DATASETS_VERBOSITY", "error")
    os.environ.setdefault("TQDM_DISABLE", "1")
    warnings.filterwarnings("ignore", message=".*unauthenticated requests.*")
    for logger_name in ("huggingface_hub", "huggingface_hub.utils._http", "transformers", "datasets"):
        logging.getLogger(logger_name).setLevel(logging.ERROR)
    try:
        from huggingface_hub.utils import disable_progress_bars, logging as hfh_logging

        disable_progress_bars()
        hfh_logging.set_verbosity_error()
    except Exception:
        pass
    try:
        from datasets.utils import logging as ds_logging

        ds_logging.set_verbosity_error()
        ds_logging.disable_progress_bar()
    except Exception:
        pass
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        if hasattr(hf_logging, "disable_progress_bar"):
            hf_logging.disable_progress_bar()
    except Exception:
        pass


def _quiet_hf_call(fn: Callable[[], Any]) -> Any:
    """Runs a HuggingFace `.from_pretrained` call while suppressing noisy load-report stdout/stderr."""
    if os.environ.get("CONSERVER_VERBOSE_HF", "0") == "1":
        return fn()
    buf_out, buf_err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        return fn()


def _instantiate_hf_fp32(cls: Any, repo_id: str, dev: torch.device) -> Any:
    """Loads a HuggingFace model in `FP32` master precision across older and newer `transformers` APIs.

    Keeping master weights in `FP32` matches scratch models' static parameter byte layout while
    still executing GPU matmuls under `BF16` autocast during `profile_pretrained_inference`.
    """
    try:
        return _quiet_hf_call(lambda: cls.from_pretrained(repo_id, dtype=torch.float32)).to(dev)
    except TypeError:
        return _quiet_hf_call(lambda: cls.from_pretrained(repo_id, torch_dtype=torch.float32)).to(dev)


def load_hf_causal_lm(
    repo_id: str,
    dev: torch.device,
    skip: bool = False,
) -> tuple[Any, Any] | tuple[None, None]:
    """Loads a pretrained HuggingFace causal LM and tokenizer, or `(None, None)` when offline/skipped.

    Setting `CONSERVER_REQUIRE_PRETRAINED=1` promotes Hub download failures into hard exceptions
    for GPU benchmark campaigns where pretrained reference numbers are mandatory.
    """
    if skip:
        return None, None
    require_hf = os.environ.get("CONSERVER_REQUIRE_PRETRAINED", "0") == "1"
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        _quiet_hf()
        model = _instantiate_hf_fp32(AutoModelForCausalLM, repo_id, dev)
        tokenizer = _quiet_hf_call(lambda: AutoTokenizer.from_pretrained(repo_id))
        return model, tokenizer
    except Exception:
        if require_hf:
            raise
        return None, None


def load_hf_backbone(
    repo_id: str,
    dev: torch.device,
    skip: bool = False,
    masked_lm: bool = False,
) -> tuple[Any, Any] | tuple[None, None]:
    """Loads a pretrained HuggingFace encoder or masked-LM (`ALBERT`, `DistilBERT`, `DINOv2`, `ESM-2`)."""
    if skip:
        return None, None
    require_hf = os.environ.get("CONSERVER_REQUIRE_PRETRAINED", "0") == "1"
    try:
        from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

        _quiet_hf()
        loader_cls = AutoModelForMaskedLM if masked_lm else AutoModel
        model = _instantiate_hf_fp32(loader_cls, repo_id, dev)
        try:
            tokenizer = _quiet_hf_call(lambda: AutoTokenizer.from_pretrained(repo_id))
        except Exception:
            tokenizer = None
        return model, tokenizer
    except Exception:
        if require_hf:
            raise
        return None, None


def load_hf_qa_model(
    repo_id: str,
    dev: torch.device,
    skip: bool = False,
) -> tuple[Any, Any] | tuple[None, None]:
    """Loads a pretrained HuggingFace extractive QA + abstention model (`SQuAD v2` `AutoModelForQuestionAnswering`)."""
    if skip:
        return None, None
    require_hf = os.environ.get("CONSERVER_REQUIRE_PRETRAINED", "0") == "1"
    try:
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        _quiet_hf()
        model = _instantiate_hf_fp32(AutoModelForQuestionAnswering, repo_id, dev)
        tokenizer = _quiet_hf_call(lambda: AutoTokenizer.from_pretrained(repo_id))
        return model, tokenizer
    except Exception:
        if require_hf:
            raise
        return None, None


# ---------------------------------------------------------------------------
# Memory & Cache Accounting
# ---------------------------------------------------------------------------


def _unique_storage_bytes(tensors: Iterable[torch.Tensor], dev: torch.device) -> int:
    """Sums underlying storage bytes across `tensors` on `dev` without double-counting shared views.

    Deduplicating by `untyped_storage().data_ptr()` ensures weight-tied layers (such as
    `lm_head.weight is embed.weight`) and sliced views are counted once, matching real RAM/VRAM.
    """
    seen_ptrs: set[int] = set()
    total_bytes = 0
    for tensor in tensors:
        if tensor.device != dev or tensor.numel() == 0:
            continue
        storage = tensor.untyped_storage()
        ptr = int(storage.data_ptr())
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            total_bytes += int(storage.nbytes())
    return total_bytes


def _iter_optimizer_tensors(optimizer: Any) -> list[torch.Tensor]:
    """Collects all tensor buffers (momentum, variance, FP32 master copies) owned by `optimizer`."""
    found: list[torch.Tensor] = []
    state_map = getattr(optimizer, "state", None)
    if isinstance(state_map, dict):
        for state_entry in state_map.values():
            if isinstance(state_entry, dict):
                found.extend(val for val in state_entry.values() if isinstance(val, torch.Tensor))
    return found


def _module_only_bytes(model: nn.Module, dev: torch.device) -> int:
    return _unique_storage_bytes(list(model.parameters()) + list(model.buffers()), dev)


def _module_and_optimizer_bytes(model: nn.Module, optimizer: Any, dev: torch.device) -> int:
    grad_tensors = [p.grad for p in model.parameters() if p.grad is not None]
    all_tensors = list(model.parameters()) + list(model.buffers()) + grad_tensors + _iter_optimizer_tensors(optimizer)
    return _unique_storage_bytes(all_tensors, dev)


def _zero_grad_clean(model: nn.Module, optimizer: Any) -> None:
    """Frees `.grad` tensors (`set_to_none=True`) so idle gradient buffers do not pollute subsequent measurements."""
    if optimizer is not None and hasattr(optimizer, "zero_grad"):
        try:
            optimizer.zero_grad(set_to_none=True)
            return
        except TypeError:
            optimizer.zero_grad()
    for param in model.parameters():
        param.grad = None


def count_unique_params(model: nn.Module) -> tuple[int, float]:
    """Returns `(unique_param_count, param_megabytes)` deduplicated by tensor `data_ptr()`."""
    seen_ptrs: set[int] = set()
    total_numel = 0
    total_bytes = 0
    for param in model.parameters():
        ptr = int(param.data_ptr())
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            total_numel += int(param.numel())
            total_bytes += int(param.numel() * param.element_size())
    return total_numel, float(total_bytes) / (1024.0**2)


def _find_hf_attention_config(model: nn.Module) -> Any | None:
    """Locates a HuggingFace `PretrainedConfig` exposing layer and hidden dimensions, if present."""
    for sub in (model, *model.children()):
        cfg = getattr(sub, "config", None)
        if cfg is not None and hasattr(cfg, "num_hidden_layers") and hasattr(cfg, "hidden_size"):
            return cfg
    return None


def _hf_kv_cache_bytes(hf_cfg: Any, batch_size: int, seq_len: int, elem_bytes: int) -> tuple[int, str]:
    """Computes `2 * L * B * T * (H_kv * D_h)` KV cache bytes for a HuggingFace MHA or GQA model."""
    n_layers = int(hf_cfg.num_hidden_layers)
    n_heads = int(getattr(hf_cfg, "num_attention_heads", 1))
    n_kv_heads = int(getattr(hf_cfg, "num_key_value_heads", n_heads))
    default_head_dim = int(hf_cfg.hidden_size) // max(1, n_heads)
    head_dim = int(getattr(hf_cfg, "head_dim", None) or default_head_dim)
    kv_bytes = 2 * n_layers * batch_size * seq_len * (n_kv_heads * head_dim) * elem_bytes
    label = "HF GQA K+V" if n_kv_heads < n_heads else "HF MHA K+V"
    return kv_bytes, label


def conserver_kv_or_state_cache_bytes(
    model: nn.Module,
    batch_size: int,
    seq_len: int,
    elem_bytes: int = 2,
) -> tuple[int, str]:
    """Computes streaming KV or recurrent state cache bytes across `Conserver`, HF, and baseline models.

    Why the cache formulas differ by architecture:
      - Standard `MHA` / `GQA` stores two separate `K` and `V` tensors per layer (`2 * L * B * T * H_kv * D_h`).
      - `ConserverAttention` compresses keys and values jointly into a single `Complex-MLA` latent
        `c_kv` of width `kv_rank` (capped at `swa_window` when sliding-window attention is active),
        plus an optional constant-size `(B, H, D_h, D_h)` `FP32` fast-weight state when `PI-Memory`
        summarizes evicted history beyond the window.
      - When weight-shared `JFB` reasoning loops (`loop_steps > 1`) run with `freeze_loop_kv=True`,
        inner loops reuse the outer pass's `c_kv` cache rather than multiplying KV memory by `loop_steps`.
    """
    custom_fn = getattr(model, "kv_cache_bytes", None)
    if callable(custom_fn):
        res_bytes, res_desc = custom_fn(batch_size, seq_len, elem_bytes)
        return int(res_bytes), str(res_desc)

    hf_cfg = _find_hf_attention_config(model)
    if hf_cfg is not None:
        return _hf_kv_cache_bytes(hf_cfg, batch_size, seq_len, elem_bytes)

    cons_root = (
        model if isinstance(model, Conserver) else next((m for m in model.modules() if isinstance(m, Conserver)), None)
    )
    reuses_loop_kv = cons_root is None or int(cons_root.cfg.loop_steps) <= 1 or bool(cons_root.cfg.freeze_loop_kv)
    loop_mult = 1 if reuses_loop_kv else int(cons_root.cfg.loop_steps)

    total_bytes = 0
    has_mla = False
    has_pimem = False
    for mod in model.modules():
        if isinstance(mod, ConserverAttention):
            has_mla = True
            window_len = min(seq_len, mod.swa_window) if mod.swa_window is not None else seq_len
            total_bytes += loop_mult * int(batch_size * window_len * mod.kv_rank * elem_bytes)
            if mod.use_pi_memory:
                has_pimem = True
                # PI-Memory maintains one FP32 (4-byte) associative fast-weight matrix per head.
                total_bytes += loop_mult * int(batch_size * mod.n_heads * mod.head_dim * mod.head_dim * 4)

    tags: list[str] = []
    if has_mla:
        tags.append(f"Complex-MLA c_kv (x{loop_mult} loops)" if loop_mult > 1 else "Complex-MLA c_kv")
    if has_pimem:
        tags.append("PI-Mem")
    if cons_root is not None:
        if cons_root.cfg.use_pair_triangles:
            total_bytes += int(batch_size * seq_len * seq_len * cons_root.cfg.d_pair * elem_bytes)
            tags.append("pair_z")
        if cons_root.cfg.enable_se3_head:
            total_bytes += int(batch_size * seq_len * 7 * 4)
            tags.append("SE3")

    return total_bytes, ("+".join(tags) if tags else "stateless")


def _measure_cpu_activation_bytes(model: nn.Module, run_fn: Callable[[], Any]) -> int:
    """Estimates transient CPU activation bytes via submodule forward hooks when CUDA allocator stats are absent."""
    total_act_bytes = 0

    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        nonlocal total_act_bytes
        if isinstance(out, dict):
            candidates: Iterable[Any] = out.values()
        elif isinstance(out, (tuple, list)):
            candidates = out
        else:
            candidates = (out,)
        for item in candidates:
            if isinstance(item, torch.Tensor):
                total_act_bytes += int(item.numel() * item.element_size())

    handles = [sub.register_forward_hook(_hook) for sub in model.modules() if sub is not model]
    try:
        run_fn()
    finally:
        for handle in handles:
            handle.remove()
    return total_act_bytes


def _measure_cuda_isolated_peak_mb(dev: torch.device, own_static: int, run_fn: Callable[[], Any]) -> float:
    """Measures one model's isolated peak CUDA memory (`MiB`) even when peer models share the GPU.

    In a three-model demo script, previously instantiated models remain resident in VRAM while later
    models run. Subtracting `other_alloc = memory_allocated - own_static` removes peer models' idle
    footprints so peak memory reflects solely this model's weights, states, and peak activations.
    """
    torch.cuda.synchronize(dev)
    other_alloc = max(0, int(torch.cuda.memory_allocated(dev)) - own_static)
    torch.cuda.reset_peak_memory_stats(dev)
    run_fn()
    torch.cuda.synchronize(dev)
    peak_alloc = int(torch.cuda.max_memory_allocated(dev))
    return float(max(own_static, peak_alloc - other_alloc)) / (1024.0**2)


# ---------------------------------------------------------------------------
# Hardware & CUDA-Graph Timing
# ---------------------------------------------------------------------------


def _zero_grad_keep_buffers(model: nn.Module, optimizer: Any) -> None:
    """Zeros `.grad` tensors in place (`set_to_none=False`) to keep device pointers fixed for `CUDAGraph`."""
    if optimizer is not None and hasattr(optimizer, "zero_grad"):
        try:
            optimizer.zero_grad(set_to_none=False)
            return
        except TypeError:
            optimizer.zero_grad()
    for param in model.parameters():
        if param.grad is not None:
            param.grad.zero_()


def _try_cuda_graph_ms(dev: torch.device, run_fn: Callable[[], Any], iters: int = 20) -> float | None:
    """Measures pure GPU kernel execution latency via `torch.cuda.CUDAGraph` replay.

    On small-to-medium educational batches, eager PyTorch spends more wall-clock time in Python
    dispatch and kernel-launch overhead than in actual tensor math. Warming up on a side stream,
    capturing a static graph, and timing `iters` replays isolates true GPU execution latency.
    Returns `None` if `run_fn` performs dynamic control flow or host syncs incompatible with capture.
    """
    try:
        side_stream = torch.cuda.Stream(device=dev)
        side_stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side_stream):
            for _ in range(3):
                run_fn()
        torch.cuda.current_stream(dev).wait_stream(side_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side_stream):
            run_fn()

        torch.cuda.synchronize(dev)
        t_start = time.perf_counter()
        for _ in range(iters):
            graph.replay()
        torch.cuda.synchronize(dev)
        elapsed_ms = ((time.perf_counter() - t_start) * 1000.0) / float(iters)
        graph.reset()
        return elapsed_ms
    except Exception:
        torch.cuda.synchronize(dev)
        return None


def _prepare_capturable_optimizer(optimizer: Any, dev: torch.device) -> list[tuple[dict[str, Any], Any]]:
    """Enables `capturable=True` and device-resident step counters on `Adam`/`AdamW` for CUDA graphs."""
    restores: list[tuple[dict[str, Any], Any]] = []
    if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
        for group in optimizer.param_groups:
            restores.append((group, group.get("capturable", False)))
            group["capturable"] = True
        for state_entry in optimizer.state.values():
            if isinstance(state_entry, dict) and "step" in state_entry:
                step_val = state_entry["step"]
                if isinstance(step_val, torch.Tensor):
                    state_entry["step"] = step_val.to(device=dev, dtype=torch.float32)
                elif isinstance(step_val, (int, float)):
                    state_entry["step"] = torch.tensor(float(step_val), device=dev, dtype=torch.float32)
    return restores


def _snapshot_and_time_cuda_graph_train(
    model: nn.Module,
    optimizer: Any,
    dev: torch.device,
    train_step_fn: Callable[[int], torch.Tensor],
) -> float | None:
    """Times a `CUDAGraph` training step while snapshotting and restoring weights afterward.

    Graph warmup (3 steps), capture (1 step), and replay (20 steps) execute `optimizer.step()`
    24 extra times on batch 0. Snapshotting parameters and buffers beforehand—and invalidating
    cached Stiefel projections upon restore—guarantees that hardware timing has zero side effects
    on the model's trained weights or downstream evaluation accuracy.
    """
    saved_params = [param.detach().cpu().clone() for param in model.parameters()]
    saved_bufs = [buf.detach().cpu().clone() for buf in model.buffers()]
    opt_restores = _prepare_capturable_optimizer(optimizer, dev)

    def _graph_train_step() -> None:
        _zero_grad_keep_buffers(model, optimizer)
        train_step_fn(0).backward()
        optimizer.step()

    try:
        return _try_cuda_graph_ms(dev, _graph_train_step, iters=20)
    finally:
        with torch.no_grad():
            for param, snap_p in zip(model.parameters(), saved_params):
                param.data.copy_(snap_p.to(device=dev, dtype=param.dtype))
            for buf, snap_b in zip(model.buffers(), saved_bufs):
                buf.data.copy_(snap_b.to(device=dev, dtype=buf.dtype))
            for mod in model.modules():
                if hasattr(mod, "invalidate_cache"):
                    mod.invalidate_cache()
        for group, prev_capturable in opt_restores:
            group["capturable"] = prev_capturable
        _zero_grad_clean(model, optimizer)


def _profile_eval_inference(
    model: nn.Module,
    dev: torch.device,
    infer_fn: Callable[[], Any],
    infer_iters: int,
    use_cuda_graph: bool,
) -> tuple[float, float]:
    """Measures `(infer_ms_per_call, infer_peak_mb)` under `torch.no_grad()` and `BF16` GPU autocast."""
    model.eval()
    use_inf_amp = dev.type == "cuda"
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_inf_amp):
        # Two warmup calls populate lazy rotary/orthogonal caches before memory and timing probes.
        infer_fn()
        infer_fn()

        static_bytes = _module_only_bytes(model, dev)
        if dev.type == "cuda":
            infer_peak_mb = _measure_cuda_isolated_peak_mb(dev, static_bytes, infer_fn)
        else:
            act_bytes = _measure_cpu_activation_bytes(model, infer_fn)
            infer_peak_mb = float(static_bytes + act_bytes) / (1024.0**2)

        graph_ms = (
            _try_cuda_graph_ms(dev, infer_fn, iters=max(16, int(infer_iters)))
            if (dev.type == "cuda" and use_cuda_graph)
            else None
        )
        if graph_ms is not None:
            infer_ms = graph_ms
        else:
            n_inf = max(1, int(infer_iters))
            sync_device(dev)
            t_start = time.perf_counter()
            for _ in range(n_inf):
                infer_fn()
            sync_device(dev)
            elapsed_s = max(1e-9, time.perf_counter() - t_start)
            infer_ms = (elapsed_s * 1000.0) / float(n_inf)

    return infer_ms, infer_peak_mb


def run_training_and_benchmark(
    name: str,
    model: nn.Module,
    optimizer: Any,
    train_step_fn: Callable[[int], torch.Tensor],
    infer_fn: Callable[[], Any],
    total_steps: int,
    train_items_per_step: int,
    infer_items_per_call: int,
    cache_batch_size: int,
    cache_seq_len: int,
    item_unit: str = "tok",
    cache_elem_bytes: int = 2,
    infer_iters: int = 8,
    use_cuda_graph: bool = True,
) -> ModelResourceProfile:
    """Runs `total_steps` of real training while profiling size, latency, peak memory, and cache size.

    Splits training into three clean phases so compilation/allocator warmup never skews metrics:
      1. Steps `0..1`: warmup steps to allocate optimizer state buffers (`momentum`, `exp_avg`).
      2. Step `2`: isolated peak training memory probe across weights, optimizer states, grads, and activations.
      3. Steps `3..N-1`: timed training loop (refined on GPU via side-effect-free `CUDAGraph` replay).
    """
    first_param = next(model.parameters(), None)
    dev = first_param.device if first_param is not None else torch.device("cpu")
    params, param_mb = count_unique_params(model)
    n_steps = max(4, int(total_steps))

    def _step_once(idx: int) -> None:
        _zero_grad_clean(model, optimizer)
        train_step_fn(idx).backward()
        optimizer.step()

    # Phase 1: Warmup steps materialize optimizer state tensors before peak-memory accounting.
    model.train()
    for step_idx in range(2):
        _step_once(step_idx)

    # Phase 2: Measure isolated training peak memory on step 2.
    _zero_grad_clean(model, optimizer)
    if dev.type == "cuda":
        own_train_static = _module_and_optimizer_bytes(model, optimizer, dev)
        train_peak_mb = _measure_cuda_isolated_peak_mb(dev, own_train_static, lambda: _step_once(2))
    else:
        act_bytes = _measure_cpu_activation_bytes(model, lambda: train_step_fn(2).backward())
        own_after_bwd = _module_and_optimizer_bytes(model, optimizer, dev)
        optimizer.step()
        train_peak_mb = float(own_after_bwd + act_bytes) / (1024.0**2)
    _zero_grad_clean(model, optimizer)

    # Phase 3: Run remaining training steps with synchronized wall-clock timing.
    timed_steps = n_steps - 3
    sync_device(dev)
    t_train_start = time.perf_counter()
    for step_idx in range(3, n_steps):
        _step_once(step_idx)
    sync_device(dev)
    dt_train = max(1e-9, time.perf_counter() - t_train_start)
    _zero_grad_clean(model, optimizer)
    train_ms = (dt_train * 1000.0) / float(timed_steps)

    if dev.type == "cuda" and use_cuda_graph:
        cg_train_ms = _snapshot_and_time_cuda_graph_train(model, optimizer, dev, train_step_fn)
        if cg_train_ms is not None:
            train_ms = cg_train_ms

    train_rate = float(train_items_per_step) / max(1e-9, train_ms / 1000.0)
    infer_ms, infer_peak_mb = _profile_eval_inference(model, dev, infer_fn, infer_iters, use_cuda_graph)
    infer_rate = float(infer_items_per_call) / max(1e-9, infer_ms / 1000.0)
    cache_bytes, cache_kind = conserver_kv_or_state_cache_bytes(
        model, batch_size=cache_batch_size, seq_len=cache_seq_len, elem_bytes=cache_elem_bytes
    )
    return ModelResourceProfile(
        name=name,
        params=params,
        param_mb=param_mb,
        train_ms_per_step=train_ms,
        train_items_per_sec=train_rate,
        infer_ms_per_call=infer_ms,
        infer_items_per_sec=infer_rate,
        train_peak_mb=train_peak_mb,
        infer_peak_mb=infer_peak_mb,
        kv_state_cache_kb=float(cache_bytes) / 1024.0,
        cache_kind=cache_kind,
        item_unit=item_unit,
    )


# ---------------------------------------------------------------------------
# Pretrained HuggingFace Profiling
# ---------------------------------------------------------------------------


def profile_pretrained_inference(
    name: str,
    model: nn.Module,
    infer_fn: Callable[[], Any],
    infer_items_per_call: int,
    cache_batch_size: int,
    cache_seq_len: int,
    item_unit: str = "tok",
    cache_elem_bytes: int = 2,
    infer_iters: int = 8,
    use_cuda_graph: bool = True,
) -> ModelResourceProfile:
    """Profiles a frozen pretrained HuggingFace model (`torch.no_grad()` latency, memory, and KV cache).

    Temporarily disables `model.config.use_cache` during full-sequence forward profiling: causal HF
    models otherwise allocate and return dynamic `past_key_values` tensors on every full-prompt call,
    which would unfairly inflate single-pass activation memory relative to scratch forward passes.
    """
    first_param = next(model.parameters(), None)
    dev = first_param.device if first_param is not None else torch.device("cpu")
    params, param_mb = count_unique_params(model)

    cfg_obj = getattr(model, "config", None)
    had_use_cache = hasattr(cfg_obj, "use_cache")
    prev_use_cache = getattr(cfg_obj, "use_cache", None) if had_use_cache else None
    if had_use_cache:
        cfg_obj.use_cache = False  # type: ignore[union-attr]
    try:
        infer_ms, infer_peak_mb = _profile_eval_inference(model, dev, infer_fn, infer_iters, use_cuda_graph)
    finally:
        if had_use_cache:
            cfg_obj.use_cache = prev_use_cache  # type: ignore[union-attr]

    infer_rate = float(infer_items_per_call) / max(1e-9, infer_ms / 1000.0)
    cache_bytes, cache_kind = conserver_kv_or_state_cache_bytes(
        model, batch_size=cache_batch_size, seq_len=cache_seq_len, elem_bytes=cache_elem_bytes
    )
    return ModelResourceProfile(
        name=name,
        params=params,
        param_mb=param_mb,
        train_ms_per_step=0.0,
        train_items_per_sec=0.0,
        infer_ms_per_call=infer_ms,
        infer_items_per_sec=infer_rate,
        train_peak_mb=0.0,
        infer_peak_mb=infer_peak_mb,
        kv_state_cache_kb=float(cache_bytes) / 1024.0,
        cache_kind=cache_kind,
        item_unit=item_unit,
    )


# ---------------------------------------------------------------------------
# Card Formatting & Plain-Text Tables
# ---------------------------------------------------------------------------


def _fmt_rate(rate: float, unit: str) -> str:
    if rate >= 1e6:
        return f"{rate / 1e6:.2f}M {unit}/s"
    if rate >= 1e3:
        return f"{rate / 1e3:.1f}k {unit}/s"
    return f"{rate:.1f} {unit}/s"


def _fmt_params(params: int) -> str:
    if params >= 1_000_000:
        return f"{params / 1e6:.2f}M"
    if params >= 1_000:
        return f"{params / 1e3:.1f}K"
    return f"{params}"


def _fmt_mem_mb(mb: float) -> str:
    if mb >= 100.0:
        return f"{mb:,.0f} MB"
    if mb >= 1.0:
        return f"{mb:.1f} MB"
    return f"{mb:.2f} MB"


def _infer_model_tier(name: str) -> str:
    """Classifies a model display name into one of the three benchmark comparison roles."""
    upper = name.upper()
    hf_markers = (
        "HF ",
        "(HF",
        "PRETRAINED",
        "SMOLLM",
        "PYTHIA",
        "LLAMA2.C",
        "STORIES15M",
        "DINOV2",
        "ESM2",
        "WAV2VEC",
        "DISTILHUBERT",
        "WHISPER",
        "VIDEOMAE",
        "ALBERT/",
        "ALBERT-BASE",
        "DISTILBERT",
        "MINILM-UNCASED",
        "MOBILEBERT",
    )
    if any(marker in upper for marker in hf_markers):
        return "Open-Source HF"
    if "CONSERVER" in upper or "CONSERVATIVE" in upper:
        return "Conserver"
    return "Standard Baseline"


def format_ascii_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    alignments: Sequence[str] | None = None,
    indent: str = "  ",
    divider_before_rows: set[int] | None = None,
) -> str:
    """Renders a column-aligned plain-text table with header rule and optional tier dividers."""
    n_cols = len(headers)
    aligns = list(alignments) if alignments is not None else ["<"] * n_cols
    widths = [len(header) for header in headers]
    for row in rows:
        for col_idx in range(min(n_cols, len(row))):
            widths[col_idx] = max(widths[col_idx], len(row[col_idx]))

    def _render_row(cells: Sequence[str]) -> str:
        formatted_cells: list[str] = []
        for col_idx in range(n_cols):
            cell_text = cells[col_idx] if col_idx < len(cells) else ""
            width = widths[col_idx]
            if aligns[col_idx] == ">":
                formatted_cells.append(f"{cell_text:>{width}}")
            else:
                formatted_cells.append(f"{cell_text:<{width}}")
        return indent + "  ".join(formatted_cells)

    rule = indent + "  ".join("-" * width for width in widths)
    lines = [_render_row(headers), rule]
    dividers = divider_before_rows or set()
    for row_idx, row in enumerate(rows):
        if row_idx in dividers and row_idx > 0:
            lines.append(rule)
        lines.append(_render_row(row))
    return "\n".join(lines)


def format_resource_comparison(
    profiles: Sequence[ModelResourceProfile],
    header_context: str,
    section_num: int = 3,
) -> str:
    """Formats aligned side-by-side size, latency, throughput, memory, and KV/state cache columns.

    Inserts a horizontal rule between frozen Open-Source HF models and trained matched-scale models
    so readers immediately see which rows share an identical parameter and training-step budget.
    """
    headers = (
        "Model",
        "Role",
        "Params",
        "Train Step",
        "Throughput",
        "Infer Call",
        "Infer Rate",
        "Train Mem",
        "Infer Mem",
        "State Cache",
        "Cache Mechanism",
    )
    aligns = ("<", "<", ">", ">", ">", ">", ">", ">", ">", ">", "<")
    rows: list[tuple[str, ...]] = []
    dividers: set[int] = set()
    prev_tier = ""
    for idx, prof in enumerate(profiles):
        tier = _infer_model_tier(prof.name)
        if idx > 0 and prev_tier == "Open-Source HF" and tier != "Open-Source HF":
            dividers.add(idx)
        prev_tier = tier

        is_frozen_hf = prof.train_ms_per_step <= 0.0
        train_step_col = "pretrained" if is_frozen_hf else f"{prof.train_ms_per_step:.2f} ms"
        train_rate_col = "-- (frozen)" if is_frozen_hf else _fmt_rate(prof.train_items_per_sec, prof.item_unit)
        train_mem_col = "--" if is_frozen_hf else _fmt_mem_mb(prof.train_peak_mb)

        rows.append(
            (
                prof.name,
                tier,
                _fmt_params(prof.params),
                train_step_col,
                train_rate_col,
                f"{prof.infer_ms_per_call:.2f} ms",
                _fmt_rate(prof.infer_items_per_sec, prof.item_unit),
                train_mem_col,
                _fmt_mem_mb(prof.infer_peak_mb),
                f"{prof.kv_state_cache_kb:,.1f} KB",
                prof.cache_kind,
            )
        )
    table = format_ascii_table(headers, rows, alignments=aligns, indent="  ", divider_before_rows=dividers)
    return f"  {section_num}. Matched-Scale Hardware & Cache Profile ({header_context})\n{table}"


def _compact_profile_label(name: str, strip_parens: bool = False) -> str:
    """Shortens a profile label for table column headers without losing the architecture name."""
    cleaned = name.replace(" (HF)", "").replace(", Matched", "").replace(" (Matched)", "").replace(" Scratch", "")
    if strip_parens and " (" in cleaned:
        cleaned = cleaned.split(" (", 1)[0]
    return cleaned.strip()


def _summarize_tier_column_header(
    profiles: Sequence[ModelResourceProfile],
    tier: str,
    fallback: str,
) -> str:
    """Builds a specific column header (`Model [Params]`) for Section 1 from `profiles`."""
    tier_profiles = [prof for prof in profiles if _infer_model_tier(prof.name) == tier]
    if not tier_profiles:
        return fallback
    if len(tier_profiles) == 1:
        prof = tier_profiles[0]
        return f"{_compact_profile_label(prof.name)} [{_fmt_params(prof.params)}]"
    parts = [
        f"{_compact_profile_label(prof.name, strip_parens=True)} [{_fmt_params(prof.params)}]"
        for prof in tier_profiles
    ]
    return " / ".join(parts)


def _summarize_scorecard_baselines(profiles: Sequence[ModelResourceProfile]) -> str:
    """Formats a compact `Baseline (+ HF Ref)` label for the suite-wide 12-demo scorecard."""
    base_profiles = [prof for prof in profiles if _infer_model_tier(prof.name) == "Standard Baseline"]
    hf_profiles = [prof for prof in profiles if _infer_model_tier(prof.name) == "Open-Source HF"]
    base_names = " / ".join(_compact_profile_label(prof.name, strip_parens=True) for prof in base_profiles)
    if base_profiles:
        base_part = f"{base_names} ({_fmt_params(base_profiles[0].params)})"
    else:
        base_part = "Standard Baseline"
    if not hf_profiles:
        return base_part
    hf_short = " + ".join(
        _compact_profile_label(prof.name, strip_parens=True).split("/")[-1] for prof in hf_profiles
    )
    return f"{base_part} | HF: {hf_short}"


def format_demo_card(
    demo_num: str,
    title: str,
    subtitle: str = "",
    metrics: Sequence[MetricRow | tuple[str, ...]] = (),
    profiles: Sequence[ModelResourceProfile] = (),
    resource_context: str = "",
    headline: str = "",
    *,
    question: str = "",
    setup: str = "",
    pretrained_header: str = "",
    pretrained_notes: Sequence[str] = (),
    hf_label: str = "",
    baseline_label: str = "",
    conserver_label: str = "",
) -> str:
    """Formats a two-table demo report placing Pretrained HF, Matched Baseline, and Conserver side by side."""
    del_unused = (pretrained_header, pretrained_notes)
    _ = del_unused

    has_five_cols = any(
        isinstance(item, MetricRow) or len(item) >= 5 for item in metrics
    )
    resolved_hf_col = hf_label or _summarize_tier_column_header(
        profiles, "Open-Source HF", "Pretrained HF (Skipped)"
    )
    resolved_baseline_col = baseline_label or _summarize_tier_column_header(
        profiles, "Standard Baseline", "Standard Baseline (Matched Scale)"
    )
    resolved_conserver_col = conserver_label or _summarize_tier_column_header(
        profiles, "Conserver", "Conserver (Matched Scale)"
    )

    if has_five_cols:
        rows_5col: list[tuple[str, str, str, str, str]] = []
        for item in metrics:
            if isinstance(item, MetricRow):
                rows_5col.append((item.check, item.open_source_hf, item.scratch_baseline, item.conserver, item.target))
            elif len(item) >= 5:
                rows_5col.append((item[0], item[1], item[2], item[3], item[4]))
            elif len(item) == 4:
                rows_5col.append((item[0], "--", item[1], item[2], item[3]))
        metric_table = format_ascii_table(
            headers=("Check", resolved_hf_col, resolved_baseline_col, resolved_conserver_col, "Goal"),
            rows=rows_5col,
            alignments=("<", "<", "<", "<", "<"),
            indent="  ",
        )
        sec1_header = (
            f"  1. Side-by-Side Comparison ({resolved_hf_col} | {resolved_baseline_col} | {resolved_conserver_col})"
        )
    else:
        rows_4col: list[tuple[str, str, str, str]] = [
            (item[0], item[1], item[2], item[3]) for item in metrics if not isinstance(item, MetricRow) and len(item) == 4
        ]
        metric_table = format_ascii_table(
            headers=("Check", resolved_baseline_col, resolved_conserver_col, "Goal"),
            rows=rows_4col,
            alignments=("<", "<", "<", "<"),
            indent="  ",
        )
        sec1_header = f"  1. Side-by-Side Comparison ({resolved_baseline_col} vs. {resolved_conserver_col})"

    lines = [
        "=" * 120,
        f"[{demo_num}] {title}",
        "-" * 120,
    ]
    if question:
        lines.append(
            textwrap.fill(question, width=120, initial_indent="  Question : ", subsequent_indent="             ")
        )
    elif subtitle:
        lines.append(
            textwrap.fill(subtitle, width=120, initial_indent="  Overview : ", subsequent_indent="             ")
        )
    if setup:
        lines.append(
            textwrap.fill(setup, width=120, initial_indent="  Setup    : ", subsequent_indent="             ")
        )
    lines.append("")
    lines.append(sec1_header)
    lines.append(metric_table)

    if profiles:
        lines.append("")
        lines.append(format_resource_comparison(profiles, resource_context, section_num=2))

    if os.environ.get("CONSERVER_SUITE_RUNNER") == "1":
        if profiles:
            lines.append(f"__CONSERVER_BASELINES__::{_summarize_scorecard_baselines(profiles)}")
        if headline:
            lines.append(f"__CONSERVER_HEADLINE__::{headline}")
    return "\n".join(lines)
