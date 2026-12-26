"""Parameter-matched standard baselines and controlled ablation helpers for `python/demos/`.

Each comparative demo (`01` through `13`) pairs `Conserver` against the standard architecture
commonly used in that domain under the exact same parameter budget, data stream, and evaluation
interface. Keeping those standard baselines here lets each demo script focus on its core
experiment while documenting in plain English what each baseline computes and why it struggles
when pushed beyond standard training assumptions.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver import (
    Conserver,
    ConserverConfig,
    RMSNorm,
    decompose_par_orth_2pass,
)
from demos.benchmark_metrics import (
    LlamaMHABaselineLM,
    StandardGQABaselineLM,
    materialize_conserver_ports_,
)

__all__ = (
    "BidirectionalD3PMBaseline",
    "DistanceOnlyEGNNBaseline",
    "GFlowNetPolicyArm",
    "LlamaLocalWindowBaseline",
    "LlamaMHABaselineLM",
    "LlamaSwiGLUMoEBaseline",
    "LoopedLlamaRoPEBaseline",
    "RMSNormVotingBaseline",
    "Standard1WLGCN",
    "StandardGQABaselineLM",
    "StandardMHAMergeBaseline",
    "SwiGLUAuxMoELayer",
    "UnconstrainedStepPRMBaseline",
    "UniformEulerFlowBaseline",
    "UniformFieldBaseline",
    "UniformTokenSequenceBaseline",
    "UnregularizedJEPABaseline",
    "apply_baseline_gauge_transform_",
    "apply_conserver_gauge_transform_",
    "build_twin_highway_conserver",
    "extract_aud_cells",
    "extract_img_cells",
    "extract_vid_cells",
    "measure_highway_extinction_and_orthogonality",
)


# ---------------------------------------------------------------------------
# Demo 01: Long-Horizon Context and Surprise Memory
# ---------------------------------------------------------------------------


class LlamaLocalWindowBaseline(LlamaMHABaselineLM):
    """Standard `Llama` causal language model with a local sliding window and fixed scalar sink.

    Represents a `StreamingLLM`-style local-window Transformer (`RMSNorm` + `BF16` `RoPE` +
    window `W` + one learned scalar sink logit per head). It struggles on long-horizon passkey
    retrieval and variable-context shifts because tokens older than `window` steps are evicted
    outright with no surprise-gated summary memory, and a fixed scalar sink bias does not
    automatically adjust as the active context horizon grows.
    """

    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        window: int = 16,
    ) -> None:
        super().__init__(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff)
        self.window = window
        self.sink_mu0 = nn.ParameterList(
            [nn.Parameter(torch.zeros(n_heads, dtype=torch.float32)) for _ in range(n_layers)]
        )

    def kv_cache_bytes(self, batch_size: int, seq_len: int, elem_bytes: int = 2) -> tuple[int, str]:
        """Returns the K+V cache byte footprint capped at the local sliding window length."""
        cached_tokens = min(seq_len, self.window)
        total_bytes = 2 * self.n_layers * batch_size * cached_tokens * self.d_model * elem_bytes
        return total_bytes, f"{self.n_layers}L Window-{self.window} K+V"

    def forward(self, ids: torch.Tensor, use_window: bool = True) -> tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        """Runs causal sliding-window attention and returns `(logits, final_layer_sink_mass)`."""
        batch_size, seq_len = ids.shape
        hidden = self.emb(ids).float()
        cos_table, sin_table = self.rope_cos_sin(ids)

        query_pos = torch.arange(seq_len, device=ids.device).unsqueeze(1)
        key_pos = torch.arange(seq_len, device=ids.device).unsqueeze(0)
        is_future = key_pos > query_pos
        is_outside_window = ((query_pos - key_pos) >= self.window) if use_window else False
        masked_positions = (is_future | is_outside_window).view(1, 1, seq_len, seq_len)

        attn_scale = 1.0 / math.sqrt(float(self.head_dim))
        last_layer_sink = torch.zeros((batch_size, seq_len), device=ids.device, dtype=torch.float32)

        for layer_idx in range(self.n_layers):
            query, key, value = self.project_qkv(layer_idx, hidden, cos_table, sin_table)
            attn_scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * attn_scale
            attn_scores = attn_scores.masked_fill(masked_positions, -1e9)

            sink_logit = self.sink_mu0[layer_idx].view(1, self.n_heads, 1, 1)
            sink_logit = sink_logit.expand(batch_size, self.n_heads, seq_len, 1)
            attn_probs = F.softmax(torch.cat([attn_scores, sink_logit], dim=-1), dim=-1)

            token_probs = attn_probs[..., :seq_len].to(value.dtype)
            context_heads = torch.matmul(token_probs, value)
            merged_heads = context_heads.transpose(1, 2).reshape(batch_size, seq_len, -1)
            hidden = hidden + self.o_projs[layer_idx](merged_heads).float()
            hidden = self.forward_swiglu_residual(layer_idx, hidden)
            last_layer_sink = attn_probs[..., seq_len].mean(dim=1)

        return self.forward_logits(hidden), last_layer_sink


# ---------------------------------------------------------------------------
# Demo 02: Tokenizer-Free Multimodal Backbone (Bytes, Vision, and SQL Tables)
# ---------------------------------------------------------------------------


class _PreLNEncoderBlock(nn.Module):
    """Standard Pre-RMSNorm multi-head self-attention and `GELU` MLP block with unit token weights.

    Treats every token in the sequence as carrying equal measure, which alters attention
    totals whenever a continuous region is split into finer patches or padded with imputed cells.
    """

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)
        self.norm2 = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, h: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        normed_h = self.norm1(h)
        attn_out, _ = self.attn(normed_h, normed_h, normed_h, attn_mask=attn_mask, need_weights=False)
        h = h + attn_out
        return h + self.ffn(self.norm2(h))


class UniformTokenSequenceBaseline(nn.Module):
    """Standard uniform-weight sequence encoder shared across patches, byte chunks, and SQL rows.

    Represents a conventional multimodal Transformer that flattens every modality into uniform
    tokens: unweighted image patches, `4`-byte average-pooled UTF-8 chunks, and zero-imputed
    SQL table cells. It struggles on the locked multimodal interface because subdividing one
    image patch into `2x2` sub-patches quadruples its vote in attention without an area-measure
    offset, `4`-byte pooling blurs fine character boundaries, and replacing `NULL` entries with
    `0.0` injects synthetic zero measurements rather than masking missing columns.
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 1,
        patch_dim: int = 48,
        table_dim: int = 12,
        vocab_size: int = 256,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.vocab_size = vocab_size
        self.byte_emb = nn.Embedding(vocab_size, d_model)
        self.patch_proj = nn.Linear(patch_dim, d_model, bias=False)
        self.patch_norm = RMSNorm(d_model)
        self.table_proj = nn.Sequential(
            nn.Linear(table_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.layers = nn.ModuleList(
            [_PreLNEncoderBlock(d_model=d_model, n_heads=n_heads) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def kv_cache_bytes(self, batch_size: int, seq_len: int, elem_bytes: int = 2) -> tuple[int, str]:
        """Returns the full-sequence multi-head K+V cache byte footprint."""
        total_bytes = 2 * self.n_layers * batch_size * seq_len * self.d_model * elem_bytes
        return total_bytes, f"{self.n_layers}L MHA K+V"

    def _encode(self, h: torch.Tensor, causal: bool = False) -> torch.Tensor:
        """Runs the shared stack of uniform-weight Pre-LN self-attention blocks."""
        causal_mask: torch.Tensor | None = None
        if causal:
            num_tokens = h.size(1)
            causal_mask = torch.triu(
                torch.full((num_tokens, num_tokens), float("-inf"), device=h.device, dtype=h.dtype),
                diagonal=1,
            )
        for layer in self.layers:
            h = layer(h, attn_mask=causal_mask)
        return h

    def forward_patches(self, patches: torch.Tensor) -> torch.Tensor:
        """Encodes flattened image patches with equal per-patch weight and mean-pools across tokens."""
        patch_tokens = self.patch_norm(self.patch_proj(patches.float()))
        return self._encode(patch_tokens, causal=False).mean(dim=1)

    def forward_bytes(self, byte_ids: torch.Tensor, chunk: int = 4) -> torch.Tensor:
        """Pools raw UTF-8 bytes into fixed `chunk`-byte averages, encodes causally, and upsamples."""
        batch_size, total_bytes = byte_ids.shape
        num_chunks = total_bytes // chunk
        byte_vectors = self.byte_emb(byte_ids).float()
        coarse_chunks = byte_vectors.view(batch_size, num_chunks, chunk, self.d_model).mean(dim=2)
        encoded_chunks = self._encode(coarse_chunks, causal=True)
        upsampled_bytes = encoded_chunks.repeat_interleave(chunk, dim=1)
        return self.head(self.norm(upsampled_bytes))

    def forward_table(self, rows: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Replaces missing SQL `NULL` entries with `0.0` before running bidirectional self-attention."""
        rows_fp32 = rows.float()
        zero_imputed_rows = torch.where(mask.unsqueeze(-1), rows_fp32, torch.zeros_like(rows_fp32))
        encoded_rows = self._encode(self.table_proj(zero_imputed_rows), causal=False)
        return self.head(self.norm(encoded_rows))


# ---------------------------------------------------------------------------
# Demo 03: Molecular Graphs and Chiral 3D Protein Coordinates
# ---------------------------------------------------------------------------


class Standard1WLGCN(nn.Module):
    """Standard `1-WL` message-passing Graph Convolutional Network with per-node MLPs.

    Represents a symmetric degree-normalized `GCN` where each layer averages immediate neighbor
    features (`D^{-1/2} (A + I) D^{-1/2} H`) and applies a node-wise MLP. It struggles on ring
    isomers such as Decalin (two fused `6`-rings) versus Bicyclopentyl (two linked `5`-rings)
    because every atom shares the exact same local degree tree, making `1`-hop neighborhood
    averaging blind to cycle length at any depth.
    """

    def __init__(self, vocab_size: int = 32, d_model: int = 96, n_layers: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model)
        self.neigh_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])
        self.node_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, 3 * d_model, bias=False),
                    nn.SiLU(),
                    nn.Linear(3 * d_model, d_model, bias=False),
                )
                for _ in range(n_layers)
            ]
        )
        for neigh_proj in self.neigh_projs:
            nn.init.orthogonal_(neigh_proj.weight)
        self.head = nn.Linear(d_model, 2)

    def kv_cache_bytes(self, batch_size: int, seq_len: int, elem_bytes: int = 2) -> tuple[int, str]:
        """Returns the dense normalized adjacency matrix plus node state memory footprint."""
        adj_bytes = batch_size * seq_len * seq_len * 4
        node_bytes = batch_size * seq_len * self.d_model * elem_bytes
        return adj_bytes + node_bytes, "norm_adj+node_h"

    @staticmethod
    def _norm_adj(edge_index: torch.Tensor, batch_size: int, n_nodes: int, dev: torch.device) -> torch.Tensor:
        """Builds symmetric degree-normalized adjacency `D^{-1/2} (A + I) D^{-1/2}` per batch item."""
        batched_edges = (
            edge_index.unsqueeze(0).expand(batch_size, -1, -1) if edge_index.ndim == 2 else edge_index
        )
        identity = torch.eye(n_nodes, device=dev, dtype=torch.float32)
        self_loops = identity.unsqueeze(0).expand(batch_size, -1, -1).clone()

        batch_offsets = (torch.arange(batch_size, device=dev, dtype=torch.long) * (n_nodes * n_nodes)).unsqueeze(1)
        flat_edge_indices = (batch_offsets + batched_edges[:, 0] * n_nodes + batched_edges[:, 1]).reshape(-1)
        edge_ones = torch.ones_like(flat_edge_indices, dtype=torch.float32)

        adjacency = (
            self_loops.reshape(-1)
            .index_add(0, flat_edge_indices, edge_ones)
            .view(batch_size, n_nodes, n_nodes)
            .clamp_max(1.0)
        )
        inv_sqrt_deg = adjacency.sum(dim=-1).clamp_min(1.0).rsqrt()
        return inv_sqrt_deg.unsqueeze(2) * adjacency * inv_sqrt_deg.unsqueeze(1)

    def forward(self, ids: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Runs message-passing layers over `edge_index` and mean-pools node features to graph logits."""
        node_states = self.emb(ids).float()
        norm_adjacency = self._norm_adj(edge_index, ids.size(0), ids.size(1), ids.device)
        for neigh_proj, node_mlp in zip(self.neigh_projs, self.node_mlps):
            proj_dtype = neigh_proj.weight.dtype
            neighbor_sum = torch.bmm(norm_adjacency, node_states).to(proj_dtype)
            aggregated = torch.tanh(neigh_proj(neighbor_sum).float())
            node_states = node_states + node_mlp(aggregated.to(proj_dtype)).float()
        return self.head(node_states.mean(dim=1))


class DistanceOnlyEGNNBaseline(nn.Module):
    """Standard pairwise-distance `3D` geometric graph network (`O(3)`-invariant edge MLPs).

    Represents an `EGNN`-style molecular encoder driven purely by amino-acid embeddings and
    all-pairs squared Euclidean distances `||x_i - x_j||^2`. While pairwise distances stay
    unchanged under `+500` Angstrom coordinate shifts and rigid `3D` rotations, they also stay
    unchanged under mirror reflections, leaving this baseline completely blind to L- versus
    D-enantiomer handedness (chirality) while materializing dense `O(N^2)` pair features.
    """

    def __init__(self, vocab_size: int = 24, d_model: int = 64, n_layers: int = 3) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.aa_emb = nn.Embedding(vocab_size, d_model)
        self.edge_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * d_model + 1, 2 * d_model),
                    nn.SiLU(),
                    nn.Linear(2 * d_model, d_model),
                )
                for _ in range(n_layers)
            ]
        )
        self.head = nn.Linear(d_model, 2)

    def kv_cache_bytes(self, batch_size: int, seq_len: int, elem_bytes: int = 2) -> tuple[int, str]:
        """Returns the memory footprint of the dense `N x N` pairwise edge feature tensor."""
        pair_bytes = batch_size * seq_len * seq_len * (2 * self.d_model + 1) * elem_bytes
        return pair_bytes, "dense O(N^2) edges"

    def readout(self, aa: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Computes pooled graph embeddings from residue IDs and pairwise squared `3D` distances."""
        node_states = self.aa_emb(aa).float()
        num_residues = node_states.size(1)
        sq_distances = torch.cdist(coords.float(), coords.float(), p=2.0).pow(2).unsqueeze(-1)
        for edge_mlp in self.edge_mlps:
            src_states = node_states.unsqueeze(2).expand(-1, -1, num_residues, -1)
            dst_states = node_states.unsqueeze(1).expand(-1, num_residues, -1, -1)
            pair_features = torch.cat([src_states, dst_states, sq_distances], dim=-1)
            node_states = node_states + edge_mlp(pair_features).mean(dim=2)
        return node_states.mean(dim=1)

    def forward(self, aa: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Predicts enantiomer class logits from pooled pairwise-distance residue features."""
        return self.head(self.readout(aa, coords))


# ---------------------------------------------------------------------------
# Demo 06: Hardware Precision, Activation Outliers, and 4-Bit MoE Serving
# ---------------------------------------------------------------------------


class SwiGLUAuxMoELayer(nn.Module):
    """Standard top-`k` sparse MoE layer with unbounded `SwiGLU` experts and auxiliary loss.

    Represents a `Mixtral`/`Switch`-style sparse feed-forward layer combining `SiLU(gate) * up`
    expert MLPs with a differentiable load-balancing penalty. It struggles under `INT4`
    quantization, `FP16` bursts, and skewed domain mixtures because multiplying two unbounded
    linear branches produces heavy-tailed activation spikes that stretch quantization scales,
    while the auxiliary balancing term penalizes natural expert specialization on rare domains.
    """

    def __init__(self, d_model: int = 64, d_exp: int = 128, num_experts: int = 4, top_k: int = 2) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.d_model = d_model
        self.router = nn.Linear(d_model, num_experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        init_std = 1.0 / math.sqrt(float(d_model))
        self.w_gate = nn.Parameter(torch.randn(num_experts, d_exp, d_model) * init_std)
        self.w_up = nn.Parameter(torch.randn(num_experts, d_exp, d_model) * init_std)
        self.w_down = nn.Parameter(torch.randn(num_experts, d_model, d_exp) * init_std)

    def pre_down_activations(self, x: torch.Tensor) -> torch.Tensor:
        """Returns the unbounded `SiLU(gate) * up` expert activations prior to `w_down`."""
        flat_tokens = x.reshape(-1, self.d_model).float()
        gate_pre = torch.einsum("nd,efd->nef", flat_tokens, self.w_gate.float())
        up_pre = torch.einsum("nd,efd->nef", flat_tokens, self.w_up.float())
        return F.silu(gate_pre) * up_pre

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Routes tokens to top-`k` `SwiGLU` experts and returns `(output, aux_balance_loss)`."""
        flat_tokens = x.reshape(-1, self.d_model)
        router_logits = self.router(flat_tokens.to(self.router.weight.dtype)).float()
        router_probs = F.softmax(router_logits, dim=-1)

        top_weights, top_indices = torch.topk(router_probs, self.top_k, dim=-1)
        top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        routing_gates = torch.zeros_like(router_probs).scatter_add_(1, top_indices, top_weights)

        dispatch_fraction = F.one_hot(top_indices, self.num_experts).float().mean(dim=(0, 1))
        aux_loss = float(self.num_experts) * (dispatch_fraction * router_probs.mean(dim=0)).sum()

        compute_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else self.w_gate.dtype
        tokens_cast = flat_tokens.to(compute_dtype)
        gate_pre = torch.einsum("nd,efd->nef", tokens_cast, self.w_gate.to(compute_dtype))
        up_pre = torch.einsum("nd,efd->nef", tokens_cast, self.w_up.to(compute_dtype))
        weighted_expert_act = (F.silu(gate_pre) * up_pre) * routing_gates.to(compute_dtype).unsqueeze(-1)
        merged_out = torch.einsum("nef,edf->nd", weighted_expert_act, self.w_down.to(compute_dtype))
        return merged_out.view_as(x), aux_loss


class LlamaSwiGLUMoEBaseline(LlamaMHABaselineLM):
    """Standard `Llama` causal language model with `SwiGLUAuxMoELayer` feed-forward blocks.

    Pairs standard `RoPE` multi-head causal attention and unguarded Euclidean residual additions
    with unbounded `SwiGLU` sparse experts, exposing both low-precision activation outliers and
    auxiliary-loss interference on skewed multi-domain corpora.
    """

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_exp: int = 128,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_exp,
            emb_std=0.05,
            ffn_builder=lambda: SwiGLUAuxMoELayer(d_model=d_model, d_exp=d_exp, num_experts=4, top_k=2),
        )

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        """Runs causal attention + sparse MoE layers and returns `(logits, total_aux_loss)`."""
        hidden = self.emb(ids).float()
        cos_table, sin_table = self.rope_cos_sin(ids)
        total_aux_loss = torch.zeros((), device=ids.device, dtype=torch.float32)
        assert self.custom_ffns is not None
        for layer_idx in range(self.n_layers):
            hidden = self.forward_mha_residual(layer_idx, hidden, cos_table, sin_table)
            moe_out, layer_aux = self.custom_ffns[layer_idx](self.ffn_norms[layer_idx](hidden))
            hidden = hidden + moe_out.float()
            total_aux_loss = total_aux_loss + layer_aux
        return self.forward_logits(hidden), total_aux_loss


# ---------------------------------------------------------------------------
# Demo 07: Single-Pass Calibrated Abstention vs. Multi-Pass Dropout Voting
# ---------------------------------------------------------------------------


class RMSNormVotingBaseline(LlamaMHABaselineLM):
    """Standard `RMSNorm` + unit-sum `Softmax` causal model with `k`-pass MC-dropout voting.

    Represents the common practice of estimating uncertainty on a standard causal LM by running
    `vote_samples` stochastic dropout passes and averaging their output probabilities. It
    struggles on empty-sensor noise and unanswerable `SQuAD v2` questions because `RMSNorm`
    rescales near-zero noise inputs up to full unit-sphere norm, unit-sum `Softmax` must place
    `100%` of its probability mass onto vocabulary tokens with no calibrated abstention channel,
    and multi-pass voting multiplies inference cost by `vote_samples`.
    """

    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        vote_samples: int = 5,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            norm_eps=1e-6,
            cache_label=f"{n_layers}L MHA K+V (x{vote_samples} vote passes)",
        )
        self.vote_samples = vote_samples

    def forward_once(self, ids: torch.Tensor, mc_dropout: bool = False) -> torch.Tensor:
        """Executes a single causal pass, optionally injecting embedding dropout noise."""
        dropout_rate = 0.15 if mc_dropout else 0.0
        return self.forward(ids, emb_dropout=dropout_rate)

    def vote_predict(self, ids: torch.Tensor) -> torch.Tensor:
        """Averages token `Softmax` probabilities across `vote_samples` stochastic passes."""
        sample_probs = [
            F.softmax(self.forward_once(ids, mc_dropout=True), dim=-1)
            for _ in range(self.vote_samples)
        ]
        return torch.stack(sample_probs, dim=0).mean(dim=0)


# ---------------------------------------------------------------------------
# Demo 08: Loop-Immune RL Credit Assignment and DAG GFlowNet Sampling
# ---------------------------------------------------------------------------


class _LlamaStepBackbone(nn.Module):
    """Per-state `4`-layer `RMSNorm` + `MHA` + `SwiGLU` encoder for GPU-scale `Step-PRM` runs.

    Encodes each reasoning step vector independently with matched parameter capacity before
    the transition MLP scores adjacent state pairs `(z_t, z_{t+1})`.
    """

    def __init__(self, d_model: int, n_heads: int, n_layers: int, d_ff: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "an": RMSNorm(d_model),
                        "wq": nn.Linear(d_model, d_model, bias=False),
                        "wk": nn.Linear(d_model, d_model, bias=False),
                        "wv": nn.Linear(d_model, d_model, bias=False),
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
        self.out_norm = RMSNorm(d_model)

    def forward(self, h_steps: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = h_steps.shape
        state_tokens = h_steps.reshape(batch_size * seq_len, 1, self.d_model)
        num_states = state_tokens.size(0)
        attn_scale = 1.0 / math.sqrt(float(self.head_dim))

        for block in self.layers:
            attn_in = block["an"](state_tokens).to(block["wq"].weight.dtype)
            query = block["wq"](attn_in).view(num_states, 1, self.n_heads, self.head_dim).transpose(1, 2)
            key = block["wk"](attn_in).view(num_states, 1, self.n_heads, self.head_dim).transpose(1, 2)
            value = block["wv"](attn_in).view(num_states, 1, self.n_heads, self.head_dim).transpose(1, 2)
            attn_out = (
                F.scaled_dot_product_attention(query, key, value, scale=attn_scale)
                .transpose(1, 2)
                .reshape(num_states, 1, self.d_model)
            )
            state_tokens = state_tokens + block["wo"](attn_out).float()

            ffn_in = block["fn"](state_tokens).to(block["wg"].weight.dtype)
            ffn_gated = F.silu(block["wg"](ffn_in)) * block["wu"](ffn_in)
            state_tokens = state_tokens + block["wd"](ffn_gated).float()

        return self.out_norm(state_tokens).float().view(batch_size, seq_len, self.d_model)


class UnconstrainedStepPRMBaseline(nn.Module):
    """Standard transition-classifier Process Reward Model `r_t = MLP([z_t, z_{t+1}])`.

    Represents a direct step-reward model that scores state pairs `(z_t, z_{t+1})` with an
    unconstrained MLP rather than taking telescoping differences `Phi(z_{t+1}) - Phi(z_t)` of a
    scalar state potential. It struggles on reasoning chains containing algebraic paraphrase
    loops (`s_0 -> s_1 -> s_2 -> s_3 -> s_0`) because arbitrary transition scores need not sum
    to zero around a closed cycle, leaving positive-reward loops open to reward hacking.
    """

    def __init__(self, d_model: int = 64, use_backbone: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.encoder: nn.Module | None = (
            _LlamaStepBackbone(d_model=d_model, n_heads=8, n_layers=4, d_ff=1504) if use_backbone else None
        )
        self.net = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.SiLU(), nn.Linear(d_model, 1))

    def kv_cache_bytes(self, batch_size: int, _seq_len: int, _elem_bytes: int = 2) -> tuple[int, str]:
        """Returns the single-step previous-state vector memory needed during rollout scoring."""
        return batch_size * self.d_model * 4, "prev vector z_t"

    def step_rewards(self, h_traj: torch.Tensor) -> torch.Tensor:
        """Scores every adjacent transition `(z_t, z_{t+1})` along a trajectory `h_traj`."""
        encoded_states = self.encoder(h_traj) if self.encoder is not None else h_traj
        net_dtype = self.net[0].weight.dtype
        transition_pairs = torch.cat([encoded_states[:, :-1, :], encoded_states[:, 1:, :]], dim=-1).to(net_dtype)
        return self.net(transition_pairs).float().squeeze(-1)


class GFlowNetPolicyArm(nn.Module):
    """Context-conditioned `GFlowNet` trajectory policy with optional explicit `log Z` parameter.

    Compares standard trajectory balance with a learned scalar partition parameter
    (`use_explicit_logz=True`) against `Z`-free pairwise `VarGrad` cancellation
    (`use_explicit_logz=False`). When `use_explicit_logz=True`, a single scalar `log_z` must
    chase context-dependent shifts in total reward mass across prompts, slowing convergence on
    merging sequence DAGs relative to within-context pairwise cancellation.
    """

    def __init__(self, d_ctx: int, n_trajs: int, use_explicit_logz: bool, hidden_dim: int = 64) -> None:
        super().__init__()
        self.use_explicit_logz = use_explicit_logz
        self.policy = nn.Sequential(nn.Linear(d_ctx, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, n_trajs))
        nn.init.zeros_(self.policy[2].weight)
        nn.init.zeros_(self.policy[2].bias)
        self.log_z = nn.Parameter(torch.zeros(1)) if use_explicit_logz else None

    def kv_cache_bytes(self, batch_size: int, _seq_len: int, _elem_bytes: int = 2) -> tuple[int, str]:
        """Returns per-trajectory forward log-probability state bytes (plus `log_Z` if explicit)."""
        if self.use_explicit_logz:
            return batch_size * 4 + 4, "traj log_pf + log_Z"
        return batch_size * 4, "traj log_pf (Z-free)"

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        """Maps context vector `ctx` to unnormalized trajectory logits."""
        return self.policy(ctx)


# ---------------------------------------------------------------------------
# Demo 09: Checkpoint Growth and Multi-Worker Weight Merging
# ---------------------------------------------------------------------------


class StandardMHAMergeBaseline(LlamaMHABaselineLM):
    """Standard `Llama` MHA causal language model for checkpoint growth and worker merging.

    Represents conventional `Net2WiderNet` width doubling, noisy sparse MoE upcycling, and
    naive coordinate-wise `50/50` checkpoint averaging. It struggles at both transitions:
    injecting unconstrained Gaussian symmetry-breaking noise perturbs output logits immediately
    upon widening or MoE splitting, and raw parameter averaging collapses whenever two workers
    express the same function in different head-rotation or FFN-permutation gauges.
    """

    def __init__(
        self,
        vocab_size: int = 128,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 128,
    ) -> None:
        super().__init__(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff)

    @torch.no_grad()
    def naive_noisy_widen_2x(
        self, noise_std: float = 0.04, gen: torch.Generator | None = None
    ) -> "StandardMHAMergeBaseline":
        """Doubles width via `Net2WiderNet` replication plus Gaussian symmetry-breaking noise."""
        device = self.emb.weight.device
        widened = StandardMHAMergeBaseline(
            self.vocab_size, 2 * self.d_model, 2 * self.n_heads, self.n_layers, 2 * self.d_ff
        ).to(device)
        inv_sqrt2 = 1.0 / math.sqrt(2.0)

        scaled_emb = inv_sqrt2 * self.emb.weight.data
        widened.emb.weight.data.copy_(torch.cat([scaled_emb, scaled_emb], dim=1))
        assert widened.final_norm.weight is not None and self.final_norm.weight is not None
        widened.final_norm.weight.data.copy_(
            torch.cat([self.final_norm.weight.data, self.final_norm.weight.data], dim=0)
        )

        for layer_idx in range(self.n_layers):
            widened.attn_norms[layer_idx].weight.data.copy_(
                torch.cat([self.attn_norms[layer_idx].weight.data, self.attn_norms[layer_idx].weight.data], dim=0)
            )
            widened.ffn_norms[layer_idx].weight.data.copy_(
                torch.cat([self.ffn_norms[layer_idx].weight.data, self.ffn_norms[layer_idx].weight.data], dim=0)
            )
            replicated_projs = (
                (self.q_projs[layer_idx], widened.q_projs[layer_idx]),
                (self.k_projs[layer_idx], widened.k_projs[layer_idx]),
                (self.v_projs[layer_idx], widened.v_projs[layer_idx]),
                (self.gate_projs[layer_idx], widened.gate_projs[layer_idx]),
                (self.up_projs[layer_idx], widened.up_projs[layer_idx]),
            )
            for src_proj, dst_proj in replicated_projs:
                dst_proj.weight.data.copy_(0.5 * src_proj.weight.data.repeat(2, 2))

            wo_duplicated = (0.5 * inv_sqrt2) * self.o_projs[layer_idx].weight.data.repeat(2, 2)
            wo_noise = torch.randn(wo_duplicated.shape, generator=gen, device=device, dtype=wo_duplicated.dtype)
            widened.o_projs[layer_idx].weight.data.copy_(wo_duplicated + noise_std * wo_noise)

            wd_duplicated = (0.5 * inv_sqrt2) * self.down_projs[layer_idx].weight.data.repeat(2, 2)
            wd_noise = torch.randn(wd_duplicated.shape, generator=gen, device=device, dtype=wd_duplicated.dtype)
            widened.down_projs[layer_idx].weight.data.copy_(wd_duplicated + noise_std * wd_noise)

        head_duplicated = 0.5 * torch.cat([self.lm_head.weight.data, self.lm_head.weight.data], dim=1)
        head_noise = torch.randn(head_duplicated.shape, generator=gen, device=device, dtype=head_duplicated.dtype)
        widened.lm_head.weight.data.copy_(head_duplicated + noise_std * head_noise)
        return widened

    @torch.no_grad()
    def forward_noisy_moe_split(
        self,
        ids: torch.Tensor,
        num_experts: int = 4,
        top_k: int = 2,
        noise_std: float = 0.04,
        gen: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Evaluates dense-to-MoE upcycling when replicated experts receive Gaussian noise."""
        device = ids.device
        hidden = self.emb(ids).float()
        cos_table, sin_table = self.rope_cos_sin(ids)
        for layer_idx in range(self.n_layers):
            hidden = self.forward_mha_residual(layer_idx, hidden, cos_table, sin_table)
            normed_ffn = self.ffn_norms[layer_idx](hidden).float()
            gate_dtype = self.gate_projs[layer_idx].weight.dtype
            up_dtype = self.up_projs[layer_idx].weight.dtype
            ffn_act = (
                F.silu(self.gate_projs[layer_idx](normed_ffn.to(gate_dtype)).float())
                * self.up_projs[layer_idx](normed_ffn.to(up_dtype)).float()
            )
            expert_down = self.down_projs[layer_idx].weight.data.float().unsqueeze(0).repeat(num_experts, 1, 1)
            expert_noise = torch.randn(expert_down.shape, generator=gen, device=device, dtype=expert_down.dtype)
            expert_down = expert_down + noise_std * expert_noise
            routed_sum = torch.einsum("btf,ekf->ebtk", ffn_act, expert_down)[:top_k].mean(dim=0)
            hidden = hidden + routed_sum
        return self.forward_logits(hidden)


@torch.no_grad()
def apply_baseline_gauge_transform_(
    model: StandardMHAMergeBaseline, gen: torch.Generator | None = None
) -> None:
    """Applies an exact function-preserving head rotation and FFN channel permutation in place.

    Rotates each attention head's `(V, O)` pair by a shared orthogonal matrix and permutes plus
    sign-flips `(Gate, Up, Down)` FFN channels. The transformed `StandardMHAMergeBaseline`
    produces identical outputs on every input, yet naive `50/50` weight averaging with the
    untransformed checkpoint suffers destructive interference across mismatched coordinates.
    """
    num_heads = model.n_heads
    head_dim = model.head_dim
    d_model = model.d_model
    d_ff = model.d_ff
    device = model.emb.weight.device

    for layer_idx in range(model.n_layers):
        head_rotations = torch.stack(
            [torch.linalg.qr(torch.randn(head_dim, head_dim, generator=gen, device=device))[0] for _ in range(num_heads)],
            dim=0,
        )
        v_heads = model.v_projs[layer_idx].weight.data.float().view(num_heads, head_dim, d_model)
        o_heads = model.o_projs[layer_idx].weight.data.float().view(d_model, num_heads, head_dim).permute(1, 0, 2)
        rotated_v = torch.bmm(head_rotations, v_heads).reshape(num_heads * head_dim, d_model)
        rotated_o = torch.bmm(o_heads, head_rotations.transpose(1, 2)).permute(1, 0, 2).reshape(d_model, num_heads * head_dim)
        model.v_projs[layer_idx].weight.data.copy_(rotated_v)
        model.o_projs[layer_idx].weight.data.copy_(rotated_o)

        channel_perm = torch.randperm(d_ff, generator=gen, device=device)
        up_dtype = model.up_projs[layer_idx].weight.dtype
        channel_signs = torch.where(
            torch.rand(d_ff, generator=gen, device=device) > 0.5, 1.0, -1.0
        ).to(up_dtype)
        model.gate_projs[layer_idx].weight.data.copy_(model.gate_projs[layer_idx].weight.data[channel_perm])
        model.up_projs[layer_idx].weight.data.copy_(
            model.up_projs[layer_idx].weight.data[channel_perm] * channel_signs.unsqueeze(1)
        )
        model.down_projs[layer_idx].weight.data.copy_(
            model.down_projs[layer_idx].weight.data[:, channel_perm] * channel_signs.unsqueeze(0)
        )


@torch.no_grad()
def apply_conserver_gauge_transform_(model: Conserver, gen: torch.Generator | None = None) -> None:
    """Applies the matching exact function-preserving head and FFN gauge transform to `Conserver`.

    Rotates coupled `(v_up, o_proj)` head frames and permutes plus sign-flips `(w_gate, w_up,
    w_down)` FFN channels in place (clearing cached Stiefel projections) so Demo 09 can test
    gauge-aligned `OrthoMerge` against naive Euclidean weight averaging on identical symmetries.
    """
    materialize_conserver_ports_(model)
    for block in model.blocks:
        attn, ffn = block.attn, block.ffn
        num_heads = attn.n_heads
        head_dim = attn.head_dim
        d_model = attn.d_model
        kv_rank = attn.kv_rank
        device = attn.v_up.weight.device

        head_rotations = torch.stack(
            [torch.linalg.qr(torch.randn(head_dim, head_dim, generator=gen, device=device))[0] for _ in range(num_heads)],
            dim=0,
        )
        v_heads = attn.v_up.weight.data.float().view(num_heads, head_dim, kv_rank)
        o_heads = attn.o_proj.weight.data.float().view(d_model, num_heads, head_dim).permute(1, 0, 2)
        rotated_v = torch.bmm(head_rotations, v_heads).reshape(num_heads * head_dim, kv_rank)
        rotated_o = torch.bmm(o_heads, head_rotations.transpose(1, 2)).permute(1, 0, 2).reshape(d_model, num_heads * head_dim)
        attn.v_up.weight.data.copy_(rotated_v)
        attn.o_proj.weight.data.copy_(rotated_o)
        attn.v_up.invalidate_cache()
        attn.o_proj.invalidate_cache()

        d_ff = ffn.d_ff
        channel_perm = torch.randperm(d_ff, generator=gen, device=device)
        channel_signs = torch.where(torch.rand(d_ff, generator=gen, device=device) > 0.5, 1.0, -1.0)
        ffn.w_gate.weight.data.copy_(ffn.w_gate.weight.data.index_select(0, channel_perm))
        ffn.w_up.weight.data.copy_(ffn.w_up.weight.data.index_select(0, channel_perm) * channel_signs.unsqueeze(1))
        ffn.w_down.weight.data.copy_(ffn.w_down.weight.data.index_select(1, channel_perm) * channel_signs.unsqueeze(0))
        ffn.w_gate.invalidate_cache()
        ffn.w_up.invalidate_cache()
        ffn.w_down.invalidate_cache()


# ---------------------------------------------------------------------------
# Demo 10: Drift-Free World Models and Adaptive Flow Samplers
# ---------------------------------------------------------------------------


class UnregularizedJEPABaseline(nn.Module):
    """Standard teacher-free `MLP-JEPA` world model without volume-conservation guards.

    Pairs an observation encoder (either a `12`-layer Vision Transformer on `4x4` RGB patches or
    a `2`-layer state MLP) with an unconstrained action-conditioned MLP predictor
    `z_{t+1} = MLP([z_t, a_t])`. Without an EMA target network or a `Liouville` volume guard,
    it struggles in two ways: the encoder can trivially shrink prediction error by collapsing
    distinct observations toward a constant vector, and unguarded MLP transitions let latent
    norms drift unchecked across multi-step rollouts.
    """

    def __init__(
        self,
        d_model: int = 32,
        n_actions: int = 8,
        deep_visual: bool = False,
        obs_dim: int = 48,
        n_layers: int = 12,
        n_heads: int = 6,
        d_ff: int = 1528,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.deep_visual = bool(deep_visual)
        if self.deep_visual:
            self.patch_proj = nn.Linear(48, self.d_model)
            self.pos_emb = nn.Parameter(torch.zeros(1, 16, self.d_model))
            self.layers = nn.ModuleList(
                [
                    nn.TransformerEncoderLayer(
                        d_model=self.d_model,
                        nhead=n_heads,
                        dim_feedforward=d_ff,
                        dropout=0.0,
                        batch_first=True,
                    )
                    for _ in range(n_layers)
                ]
            )
            self.proj_head = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.SiLU(),
                nn.Linear(self.d_model, self.d_model),
            )
            predictor_hidden = self.d_model
        else:
            self.enc = nn.Sequential(
                nn.Linear(obs_dim, self.d_model),
                nn.SiLU(),
                nn.Linear(self.d_model, self.d_model),
            )
            predictor_hidden = max(16, self.d_model // 2)
        self.act_emb = nn.Embedding(n_actions, self.d_model)
        self.pred = nn.Sequential(
            nn.Linear(2 * self.d_model, predictor_hidden),
            nn.SiLU(),
            nn.Linear(predictor_hidden, self.d_model),
        )

    def kv_cache_bytes(self, batch_size: int, _seq_len: int, _elem_bytes: int = 2) -> tuple[int, str]:
        """Returns the single-vector `FP32` latent world state byte footprint."""
        return batch_size * self.d_model * 4, "MLP latent z_t"

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encodes raw vector states or `16x16` RGB crops (`16` patches of `4x4x3`) into `z_t`."""
        if not self.deep_visual:
            enc_dtype = self.enc[0].weight.dtype
            return self.enc(obs.to(enc_dtype)).float()
        batch_size = obs.shape[0]
        patch_dtype = self.patch_proj.weight.dtype
        patches = obs.to(patch_dtype).view(batch_size, 3, 4, 4, 4, 4)
        patches = patches.permute(0, 2, 4, 1, 3, 5).reshape(batch_size, 16, 48)
        hidden = self.patch_proj(patches) + self.pos_emb.to(patch_dtype)
        for layer in self.layers:
            hidden = layer(hidden)
        return self.proj_head(hidden.mean(dim=1)).float()

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Iterates the unconstrained MLP latent predictor across an action sequence."""
        first_linear: nn.Linear = self.pred[0]  # type: ignore[assignment]
        pred_dtype = first_linear.weight.dtype
        latent = z0
        for step_idx in range(actions.size(1)):
            action_vec = self.act_emb(actions[:, step_idx]).to(pred_dtype)
            latent = self.pred(torch.cat([latent.to(pred_dtype), action_vec], dim=-1)).float()
        return latent

    def forward(self, obs_t: torch.Tensor, obs_next: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Computes unregularized `1`-step latent prediction MSE without stop-gradient or volume guard."""
        z_curr = self.encode(obs_t)
        z_next = self.encode(obs_next)
        first_linear: nn.Linear = self.pred[0]  # type: ignore[assignment]
        pred_dtype = first_linear.weight.dtype
        pred_input = torch.cat([z_curr.to(pred_dtype), self.act_emb(act).to(pred_dtype)], dim=-1)
        z_pred = self.pred(pred_input).float()
        return (z_pred - z_next).pow(2).mean()


class UniformEulerFlowBaseline(nn.Module):
    """Standard conditional flow-matching velocity MLP with fixed uniform `Euler` steps.

    Integrates `dx/dt = v(cond, x_t, t)` from `t = 0` to `t = 1` using `steps` equal time
    increments `dt = 1 / steps`. Under tight few-step budgets (`2` NFE), fixed uniform step
    placement struggles on curved transport trajectories because it cannot take long steps
    across straight segments or concentrate evaluations where velocity direction bends.
    """

    def __init__(self, d_model: int = 64, hidden_dim: int | None = None) -> None:
        super().__init__()
        self.d_model = int(d_model)
        effective_hidden = (3 * self.d_model) // 2 if hidden_dim is None else int(hidden_dim)
        self.vel = nn.Sequential(
            nn.Linear(2 * d_model + 1, effective_hidden),
            nn.SiLU(),
            nn.Linear(effective_hidden, d_model),
        )

    def kv_cache_bytes(self, batch_size: int, seq_len: int, _elem_bytes: int = 2) -> tuple[int, str]:
        """Returns the `FP32` flow state tensor memory footprint during `Euler` integration."""
        return batch_size * seq_len * self.d_model * 4, "Euler state x_t"

    def velocity(self, cond_h: torch.Tensor, x_t: torch.Tensor, t_val: torch.Tensor) -> torch.Tensor:
        """Predicts instantaneous flow velocity `v(cond_h, x_t, t_val)`."""
        first_linear: nn.Linear = self.vel[0]  # type: ignore[assignment]
        vel_dtype = first_linear.weight.dtype
        vel_input = torch.cat([cond_h.to(vel_dtype), x_t.to(vel_dtype), t_val.to(vel_dtype)], dim=-1)
        return self.vel(vel_input).float()

    def sample_euler(
        self, cond_h: torch.Tensor, steps: int = 8, x_init: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Integrates from `x_init` (or unit Gaussian noise) to `t = 1` in `steps` uniform increments."""
        batch_size, num_tokens, dim = cond_h.shape
        if x_init is None:
            state = torch.randn((batch_size, num_tokens, dim), device=cond_h.device, dtype=torch.float32)
        else:
            state = x_init.to(device=cond_h.device, dtype=torch.float32).clone()

        step_size = 1.0 / float(steps)
        for step_idx in range(steps):
            time_grid = torch.full((batch_size, num_tokens, 1), step_idx * step_size, device=cond_h.device)
            state = state + step_size * self.velocity(cond_h, state, time_grid)
        return state


# ---------------------------------------------------------------------------
# Demo 11: Audio, Image, and Video Continuous-Field Invariance
# ---------------------------------------------------------------------------


class UniformFieldBaseline(nn.Module):
    """Standard uniform-weight Transformer encoder for audio frames, image patches, and video tubelets.

    Represents a conventional multimodal field encoder (`DistilHuBERT` / `ViT` / `VideoMAE`
    token-weighting pattern) where every input cell receives equal weight in self-attention and
    mean readout regardless of physical cell duration `dt`, area `dx * dy`, or spacetime volume
    `dt * dx * dy`. It struggles under sensor resampling and adaptive cell coalescing because
    subdividing or merging stationary regions changes their token count and shifts global
    attention mass.
    """

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_dim: int | None = None,
        num_classes: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        effective_ff = 3 * self.d_model if ff_dim is None else int(ff_dim)
        self.aud_proj = nn.Linear(32, self.d_model, bias=False)
        self.img_proj = nn.Linear(12, self.d_model, bias=False)
        self.vid_proj = nn.Linear(12, self.d_model, bias=False)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=self.d_model,
                    nhead=n_heads,
                    dim_feedforward=effective_ff,
                    dropout=0.0,
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.norm = RMSNorm(self.d_model)
        self.classifier = nn.Linear(self.d_model, num_classes, bias=False)

    def kv_cache_bytes(self, batch_size: int, seq_len: int, elem_bytes: int = 2) -> tuple[int, str]:
        """Returns the full-sequence multi-head K+V cache byte footprint."""
        total_bytes = 2 * self.n_layers * batch_size * seq_len * self.d_model * elem_bytes
        return total_bytes, f"{self.n_layers}L MHA K+V"

    def forward_features(self, tokens: torch.Tensor) -> torch.Tensor:
        """Encodes `tokens` with unweighted self-attention and unweighted mean pooling."""
        hidden = tokens
        for layer in self.layers:
            hidden = layer(hidden)
        return self.norm(hidden.mean(dim=1))

    def forward_audio_cells(self, cell_feats: torch.Tensor) -> torch.Tensor:
        """Projects `32`-sample audio waveform frames and encodes them with uniform token weight."""
        return self.forward_features(self.aud_proj(cell_feats))

    def forward_image_cells(self, cell_feats: torch.Tensor) -> torch.Tensor:
        """Projects `2x2` RGB image patch cells and encodes them with uniform token weight."""
        return self.forward_features(self.img_proj(cell_feats))

    def forward_video_cells(self, cell_feats: torch.Tensor) -> torch.Tensor:
        """Projects `1x2x2` RGB video tubelet cells and encodes them with uniform token weight."""
        return self.forward_features(self.vid_proj(cell_feats))


def extract_img_cells(img: torch.Tensor) -> torch.Tensor:
    """Pools `(B, 3, H, W)` images onto an `8x8` grid of `2x2` RGB cells `(B, 64, 12)` without area weights."""
    batch_size = img.shape[0]
    resized = F.interpolate(img, size=(16, 16), mode="area")
    return resized.view(batch_size, 3, 8, 2, 8, 2).permute(0, 2, 4, 1, 3, 5).reshape(batch_size, 64, 12)


def extract_aud_cells(aud: torch.Tensor) -> torch.Tensor:
    """Resamples `(B, 1, T)` audio waveforms into `32` uniform frames of `32` samples `(B, 32, 32)`."""
    batch_size = aud.shape[0]
    return F.interpolate(aud, size=32 * 32, mode="linear", align_corners=False).view(batch_size, 32, 32)


def extract_vid_cells(vid: torch.Tensor) -> torch.Tensor:
    """Pools `(B, 3, T, H, W)` video clips into `64` uniform `1x2x2` RGB tubelets `(B, 64, 12)`."""
    batch_size = vid.shape[0]
    resized = F.interpolate(vid, size=(4, 8, 8), mode="area")
    return resized.view(batch_size, 3, 4, 4, 2, 4, 2).permute(0, 2, 3, 5, 1, 4, 6).reshape(batch_size, 64, 12)


# ---------------------------------------------------------------------------
# Demo 12: FP32 Residual Highway vs. BF16 Accumulation Dead-Zone Ablation
# ---------------------------------------------------------------------------


def _bf16_tangent_pisplit(
    h_in: torch.Tensor,
    u_in: torch.Tensor,
    mu: float,
    tau: float,
) -> torch.Tensor:
    """Runs two-pass `PI-Split` and residual addition strictly in `BF16`.

    Simulates a standard pure-`BF16` residual stream where both orthogonal projection and
    `h + delta` round to `7` mantissa bits at every sublayer. Whenever a depth-scaled update
    falls below half a `BF16` unit in the last place (`|delta_i| < 2^-8 |h_i|`), `BF16`
    addition rounds `h_i + delta_i` back to `h_i` and silently discards the sublayer signal.
    """
    with torch.amp.autocast(device_type=h_in.device.type, enabled=False):
        carrier_bf16 = h_in.to(torch.bfloat16)
        branch_bf16 = u_in.to(torch.bfloat16)
        if mu <= 0.0:
            return (carrier_bf16 + branch_bf16).to(h_in.dtype)

        carrier_norm_sq = (carrier_bf16 * carrier_bf16).sum(dim=-1, keepdim=True).clamp_min(1e-6)
        coeff_pass1 = (carrier_bf16 * branch_bf16).sum(dim=-1, keepdim=True) / carrier_norm_sq
        residual_pass1 = branch_bf16 - coeff_pass1 * carrier_bf16
        coeff_pass2 = (carrier_bf16 * residual_pass1).sum(dim=-1, keepdim=True) / carrier_norm_sq

        u_perp = residual_pass1 - coeff_pass2 * carrier_bf16
        u_parallel = (coeff_pass1 + coeff_pass2) * carrier_bf16
        branch_norm_sq = (branch_bf16 * branch_bf16).sum(dim=-1, keepdim=True)
        inv_tau_sq = 1.0 / (tau * tau)
        effective_mu = (float(mu) / (1.0 + (branch_norm_sq / carrier_norm_sq) * inv_tau_sq)).to(torch.bfloat16)
        merged_delta = ((1.0 - effective_mu) * u_parallel + u_perp).to(torch.bfloat16)
        return (carrier_bf16 + merged_delta).to(h_in.dtype)


def _make_bf16_branch_merge(block: nn.Module):
    """Creates a block merge hook that truncates `PI-Split` and residual addition to `BF16`."""

    def _merge(
        h: torch.Tensor,
        u: torch.Tensor,
        mu: float,
        branch_scale: float,
        apply_dropout: bool = True,
    ) -> torch.Tensor:
        scaled_branch = (u * branch_scale) if branch_scale != 1.0 else u
        if apply_dropout:
            scaled_branch = block._apply_branch_dropout(scaled_branch)  # type: ignore[operator]
        return _bf16_tangent_pisplit(h, scaled_branch, mu=mu, tau=float(block.pi_tau))  # type: ignore[arg-type]

    return _merge


def _make_bf16_loop_retract(orig_retract):
    """Creates a loop-carrier retraction hook that quantizes loop boundary states to `BF16`."""

    def _bf16_retract(
        h_cur: torch.Tensor,
        h_prev_loop: torch.Tensor,
        anchor_ref: torch.Tensor,
        lp: int,
        compute_lambda: float,
        p_sink_accum: list[torch.Tensor],
        branch_scale: float = 1.0,
    ) -> torch.Tensor:
        retracted = orig_retract(
            h_cur.to(torch.bfloat16).float(),
            h_prev_loop.to(torch.bfloat16).float(),
            anchor_ref.to(torch.bfloat16).float(),
            lp,
            compute_lambda,
            p_sink_accum,
            branch_scale=branch_scale,
        )
        return retracted.to(torch.bfloat16).to(h_cur.dtype)

    return _bf16_retract


def _make_cpu_fp32_carrier_merge(orig_fp32_merge):
    """Quantizes sublayer outputs to `BF16` on CPU while keeping the residual carrier in `FP32`."""

    def _merge_fp32(
        h: torch.Tensor,
        u: torch.Tensor,
        mu: float,
        branch_scale: float,
        apply_dropout: bool = True,
    ) -> torch.Tensor:
        branch_bf16 = ((u * branch_scale) if branch_scale != 1.0 else u).to(torch.bfloat16)
        return orig_fp32_merge(h, branch_bf16.float(), mu=mu, branch_scale=1.0, apply_dropout=apply_dropout)

    return _merge_fp32


def build_twin_highway_conserver(
    cfg: ConserverConfig,
    bf16_highway: bool,
    attn_step_gain: float,
    ffn_step_gain: float,
    dev: torch.device,
) -> Conserver:
    """Builds matched twin `Conserver` models differing only in `BF16` vs. `FP32` residual accumulation.

    Both twins start from the exact same seed, `FP32` master weights, and `BF16` sublayer port
    outputs in the fine-refinement regime (`|u_i| < 2^-8 |h_i|`). Setting `bf16_highway=True`
    forces the residual highway and `PI-Split` merge into `BF16`, isolating stagnation caused
    purely by low-precision residual accumulation.
    """
    torch.manual_seed(42)
    model = Conserver(cfg)
    model.logit_scale = 20.0
    assert model.token_ingress is not None
    assert model.loop_norm is not None and model.loop_norm.weight is not None
    assert model.out_norm.weight is not None
    assert model.lm_head is not None

    # Place carrier RMS scale in the [1.0, 2.0) BF16 binade (ULP = 2^-7 ~= 0.0078) so depth-scaled
    # sublayer updates (|u_i| < 2^-8 |h_i|) probe the BF16 half-ULP rounding dead zone directly.
    emb_gen = torch.Generator().manual_seed(77)
    rademacher_signs = torch.where(
        torch.rand((cfg.vocab_size, cfg.d_model), generator=emb_gen) > 0.5, 1.0, -1.0
    )
    init_embed = 1.5 * rademacher_signs / math.sqrt(float(cfg.d_model))
    model.token_ingress.embed.weight.data.copy_(init_embed)
    model.token_ingress.embed.weight.requires_grad_(False)
    model.loop_norm.weight.data.fill_(1.5)
    model.loop_norm.weight.requires_grad_(False)
    model.out_norm.weight.requires_grad_(False)
    model.lm_head.weight.data.zero_()

    for block in model.blocks:
        for port in (block.attn.o_proj, block.ffn.w_down):
            port.stiefel = True
            port._stiefel_port = True
            port.gain.requires_grad_(False)
        block.attn.o_proj.gain.data.fill_(attn_step_gain)
        block.ffn.w_down.gain.data.fill_(ffn_step_gain)

    model = model.to(dev)

    if bf16_highway:
        for block in model.blocks:
            block._merge_branch = _make_bf16_branch_merge(block)  # type: ignore[method-assign]
        model._retract_loop_carrier = _make_bf16_loop_retract(model._retract_loop_carrier)  # type: ignore[method-assign]
    elif dev.type != "cuda":
        for block in model.blocks:
            block._merge_branch = _make_cpu_fp32_carrier_merge(block._merge_branch)  # type: ignore[method-assign]

    return model


def _make_highway_capture_spy(
    orig_merge,
    captured_pairs: list[tuple[torch.Tensor, torch.Tensor]],
):
    """Wraps a block's `_merge_branch` to record `(carrier_fp32, branch_bf16)` pairs during evaluation."""

    def _spy(
        h: torch.Tensor,
        u: torch.Tensor,
        mu: float,
        branch_scale: float,
        apply_dropout: bool = True,
    ) -> torch.Tensor:
        effective_branch = (u * branch_scale) if branch_scale != 1.0 else u
        captured_pairs.append((h.detach().float(), effective_branch.detach().to(torch.bfloat16)))
        return orig_merge(h, u, mu=mu, branch_scale=branch_scale, apply_dropout=apply_dropout)

    return _spy


@torch.no_grad()
def measure_highway_extinction_and_orthogonality(
    model_fp32: Conserver,
    eval_ids: torch.Tensor,
) -> tuple[float, float, float, float, float]:
    """Measures sub-ULP coordinate extinction rates and `PI-Split` tangent orthogonality on real states.

    Records actual `(h, u)` residual merge pairs across `eval_ids` and returns:
      1. `bf16_extinct`: fraction of non-zero branch coordinates rounded to zero by `BF16` `h + u`,
      2. `fp32_extinct`: fraction of non-zero branch coordinates rounded to zero by `FP32` `h + u`,
      3. `cos_bf16_1p`: residual cosine error after `1`-pass Gram-Schmidt in `BF16`,
      4. `cos_bf16_2p`: residual cosine error after `2`-pass Gram-Schmidt in `BF16`,
      5. `cos_fp32`: residual cosine error after `2`-pass `PI-Split` in `FP32`.
    """
    captured_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    saved_merges = [block._merge_branch for block in model_fp32.blocks]

    for block, orig_merge in zip(model_fp32.blocks, saved_merges):
        block._merge_branch = _make_highway_capture_spy(orig_merge, captured_pairs)  # type: ignore[method-assign]

    try:
        use_cuda_amp = eval_ids.device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda_amp):
            _ = model_fp32(eval_ids)
    finally:
        for block, orig_merge in zip(model_fp32.blocks, saved_merges):
            block._merge_branch = orig_merge  # type: ignore[method-assign]

    bf16_vanished = 0
    fp32_vanished = 0
    total_nonzero = 0
    for carrier_fp32, branch_bf16 in captured_pairs:
        nonzero_mask = branch_bf16.abs() > 1e-6
        num_nonzero = int(nonzero_mask.sum().item())
        if num_nonzero == 0:
            continue
        carrier_bf16 = carrier_fp32.to(torch.bfloat16)
        bf16_vanished += int((((carrier_bf16 + branch_bf16) == carrier_bf16) & nonzero_mask).sum().item())
        fp32_vanished += int((((carrier_fp32 + branch_bf16.float()) == carrier_fp32) & nonzero_mask).sum().item())
        total_nonzero += num_nonzero

    denom_nonzero = float(max(1, total_nonzero))
    bf16_extinct = float(bf16_vanished) / denom_nonzero
    fp32_extinct = float(fp32_vanished) / denom_nonzero

    unit_carrier = F.normalize(captured_pairs[-1][0], dim=-1, eps=1e-8)
    raw_tangent = captured_pairs[-1][1].float()
    tangent_only = raw_tangent - (raw_tangent * unit_carrier).sum(dim=-1, keepdim=True) * unit_carrier
    small_tangent = 0.02 * F.normalize(tangent_only, dim=-1, eps=1e-8)
    skewed_probe = 4.0 * unit_carrier + small_tangent

    _, u_orth_fp32, _, _ = decompose_par_orth_2pass(unit_carrier, skewed_probe)
    cos_fp32 = float(
        (
            (unit_carrier * u_orth_fp32).sum(dim=-1).abs()
            / (unit_carrier.norm(dim=-1) * u_orth_fp32.norm(dim=-1)).clamp_min(1e-12)
        ).mean().cpu()
    )

    carrier_bf16 = unit_carrier.to(torch.bfloat16)
    probe_bf16 = skewed_probe.to(torch.bfloat16)
    norm_sq_bf16 = (carrier_bf16 * carrier_bf16).sum(dim=-1, keepdim=True).clamp_min(1e-6)
    coeff_pass1 = (carrier_bf16 * probe_bf16).sum(dim=-1, keepdim=True) / norm_sq_bf16
    orth_pass1 = probe_bf16 - coeff_pass1 * carrier_bf16
    cos_bf16_1p = float(
        (
            (carrier_bf16.float() * orth_pass1.float()).sum(dim=-1).abs()
            / (carrier_bf16.float().norm(dim=-1) * orth_pass1.float().norm(dim=-1)).clamp_min(1e-12)
        ).mean().cpu()
    )

    coeff_pass2 = (carrier_bf16 * orth_pass1).sum(dim=-1, keepdim=True) / norm_sq_bf16
    orth_pass2_fp32 = (orth_pass1 - coeff_pass2 * carrier_bf16).float()
    cos_bf16_2p = float(
        (
            (carrier_bf16.float() * orth_pass2_fp32).sum(dim=-1).abs()
            / (carrier_bf16.float().norm(dim=-1) * orth_pass2_fp32.norm(dim=-1)).clamp_min(1e-12)
        ).mean().cpu()
    )
    return bf16_extinct, fp32_extinct, cos_bf16_1p, cos_bf16_2p, cos_fp32


# ---------------------------------------------------------------------------
# Demo 04 & Demo 13: Weight-Shared Looped RoPE & Bidirectional D3PM Baselines
# ---------------------------------------------------------------------------


class LoopedLlamaRoPEBaseline(LlamaMHABaselineLM):
    """Weight-shared `1`-layer `Llama-RoPE` baseline looped for `loop_steps` fixed recurrent passes.

    Executes its single `RMSNorm` + `RoPE` `MHA` + `SwiGLU` layer `loop_steps = 4` times per sequence.
    Standard looped `RoPE` recomputes `K` and `V` from evolving loop hidden states without `freeze_loop_kv`
    (multiplying streaming KV cache memory by `loop_steps`), uses commutative planar rotations without a
    non-abelian `Spin(4)` scan, and runs all `4 / 4` fixed passes without Banach contraction halting.
    """

    def __init__(self, vocab_size: int, d_model: int, n_heads: int, d_ff: int, loop_steps: int = 4) -> None:
        super().__init__(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=1,
            d_ff=d_ff,
            norm_eps=1e-6,
            norm_affine=False,
        )
        self.loop_steps = loop_steps

    def kv_cache_bytes(self, batch_size: int, seq_len: int, elem_bytes: int = 2) -> tuple[int, str]:
        """Returns the `loop_steps`-pass K+V cache footprint when K and V are recomputed per pass."""
        total_bytes = self.loop_steps * 2 * batch_size * seq_len * self.d_model * elem_bytes
        return total_bytes, f"1L MHA K+V (x{self.loop_steps} loops)"

    def forward(self, ids: torch.Tensor, loop_steps: int | None = None) -> torch.Tensor:  # type: ignore[override]
        """Runs `loop_steps` fixed weight-shared `RoPE` causal attention + `SwiGLU` passes."""
        hidden = self.emb(ids).float()
        cos_table, sin_table = self.rope_cos_sin(ids)
        num_passes = self.loop_steps if loop_steps is None else int(loop_steps)
        for _ in range(num_passes):
            hidden = self.forward_mha_residual(0, hidden, cos_table, sin_table)
            hidden = self.forward_swiglu_residual(0, hidden)
        return self.forward_logits(hidden)


class BidirectionalD3PMBaseline(LlamaMHABaselineLM):
    """Matched-scale bidirectional (`is_causal=False`) `RMSNorm` + `RoPE` `MHA` + `SwiGLU` D3PM model.

    Represents a standard absorbing-state discrete diffusion / `MaskGIT` Transformer with full
    bidirectional self-attention across prefix, masked middle, and suffix tokens, uncompressed
    multi-head K+V activations, and unzeroed `<MASK>` vocabulary logits.
    """

    def forward_mha_residual(
        self, idx: int, h: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor
    ) -> torch.Tensor:
        batch_size, seq_len, _ = h.shape
        q_heads, k_heads, v_heads = self.project_qkv(idx, h, cos_t, sin_t)
        attn_scale = 1.0 / math.sqrt(float(self.head_dim))
        attn_heads = F.scaled_dot_product_attention(
            q_heads, k_heads, v_heads, is_causal=False, scale=attn_scale
        )
        attn_merged = attn_heads.transpose(1, 2).reshape(batch_size, seq_len, -1)
        return h + self.o_projs[idx](attn_merged).float()
