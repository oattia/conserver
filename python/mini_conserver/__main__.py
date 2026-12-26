"""Step-by-step mini training and invariance walkthrough for `mini_conserver`.

Running `python -m mini_conserver` executes two readable stages:
1. Deterministic 8-step next-token training loop using `MiniConserver` and the
   two-clock `MiniConserverOptimizer` (matrix Gauge-Muon + scalar/embedding AdamW).
2. Four focused PyTorch checks demonstrating how Conserver's building blocks work:
   - Stiefel weight orthogonality (`Q @ Q^T == I`) without `torch.linalg.svd`.
   - Single-cache `Complex-MLA` rotary equivariance (`k_up_rot(RoPE(c)) == RoPE(k_up_rot(c))`).
   - `EpistemicNorm` zero-signal quenching (`x = 0` -> zero logits, uniform uncertainty).
   - Shift-invariant `(V + 1)` `<IDK>` abstention logit under constant logit offsets.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from mini_conserver import (
    MiniConserver,
    MiniConserverAttention,
    MiniConserverConfig,
    MiniConserverOptimizer,
    dyadic_polar_retract,
)
from mini_conserver.attention import _rotate_2d_pairs


def _run_mini_training_loop() -> tuple[MiniConserver, float, float]:
    """Train a tiny 2-layer, 2-loop model for 8 steps on synthetic next-token data."""
    torch.manual_seed(42)
    cfg = MiniConserverConfig(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        kv_rank=32,
        rot_dim=8,
        loop_steps=2,
    )
    model = MiniConserver(cfg)
    optimizer = MiniConserverOptimizer(
        model.named_parameters(),
        lr_muon=0.02,
        lr_adam=3e-3,
    )

    tokens = torch.randint(0, cfg.vocab_size, (4, 32))  # (B=4, T=32)
    targets = torch.roll(tokens, shifts=-1, dims=-1)  # (B=4, T=32)

    initial_loss = 0.0
    final_loss = 0.0
    for step in range(8):
        optimizer.zero_grad()
        logits = model(tokens)  # (B=4, T=32, V=128)
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1))
        loss.backward()
        optimizer.step()

        loss_value = float(loss.detach().cpu())
        if step == 0:
            initial_loss = loss_value
        final_loss = loss_value

    return model, initial_loss, final_loss


def _check_stiefel_orthogonality(model: MiniConserver) -> None:
    """Verify 5-step polar retraction produces orthonormal rows (`Q @ Q^T = I`)."""
    q_down = dyadic_polar_retract(model.blocks[0].attn.kv_down.weight)  # (kv_rank, d_model)
    gram_err = (q_down @ q_down.T - torch.eye(q_down.shape[0])).abs().max().item()
    assert gram_err < 1e-5, f"Expected orthonormal Stiefel rows, got max error {gram_err:.2e}"


def _check_complex_mla_rope_commutation(model: MiniConserver) -> None:
    """Verify `k_up_rot(RoPE(c)) == RoPE(k_up_rot(c))` so one latent KV cache suffices."""
    attn: MiniConserverAttention = model.blocks[0].attn
    assert attn.k_up_rot is not None and attn.rope is not None
    bsz, seq_len = 2, 6
    coords = torch.arange(seq_len, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)  # (B, T)
    latent_rot = torch.randn(bsz, seq_len, attn.rot_kv_dim)  # (B, T, rot_kv_dim)

    cos_b, sin_b = attn.rope.cos_sin_band(coords, torch.float32)
    pairs_kv = max(1, (attn.rot_kv_dim // 2) // max(1, attn._rot_bands))
    c_rotated = _rotate_2d_pairs(
        latent_rot,
        cos_b.repeat_interleave(pairs_kv, dim=-1),
        sin_b.repeat_interleave(pairs_kv, dim=-1),
    )
    k_from_cached_latent = attn._unpack_band_to_head(attn.k_up_rot(c_rotated), bsz, seq_len)
    k_rotated_after = attn.rope(
        attn._unpack_band_to_head(attn.k_up_rot(latent_rot), bsz, seq_len), coords
    )
    comm_err = (k_from_cached_latent - k_rotated_after).abs().max().item()
    assert comm_err < 1e-5, f"Complex-MLA RoPE commutation error {comm_err:.2e}"


def _check_epistemic_zero_quenching(model: MiniConserver) -> None:
    """Verify `EpistemicNorm` maps zero-energy hidden vectors cleanly to zero logits."""
    zero_hidden = torch.zeros(2, 4, model.cfg.d_model)  # (B, T, D)
    assert model.out_norm(zero_hidden).abs().max().item() == 0.0


def _check_idk_shift_invariance() -> None:
    """Verify adding a constant `+c` to vocabulary logits leaves `P(<IDK>)` unchanged."""
    idk_cfg = MiniConserverConfig(
        vocab_size=32,
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        kv_rank=16,
        rot_dim=8,
        use_abstain_logit=True,
    )
    idk_model = MiniConserver(idk_cfg).eval()
    vocab_logits = torch.randn(2, 4, idk_cfg.vocab_size)  # (B, T, V)
    sink_probs = [torch.full((2, idk_cfg.n_heads, 4), 0.2)]  # [(B, H, T)]
    probs_base = F.softmax(idk_model._append_abstain_logit(vocab_logits, sink_probs), dim=-1)
    probs_shifted = F.softmax(idk_model._append_abstain_logit(vocab_logits + 12.5, sink_probs), dim=-1)
    p_idk_diff = (probs_base[..., -1] - probs_shifted[..., -1]).abs().max().item()
    assert p_idk_diff < 1e-6, f"Expected shift-invariant <IDK> probability, got diff {p_idk_diff:.2e}"


@torch.no_grad()
def _verify_core_invariants(trained_model: MiniConserver) -> None:
    _check_stiefel_orthogonality(trained_model)
    _check_complex_mla_rope_commutation(trained_model)
    _check_epistemic_zero_quenching(trained_model)
    _check_idk_shift_invariance()


def run_smoke_verification() -> None:
    """Run the deterministic mini training loop and architectural invariance checks."""
    model, initial_loss, final_loss = _run_mini_training_loop()
    _verify_core_invariants(model)
    print(
        f"mini_conserver smoke verification passed: "
        f"initial_loss={initial_loss:.4f}, final_loss={final_loss:.4f}"
    )


if __name__ == "__main__":
    run_smoke_verification()
