"""Readable, `nanoGPT`-scale PyTorch reference for the Conserver architecture.

Suggested reading order (~15 minutes end-to-end):
1. `model.py` (~270 lines): `MiniConserverConfig`, `MiniConserverFFN`, `MiniConserverBlock`,
   and `MiniConserver` (looped forward pass, spherical input anchor, `<IDK>` readout).
2. `attention.py` (~420 lines): `MiniStiefelLinear`, `ComplexBandLinear`, `BandedRoPE`,
   and single-cache `MiniConserverAttention` with zero-value sink `b_sink`.
3. `primitives.py` (~390 lines): `MiniSection`, `RMSNorm`, `EpistemicNorm`, overflow-safe
   `bounded_mixed_parity_glu`, `apply_tangent_pisplit`, and 5-step `dyadic_polar_retract`.
4. `optimizer.py` (~290 lines): `MiniConserverOptimizer` (matrix `Gauge-Muon` + `AdamW`
   + scale-invariant angular gradient clipping).
5. `__main__.py` (~135 lines): Runnable 8-step mini training loop and 4 invariance checks
   (`python -m mini_conserver`).
"""

from __future__ import annotations

from mini_conserver.attention import (
    BandedRoPE,
    ComplexBandLinear,
    MiniConserverAttention,
    MiniStiefelLinear,
)
from mini_conserver.model import (
    MiniConserver,
    MiniConserverBlock,
    MiniConserverConfig,
    MiniConserverFFN,
)
from mini_conserver.optimizer import MiniConserverOptimizer
from mini_conserver.primitives import (
    EpistemicNorm,
    MiniSection,
    RMSNorm,
    algebraic_even_gate,
    algebraic_spherical_gate,
    apply_tangent_pisplit,
    bounded_mixed_parity_glu,
    dyadic_polar_retract,
)

__all__ = (
    "BandedRoPE",
    "ComplexBandLinear",
    "EpistemicNorm",
    "MiniConserver",
    "MiniConserverAttention",
    "MiniConserverBlock",
    "MiniConserverConfig",
    "MiniConserverFFN",
    "MiniConserverOptimizer",
    "MiniSection",
    "MiniStiefelLinear",
    "RMSNorm",
    "algebraic_even_gate",
    "algebraic_spherical_gate",
    "apply_tangent_pisplit",
    "bounded_mixed_parity_glu",
    "dyadic_polar_retract",
)
