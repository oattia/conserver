"""Hardware-agnostic Triton GPU kernels for Conserver primitives."""

from __future__ import annotations

from conserver.kernels.triton_complex_band import (
    TritonComplexBandLinearFn,
    can_run_triton_complex_band,
)
from conserver.kernels.triton_flash_sink import (
    TritonFlashZeroValueSinkFn,
    can_run_triton_flash_sink,
)
from conserver.kernels.triton_hadamard import (
    TritonBlockHadamardFn,
    TritonBMPGLUHadamardFn,
    can_run_triton_hadamard,
)
from conserver.kernels.triton_norm_rope import (
    TritonFusedQKRopeNormFn,
    TritonRMSNormFn,
    can_run_triton_rmsnorm,
)
from conserver.kernels.triton_ops import (
    HAS_TRITON,
    TritonBoundedMixedParityGLUFn,
    TritonCompactPISplitFn,
    TritonSplitBMPGLUFn,
    tl,
    triton,
)
from conserver.kernels.triton_spin4 import (
    TritonSpin4ActBlocksFn,
    TritonSpin4ScanFn,
)

__all__ = (
    "HAS_TRITON",
    "TritonBMPGLUHadamardFn",
    "TritonBlockHadamardFn",
    "TritonBoundedMixedParityGLUFn",
    "TritonCompactPISplitFn",
    "TritonComplexBandLinearFn",
    "TritonFlashZeroValueSinkFn",
    "TritonFusedQKRopeNormFn",
    "TritonRMSNormFn",
    "TritonSpin4ActBlocksFn",
    "TritonSpin4ScanFn",
    "TritonSplitBMPGLUFn",
    "can_run_triton_complex_band",
    "can_run_triton_flash_sink",
    "can_run_triton_hadamard",
    "can_run_triton_rmsnorm",
    "tl",
    "triton",
)
