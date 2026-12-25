import Conserver.Core.LinearAlgebra
import Conserver.Core.NeuralPrimitives
import Conserver.Part1Foundations.Ch03B_MetricMeasureBundleAndHurwitzPorts
import Conserver.Part1Foundations.Ch04B_CovariantActionAndSymplecticGeometry
import Conserver.Part3BlockInternals.Ch10A_BundleConnectionsAndSSM

/-!
# Visual & Mathematical Primer: Frames, Measure Cells, Ports, Connections, & Costates

**Monograph Alignment**: Chapter 2 (*A Visual Primer: Vectors, Coordinate Frames, Cells, and Transport*,
`ch02_mathematical_background.tex`, §2.1–§2.7)
**Python Counterpart**: `conserver/batch_section.py`, `conserver/linear_and_gates.py`,
`conserver/geometric_positions.py`, & `conserver/conservation_diagnostics.py`

## Overview
Book Chapter 2 provides the self-contained mathematical primer indexing the geometric and
measure-theoretic primitives used throughout Chapters 3–19:
1. **Vectors, Inner Products, & Orthogonal Frames (§2.1)**: `O(d)` isometry invariance of Euclidean
   norms and inner products (`Core/LinearAlgebra.lean`).
2. **Discrete Locations, Cell Weights, & Duplicate-Item Rule (§2.2)**: Softmax logit-shift
   invariance and additive log-volume partition laws (`Ch03B`).
3. **Fibers, Vector Bundles, Sections, & Cellular Sheaves (§2.3)**: Semidirect Radon–Nikodym
   base-change and partition cocycle composition (`Ch03B`).
4. **Reading Ports, Writing Ports, & Hurwitz Division Algebras (§2.4, §2.6)**: Norm-multiplicative
   `ℝ, ℂ, ℍ` linear ports, `U(1)` parity, and Gauss `3-GEMM` complex multiplication (`Ch03B`).
5. **Connections, Path Order, & Non-Abelian Holonomy (§2.5)**: Commutative `SO(2)` rotary blocks
   versus non-commutative word order sensitivity (`Core/LinearAlgebra.lean`, `Ch10A`).
6. **Dual Forward States & Backward Costates (§2.7)**: Exact Liouville cotangent pairing and
   symplectic preservation of reverse-mode backpropagation (`Ch04B`).
-/

namespace Conserver

/-- Book Chapter 2 (§2.1) primer alias: `O(d)` frame rotations preserve squared Euclidean norm. -/
abbrev ch02_normSq_orthogonal_invariant := @normSq_orthogonal_invariant

/-- Book Chapter 2 (§2.2) primer alias: softmax shift invariance and partition-mass law. -/
abbrev ch02_softmax_logit_shift_invariance := @softmax_logit_shift_invariance_and_partition_law

/-- Book Chapter 2 (§2.3) primer alias: Radon–Nikodym Jacobian–partition semidirect cocycle. -/
abbrev ch02_radon_nikodym_semidirect_cocycle :=
  @radon_nikodym_semidirect_cocycle_unifies_partition_jacobian_laws

/-- Book Chapter 2 (§2.4, §2.6) primer alias: Hurwitz `ℝ, ℂ, ℍ` norm multiplicativity & `3-GEMM`. -/
abbrev ch02_hurwitz_division_algebra_ports :=
  @hurwitz_complex_quaternion_norm_multiplicativity_u1_parity_and_gauss_3gemm

/-- Book Chapter 2 (§2.5) primer alias: planar `SO(2)` rotations commute (`planarRot2D_comm`). -/
abbrev ch02_planarRot2D_comm := @planarRot2D_comm

/-- Book Chapter 2 (§2.5) primer alias: abelian `SO(2)` rotary connections confuse swapped words. -/
abbrev ch02_planar_rotary_word_indistinguishability :=
  @planar_rotary_nonabelian_word_indistinguishability

/-- Book Chapter 2 (§2.7) primer alias: cotangent Liouville symplectic duality of backpropagation. -/
abbrev ch02_cotangent_backpropagation_duality :=
  @cotangent_liouville_symplectic_invariance_of_backpropagation_duality

end Conserver
