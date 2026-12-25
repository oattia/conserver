import Conserver.Part1Foundations.Ch03A_GaugeAbsorptionAndBlockSymmetries

/-!
# Five Mysteries of Modern Deep Learning & Master Preview Identities

**Monograph Alignment**: Chapter 1 (*Five Mysteries of Modern Deep Learning and What Unifies Them*,
`ch01_introduction.tex`, §1.1–§1.4)
**Python Counterpart**: `mini_conserver/mini_conserver.py` & `conserver/model.py`

## Overview
Book Chapter 1 introduces the internal symmetry and conservation lens across five empirical puzzles
of modern deep learning (§1.1–§1.2), previews ten concrete architectural consequences (§1.3), and
presents the `Conserver` block blueprint (§1.4). Its two foundational formal identities—proved in
full generality in `Ch03A_GaugeAbsorptionAndBlockSymmetries`—establish:
1. **Pure-Gauge Zero-Defect Equivalence (§1.2)**: Whenever an internal coordinate change `T` and its
   left inverse can be absorbed into unconstrained learnable weights, every achievable loss sublevel
   set is strictly invariant (`ch01_pure_gauge_zero_defect`).
2. **Covariant vs. Naive Step Defect Identity (§1.2–§1.3)**: Whenever weight tying, sparse routing,
   low-rank bottlenecks, or quantization lock coordinates, naive Euclidean step differences split
   exactly into covariant innovation plus frame drift (`ch01_naive_vs_covariant_defect_identity`).
-/

namespace Conserver

/-- Book Chapter 1 (§1.2) preview alias for pure-gauge zero-defect sublevel invariance. -/
abbrev ch01_pure_gauge_zero_defect := @master_pure_gauge_zero_defect

/-- Book Chapter 1 (§1.2–§1.3) preview alias for the exact naive-vs.-covariant step identity. -/
abbrev ch01_naive_vs_covariant_defect_identity := @master_naive_vs_covariant_defect_identity

end Conserver
