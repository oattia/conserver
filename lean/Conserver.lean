import Conserver.Core.LinearAlgebra
import Conserver.Core.NeuralPrimitives
import Conserver.Part1Foundations.Ch01_IntroductionPreview
import Conserver.Part1Foundations.Ch02_MathematicalPrimer
import Conserver.Part1Foundations.Ch03A_GaugeAbsorptionAndBlockSymmetries
import Conserver.Part1Foundations.Ch03B_MetricMeasureBundleAndHurwitzPorts
import Conserver.Part1Foundations.Ch04A_DiscreteActionCalculus
import Conserver.Part1Foundations.Ch04B_CovariantActionAndSymplecticGeometry
import Conserver.Part1Foundations.Ch04C_FastClockCostatesAndConservedCharges
import Conserver.Part2Highway.Ch05A_UnsharedDepthGaugeAndLegendre
import Conserver.Part2Highway.Ch05B_DampedMomentumAndCurlStability
import Conserver.Part2Highway.Ch05C_TangentSplitPrecisionAndWideBuses
import Conserver.Part2Highway.Ch06A_LoopedTransformersAndEquilibrium
import Conserver.Part2Highway.Ch06B_SparseMoEAndRenormalization
import Conserver.Part2Highway.Ch07_DiffusionAndFlow
import Conserver.Part3BlockInternals.Ch08_ParityGatesAndIncoherence
import Conserver.Part3BlockInternals.Ch09_EpistemicCalibrationAndRobustness
import Conserver.Part3BlockInternals.Ch10A_BundleConnectionsAndSSM
import Conserver.Part3BlockInternals.Ch10B_ComplexMLAAndKVGauge
import Conserver.Part3BlockInternals.Ch10C_AttentionSinksSWAAndLongContext
import Conserver.Part3BlockInternals.Ch10D_FastWeightAndInfiniteMemory
import Conserver.Part4SheavesAndWorldModels.Ch11A_MultimodalSectionsAndSDPA
import Conserver.Part4SheavesAndWorldModels.Ch11B_CellularSheavesAndRelationalModalities
import Conserver.Part4SheavesAndWorldModels.Ch12_LatentWorldModels
import Conserver.Part5Continuum.Ch13A_PolarRetractionsAndLieContinuum
import Conserver.Part5Continuum.Ch13B_MemoryQuadtreeAndComputeTransistor
import Conserver.Part6DynamicsLifecycleAndControl.Ch14A_SpectralWaterFillingAndGaugeMuon
import Conserver.Part6DynamicsLifecycleAndControl.Ch14B_SchedulesDiLoCoAndDataThermodynamics
import Conserver.Part6DynamicsLifecycleAndControl.Ch15_ContinualMergingAndLifecycle
import Conserver.Part6DynamicsLifecycleAndControl.Ch16_ReinforcementLearningAndControl
import Conserver.Part6DynamicsLifecycleAndControl.Ch17_ConserverMasterArchitecture
import Conserver.Part7SiliconAndClassical.Ch18_HardwareAndNumericCoDesign
import Conserver.Part7SiliconAndClassical.Ch19_ClassicalAndNobelParadigms
import Conserver.Verification.FloatNumerics
import Conserver.Verification.AxiomAudit

/-!
# `Conserver`: Lean 4 Formalization of Conservation Laws for Deep Learning

Root library target importing all `7` Parts (**Book Chapters 1–19**, `ch01_introduction.tex` through
`ch19_classical_and_nobel_paradigms.tex`) of *Conservation Laws for Deep Learning: Unifying
Architectures and Dynamics Across Foundation and World Models* together with the computable IEEE-754
Binary64 verification module (`Conserver.Verification.FloatNumerics`).

- **Zero Unproven Assumptions**: `0 sorry`, `0 admit`, and `0` custom axioms across all modules
  (relying solely on Lean 4's standard `[propext, Classical.choice, Quot.sound]`).
- **Python Reference Alignment**: Aligned with `mini_conserver/mini_conserver.py` and the
  `conserver/` PyTorch package.
-/

namespace Conserver

/-- Library version tag matching `lakefile.toml`. -/
def version : String := "1.0.0"

end Conserver
