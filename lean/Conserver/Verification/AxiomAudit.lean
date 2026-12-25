import Conserver.Part1Foundations.Ch04C_FastClockCostatesAndConservedCharges
import Conserver.Part3BlockInternals.Ch08_ParityGatesAndIncoherence
import Conserver.Part3BlockInternals.Ch10A_BundleConnectionsAndSSM
import Conserver.Part3BlockInternals.Ch10D_FastWeightAndInfiniteMemory
import Conserver.Part4SheavesAndWorldModels.Ch12_LatentWorldModels
import Conserver.Part5Continuum.Ch13A_PolarRetractionsAndLieContinuum
import Conserver.Part6DynamicsLifecycleAndControl.Ch15_ContinualMergingAndLifecycle
import Conserver.Part6DynamicsLifecycleAndControl.Ch16_ReinforcementLearningAndControl

/-!
# Compile-Time Kernel Axiom Audit (`#guard_msgs` + `#print axioms`)

**Monograph Alignment**: Appendix A (*Guide to the Companion Lean 4 Formalization*, `appA_lean_guide.tex`)

Verifies at compile time that all newly formalized fidelity and formula theorems depend exclusively
on Lean 4's standard foundational kernel axioms (`{propext, Classical.choice, Quot.sound}`).
-/

/--
info: 'Conserver.spin4_isoclinic_inner_product_holonomy_identity' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms Conserver.spin4_isoclinic_inner_product_holonomy_identity

/--
info: 'Conserver.spin4_icosian_non_abelian_order5_order3_generators' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in
#print axioms Conserver.spin4_icosian_non_abelian_order5_order3_generators

/--
info: 'Conserver.windowBufferedCausalSpanDilate_prefix_invariant' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms Conserver.windowBufferedCausalSpanDilate_prefix_invariant

/--
info: 'Conserver.liouvilleGuardNormed_pos_and_unique_min' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms Conserver.liouvilleGuardNormed_pos_and_unique_min

/--
info: 'Conserver.discounted_conservative_prm_cycle_law' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms Conserver.discounted_conservative_prm_cycle_law

/--
info: 'Conserver.attention_with_even_biases_is_z2_odd' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms Conserver.attention_with_even_biases_is_z2_odd

/--
info: 'Conserver.hasDerivAt_dyadicPolarQuintic' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms Conserver.hasDerivAt_dyadicPolarQuintic

/--
info: 'Conserver.block_sod_antipodal_real_schur_geodesic_norm_preservation' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in
#print axioms Conserver.block_sod_antipodal_real_schur_geodesic_norm_preservation

/--
info: 'Conserver.paired_router_dense_to_moe_exact_step0_identity' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms Conserver.paired_router_dense_to_moe_exact_step0_identity

/--
info: 'Conserver.nonlinear_fast_clock_vjp_jvp_duality' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in
#print axioms Conserver.nonlinear_fast_clock_vjp_jvp_duality
