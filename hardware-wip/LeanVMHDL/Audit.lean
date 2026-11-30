import LeanVMHDL

/-!
# `LeanVMHDL.Audit` — Pure Lean Kernel Axiom Audit (`0` `sorryAx`, `0` `bv_decide`, `0` `trustCompiler`)

Prints exact axioms for every formal theorem in `LeanVMHDL`. CI / `make audit` verifies
that NONE of `sorryAx`, `bv_decide`, `ofReduceBool`, or `trustCompiler` appear anywhere!
-/

#print axioms LeanVMHDL.FieldTower.ef_k_vector_0
#print axioms LeanVMHDL.FieldTower.ef_k_vector_1
#print axioms LeanVMHDL.FieldTower.ef_k_vector_2
#print axioms LeanVMHDL.FieldTower.ef_e_vector_0
#print axioms LeanVMHDL.FieldTower.ef_e_vector_1
#print axioms LeanVMHDL.FieldTower.ef_e_vector_2
#print axioms LeanVMHDL.FieldTower.ef_e_vector_3
#print axioms LeanVMHDL.FieldTower.e_tower_relation
#print axioms LeanVMHDL.FieldTower.times_x_matches_mul_corners
#print axioms LeanVMHDL.AffineGFNI.cyclic5_quad3_exact
#print axioms LeanVMHDL.AffineGFNI.gf2p8_mul_aes_vector
#print axioms LeanVMHDL.AffineGFNI.gf2p8_affine_identity
#print axioms LeanVMHDL.KeccakPipe.ethereum_keccak256_empty
#print axioms LeanVMHDL.FoldedStackL0.folded_stack_l0_matches_two_passes
#print axioms LeanVMHDL.BusGkr2Round.fold4_matches_two_single_rounds
#print axioms LeanVMHDL.BusGkr2Round.eval_line5_matches_interp
#print axioms LeanVMHDL.AdditiveNTT.ntt_butterfly_diff_invariant
#print axioms LeanVMHDL.KeccakPipe24.merkleHashPair_zero_exact
#print axioms LeanVMHDL.ProverArray.cantorButterfly_xor_stride
#print axioms LeanVMHDL.ProverArray.whirSibling_ef_exact
#print axioms LeanVMHDL.UltraScaleVU47P.vu47p_prims_pin_exact
