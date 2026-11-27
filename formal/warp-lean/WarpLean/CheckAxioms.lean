import WarpLean

/-!
# Kernel Axiom Audit for `WarpLean`

Prints the exact axiom dependencies of every core theorem across all eleven modules.
Expected axioms: at most Lean 4's three standard logical axioms
  `{propext, Classical.choice, Quot.sound}`
and ZERO `sorryAx`, ZERO custom axioms, ZERO `Lean.ofReduceBool`.
-/

-- 1. LinearCode
#print axioms WarpLean.linear_combination_mem
#print axioms WarpLean.unique_erasure_recovery
#print axioms WarpLean.unique_decoding_radius
#print axioms WarpLean.hamming_triangle_ineq
#print axioms WarpLean.disagreement_lower_bound
#print axioms WarpLean.not_mem_of_high_agreement
#print axioms WarpLean.disagreement_lower_bound_subset

-- 2. SpotCheck
#print axioms WarpLean.passingCount_eq_pow
#print axioms WarpLean.totalTuples_eq_pow
#print axioms WarpLean.spot_check_soundness_count
#print axioms WarpLean.spot_check_soundness_of_disagreement
#print axioms WarpLean.spot_check_contrapositive
#print axioms WarpLean.spot_check_rbr_bound

-- 3. StraightlineExtractor
#print axioms WarpLean.bad_set_decomposition
#print axioms WarpLean.unique_decoded_codeword
#print axioms WarpLean.straightline_erasure_unique
#print axioms WarpLean.warp_erasure_extraction_sound
#print axioms WarpLean.warp_codeword_children_exact
#print axioms WarpLean.warp_erasure_children_recovery
#print axioms WarpLean.warp_soundness_dichotomy
#print axioms WarpLean.warp_soundness_rbr_dichotomy
#print axioms WarpLean.warp_linear_claim_consistency

-- 4. KeccakWarpParams
#print axioms WarpLean.KeccakWarpParams.L0_code_geometry
#print axioms WarpLean.KeccakWarpParams.spot_check_100b_exact_half
#print axioms WarpLean.KeccakWarpParams.spot_check_100b_johnson_slack
#print axioms WarpLean.KeccakWarpParams.spot_check_100b_slack_tight
#print axioms WarpLean.KeccakWarpParams.spot_check_100b_L0_slack
#print axioms WarpLean.KeccakWarpParams.spot_check_128b_exact_half
#print axioms WarpLean.KeccakWarpParams.spot_check_128b_johnson_slack
#print axioms WarpLean.KeccakWarpParams.spot_check_128b_L0_slack
#print axioms WarpLean.KeccakWarpParams.keccak_warp_v1_100b_soundness
#print axioms WarpLean.KeccakWarpParams.keccak_warp_v1_128b_soundness
#print axioms WarpLean.KeccakWarpParams.keccak384_bht_bounds
#print axioms WarpLean.KeccakWarpParams.keccak384_single_perm_merkle
#print axioms WarpLean.KeccakWarpParams.gf256_sumcheck_rbr_100b
#print axioms WarpLean.KeccakWarpParams.gf256_batching_rbr_100b
#print axioms WarpLean.KeccakWarpParams.gf256_rbr_128b_with_grind
#print axioms WarpLean.KeccakWarpParams.frs_factor641_bounds

-- 5. SumcheckSoundness (Milestone 2)
#print axioms WarpLean.evalPoly_divLinear
#print axioms WarpLean.allZero_of_divLinear_allZero
#print axioms WarpLean.poly_root_count_le
#print axioms WarpLean.poly_agree_count_le
#print axioms WarpLean.totalChallenges_eq_pow
#print axioms WarpLean.sumcheck_completeness
#print axioms WarpLean.sumcheck_rbr_round_count
#print axioms WarpLean.sumcheck_union_bound
#print axioms WarpLean.sumcheck_union_bound_mul

-- 6. DepthInduction (Milestone 2)
#print axioms WarpLean.treeNodes_formula
#print axioms WarpLean.treeNodes_eq_div
#print axioms WarpLean.warp_tree_erasure_induction
#print axioms WarpLean.warp_tree_linear_claim_consistency
#print axioms WarpLean.warp_tree_spot_dichotomy
#print axioms WarpLean.warp_tree_rbr_soundness
#print axioms WarpLean.warp_tree_clears_target
#print axioms WarpLean.KeccakWarpTreeParams.keccak_warp_tree_sizes
#print axioms WarpLean.KeccakWarpTreeParams.keccak_warp_depth4_xmss_sigs
#print axioms WarpLean.KeccakWarpTreeParams.keccak_warp_tree_100b_clears_188
#print axioms WarpLean.KeccakWarpTreeParams.keccak_warp_tree_100b_clears_190
#print axioms WarpLean.KeccakWarpTreeParams.keccak_warp_tree_128b_clears_244
#print axioms WarpLean.KeccakWarpTreeParams.keccak_warp_tree_128b_clears_246
#print axioms WarpLean.KeccakWarpTreeParams.keccak_warp_v1_tree_soundness_100b
#print axioms WarpLean.KeccakWarpTreeParams.keccak_warp_v1_tree_soundness_128b
#print axioms WarpLean.KeccakWarpTreeParams.keccak_warp_v1_tree_spot_100b
#print axioms WarpLean.KeccakWarpTreeParams.keccak_warp_v1_tree_spot_128b

-- 7. FiatShamirBCS (Milestone 3)
#print axioms WarpLean.collision_pair_count
#print axioms WarpLean.unorderedPairs_le_sq
#print axioms WarpLean.bcs_rom_soundness_bound
#print axioms WarpLean.bcs_rom_clears_target
#print axioms WarpLean.bcs_rom_with_grinding
#print axioms WarpLean.bcs_qrom_parameter_bridge
#print axioms WarpLean.bcs_qrom_split_bridge
#print axioms WarpLean.KeccakWarpQROM.spot_check_100b_depth4
#print axioms WarpLean.KeccakWarpQROM.spot_check_128b_depth4
#print axioms WarpLean.KeccakWarpQROM.keccak_warp_qrom_depth4_fixed_100b
#print axioms WarpLean.KeccakWarpQROM.keccak_warp_qrom_depth4_fixed_128b
#print axioms WarpLean.KeccakWarpQROM.keccak_warp_qrom_depth4_full_100b
#print axioms WarpLean.KeccakWarpQROM.keccak_warp_qrom_depth4_full_128b
#print axioms WarpLean.KeccakWarpQROM.keccak_warp_qrom_depth4_strict_127b

-- 8. VerifiedVerifier (Milestone 3)
#print axioms WarpLean.allFin_eq_true_iff
#print axioms WarpLean.checkSumcheckRounds_honest
#print axioms WarpLean.checkSumcheckRounds_deg
#print axioms WarpLean.checkSumcheckRounds_accepts
#print axioms WarpLean.verifyWarpStep_complete
#print axioms WarpLean.verifyWarpStep_sound
#print axioms WarpLean.verifyWarpStep_sumcheck_rbr_bound
#print axioms WarpLean.SmokeTests.smoke_test_valid_passes
#print axioms WarpLean.SmokeTests.smoke_test_tampered_spot_fails
#print axioms WarpLean.SmokeTests.smoke_test_tampered_sumcheck_fails
#print axioms WarpLean.SmokeTests.smoke_test_tampered_claim_fails
#print axioms WarpLean.SmokeTests.smoke_test_tampered_pow_fails

-- 9. Char2Multiplicity (Milestone 4)
#print axioms WarpLean.binom_mul_fact
#print axioms WarpLean.binom_mul_binom
#print axioms WarpLean.ring_binomial_theorem
#print axioms WarpLean.char2_freshman_dream
#print axioms WarpLean.char2_frobenius_injective
#print axioms WarpLean.hasseMatrix_mul
#print axioms WarpLean.hasseMatrix_mul_self
#print axioms WarpLean.hasseMatrix_involution
#print axioms WarpLean.hasseMatrix_apply_eq_zero_iff
#print axioms WarpLean.blockDiag_involution
#print axioms WarpLean.blockDiag_hamming_isometry
#print axioms WarpLean.char2_multiplicity_ball_bijection
#print axioms WarpLean.char2_multiplicity_frobenius_collapse
#print axioms WarpLean.char2_multiplicity_rs_isometric_to_interleaved

-- 10. Factor641FRS (Milestone 4)
#print axioms WarpLean.Factor641FRS.factor641_divides_mersenne64
#print axioms WarpLean.Factor641FRS.factor641_fold_split
#print axioms WarpLean.Factor641FRS.factor641_pairwise_coprime
#print axioms WarpLean.Factor641FRS.eq_of_mod_eq_bezout
#print axioms WarpLean.Factor641FRS.crt2_right_inv
#print axioms WarpLean.Factor641FRS.crt2_left_inv
#print axioms WarpLean.Factor641FRS.crt5_left_inv
#print axioms WarpLean.Factor641FRS.crt5_right_inv
#print axioms WarpLean.Factor641FRS.capacity_ideal_halves_queries
#print axioms WarpLean.Factor641FRS.capacity_vs_johnson_100b_r14
#print axioms WarpLean.Factor641FRS.capacity_vs_johnson_128b_r14
#print axioms WarpLean.Factor641FRS.factor641_r15_capacity_queries

-- 11. CrossCheck (Milestone 4)
#print axioms WarpLean.CrossCheck.crosscheck_gf16_valid_accepts
#print axioms WarpLean.CrossCheck.crosscheck_gf16_tampered_rejects
#print axioms WarpLean.CrossCheck.crosscheck_gf16_soundness_inst
#print axioms WarpLean.CrossCheck.crosscheck_zmod17_valid_and_tampered
#print axioms WarpLean.CrossCheck.leanvm_k_vectors_bit_exact
#print axioms WarpLean.CrossCheck.leanvm_e128_vectors_bit_exact
#print axioms WarpLean.CrossCheck.crosscheck_gf64_vandermonde_pows
#print axioms WarpLean.CrossCheck.crosscheck_gf64_m8_warp_step

-- 12. CapacityMCA (Milestone 5)
#print axioms WarpLean.CapacityMCA.frsAgreeNum_eq
#print axioms WarpLean.CapacityMCA.mcaErrNumLinear_le_poly
#print axioms WarpLean.CapacityMCA.ValidFRSCert.implies_linear_mca_and_spot
#print axioms WarpLean.CapacityMCA.optimal_r_s51_r14
#print axioms WarpLean.CapacityMCA.optimal_r_s51_r15
#print axioms WarpLean.CapacityMCA.optimal_r_s64
#print axioms WarpLean.CapacityMCA.factor641_r15_query_tight
#print axioms WarpLean.CapacityMCA.s51_r14_query_tight
#print axioms WarpLean.CapacityMCA.s64_query_bounds
#print axioms WarpLean.CapacityMCA.valid_cert_factor641_r15_100b
#print axioms WarpLean.CapacityMCA.valid_cert_factor641_r15_128b_E384
#print axioms WarpLean.CapacityMCA.valid_cert_factor641_r15_128b_E256
#print axioms WarpLean.CapacityMCA.e256_128b_mca_grind_tight
#print axioms WarpLean.CapacityMCA.valid_cert_s51_r14_100b
#print axioms WarpLean.CapacityMCA.valid_cert_s51_r14_128b_E384
#print axioms WarpLean.CapacityMCA.warp_then_wrap_qrom_composition
#print axioms WarpLean.CapacityMCA.warp_then_wrap_shared_ro_qrom
#print axioms WarpLean.CapacityMCA.factor641_r15_wrap_plus1bit_queries
#print axioms WarpLean.CapacityMCA.warp_then_wrap_100b_qrom
#print axioms WarpLean.CapacityMCA.warp_then_wrap_128b_qrom

-- 13. BatchedGKR (Milestone 6)
#print axioms WarpLean.vecToPoly_length
#print axioms WarpLean.allZero_vecToPoly_iff
#print axioms WarpLean.evalPoly_vecToPoly
#print axioms WarpLean.vandermondeCombine_sub
#print axioms WarpLean.batched_gkr_rlc_root_bound
#print axioms WarpLean.batched_gkr_total_rbr_bound
#print axioms WarpLean.batched_gkr_multilayer_rbr
#print axioms WarpLean.KeccakWarpBatchedGKR.keccak_warp_m8_batched_gkr_100b_128b

-- 14. BeepDualRate (Milestone 7)
#print axioms WarpLean.BeepDualRate.countTuples_or_le
#print axioms WarpLean.BeepDualRate.countTuples_any_le
#print axioms WarpLean.BeepDualRate.beep_pretender_bound
#print axioms WarpLean.BeepDualRate.beep_poly_pretender_bound
#print axioms WarpLean.BeepDualRate.beep_list_decoding_union
#print axioms WarpLean.BeepDualRate.beep_rs_list_decoding_union
#print axioms WarpLean.BeepDualRate.beep_e256_m2_128b_qrom_zero_grind
#print axioms WarpLean.BeepDualRate.beep_e256_m2_pretender_error_256b
#print axioms WarpLean.BeepDualRate.rate_half_johnson_bound
#print axioms WarpLean.BeepDualRate.dual_rate_half_100b_qrom
#print axioms WarpLean.BeepDualRate.dual_rate_half_128b_qrom
#print axioms WarpLean.BeepDualRate.dual_rate_half_spot_scale_100b
#print axioms WarpLean.BeepDualRate.dual_rate_half_spot_scale_128b
#print axioms WarpLean.BeepDualRate.dual_rate_warp_then_wrap_100b_shared_ro
#print axioms WarpLean.BeepDualRate.dual_rate_warp_then_wrap_128b_shared_ro

-- 15. RawByteVerifier (Milestone 7)
#print axioms WarpLean.RawByteVerifier.decU8_encU8
#print axioms WarpLean.RawByteVerifier.decBool_encBool
#print axioms WarpLean.RawByteVerifier.decU32LE_encU32LE
#print axioms WarpLean.RawByteVerifier.decU64LE_encU64LE
#print axioms WarpLean.RawByteVerifier.decRawE256_encRawE256
#print axioms WarpLean.RawByteVerifier.decList_encList
#print axioms WarpLean.RawByteVerifier.header_encode_decode_roundtrip
#print axioms WarpLean.RawByteVerifier.step_encode_decode_roundtrip
#print axioms WarpLean.RawByteVerifier.trailing_byte_rejected
#print axioms WarpLean.RawByteVerifier.verifyRawWireBytes_sound
#print axioms WarpLean.RawByteVerifier.raw_wire_valid_passes
#print axioms WarpLean.RawByteVerifier.raw_wire_trailing_byte_fails
#print axioms WarpLean.RawByteVerifier.raw_wire_corrupt_magic_fails
