import WarpLean

/-!
# Kernel Axiom Audit for `WarpLean`

Prints the exact axiom dependencies of every core theorem across all eight modules.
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
