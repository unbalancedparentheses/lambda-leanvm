//! Single-Binary End-to-End `leanXMSS` Aggregation Prover & Verifier (`Keccak-WARP-v1`):
//!   1. Direct `leanXMSS` Batch Witness (strictly standard 24-round Ethereum Keccak-f[1600], 0 VM glue)
//!   2. Depth-12 RMFE Standard 24-Round Keccak-f[1600] GKR + Direct Chain/Merkle Wiring Zerocheck + Ring-Switching
//!   3. Binary-Field `WARP M=8` Linear-Time Hash Accumulation (`K = GF(2^64)`, `E256`, `Keccak-384`, 0 NTTs)
//!   4. Terminal Multi-Level Affine-Combiner WHIR Opening Decider (100-bit & 128-bit QROM)
//!
//! ZERO projections: produces one real serialized proof (`XmssWarpProof::to_bytes()`) verified
//! end-to-end by `verify_xmss_warp(&public_inputs, &proof_bytes) -> Result<(), VerifyError>`!

use std::time::{Duration, Instant};

use rayon::prelude::*;

use crate::codec::{ByteReader, ByteWriter, CodecError};
use crate::field::K;
use crate::frs::{BinaryFrsPfa, FrsL0Spec};
use crate::keccak384::{Digest384, Transcript, keccak_count, reset_keccak_count};
use crate::keccak_gkr::{
    BatchCircuitProof, SLOTS_LOG, prove_batched_circuits_with_arena, verify_batched_circuits,
};
use crate::merkle::{MerkleTree, PrunedMerklePublic, PrunedMerkleWitness};
use crate::merkle_wrap::{MerkleWrapProof, prove_merkle_wrap, verify_merkle_wrap};
use crate::ntt::AdditiveNtt;
use crate::warp::{
    WarpParams, WarpProof, commit_witness_frs_2lanes_with_scratch,
    commit_witness_frs_with_scratch, commit_witness_only_with_scratch,
    warp_accumulate_prove_batched_with_arena, warp_accumulate_verify_batched_ex,
};
use crate::whir_decider::{
    L0CodeMode, SecurityLevel, WhirConfig, WhirProof, prove_whir_decider_with_inputs,
    verify_whir_decider, verify_whir_decider_ex,
};
use crate::xmss_direct::{
    DirectXmssPublicKey, DirectXmssSignature, VERIFY_PERMS_PER_SIG, build_direct_xmss_witness_k,
};

pub const PROOF_MAGIC: [u8; 8] = *b"KWARP04\0";
pub const WRAPPED_PROOF_MAGIC: [u8; 8] = *b"KWRP04W\0";
pub const WARP_M: usize = 8;
pub const WARP_K0: usize = 6;
pub const WARP_LOG_INV_RATE: usize = 2; // Rate 1/4

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyError {
    Codec(CodecError),
    PublicInputMismatch(&'static str),
    Circuit(&'static str),
    Warp(&'static str),
    Whir(&'static str),
    MerkleWrap(&'static str),
}

impl From<CodecError> for VerifyError {
    fn from(e: CodecError) -> Self {
        VerifyError::Codec(e)
    }
}

/// Public statement proved & verified: `M = 8` batches of `sigs_per_batch` `leanXMSS` signatures
/// (`8 * sigs_per_batch` total signatures) under the chosen QROM security level & L0 code mode.
#[derive(Clone, Debug)]
pub struct XmssWarpPublicInputs {
    pub security: SecurityLevel,
    pub l0_mode: L0CodeMode,
    pub m_batches: usize,
    pub sigs_per_batch: usize,
    /// `pks[batch][sig]` (`m_batches` × `sigs_per_batch`).
    pub pks: Vec<Vec<DirectXmssPublicKey>>,
    /// `msgs[batch][sig]` (`m_batches` × `sigs_per_batch`).
    pub msgs: Vec<Vec<[u64; 4]>>,
}

impl XmssWarpPublicInputs {
    pub fn total_sigs(&self) -> usize {
        self.m_batches * self.sigs_per_batch
    }

    pub fn perm_log_b(&self) -> usize {
        let active = self.sigs_per_batch * VERIFY_PERMS_PER_SIG;
        let padded = active.next_power_of_two().max(16);
        padded.trailing_zeros() as usize
    }

    pub fn mu(&self) -> usize {
        self.perm_log_b() + SLOTS_LOG
    }

    /// Deterministically hash all public inputs into the Fiat-Shamir Keccak-384 transcript!
    pub fn absorb_into(&self, tr: &mut Transcript) {
        tr.absorb_u64(self.security.to_u8() as u64);
        tr.absorb_u64(self.l0_mode.to_u8() as u64);
        tr.absorb_u64(self.m_batches as u64);
        tr.absorb_u64(self.sigs_per_batch as u64);
        tr.absorb_u64(self.perm_log_b() as u64);
        for (batch_pks, batch_msgs) in self.pks.iter().zip(&self.msgs) {
            for (pk, msg) in batch_pks.iter().zip(batch_msgs) {
                tr.absorb_u64(pk.root[0]);
                tr.absorb_u64(pk.root[1]);
                tr.absorb_u64(pk.public_param[0]);
                tr.absorb_u64(pk.public_param[1]);
                for &w in msg {
                    tr.absorb_u64(w);
                }
            }
        }
    }
}

/// Complete serialized end-to-end proof for `8 * sigs_per_batch` `leanXMSS` signatures
/// using ONE sound Batched Single-GKR + Direct XMSS Wiring proof across all `M = 8` batches!
#[derive(Clone, Debug)]
pub struct XmssWarpProof {
    pub security: SecurityLevel,
    pub l0_mode: L0CodeMode,
    pub m_batches: usize,
    pub sigs_per_batch: usize,
    pub b: usize,
    pub batch_roots: Vec<Digest384>,
    /// ONE single `(b + log2(M))`-height Depth-12 Keccak GKR + Direct XMSS Wiring proof (`~60 KiB` vs `456 KiB`!).
    pub batched_circuit: BatchCircuitProof,
    pub warp_proof: WarpProof,
    pub whir_proof: WhirProof,
}

fn derive_warp_and_whir(
    m_batches: usize,
    mu: usize,
    security: SecurityLevel,
    l0_mode: L0CodeMode,
    override_grind: Option<u32>,
) -> (WarpParams, WhirConfig) {
    derive_warp_and_whir_ex(m_batches, mu, security, l0_mode, 0, override_grind)
}

/// Derive outer `WARP-8` + `WHIR` parameters with optional `+extra_queries` union-bound margin
/// (`extra_queries = 1` in Merkle-Only "WARP-then-Wrap" per Lean 4 `warp_then_wrap_shared_ro_qrom`!).
fn derive_warp_and_whir_ex(
    m_batches: usize,
    mu: usize,
    security: SecurityLevel,
    l0_mode: L0CodeMode,
    extra_queries: usize,
    override_grind: Option<u32>,
) -> (WarpParams, WhirConfig) {
    let mut whir_cfg =
        WhirConfig::derive_with_mode_ex(mu, security, l0_mode, false, extra_queries);
    let mut warp_params = match l0_mode {
        L0CodeMode::BinaryRsJohnson => {
            let (q, g) = security.warp_l0_params_for_rate(WARP_LOG_INV_RATE);
            WarpParams::rs(
                m_batches,
                mu,
                WARP_K0,
                WARP_LOG_INV_RATE,
                q + extra_queries,
                g,
            )
        }
        L0CodeMode::BinaryRsHalfJohnson => {
            let (q, g) = security.warp_l0_params_for_rate(1);
            WarpParams::rs(m_batches, mu, WARP_K0, 1, q + extra_queries, g)
        }
        L0CodeMode::BinaryRsDualRateCompact => {
            let k0 = whir_cfg.folds[0];
            let (q, g) = security.warp_l0_params_for_rate(1);
            WarpParams::rs(m_batches, mu, k0, 1, q + extra_queries, g)
        }
        L0CodeMode::Factor641BinaryFrsCapacity => {
            let frs = whir_cfg.l0_frs.as_ref().expect("FRS spec present");
            let q = frs.capacity_queries(security.rbr_bits(), whir_cfg.query_grind_bits)
                + extra_queries;
            WarpParams::frs(m_batches, frs, q, whir_cfg.query_grind_bits)
        }
    };
    if let Some(g) = override_grind {
        warp_params.query_grind_bits = g;
        whir_cfg.query_grind_bits = g;
        if whir_cfg.fold_grind_bits > 0 {
            whir_cfg.fold_grind_bits = g.min(whir_cfg.fold_grind_bits);
        }
        if whir_cfg.batch_grind_bits > 0 {
            whir_cfg.batch_grind_bits = g.min(whir_cfg.batch_grind_bits);
        }
    }
    (warp_params, whir_cfg)
}

impl XmssWarpProof {
    /// Exact serialized binary representation (`to_bytes().len()` is the real proof size in bytes!).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mu = self.b + SLOTS_LOG;
        let whir_cfg = WhirConfig::derive_with_mode(mu, self.security, self.l0_mode);
        let mut w = ByteWriter::new();
        w.write_bytes(&PROOF_MAGIC);
        w.write_u8(self.security.to_u8());
        w.write_u8(self.l0_mode.to_u8());
        w.write_u32(self.m_batches as u32);
        w.write_u32(self.sigs_per_batch as u32);
        w.write_u32(self.b as u32);
        for root in &self.batch_roots {
            w.write_digest(root);
        }
        self.batched_circuit.write(&mut w);
        self.warp_proof.write(&mut w);
        self.whir_proof.write(&mut w, &whir_cfg);
        w.into_bytes()
    }

    /// Exact component byte breakdown (sums to `to_bytes().len()`!).
    pub fn component_bytes(&self) -> ProofSizeBreakdown {
        let mu = self.b + SLOTS_LOG;
        let whir_cfg = WhirConfig::derive_with_mode(mu, self.security, self.l0_mode);

        let header = 8 + 2 + 12 + self.batch_roots.len() * 48;

        let mut bw_circ = ByteWriter::new();
        self.batched_circuit.write(&mut bw_circ);
        let circuits = bw_circ.into_bytes().len();

        let mut bw_warp = ByteWriter::new();
        self.warp_proof.write(&mut bw_warp);
        let warp = bw_warp.into_bytes().len();

        let mut bw_whir = ByteWriter::new();
        self.whir_proof.write(&mut bw_whir, &whir_cfg);
        let whir = bw_whir.into_bytes().len();

        ProofSizeBreakdown {
            header,
            circuits,
            warp,
            whir,
            total: header + circuits + warp + whir,
        }
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CodecError> {
        let mut r = ByteReader::new(bytes);
        if r.read_bytes(8)? != PROOF_MAGIC {
            return Err(CodecError::InvalidMagic);
        }
        let security = SecurityLevel::from_u8(r.read_u8()?)?;
        let l0_mode = L0CodeMode::from_u8(r.read_u8()?)?;
        let m_batches = r.read_u32()? as usize;
        let sigs_per_batch = r.read_u32()? as usize;
        let b = r.read_u32()? as usize;
        if !m_batches.is_power_of_two() || m_batches == 0 || m_batches > 64 || b < 4 || b > 24 {
            return Err(CodecError::InvalidLength);
        }
        let m_log = m_batches.trailing_zeros() as usize;
        let mu = b + SLOTS_LOG;
        let (warp_params, whir_cfg) = derive_warp_and_whir(m_batches, mu, security, l0_mode, None);

        let mut batch_roots = Vec::with_capacity(m_batches);
        for _ in 0..m_batches {
            batch_roots.push(r.read_digest()?);
        }
        let batched_circuit = BatchCircuitProof::read(&mut r, b + m_log)?;
        let warp_proof = WarpProof::read(&mut r, &warp_params)?;
        let whir_proof = WhirProof::read(&mut r, &whir_cfg)?;
        r.finish()?;

        Ok(Self {
            security,
            l0_mode,
            m_batches,
            sigs_per_batch,
            b,
            batch_roots,
            batched_circuit,
            warp_proof,
            whir_proof,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ProofSizeBreakdown {
    pub header: usize,
    pub circuits: usize,
    pub warp: usize,
    pub whir: usize,
    pub total: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct ProverTimings {
    pub witness_build: Duration,
    pub leaf_commit: Duration,
    pub keccak_gkr_and_wiring: Duration,
    pub warp_accumulate: Duration,
    pub whir_decider: Duration,
    pub serialize: Duration,
    pub total: Duration,
    pub total_keccak_perms: u64,
}

/// Optional grinding override & optional prebuilt `BinaryFrsPfa` for fast benchmarks/tests.
/// Production uses `override_grind = None`, enforcing exact 100b/128b QROM PoW!
pub fn prove_xmss_warp_with_opt(
    pub_in: &XmssWarpPublicInputs,
    sigs: &[Vec<DirectXmssSignature>],
    ntt: &AdditiveNtt,
    pfa_opt: Option<&BinaryFrsPfa>,
    override_grind: Option<u32>,
) -> Result<(XmssWarpProof, Vec<u8>, ProverTimings), &'static str> {
    if pub_in.pks.len() != pub_in.m_batches
        || pub_in.msgs.len() != pub_in.m_batches
        || sigs.len() != pub_in.m_batches
    {
        return Err("batch count mismatch");
    }

    reset_keccak_count();
    let t_total = Instant::now();
    let b = pub_in.perm_log_b();
    let mu = b + SLOTS_LOG;
    let (warp_params, whir_cfg) = derive_warp_and_whir(
        pub_in.m_batches,
        mu,
        pub_in.security,
        pub_in.l0_mode,
        override_grind,
    );

    // 1. Direct `leanXMSS` Batch Witness Generation (parallel across all `M = 8` batches, ZERO VM cycles!)
    let t0 = Instant::now();
    let witnesses_res: Result<Vec<Vec<K>>, &'static str> = (0..pub_in.m_batches)
        .into_par_iter()
        .map(|m| {
            let (wk, b_actual) =
                build_direct_xmss_witness_k(&pub_in.pks[m], &pub_in.msgs[m], &sigs[m])?;
            debug_assert_eq!(b_actual, b);
            Ok(wk)
        })
        .collect();
    let witnesses_k = witnesses_res?;
    let witness_build = t0.elapsed();

    // 2. Commit all `M` batch polynomials `Q_m` via either Additive NTT (Binary-RS) OR Factor-641 Binary FRS!
    let t1 = Instant::now();
    let owned_pfa: Option<BinaryFrsPfa> = if pub_in.l0_mode == L0CodeMode::Factor641BinaryFrsCapacity
        && pfa_opt.is_none()
    {
        Some(FrsL0Spec::for_mu(mu).build_pfa())
    } else {
        None
    };
    let committed: Vec<_> = match pub_in.l0_mode {
        L0CodeMode::BinaryRsJohnson
        | L0CodeMode::BinaryRsHalfJohnson
        | L0CodeMode::BinaryRsDualRateCompact => {
            let sc_len = if warp_params.log_inv_rate >= 1 && warp_params.lane_msg_len() >= 16 {
                if warp_params.lanes() < 32 {
                    warp_params.lanes() * warp_params.lane_msg_len()
                } else {
                    warp_params.lanes() * (warp_params.lane_msg_len() >> 1)
                }
            } else {
                warp_params.lanes() * warp_params.block_len()
            };
            let mut enc_scratch: Vec<K> = unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(sc_len) };
            witnesses_k
                .into_iter()
                .map(|wk| commit_witness_only_with_scratch(&warp_params, ntt, wk, &mut enc_scratch))
                .collect()
        }
        L0CodeMode::Factor641BinaryFrsCapacity => {
            let pfa = pfa_opt.or(owned_pfa.as_ref()).unwrap();
            if warp_params.lanes() == 2 {
                let mut grid2: Vec<[K; 2]> =
                    unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(pfa.n) };
                witnesses_k
                    .into_iter()
                    .map(|wk| {
                        commit_witness_frs_2lanes_with_scratch(&warp_params, pfa, wk, &mut grid2)
                    })
                    .collect()
            } else {
                let mut grids: Vec<Vec<K>> = (0..warp_params.lanes())
                    .map(|_| unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(pfa.n) })
                    .collect();
                witnesses_k
                    .into_iter()
                    .map(|wk| commit_witness_frs_with_scratch(&warp_params, pfa, wk, &mut grids))
                    .collect()
            }
        }
    };
    let batch_roots: Vec<Digest384> = committed.iter().map(|c| c.claim.root).collect();
    let leaf_commit = t1.elapsed();

    // Seed unified Fiat-Shamir Keccak-384 transcript with public inputs + ALL `M` batch Merkle roots!
    let mut tr = Transcript::new(b"keccak-warp-v1/e2e-xmss-batched/v1");
    pub_in.absorb_into(&mut tr);
    for root in &batch_roots {
        tr.absorb_digest(root);
    }

    // 3. ONE Single Batched Depth-12 Standard 24-Round Keccak-f[1600] GKR + Direct XMSS Wiring!
    let t2 = Instant::now();
    let w_refs: Vec<&[K]> = committed.iter().map(|c| c.witness.as_slice()).collect();
    let (batched_circuit, batched_spec, gkr_arena) =
        prove_batched_circuits_with_arena(&w_refs, b, &pub_in.pks, &pub_in.msgs, &mut tr);
    let keccak_gkr_and_wiring = t2.elapsed();

    // 4. Binary-Field WARP M-to-1 Linear-Time Accumulation (AVX-512 `E256x4`, ZERO NTTs, reuses GKR arena!)
    let t3 = Instant::now();
    let (warp_proof, acc_witness) = warp_accumulate_prove_batched_with_arena(
        &warp_params,
        &committed,
        &batched_spec,
        gkr_arena,
        &mut tr,
    );
    let warp_accumulate = t3.elapsed();

    // 5. Terminal Multi-Level Affine-Combiner WHIR Opening Decider (streaming directly from `acc_witness.tree`!)
    let t4 = Instant::now();
    let whir_proof =
        prove_whir_decider_with_inputs(&whir_cfg, ntt, &acc_witness, Some(&committed), &mut tr);
    let whir_decider = t4.elapsed();

    let proof = XmssWarpProof {
        security: pub_in.security,
        l0_mode: pub_in.l0_mode,
        m_batches: pub_in.m_batches,
        sigs_per_batch: pub_in.sigs_per_batch,
        b,
        batch_roots,
        batched_circuit,
        warp_proof,
        whir_proof,
    };

    let t5 = Instant::now();
    let bytes = proof.to_bytes();
    let serialize = t5.elapsed();
    let total = t_total.elapsed();
    let total_keccak_perms = keccak_count();

    Ok((
        proof,
        bytes,
        ProverTimings {
            witness_build,
            leaf_commit,
            keccak_gkr_and_wiring,
            warp_accumulate,
            whir_decider,
            serialize,
            total,
            total_keccak_perms,
        },
    ))
}

/// Production end-to-end prover (full 100-bit or 128-bit QROM PoW grinding, zero overrides!).
pub fn prove_xmss_warp(
    pub_in: &XmssWarpPublicInputs,
    sigs: &[Vec<DirectXmssSignature>],
    ntt: &AdditiveNtt,
) -> Result<(XmssWarpProof, Vec<u8>, ProverTimings), &'static str> {
    prove_xmss_warp_with_opt(pub_in, sigs, ntt, None, None)
}

/// Production end-to-end prover accepting a prebuilt `BinaryFrsPfa` plan (avoids rebuilding PFA across runs).
pub fn prove_xmss_warp_with_pfa(
    pub_in: &XmssWarpPublicInputs,
    sigs: &[Vec<DirectXmssSignature>],
    ntt: &AdditiveNtt,
    pfa: Option<&BinaryFrsPfa>,
) -> Result<(XmssWarpProof, Vec<u8>, ProverTimings), &'static str> {
    prove_xmss_warp_with_opt(pub_in, sigs, ntt, pfa, None)
}

/// Standalone end-to-end verifier checking EVERY serialized byte, EVERY Fiat-Shamir challenge,
/// EVERY GKR & wiring sumcheck round, EVERY WARP query & pruned Keccak-384 Merkle path,
/// AND the terminal multi-level affine-combiner WHIR opening!
pub fn verify_xmss_warp_with_opt(
    pub_in: &XmssWarpPublicInputs,
    proof_bytes: &[u8],
    override_grind: Option<u32>,
) -> Result<(), VerifyError> {
    let proof = XmssWarpProof::from_bytes(proof_bytes)?;
    if proof.security != pub_in.security
        || proof.l0_mode != pub_in.l0_mode
        || proof.m_batches != pub_in.m_batches
        || proof.sigs_per_batch != pub_in.sigs_per_batch
        || proof.b != pub_in.perm_log_b()
    {
        return Err(VerifyError::PublicInputMismatch(
            "proof header does not match public inputs",
        ));
    }
    if pub_in.pks.len() != pub_in.m_batches || pub_in.msgs.len() != pub_in.m_batches {
        return Err(VerifyError::PublicInputMismatch("batch count mismatch"));
    }

    let b = proof.b;
    let mu = b + SLOTS_LOG;
    let (warp_params, whir_cfg) = derive_warp_and_whir(
        pub_in.m_batches,
        mu,
        pub_in.security,
        pub_in.l0_mode,
        override_grind,
    );

    // 1. Reconstruct unified Fiat-Shamir Keccak-384 transcript
    let mut tr = Transcript::new(b"keccak-warp-v1/e2e-xmss-batched/v1");
    pub_in.absorb_into(&mut tr);
    for root in &proof.batch_roots {
        tr.absorb_digest(root);
    }

    // 2. Verify ONE single Batched Depth-12 Keccak-f[1600] GKR + Direct XMSS Wiring across all `M` batches!
    let batched_spec = verify_batched_circuits(
        &proof.batched_circuit,
        b,
        &pub_in.pks,
        &pub_in.msgs,
        &mut tr,
    )
    .map_err(VerifyError::Circuit)?;

    // 3. Verify Binary-Field WARP M-to-1 Linear-Time Accumulation
    let acc_claim = warp_accumulate_verify_batched_ex(
        &warp_params,
        &proof.batch_roots,
        &batched_spec,
        &proof.warp_proof,
        &mut tr,
        None,
    )
    .map_err(VerifyError::Warp)?;

    // 4. Verify Terminal Multi-Level Affine-Combiner WHIR Opening Decider
    verify_whir_decider(&whir_cfg, &acc_claim, &proof.whir_proof, &mut tr)
        .map_err(VerifyError::Whir)?;

    Ok(())
}

/// Production standalone end-to-end verifier (`verify_xmss_warp(&public_inputs, &proof_bytes)`).
pub fn verify_xmss_warp(
    pub_in: &XmssWarpPublicInputs,
    proof_bytes: &[u8],
) -> Result<(), VerifyError> {
    verify_xmss_warp_with_opt(pub_in, proof_bytes, None)
}

// =============================================================================
// PQ-Safe Merkle-Only "WARP-then-Wrap" End-to-End Prover & Verifier (Milestone 7)
// =============================================================================

/// Complete serialized Merkle-Only "WARP-then-Wrap" end-to-end proof (`KWRP03W\0`):
/// - Outer `WARP-8` + `WHIR` proofs serialize opened leaves & sumchecks ONLY (ZERO outer Merkle siblings!),
///   with strict Lean 4 **`+1` query union-bound margin** on BOTH outer and wrap proofs!
/// - Replaces ALL `M + 1 + whir_levels` outer Keccak-384 Merkle sibling trees with ONE single
///   PQ-safe `E256` + `Keccak-384` Depth-12 standard-24-round Keccak GKR + Factor-641 `K`-L0 WHIR proof!
#[derive(Clone, Debug)]
pub struct XmssWarpWrappedProof {
    pub security: SecurityLevel,
    pub l0_mode: L0CodeMode,
    pub m_batches: usize,
    pub sigs_per_batch: usize,
    pub b: usize,
    pub batch_roots: Vec<Digest384>,
    /// ONE single Batched `(b + log2(M))`-height Depth-12 Keccak GKR + Direct XMSS Wiring proof (`~60 KiB`!).
    pub batched_circuit: BatchCircuitProof,
    /// Outer `WARP-8` proof (serialized with `include_siblings = false`!).
    pub warp_proof: WarpProof,
    /// Outer `WHIR` proof (serialized with `include_siblings = false`!).
    pub whir_proof: WhirProof,
    /// Single terminal PQ-safe `E256` + `Keccak-384` wrap proof verifying all outer Merkle paths.
    pub merkle_wrap: MerkleWrapProof,
}

#[derive(Clone, Copy, Debug)]
pub struct WrappedProofSizeBreakdown {
    pub header: usize,
    pub circuits: usize,
    pub warp_no_sibs: usize,
    pub whir_no_sibs: usize,
    pub merkle_wrap: usize,
    pub total: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct WrappedProverTimings {
    pub witness_build: Duration,
    pub leaf_commit: Duration,
    pub keccak_gkr_and_wiring: Duration,
    pub warp_accumulate: Duration,
    pub whir_decider: Duration,
    pub merkle_wrap: Duration,
    pub serialize: Duration,
    pub total: Duration,
    pub total_keccak_perms: u64,
    pub outer_siblings_replaced: usize,
    pub wrap_b: usize,
}

impl XmssWarpWrappedProof {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mu = self.b + SLOTS_LOG;
        let (_, whir_cfg) =
            derive_warp_and_whir_ex(self.m_batches, mu, self.security, self.l0_mode, 1, None);
        let mut w = ByteWriter::new();
        w.write_bytes(&WRAPPED_PROOF_MAGIC);
        w.write_u8(self.security.to_u8());
        w.write_u8(self.l0_mode.to_u8());
        w.write_u32(self.m_batches as u32);
        w.write_u32(self.sigs_per_batch as u32);
        w.write_u32(self.b as u32);
        for root in &self.batch_roots {
            w.write_digest(root);
        }
        self.batched_circuit.write(&mut w);
        self.warp_proof.write_ex(&mut w, false);
        self.whir_proof.write_ex(&mut w, &whir_cfg, false);
        self.merkle_wrap.write(&mut w, self.security);
        w.into_bytes()
    }

    pub fn component_bytes(&self) -> WrappedProofSizeBreakdown {
        let mu = self.b + SLOTS_LOG;
        let (_, whir_cfg) =
            derive_warp_and_whir_ex(self.m_batches, mu, self.security, self.l0_mode, 1, None);

        let header = 8 + 2 + 12 + self.batch_roots.len() * 48;

        let mut bw_circ = ByteWriter::new();
        self.batched_circuit.write(&mut bw_circ);
        let circuits = bw_circ.into_bytes().len();

        let mut bw_warp = ByteWriter::new();
        self.warp_proof.write_ex(&mut bw_warp, false);
        let warp_no_sibs = bw_warp.into_bytes().len();

        let mut bw_whir = ByteWriter::new();
        self.whir_proof.write_ex(&mut bw_whir, &whir_cfg, false);
        let whir_no_sibs = bw_whir.into_bytes().len();

        let mut bw_wrap = ByteWriter::new();
        self.merkle_wrap.write(&mut bw_wrap, self.security);
        let merkle_wrap = bw_wrap.into_bytes().len();

        WrappedProofSizeBreakdown {
            header,
            circuits,
            warp_no_sibs,
            whir_no_sibs,
            merkle_wrap,
            total: header + circuits + warp_no_sibs + whir_no_sibs + merkle_wrap,
        }
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CodecError> {
        let mut r = ByteReader::new(bytes);
        if r.read_bytes(8)? != WRAPPED_PROOF_MAGIC {
            return Err(CodecError::InvalidMagic);
        }
        let security = SecurityLevel::from_u8(r.read_u8()?)?;
        let l0_mode = L0CodeMode::from_u8(r.read_u8()?)?;
        let m_batches = r.read_u32()? as usize;
        let sigs_per_batch = r.read_u32()? as usize;
        let b = r.read_u32()? as usize;
        if !m_batches.is_power_of_two() || m_batches == 0 || m_batches > 64 || b < 4 || b > 24 {
            return Err(CodecError::InvalidLength);
        }
        let m_log = m_batches.trailing_zeros() as usize;
        let mu = b + SLOTS_LOG;
        let (warp_params, whir_cfg) =
            derive_warp_and_whir_ex(m_batches, mu, security, l0_mode, 1, None);

        let mut batch_roots = Vec::with_capacity(m_batches);
        for _ in 0..m_batches {
            batch_roots.push(r.read_digest()?);
        }
        let batched_circuit = BatchCircuitProof::read(&mut r, b + m_log)?;
        let warp_proof = WarpProof::read_ex(&mut r, &warp_params, false)?;
        let whir_proof = WhirProof::read_ex(&mut r, &whir_cfg, false)?;
        let merkle_wrap = MerkleWrapProof::read(&mut r, security)?;
        r.finish()?;

        Ok(Self {
            security,
            l0_mode,
            m_batches,
            sigs_per_batch,
            b,
            batch_roots,
            batched_circuit,
            warp_proof,
            whir_proof,
            merkle_wrap,
        })
    }
}

/// Collect all prover-side `PrunedMerkleWitness` trees in the EXACT canonical order verified by
/// `warp_accumulate_verify_weighted_ex` followed by `verify_whir_decider_ex`.
fn collect_outer_merkle_witnesses(
    warp_params: &WarpParams,
    whir_cfg: &WhirConfig,
    batch_roots: &[Digest384],
    warp_proof: &WarpProof,
    whir_proof: &WhirProof,
) -> Vec<PrunedMerkleWitness> {
    let mut witnesses = Vec::with_capacity(batch_roots.len() + 1 + whir_cfg.folds.len());
    let l0_blocks = warp_params.block_len();
    for (root, opening) in batch_roots.iter().zip(&warp_proof.input_openings) {
        witnesses.push(MerkleTree::witness_from_opening_padded(
            root, l0_blocks, opening,
        ));
    }
    witnesses.push(MerkleTree::witness_from_opening_padded(
        &warp_proof.acc_claim.root,
        l0_blocks,
        &warp_proof.acc_opening,
    ));

    let mut cur_root = warp_proof.acc_claim.root;
    let mut cur_mu = whir_cfg.mu;
    for (level, lvl) in whir_proof.intermediate.iter().enumerate() {
        let k = whir_cfg.folds[level];
        let mu_next = cur_mu - k;
        let block_len = if level == 0 && whir_cfg.l0_mode == L0CodeMode::Factor641BinaryFrsCapacity {
            whir_cfg.l0_frs.as_ref().unwrap().num_blocks
        } else {
            1usize << (mu_next + whir_cfg.log_inv_rates[level])
        };
        witnesses.push(MerkleTree::witness_from_opening_padded(
            &cur_root,
            block_len,
            &lvl.opening,
        ));
        cur_root = lvl.next_root;
        cur_mu = mu_next;
    }
    let last_idx = whir_cfg.folds.len() - 1;
    let k_last = whir_cfg.folds[last_idx];
    let mu_final = cur_mu - k_last;
    let final_blocks = 1usize << (mu_final + whir_cfg.log_inv_rates[last_idx]);
    witnesses.push(MerkleTree::witness_from_opening_padded(
        &cur_root,
        final_blocks,
        &whir_proof.final_level.opening,
    ));
    witnesses
}

/// End-to-end PQ-safe Merkle-Only "WARP-then-Wrap" prover (`extra_queries = +1` on BOTH outer & wrap!).
pub fn prove_xmss_warp_wrapped_with_opt(
    pub_in: &XmssWarpPublicInputs,
    sigs: &[Vec<DirectXmssSignature>],
    ntt: &AdditiveNtt,
    outer_pfa_opt: Option<&BinaryFrsPfa>,
    wrap_pfa_opt: Option<&BinaryFrsPfa>,
    override_grind: Option<u32>,
) -> Result<(XmssWarpWrappedProof, Vec<u8>, WrappedProverTimings), &'static str> {
    if pub_in.pks.len() != pub_in.m_batches
        || pub_in.msgs.len() != pub_in.m_batches
        || sigs.len() != pub_in.m_batches
    {
        return Err("batch count mismatch");
    }

    reset_keccak_count();
    let t_total = Instant::now();
    let b = pub_in.perm_log_b();
    let mu = b + SLOTS_LOG;
    // Strict Lean 4 `warp_then_wrap_shared_ro_qrom` union-bound `+1` query margin on OUTER proof!
    let (warp_params, whir_cfg) = derive_warp_and_whir_ex(
        pub_in.m_batches,
        mu,
        pub_in.security,
        pub_in.l0_mode,
        1,
        override_grind,
    );

    // 1. Direct `leanXMSS` Batch Witness Generation (parallel across all `M = 8` batches!)
    let t0 = Instant::now();
    let witnesses_res: Result<Vec<Vec<K>>, &'static str> = (0..pub_in.m_batches)
        .into_par_iter()
        .map(|m| {
            let (wk, b_actual) =
                build_direct_xmss_witness_k(&pub_in.pks[m], &pub_in.msgs[m], &sigs[m])?;
            debug_assert_eq!(b_actual, b);
            Ok(wk)
        })
        .collect();
    let witnesses_k = witnesses_res?;
    let witness_build = t0.elapsed();

    // 2. Commit all `M` batch polynomials `Q_m`
    let t1 = Instant::now();
    let owned_pfa: Option<BinaryFrsPfa> = if pub_in.l0_mode == L0CodeMode::Factor641BinaryFrsCapacity
        && outer_pfa_opt.is_none()
    {
        Some(FrsL0Spec::for_mu(mu).build_pfa())
    } else {
        None
    };
    let committed: Vec<_> = match pub_in.l0_mode {
        L0CodeMode::BinaryRsJohnson
        | L0CodeMode::BinaryRsHalfJohnson
        | L0CodeMode::BinaryRsDualRateCompact => {
            let sc_len = if warp_params.log_inv_rate >= 1 && warp_params.lane_msg_len() >= 16 {
                if warp_params.lanes() < 32 {
                    warp_params.lanes() * warp_params.lane_msg_len()
                } else {
                    warp_params.lanes() * (warp_params.lane_msg_len() >> 1)
                }
            } else {
                warp_params.lanes() * warp_params.block_len()
            };
            let mut enc_scratch: Vec<K> = unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(sc_len) };
            witnesses_k
                .into_iter()
                .map(|wk| commit_witness_only_with_scratch(&warp_params, ntt, wk, &mut enc_scratch))
                .collect()
        }
        L0CodeMode::Factor641BinaryFrsCapacity => {
            let pfa = outer_pfa_opt.or(owned_pfa.as_ref()).unwrap();
            if warp_params.lanes() == 2 {
                let mut grid2: Vec<[K; 2]> =
                    unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(pfa.n) };
                witnesses_k
                    .into_iter()
                    .map(|wk| {
                        commit_witness_frs_2lanes_with_scratch(&warp_params, pfa, wk, &mut grid2)
                    })
                    .collect()
            } else {
                let mut grids: Vec<Vec<K>> = (0..warp_params.lanes())
                    .map(|_| unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(pfa.n) })
                    .collect();
                witnesses_k
                    .into_iter()
                    .map(|wk| commit_witness_frs_with_scratch(&warp_params, pfa, wk, &mut grids))
                    .collect()
            }
        }
    };
    let batch_roots: Vec<Digest384> = committed.iter().map(|c| c.claim.root).collect();
    let leaf_commit = t1.elapsed();

    // Seed unified Fiat-Shamir Keccak-384 transcript (domain-separated for batched wrapped mode!)
    let mut tr = Transcript::new(b"keccak-warp-v1/e2e-xmss-batched-wrapped/v1");
    pub_in.absorb_into(&mut tr);
    for root in &batch_roots {
        tr.absorb_digest(root);
    }

    // 3. ONE Single Batched Depth-12 Standard 24-Round Keccak-f[1600] GKR + Direct XMSS Wiring!
    let t2 = Instant::now();
    let w_refs: Vec<&[K]> = committed.iter().map(|c| c.witness.as_slice()).collect();
    let (batched_circuit, batched_spec, gkr_arena) =
        prove_batched_circuits_with_arena(&w_refs, b, &pub_in.pks, &pub_in.msgs, &mut tr);
    let keccak_gkr_and_wiring = t2.elapsed();

    // 4. Outer Binary-Field WARP-8 Accumulation (+1 L0 query margin, reuses GKR arena!)
    let t3 = Instant::now();
    let (mut warp_proof, acc_witness) = warp_accumulate_prove_batched_with_arena(
        &warp_params,
        &committed,
        &batched_spec,
        gkr_arena,
        &mut tr,
    );
    let warp_accumulate = t3.elapsed();

    // 5. Outer Terminal WHIR Opening (+1 query margin at every level, streaming L0 leaves!)
    let t4 = Instant::now();
    let mut whir_proof =
        prove_whir_decider_with_inputs(&whir_cfg, ntt, &acc_witness, Some(&committed), &mut tr);
    let whir_decider = t4.elapsed();

    // 6. Merkle-Only "WARP-then-Wrap": prove ALL outer Keccak-384 Merkle sibling trees in ONE shot
    //    continuing the EXACT SAME unified Fiat-Shamir transcript `tr`, with `+1` wrap query margin!
    let t_wrap = Instant::now();
    let merkle_witnesses = collect_outer_merkle_witnesses(
        &warp_params,
        &whir_cfg,
        &batch_roots,
        &warp_proof,
        &whir_proof,
    );
    let outer_siblings_replaced: usize = merkle_witnesses.iter().map(|w| w.siblings.len()).sum();
    let merkle_wrap_proof = prove_merkle_wrap(
        &merkle_witnesses,
        pub_in.security,
        ntt,
        wrap_pfa_opt,
        override_grind,
        &mut tr,
    )?;
    let wrap_b = merkle_wrap_proof.b_wrap;
    let merkle_wrap_dur = t_wrap.elapsed();

    // Strip all outer sibling vectors in memory too so `XmssWarpWrappedProof` carries ZERO outer siblings!
    warp_proof.acc_opening.siblings.clear();
    for inp in &mut warp_proof.input_openings {
        inp.siblings.clear();
    }
    for lvl in &mut whir_proof.intermediate {
        lvl.opening.siblings.clear();
    }
    whir_proof.final_level.opening.siblings.clear();

    let proof = XmssWarpWrappedProof {
        security: pub_in.security,
        l0_mode: pub_in.l0_mode,
        m_batches: pub_in.m_batches,
        sigs_per_batch: pub_in.sigs_per_batch,
        b,
        batch_roots,
        batched_circuit,
        warp_proof,
        whir_proof,
        merkle_wrap: merkle_wrap_proof,
    };

    let t5 = Instant::now();
    let bytes = proof.to_bytes();
    let serialize = t5.elapsed();
    let total = t_total.elapsed();
    let total_keccak_perms = keccak_count();

    Ok((
        proof,
        bytes,
        WrappedProverTimings {
            witness_build,
            leaf_commit,
            keccak_gkr_and_wiring,
            warp_accumulate,
            whir_decider,
            merkle_wrap: merkle_wrap_dur,
            serialize,
            total,
            total_keccak_perms,
            outer_siblings_replaced,
            wrap_b,
        },
    ))
}

/// Production Merkle-Only "WARP-then-Wrap" prover (full 100b/128b QROM PoW + `+1` union-bound margin!).
pub fn prove_xmss_warp_wrapped(
    pub_in: &XmssWarpPublicInputs,
    sigs: &[Vec<DirectXmssSignature>],
    ntt: &AdditiveNtt,
    outer_pfa: Option<&BinaryFrsPfa>,
    wrap_pfa: Option<&BinaryFrsPfa>,
) -> Result<(XmssWarpWrappedProof, Vec<u8>, WrappedProverTimings), &'static str> {
    prove_xmss_warp_wrapped_with_opt(pub_in, sigs, ntt, outer_pfa, wrap_pfa, None)
}

/// Standalone end-to-end verifier for PQ-safe Merkle-Only "WARP-then-Wrap" (`verify_xmss_warp_wrapped`):
/// Verifies ALL algebraic outer checks (GKR + XMSS wiring + WARP sumcheck/codeword consistency +
/// WHIR folds/OOD/queries/tail), hashes all opened outer leaves, and verifies ALL outer Merkle paths
/// in ONE shot via `verify_merkle_wrap` over `E256` + `Keccak-384`!
pub fn verify_xmss_warp_wrapped_with_opt(
    pub_in: &XmssWarpPublicInputs,
    proof_bytes: &[u8],
    override_grind: Option<u32>,
) -> Result<(), VerifyError> {
    let proof = XmssWarpWrappedProof::from_bytes(proof_bytes)?;
    if proof.security != pub_in.security
        || proof.l0_mode != pub_in.l0_mode
        || proof.m_batches != pub_in.m_batches
        || proof.sigs_per_batch != pub_in.sigs_per_batch
        || proof.b != pub_in.perm_log_b()
    {
        return Err(VerifyError::PublicInputMismatch(
            "wrapped proof header does not match public inputs",
        ));
    }
    if pub_in.pks.len() != pub_in.m_batches || pub_in.msgs.len() != pub_in.m_batches {
        return Err(VerifyError::PublicInputMismatch("batch count mismatch"));
    }

    let b = proof.b;
    let mu = b + SLOTS_LOG;
    let (warp_params, whir_cfg) = derive_warp_and_whir_ex(
        pub_in.m_batches,
        mu,
        pub_in.security,
        pub_in.l0_mode,
        1,
        override_grind,
    );

    let mut tr = Transcript::new(b"keccak-warp-v1/e2e-xmss-batched-wrapped/v1");
    pub_in.absorb_into(&mut tr);
    for root in &proof.batch_roots {
        tr.absorb_digest(root);
    }

    // 1. Verify ONE single Batched Depth-12 Keccak-f[1600] GKR + Direct XMSS Wiring across all `M` batches!
    let batched_spec = verify_batched_circuits(
        &proof.batched_circuit,
        b,
        &pub_in.pks,
        &pub_in.msgs,
        &mut tr,
    )
    .map_err(VerifyError::Circuit)?;

    // 2. Verify outer WARP-8 algebraic checks + collect `M + 1` public Merkle leaf trees
    let mut collected_trees: Vec<PrunedMerklePublic> =
        Vec::with_capacity(pub_in.m_batches + 1 + whir_cfg.folds.len());
    let acc_claim = warp_accumulate_verify_batched_ex(
        &warp_params,
        &proof.batch_roots,
        &batched_spec,
        &proof.warp_proof,
        &mut tr,
        Some(&mut collected_trees),
    )
    .map_err(VerifyError::Warp)?;

    // 3. Verify outer WHIR algebraic checks + collect `whir_levels` public Merkle leaf trees
    verify_whir_decider_ex(
        &whir_cfg,
        &acc_claim,
        &proof.whir_proof,
        &mut tr,
        Some(&mut collected_trees),
    )
    .map_err(VerifyError::Whir)?;

    // 4. Verify ALL collected outer Keccak-384 Merkle trees in ONE shot via PQ-safe `merkle_wrap`!
    verify_merkle_wrap(
        &collected_trees,
        &proof.merkle_wrap,
        pub_in.security,
        override_grind,
        &mut tr,
    )
    .map_err(VerifyError::MerkleWrap)?;

    Ok(())
}

/// Production standalone Merkle-Only "WARP-then-Wrap" verifier.
pub fn verify_xmss_warp_wrapped(
    pub_in: &XmssWarpPublicInputs,
    proof_bytes: &[u8],
) -> Result<(), VerifyError> {
    verify_xmss_warp_wrapped_with_opt(pub_in, proof_bytes, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::E256;
    use crate::xmss_direct::generate_valid_lean_xmss_sig;

    fn make_e2e_fixture(
        m_batches: usize,
        sigs_per_batch: usize,
        security: SecurityLevel,
        l0_mode: L0CodeMode,
    ) -> (XmssWarpPublicInputs, Vec<Vec<DirectXmssSignature>>) {
        let total = m_batches * sigs_per_batch;
        let all: Vec<_> = (0..total as u64)
            .into_par_iter()
            .map(|i| generate_valid_lean_xmss_sig(8000 + i))
            .collect();
        let mut pks = Vec::with_capacity(m_batches);
        let mut msgs = Vec::with_capacity(m_batches);
        let mut sigs = Vec::with_capacity(m_batches);
        for m in 0..m_batches {
            let mut bp = Vec::with_capacity(sigs_per_batch);
            let mut bm = Vec::with_capacity(sigs_per_batch);
            let mut bs = Vec::with_capacity(sigs_per_batch);
            for s in 0..sigs_per_batch {
                let (pk, msg, sig) = &all[m * sigs_per_batch + s];
                bp.push(pk.clone());
                bm.push(*msg);
                bs.push(sig.clone());
            }
            pks.push(bp);
            msgs.push(bm);
            sigs.push(bs);
        }
        let pub_in = XmssWarpPublicInputs {
            security,
            l0_mode,
            m_batches,
            sigs_per_batch,
            pks,
            msgs,
        };
        (pub_in, sigs)
    }

    #[test]
    fn e2e_xmss_warp_completeness_and_all_soundness_tamper_tests() {
        // Test ALL 4 L0 modes: Binary-RS 1/4, Dual-Rate 1/2 (k0=6), Dual-Rate Compact 1/2 (k0=4), & Factor-641 FRS!
        let ntt = AdditiveNtt::new(18);
        for l0_mode in [
            L0CodeMode::BinaryRsJohnson,
            L0CodeMode::BinaryRsHalfJohnson,
            L0CodeMode::BinaryRsDualRateCompact,
            L0CodeMode::Factor641BinaryFrsCapacity,
        ] {
            let (pub_in, sigs) = make_e2e_fixture(WARP_M, 2, SecurityLevel::Qrom100, l0_mode);

            let (proof, proof_bytes, timings) =
                prove_xmss_warp_with_opt(&pub_in, &sigs, &ntt, None, Some(6)).expect("e2e prove");
            assert_eq!(proof_bytes.len(), proof.component_bytes().total);
            assert!(timings.total.as_secs_f64() > 0.0);

            // 0. Honest proof MUST verify!
            assert_eq!(
                verify_xmss_warp_with_opt(&pub_in, &proof_bytes, Some(6)),
                Ok(()),
                "honest proof failed for {l0_mode:?}"
            );

            // 1. Tamper Winternitz chain output -> MUST fail!
            let mut bad_sigs = sigs.clone();
            bad_sigs[3][1].top.chain_vals[0][0] ^= 1;
            let (_, bad_sig_bytes, _) =
                prove_xmss_warp_with_opt(&pub_in, &bad_sigs, &ntt, None, Some(6))
                    .expect("tampered witness proves");
            assert!(
                verify_xmss_warp_with_opt(&pub_in, &bad_sig_bytes, Some(6)).is_err(),
                "corrupted Winternitz chain output MUST fail ({l0_mode:?})"
            );

            // 2. Tamper public key root -> MUST fail!
            let mut bad_pub = pub_in.clone();
            bad_pub.pks[5][0].root[1] ^= 0x80;
            assert!(
                verify_xmss_warp_with_opt(&bad_pub, &proof_bytes, Some(6)).is_err(),
                "corrupted public key root MUST fail ({l0_mode:?})"
            );

            // 3. Tamper batched GKR round poly -> MUST fail!
            let mut bad_gkr = proof.clone();
            bad_gkr.batched_circuit.gkr.layers[4].g_poly[7] += E256::ONE;
            assert!(
                verify_xmss_warp_with_opt(&pub_in, &bad_gkr.to_bytes(), Some(6)).is_err(),
                "corrupted batched GKR round poly MUST fail ({l0_mode:?})"
            );

            // 4. Tamper WARP input leaf -> MUST fail!
            let mut bad_warp_leaf = proof.clone();
            bad_warp_leaf.warp_proof.input_openings[4].leaves[0].1[3] ^= 1;
            assert!(
                verify_xmss_warp_with_opt(&pub_in, &bad_warp_leaf.to_bytes(), Some(6)).is_err(),
                "corrupted WARP leaf MUST fail ({l0_mode:?})"
            );

            // 5. Tamper Merkle sibling -> MUST fail!
            let mut bad_merkle = proof.clone();
            bad_merkle.warp_proof.acc_opening.siblings[0][11] ^= 0x40;
            assert!(
                verify_xmss_warp_with_opt(&pub_in, &bad_merkle.to_bytes(), Some(6)).is_err(),
                "corrupted Merkle sibling MUST fail ({l0_mode:?})"
            );

            // 6. Tamper PoW grinding nonce -> MUST fail!
            let mut bad_pow = proof.clone();
            bad_pow.warp_proof.query_grind_nonce ^= 1;
            assert!(
                verify_xmss_warp_with_opt(&pub_in, &bad_pow.to_bytes(), Some(6)).is_err(),
                "corrupted PoW nonce MUST fail ({l0_mode:?})"
            );

            // 7. Tamper terminal WHIR folded evaluation -> MUST fail!
            let mut bad_whir = proof.clone();
            bad_whir.whir_proof.final_level.folded[0] += E256::ONE;
            assert!(
                verify_xmss_warp_with_opt(&pub_in, &bad_whir.to_bytes(), Some(6)).is_err(),
                "corrupted terminal WHIR evaluation MUST fail ({l0_mode:?})"
            );

            // 8. Also verify 128-bit QROM path (with fold & batch grinding active)!
            let (pub_128, sigs_128) = make_e2e_fixture(WARP_M, 2, SecurityLevel::Qrom128, l0_mode);
            let (_, bytes_128, _) =
                prove_xmss_warp_with_opt(&pub_128, &sigs_128, &ntt, None, Some(6))
                    .expect("e2e 128b prove");
            assert_eq!(
                verify_xmss_warp_with_opt(&pub_128, &bytes_128, Some(6)),
                Ok(()),
                "128-bit QROM failed for {l0_mode:?}"
            );
        }
    }

    #[test]
    fn e2e_merkle_only_warp_then_wrap_completeness_and_all_tamper_tests() {
        let ntt = AdditiveNtt::new(18);
        // Mandatory full negative tamper suite at BOTH 100-bit AND 128-bit QROM!
        for sec in [SecurityLevel::Qrom100, SecurityLevel::Qrom128] {
            let (pub_in, sigs) =
                make_e2e_fixture(WARP_M, 2, sec, L0CodeMode::Factor641BinaryFrsCapacity);
            let (proof, proof_bytes, timings) =
                prove_xmss_warp_wrapped_with_opt(&pub_in, &sigs, &ntt, None, None, Some(6))
                    .expect("wrapped prove");
            assert_eq!(proof_bytes.len(), proof.component_bytes().total);
            assert!(timings.outer_siblings_replaced > 100);

            // 0. Honest wrapped proof MUST verify!
            assert_eq!(
                verify_xmss_warp_wrapped_with_opt(&pub_in, &proof_bytes, Some(6)),
                Ok(()),
                "honest wrapped proof failed at {sec:?}"
            );

            // (a) Tamper ANY opened leaf value -> MUST fail!
            let mut bad_leaf_warp = proof.clone();
            bad_leaf_warp.warp_proof.input_openings[4].leaves[0].1[3] ^= 1;
            assert!(
                verify_xmss_warp_wrapped_with_opt(&pub_in, &bad_leaf_warp.to_bytes(), Some(6))
                    .is_err(),
                "tampered WARP opened leaf MUST fail ({sec:?})"
            );
            let mut bad_leaf_whir = proof.clone();
            bad_leaf_whir.whir_proof.intermediate[0].opening.leaves[0].1[0] ^= 0x80;
            assert!(
                verify_xmss_warp_wrapped_with_opt(&pub_in, &bad_leaf_whir.to_bytes(), Some(6))
                    .is_err(),
                "tampered WHIR opened leaf MUST fail ({sec:?})"
            );

            // (b) Tamper ANY committed root -> MUST fail!
            let mut bad_root_batch = proof.clone();
            bad_root_batch.batch_roots[2][0] ^= 1;
            assert!(
                verify_xmss_warp_wrapped_with_opt(&pub_in, &bad_root_batch.to_bytes(), Some(6))
                    .is_err(),
                "tampered batch root MUST fail ({sec:?})"
            );
            let mut bad_root_whir = proof.clone();
            bad_root_whir.whir_proof.intermediate[0].next_root[17] ^= 1;
            assert!(
                verify_xmss_warp_wrapped_with_opt(&pub_in, &bad_root_whir.to_bytes(), Some(6))
                    .is_err(),
                "tampered WHIR intermediate root MUST fail ({sec:?})"
            );

            // (c) Tamper ANY path bit / query index -> MUST fail!
            let mut bad_idx_warp = proof.clone();
            bad_idx_warp.warp_proof.input_openings[0].leaves[0].0 ^= 1;
            assert!(
                verify_xmss_warp_wrapped_with_opt(&pub_in, &bad_idx_warp.to_bytes(), Some(6))
                    .is_err(),
                "tampered WARP query index / path bit MUST fail ({sec:?})"
            );
            let mut bad_idx_whir = proof.clone();
            bad_idx_whir.whir_proof.final_level.opening.leaves[0].0 ^= 1;
            assert!(
                verify_xmss_warp_wrapped_with_opt(&pub_in, &bad_idx_whir.to_bytes(), Some(6))
                    .is_err(),
                "tampered WHIR query index / path bit MUST fail ({sec:?})"
            );

            // (d) Tamper ANY wrap GKR round poly -> MUST fail!
            let mut bad_wrap_gkr = proof.clone();
            bad_wrap_gkr.merkle_wrap.gkr.layers[5].g_poly[11] += E256::ONE;
            assert!(
                verify_xmss_warp_wrapped_with_opt(&pub_in, &bad_wrap_gkr.to_bytes(), Some(6))
                    .is_err(),
                "tampered wrap GKR round poly MUST fail ({sec:?})"
            );

            // (e) Tamper ANY wrap WHIR opening -> MUST fail!
            let mut bad_wrap_whir_fold = proof.clone();
            bad_wrap_whir_fold.merkle_wrap.whir_proof.final_level.folded[0] += E256::ONE;
            assert!(
                verify_xmss_warp_wrapped_with_opt(&pub_in, &bad_wrap_whir_fold.to_bytes(), Some(6))
                    .is_err(),
                "tampered wrap WHIR folded poly MUST fail ({sec:?})"
            );
            let mut bad_wrap_whir_sib = proof.clone();
            bad_wrap_whir_sib.merkle_wrap.whir_proof.intermediate[0].opening.siblings[0][0] ^= 1;
            assert!(
                verify_xmss_warp_wrapped_with_opt(&pub_in, &bad_wrap_whir_sib.to_bytes(), Some(6))
                    .is_err(),
                "tampered wrap WHIR sibling MUST fail ({sec:?})"
            );

            // (f) Tamper Winternitz chain output in batch 0, batch 3, AND batch 7 -> ALL MUST fail!
            for bad_m in [0usize, 3, 7] {
                let mut bad_sigs = sigs.clone();
                bad_sigs[bad_m][0].top.chain_vals[0][0] ^= 1;
                let (_, bad_sig_bytes, _) =
                    prove_xmss_warp_wrapped_with_opt(&pub_in, &bad_sigs, &ntt, None, None, Some(6))
                        .expect("bad sig proves");
                assert!(
                    verify_xmss_warp_wrapped_with_opt(&pub_in, &bad_sig_bytes, Some(6)).is_err(),
                    "corrupted batch {bad_m} Winternitz chain output MUST fail ({sec:?})"
                );
            }

            // (g) Tamper public key root in batch 0, batch 3, AND batch 7 -> ALL MUST fail!
            for bad_m in [0usize, 3, 7] {
                let mut bad_pub = pub_in.clone();
                bad_pub.pks[bad_m][1].root[0] ^= 0x40;
                assert!(
                    verify_xmss_warp_wrapped_with_opt(&bad_pub, &proof_bytes, Some(6)).is_err(),
                    "corrupted batch {bad_m} pk root MUST fail ({sec:?})"
                );
            }

            // (h) Tamper outer batched GKR poly -> MUST fail!
            let mut bad_outer_gkr = proof.clone();
            bad_outer_gkr.batched_circuit.gkr.layers[2].g_poly[5] += E256::ONE;
            assert!(
                verify_xmss_warp_wrapped_with_opt(&pub_in, &bad_outer_gkr.to_bytes(), Some(6))
                    .is_err(),
                "tampered outer batched GKR poly MUST fail ({sec:?})"
            );
        }

        // Also verify BEEP m=2 over E256 (ZERO fold/batch grinding at 128-bit QROM!) + Wrapped Dual-Rate modes!
        for l0_mode in [
            L0CodeMode::BinaryRsJohnson,
            L0CodeMode::BinaryRsDualRateCompact,
        ] {
            for sec in [SecurityLevel::Qrom100, SecurityLevel::Qrom128] {
                let whir_cfg = WhirConfig::derive_with_mode_ex(24, sec, l0_mode, false, 1);
                assert_eq!(whir_cfg.ood_samples, 2, "BEEP requires m=2 OOD samples over E256");
                assert_eq!(whir_cfg.fold_grind_bits, 0, "BEEP m=2 over E256 needs 0 fold grind");
                assert_eq!(whir_cfg.batch_grind_bits, 0, "BEEP m=2 over E256 needs 0 batch grind");
                // Verify exact BEEP pretender bound `(L * d^2) * 2^256 <= (2^256)^2` (`20 + 48 + 256 = 324 <= 512`)!
                assert!(20usize + 2 * 24 + 256 <= 2 * 256);

                let (pub_in, sigs) = make_e2e_fixture(WARP_M, 2, sec, l0_mode);
                let (proof, proof_bytes, _) =
                    prove_xmss_warp_wrapped_with_opt(&pub_in, &sigs, &ntt, None, None, Some(6))
                        .expect("wrapped dual-rate prove");
                assert_eq!(proof_bytes.len(), proof.component_bytes().total);
                assert_eq!(
                    verify_xmss_warp_wrapped_with_opt(&pub_in, &proof_bytes, Some(6)),
                    Ok(()),
                    "honest wrapped {l0_mode:?} failed at {sec:?}"
                );
                // Tamper opened input leaf -> MUST reject!
                let mut bad = proof.clone();
                bad.warp_proof.input_openings[2].leaves[0].1[1] ^= 0x20;
                assert!(
                    verify_xmss_warp_wrapped_with_opt(&pub_in, &bad.to_bytes(), Some(6)).is_err(),
                    "tampered wrapped {l0_mode:?} leaf MUST reject ({sec:?})"
                );
            }
        }
    }
}
