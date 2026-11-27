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
use crate::frs::{BinaryFrsPfa, FrsL0Spec};
use crate::keccak384::{Digest384, Transcript, keccak_count, reset_keccak_count};
use crate::keccak_gkr::{
    BatchCircuitProof, BatchWeightSpec, SLOTS_LOG, build_batch_witness_k, prove_batch_circuit,
    verify_batch_circuit,
};
use crate::ntt::AdditiveNtt;
use crate::warp::{
    WarpParams, WarpProof, commit_witness_frs, commit_witness_only, warp_accumulate_prove_weighted,
    warp_accumulate_verify_weighted,
};
use crate::whir_decider::{
    L0CodeMode, SecurityLevel, WhirConfig, WhirProof, prove_whir_decider, verify_whir_decider,
};
use crate::xmss_direct::{
    DirectXmssPublicKey, DirectXmssSignature, VERIFY_PERMS_PER_SIG, build_direct_xmss_batch,
};

pub const PROOF_MAGIC: [u8; 8] = *b"KWARP02\0";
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

/// Complete serialized end-to-end proof for `8 * sigs_per_batch` `leanXMSS` signatures.
#[derive(Clone, Debug)]
pub struct XmssWarpProof {
    pub security: SecurityLevel,
    pub l0_mode: L0CodeMode,
    pub m_batches: usize,
    pub sigs_per_batch: usize,
    pub b: usize,
    pub batch_roots: Vec<Digest384>,
    pub batch_circuits: Vec<BatchCircuitProof>,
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
    let mut whir_cfg = WhirConfig::derive_with_mode(mu, security, l0_mode);
    let mut warp_params = match l0_mode {
        L0CodeMode::BinaryRsJohnson => {
            let (q, g) = security.warp_l0_params();
            WarpParams::rs(m_batches, mu, WARP_K0, WARP_LOG_INV_RATE, q, g)
        }
        L0CodeMode::Factor641BinaryFrsCapacity => {
            let frs = whir_cfg.l0_frs.as_ref().expect("FRS spec present");
            let q = frs.capacity_queries(security.rbr_bits(), whir_cfg.query_grind_bits);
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
        for bc in &self.batch_circuits {
            bc.write(&mut w);
        }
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
        for bc in &self.batch_circuits {
            bc.write(&mut bw_circ);
        }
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
        if m_batches == 0 || m_batches > 64 || b < 4 || b > 24 {
            return Err(CodecError::InvalidLength);
        }
        let mu = b + SLOTS_LOG;
        let (warp_params, whir_cfg) = derive_warp_and_whir(m_batches, mu, security, l0_mode, None);

        let mut batch_roots = Vec::with_capacity(m_batches);
        for _ in 0..m_batches {
            batch_roots.push(r.read_digest()?);
        }
        let mut batch_circuits = Vec::with_capacity(m_batches);
        for _ in 0..m_batches {
            batch_circuits.push(BatchCircuitProof::read(&mut r, b)?);
        }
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
            batch_circuits,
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

    // 1. Direct `leanXMSS` Batch Witness Generation (ZERO VM cycles!)
    let t0 = Instant::now();
    let mut witnesses_k = Vec::with_capacity(pub_in.m_batches);
    for m in 0..pub_in.m_batches {
        let trace = build_direct_xmss_batch(&pub_in.pks[m], &pub_in.msgs[m], &sigs[m])?;
        let (wk, b_actual) = build_batch_witness_k(&trace);
        debug_assert_eq!(b_actual, b);
        witnesses_k.push(wk);
    }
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
        L0CodeMode::BinaryRsJohnson => witnesses_k
            .into_iter()
            .map(|wk| commit_witness_only(&warp_params, ntt, wk))
            .collect(),
        L0CodeMode::Factor641BinaryFrsCapacity => {
            let pfa = pfa_opt.or(owned_pfa.as_ref()).unwrap();
            witnesses_k
                .into_iter()
                .map(|wk| commit_witness_frs(&warp_params, pfa, wk))
                .collect()
        }
    };
    let batch_roots: Vec<Digest384> = committed.iter().map(|c| c.claim.root).collect();
    let leaf_commit = t1.elapsed();

    // Seed unified Fiat-Shamir Keccak-384 transcript with public inputs + ALL `M` batch Merkle roots!
    let mut tr = Transcript::new(b"keccak-warp-v1/e2e-xmss/v1");
    pub_in.absorb_into(&mut tr);
    for root in &batch_roots {
        tr.absorb_digest(root);
    }

    // 3. Depth-12 Standard 24-Round Keccak-f[1600] GKR + Direct XMSS Wiring + Ring-Switching
    //    All `M` batches share the post-commitment transcript state (binding ALL `M` roots + public inputs)
    //    and fork domain-separated sub-transcripts `tr_m` so all `M` batches run in parallel!
    let t2 = Instant::now();
    let tr_base = tr.clone();
    let batch_results: Vec<(BatchCircuitProof, BatchWeightSpec)> = (0..pub_in.m_batches)
        .into_par_iter()
        .map(|m| {
            let mut tr_m = tr_base.clone();
            tr_m.absorb_u64(m as u64);
            prove_batch_circuit(
                &committed[m].witness,
                b,
                &pub_in.pks[m],
                &pub_in.msgs[m],
                &mut tr_m,
            )
        })
        .collect();
    let mut batch_circuits = Vec::with_capacity(pub_in.m_batches);
    let mut weight_specs: Vec<BatchWeightSpec> = Vec::with_capacity(pub_in.m_batches);
    for (bc_proof, spec) in batch_results {
        batch_circuits.push(bc_proof);
        weight_specs.push(spec);
    }
    let keccak_gkr_and_wiring = t2.elapsed();

    // 4. Binary-Field WARP M-to-1 Linear-Time Accumulation (ZERO NTTs!)
    let t3 = Instant::now();
    let (warp_proof, acc_witness) =
        warp_accumulate_prove_weighted(&warp_params, &committed, &weight_specs, &mut tr);
    let warp_accumulate = t3.elapsed();

    // 5. Terminal Multi-Level Affine-Combiner WHIR Opening Decider (directly from `acc_witness.tree`!)
    let t4 = Instant::now();
    let whir_proof = prove_whir_decider(&whir_cfg, ntt, &acc_witness, &mut tr);
    let whir_decider = t4.elapsed();

    let proof = XmssWarpProof {
        security: pub_in.security,
        l0_mode: pub_in.l0_mode,
        m_batches: pub_in.m_batches,
        sigs_per_batch: pub_in.sigs_per_batch,
        b,
        batch_roots,
        batch_circuits,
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
    let mut tr = Transcript::new(b"keccak-warp-v1/e2e-xmss/v1");
    pub_in.absorb_into(&mut tr);
    for root in &proof.batch_roots {
        tr.absorb_digest(root);
    }

    // 2. Verify all `M` batch circuits (Depth-12 Keccak-f[1600] GKR + Direct XMSS Wiring + Ring-Switch)
    let tr_base = tr.clone();
    let mut weight_specs = Vec::with_capacity(pub_in.m_batches);
    for m in 0..pub_in.m_batches {
        let mut tr_m = tr_base.clone();
        tr_m.absorb_u64(m as u64);
        let spec = verify_batch_circuit(
            &proof.batch_circuits[m],
            b,
            &pub_in.pks[m],
            &pub_in.msgs[m],
            &mut tr_m,
        )
        .map_err(VerifyError::Circuit)?;
        weight_specs.push(spec);
    }

    // 3. Verify Binary-Field WARP M-to-1 Linear-Time Accumulation
    let acc_claim = warp_accumulate_verify_weighted(
        &warp_params,
        &proof.batch_roots,
        &weight_specs,
        &proof.warp_proof,
        &mut tr,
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
        // Test BOTH L0 modes: Binary-RS (Johnson) AND Factor-641 Binary-FRS (Capacity)!
        let ntt = AdditiveNtt::new(18);
        for l0_mode in [
            L0CodeMode::BinaryRsJohnson,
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

            // 3. Tamper GKR round poly -> MUST fail!
            let mut bad_gkr = proof.clone();
            bad_gkr.batch_circuits[2].gkr.layers[4].g_poly[7] += E256::ONE;
            assert!(
                verify_xmss_warp_with_opt(&pub_in, &bad_gkr.to_bytes(), Some(6)).is_err(),
                "corrupted GKR round poly MUST fail ({l0_mode:?})"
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
}
