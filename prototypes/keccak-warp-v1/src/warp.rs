//! Multi-Threaded (Rayon) + AVX-512 Keccak-384 Binary-Field WARP M-to-1 Accumulator
//! (`ePrint 2025/753`) over `K = GF(2^64)`, `E256 = GF(2^256)`, and standard 24-round Keccak-f[1600].

use rayon::prelude::*;

use crate::codec::{ByteReader, ByteWriter, CodecError};
use crate::field::{E256, K, powers_e256};
use crate::keccak384::{DIGEST_BYTES, Digest384, Transcript};
use crate::keccak_gkr::BatchWeightSpec;
use crate::merkle::{MerkleTree, PrunedOpening};
use crate::ntt::AdditiveNtt;

/// Parameters for a WARP M-to-1 accumulation instance.
#[derive(Clone, Copy, Debug)]
pub struct WarpParams {
    pub m_instances: usize,
    pub mu: usize,
    pub k0: usize,
    pub log_inv_rate: usize,
    pub num_queries: usize,
    pub query_grind_bits: u32,
}

impl WarpParams {
    pub fn lanes(&self) -> usize {
        1 << self.k0
    }
    pub fn lane_msg_len(&self) -> usize {
        1 << (self.mu - self.k0)
    }
    pub fn block_len(&self) -> usize {
        1 << (self.mu - self.k0 + self.log_inv_rate)
    }
    pub fn input_leaf_bytes(&self) -> usize {
        self.lanes() * 8
    }
    pub fn acc_leaf_bytes(&self) -> usize {
        self.lanes() * 32
    }
}

#[derive(Clone, Debug)]
pub struct InputClaim {
    pub root: Digest384,
    pub point: Vec<E256>,
    pub value: E256,
}

pub struct CommittedInput {
    pub claim: InputClaim,
    pub witness: Vec<K>,
    pub codeword_cols: Vec<K>,
    pub leaf_bytes: Vec<u8>,
    pub tree: MerkleTree,
}

#[derive(Clone, Debug)]
pub struct AccumulatedClaim {
    pub root: Digest384,
    pub point: Vec<E256>,
    pub value: E256,
}

pub struct AccumulatedWitness {
    pub claim: AccumulatedClaim,
    pub witness: Vec<E256>,
    pub codeword_cols: Vec<E256>,
    pub leaf_bytes: Vec<u8>,
    pub tree: MerkleTree,
}

#[derive(Clone, Copy, Debug)]
pub struct SumcheckRoundMsg {
    pub eval_0: E256,
    pub eval_2: E256,
}

#[derive(Clone, Debug)]
pub struct WarpProof {
    pub sumcheck_rounds: Vec<SumcheckRoundMsg>,
    pub folded_evals: Vec<E256>,
    pub acc_claim: AccumulatedClaim,
    pub query_grind_nonce: u64,
    pub input_openings: Vec<PrunedOpening>,
    pub acc_opening: PrunedOpening,
}

impl WarpProof {
    pub fn proof_bytes(&self) -> usize {
        let sumcheck_bytes = self.sumcheck_rounds.len() * 64;
        let evals_bytes = self.folded_evals.len() * 32;
        let acc_header = DIGEST_BYTES + 32 + 8;
        let shared_indices = self.acc_opening.leaves.len() * 4;
        let input_merkle: usize = self
            .input_openings
            .iter()
            .map(|o| o.byte_size(false))
            .sum();
        let acc_merkle = self.acc_opening.byte_size(false);
        sumcheck_bytes + evals_bytes + acc_header + shared_indices + input_merkle + acc_merkle
    }

    pub fn write(&self, w: &mut ByteWriter) {
        w.write_u32(self.sumcheck_rounds.len() as u32);
        for msg in &self.sumcheck_rounds {
            w.write_e256(msg.eval_0);
            w.write_e256(msg.eval_2);
        }
        w.write_e256_slice(&self.folded_evals);
        w.write_digest(&self.acc_claim.root);
        w.write_e256(self.acc_claim.value);
        w.write_u64(self.query_grind_nonce);
        // Write `acc_opening` WITH indices, and all `M` `input_openings` WITHOUT redundant indices!
        w.write_pruned_opening(&self.acc_opening, true);
        w.write_u32(self.input_openings.len() as u32);
        for inp in &self.input_openings {
            w.write_pruned_opening(inp, false);
        }
    }

    pub fn read(r: &mut ByteReader<'_>, params: &WarpParams) -> Result<Self, CodecError> {
        let sc_len = r.read_u32()? as usize;
        if sc_len != params.mu {
            return Err(CodecError::InvalidLength);
        }
        let mut sumcheck_rounds = Vec::with_capacity(sc_len);
        for _ in 0..sc_len {
            sumcheck_rounds.push(SumcheckRoundMsg {
                eval_0: r.read_e256()?,
                eval_2: r.read_e256()?,
            });
        }
        let folded_evals = r.read_e256_vec(params.m_instances)?;
        if folded_evals.len() != params.m_instances {
            return Err(CodecError::InvalidLength);
        }
        let acc_root = r.read_digest()?;
        let acc_value = r.read_e256()?;
        let query_grind_nonce = r.read_u64()?;
        let acc_opening =
            r.read_pruned_opening(None, params.num_queries, params.acc_leaf_bytes(), 65536)?;
        let shared_indices: Vec<usize> = acc_opening.leaves.iter().map(|(idx, _)| *idx).collect();
        let num_in = r.read_u32()? as usize;
        if num_in != params.m_instances {
            return Err(CodecError::InvalidLength);
        }
        let mut input_openings = Vec::with_capacity(num_in);
        for _ in 0..num_in {
            input_openings.push(r.read_pruned_opening(
                Some(&shared_indices),
                params.num_queries,
                params.input_leaf_bytes(),
                65536,
            )?);
        }
        Ok(Self {
            sumcheck_rounds,
            folded_evals,
            acc_claim: AccumulatedClaim {
                root: acc_root,
                point: Vec::new(), // reconstructed deterministically by verifier from transcript!
                value: acc_value,
            },
            query_grind_nonce,
            input_openings,
            acc_opening,
        })
    }
}

/// Commit to a `K`-witness polynomial without evaluating a point claim (for weighted-claim WARP!).
pub fn commit_witness_only(
    params: &WarpParams,
    ntt: &AdditiveNtt,
    witness: Vec<K>,
) -> CommittedInput {
    assert_eq!(witness.len(), 1 << params.mu);
    let lanes = params.lanes();
    let msg_len = params.lane_msg_len();
    let block_len = params.block_len();
    let leaf_stride = params.input_leaf_bytes();

    let encoded_rows: Vec<Vec<K>> = (0..lanes)
        .into_par_iter()
        .map(|lane| {
            let row = &witness[lane * msg_len..(lane + 1) * msg_len];
            ntt.encode_rs_k(row, params.log_inv_rate)
        })
        .collect();

    let mut codeword_cols = vec![K::ZERO; block_len * lanes];
    let mut leaf_bytes = vec![0u8; block_len * leaf_stride];
    codeword_cols
        .par_chunks_mut(lanes)
        .zip(leaf_bytes.par_chunks_mut(leaf_stride))
        .enumerate()
        .for_each(|(col, (cw_col, byte_col))| {
            for lane in 0..lanes {
                let val = encoded_rows[lane][col];
                cw_col[lane] = val;
                byte_col[lane * 8..(lane + 1) * 8].copy_from_slice(&val.to_le_bytes());
            }
        });

    let tree = MerkleTree::build(&leaf_bytes, leaf_stride);
    let claim = InputClaim {
        root: tree.root(),
        point: Vec::new(),
        value: E256::ZERO,
    };
    CommittedInput {
        claim,
        witness,
        codeword_cols,
        leaf_bytes,
        tree,
    }
}

/// Generalized Weighted-Claim Binary-Field WARP M-to-1 Prover (`ePrint 2025/753`):
/// Accumulates `M` committed `K`-witnesses with general MLE-friendly weights (`BatchWeightSpec`s:
/// Ring-Switched Keccak-f[1600] GKR + Direct XMSS Wiring + Public Roots) directly into ONE
/// `AccumulatedWitness` (`root_acc`, `r_acc`, `v_acc`) with **ZERO NTTs** and **ZERO extra sumchecks**!
pub fn warp_accumulate_prove_weighted(
    params: &WarpParams,
    inputs: &[CommittedInput],
    specs: &[BatchWeightSpec],
    tr: &mut Transcript,
) -> (WarpProof, AccumulatedWitness) {
    let m = params.m_instances;
    assert_eq!(inputs.len(), m);
    assert_eq!(specs.len(), m);
    let n_elem = 1usize << params.mu;
    let lanes = params.lanes();
    let block_len = params.block_len();
    let acc_stride = params.acc_leaf_bytes();

    tr.absorb_u64(m as u64);
    tr.absorb_u64(params.mu as u64);
    for (inp, sp) in inputs.iter().zip(specs) {
        tr.absorb_digest(&inp.claim.root);
        tr.absorb_e256(sp.target);
    }

    let alpha = tr.challenge_e256();
    let alpha_pows = powers_e256(alpha, m);

    // Materialize `M` weight tables one batch at a time (keeps 256 KiB M4RI-8 LUT hot in L2!)
    let mut w_tables: Vec<Vec<E256>> = specs.iter().map(|sp| sp.materialize_weight()).collect();

    let pt2 = E256::from(K::X);
    let mut sumcheck_rounds = Vec::with_capacity(params.mu);
    let mut r_acc = Vec::with_capacity(params.mu);
    let mut half = n_elem / 2;

    // Round 0 directly on base-field `K` witnesses
    let (eval_0_r0, eval_2_r0) = (0..m)
        .into_par_iter()
        .map(|j| {
            let aj = alpha_pows[j];
            let wt = &w_tables[j];
            let f = &inputs[j].witness;
            let (s0, s2) = if half >= 2048 {
                let (w_lo, w_hi) = wt.split_at(half);
                let (f_lo, f_hi) = f.split_at(half);
                w_lo.par_iter()
                    .zip(w_hi.par_iter())
                    .zip(f_lo.par_iter().zip(f_hi.par_iter()))
                    .fold(
                        || (E256::ZERO, E256::ZERO),
                        |(a0, a2), ((&e0, &e1), (&f0, &f1))| {
                            let e2 = e0 + (e0 + e1) * pt2;
                            let f2 = f0 + (f0 + f1) * K::X;
                            (a0 + e0 * f0, a2 + e2 * f2)
                        },
                    )
                    .reduce(|| (E256::ZERO, E256::ZERO), |x, y| (x.0 + y.0, x.1 + y.1))
            } else {
                let (mut a0, mut a2) = (E256::ZERO, E256::ZERO);
                for i in 0..half {
                    let (e0, e1) = (wt[i], wt[i + half]);
                    let (f0, f1) = (f[i], f[i + half]);
                    a0 += e0 * f0;
                    a2 += (e0 + (e0 + e1) * pt2) * (f0 + (f0 + f1) * K::X);
                }
                (a0, a2)
            };
            (aj * s0, aj * s2)
        })
        .reduce(|| (E256::ZERO, E256::ZERO), |x, y| (x.0 + y.0, x.1 + y.1));

    let msg0 = SumcheckRoundMsg {
        eval_0: eval_0_r0,
        eval_2: eval_2_r0,
    };
    tr.absorb_e256(msg0.eval_0);
    tr.absorb_e256(msg0.eval_2);
    sumcheck_rounds.push(msg0);
    let chal0 = tr.challenge_e256();
    r_acc.push(chal0);

    // Fold Round 0 in-place on `w_tables` (halving peak RAM immediately!) and create half-size `f_tables`
    for wt in &mut w_tables {
        let folded: Vec<E256> = if half >= 4096 {
            let (lo, hi) = wt.split_at(half);
            lo.par_iter()
                .zip(hi.par_iter())
                .map(|(&e0, &e1)| e0 + (e0 + e1) * chal0)
                .collect()
        } else {
            (0..half).map(|i| wt[i] + (wt[i] + wt[i + half]) * chal0).collect()
        };
        *wt = folded;
    }
    let mut f_tables: Vec<Vec<E256>> = (0..m)
        .into_par_iter()
        .map(|j| {
            let f = &inputs[j].witness;
            let (f_lo, f_hi) = f.split_at(half);
            if half >= 4096 {
                f_lo.par_iter()
                    .zip(f_hi.par_iter())
                    .map(|(&f0, &f1)| E256::from(f0) + chal0 * (f0 + f1))
                    .collect()
            } else {
                (0..half)
                    .map(|i| E256::from(f_lo[i]) + chal0 * (f_lo[i] + f_hi[i]))
                    .collect()
            }
        })
        .collect();
    half /= 2;

    // Rounds 1..mu
    for _ in 1..params.mu {
        let (eval_0, eval_2) = (0..m)
            .into_par_iter()
            .map(|j| {
                let aj = alpha_pows[j];
                let wt = &w_tables[j];
                let f = &f_tables[j];
                let (s0, s2) = if half >= 2048 {
                    let (w_lo, w_hi) = wt.split_at(half);
                    let (f_lo, f_hi) = f.split_at(half);
                    w_lo.par_iter()
                        .zip(w_hi.par_iter())
                        .zip(f_lo.par_iter().zip(f_hi.par_iter()))
                        .fold(
                            || (E256::ZERO, E256::ZERO),
                            |(a0, a2), ((&e0, &e1), (&f0, &f1))| {
                                let e2 = e0 + (e0 + e1) * pt2;
                                let f2 = f0 + (f0 + f1) * pt2;
                                (a0 + e0 * f0, a2 + e2 * f2)
                            },
                        )
                        .reduce(|| (E256::ZERO, E256::ZERO), |x, y| (x.0 + y.0, x.1 + y.1))
                } else {
                    let (mut a0, mut a2) = (E256::ZERO, E256::ZERO);
                    for i in 0..half {
                        let (e0, e1) = (wt[i], wt[i + half]);
                        let (f0, f1) = (f[i], f[i + half]);
                        a0 += e0 * f0;
                        a2 += (e0 + (e0 + e1) * pt2) * (f0 + (f0 + f1) * pt2);
                    }
                    (a0, a2)
                };
                (aj * s0, aj * s2)
            })
            .reduce(|| (E256::ZERO, E256::ZERO), |x, y| (x.0 + y.0, x.1 + y.1));

        let msg = SumcheckRoundMsg { eval_0, eval_2 };
        tr.absorb_e256(msg.eval_0);
        tr.absorb_e256(msg.eval_2);
        sumcheck_rounds.push(msg);

        let chal = tr.challenge_e256();
        r_acc.push(chal);

        w_tables = w_tables
            .into_par_iter()
            .map(|wt| {
                let (lo, hi) = wt.split_at(half);
                if half >= 4096 {
                    lo.par_iter()
                        .zip(hi.par_iter())
                        .map(|(&e0, &e1)| e0 + (e0 + e1) * chal)
                        .collect()
                } else {
                    (0..half).map(|i| lo[i] + (lo[i] + hi[i]) * chal).collect()
                }
            })
            .collect();
        f_tables = f_tables
            .into_par_iter()
            .map(|f| {
                let (lo, hi) = f.split_at(half);
                if half >= 4096 {
                    lo.par_iter()
                        .zip(hi.par_iter())
                        .map(|(&f0, &f1)| f0 + (f0 + f1) * chal)
                        .collect()
                } else {
                    (0..half).map(|i| lo[i] + (lo[i] + hi[i]) * chal).collect()
                }
            })
            .collect();
        half /= 2;
    }

    let folded_evals: Vec<E256> = f_tables.iter().map(|t| t[0]).collect();
    for &u in &folded_evals {
        tr.absorb_e256(u);
    }

    // Linear witness & codeword folding (**ZERO NTTs!**)
    let beta = tr.challenge_e256();
    let beta_pows = powers_e256(beta, m);

    let v_acc = folded_evals
        .iter()
        .zip(&beta_pows)
        .fold(E256::ZERO, |acc, (&u, &b)| acc + b * u);

    let acc_witness: Vec<E256> = (0..n_elem)
        .into_par_iter()
        .map(|i| {
            let mut acc = E256::ZERO;
            for j in 0..m {
                acc += beta_pows[j] * inputs[j].witness[i];
            }
            acc
        })
        .collect();

    let mut acc_cw_cols = vec![E256::ZERO; block_len * lanes];
    let mut acc_leaf_bytes = vec![0u8; block_len * acc_stride];
    acc_cw_cols
        .par_chunks_mut(lanes)
        .zip(acc_leaf_bytes.par_chunks_mut(acc_stride))
        .enumerate()
        .for_each(|(col, (cw_col, byte_col))| {
            let base = col * lanes;
            for lane in 0..lanes {
                let mut acc = E256::ZERO;
                for j in 0..m {
                    acc += beta_pows[j] * inputs[j].codeword_cols[base + lane];
                }
                cw_col[lane] = acc;
                byte_col[lane * 32..(lane + 1) * 32].copy_from_slice(&acc.to_le_bytes());
            }
        });

    let acc_tree = MerkleTree::build(&acc_leaf_bytes, acc_stride);
    let acc_claim = AccumulatedClaim {
        root: acc_tree.root(),
        point: r_acc,
        value: v_acc,
    };

    tr.absorb_digest(&acc_claim.root);
    tr.absorb_e256(acc_claim.value);
    let query_grind_nonce = tr.grind(params.query_grind_bits);
    let query_indices = tr.challenge_indices(block_len, params.num_queries);

    let input_openings: Vec<PrunedOpening> = inputs
        .par_iter()
        .map(|inp| {
            inp.tree
                .open_pruned(&inp.leaf_bytes, params.input_leaf_bytes(), &query_indices)
        })
        .collect();
    let acc_opening = acc_tree.open_pruned(&acc_leaf_bytes, acc_stride, &query_indices);

    let proof = WarpProof {
        sumcheck_rounds,
        folded_evals,
        acc_claim: acc_claim.clone(),
        query_grind_nonce,
        input_openings,
        acc_opening,
    };
    let acc_bundle = AccumulatedWitness {
        claim: acc_claim,
        witness: acc_witness,
        codeword_cols: acc_cw_cols,
        leaf_bytes: acc_leaf_bytes,
        tree: acc_tree,
    };
    (proof, acc_bundle)
}

/// Standalone verifier for generalized weighted-claim WARP M-to-1 accumulation!
/// Returns the verified `AccumulatedClaim` (with reconstructed `point = r_acc`) for the terminal WHIR decider!
pub fn warp_accumulate_verify_weighted(
    params: &WarpParams,
    input_roots: &[Digest384],
    specs: &[BatchWeightSpec],
    proof: &WarpProof,
    tr: &mut Transcript,
) -> Result<AccumulatedClaim, &'static str> {
    let m = params.m_instances;
    if input_roots.len() != m
        || specs.len() != m
        || proof.folded_evals.len() != m
        || proof.input_openings.len() != m
        || proof.sumcheck_rounds.len() != params.mu
    {
        return Err("WARP weighted shape mismatch");
    }

    let lanes = params.lanes();
    let block_len = params.block_len();

    tr.absorb_u64(m as u64);
    tr.absorb_u64(params.mu as u64);
    for (root, sp) in input_roots.iter().zip(specs) {
        tr.absorb_digest(root);
        tr.absorb_e256(sp.target);
    }

    let alpha = tr.challenge_e256();
    let alpha_pows = powers_e256(alpha, m);
    let mut running_claim = specs
        .iter()
        .zip(&alpha_pows)
        .fold(E256::ZERO, |acc, (sp, &a)| acc + a * sp.target);

    let pt2 = E256::from(K::X);
    let denom_inv = (pt2.square() + pt2).inv();
    let mut r_acc = Vec::with_capacity(params.mu);

    for msg in &proof.sumcheck_rounds {
        let g0 = msg.eval_0;
        let g1 = running_claim + g0;
        let g2 = msg.eval_2;
        tr.absorb_e256(g0);
        tr.absorb_e256(g2);
        let chal = tr.challenge_e256();
        r_acc.push(chal);

        let c2 = (g2 + g0 + (g0 + g1) * pt2) * denom_inv;
        let c1 = g0 + g1 + c2;
        running_claim = g0 + c1 * chal + c2 * chal.square();
    }

    if !proof.acc_claim.point.is_empty() && proof.acc_claim.point != r_acc {
        return Err("WARP accumulated point mismatch");
    }

    let expected_terminal = specs
        .iter()
        .zip(&alpha_pows)
        .zip(&proof.folded_evals)
        .fold(E256::ZERO, |acc, ((sp, &a), &u)| {
            acc + a * sp.eval_at(&r_acc) * u
        });
    if expected_terminal != running_claim {
        return Err("WARP weighted sumcheck terminal mismatch");
    }

    for &u in &proof.folded_evals {
        tr.absorb_e256(u);
    }

    let beta = tr.challenge_e256();
    let beta_pows = powers_e256(beta, m);
    let expected_v_acc = proof
        .folded_evals
        .iter()
        .zip(&beta_pows)
        .fold(E256::ZERO, |acc, (&u, &b)| acc + b * u);
    if expected_v_acc != proof.acc_claim.value {
        return Err("WARP accumulated value mismatch");
    }

    tr.absorb_digest(&proof.acc_claim.root);
    tr.absorb_e256(proof.acc_claim.value);
    if !tr.verify_grind(params.query_grind_bits, proof.query_grind_nonce) {
        return Err("WARP invalid grinding nonce");
    }
    let query_indices = tr.challenge_indices(block_len, params.num_queries);

    for (root, opening) in input_roots.iter().zip(&proof.input_openings) {
        if !MerkleTree::verify_pruned(
            root,
            block_len,
            &query_indices,
            params.input_leaf_bytes(),
            opening,
        ) {
            return Err("WARP invalid input Merkle opening");
        }
    }
    if !MerkleTree::verify_pruned(
        &proof.acc_claim.root,
        block_len,
        &query_indices,
        params.acc_leaf_bytes(),
        &proof.acc_opening,
    ) {
        return Err("WARP invalid accumulated Merkle opening");
    }

    let num_unique = proof.acc_opening.leaves.len();
    for q_idx in 0..num_unique {
        let (acc_col_id, acc_bytes) = &proof.acc_opening.leaves[q_idx];
        for lane in 0..lanes {
            let mut expected = E256::ZERO;
            for j in 0..m {
                let (in_col_id, in_bytes) = &proof.input_openings[j].leaves[q_idx];
                if in_col_id != acc_col_id {
                    return Err("WARP opened column index mismatch");
                }
                let k_val =
                    K::from_le_bytes(in_bytes[lane * 8..(lane + 1) * 8].try_into().unwrap());
                expected += beta_pows[j] * k_val;
            }
            let got =
                E256::from_le_bytes(acc_bytes[lane * 32..(lane + 1) * 32].try_into().unwrap());
            if got != expected {
                return Err("WARP linear codeword consistency failed");
            }
        }
    }

    Ok(AccumulatedClaim {
        root: proof.acc_claim.root,
        point: r_acc,
        value: proof.acc_claim.value,
    })
}

pub fn eq_table_e256(point: &[E256]) -> Vec<E256> {
    let mut table = vec![E256::ONE];
    for &r in point {
        let one_plus_r = E256::ONE + r;
        let mut next = Vec::with_capacity(table.len() * 2);
        for &v in &table {
            next.push(v * one_plus_r);
            next.push(v * r);
        }
        table = next;
    }
    table
}

pub fn eq_eval_e256(a: &[E256], b: &[E256]) -> E256 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(E256::ONE, |acc, (&ai, &bi)| acc * (E256::ONE + ai + bi))
}

pub fn mle_eval_k(f: &[K], point: &[E256]) -> E256 {
    let eq = eq_table_e256(point);
    assert_eq!(f.len(), eq.len());
    if f.len() >= 4096 {
        f.par_iter()
            .zip(eq.par_iter())
            .fold(|| E256::ZERO, |acc, (&fv, &ev)| acc + ev * fv)
            .reduce(|| E256::ZERO, |a, b| a + b)
    } else {
        f.iter()
            .zip(&eq)
            .fold(E256::ZERO, |acc, (&fv, &ev)| acc + ev * fv)
    }
}

pub fn mle_eval_e256(f: &[E256], point: &[E256]) -> E256 {
    let eq = eq_table_e256(point);
    assert_eq!(f.len(), eq.len());
    if f.len() >= 4096 {
        f.par_iter()
            .zip(eq.par_iter())
            .fold(|| E256::ZERO, |acc, (&fv, &ev)| acc + ev * fv)
            .reduce(|| E256::ZERO, |a, b| a + b)
    } else {
        f.iter()
            .zip(&eq)
            .fold(E256::ZERO, |acc, (&fv, &ev)| acc + ev * fv)
    }
}

/// Commit to one multilinear polynomial `witness : {0,1}^mu -> K` using Rayon + AVX-512 Keccak-384.
pub fn commit_input(
    params: &WarpParams,
    ntt: &AdditiveNtt,
    witness: Vec<K>,
    point: Vec<E256>,
) -> CommittedInput {
    assert_eq!(witness.len(), 1 << params.mu);
    assert_eq!(point.len(), params.mu);
    let lanes = params.lanes();
    let msg_len = params.lane_msg_len();
    let block_len = params.block_len();
    let leaf_stride = params.input_leaf_bytes();

    // 1. Encode each lane in parallel via additive NTT
    let encoded_rows: Vec<Vec<K>> = (0..lanes)
        .into_par_iter()
        .map(|lane| {
            let row = &witness[lane * msg_len..(lane + 1) * msg_len];
            ntt.encode_rs_k(row, params.log_inv_rate)
        })
        .collect();

    // 2. Parallel column-major transpose + byte serialization
    let mut codeword_cols = vec![K::ZERO; block_len * lanes];
    let mut leaf_bytes = vec![0u8; block_len * leaf_stride];
    codeword_cols
        .par_chunks_mut(lanes)
        .zip(leaf_bytes.par_chunks_mut(leaf_stride))
        .enumerate()
        .for_each(|(col, (cw_col, byte_col))| {
            for lane in 0..lanes {
                let val = encoded_rows[lane][col];
                cw_col[lane] = val;
                byte_col[lane * 8..(lane + 1) * 8].copy_from_slice(&val.to_le_bytes());
            }
        });

    let tree = MerkleTree::build(&leaf_bytes, leaf_stride);
    let value = mle_eval_k(&witness, &point);
    let claim = InputClaim {
        root: tree.root(),
        point,
        value,
    };

    CommittedInput {
        claim,
        witness,
        codeword_cols,
        leaf_bytes,
        tree,
    }
}

/// Run the Rayon-parallelized + AVX-512 WARP M-to-1 linear-time accumulation prover.
pub fn warp_accumulate_prove(
    params: &WarpParams,
    inputs: &[CommittedInput],
) -> (WarpProof, AccumulatedWitness) {
    assert_eq!(inputs.len(), params.m_instances);
    let m = params.m_instances;
    let n_elem = 1usize << params.mu;
    let lanes = params.lanes();
    let block_len = params.block_len();
    let acc_stride = params.acc_leaf_bytes();

    // 1. Seed Keccak-384 transcript with all M input claims
    let mut tr = Transcript::new(b"keccak-warp-v1/accumulate/v1");
    tr.absorb_u64(m as u64);
    tr.absorb_u64(params.mu as u64);
    for inp in inputs {
        tr.absorb_digest(&inp.claim.root);
        for &coord in &inp.claim.point {
            tr.absorb_e256(coord);
        }
        tr.absorb_e256(inp.claim.value);
    }

    // 2. Parallelized Shared-Point Degree-2 Sumcheck over E256
    let alpha = tr.challenge_e256();
    let alpha_pows = powers_e256(alpha, m);

    let mut eq_tables: Vec<Vec<E256>> = inputs
        .par_iter()
        .map(|inp| eq_table_e256(&inp.claim.point))
        .collect();
    // Round 0 optimization: `f_j` values are still base-field `K`! We keep `f_tables` in `E256`
    // starting after round 0 (saving 4x memory bandwidth & 4x mul cost in round 0!).
    let pt2 = E256::from(K::X);
    let mut sumcheck_rounds = Vec::with_capacity(params.mu);
    let mut r_acc = Vec::with_capacity(params.mu);
    let mut half = n_elem / 2;

    // Round 0 directly on base-field `K` witnesses (parallel over M instances AND slices!)
    let (eval_0_r0, eval_2_r0) = (0..m)
        .into_par_iter()
        .map(|j| {
            let aj = alpha_pows[j];
            let eq = &eq_tables[j];
            let f = &inputs[j].witness;
            let (s0, s2) = if half >= 2048 {
                let (eq_lo, eq_hi) = eq.split_at(half);
                let (f_lo, f_hi) = f.split_at(half);
                eq_lo
                    .par_iter()
                    .zip(eq_hi.par_iter())
                    .zip(f_lo.par_iter().zip(f_hi.par_iter()))
                    .fold(
                        || (E256::ZERO, E256::ZERO),
                        |(a0, a2), ((&e0, &e1), (&f0, &f1))| {
                            let e2 = e0 + (e0 + e1) * pt2;
                            // f2 = f0 + x*(f0 + f1) in K! (Still in base field K!)
                            let f2 = f0 + (f0 + f1) * K::X;
                            (a0 + e0 * f0, a2 + e2 * f2)
                        },
                    )
                    .reduce(|| (E256::ZERO, E256::ZERO), |x, y| (x.0 + y.0, x.1 + y.1))
            } else {
                let mut a0 = E256::ZERO;
                let mut a2 = E256::ZERO;
                for i in 0..half {
                    let (e0, e1) = (eq[i], eq[i + half]);
                    let (f0, f1) = (f[i], f[i + half]);
                    a0 += e0 * f0;
                    let e2 = e0 + (e0 + e1) * pt2;
                    let f2 = f0 + (f0 + f1) * K::X;
                    a2 += e2 * f2;
                }
                (a0, a2)
            };
            (aj * s0, aj * s2)
        })
        .reduce(|| (E256::ZERO, E256::ZERO), |x, y| (x.0 + y.0, x.1 + y.1));

    let msg0 = SumcheckRoundMsg {
        eval_0: eval_0_r0,
        eval_2: eval_2_r0,
    };
    tr.absorb_e256(msg0.eval_0);
    tr.absorb_e256(msg0.eval_2);
    sumcheck_rounds.push(msg0);
    let chal0 = tr.challenge_e256();
    r_acc.push(chal0);

    // Fold round 0 in parallel (turning K witnesses into half-size E256 tables!)
    let mut f_tables: Vec<Vec<E256>> = (0..m)
        .into_par_iter()
        .map(|j| {
            let f = &inputs[j].witness;
            let (f_lo, f_hi) = f.split_at(half);
            if half >= 4096 {
                f_lo.par_iter()
                    .zip(f_hi.par_iter())
                    .map(|(&f0, &f1)| E256::from(f0) + chal0 * (f0 + f1))
                    .collect()
            } else {
                (0..half)
                    .map(|i| E256::from(f_lo[i]) + chal0 * (f_lo[i] + f_hi[i]))
                    .collect()
            }
        })
        .collect();
    eq_tables = eq_tables
        .into_par_iter()
        .map(|eq| {
            let (e_lo, e_hi) = eq.split_at(half);
            if half >= 4096 {
                e_lo.par_iter()
                    .zip(e_hi.par_iter())
                    .map(|(&e0, &e1)| e0 + (e0 + e1) * chal0)
                    .collect()
            } else {
                (0..half).map(|i| e_lo[i] + (e_lo[i] + e_hi[i]) * chal0).collect()
            }
        })
        .collect();
    half /= 2;

    // Rounds 1..mu over E256 tables (parallelized via Rayon!)
    for _round in 1..params.mu {
        let (eval_0, eval_2) = (0..m)
            .into_par_iter()
            .map(|j| {
                let aj = alpha_pows[j];
                let eq = &eq_tables[j];
                let f = &f_tables[j];
                let (s0, s2) = if half >= 2048 {
                    let (eq_lo, eq_hi) = eq.split_at(half);
                    let (f_lo, f_hi) = f.split_at(half);
                    eq_lo
                        .par_iter()
                        .zip(eq_hi.par_iter())
                        .zip(f_lo.par_iter().zip(f_hi.par_iter()))
                        .fold(
                            || (E256::ZERO, E256::ZERO),
                            |(a0, a2), ((&e0, &e1), (&f0, &f1))| {
                                let e2 = e0 + (e0 + e1) * pt2;
                                let f2 = f0 + (f0 + f1) * pt2;
                                (a0 + e0 * f0, a2 + e2 * f2)
                            },
                        )
                        .reduce(|| (E256::ZERO, E256::ZERO), |x, y| (x.0 + y.0, x.1 + y.1))
                } else {
                    let mut a0 = E256::ZERO;
                    let mut a2 = E256::ZERO;
                    for i in 0..half {
                        let (e0, e1) = (eq[i], eq[i + half]);
                        let (f0, f1) = (f[i], f[i + half]);
                        a0 += e0 * f0;
                        let e2 = e0 + (e0 + e1) * pt2;
                        let f2 = f0 + (f0 + f1) * pt2;
                        a2 += e2 * f2;
                    }
                    (a0, a2)
                };
                (aj * s0, aj * s2)
            })
            .reduce(|| (E256::ZERO, E256::ZERO), |x, y| (x.0 + y.0, x.1 + y.1));

        let msg = SumcheckRoundMsg { eval_0, eval_2 };
        tr.absorb_e256(msg.eval_0);
        tr.absorb_e256(msg.eval_2);
        sumcheck_rounds.push(msg);

        let chal = tr.challenge_e256();
        r_acc.push(chal);

        eq_tables = eq_tables
            .into_par_iter()
            .map(|eq| {
                let (e_lo, e_hi) = eq.split_at(half);
                if half >= 4096 {
                    e_lo.par_iter()
                        .zip(e_hi.par_iter())
                        .map(|(&e0, &e1)| e0 + (e0 + e1) * chal)
                        .collect()
                } else {
                    (0..half).map(|i| e_lo[i] + (e_lo[i] + e_hi[i]) * chal).collect()
                }
            })
            .collect();
        f_tables = f_tables
            .into_par_iter()
            .map(|f| {
                let (f_lo, f_hi) = f.split_at(half);
                if half >= 4096 {
                    f_lo.par_iter()
                        .zip(f_hi.par_iter())
                        .map(|(&f0, &f1)| f0 + (f0 + f1) * chal)
                        .collect()
                } else {
                    (0..half).map(|i| f_lo[i] + (f_lo[i] + f_hi[i]) * chal).collect()
                }
            })
            .collect();
        half /= 2;
    }

    let folded_evals: Vec<E256> = f_tables.iter().map(|t| t[0]).collect();
    for &u in &folded_evals {
        tr.absorb_e256(u);
    }

    // 3. Parallel WARP Linear Witness & Codeword Folding (**ZERO NTTs!**)
    let beta = tr.challenge_e256();
    let beta_pows = powers_e256(beta, m);

    let v_acc = folded_evals
        .iter()
        .zip(&beta_pows)
        .fold(E256::ZERO, |acc, (&u, &b)| acc + b * u);

    let acc_witness: Vec<E256> = (0..n_elem)
        .into_par_iter()
        .map(|i| {
            let mut acc = E256::ZERO;
            for j in 0..m {
                acc += beta_pows[j] * inputs[j].witness[i];
            }
            acc
        })
        .collect();

    let mut acc_cw_cols = vec![E256::ZERO; block_len * lanes];
    let mut acc_leaf_bytes = vec![0u8; block_len * acc_stride];
    acc_cw_cols
        .par_chunks_mut(lanes)
        .zip(acc_leaf_bytes.par_chunks_mut(acc_stride))
        .enumerate()
        .for_each(|(col, (cw_col, byte_col))| {
            let base = col * lanes;
            for lane in 0..lanes {
                let mut acc = E256::ZERO;
                for j in 0..m {
                    acc += beta_pows[j] * inputs[j].codeword_cols[base + lane];
                }
                cw_col[lane] = acc;
                byte_col[lane * 32..(lane + 1) * 32].copy_from_slice(&acc.to_le_bytes());
            }
        });

    let acc_tree = MerkleTree::build(&acc_leaf_bytes, acc_stride);
    let acc_claim = AccumulatedClaim {
        root: acc_tree.root(),
        point: r_acc,
        value: v_acc,
    };

    // 4. Absorb accumulated root & value, AVX-512 parallel PoW grind, sample shared L0 sifting queries
    tr.absorb_digest(&acc_claim.root);
    tr.absorb_e256(acc_claim.value);
    let query_grind_nonce = tr.grind(params.query_grind_bits);
    let query_indices = tr.challenge_indices(block_len, params.num_queries);

    let input_openings: Vec<PrunedOpening> = inputs
        .par_iter()
        .map(|inp| {
            inp.tree
                .open_pruned(&inp.leaf_bytes, params.input_leaf_bytes(), &query_indices)
        })
        .collect();
    let acc_opening = acc_tree.open_pruned(&acc_leaf_bytes, acc_stride, &query_indices);

    let proof = WarpProof {
        sumcheck_rounds,
        folded_evals,
        acc_claim: acc_claim.clone(),
        query_grind_nonce,
        input_openings,
        acc_opening,
    };
    let acc_witness_bundle = AccumulatedWitness {
        claim: acc_claim,
        witness: acc_witness,
        codeword_cols: acc_cw_cols,
        leaf_bytes: acc_leaf_bytes,
        tree: acc_tree,
    };
    (proof, acc_witness_bundle)
}

pub fn warp_accumulate_verify(
    params: &WarpParams,
    input_claims: &[InputClaim],
    proof: &WarpProof,
) -> Result<(), &'static str> {
    if input_claims.len() != params.m_instances
        || proof.folded_evals.len() != params.m_instances
        || proof.input_openings.len() != params.m_instances
        || proof.sumcheck_rounds.len() != params.mu
        || proof.acc_claim.point.len() != params.mu
    {
        return Err("shape mismatch");
    }

    let m = params.m_instances;
    let lanes = params.lanes();
    let block_len = params.block_len();

    let mut tr = Transcript::new(b"keccak-warp-v1/accumulate/v1");
    tr.absorb_u64(m as u64);
    tr.absorb_u64(params.mu as u64);
    for claim in input_claims {
        tr.absorb_digest(&claim.root);
        for &coord in &claim.point {
            tr.absorb_e256(coord);
        }
        tr.absorb_e256(claim.value);
    }

    let alpha = tr.challenge_e256();
    let alpha_pows = powers_e256(alpha, m);
    let mut running_claim = input_claims
        .iter()
        .zip(&alpha_pows)
        .fold(E256::ZERO, |acc, (c, &a)| acc + a * c.value);

    let pt2 = E256::from(K::X);
    let denom_inv = (pt2.square() + pt2).inv();
    let mut r_acc = Vec::with_capacity(params.mu);

    for msg in &proof.sumcheck_rounds {
        let g0 = msg.eval_0;
        let g1 = running_claim + g0;
        let g2 = msg.eval_2;
        tr.absorb_e256(g0);
        tr.absorb_e256(g2);
        let chal = tr.challenge_e256();
        r_acc.push(chal);

        let c2 = (g2 + g0 + (g0 + g1) * pt2) * denom_inv;
        let c1 = g0 + g1 + c2;
        running_claim = g0 + c1 * chal + c2 * chal.square();
    }

    if r_acc != proof.acc_claim.point {
        return Err("accumulated point mismatch");
    }

    let expected_terminal = input_claims
        .iter()
        .zip(&alpha_pows)
        .zip(&proof.folded_evals)
        .fold(E256::ZERO, |acc, ((c, &a), &u)| {
            acc + a * eq_eval_e256(&c.point, &r_acc) * u
        });
    if expected_terminal != running_claim {
        return Err("sumcheck terminal mismatch");
    }

    for &u in &proof.folded_evals {
        tr.absorb_e256(u);
    }

    let beta = tr.challenge_e256();
    let beta_pows = powers_e256(beta, m);
    let expected_v_acc = proof
        .folded_evals
        .iter()
        .zip(&beta_pows)
        .fold(E256::ZERO, |acc, (&u, &b)| acc + b * u);
    if expected_v_acc != proof.acc_claim.value {
        return Err("accumulated value mismatch");
    }

    tr.absorb_digest(&proof.acc_claim.root);
    tr.absorb_e256(proof.acc_claim.value);
    if !tr.verify_grind(params.query_grind_bits, proof.query_grind_nonce) {
        return Err("invalid grinding nonce");
    }
    let query_indices = tr.challenge_indices(block_len, params.num_queries);

    for (claim, opening) in input_claims.iter().zip(&proof.input_openings) {
        if !MerkleTree::verify_pruned(
            &claim.root,
            block_len,
            &query_indices,
            params.input_leaf_bytes(),
            opening,
        ) {
            return Err("invalid input Merkle opening");
        }
    }
    if !MerkleTree::verify_pruned(
        &proof.acc_claim.root,
        block_len,
        &query_indices,
        params.acc_leaf_bytes(),
        &proof.acc_opening,
    ) {
        return Err("invalid accumulated Merkle opening");
    }

    let num_unique = proof.acc_opening.leaves.len();
    for q_idx in 0..num_unique {
        let (acc_col_id, acc_bytes) = &proof.acc_opening.leaves[q_idx];
        for lane in 0..lanes {
            let mut expected = E256::ZERO;
            for j in 0..m {
                let (in_col_id, in_bytes) = &proof.input_openings[j].leaves[q_idx];
                if in_col_id != acc_col_id {
                    return Err("opened column index mismatch");
                }
                let k_val =
                    K::from_le_bytes(in_bytes[lane * 8..(lane + 1) * 8].try_into().unwrap());
                expected += beta_pows[j] * k_val;
            }
            let got =
                E256::from_le_bytes(acc_bytes[lane * 32..(lane + 1) * 32].try_into().unwrap());
            if got != expected {
                return Err("linear codeword consistency failed");
            }
        }
    }

    Ok(())
}

pub fn decider_verify(
    params: &WarpParams,
    ntt: &AdditiveNtt,
    acc: &AccumulatedWitness,
) -> Result<(), &'static str> {
    let lanes = params.lanes();
    let msg_len = params.lane_msg_len();
    let block_len = params.block_len();
    if acc.witness.len() != (1 << params.mu) {
        return Err("bad witness length");
    }
    let eval = mle_eval_e256(&acc.witness, &acc.claim.point);
    if eval != acc.claim.value {
        return Err("accumulated evaluation claim failed");
    }
    let encoded_rows: Vec<Vec<E256>> = (0..lanes)
        .into_par_iter()
        .map(|lane| {
            let row = &acc.witness[lane * msg_len..(lane + 1) * msg_len];
            ntt.encode_rs_e256(row, params.log_inv_rate)
        })
        .collect();
    let acc_stride = params.acc_leaf_bytes();
    let mut leaf_bytes = vec![0u8; block_len * acc_stride];
    leaf_bytes
        .par_chunks_mut(acc_stride)
        .enumerate()
        .for_each(|(col, dst)| {
            for lane in 0..lanes {
                dst[lane * 32..(lane + 1) * 32]
                    .copy_from_slice(&encoded_rows[lane][col].to_le_bytes());
            }
        });
    let recomputed_tree = MerkleTree::build(&leaf_bytes, acc_stride);
    if recomputed_tree.root() != acc.claim.root {
        return Err("accumulated codeword root mismatch");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::E128;

    fn make_test_inputs(params: &WarpParams, ntt: &AdditiveNtt) -> Vec<CommittedInput> {
        let mut s = 0xdead_beef_2026_1127u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        (0..params.m_instances)
            .map(|_| {
                let witness: Vec<K> = (0..1 << params.mu).map(|_| K(next())).collect();
                let point: Vec<E256> = (0..params.mu)
                    .map(|_| E256::new(E128::new(next(), next()), E128::new(next(), next())))
                    .collect();
                commit_input(params, ntt, witness, point)
            })
            .collect()
    }

    #[test]
    fn warp_m8_completeness_decider_and_soundness_negative_tests() {
        let params = WarpParams {
            m_instances: 8,
            mu: 12,
            k0: 6,
            log_inv_rate: 2,
            num_queries: 40,
            query_grind_bits: 8,
        };
        let ntt = AdditiveNtt::new(14);
        let inputs = make_test_inputs(&params, &ntt);
        let claims: Vec<InputClaim> = inputs.iter().map(|i| i.claim.clone()).collect();

        let (proof, acc) = warp_accumulate_prove(&params, &inputs);
        assert_eq!(warp_accumulate_verify(&params, &claims, &proof), Ok(()));
        assert_eq!(decider_verify(&params, &ntt, &acc), Ok(()));

        // 7 distinct soundness tamper tests
        let mut bad1 = proof.clone();
        bad1.input_openings[3].leaves[0].1[5] ^= 0x01;
        assert!(warp_accumulate_verify(&params, &claims, &bad1).is_err());

        let mut bad2 = proof.clone();
        bad2.acc_opening.leaves[0].1[17] ^= 0x80;
        assert!(warp_accumulate_verify(&params, &claims, &bad2).is_err());

        let mut bad_claims = claims.clone();
        bad_claims[5].value += E256::ONE;
        assert!(warp_accumulate_verify(&params, &bad_claims, &proof).is_err());

        let mut bad4 = proof.clone();
        bad4.sumcheck_rounds[2].eval_2 += E256::ONE;
        assert!(warp_accumulate_verify(&params, &claims, &bad4).is_err());

        let mut bad5 = proof.clone();
        bad5.folded_evals[1] += E256::ONE;
        assert!(warp_accumulate_verify(&params, &claims, &bad5).is_err());

        let mut bad6 = proof.clone();
        bad6.acc_claim.value += E256::ONE;
        assert!(warp_accumulate_verify(&params, &claims, &bad6).is_err());

        let mut bad7 = proof.clone();
        bad7.query_grind_nonce ^= 1;
        assert!(warp_accumulate_verify(&params, &claims, &bad7).is_err());
    }
}
