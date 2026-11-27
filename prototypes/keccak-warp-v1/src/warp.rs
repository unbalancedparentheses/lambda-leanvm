//! Binary-Field WARP M-to-1 Hash-Based Accumulation Prototype (ePrint 2025/753)
//! over `K = GF(2^64)`, `E256 = GF(2^256)`, and `Keccak-384` (100-bit / 128-bit QROM).
//!
//! Protocol overview:
//! - Input: `M` committed multilinear instances `(root_j, r_j, v_j)` where each witness
//!   `f_j : {0,1}^mu -> K` is reshaped into `L = 2^k0` lanes of length `2^(mu - k0)`,
//!   encoded row-wise via additive RS at rate `2^-log_inv_rate`, and committed column-wise
//!   into a Keccak-384 Merkle tree (each leaf holds `L` elements of `K`, e.g., 64 * 8B = 512B).
//! - WARP M-to-1 Accumulation:
//!   1. Shared-point sumcheck (linear time `O(M * 2^mu)`): proves
//!      `sum_{x in {0,1}^mu} sum_j alpha^j * eq(r_j, x) * f_j(x) == sum_j alpha^j * v_j`,
//!      yielding a single random point `r_acc in E256^mu` and claimed evaluations `u_j = f_j~(r_acc)`.
//!   2. Linear codeword folding (**ZERO new NTTs!**): samples `beta in E256`, forms
//!      `W_acc = sum_j beta^j * W_j` (each column is `L` elements of `E256`), commits `root_acc`,
//!      and sets `v_acc = sum_j beta^j * u_j`.
//!   3. Single-level L0 sifting queries (with `query_grind` bits of PoW): opens `t_acc` shared
//!      column indices in all `M` input trees and `root_acc` via pruned Keccak-384 Merkle proofs,
//!      checking `W_acc[:, q] == sum_j beta^j * W_j[:, q]`.
//! - Decider: verifies that the accumulated `E256` witness `f_acc` encodes to `root_acc` and
//!   satisfies `f_acc~(r_acc) == v_acc`.

use crate::field::{E256, K, powers_e256};
use crate::keccak384::{DIGEST_BYTES, Digest384, Transcript};
use crate::merkle::{MerkleTree, PrunedOpening};
use crate::ntt::AdditiveNtt;

/// Parameters for a WARP M-to-1 accumulation instance.
#[derive(Clone, Copy, Debug)]
pub struct WarpParams {
    /// Number of input instances accumulated in one step (e.g., M = 8).
    pub m_instances: usize,
    /// Number of multilinear variables per instance (`2^mu` elements of `K`).
    pub mu: usize,
    /// Log2 number of interleaved lanes per L0 leaf (`2^k0` lanes; `leanVM` uses `k0 = 6` -> 512B/leaf).
    pub k0: usize,
    /// Log2 inverse code rate (`1` = rate 1/2, `2` = rate 1/4).
    pub log_inv_rate: usize,
    /// Number of L0 sifting queries (`181` for 100b QROM r=1/4, `238` for 128b QROM r=1/4).
    pub num_queries: usize,
    /// PoW grinding bits before sampling the sifting query indices.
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
        self.lanes() * 8 // K = 8 bytes
    }
    pub fn acc_leaf_bytes(&self) -> usize {
        self.lanes() * 32 // E256 = 32 bytes
    }
}

/// Public statement for one input instance (matches output of Binary Keccak GKR).
#[derive(Clone, Debug)]
pub struct InputClaim {
    pub root: Digest384,
    pub point: Vec<E256>,
    pub value: E256,
}

/// Prover-side committed data for one input instance.
pub struct CommittedInput {
    pub claim: InputClaim,
    /// Raw multilinear witness `f : {0,1}^mu -> K`, length `2^mu` (lane-major: lane `l`, col `c`).
    pub witness: Vec<K>,
    /// Column-major encoded codeword: `block_len` leaves, each `lanes` elements of `K`.
    pub codeword_cols: Vec<K>,
    /// Serialized column bytes for Merkle tree opening.
    pub leaf_bytes: Vec<u8>,
    pub tree: MerkleTree,
}

/// Public accumulated output instance produced by WARP.
#[derive(Clone, Debug)]
pub struct AccumulatedClaim {
    pub root: Digest384,
    pub point: Vec<E256>,
    pub value: E256,
}

/// Prover-side accumulated witness + codeword (passed to next WARP layer or terminal decider).
pub struct AccumulatedWitness {
    pub claim: AccumulatedClaim,
    pub witness: Vec<E256>,
    pub codeword_cols: Vec<E256>,
    pub leaf_bytes: Vec<u8>,
    pub tree: MerkleTree,
}

/// One degree-2 sumcheck round message: `(g(0), g(1), g(2))` — wait, `g(0) + g(1) = claim`,
/// so only `(g(0), g(2))` need to be sent (2 elements of `E256` = 64 bytes/round!).
#[derive(Clone, Copy, Debug)]
pub struct SumcheckRoundMsg {
    pub eval_0: E256,
    pub eval_2: E256,
}

/// Non-interactive WARP M-to-1 accumulation proof.
#[derive(Clone, Debug)]
pub struct WarpProof {
    pub sumcheck_rounds: Vec<SumcheckRoundMsg>,
    /// Evaluations `u_j = f_j~(r_acc)` for `j = 0..M`.
    pub folded_evals: Vec<E256>,
    pub acc_claim: AccumulatedClaim,
    pub query_grind_nonce: u64,
    /// Pruned Keccak-384 Merkle openings for each of the `M` input trees at the shared query indices.
    pub input_openings: Vec<PrunedOpening>,
    /// Pruned Keccak-384 Merkle opening for the accumulated tree at the same shared query indices.
    pub acc_opening: PrunedOpening,
}

impl WarpProof {
    /// Exact serialized proof size in bytes.
    pub fn proof_bytes(&self) -> usize {
        let sumcheck_bytes = self.sumcheck_rounds.len() * 64; // 2 E256 per round
        let evals_bytes = self.folded_evals.len() * 32;
        let acc_header = DIGEST_BYTES + 32 + 8; // acc_root + acc_value + grind_nonce
        let shared_indices = self.acc_opening.leaves.len() * 4;
        let input_merkle: usize = self
            .input_openings
            .iter()
            .map(|o| o.byte_size(false))
            .sum();
        let acc_merkle = self.acc_opening.byte_size(false);
        sumcheck_bytes + evals_bytes + acc_header + shared_indices + input_merkle + acc_merkle
    }
}

/// Evaluate `eq(r, x)` table on `{0,1}^mu` (MSB-first variable ordering matching sumcheck folding).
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

/// Evaluate `eq(a, b) = prod_i (1 + a_i + b_i)` in characteristic 2.
pub fn eq_eval_e256(a: &[E256], b: &[E256]) -> E256 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(E256::ONE, |acc, (&ai, &bi)| {
        acc * (E256::ONE + ai + bi)
    })
}

/// Evaluate multilinear extension `f~(point)` for `f : {0,1}^mu -> K`.
pub fn mle_eval_k(f: &[K], point: &[E256]) -> E256 {
    let eq = eq_table_e256(point);
    assert_eq!(f.len(), eq.len());
    f.iter()
        .zip(&eq)
        .fold(E256::ZERO, |acc, (&fv, &ev)| acc + ev * fv)
}

/// Evaluate multilinear extension `f~(point)` for `f : {0,1}^mu -> E256`.
pub fn mle_eval_e256(f: &[E256], point: &[E256]) -> E256 {
    let eq = eq_table_e256(point);
    assert_eq!(f.len(), eq.len());
    f.iter()
        .zip(&eq)
        .fold(E256::ZERO, |acc, (&fv, &ev)| acc + ev * fv)
}

/// Commit to one multilinear polynomial `witness : {0,1}^mu -> K` and compute its evaluation claim at `point`.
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

    // Encode each of the `lanes` rows in parallel via additive NTT
    let mut encoded_rows: Vec<Vec<K>> = vec![Vec::new(); lanes];
    std::thread::scope(|s| {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(lanes);
        let chunk = lanes.div_ceil(n_threads);
        for (t, out_chunk) in encoded_rows.chunks_mut(chunk).enumerate() {
            let start_lane = t * chunk;
            let w_ref = &witness;
            s.spawn(move || {
                for (off, dst) in out_chunk.iter_mut().enumerate() {
                    let lane = start_lane + off;
                    let row = &w_ref[lane * msg_len..(lane + 1) * msg_len];
                    *dst = ntt.encode_rs_k(row, params.log_inv_rate);
                }
            });
        }
    });

    // Transpose to column-major layout (one Merkle leaf = one column of `lanes` K elements)
    let mut codeword_cols = vec![K::ZERO; block_len * lanes];
    let mut leaf_bytes = vec![0u8; block_len * params.input_leaf_bytes()];
    for col in 0..block_len {
        let col_base = col * lanes;
        for lane in 0..lanes {
            let val = encoded_rows[lane][col];
            codeword_cols[col_base + lane] = val;
            let byte_off = (col_base + lane) * 8;
            leaf_bytes[byte_off..byte_off + 8].copy_from_slice(&val.to_le_bytes());
        }
    }

    let tree = MerkleTree::build(&leaf_bytes, params.input_leaf_bytes());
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

/// Run the WARP M-to-1 linear-time accumulation prover.
pub fn warp_accumulate_prove(
    params: &WarpParams,
    inputs: &[CommittedInput],
) -> (WarpProof, AccumulatedWitness) {
    assert_eq!(inputs.len(), params.m_instances);
    let m = params.m_instances;
    let n_elem = 1usize << params.mu;
    let lanes = params.lanes();
    let block_len = params.block_len();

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

    // 2. Shared-point degree-2 sumcheck:
    //    sum_x sum_{j=0}^{M-1} alpha^j * eq(r_j, x) * f_j(x) = sum_j alpha^j * v_j
    let alpha = tr.challenge_e256();
    let alpha_pows = powers_e256(alpha, m);

    // Initialize folded tables per instance (in parallel across M instances!)
    let mut eq_tables: Vec<Vec<E256>> = vec![Vec::new(); m];
    let mut f_tables: Vec<Vec<E256>> = vec![Vec::new(); m];
    std::thread::scope(|s| {
        for (j, (eq_slot, f_slot)) in eq_tables.iter_mut().zip(f_tables.iter_mut()).enumerate() {
            let inp = &inputs[j];
            s.spawn(move || {
                *eq_slot = eq_table_e256(&inp.claim.point);
                *f_slot = inp.witness.iter().map(|&k| E256::from(k)).collect();
            });
        }
    });

    let mut sumcheck_rounds = Vec::with_capacity(params.mu);
    let mut r_acc = Vec::with_capacity(params.mu);
    let mut half = n_elem / 2;

    for _round in 0..params.mu {
        // Compute (g(0), g(2)) for degree-2 polynomial g(X) = sum_j alpha^j * sum_{x'} eq_j(X, x') * f_j(X, x')
        // In char 2, let x_e = x = E256::X (a distinct point != 0, 1).
        // Linear eval at X = x: v(x) = v0 + x*(v0 + v1).
        let pt2 = E256::from(K::X);
        let mut eval_0 = E256::ZERO;
        let mut eval_2 = E256::ZERO;

        for j in 0..m {
            let aj = alpha_pows[j];
            let eq = &eq_tables[j];
            let f = &f_tables[j];
            let mut s0 = E256::ZERO;
            let mut s2 = E256::ZERO;
            // MSB-first: index `i` has top bit 0, `i + half` has top bit 1
            for i in 0..half {
                let (e0, e1) = (eq[i], eq[i + half]);
                let (f0, f1) = (f[i], f[i + half]);
                s0 += e0 * f0;
                let e2 = e0 + (e0 + e1) * pt2;
                let f2 = f0 + (f0 + f1) * pt2;
                s2 += e2 * f2;
            }
            eval_0 += aj * s0;
            eval_2 += aj * s2;
        }

        let msg = SumcheckRoundMsg { eval_0, eval_2 };
        tr.absorb_e256(msg.eval_0);
        tr.absorb_e256(msg.eval_2);
        sumcheck_rounds.push(msg);

        let chal = tr.challenge_e256();
        r_acc.push(chal);

        // Fold all M tables along top variable with `chal`
        for j in 0..m {
            let mut next_eq = Vec::with_capacity(half);
            let mut next_f = Vec::with_capacity(half);
            for i in 0..half {
                let (e0, e1) = (eq_tables[j][i], eq_tables[j][i + half]);
                let (f0, f1) = (f_tables[j][i], f_tables[j][i + half]);
                next_eq.push(e0 + (e0 + e1) * chal);
                next_f.push(f0 + (f0 + f1) * chal);
            }
            eq_tables[j] = next_eq;
            f_tables[j] = next_f;
        }
        half /= 2;
    }

    // Extract folded evaluations u_j = f_j~(r_acc)
    let folded_evals: Vec<E256> = f_tables.iter().map(|t| t[0]).collect();
    for &u in &folded_evals {
        tr.absorb_e256(u);
    }

    // 3. WARP Linear Codeword Folding (**ZERO NTTs!**)
    let beta = tr.challenge_e256();
    let beta_pows = powers_e256(beta, m);

    let v_acc = folded_evals
        .iter()
        .zip(&beta_pows)
        .fold(E256::ZERO, |acc, (&u, &b)| acc + b * u);

    // Combine witnesses: f_acc = sum_j beta^j * f_j
    let mut acc_witness = vec![E256::ZERO; n_elem];
    for j in 0..m {
        let bj = beta_pows[j];
        let wj = &inputs[j].witness;
        for i in 0..n_elem {
            acc_witness[i] += bj * wj[i];
        }
    }

    // Combine codewords column-wise in parallel: W_acc = sum_j beta^j * W_j (NO NTT!)
    let total_cw_elems = block_len * lanes;
    let mut acc_cw_cols = vec![E256::ZERO; total_cw_elems];
    let mut acc_leaf_bytes = vec![0u8; block_len * params.acc_leaf_bytes()];
    {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(block_len / 64)
            .max(1);
        let chunk_cols = block_len.div_ceil(n_threads);
        std::thread::scope(|s| {
            for (t, (cw_chunk, byte_chunk)) in acc_cw_cols
                .chunks_mut(chunk_cols * lanes)
                .zip(acc_leaf_bytes.chunks_mut(chunk_cols * params.acc_leaf_bytes()))
                .enumerate()
            {
                let start_col = t * chunk_cols;
                let cols_in_chunk = cw_chunk.len() / lanes;
                let bp = &beta_pows;
                s.spawn(move || {
                    for c in 0..cols_in_chunk {
                        let global_col = start_col + c;
                        let base = global_col * lanes;
                        let local_base = c * lanes;
                        for lane in 0..lanes {
                            let mut acc = E256::ZERO;
                            for j in 0..m {
                                acc += bp[j] * inputs[j].codeword_cols[base + lane];
                            }
                            cw_chunk[local_base + lane] = acc;
                            let boff = (local_base + lane) * 32;
                            byte_chunk[boff..boff + 32].copy_from_slice(&acc.to_le_bytes());
                        }
                    }
                });
            }
        });
    }

    let acc_tree = MerkleTree::build(&acc_leaf_bytes, params.acc_leaf_bytes());
    let acc_claim = AccumulatedClaim {
        root: acc_tree.root(),
        point: r_acc,
        value: v_acc,
    };

    // 4. Absorb accumulated root & value, grind PoW, sample shared L0 sifting queries
    tr.absorb_digest(&acc_claim.root);
    tr.absorb_e256(acc_claim.value);
    let query_grind_nonce = tr.grind(params.query_grind_bits);
    let query_indices = tr.challenge_indices(block_len, params.num_queries);

    let input_openings: Vec<PrunedOpening> = inputs
        .iter()
        .map(|inp| {
            inp.tree
                .open_pruned(&inp.leaf_bytes, params.input_leaf_bytes(), &query_indices)
        })
        .collect();
    let acc_opening = acc_tree.open_pruned(&acc_leaf_bytes, params.acc_leaf_bytes(), &query_indices);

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

/// Verify a WARP M-to-1 accumulation proof against `input_claims`.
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

    // 1. Replay transcript & verify sumcheck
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

    // Lagrange interpolation of degree-2 poly g(X) from (0, g0), (1, g1), (x, g2) in char 2:
    //   g(X) = g0 + c1*X + c2*X^2
    //   g(1) = g0 + c1 + c2  =>  c1 + c2 = g0 + g1
    //   g(x) = g0 + c1*x + c2*x^2 = g0 + (g0 + g1)*x + c2*(x^2 + x)
    //   => c2 = (g2 + g0 + (g0 + g1)*x) / (x^2 + x),  c1 = g0 + g1 + c2
    let pt2 = E256::from(K::X);
    let denom_inv = (pt2.square() + pt2).inv();
    let mut r_acc = Vec::with_capacity(params.mu);

    for msg in &proof.sumcheck_rounds {
        let g0 = msg.eval_0;
        let g1 = running_claim + g0; // since g(0) + g(1) = running_claim in char 2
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

    // Check sumcheck terminal identity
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

    // 2. Verify folded claim value v_acc = sum_j beta^j * u_j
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

    // 3. Verify PoW grind & sample shared L0 sifting queries
    tr.absorb_digest(&proof.acc_claim.root);
    tr.absorb_e256(proof.acc_claim.value);
    if !tr.verify_grind(params.query_grind_bits, proof.query_grind_nonce) {
        return Err("invalid grinding nonce");
    }
    let query_indices = tr.challenge_indices(block_len, params.num_queries);

    // 4. Verify all M input pruned Keccak-384 Merkle openings + accumulated pruned Merkle opening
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

    // 5. Verify linear consistency on every opened column: W_acc[:, q] == sum_j beta^j * W_j[:, q]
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
                let k_val = K::from_le_bytes(in_bytes[lane * 8..(lane + 1) * 8].try_into().unwrap());
                expected += beta_pows[j] * k_val;
            }
            let got = E256::from_le_bytes(acc_bytes[lane * 32..(lane + 1) * 32].try_into().unwrap());
            if got != expected {
                return Err("linear codeword consistency failed");
            }
        }
    }

    Ok(())
}

/// Terminal decider check: verifies that the accumulated `E256` witness encodes to `root_acc`
/// (proving zero-NTT linear folding preserved exact RS codeword structure) and satisfies
/// `f_acc~(r_acc) == v_acc`.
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
    // 1. Check multilinear evaluation claim
    let eval = mle_eval_e256(&acc.witness, &acc.claim.point);
    if eval != acc.claim.value {
        return Err("accumulated evaluation claim failed");
    }
    // 2. Re-encode accumulated witness via additive RS over E256 and check Merkle root
    let mut leaf_bytes = vec![0u8; block_len * params.acc_leaf_bytes()];
    for lane in 0..lanes {
        let row = &acc.witness[lane * msg_len..(lane + 1) * msg_len];
        let cw = ntt.encode_rs_e256(row, params.log_inv_rate);
        for col in 0..block_len {
            let boff = (col * lanes + lane) * 32;
            leaf_bytes[boff..boff + 32].copy_from_slice(&cw[col].to_le_bytes());
        }
    }
    let recomputed_tree = MerkleTree::build(&leaf_bytes, params.acc_leaf_bytes());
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
            mu: 12,          // 4096 K elements per instance (64 lanes x 64 cols -> 256 leaves at r=1/4)
            k0: 6,           // 64 lanes/leaf = 512 B/leaf (exact leanVM leaf width!)
            log_inv_rate: 2, // rate 1/4
            num_queries: 40,
            query_grind_bits: 8,
        };
        let ntt = AdditiveNtt::new(14);
        let inputs = make_test_inputs(&params, &ntt);
        let claims: Vec<InputClaim> = inputs.iter().map(|i| i.claim.clone()).collect();

        // 1. Honest proof + verification + decider check
        let (proof, acc) = warp_accumulate_prove(&params, &inputs);
        assert_eq!(warp_accumulate_verify(&params, &claims, &proof), Ok(()));
        assert_eq!(decider_verify(&params, &ntt, &acc), Ok(()));

        // 2. Negative test 1: tamper with a leaf byte in child 3's Merkle opening
        let mut bad1 = proof.clone();
        bad1.input_openings[3].leaves[0].1[5] ^= 0x01;
        assert!(warp_accumulate_verify(&params, &claims, &bad1).is_err());

        // 3. Negative test 2: tamper with a leaf byte in the accumulated Merkle opening
        let mut bad2 = proof.clone();
        bad2.acc_opening.leaves[0].1[17] ^= 0x80;
        assert!(warp_accumulate_verify(&params, &claims, &bad2).is_err());

        // 4. Negative test 3: tamper with an input evaluation claim v_j
        let mut bad_claims = claims.clone();
        bad_claims[5].value += E256::ONE;
        assert!(warp_accumulate_verify(&params, &bad_claims, &proof).is_err());

        // 5. Negative test 4: tamper with a sumcheck round polynomial
        let mut bad4 = proof.clone();
        bad4.sumcheck_rounds[2].eval_2 += E256::ONE;
        assert!(warp_accumulate_verify(&params, &claims, &bad4).is_err());

        // 6. Negative test 5: tamper with folded evaluation u_j or accumulated value v_acc
        let mut bad5 = proof.clone();
        bad5.folded_evals[1] += E256::ONE;
        assert!(warp_accumulate_verify(&params, &claims, &bad5).is_err());

        let mut bad6 = proof.clone();
        bad6.acc_claim.value += E256::ONE;
        assert!(warp_accumulate_verify(&params, &claims, &bad6).is_err());

        // 7. Negative test 6: tamper with PoW grind nonce
        let mut bad7 = proof.clone();
        bad7.query_grind_nonce ^= 1;
        assert!(warp_accumulate_verify(&params, &claims, &bad7).is_err());
    }
}
