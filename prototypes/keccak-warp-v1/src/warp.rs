//! Multi-Threaded (Rayon) + AVX-512 Keccak-384 Binary-Field WARP M-to-1 Accumulator
//! (`ePrint 2025/753`) over `K = GF(2^64)`, `E256 = GF(2^256)`, and standard 24-round Keccak-f[1600].

use rayon::prelude::*;

use crate::codec::{ByteReader, ByteWriter, CodecError};
use crate::field::{E256, E256x4, K, k_slice_as_le_bytes, powers_e256};
use crate::frs::{BinaryFrsPfa, FrsL0Spec};
use crate::keccak384::{
    DIGEST_BYTES, Digest384, Transcript, add_keccak_count, hash_leaf_384_raw, hash_leaf_384_x8_raw,
};
use crate::keccak_gkr::{BatchWeightSpec, BatchedWeightSpec};
use crate::merkle::{MerkleTree, PrunedMerklePublic, PrunedOpening};
use crate::ntt::AdditiveNtt;

/// Parameters for a WARP M-to-1 accumulation instance (supports both Additive RS and Factor-641 Binary FRS!).
#[derive(Clone, Copy, Debug)]
pub struct WarpParams {
    pub m_instances: usize,
    pub mu: usize,
    pub k0: usize,
    pub log_inv_rate: usize,
    /// Folding parameter `s` (`1` for standard Additive RS, `15` for Factor-641 Binary FRS!).
    pub fold_s: usize,
    /// Number of committed L0 blocks/leaves (`1 << (mu - k0 + log_inv_rate)` for RS, `N_frs / s` for FRS).
    pub num_blocks: usize,
    pub num_queries: usize,
    pub query_grind_bits: u32,
}

impl WarpParams {
    pub fn rs(
        m_instances: usize,
        mu: usize,
        k0: usize,
        log_inv_rate: usize,
        num_queries: usize,
        query_grind_bits: u32,
    ) -> Self {
        Self {
            m_instances,
            mu,
            k0,
            log_inv_rate,
            fold_s: 1,
            num_blocks: 1usize << (mu - k0 + log_inv_rate),
            num_queries,
            query_grind_bits,
        }
    }

    pub fn frs(
        m_instances: usize,
        spec: &FrsL0Spec,
        num_queries: usize,
        query_grind_bits: u32,
    ) -> Self {
        Self {
            m_instances,
            mu: spec.mu,
            k0: spec.k0,
            log_inv_rate: 0,
            fold_s: spec.s,
            num_blocks: spec.num_blocks,
            num_queries,
            query_grind_bits,
        }
    }

    pub fn lanes(&self) -> usize {
        1 << self.k0
    }
    pub fn lane_msg_len(&self) -> usize {
        1 << (self.mu - self.k0)
    }
    pub fn block_len(&self) -> usize {
        self.num_blocks
    }
    pub fn leaf_elems(&self) -> usize {
        self.lanes() * self.fold_s
    }
    pub fn input_leaf_bytes(&self) -> usize {
        self.leaf_elems() * 8
    }
    pub fn acc_leaf_bytes(&self) -> usize {
        self.leaf_elems() * 32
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

impl CommittedInput {
    /// Zero-copy little-endian leaf byte slice (avoids 4–5.4 GiB duplicate `leaf_bytes` buffers!).
    #[inline(always)]
    pub fn leaf_bytes_slice(&self) -> &[u8] {
        if self.leaf_bytes.is_empty() {
            k_slice_as_le_bytes(&self.codeword_cols)
        } else {
            &self.leaf_bytes
        }
    }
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
    pub beta_pows: Vec<E256>,
    pub leaf_elems: usize,
    pub tree: MerkleTree,
}

/// On-demand fold of ONE single accumulated L0 leaf `col` directly from `inputs[0..M].codeword_cols`
/// (takes ~0.3 us per query -> eliminates `2.15–2.69 GiB` materialized `acc_leaf_bytes`!).
pub fn fold_acc_leaf_bytes(
    inputs: &[CommittedInput],
    beta_pows: &[E256],
    leaf_elems: usize,
    col: usize,
) -> Vec<u8> {
    let m = inputs.len();
    let base = col * leaf_elems;
    let mut dst_b = vec![0u8; leaf_elems * 32];
    let beta4: Vec<E256x4> = beta_pows.iter().map(|&b| E256x4::splat(b)).collect();
    let mut lane = 0;
    while lane + 4 <= leaf_elems {
        let off = base + lane;
        let mut acc = E256x4::ZERO;
        for j in 0..m {
            let cwj = &inputs[j].codeword_cols;
            acc = acc.add(beta4[j].mul_k4([
                cwj[off],
                cwj[off + 1],
                cwj[off + 2],
                cwj[off + 3],
            ]));
        }
        let vals = acc.to_array();
        for r in 0..4 {
            dst_b[(lane + r) * 32..(lane + r + 1) * 32].copy_from_slice(&vals[r].to_le_bytes());
        }
        lane += 4;
    }
    while lane < leaf_elems {
        let off = base + lane;
        let mut acc = E256::ZERO;
        for j in 0..m {
            acc += beta_pows[j] * inputs[j].codeword_cols[off];
        }
        dst_b[lane * 32..(lane + 1) * 32].copy_from_slice(&acc.to_le_bytes());
        lane += 1;
    }
    dst_b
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
        self.write_ex(w, true);
    }

    pub fn write_ex(&self, w: &mut ByteWriter, include_siblings: bool) {
        w.write_u32(self.sumcheck_rounds.len() as u32);
        for msg in &self.sumcheck_rounds {
            w.write_e256(msg.eval_0);
            w.write_e256(msg.eval_2);
        }
        w.write_e256_slice(&self.folded_evals);
        w.write_digest(&self.acc_claim.root);
        w.write_e256(self.acc_claim.value);
        w.write_u64(self.query_grind_nonce);
        // Write `input_openings[0]` WITH shared indices and `1..M` WITHOUT redundant indices;
        // OMIT redundant `acc_opening.leaves` completely (verifier deterministically derives
        // `acc_leaf = sum_j beta^j * input_leaf[j]` and checks `acc_root`!), keeping only `acc` siblings if unwrapped!
        w.write_u32(self.input_openings.len() as u32);
        for (idx, inp) in self.input_openings.iter().enumerate() {
            w.write_pruned_opening_ex(inp, idx == 0, include_siblings);
        }
        if include_siblings {
            w.write_u32(self.acc_opening.siblings.len() as u32);
            for s in &self.acc_opening.siblings {
                w.write_digest(s);
            }
        }
    }

    pub fn read(r: &mut ByteReader<'_>, params: &WarpParams) -> Result<Self, CodecError> {
        Self::read_ex(r, params, true)
    }

    pub fn read_ex(
        r: &mut ByteReader<'_>,
        params: &WarpParams,
        include_siblings: bool,
    ) -> Result<Self, CodecError> {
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
        let num_in = r.read_u32()? as usize;
        if num_in != params.m_instances || num_in == 0 {
            return Err(CodecError::InvalidLength);
        }
        let mut input_openings = Vec::with_capacity(num_in);
        let first = r.read_pruned_opening_ex(
            None,
            params.num_queries,
            params.input_leaf_bytes(),
            65536,
            include_siblings,
        )?;
        let shared_indices: Vec<usize> = first.leaves.iter().map(|(idx, _)| *idx).collect();
        input_openings.push(first);
        for _ in 1..num_in {
            input_openings.push(r.read_pruned_opening_ex(
                Some(&shared_indices),
                params.num_queries,
                params.input_leaf_bytes(),
                65536,
                include_siblings,
            )?);
        }
        let acc_siblings = if include_siblings {
            let ns = r.read_u32()? as usize;
            if ns > 65536 {
                return Err(CodecError::InvalidLength);
            }
            let mut sibs = Vec::with_capacity(ns);
            for _ in 0..ns {
                sibs.push(r.read_digest()?);
            }
            sibs
        } else {
            Vec::new()
        };
        let acc_opening = PrunedOpening {
            leaves: Vec::new(), // deterministically reconstructed by verifier from `input_openings` + `beta`!
            siblings: acc_siblings,
        };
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

/// Commit to a `K`-witness polynomial streaming ONE half-coset (`64 MiB` at `mu=24`) at a time
/// inside Zen-5's L3 cache (`encoded_scratch` only needs `lanes * (msg_len / 2)` = `64 MiB` vs `512 MiB`!),
/// fusing L3-hot `64 x 8` transpose + AVX-512 Keccak-384 leaf hashing!
pub fn commit_witness_only_with_scratch(
    params: &WarpParams,
    ntt: &AdditiveNtt,
    witness: Vec<K>,
    encoded_scratch: &mut [K],
) -> CommittedInput {
    assert_eq!(witness.len(), 1 << params.mu);
    let lanes = params.lanes();
    let msg_len = params.lane_msg_len();
    let block_len = params.block_len();
    let leaf_stride = params.input_leaf_bytes();

    let mut codeword_cols: Vec<K> =
        unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(block_len * lanes) };
    let mut leaf_digests: Vec<Digest384> =
        unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(block_len) };

    // When `lanes < 32` (`k0 = 4`, `16` lanes in `DualRateCompact`), stream ONE full coset at a time
    // with `2 * lanes = 32` parallel half-coset tasks so ALL 32 cores stay saturated!
    if params.log_inv_rate >= 1
        && msg_len >= 16
        && encoded_scratch.len() >= lanes * msg_len
    {
        let num_cosets = 1usize << params.log_inv_rate;
        let enc_coset = &mut encoded_scratch[..lanes * msg_len];
        let mut dt_ntt_ns = 0u128;
        let mut dt_hash_ns = 0u128;
        let mut total_perms = 0u64;
        for c in 0..num_cosets {
            let t0 = std::time::Instant::now();
            ntt.encode_rs_k_coset_par(&witness, lanes, msg_len, params.log_inv_rate, c, enc_coset);
            dt_ntt_ns += t0.elapsed().as_nanos();

            let t1 = std::time::Instant::now();
            let col_offset = c * msg_len;
            let cw_sub = &mut codeword_cols[col_offset * lanes..(col_offset + msg_len) * lanes];
            let dig_sub = &mut leaf_digests[col_offset..col_offset + msg_len];
            let enc: &[K] = enc_coset;
            let p_c: u64 = cw_sub
                .par_chunks_mut(8 * lanes)
                .zip(dig_sub.par_chunks_mut(8))
                .enumerate()
                .map(|(bid, (cw_grp, dig_grp))| {
                    let col_base = bid * 8;
                    for lane in 0..lanes {
                        let off = lane * msg_len + col_base;
                        let src = &enc[off..off + 8];
                        cw_grp[lane] = src[0];
                        cw_grp[lanes + lane] = src[1];
                        cw_grp[2 * lanes + lane] = src[2];
                        cw_grp[3 * lanes + lane] = src[3];
                        cw_grp[4 * lanes + lane] = src[4];
                        cw_grp[5 * lanes + lane] = src[5];
                        cw_grp[6 * lanes + lane] = src[6];
                        cw_grp[7 * lanes + lane] = src[7];
                    }
                    let raw = k_slice_as_le_bytes(cw_grp);
                    let refs: [&[u8]; 8] =
                        core::array::from_fn(|k| &raw[k * leaf_stride..(k + 1) * leaf_stride]);
                    let (digs, perms) = hash_leaf_384_x8_raw(&refs);
                    dig_grp.copy_from_slice(&digs);
                    perms
                })
                .sum();
            total_perms += p_c;
            dt_hash_ns += t1.elapsed().as_nanos();
        }
        add_keccak_count(total_perms);
        let t_tree = std::time::Instant::now();
        let tree = MerkleTree::build_from_leaf_digests(&leaf_digests);
        if std::env::var_os("KWARP_PROF").is_some() && block_len >= 65536 {
            eprintln!(
                "      [PROF COMMIT-C] ntt={:.1}ms hash={:.1}ms tree={:.1}ms",
                dt_ntt_ns as f64 * 1e-6,
                dt_hash_ns as f64 * 1e-6,
                t_tree.elapsed().as_secs_f64() * 1e3
            );
        }
        return CommittedInput {
            claim: InputClaim {
                root: tree.root(),
                point: Vec::new(),
                value: E256::ZERO,
            },
            witness,
            codeword_cols,
            leaf_bytes: Vec::new(),
            tree,
        };
    }

    // Stream half-cosets (`num_hc = 2 << log_inv_rate = 8`, each `64 MiB` L3-resident at `mu = 24`!)
    if params.log_inv_rate >= 1 && msg_len >= 16 && encoded_scratch.len() >= lanes * (msg_len >> 1) {
        let sub_len = msg_len >> 1;
        let num_hc = 2usize << params.log_inv_rate;
        let enc_half = &mut encoded_scratch[..lanes * sub_len];
        let mut dt_ntt_ns = 0u128;
        let mut dt_hash_ns = 0u128;
        let mut total_perms = 0u64;
        for hc in 0..num_hc {
            let t0 = std::time::Instant::now();
            enc_half
                .par_chunks_mut(sub_len)
                .enumerate()
                .for_each(|(lane, dst_row)| {
                    let row = &witness[lane * msg_len..(lane + 1) * msg_len];
                    ntt.encode_rs_k_half_coset(row, params.log_inv_rate, hc, dst_row);
                });
            dt_ntt_ns += t0.elapsed().as_nanos();

            let t1 = std::time::Instant::now();
            let col_offset = hc * sub_len;
            let cw_sub = &mut codeword_cols[col_offset * lanes..(col_offset + sub_len) * lanes];
            let dig_sub = &mut leaf_digests[col_offset..col_offset + sub_len];
            let enc: &[K] = enc_half;
            let p_hc: u64 = cw_sub
                .par_chunks_mut(8 * lanes)
                .zip(dig_sub.par_chunks_mut(8))
                .enumerate()
                .map(|(bid, (cw_grp, dig_grp))| {
                    let col_base = bid * 8;
                    for lane in 0..lanes {
                        let off = lane * sub_len + col_base;
                        let src = &enc[off..off + 8];
                        cw_grp[lane] = src[0];
                        cw_grp[lanes + lane] = src[1];
                        cw_grp[2 * lanes + lane] = src[2];
                        cw_grp[3 * lanes + lane] = src[3];
                        cw_grp[4 * lanes + lane] = src[4];
                        cw_grp[5 * lanes + lane] = src[5];
                        cw_grp[6 * lanes + lane] = src[6];
                        cw_grp[7 * lanes + lane] = src[7];
                    }
                    let raw = k_slice_as_le_bytes(cw_grp);
                    let refs: [&[u8]; 8] =
                        core::array::from_fn(|k| &raw[k * leaf_stride..(k + 1) * leaf_stride]);
                    let (digs, perms) = hash_leaf_384_x8_raw(&refs);
                    dig_grp.copy_from_slice(&digs);
                    perms
                })
                .sum();
            total_perms += p_hc;
            dt_hash_ns += t1.elapsed().as_nanos();
        }
        add_keccak_count(total_perms);
        let t_tree = std::time::Instant::now();
        let tree = MerkleTree::build_from_leaf_digests(&leaf_digests);
        if std::env::var_os("KWARP_PROF").is_some() && block_len >= 65536 {
            eprintln!(
                "      [PROF COMMIT] ntt={:.1}ms hash={:.1}ms tree={:.1}ms",
                dt_ntt_ns as f64 * 1e-6,
                dt_hash_ns as f64 * 1e-6,
                t_tree.elapsed().as_secs_f64() * 1e3
            );
        }
        return CommittedInput {
            claim: InputClaim {
                root: tree.root(),
                point: Vec::new(),
                value: E256::ZERO,
            },
            witness,
            codeword_cols,
            leaf_bytes: Vec::new(),
            tree,
        };
    }

    assert_eq!(encoded_scratch.len(), lanes * block_len);
    let t_ntt = std::time::Instant::now();
    encoded_scratch
        .par_chunks_mut(block_len)
        .enumerate()
        .for_each(|(lane, dst_row)| {
            let row = &witness[lane * msg_len..(lane + 1) * msg_len];
            ntt.encode_rs_k_into(row, params.log_inv_rate, dst_row);
        });
    let dt_ntt = t_ntt.elapsed();

    let t_hash = std::time::Instant::now();
    let full_batches = block_len / 8;
    if full_batches > 0 {
        let enc: &[K] = encoded_scratch;
        let total_perms: u64 = codeword_cols[..full_batches * 8 * lanes]
            .par_chunks_mut(8 * lanes)
            .zip(leaf_digests[..full_batches * 8].par_chunks_mut(8))
            .enumerate()
            .map(|(bid, (cw_grp, dig_grp))| {
                let col_base = bid * 8;
                for lane in 0..lanes {
                    let off = lane * block_len + col_base;
                    let src = &enc[off..off + 8];
                    cw_grp[lane] = src[0];
                    cw_grp[lanes + lane] = src[1];
                    cw_grp[2 * lanes + lane] = src[2];
                    cw_grp[3 * lanes + lane] = src[3];
                    cw_grp[4 * lanes + lane] = src[4];
                    cw_grp[5 * lanes + lane] = src[5];
                    cw_grp[6 * lanes + lane] = src[6];
                    cw_grp[7 * lanes + lane] = src[7];
                }
                let raw = k_slice_as_le_bytes(cw_grp);
                let refs: [&[u8]; 8] =
                    core::array::from_fn(|k| &raw[k * leaf_stride..(k + 1) * leaf_stride]);
                let (digs, perms) = hash_leaf_384_x8_raw(&refs);
                dig_grp.copy_from_slice(&digs);
                perms
            })
            .sum();
        add_keccak_count(total_perms);
    }
    let mut tail_perms = 0u64;
    for col in (full_batches * 8)..block_len {
        let dst = &mut codeword_cols[col * lanes..(col + 1) * lanes];
        for lane in 0..lanes {
            dst[lane] = encoded_scratch[lane * block_len + col];
        }
        let (d, p) = hash_leaf_384_raw(k_slice_as_le_bytes(dst));
        leaf_digests[col] = d;
        tail_perms += p;
    }
    add_keccak_count(tail_perms);

    let dt_hash = t_hash.elapsed();
    let t_tree = std::time::Instant::now();
    let tree = MerkleTree::build_from_leaf_digests(&leaf_digests);
    if std::env::var_os("KWARP_PROF").is_some() && block_len >= 65536 {
        eprintln!(
            "      [PROF COMMIT] ntt={:.1}ms hash={:.1}ms tree={:.1}ms",
            dt_ntt.as_secs_f64() * 1e3,
            dt_hash.as_secs_f64() * 1e3,
            t_tree.elapsed().as_secs_f64() * 1e3
        );
    }
    let claim = InputClaim {
        root: tree.root(),
        point: Vec::new(),
        value: E256::ZERO,
    };
    CommittedInput {
        claim,
        witness,
        codeword_cols,
        leaf_bytes: Vec::new(),
        tree,
    }
}

/// Commit to a `K`-witness polynomial without evaluating a point claim (for weighted-claim WARP!).
pub fn commit_witness_only(
    params: &WarpParams,
    ntt: &AdditiveNtt,
    witness: Vec<K>,
) -> CommittedInput {
    let sc_len = if params.log_inv_rate >= 1 && params.lane_msg_len() >= 16 {
        if params.lanes() < 32 || params.lanes() * params.lane_msg_len() <= (1usize << 27) {
            params.lanes() * params.lane_msg_len()
        } else {
            params.lanes() * (params.lane_msg_len() >> 1)
        }
    } else {
        params.lanes() * params.block_len()
    };
    let mut scratch: Vec<K> = unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(sc_len) };
    commit_witness_only_with_scratch(params, ntt, witness, &mut scratch)
}

/// Zero-Store Streaming RS Commit for Single-Commit Direct mode:
/// Encodes half-cosets / cosets into a reusable L3/DRAM scratch buffer and hashes 8 columns at a time
/// in a tiny `8 * lanes * 8 B` L1d stack buffer straight into `leaf_digests` — NEVER allocating
/// `2.00–4.00 GiB` `codeword_cols`! Queried L0 leaves are recomputed on demand in `open_rs_k_leaves_streaming`.
pub fn commit_witness_rs_no_store(
    params: &WarpParams,
    ntt: &AdditiveNtt,
    witness: Vec<K>,
) -> CommittedInput {
    assert_eq!(witness.len(), 1 << params.mu);
    let lanes = params.lanes();
    let msg_len = params.lane_msg_len();
    let block_len = params.block_len();
    let leaf_stride = params.input_leaf_bytes();

    if params.log_inv_rate < 1 || msg_len < 16 {
        return commit_witness_only(params, ntt, witness);
    }

    let mut leaf_digests: Vec<Digest384> =
        unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(block_len) };
    let mut dt_ntt_ns = 0u128;
    let mut dt_hash_ns = 0u128;
    let mut total_perms = 0u64;

    // Use full-coset pair-fused NTT (`1×` witness read per full coset + shared `butterfly_k_copy`)
    // whenever `enc_coset` fits comfortably (`<= 1.0 GiB`, i.e., `lanes * msg_len <= 1 << 27` -> up to `mu = 27`!)
    // so BOTH `k0 = 4` (`16` lanes) AND `k0 = 6` (`64` lanes) halve witness DRAM reads & top-level muls!
    if lanes < 32 || lanes * msg_len <= (1usize << 27) {
        let num_cosets = 1usize << params.log_inv_rate;
        let mut enc_coset: Vec<K> =
            unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(lanes * msg_len) };
        for c in 0..num_cosets {
            let t0 = std::time::Instant::now();
            ntt.encode_rs_k_coset_par(&witness, lanes, msg_len, params.log_inv_rate, c, &mut enc_coset);
            dt_ntt_ns += t0.elapsed().as_nanos();

            let t1 = std::time::Instant::now();
            let col_offset = c * msg_len;
            let dig_sub = &mut leaf_digests[col_offset..col_offset + msg_len];
            let enc: &[K] = &enc_coset;
            let p_c: u64 = dig_sub
                .par_chunks_mut(8)
                .enumerate()
                .map_init(
                    || vec![K::ZERO; 8 * lanes],
                    |cw_grp, (bid, dig_grp)| {
                        let col_base = bid * 8;
                        for lane in 0..lanes {
                            let off = lane * msg_len + col_base;
                            let src = &enc[off..off + 8];
                            cw_grp[lane] = src[0];
                            cw_grp[lanes + lane] = src[1];
                            cw_grp[2 * lanes + lane] = src[2];
                            cw_grp[3 * lanes + lane] = src[3];
                            cw_grp[4 * lanes + lane] = src[4];
                            cw_grp[5 * lanes + lane] = src[5];
                            cw_grp[6 * lanes + lane] = src[6];
                            cw_grp[7 * lanes + lane] = src[7];
                        }
                        let raw = k_slice_as_le_bytes(cw_grp);
                        let refs: [&[u8]; 8] =
                            core::array::from_fn(|k| &raw[k * leaf_stride..(k + 1) * leaf_stride]);
                        let (digs, perms) = hash_leaf_384_x8_raw(&refs);
                        dig_grp.copy_from_slice(&digs);
                        perms
                    },
                )
                .sum();
            total_perms += p_c;
            dt_hash_ns += t1.elapsed().as_nanos();
        }
    } else {
        let sub_len = msg_len >> 1;
        let num_hc = 2usize << params.log_inv_rate;
        let mut enc_half: Vec<K> =
            unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(lanes * sub_len) };
        for hc in 0..num_hc {
            let t0 = std::time::Instant::now();
            enc_half
                .par_chunks_mut(sub_len)
                .enumerate()
                .for_each(|(lane, dst_row)| {
                    let row = &witness[lane * msg_len..(lane + 1) * msg_len];
                    ntt.encode_rs_k_half_coset(row, params.log_inv_rate, hc, dst_row);
                });
            dt_ntt_ns += t0.elapsed().as_nanos();

            let t1 = std::time::Instant::now();
            let col_offset = hc * sub_len;
            let dig_sub = &mut leaf_digests[col_offset..col_offset + sub_len];
            let enc: &[K] = &enc_half;
            let p_hc: u64 = dig_sub
                .par_chunks_mut(8)
                .enumerate()
                .map_init(
                    || vec![K::ZERO; 8 * lanes],
                    |cw_grp, (bid, dig_grp)| {
                        let col_base = bid * 8;
                        for lane in 0..lanes {
                            let off = lane * sub_len + col_base;
                            let src = &enc[off..off + 8];
                            cw_grp[lane] = src[0];
                            cw_grp[lanes + lane] = src[1];
                            cw_grp[2 * lanes + lane] = src[2];
                            cw_grp[3 * lanes + lane] = src[3];
                            cw_grp[4 * lanes + lane] = src[4];
                            cw_grp[5 * lanes + lane] = src[5];
                            cw_grp[6 * lanes + lane] = src[6];
                            cw_grp[7 * lanes + lane] = src[7];
                        }
                        let raw = k_slice_as_le_bytes(cw_grp);
                        let refs: [&[u8]; 8] =
                            core::array::from_fn(|k| &raw[k * leaf_stride..(k + 1) * leaf_stride]);
                        let (digs, perms) = hash_leaf_384_x8_raw(&refs);
                        dig_grp.copy_from_slice(&digs);
                        perms
                    },
                )
                .sum();
            total_perms += p_hc;
            dt_hash_ns += t1.elapsed().as_nanos();
        }
    }

    add_keccak_count(total_perms);
    let t_tree = std::time::Instant::now();
    let tree = MerkleTree::build_from_leaf_digests(&leaf_digests);
    if std::env::var_os("KWARP_PROF").is_some() && block_len >= 65536 {
        eprintln!(
            "      [PROF COMMIT-NOSTORE] ntt={:.1}ms hash={:.1}ms tree={:.1}ms",
            dt_ntt_ns as f64 * 1e-6,
            dt_hash_ns as f64 * 1e-6,
            t_tree.elapsed().as_secs_f64() * 1e3
        );
    }
    CommittedInput {
        claim: InputClaim {
            root: tree.root(),
            point: Vec::new(),
            value: E256::ZERO,
        },
        witness,
        codeword_cols: Vec::new(),
        leaf_bytes: Vec::new(),
        tree,
    }
}

/// On-demand streaming RS L0 leaf evaluation for `commit_witness_rs_no_store`:
/// Parallelizes over `lane in 0..lanes` ONCE so each lane's `16 MiB` row stays hot in L3 cache across
/// all touched half-cosets (`4×` less `witness` DRAM traffic!), using our pruned sparse subtree NTT
/// (`encode_rs_k_half_coset_sparse`) with a per-thread `8 MiB` scratch buffer (ZERO `512 MiB` alloc!).
pub fn open_rs_k_leaves_streaming(
    ntt: &AdditiveNtt,
    witness: &[K],
    lanes: usize,
    msg_len: usize,
    log_inv_rate: usize,
    queries: &[usize],
) -> std::collections::HashMap<usize, Vec<u8>> {
    let mut unique: Vec<usize> = queries.to_vec();
    unique.sort_unstable();
    unique.dedup();

    let mut out = std::collections::HashMap::with_capacity(unique.len());
    if log_inv_rate >= 1 && msg_len >= 16 {
        let sub_len = msg_len >> 1;
        let num_cosets = 1usize << log_inv_rate;
        let num_hc = 2 * num_cosets;
        let mut by_hc: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_hc];
        for (u_idx, &col) in unique.iter().enumerate() {
            let hc = col / sub_len;
            by_hc[hc].push((col - hc * sub_len, u_idx));
        }
        let by_coset: Vec<(usize, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>)> = (0..num_cosets)
            .filter_map(|c| {
                let lo = &by_hc[2 * c];
                let hi = &by_hc[2 * c + 1];
                if lo.is_empty() && hi.is_empty() {
                    return None;
                }
                let loc_lo: Vec<usize> = lo.iter().map(|&(l, _)| l).collect();
                let u_lo: Vec<usize> = lo.iter().map(|&(_, u)| u).collect();
                let loc_hi: Vec<usize> = hi.iter().map(|&(l, _)| l).collect();
                let u_hi: Vec<usize> = hi.iter().map(|&(_, u)| u).collect();
                Some((c, loc_lo, u_lo, loc_hi, u_hi))
            })
            .collect();
        let n_u = unique.len();

        // Pair-fused full-coset sparse NTT: reads each lane's `row` ONCE per full coset (`2×` fewer
        // DRAM reads & `2×` fewer top-level `VPCLMULQDQ` muls!) with per-worker `(lo, hi)` scratch!
        let lane_vals: Vec<Vec<K>> = if lanes >= 32 {
            (0..lanes)
                .into_par_iter()
                .map_init(
                    || {
                        (
                            unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit::<K>(sub_len) },
                            unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit::<K>(sub_len) },
                        )
                    },
                    |(dst_lo, dst_hi), lane| {
                        let row = &witness[lane * msg_len..(lane + 1) * msg_len];
                        let mut vals = vec![K::ZERO; n_u];
                        for (c, loc_lo, u_lo, loc_hi, u_hi) in &by_coset {
                            ntt.encode_rs_k_coset_sparse(
                                row,
                                log_inv_rate,
                                *c,
                                loc_lo,
                                loc_hi,
                                dst_lo,
                                dst_hi,
                            );
                            for (&loc, &ui) in loc_lo.iter().zip(u_lo) {
                                vals[ui] = dst_lo[loc];
                            }
                            for (&loc, &ui) in loc_hi.iter().zip(u_hi) {
                                vals[ui] = dst_hi[loc];
                            }
                        }
                        vals
                    },
                )
                .collect()
        } else {
            let n_act = by_coset.len();
            let tasks: Vec<(usize, usize, Vec<K>, Vec<K>)> = (0..(lanes * n_act))
                .into_par_iter()
                .map_init(
                    || {
                        (
                            unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit::<K>(sub_len) },
                            unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit::<K>(sub_len) },
                        )
                    },
                    |(dst_lo, dst_hi), tid| {
                        let lane = tid / n_act;
                        let ai = tid % n_act;
                        let (c, ref loc_lo, _, ref loc_hi, _) = by_coset[ai];
                        let row = &witness[lane * msg_len..(lane + 1) * msg_len];
                        ntt.encode_rs_k_coset_sparse(
                            row,
                            log_inv_rate,
                            c,
                            loc_lo,
                            loc_hi,
                            dst_lo,
                            dst_hi,
                        );
                        let got_lo: Vec<K> = loc_lo.iter().map(|&loc| dst_lo[loc]).collect();
                        let got_hi: Vec<K> = loc_hi.iter().map(|&loc| dst_hi[loc]).collect();
                        (lane, ai, got_lo, got_hi)
                    },
                )
                .collect();
            let mut grid = vec![vec![K::ZERO; n_u]; lanes];
            for (lane, ai, got_lo, got_hi) in tasks {
                for (&ui, &val) in by_coset[ai].2.iter().zip(&got_lo) {
                    grid[lane][ui] = val;
                }
                for (&ui, &val) in by_coset[ai].4.iter().zip(&got_hi) {
                    grid[lane][ui] = val;
                }
            }
            grid
        };

        for (u_idx, &col) in unique.iter().enumerate() {
            let mut buf = Vec::with_capacity(lanes * 8);
            for lane in 0..lanes {
                buf.extend_from_slice(&lane_vals[lane][u_idx].to_le_bytes());
            }
            out.insert(col, buf);
        }
    } else {
        let block_len = msg_len << log_inv_rate;
        let enc_rows: Vec<Vec<K>> = (0..lanes)
            .into_par_iter()
            .map(|lane| ntt.encode_rs_k(&witness[lane * msg_len..(lane + 1) * msg_len], log_inv_rate))
            .collect();
        for &col in &unique {
            let mut buf = Vec::with_capacity(lanes * 8);
            for lane in 0..lanes {
                buf.extend_from_slice(&enc_rows[lane][col].to_le_bytes());
            }
            debug_assert!(col < block_len);
            out.insert(col, buf);
        }
    }
    out
}

/// Interleaved 2-lane Factor-641 Binary-FRS commit (`params.lanes() == 2`, `mu = 24` flagship case!):
/// Uses ONE `grid2: &mut [[K; 2]]` (`672 MiB`), cutting random DRAM cache-line misses during
/// `scatter+hash` in HALF (`84M -> 42M`) + register-resident `K8` Good-Thomas PFA!
pub fn commit_witness_frs_2lanes_with_scratch(
    params: &WarpParams,
    pfa: &BinaryFrsPfa,
    witness: Vec<K>,
    grid2: &mut [[K; 2]],
) -> CommittedInput {
    assert_eq!(params.lanes(), 2);
    assert_eq!(witness.len(), 1 << params.mu);
    let s = params.fold_s;
    let msg_len = params.lane_msg_len();
    let num_blocks = params.num_blocks;
    let leaf_elems = params.leaf_elems();
    let leaf_stride = params.input_leaf_bytes();
    assert_eq!(pfa.n, num_blocks * s);
    assert_eq!(grid2.len(), pfa.n);

    let t_pfa = std::time::Instant::now();
    let (row0, row1) = witness.split_at(msg_len);
    pfa.encode_crt_grid_2lanes_into(row0, row1, grid2);
    let dt_pfa = t_pfa.elapsed();

    let t_hash = std::time::Instant::now();
    let mut codeword_cols: Vec<K> =
        unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(num_blocks * leaf_elems) };
    let mut leaf_digests: Vec<Digest384> =
        unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(num_blocks) };
    let blk_chunk = 2048usize;
    let g2: &[[K; 2]] = grid2;
    let total_perms: u64 = codeword_cols
        .par_chunks_mut(blk_chunk * leaf_elems)
        .zip(leaf_digests.par_chunks_mut(blk_chunk))
        .enumerate()
        .map(|(cid, (cw_chunk, dig_chunk))| {
            let blk_start = cid * blk_chunk;
            let n_blks = cw_chunk.len() / leaf_elems;
            let r_facs = pfa.factors.len();
            let mut rem = [0usize; 8];
            let mut strides = [1usize; 8];
            for i in (0..r_facs - 1).rev() {
                strides[i] = strides[i + 1] * pfa.factors[i + 1];
            }
            let j_init = blk_start * s;
            let mut pos = 0usize;
            for i in 0..r_facs {
                rem[i] = j_init % pfa.factors[i];
                pos += rem[i] * strides[i];
            }
            const PREF_AHEAD: usize = 24;
            let mut rem_p = rem;
            let mut pos_p = pos;
            for _ in 0..PREF_AHEAD {
                for i in 0..r_facs {
                    rem_p[i] += 1;
                    pos_p += strides[i];
                    if rem_p[i] == pfa.factors[i] {
                        rem_p[i] = 0;
                        pos_p -= pfa.factors[i] * strides[i];
                    }
                }
            }
            let mut perms = 0u64;
            let full8 = n_blks / 8;
            for g in 0..full8 {
                let g_base = g * 8;
                for k in 0..8 {
                    let b_off = g_base + k;
                    let cw_blk = &mut cw_chunk[b_off * leaf_elems..(b_off + 1) * leaf_elems];
                    for r in 0..s {
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                            _mm_prefetch(g2.as_ptr().add(pos_p).cast::<i8>(), _MM_HINT_T0);
                        }
                        let [v0, v1] = g2[pos];
                        cw_blk[2 * r] = v0;
                        cw_blk[2 * r + 1] = v1;
                        for i in 0..r_facs {
                            rem[i] += 1;
                            pos += strides[i];
                            if rem[i] == pfa.factors[i] {
                                rem[i] = 0;
                                pos -= pfa.factors[i] * strides[i];
                            }
                            rem_p[i] += 1;
                            pos_p += strides[i];
                            if rem_p[i] == pfa.factors[i] {
                                rem_p[i] = 0;
                                pos_p -= pfa.factors[i] * strides[i];
                            }
                        }
                    }
                }
                let raw = k_slice_as_le_bytes(
                    &cw_chunk[g_base * leaf_elems..(g_base + 8) * leaf_elems],
                );
                let refs: [&[u8]; 8] =
                    core::array::from_fn(|k| &raw[k * leaf_stride..(k + 1) * leaf_stride]);
                let (digs, p) = hash_leaf_384_x8_raw(&refs);
                dig_chunk[g_base..g_base + 8].copy_from_slice(&digs);
                perms += p;
            }
            for b_off in (full8 * 8)..n_blks {
                let cw_blk = &mut cw_chunk[b_off * leaf_elems..(b_off + 1) * leaf_elems];
                for r in 0..s {
                    let [v0, v1] = g2[pos];
                    cw_blk[2 * r] = v0;
                    cw_blk[2 * r + 1] = v1;
                    for i in 0..r_facs {
                        rem[i] += 1;
                        pos += strides[i];
                        if rem[i] == pfa.factors[i] {
                            rem[i] = 0;
                            pos -= pfa.factors[i] * strides[i];
                        }
                    }
                }
                let (d, p) = hash_leaf_384_raw(k_slice_as_le_bytes(cw_blk));
                dig_chunk[b_off] = d;
                perms += p;
            }
            perms
        })
        .sum();
    add_keccak_count(total_perms);
    let dt_hash = t_hash.elapsed();
    let t_tree = std::time::Instant::now();
    let tree = MerkleTree::build_from_leaf_digests(&leaf_digests);
    if std::env::var_os("KWARP_PROF").is_some() && num_blocks >= 65536 {
        eprintln!(
            "      [PROF FRS-2L] pfa={:.1}ms scatter+hash={:.1}ms tree={:.1}ms",
            dt_pfa.as_secs_f64() * 1e3,
            dt_hash.as_secs_f64() * 1e3,
            t_tree.elapsed().as_secs_f64() * 1e3
        );
    }
    CommittedInput {
        claim: InputClaim {
            root: tree.root(),
            point: Vec::new(),
            value: E256::ZERO,
        },
        witness,
        codeword_cols,
        leaf_bytes: Vec::new(),
        tree,
    }
}

/// Commit to a `K`-witness polynomial via Factor-641 Binary Folded-RS (`BinaryFrsPfa`),
/// reusing caller-owned `MADV_HUGEPAGE` `grids_scratch` (`lanes` buffers of len `pfa.n`)!
pub fn commit_witness_frs_with_scratch(
    params: &WarpParams,
    pfa: &BinaryFrsPfa,
    witness: Vec<K>,
    grids: &mut [Vec<K>],
) -> CommittedInput {
    assert_eq!(witness.len(), 1 << params.mu);
    let lanes = params.lanes();
    let s = params.fold_s;
    let msg_len = params.lane_msg_len();
    let num_blocks = params.num_blocks;
    let leaf_elems = params.leaf_elems();
    let leaf_stride = params.input_leaf_bytes();
    assert_eq!(pfa.n, num_blocks * s);
    assert_eq!(grids.len(), lanes);

    // 1. Encode each of the `lanes` monomial-basis rows into its CRT grid (`8-way VPCLMULQDQ K8 PFA`!)
    let t_pfa = std::time::Instant::now();
    for lane in 0..lanes {
        let row = &witness[lane * msg_len..(lane + 1) * msg_len];
        pfa.encode_crt_grid_into(row, &mut grids[lane]);
    }
    let dt_pfa = t_pfa.elapsed();

    // 2. Parallel CRT-grid -> folded-block scatter FUSED with 8-way AVX-512 Keccak-384 leaf hashing!
    let t_hash = std::time::Instant::now();
    let mut codeword_cols: Vec<K> =
        unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(num_blocks * leaf_elems) };
    let mut leaf_digests: Vec<Digest384> =
        unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(num_blocks) };
    let blk_chunk = 2048usize; // multiple of 8!
    let grids_ref: &[Vec<K>] = grids;
    let total_perms: u64 = codeword_cols
        .par_chunks_mut(blk_chunk * leaf_elems)
        .zip(leaf_digests.par_chunks_mut(blk_chunk))
        .enumerate()
        .map(|(cid, (cw_chunk, dig_chunk))| {
            let blk_start = cid * blk_chunk;
            let n_blks = cw_chunk.len() / leaf_elems;
            let r_facs = pfa.factors.len();
            let mut rem = [0usize; 8];
            let mut strides = [1usize; 8];
            for i in (0..r_facs - 1).rev() {
                strides[i] = strides[i + 1] * pfa.factors[i + 1];
            }
            let j_init = blk_start * s;
            let mut pos = 0usize;
            for i in 0..r_facs {
                rem[i] = j_init % pfa.factors[i];
                pos += rem[i] * strides[i];
            }
            // Software prefetch lookahead (`16` CRT steps ahead) to hide DDR5 random-read latency!
            const PREF_AHEAD: usize = 16;
            let mut rem_p = rem;
            let mut pos_p = pos;
            for _ in 0..PREF_AHEAD {
                for i in 0..r_facs {
                    rem_p[i] += 1;
                    pos_p += strides[i];
                    if rem_p[i] == pfa.factors[i] {
                        rem_p[i] = 0;
                        pos_p -= pfa.factors[i] * strides[i];
                    }
                }
            }
            let mut perms = 0u64;
            let full8 = n_blks / 8;
            for g in 0..full8 {
                let g_base = g * 8;
                for k in 0..8 {
                    let b_off = g_base + k;
                    let cw_blk = &mut cw_chunk[b_off * leaf_elems..(b_off + 1) * leaf_elems];
                    for r in 0..s {
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                            for lane in 0..lanes {
                                _mm_prefetch(
                                    grids_ref[lane].as_ptr().add(pos_p).cast::<i8>(),
                                    _MM_HINT_T0,
                                );
                            }
                        }
                        for lane in 0..lanes {
                            cw_blk[r * lanes + lane] = grids_ref[lane][pos];
                        }
                        for i in 0..r_facs {
                            rem[i] += 1;
                            pos += strides[i];
                            if rem[i] == pfa.factors[i] {
                                rem[i] = 0;
                                pos -= pfa.factors[i] * strides[i];
                            }
                            rem_p[i] += 1;
                            pos_p += strides[i];
                            if rem_p[i] == pfa.factors[i] {
                                rem_p[i] = 0;
                                pos_p -= pfa.factors[i] * strides[i];
                            }
                        }
                    }
                }
                let raw = k_slice_as_le_bytes(
                    &cw_chunk[g_base * leaf_elems..(g_base + 8) * leaf_elems],
                );
                let refs: [&[u8]; 8] =
                    core::array::from_fn(|k| &raw[k * leaf_stride..(k + 1) * leaf_stride]);
                let (digs, p) = hash_leaf_384_x8_raw(&refs);
                dig_chunk[g_base..g_base + 8].copy_from_slice(&digs);
                perms += p;
            }
            for b_off in (full8 * 8)..n_blks {
                let cw_blk = &mut cw_chunk[b_off * leaf_elems..(b_off + 1) * leaf_elems];
                for r in 0..s {
                    for lane in 0..lanes {
                        cw_blk[r * lanes + lane] = grids_ref[lane][pos];
                    }
                    for i in 0..r_facs {
                        rem[i] += 1;
                        pos += strides[i];
                        if rem[i] == pfa.factors[i] {
                            rem[i] = 0;
                            pos -= pfa.factors[i] * strides[i];
                        }
                    }
                }
                let (d, p) = hash_leaf_384_raw(k_slice_as_le_bytes(cw_blk));
                dig_chunk[b_off] = d;
                perms += p;
            }
            perms
        })
        .sum();
    add_keccak_count(total_perms);
    let dt_hash = t_hash.elapsed();
    let t_tree = std::time::Instant::now();
    let tree = MerkleTree::build_from_leaf_digests(&leaf_digests);
    if std::env::var_os("KWARP_PROF").is_some() && num_blocks >= 65536 {
        eprintln!(
            "      [PROF FRS] pfa={:.1}ms scatter+hash={:.1}ms tree={:.1}ms",
            dt_pfa.as_secs_f64() * 1e3,
            dt_hash.as_secs_f64() * 1e3,
            t_tree.elapsed().as_secs_f64() * 1e3
        );
    }
    let claim = InputClaim {
        root: tree.root(),
        point: Vec::new(),
        value: E256::ZERO,
    };
    CommittedInput {
        claim,
        witness,
        codeword_cols,
        leaf_bytes: Vec::new(),
        tree,
    }
}

/// Commit to a `K`-witness polynomial via Factor-641 Binary Folded-RS (`BinaryFrsPfa`)!
pub fn commit_witness_frs(
    params: &WarpParams,
    pfa: &BinaryFrsPfa,
    witness: Vec<K>,
) -> CommittedInput {
    let mut grids: Vec<Vec<K>> = (0..params.lanes())
        .map(|_| unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(pfa.n) })
        .collect();
    commit_witness_frs_with_scratch(params, pfa, witness, &mut grids)
}

/// Generalized Weighted-Claim Binary-Field WARP M-to-1 Prover (`ePrint 2025/753`):
/// Accumulates `M` committed `K`-witnesses with general MLE-friendly weights (`BatchWeightSpec`s)
/// directly into ONE `AccumulatedWitness` (`root_acc`, `r_acc`, `v_acc`) with **ZERO NTTs/PFAs**!
pub fn warp_accumulate_prove_weighted(
    params: &WarpParams,
    inputs: &[CommittedInput],
    specs: &[BatchWeightSpec],
    tr: &mut Transcript,
) -> (WarpProof, AccumulatedWitness) {
    let m = params.m_instances;
    assert_eq!(inputs.len(), m);
    assert_eq!(specs.len(), m);

    tr.absorb_u64(m as u64);
    tr.absorb_u64(params.mu as u64);
    for (inp, sp) in inputs.iter().zip(specs) {
        tr.absorb_digest(&inp.claim.root);
        tr.absorb_e256(sp.target);
    }

    let alpha = tr.challenge_e256();
    let alpha_pows = powers_e256(alpha, m);
    let w_tables: Vec<Vec<E256>> = specs.iter().map(|sp| sp.materialize_weight()).collect();
    warp_accumulate_prove_from_weights(params, inputs, w_tables, &alpha_pows, tr)
}

enum WeightStore {
    Vecs(Vec<Vec<E256>>),
    Arena { buf: Vec<E256>, stride: usize },
}

impl WeightStore {
    #[inline(always)]
    fn get(&self, j: usize) -> &[E256] {
        match self {
            WeightStore::Vecs(v) => &v[j],
            WeightStore::Arena { buf, stride } => &buf[j * *stride..(j + 1) * *stride],
        }
    }

    #[inline(always)]
    fn get_mut(&mut self, j: usize) -> &mut [E256] {
        match self {
            WeightStore::Vecs(v) => &mut v[j],
            WeightStore::Arena { buf, stride } => &mut buf[j * *stride..(j + 1) * *stride],
        }
    }

    #[inline(always)]
    fn truncate_all(&mut self, len: usize) {
        if let WeightStore::Vecs(v) = self {
            for wt in v.iter_mut() {
                wt.truncate(len);
            }
        }
    }
}

/// Batched-GKR Binary-Field WARP M-to-1 Prover (Milestone 8!):
/// Accumulates `M = 8` committed `K`-witnesses sharing ONE single `BatchedWeightSpec`
/// (`sum_m <W_m, Q_m> == spec.target`) using shared `eq` tables + 4-way AVX-512 `E256x4::mul_k4`
/// sumcheck & codeword fold + fused L2 8-way AVX-512 Keccak-384 Merkle leaf hashing!
pub fn warp_accumulate_prove_batched(
    params: &WarpParams,
    inputs: &[CommittedInput],
    spec: &BatchedWeightSpec,
    tr: &mut Transcript,
) -> (WarpProof, AccumulatedWitness) {
    warp_accumulate_prove_batched_with_arena(params, inputs, spec, None, tr)
}

/// Same as `warp_accumulate_prove_batched`, reusing an already-faulted `Vec<E256>` arena
/// (handed over from GKR's `BlockWitness`) for `w_tables` (`ZERO` `4.00 GiB` kernel page faults!).
pub fn warp_accumulate_prove_batched_with_arena(
    params: &WarpParams,
    inputs: &[CommittedInput],
    spec: &BatchedWeightSpec,
    reusable_arena: Option<Vec<E256>>,
    tr: &mut Transcript,
) -> (WarpProof, AccumulatedWitness) {
    let m = params.m_instances;
    assert_eq!(inputs.len(), m);
    assert_eq!(spec.m_batches, m);
    let n_elem = 1usize << params.mu;

    tr.absorb_u64(m as u64);
    tr.absorb_u64(params.mu as u64);
    for inp in inputs {
        tr.absorb_digest(&inp.claim.root);
    }
    tr.absorb_e256(spec.target);

    let t_wmat = std::time::Instant::now();
    let sh = spec.build_shared_tables();
    let (mut eval_0_r0, mut eval_2_r0) = (E256::ZERO, E256::ZERO);
    let store = if let Some(mut arena) = reusable_arena.filter(|a| a.len() >= m * n_elem) {
        for j in 0..m {
            let (s0, s2) = spec.materialize_batch_weight_and_r0_into(
                j,
                &sh,
                &inputs[j].witness,
                &mut arena[j * n_elem..(j + 1) * n_elem],
            );
            eval_0_r0 += s0;
            eval_2_r0 += s2;
        }
        WeightStore::Arena {
            buf: arena,
            stride: n_elem,
        }
    } else {
        let mut w_tables: Vec<Vec<E256>> = Vec::with_capacity(m);
        for j in 0..m {
            let (wj, s0, s2) = spec.materialize_batch_weight_and_r0(j, &sh, &inputs[j].witness);
            w_tables.push(wj);
            eval_0_r0 += s0;
            eval_2_r0 += s2;
        }
        WeightStore::Vecs(w_tables)
    };
    if std::env::var_os("KWARP_PROF").is_some() {
        eprintln!(
            "    [PROF WARP] w_mat+r0 = {:.1} ms",
            t_wmat.elapsed().as_secs_f64() * 1e3
        );
    }
    let ones = vec![E256::ONE; m];
    warp_accumulate_prove_from_weights_opt_r0(
        params,
        inputs,
        store,
        &ones,
        Some((eval_0_r0, eval_2_r0)),
        tr,
    )
}

/// Shared AVX-512 `E256x4`-vectorized WARP M-to-1 accumulation core (with fused L2 Merkle leaf hashing
/// and ZERO dead `2.7 GiB` `acc_cw_cols` buffer!).
fn warp_accumulate_prove_from_weights(
    params: &WarpParams,
    inputs: &[CommittedInput],
    w_tables: Vec<Vec<E256>>,
    alpha_pows: &[E256],
    tr: &mut Transcript,
) -> (WarpProof, AccumulatedWitness) {
    warp_accumulate_prove_from_weights_opt_r0(
        params,
        inputs,
        WeightStore::Vecs(w_tables),
        alpha_pows,
        None,
        tr,
    )
}

fn warp_accumulate_prove_from_weights_opt_r0(
    params: &WarpParams,
    inputs: &[CommittedInput],
    mut w_tables: WeightStore,
    alpha_pows: &[E256],
    precomputed_r0: Option<(E256, E256)>,
    tr: &mut Transcript,
) -> (WarpProof, AccumulatedWitness) {
    let m = params.m_instances;
    let n_elem = 1usize << params.mu;
    let leaf_elems = params.leaf_elems();
    let block_len = params.block_len();
    let acc_stride = params.acc_leaf_bytes();

    let t_sc = std::time::Instant::now();
    let mut sumcheck_rounds = Vec::with_capacity(params.mu);
    let mut r_acc = Vec::with_capacity(params.mu);
    let mut half = n_elem / 2;

    // Round 0 directly on base-field `K` witnesses via 4-way AVX-512 `E256x4::mul_k4` (or precomputed during `w_mat`!).
    let (eval_0_r0, eval_2_r0) = if let Some(r0) = precomputed_r0 {
        r0
    } else {
        let (mut e0_acc, mut e2_acc) = (E256::ZERO, E256::ZERO);
        for j in 0..m {
            let aj = alpha_pows[j];
            let wt = w_tables.get(j);
            let f = &inputs[j].witness;
            let (w_lo, w_hi) = wt.split_at(half);
            let (f_lo, f_hi) = f.split_at(half);
            let (s0, s2) = if half >= 2048 {
                w_lo.par_chunks(4096)
                    .zip(w_hi.par_chunks(4096))
                    .zip(f_lo.par_chunks(4096).zip(f_hi.par_chunks(4096)))
                    .map(|((wl, wh), (fl, fh))| {
                        let mut a0 = E256x4::ZERO;
                        let mut a2 = E256x4::ZERO;
                        let mut i = 0;
                        while i + 4 <= wl.len() {
                            let e0 = E256x4::from_slice(&wl[i..]);
                            let e1 = E256x4::from_slice(&wh[i..]);
                            let e2 = e0.add(e0.add(e1).times_x());
                            let f0 = [fl[i], fl[i + 1], fl[i + 2], fl[i + 3]];
                            let f2 = [
                                fl[i] + (fl[i] + fh[i]) * K::X,
                                fl[i + 1] + (fl[i + 1] + fh[i + 1]) * K::X,
                                fl[i + 2] + (fl[i + 2] + fh[i + 2]) * K::X,
                                fl[i + 3] + (fl[i + 3] + fh[i + 3]) * K::X,
                            ];
                            a0 = a0.add(e0.mul_k4(f0));
                            a2 = a2.add(e2.mul_k4(f2));
                            i += 4;
                        }
                        (a0.hsum(), a2.hsum())
                    })
                    .reduce(|| (E256::ZERO, E256::ZERO), |x, y| (x.0 + y.0, x.1 + y.1))
            } else {
                let (mut a0, mut a2) = (E256::ZERO, E256::ZERO);
                for i in 0..half {
                    let (e0, e1) = (w_lo[i], w_hi[i]);
                    let (f0, f1) = (f_lo[i], f_hi[i]);
                    a0 += e0 * f0;
                    a2 += (e0 + (e0 + e1).times_x()) * (f0 + (f0 + f1) * K::X);
                }
                (a0, a2)
            };
            e0_acc += aj * s0;
            e2_acc += aj * s2;
        }
        (e0_acc, e2_acc)
    };

    let msg0 = SumcheckRoundMsg {
        eval_0: eval_0_r0,
        eval_2: eval_2_r0,
    };
    tr.absorb_e256(msg0.eval_0);
    tr.absorb_e256(msg0.eval_2);
    sumcheck_rounds.push(msg0);
    let chal0 = tr.challenge_e256();
    r_acc.push(chal0);

    // Fused 1-pass Fold + Sumcheck WITH ZERO `2.15 GiB` `f_tables` ALLOCATION!
    // In Round 1, `w_tables[j]` has length `2 * half` (already page-faulted!):
    //   - `w_tables[j][0..half]` receives folded `w` (`wl` -> `w0`, `wh` -> `w1`)
    //   - `w_tables[j][half..2*half]` (dead after reading `w2, w3`!) receives folded `f` (`fl` -> `w2`, `fh` -> `w3`)!
    // Saves `-2.15 GiB` Peak RAM and eliminates 550K 4 KiB kernel page faults (`~160 ms`)!
    let base_f = half; // fixed offset of `f` inside `w_tables[j]` when `in_place_f == true`!
    let mut f_tables: Vec<Vec<E256>> = Vec::new();
    let in_place_f: bool;
    let next_round: usize;
    let mut pending_chal: Option<E256>;

    if params.mu >= 2 && half >= 8192 {
        in_place_f = true;
        let q = half / 2;
        let chal0_4 = E256x4::splat(chal0);
        let (mut eval_0_r1, mut eval_2_r1) = (E256::ZERO, E256::ZERO);
        for j in 0..m {
            let aj = alpha_pows[j];
            let wt = w_tables.get_mut(j);
            let (w_first, w_second) = wt.split_at_mut(half);
            let (w0, w1) = w_first.split_at_mut(q);
            let (w2, w3) = w_second.split_at_mut(q);

            let kw = &inputs[j].witness;
            let (k_first, k_second) = kw.split_at(half);
            let (k0, k1) = k_first.split_at(q);
            let (k2, k3) = k_second.split_at(q);

            let (s0, s2) = w0
                .par_chunks_mut(4096)
                .zip(w1.par_chunks_mut(4096))
                .zip(w2.par_chunks_mut(4096).zip(w3.par_chunks_mut(4096)))
                .zip(
                    k0.par_chunks(4096)
                        .zip(k1.par_chunks(4096))
                        .zip(k2.par_chunks(4096).zip(k3.par_chunks(4096))),
                )
                .map(
                    |(((w0c, w1c), (w2c, w3c)), ((k0c, k1c), (k2c, k3c)))| {
                        let mut a0 = E256x4::ZERO;
                        let mut a2 = E256x4::ZERO;
                        let mut i = 0;
                        while i + 4 <= w0c.len() {
                            let e0_a = E256x4::from_slice(&w0c[i..]);
                            let e0_b = E256x4::from_slice(&w2c[i..]);
                            let wl = e0_a.mul_acc(e0_a.add(e0_b), chal0_4);
                            wl.write_slice(&mut w0c[i..]);

                            let e1_a = E256x4::from_slice(&w1c[i..]);
                            let e1_b = E256x4::from_slice(&w3c[i..]);
                            let wh = e1_a.mul_acc(e1_a.add(e1_b), chal0_4);
                            wh.write_slice(&mut w1c[i..]);

                            let df_l = [
                                k0c[i] + k2c[i],
                                k0c[i + 1] + k2c[i + 1],
                                k0c[i + 2] + k2c[i + 2],
                                k0c[i + 3] + k2c[i + 3],
                            ];
                            let fl_base = E256x4::from_array([
                                E256::from(k0c[i]),
                                E256::from(k0c[i + 1]),
                                E256::from(k0c[i + 2]),
                                E256::from(k0c[i + 3]),
                            ]);
                            let fl = fl_base.add(chal0_4.mul_k4(df_l));
                            // Write `fl` IN PLACE into dead `w2c` (`w_tables[j][base_f ..]`)!
                            fl.write_slice(&mut w2c[i..]);

                            let df_h = [
                                k1c[i] + k3c[i],
                                k1c[i + 1] + k3c[i + 1],
                                k1c[i + 2] + k3c[i + 2],
                                k1c[i + 3] + k3c[i + 3],
                            ];
                            let fh_base = E256x4::from_array([
                                E256::from(k1c[i]),
                                E256::from(k1c[i + 1]),
                                E256::from(k1c[i + 2]),
                                E256::from(k1c[i + 3]),
                            ]);
                            let fh = fh_base.add(chal0_4.mul_k4(df_h));
                            // Write `fh` IN PLACE into dead `w3c` (`w_tables[j][base_f + q ..]`)!
                            fh.write_slice(&mut w3c[i..]);

                            let w2v = wl.add(wl.add(wh).times_x());
                            let f2v = fl.add(fl.add(fh).times_x());
                            a0 = a0.mul_acc(wl, fl);
                            a2 = a2.mul_acc(w2v, f2v);
                            i += 4;
                        }
                        (a0.hsum(), a2.hsum())
                    },
                )
                .reduce(|| (E256::ZERO, E256::ZERO), |x, y| (x.0 + y.0, x.1 + y.1));
            eval_0_r1 += aj * s0;
            eval_2_r1 += aj * s2;
        }
        let msg1 = SumcheckRoundMsg {
            eval_0: eval_0_r1,
            eval_2: eval_2_r1,
        };
        tr.absorb_e256(msg1.eval_0);
        tr.absorb_e256(msg1.eval_2);
        sumcheck_rounds.push(msg1);
        let chal1 = tr.challenge_e256();
        r_acc.push(chal1);
        pending_chal = Some(chal1);
        half = q; // `w` in `[0..2*half]`, `f` in `[base_f..base_f+2*half]`!
        next_round = 2;
    } else {
        in_place_f = false;
        let chal0_4 = E256x4::splat(chal0);
        for j in 0..m {
            let wt = w_tables.get_mut(j);
            if half >= 4096 {
                let (lo, hi) = wt[..2 * half].split_at_mut(half);
                lo.par_chunks_mut(4096)
                    .zip(hi.par_chunks(4096))
                    .for_each(|(l, h)| {
                        let mut i = 0;
                        while i + 4 <= l.len() {
                            let e0 = E256x4::from_slice(&l[i..]);
                            let e1 = E256x4::from_slice(&h[i..]);
                            e0.mul_acc(e0.add(e1), chal0_4).write_slice(&mut l[i..]);
                            i += 4;
                        }
                    });
            } else {
                for i in 0..half {
                    wt[i] = wt[i] + (wt[i] + wt[i + half]) * chal0;
                }
            }
        }
        w_tables.truncate_all(half);
        f_tables = (0..m)
            .map(|j| {
                let f = &inputs[j].witness;
                let (f_lo, f_hi) = f.split_at(half);
                let mut out: Vec<E256> =
                    unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(half) };
                for i in 0..half {
                    out[i] = E256::from(f_lo[i]) + chal0 * (f_lo[i] + f_hi[i]);
                }
                out
            })
            .collect();
        half /= 2;
        pending_chal = None;
        next_round = 1;
    }

    // Remaining rounds `next_round..params.mu`: fused 1-pass fold+sumcheck while `q >= 4096`!
    for _ in next_round..params.mu {
        if let Some(chal_prev) = pending_chal {
            if half >= 8192 {
                let q = half / 2;
                let cp4 = E256x4::splat(chal_prev);
                let (mut eval_0, mut eval_2) = (E256::ZERO, E256::ZERO);
                for j in 0..m {
                    let aj = alpha_pows[j];
                    let (w_all, f_all): (&mut [E256], &mut [E256]) = if in_place_f {
                        w_tables.get_mut(j).split_at_mut(base_f)
                    } else {
                        (w_tables.get_mut(j), &mut f_tables[j])
                    };
                    let (w_first, w_second) = w_all[..2 * half].split_at_mut(half);
                    let (w0, w1) = w_first.split_at_mut(q);
                    let (w2, w3) = w_second.split_at(q);

                    let (f_first, f_second) = f_all[..2 * half].split_at_mut(half);
                    let (f0, f1) = f_first.split_at_mut(q);
                    let (f2, f3) = f_second.split_at(q);

                    let (s0, s2) = w0
                        .par_chunks_mut(4096)
                        .zip(w1.par_chunks_mut(4096))
                        .zip(w2.par_chunks(4096).zip(w3.par_chunks(4096)))
                        .zip(
                            f0.par_chunks_mut(4096)
                                .zip(f1.par_chunks_mut(4096))
                                .zip(f2.par_chunks(4096).zip(f3.par_chunks(4096))),
                        )
                        .map(|(((w0c, w1c), (w2c, w3c)), ((f0c, f1c), (f2c, f3c)))| {
                            let mut a0 = E256x4::ZERO;
                            let mut a2 = E256x4::ZERO;
                            let mut i = 0;
                            while i + 4 <= w0c.len() {
                                let e0_a = E256x4::from_slice(&w0c[i..]);
                                let e0_b = E256x4::from_slice(&w2c[i..]);
                                let wl = e0_a.mul_acc(e0_a.add(e0_b), cp4);
                                wl.write_slice(&mut w0c[i..]);

                                let e1_a = E256x4::from_slice(&w1c[i..]);
                                let e1_b = E256x4::from_slice(&w3c[i..]);
                                let wh = e1_a.mul_acc(e1_a.add(e1_b), cp4);
                                wh.write_slice(&mut w1c[i..]);

                                let g0_a = E256x4::from_slice(&f0c[i..]);
                                let g0_b = E256x4::from_slice(&f2c[i..]);
                                let fl = g0_a.mul_acc(g0_a.add(g0_b), cp4);
                                fl.write_slice(&mut f0c[i..]);

                                let g1_a = E256x4::from_slice(&f1c[i..]);
                                let g1_b = E256x4::from_slice(&f3c[i..]);
                                let fh = g1_a.mul_acc(g1_a.add(g1_b), cp4);
                                fh.write_slice(&mut f1c[i..]);

                                let w2v = wl.add(wl.add(wh).times_x());
                                let f2v = fl.add(fl.add(fh).times_x());
                                a0 = a0.mul_acc(wl, fl);
                                a2 = a2.mul_acc(w2v, f2v);
                                i += 4;
                            }
                            (a0.hsum(), a2.hsum())
                        })
                        .reduce(|| (E256::ZERO, E256::ZERO), |x, y| (x.0 + y.0, x.1 + y.1));
                    eval_0 += aj * s0;
                    eval_2 += aj * s2;
                }
                let msg = SumcheckRoundMsg { eval_0, eval_2 };
                tr.absorb_e256(msg.eval_0);
                tr.absorb_e256(msg.eval_2);
                sumcheck_rounds.push(msg);
                let chal = tr.challenge_e256();
                r_acc.push(chal);
                pending_chal = Some(chal);
                half = q;
                continue;
            } else {
                // Flush `pending_chal` once tables fit in L2 (`half < 8192`)!
                let cp4 = E256x4::splat(chal_prev);
                for j in 0..m {
                    let (w_all, f_all): (&mut [E256], &mut [E256]) = if in_place_f {
                        w_tables.get_mut(j).split_at_mut(base_f)
                    } else {
                        (w_tables.get_mut(j), &mut f_tables[j])
                    };
                    if half >= 4096 {
                        let (lo, hi) = w_all[..2 * half].split_at_mut(half);
                        lo.par_chunks_mut(4096)
                            .zip(hi.par_chunks(4096))
                            .for_each(|(l, h)| {
                                let mut i = 0;
                                while i + 4 <= l.len() {
                                    let e0 = E256x4::from_slice(&l[i..]);
                                    let e1 = E256x4::from_slice(&h[i..]);
                                    e0.mul_acc(e0.add(e1), cp4).write_slice(&mut l[i..]);
                                    i += 4;
                                }
                            });
                        let (flo, fhi) = f_all[..2 * half].split_at_mut(half);
                        flo.par_chunks_mut(4096)
                            .zip(fhi.par_chunks(4096))
                            .for_each(|(l, h)| {
                                let mut i = 0;
                                while i + 4 <= l.len() {
                                    let f0 = E256x4::from_slice(&l[i..]);
                                    let f1 = E256x4::from_slice(&h[i..]);
                                    f0.mul_acc(f0.add(f1), cp4).write_slice(&mut l[i..]);
                                    i += 4;
                                }
                            });
                    } else {
                        for i in 0..half {
                            w_all[i] = w_all[i] + (w_all[i] + w_all[i + half]) * chal_prev;
                            f_all[i] = f_all[i] + (f_all[i] + f_all[i + half]) * chal_prev;
                        }
                    }
                }
                half /= 2;
                pending_chal = None;
            }
        }

        // L1/L2-resident tail rounds (`half < 4096`)
        let (mut eval_0, mut eval_2) = (E256::ZERO, E256::ZERO);
        for j in 0..m {
            let aj = alpha_pows[j];
            let (w_all, f_all): (&[E256], &[E256]) = if in_place_f {
                w_tables.get(j).split_at(base_f)
            } else {
                (w_tables.get(j), &f_tables[j])
            };
            let (w_lo, w_hi) = w_all[..2 * half].split_at(half);
            let (f_lo, f_hi) = f_all[..2 * half].split_at(half);
            let (mut a0, mut a2) = (E256::ZERO, E256::ZERO);
            let mut i = 0;
            while i + 4 <= half {
                let e0 = E256x4::from_slice(&w_lo[i..]);
                let e1 = E256x4::from_slice(&w_hi[i..]);
                let f0 = E256x4::from_slice(&f_lo[i..]);
                let f1 = E256x4::from_slice(&f_hi[i..]);
                let e2 = e0.add(e0.add(e1).times_x());
                let f2 = f0.add(f0.add(f1).times_x());
                a0 += e0.mul(f0).hsum();
                a2 += e2.mul(f2).hsum();
                i += 4;
            }
            while i < half {
                let (e0, e1) = (w_lo[i], w_hi[i]);
                let (f0, f1) = (f_lo[i], f_hi[i]);
                a0 += e0 * f0;
                a2 += (e0 + (e0 + e1).times_x()) * (f0 + (f0 + f1).times_x());
                i += 1;
            }
            eval_0 += aj * a0;
            eval_2 += aj * a2;
        }
        let msg = SumcheckRoundMsg { eval_0, eval_2 };
        tr.absorb_e256(msg.eval_0);
        tr.absorb_e256(msg.eval_2);
        sumcheck_rounds.push(msg);

        let chal = tr.challenge_e256();
        r_acc.push(chal);
        let chal4 = E256x4::splat(chal);
        for j in 0..m {
            let (w_all, f_all): (&mut [E256], &mut [E256]) = if in_place_f {
                w_tables.get_mut(j).split_at_mut(base_f)
            } else {
                (w_tables.get_mut(j), &mut f_tables[j])
            };
            let mut i = 0;
            while i + 4 <= half {
                let e0 = E256x4::from_slice(&w_all[i..]);
                let e1 = E256x4::from_slice(&w_all[i + half..]);
                e0.mul_acc(e0.add(e1), chal4).write_slice(&mut w_all[i..]);
                let f0 = E256x4::from_slice(&f_all[i..]);
                let f1 = E256x4::from_slice(&f_all[i + half..]);
                f0.mul_acc(f0.add(f1), chal4).write_slice(&mut f_all[i..]);
                i += 4;
            }
            while i < half {
                w_all[i] = w_all[i] + (w_all[i] + w_all[i + half]) * chal;
                f_all[i] = f_all[i] + (f_all[i] + f_all[i + half]) * chal;
                i += 1;
            }
        }
        half /= 2;
    }
    if let Some(chal_last) = pending_chal {
        for j in 0..m {
            let f_all: &mut [E256] = if in_place_f {
                &mut w_tables.get_mut(j)[base_f..]
            } else {
                &mut f_tables[j]
            };
            for i in 0..half {
                f_all[i] = f_all[i] + (f_all[i] + f_all[i + half]) * chal_last;
            }
        }
    }

    let folded_evals: Vec<E256> = (0..m)
        .map(|j| if in_place_f { w_tables.get(j)[base_f] } else { f_tables[j][0] })
        .collect();
    let dt_sc = t_sc.elapsed();
    let t_drop = std::time::Instant::now();
    // Reclaim `w_tables` + `f_tables` (`5.03 GiB`) asynchronously while computing `acc_witness` + `acc_leaf_digests`!
    let drop_handle = if n_elem >= (1 << 20) {
        Some(std::thread::spawn(move || {
            drop(w_tables);
            drop(f_tables);
        }))
    } else {
        drop(w_tables);
        drop(f_tables);
        None
    };
    let dt_drop = t_drop.elapsed();
    for &u in &folded_evals {
        tr.absorb_e256(u);
    }

    // Linear witness & codeword folding (**ZERO NTTs!**) via 4-way AVX-512 `E256x4::mul_k4`!
    let t_accw = std::time::Instant::now();
    let beta = tr.challenge_e256();
    let beta_pows = powers_e256(beta, m);
    let beta4: Vec<E256x4> = beta_pows.iter().map(|&b| E256x4::splat(b)).collect();

    let v_acc = folded_evals
        .iter()
        .zip(&beta_pows)
        .fold(E256::ZERO, |acc, (&u, &b)| acc + b * u);

    let mut acc_witness: Vec<E256> =
        unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(n_elem) };
    acc_witness
        .par_chunks_mut(4096)
        .enumerate()
        .for_each(|(cid, dst)| {
            let base = cid * 4096;
            let len = dst.len();
            let mut i = 0;
            while i + 4 <= len {
                let idx = base + i;
                let mut acc = E256x4::ZERO;
                for j in 0..m {
                    let wj = &inputs[j].witness;
                    acc = acc.add(beta4[j].mul_k4([
                        wj[idx],
                        wj[idx + 1],
                        wj[idx + 2],
                        wj[idx + 3],
                    ]));
                }
                acc.write_slice(&mut dst[i..]);
                i += 4;
            }
            while i < len {
                let idx = base + i;
                let mut acc = E256::ZERO;
                for j in 0..m {
                    acc += beta_pows[j] * inputs[j].witness[idx];
                }
                dst[i] = acc;
                i += 1;
            }
        });

    let dt_accw = t_accw.elapsed();
    let t_leaf = std::time::Instant::now();
    // Streaming L1-resident codeword fold + 8-way AVX-512 Keccak-384 leaf hashing!
    // For large buffers (`>= 16 MiB`, ALL real benchmarks), NEVER materialize `2.15–2.69 GiB`
    // `acc_leaf_bytes` in DRAM — hash 8 columns at a time in a `16 KiB` L1d buffer and fold only
    // the `~91–238` queried columns on demand (`0.05 ms`, `-2.15–2.69 GiB` Peak RAM, `-150–300 ms`)!
    let stream_acc_leaves = block_len * acc_stride >= 16 * 1024 * 1024;
    let mut acc_leaf_bytes: Vec<u8> = if stream_acc_leaves {
        Vec::new()
    } else {
        unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(block_len * acc_stride) }
    };
    let mut acc_leaf_digests: Vec<Digest384> =
        unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(block_len) };
    let full_batches = block_len / 8;
    let cw_refs: Vec<&[K]> = inputs.iter().map(|inp| inp.codeword_cols.as_slice()).collect();
    if stream_acc_leaves {
        if full_batches > 0 {
            let total_perms: u64 = acc_leaf_digests[..full_batches * 8]
                .par_chunks_mut(8)
                .enumerate()
                .map_init(
                    || vec![0u8; 8 * acc_stride],
                    |byte_grp, (bid, dig_grp)| {
                        let col_base = bid * 8;
                        for k in 0..8 {
                            let col = col_base + k;
                            let base = col * leaf_elems;
                            let dst_b = &mut byte_grp[k * acc_stride..(k + 1) * acc_stride];
                            let mut lane = 0;
                            while lane + 4 <= leaf_elems {
                                let off = base + lane;
                                let mut acc = E256x4::ZERO;
                                for j in 0..m {
                                    let cwj = cw_refs[j];
                                    acc = acc.add(beta4[j].mul_k4([
                                        cwj[off],
                                        cwj[off + 1],
                                        cwj[off + 2],
                                        cwj[off + 3],
                                    ]));
                                }
                                let vals = acc.to_array();
                                for r in 0..4 {
                                    dst_b[(lane + r) * 32..(lane + r + 1) * 32]
                                        .copy_from_slice(&vals[r].to_le_bytes());
                                }
                                lane += 4;
                            }
                            while lane < leaf_elems {
                                let off = base + lane;
                                let mut acc = E256::ZERO;
                                for j in 0..m {
                                    acc += beta_pows[j] * cw_refs[j][off];
                                }
                                dst_b[lane * 32..(lane + 1) * 32]
                                    .copy_from_slice(&acc.to_le_bytes());
                                lane += 1;
                            }
                        }
                        let refs: [&[u8]; 8] = core::array::from_fn(|k| {
                            &byte_grp[k * acc_stride..(k + 1) * acc_stride]
                        });
                        let (digs, perms) = hash_leaf_384_x8_raw(&refs);
                        dig_grp.copy_from_slice(&digs);
                        perms
                    },
                )
                .sum();
            add_keccak_count(total_perms);
        }
        let mut tail_perms = 0u64;
        for col in (full_batches * 8)..block_len {
            let dst_b = fold_acc_leaf_bytes(inputs, &beta_pows, leaf_elems, col);
            let (d, p) = hash_leaf_384_raw(&dst_b);
            acc_leaf_digests[col] = d;
            tail_perms += p;
        }
        add_keccak_count(tail_perms);
    } else {
        if full_batches > 0 {
            let total_perms: u64 = acc_leaf_bytes[..full_batches * 8 * acc_stride]
                .par_chunks_mut(8 * acc_stride)
                .zip(acc_leaf_digests[..full_batches * 8].par_chunks_mut(8))
                .enumerate()
                .map(|(bid, (byte_grp, dig_grp))| {
                    let col_base = bid * 8;
                    for k in 0..8 {
                        let col = col_base + k;
                        let base = col * leaf_elems;
                        let dst_b = &mut byte_grp[k * acc_stride..(k + 1) * acc_stride];
                        let mut lane = 0;
                        while lane + 4 <= leaf_elems {
                            let off = base + lane;
                            let mut acc = E256x4::ZERO;
                            for j in 0..m {
                                let cwj = cw_refs[j];
                                acc = acc.add(beta4[j].mul_k4([
                                    cwj[off],
                                    cwj[off + 1],
                                    cwj[off + 2],
                                    cwj[off + 3],
                                ]));
                            }
                            let vals = acc.to_array();
                            for r in 0..4 {
                                dst_b[(lane + r) * 32..(lane + r + 1) * 32]
                                    .copy_from_slice(&vals[r].to_le_bytes());
                            }
                            lane += 4;
                        }
                        while lane < leaf_elems {
                            let off = base + lane;
                            let mut acc = E256::ZERO;
                            for j in 0..m {
                                acc += beta_pows[j] * cw_refs[j][off];
                            }
                            dst_b[lane * 32..(lane + 1) * 32]
                                .copy_from_slice(&acc.to_le_bytes());
                            lane += 1;
                        }
                    }
                    let refs: [&[u8]; 8] = core::array::from_fn(|k| {
                        &byte_grp[k * acc_stride..(k + 1) * acc_stride]
                    });
                    let (digs, perms) = hash_leaf_384_x8_raw(&refs);
                    dig_grp.copy_from_slice(&digs);
                    perms
                })
                .sum();
            add_keccak_count(total_perms);
        }
        let mut tail_perms = 0u64;
        for col in (full_batches * 8)..block_len {
            let base = col * leaf_elems;
            let dst_b = &mut acc_leaf_bytes[col * acc_stride..(col + 1) * acc_stride];
            for lane in 0..leaf_elems {
                let mut acc = E256::ZERO;
                for j in 0..m {
                    acc += beta_pows[j] * cw_refs[j][base + lane];
                }
                dst_b[lane * 32..(lane + 1) * 32].copy_from_slice(&acc.to_le_bytes());
            }
            let (d, p) = hash_leaf_384_raw(dst_b);
            acc_leaf_digests[col] = d;
            tail_perms += p;
        }
        add_keccak_count(tail_perms);
    }

    let dt_leaf = t_leaf.elapsed();
    let t_tree = std::time::Instant::now();
    let acc_tree = MerkleTree::build_from_leaf_digests(&acc_leaf_digests);
    if let Some(h) = drop_handle {
        let _ = h.join();
    }
    let dt_tree = t_tree.elapsed();
    if std::env::var_os("KWARP_PROF").is_some() {
        eprintln!(
            "    [PROF WARP] sc={:.1}ms drop={:.1}ms acc_w={:.1}ms leaf={:.1}ms tree={:.1}ms",
            dt_sc.as_secs_f64() * 1e3,
            dt_drop.as_secs_f64() * 1e3,
            dt_accw.as_secs_f64() * 1e3,
            dt_leaf.as_secs_f64() * 1e3,
            dt_tree.as_secs_f64() * 1e3,
        );
    }
    let acc_claim = AccumulatedClaim {
        root: acc_tree.root(),
        point: r_acc,
        value: v_acc,
    };

    tr.absorb_digest(&acc_claim.root);
    tr.absorb_e256(acc_claim.value);
    let query_grind_nonce = tr.grind(params.query_grind_bits);
    let query_indices = tr.challenge_indices_mod(block_len, params.num_queries);

    let input_openings: Vec<PrunedOpening> = inputs
        .par_iter()
        .map(|inp| {
            inp.tree
                .open_pruned(inp.leaf_bytes_slice(), params.input_leaf_bytes(), &query_indices)
        })
        .collect();
    let acc_opening = if stream_acc_leaves {
        acc_tree.open_pruned_with_leaf_fn(&query_indices, |col| {
            fold_acc_leaf_bytes(inputs, &beta_pows, leaf_elems, col)
        })
    } else {
        acc_tree.open_pruned(&acc_leaf_bytes, acc_stride, &query_indices)
    };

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
        codeword_cols: Vec::new(),
        leaf_bytes: acc_leaf_bytes,
        beta_pows,
        leaf_elems,
        tree: acc_tree,
    };
    (proof, acc_bundle)
}

/// Deterministically derive `acc_opening` leaves from `input_openings` + `beta_pows`:
/// `acc_leaf[col][lane] = sum_{j=0}^{M-1} beta_pows[j] * input_leaf[j][col][lane]`.
/// Eliminates redundant `acc_opening.leaves` from wire serialization (`-88 to -722 KiB`!).
fn derive_acc_opening_from_inputs(
    input_openings: &[PrunedOpening],
    beta_pows: &[E256],
    leaf_elems: usize,
    siblings: &[Digest384],
) -> Result<PrunedOpening, &'static str> {
    let m = input_openings.len();
    if m == 0 || m != beta_pows.len() {
        return Err("WARP derived acc shape mismatch");
    }
    let num_unique = input_openings[0].leaves.len();
    let expected_in_bytes = leaf_elems * 8;
    for inp in input_openings {
        if inp.leaves.len() != num_unique {
            return Err("WARP input opening leaf count mismatch");
        }
    }
    let mut leaves = Vec::with_capacity(num_unique);
    for q_idx in 0..num_unique {
        let col_id = input_openings[0].leaves[q_idx].0;
        for j in 0..m {
            let (in_col_id, in_bytes) = &input_openings[j].leaves[q_idx];
            if *in_col_id != col_id || in_bytes.len() != expected_in_bytes {
                return Err("WARP opened column index/length mismatch");
            }
        }
        let mut acc_bytes = vec![0u8; leaf_elems * 32];
        for lane in 0..leaf_elems {
            let mut acc = E256::ZERO;
            for j in 0..m {
                let in_bytes = &input_openings[j].leaves[q_idx].1;
                let k_val =
                    K::from_le_bytes(in_bytes[lane * 8..(lane + 1) * 8].try_into().unwrap());
                acc += beta_pows[j] * k_val;
            }
            acc_bytes[lane * 32..(lane + 1) * 32].copy_from_slice(&acc.to_le_bytes());
        }
        leaves.push((col_id, acc_bytes));
    }
    Ok(PrunedOpening {
        leaves,
        siblings: siblings.to_vec(),
    })
}

/// Standalone verifier for Batched-GKR WARP M-to-1 accumulation (supports Merkle-Only "WARP-then-Wrap"!).
pub fn warp_accumulate_verify_batched_ex(
    params: &WarpParams,
    input_roots: &[Digest384],
    spec: &BatchedWeightSpec,
    proof: &WarpProof,
    tr: &mut Transcript,
    mut collect_merkle: Option<&mut Vec<PrunedMerklePublic>>,
) -> Result<AccumulatedClaim, &'static str> {
    let m = params.m_instances;
    if input_roots.len() != m
        || spec.m_batches != m
        || proof.folded_evals.len() != m
        || proof.input_openings.len() != m
        || proof.sumcheck_rounds.len() != params.mu
    {
        return Err("WARP batched shape mismatch");
    }

    let leaf_elems = params.leaf_elems();
    let block_len = params.block_len();

    tr.absorb_u64(m as u64);
    tr.absorb_u64(params.mu as u64);
    for root in input_roots {
        tr.absorb_digest(root);
    }
    tr.absorb_e256(spec.target);

    let mut running_claim = spec.target;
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

    let w_evals = spec.eval_all_at(&r_acc);
    let expected_terminal = w_evals
        .iter()
        .zip(&proof.folded_evals)
        .fold(E256::ZERO, |acc, (&wm, &u)| acc + wm * u);
    if expected_terminal != running_claim {
        return Err("WARP batched sumcheck terminal mismatch");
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
    let query_indices = tr.challenge_indices_mod(block_len, params.num_queries);

    let derived_acc_storage: Option<PrunedOpening> = if proof.acc_opening.leaves.is_empty() {
        Some(derive_acc_opening_from_inputs(
            &proof.input_openings,
            &beta_pows,
            leaf_elems,
            &proof.acc_opening.siblings,
        )?)
    } else {
        None
    };
    let acc_opening_ref: &PrunedOpening = derived_acc_storage.as_ref().unwrap_or(&proof.acc_opening);

    if let Some(out_trees) = collect_merkle.as_deref_mut() {
        for (root, opening) in input_roots.iter().zip(&proof.input_openings) {
            let Some(pub_tree) = MerkleTree::collect_pruned_public_padded(
                root,
                block_len,
                &query_indices,
                params.input_leaf_bytes(),
                opening,
            ) else {
                return Err("WARP invalid input leaf opening");
            };
            out_trees.push(pub_tree);
        }
        let Some(acc_pub_tree) = MerkleTree::collect_pruned_public_padded(
            &proof.acc_claim.root,
            block_len,
            &query_indices,
            params.acc_leaf_bytes(),
            acc_opening_ref,
        ) else {
            return Err("WARP invalid accumulated leaf opening");
        };
        out_trees.push(acc_pub_tree);
    } else {
        for (root, opening) in input_roots.iter().zip(&proof.input_openings) {
            if !MerkleTree::verify_pruned_padded(
                root,
                block_len,
                &query_indices,
                params.input_leaf_bytes(),
                opening,
            ) {
                return Err("WARP invalid input Merkle opening");
            }
        }
        if !MerkleTree::verify_pruned_padded(
            &proof.acc_claim.root,
            block_len,
            &query_indices,
            params.acc_leaf_bytes(),
            acc_opening_ref,
        ) {
            return Err("WARP invalid accumulated Merkle opening");
        }
    }

    if derived_acc_storage.is_none() {
        let num_unique = proof.acc_opening.leaves.len();
        for q_idx in 0..num_unique {
            let (acc_col_id, acc_bytes) = &proof.acc_opening.leaves[q_idx];
            for lane in 0..leaf_elems {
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
    }

    Ok(AccumulatedClaim {
        root: proof.acc_claim.root,
        point: r_acc,
        value: proof.acc_claim.value,
    })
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
    warp_accumulate_verify_weighted_ex(params, input_roots, specs, proof, tr, None)
}

/// Extended verifier supporting Merkle-Only "WARP-then-Wrap": when `collect_merkle` is `Some`,
/// validates all opened leaf indices/lengths, hashes opened leaves with `hash_leaf_384`, checks
/// linear codeword consistency, and appends the `M + 1` `PrunedMerklePublic` specs for `merkle_wrap`!
pub fn warp_accumulate_verify_weighted_ex(
    params: &WarpParams,
    input_roots: &[Digest384],
    specs: &[BatchWeightSpec],
    proof: &WarpProof,
    tr: &mut Transcript,
    mut collect_merkle: Option<&mut Vec<PrunedMerklePublic>>,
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

    let leaf_elems = params.leaf_elems();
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
    let query_indices = tr.challenge_indices_mod(block_len, params.num_queries);

    let derived_acc_storage: Option<PrunedOpening> = if proof.acc_opening.leaves.is_empty() {
        Some(derive_acc_opening_from_inputs(
            &proof.input_openings,
            &beta_pows,
            leaf_elems,
            &proof.acc_opening.siblings,
        )?)
    } else {
        None
    };
    let acc_opening_ref: &PrunedOpening = derived_acc_storage.as_ref().unwrap_or(&proof.acc_opening);

    if let Some(out_trees) = collect_merkle.as_deref_mut() {
        for (root, opening) in input_roots.iter().zip(&proof.input_openings) {
            let Some(pub_tree) = MerkleTree::collect_pruned_public_padded(
                root,
                block_len,
                &query_indices,
                params.input_leaf_bytes(),
                opening,
            ) else {
                return Err("WARP invalid input leaf opening");
            };
            out_trees.push(pub_tree);
        }
        let Some(acc_pub_tree) = MerkleTree::collect_pruned_public_padded(
            &proof.acc_claim.root,
            block_len,
            &query_indices,
            params.acc_leaf_bytes(),
            acc_opening_ref,
        ) else {
            return Err("WARP invalid accumulated leaf opening");
        };
        out_trees.push(acc_pub_tree);
    } else {
        for (root, opening) in input_roots.iter().zip(&proof.input_openings) {
            if !MerkleTree::verify_pruned_padded(
                root,
                block_len,
                &query_indices,
                params.input_leaf_bytes(),
                opening,
            ) {
                return Err("WARP invalid input Merkle opening");
            }
        }
        if !MerkleTree::verify_pruned_padded(
            &proof.acc_claim.root,
            block_len,
            &query_indices,
            params.acc_leaf_bytes(),
            acc_opening_ref,
        ) {
            return Err("WARP invalid accumulated Merkle opening");
        }
    }

    if derived_acc_storage.is_none() {
        let num_unique = proof.acc_opening.leaves.len();
        for q_idx in 0..num_unique {
            let (acc_col_id, acc_bytes) = &proof.acc_opening.leaves[q_idx];
            for lane in 0..leaf_elems {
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
    }

    Ok(AccumulatedClaim {
        root: proof.acc_claim.root,
        point: r_acc,
        value: proof.acc_claim.value,
    })
}

/// Multi-threaded AVX-512 `E256x4` tensor-split equality table (`25×` faster at `b = 21`!).
pub fn eq_table_e256(point: &[E256]) -> Vec<E256> {
    let n = point.len();
    if n <= 12 {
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
        return table;
    }
    const LO_BITS: usize = 12; // 4,096 elements = 128 KiB (L2-hot!)
    let lo_len = 1usize << LO_BITS;
    let hi_bits = n - LO_BITS;
    let left = eq_table_e256(&point[..hi_bits]);
    let right = eq_table_e256(&point[hi_bits..]);
    let mut out: Vec<E256> = unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(1usize << n) };
    out.par_chunks_mut(lo_len)
        .enumerate()
        .for_each(|(hi, chunk)| {
            let s4 = E256x4::splat(left[hi]);
            let mut i = 0;
            while i + 4 <= lo_len {
                E256x4::from_slice(&right[i..])
                    .mul(s4)
                    .write_slice(&mut chunk[i..]);
                i += 4;
            }
        });
    out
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
    drop(eq_tables);
    drop(f_tables);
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
        beta_pows,
        leaf_elems: lanes,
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
        let params = WarpParams::rs(8, 12, 6, 2, 40, 8);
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

    /// Export concrete deterministic cross-check test vectors matching
    /// `formal/warp-lean/WarpLean/VerifiedVerifier.lean` (`verifyWarpStep`) to
    /// `test_vectors/warp_step_crosscheck.json` (both `GF2` kernel-exact vector AND
    /// real Rust `M=4, K=GF(2^64)/E256` WARP step vector with valid + 4 tampered cases!).
    #[test]
    fn export_lean4_warp_step_crosscheck_json() {
        use std::fmt::Write as _;
        use std::fs;
        use std::path::Path;

        // 1. Run a real deterministic Rust `M = 4, mu = 3, k0 = 1, rate = 1/4` WARP step
        //    (`block_len = 16`, `lanes = 2`, `num_queries = 4`, `grind_bits = 4`)
        let params = WarpParams::rs(4, 3, 1, 2, 4, 4);
        let ntt = AdditiveNtt::new(6);
        let mut s = 0x2026_1127_0000_0042u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let inputs: Vec<CommittedInput> = (0..4)
            .map(|_| {
                let w: Vec<K> = (0..8).map(|_| K(next())).collect();
                let pt: Vec<E256> = (0..3)
                    .map(|_| E256::new(E128::new(next(), next()), E128::new(next(), next())))
                    .collect();
                commit_input(&params, &ntt, w, pt)
            })
            .collect();
        let claims: Vec<InputClaim> = inputs.iter().map(|i| i.claim.clone()).collect();
        let (proof, acc) = warp_accumulate_prove(&params, &inputs);
        assert_eq!(warp_accumulate_verify(&params, &claims, &proof), Ok(()));
        assert_eq!(decider_verify(&params, &ntt, &acc), Ok(()));

        // Recompute exact verifier challenges (alpha, beta, r_acc, queries, round polynomial coeffs)
        let mut tr = Transcript::new(b"keccak-warp-v1/accumulate/v1");
        tr.absorb_u64(4);
        tr.absorb_u64(3);
        for c in &claims {
            tr.absorb_digest(&c.root);
            for &coord in &c.point {
                tr.absorb_e256(coord);
            }
            tr.absorb_e256(c.value);
        }
        let alpha = tr.challenge_e256();
        let alpha_pows = powers_e256(alpha, 4);
        let init_claim = claims
            .iter()
            .zip(&alpha_pows)
            .fold(E256::ZERO, |a, (c, &ap)| a + ap * c.value);
        let pt2 = E256::from(K::X);
        let denom_inv = (pt2.square() + pt2).inv();
        let mut running = init_claim;
        let mut round_polys: Vec<[E256; 3]> = Vec::new();
        let mut sc_chals: Vec<E256> = Vec::new();
        for msg in &proof.sumcheck_rounds {
            let g0 = msg.eval_0;
            let g1 = running + g0;
            let g2 = msg.eval_2;
            let c2 = (g2 + g0 + (g0 + g1) * pt2) * denom_inv;
            let c1 = g0 + g1 + c2;
            round_polys.push([g0, c1, c2]);
            tr.absorb_e256(g0);
            tr.absorb_e256(g2);
            let chal = tr.challenge_e256();
            sc_chals.push(chal);
            running = g0 + c1 * chal + c2 * chal.square();
        }
        let term_eval = running;
        for &u in &proof.folded_evals {
            tr.absorb_e256(u);
        }
        let beta = tr.challenge_e256();
        let beta_pows = powers_e256(beta, 4);
        tr.absorb_digest(&proof.acc_claim.root);
        tr.absorb_e256(proof.acc_claim.value);
        assert!(tr.verify_grind(params.query_grind_bits, proof.query_grind_nonce));
        let queries = tr.challenge_indices(params.block_len(), params.num_queries);

        // Verify negative verdicts in Rust before exporting!
        let mut bad_spot = proof.clone();
        bad_spot.acc_opening.leaves[0].1[0] ^= 1;
        assert!(warp_accumulate_verify(&params, &claims, &bad_spot).is_err());

        let mut bad_sc = proof.clone();
        bad_sc.sumcheck_rounds[0].eval_0 += E256::ONE;
        assert!(warp_accumulate_verify(&params, &claims, &bad_sc).is_err());

        let mut bad_claim = proof.clone();
        bad_claim.acc_claim.value += E256::ONE;
        assert!(warp_accumulate_verify(&params, &claims, &bad_claim).is_err());

        let mut bad_pow = proof.clone();
        bad_pow.query_grind_nonce ^= 1;
        assert!(warp_accumulate_verify(&params, &claims, &bad_pow).is_err());

        let fmt_e256 = |e: E256| -> String {
            let l = e.to_limbs();
            format!(
                "[\"0x{:016x}\", \"0x{:016x}\", \"0x{:016x}\", \"0x{:016x}\"]",
                l[0], l[1], l[2], l[3]
            )
        };

        let mut json = String::new();
        writeln!(json, "{{").unwrap();
        writeln!(
            json,
            "  \"schema\": \"keccak-warp-v1/lean4-crosscheck/v1\","
        )
        .unwrap();
        writeln!(
            json,
            "  \"lean_target\": \"formal/warp-lean/WarpLean/VerifiedVerifier.lean::WarpLean.verifyWarpStep\","
        )
        .unwrap();
        // Section A: exact GF(2) vector directly isomorphic to `SmokeTests` (`M=2, n=8, d=4, e=1, k=3, t=3, mu=2`)
        writeln!(json, "  \"gf2_lean_direct\": {{").unwrap();
        writeln!(
            json,
            "    \"params\": {{\"blockLen\": 8, \"minDist\": 4, \"deciderErr\": 1, \"spotThresh\": 3, \"numChildren\": 2, \"numQueries\": 3, \"sumcheckRounds\": 2, \"sumcheckDeg\": 2, \"grindBits\": 2}},"
        )
        .unwrap();
        writeln!(
            json,
            "    \"childWords\": [[1, 0, 1, 0, 1, 0, 1, 0], [1, 1, 1, 1, 0, 0, 0, 0]],"
        )
        .unwrap();
        writeln!(json, "    \"foldChallenges\": [1, 1],").unwrap();
        writeln!(json, "    \"accWord\": [0, 1, 0, 1, 1, 0, 1, 0],").unwrap();
        writeln!(json, "    \"childEvals\": [1, 0],").unwrap();
        writeln!(json, "    \"accEval\": 1,").unwrap();
        writeln!(json, "    \"queries\": [0, 3, 6],").unwrap();
        writeln!(json, "    \"sumcheckInitClaim\": 0,").unwrap();
        writeln!(json, "    \"sumcheckPolys\": [[1, 1, 1], [1, 0, 1]],").unwrap();
        writeln!(json, "    \"sumcheckChallenges\": [1, 0],").unwrap();
        writeln!(json, "    \"sumcheckTerminalEval\": 1,").unwrap();
        writeln!(json, "    \"powHashValue\": 3,").unwrap();
        writeln!(json, "    \"powHashBound\": 16,").unwrap();
        writeln!(json, "    \"cases\": [").unwrap();
        writeln!(json, "      {{\"name\": \"valid\", \"expectedAccept\": true}},").unwrap();
        writeln!(
            json,
            "      {{\"name\": \"tampered_spot\", \"mutation\": \"flip accWord[3]\", \"expectedAccept\": false}},"
        )
        .unwrap();
        writeln!(
            json,
            "      {{\"name\": \"tampered_sumcheck\", \"mutation\": \"set sumcheckPolys[0][0] = 0\", \"expectedAccept\": false}},"
        )
        .unwrap();
        writeln!(
            json,
            "      {{\"name\": \"tampered_claim\", \"mutation\": \"set accEval = 0\", \"expectedAccept\": false}},"
        )
        .unwrap();
        writeln!(
            json,
            "      {{\"name\": \"tampered_pow\", \"mutation\": \"set powHashValue = 5\", \"expectedAccept\": false}}"
        )
        .unwrap();
        writeln!(json, "    ]").unwrap();
        writeln!(json, "  }},").unwrap();

        // Section B: real Rust `M = 4, K = GF(2^64), E256 = GF(2^256)` WARP step transcript!
        writeln!(json, "  \"rust_e256_warp_step\": {{").unwrap();
        writeln!(
            json,
            "    \"field\": \"K = GF(2)[x]/(x^64+x^4+x^3+x+1), E128 = K[y]/(y^2+x*y+1), E256 = E128[z]/(z^2+x*z+y)\","
        )
        .unwrap();
        writeln!(
            json,
            "    \"params\": {{\"blockLen\": {}, \"minDist\": 13, \"deciderErr\": 4, \"spotThresh\": 9, \"numChildren\": {}, \"numQueries\": {}, \"sumcheckRounds\": {}, \"sumcheckDeg\": 2, \"grindBits\": {}, \"lanes\": {}}},",
            params.block_len(),
            params.m_instances,
            params.num_queries,
            params.mu,
            params.query_grind_bits,
            params.lanes()
        )
        .unwrap();
        writeln!(json, "    \"alpha\": {},", fmt_e256(alpha)).unwrap();
        writeln!(json, "    \"beta\": {},", fmt_e256(beta)).unwrap();
        write!(json, "    \"foldChallenges\": [").unwrap();
        for (i, &b) in beta_pows.iter().enumerate() {
            write!(json, "{}{}", if i > 0 { ", " } else { "" }, fmt_e256(b)).unwrap();
        }
        writeln!(json, "],").unwrap();
        writeln!(json, "    \"queries\": {:?},", queries).unwrap();
        writeln!(json, "    \"powGrindNonce\": {},", proof.query_grind_nonce).unwrap();
        writeln!(json, "    \"sumcheckInitClaim\": {},", fmt_e256(init_claim)).unwrap();
        write!(json, "    \"sumcheckPolys\": [").unwrap();
        for (i, p) in round_polys.iter().enumerate() {
            write!(
                json,
                "{}[{}, {}, {}]",
                if i > 0 { ", " } else { "" },
                fmt_e256(p[0]),
                fmt_e256(p[1]),
                fmt_e256(p[2])
            )
            .unwrap();
        }
        writeln!(json, "],").unwrap();
        write!(json, "    \"sumcheckChallenges\": [").unwrap();
        for (i, &c) in sc_chals.iter().enumerate() {
            write!(json, "{}{}", if i > 0 { ", " } else { "" }, fmt_e256(c)).unwrap();
        }
        writeln!(json, "],").unwrap();
        writeln!(json, "    \"sumcheckTerminalEval\": {},", fmt_e256(term_eval)).unwrap();
        write!(json, "    \"childEvals\": [").unwrap();
        for (i, &u) in proof.folded_evals.iter().enumerate() {
            write!(json, "{}{}", if i > 0 { ", " } else { "" }, fmt_e256(u)).unwrap();
        }
        writeln!(json, "],").unwrap();
        writeln!(json, "    \"accEval\": {},", fmt_e256(proof.acc_claim.value)).unwrap();
        // Opened lane-0 values at queried indices for every child + acc codeword
        writeln!(json, "    \"openedLane0\": {{").unwrap();
        write!(json, "      \"childWordsAtQueries\": [").unwrap();
        for j in 0..4 {
            write!(json, "{}[", if j > 0 { ", " } else { "" }).unwrap();
            for (qi, &q) in queries.iter().enumerate() {
                let v = inputs[j].codeword_cols[q * params.lanes()];
                write!(json, "{}\"0x{:016x}\"", if qi > 0 { ", " } else { "" }, v.0).unwrap();
            }
            write!(json, "]").unwrap();
        }
        writeln!(json, "],").unwrap();
        write!(json, "      \"accWordAtQueries\": [").unwrap();
        for (qi, &q) in queries.iter().enumerate() {
            let v = acc.codeword_cols[q * params.lanes()];
            write!(json, "{}{}", if qi > 0 { ", " } else { "" }, fmt_e256(v)).unwrap();
        }
        writeln!(json, "]").unwrap();
        writeln!(json, "    }},").unwrap();
        writeln!(json, "    \"verdicts\": {{").unwrap();
        writeln!(json, "      \"valid\": true,").unwrap();
        writeln!(json, "      \"tampered_spot\": false,").unwrap();
        writeln!(json, "      \"tampered_sumcheck\": false,").unwrap();
        writeln!(json, "      \"tampered_claim\": false,").unwrap();
        writeln!(json, "      \"tampered_pow\": false").unwrap();
        writeln!(json, "    }}").unwrap();
        writeln!(json, "  }}").unwrap();
        writeln!(json, "}}").unwrap();

        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("test_vectors");
        fs::create_dir_all(&dir).expect("create test_vectors dir");
        let path = dir.join("warp_step_crosscheck.json");
        fs::write(&path, &json).expect("write warp_step_crosscheck.json");
        assert!(fs::metadata(&path).unwrap().len() > 500);
    }
}
