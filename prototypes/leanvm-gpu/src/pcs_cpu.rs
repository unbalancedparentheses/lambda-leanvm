//! Exact CPU reference for EF `leanVM` PCS Commit (`AdditiveNttF64` + Ethereum Keccak-256 Merkle tree),
//! matching `repos/leanVM/crates/experimental_prover/pcs/src/{ntt, merkle.rs, whir.rs}` bit-for-bit.

use crate::field::{clmul64, reduce64};
use crate::witness_cpu::{RC, RHO, ROUNDS, STATE_LANES};

/// `K = GF(2)[x] / (x^64 + x^4 + x^3 + x + 1)` multiplication.
#[inline(always)]
pub const fn f64_mul(a: u64, b: u64) -> u64 {
    reduce64(clmul64(a, b))
}

#[inline(always)]
const fn spread64(a: u64) -> u128 {
    let mut x = a as u128;
    x = (x | x << 32) & 0x0000_0000_FFFF_FFFF_0000_0000_FFFF_FFFF;
    x = (x | x << 16) & 0x0000_FFFF_0000_FFFF_0000_FFFF_0000_FFFF;
    x = (x | x << 8) & 0x00FF_00FF_00FF_00FF_00FF_00FF_00FF_00FF;
    x = (x | x << 4) & 0x0F0F_0F0F_0F0F_0F0F_0F0F_0F0F_0F0F_0F0F;
    x = (x | x << 2) & 0x3333_3333_3333_3333_3333_3333_3333_3333;
    (x | x << 1) & 0x5555_5555_5555_5555_5555_5555_5555_5555
}

#[inline(always)]
pub const fn f64_square(a: u64) -> u64 {
    reduce64(spread64(a))
}

/// Itoh-Tsujii inversion in `K = GF(2^64)` (zero maps to zero), matching `verifier/src/field.rs`.
pub fn f64_inv(a: u64) -> u64 {
    let sq = |mut v: u64, n: u32| {
        for _ in 0..n {
            v = f64_square(v);
        }
        v
    };
    let t1 = a;
    let t2 = f64_mul(sq(t1, 1), t1);
    let t3 = f64_mul(sq(t2, 1), t1);
    let t6 = f64_mul(sq(t3, 3), t3);
    let t12 = f64_mul(sq(t6, 6), t6);
    let t24 = f64_mul(sq(t12, 12), t12);
    let t48 = f64_mul(sq(t24, 24), t24);
    let t60 = f64_mul(sq(t48, 12), t12);
    let t63 = f64_mul(sq(t60, 3), t3);
    sq(t63, 1)
}

fn generate_evals_from_subspace(basis: &[u64]) -> Vec<u64> {
    let l = basis.len();
    let mut evals = Vec::with_capacity(l * (l + 1) / 2);
    evals.extend_from_slice(basis);
    let mut prev = 0;
    for i in 1..l {
        for k in 1..=l - i {
            let (v, first) = (evals[prev + k], evals[prev]);
            evals.push(f64_mul(v, v ^ first));
        }
        prev += l - i + 1;
    }
    let mut rest = &mut evals[..];
    for i in 0..l {
        let (row, tail) = rest.split_at_mut(l - i);
        let inv = f64_inv(row[0]);
        for v in row.iter_mut() {
            *v = f64_mul(*v, inv);
        }
        rest = tail;
    }
    evals
}

#[inline]
fn span_get(basis: &[u64], idx: usize) -> u64 {
    let mut acc = 0u64;
    for (j, &b) in basis.iter().enumerate() {
        if (idx >> j) & 1 == 1 {
            acc ^= b;
        }
    }
    acc
}

/// Exact port of `leanVM`'s `AdditiveNttF64` (`pcs/src/ntt/twiddles.rs`).
pub struct AdditiveNttF64 {
    dim: usize,
    evals: Vec<u64>,
    /// `tables[row][byte_idx][byte]` for `row in 0..dim`, `byte_idx in 0..3`.
    pub tables: Vec<[[u64; 256]; 3]>,
}

impl AdditiveNttF64 {
    pub fn standard(dim: usize) -> Self {
        assert!(dim <= 63);
        let basis: Vec<u64> = (0..dim).map(|i| 1u64 << i).collect();
        let evals = generate_evals_from_subspace(&basis);
        let mut rest = &evals[..];
        let tables = (0..dim)
            .map(|i| {
                let (row, tail) = rest.split_at(dim - i);
                rest = tail;
                let sub_basis = &row[1..];
                let mut t = [[0u64; 256]; 3];
                for (k, part) in t.iter_mut().enumerate() {
                    let sub = &sub_basis[(8 * k).min(sub_basis.len())..(8 * k + 8).min(sub_basis.len())];
                    for (x, slot) in part.iter_mut().enumerate() {
                        *slot = span_get(sub, x);
                    }
                }
                t
            })
            .collect();
        Self { dim, evals, tables }
    }

    pub fn log_domain_size(&self) -> usize {
        self.dim
    }

    fn row(&self, i: usize) -> &[u64] {
        let l = self.dim;
        let start = i * l - i * i.saturating_sub(1) / 2;
        &self.evals[start..start + l - i]
    }

    #[inline]
    pub fn twiddle(&self, layer: usize, block: usize) -> u64 {
        let row = self.dim - layer - 1;
        if block < (1 << 24) {
            let t = &self.tables[row];
            t[0][block & 255] ^ t[1][(block >> 8) & 255] ^ t[2][(block >> 16) & 255]
        } else {
            span_get(&self.row(row)[1..], block)
        }
    }

    /// Pack `tables` into flat `[u32; 2]` (`vec2<u32>`) for GPU `ntt.wgsl`:
    /// `flat[(row * 3 + byte_idx) * 256 + byte] = [lo, hi]`.
    pub fn gpu_twiddle_tables(&self) -> Vec<[u32; 2]> {
        let mut out = Vec::with_capacity(self.dim * 3 * 256);
        for row in 0..self.dim {
            for b in 0..3 {
                for x in 0..256 {
                    let v = self.tables[row][b][x];
                    out.push([v as u32, (v >> 32) as u32]);
                }
            }
        }
        out
    }

    /// Exact CPU reference for `encode_lane_major` (`whir::commit` layout):
    /// - `msg` has `n_lanes * 2^log_rows` words (lane-major).
    /// - Output has `2^(log_rows + log_inv_rate) * row_words` words (row-major, descending lanes, leading zeros).
    pub fn encode_lane_major_cpu(
        &self,
        msg: &[u64],
        n_lanes: usize,
        row_words: usize,
        log_rows: usize,
        log_inv_rate: usize,
    ) -> Vec<u64> {
        let msg_rows = 1usize << log_rows;
        let k_code = log_rows + log_inv_rate;
        assert_eq!(self.dim, k_code);
        assert_eq!(msg.len(), n_lanes * msg_rows);
        assert!(n_lanes <= row_words);

        let n_positions = 1usize << k_code;
        let pad = row_words - n_lanes;
        let mut data = vec![0u64; n_positions * row_words];

        // Transpose lane-major -> descending row-major and replicate across 2^log_inv_rate cosets
        for r in 0..msg_rows {
            for t in pad..row_words {
                let lane = row_words - 1 - t;
                let word = msg[lane * msg_rows + r];
                for coset in 0..(1usize << log_inv_rate) {
                    data[(coset * msg_rows + r) * row_words + t] = word;
                }
            }
        }

        // Additive NTT forward layers: `layer = log_inv_rate .. k_code`
        for layer in log_inv_rate..k_code {
            let num_blocks = 1usize << layer;
            let half = 1usize << (k_code - layer - 1);
            for block in 0..num_blocks {
                let tw = self.twiddle(layer, block);
                let block_start = block << (k_code - layer);
                for idx0 in block_start..(block_start + half) {
                    let idx1 = idx0 | half;
                    let off0 = idx0 * row_words;
                    let off1 = idx1 * row_words;
                    if tw == 0 {
                        for t in 0..row_words {
                            let u = data[off0 + t];
                            let w = data[off1 + t];
                            data[off1 + t] = w ^ u;
                        }
                    } else {
                        for t in 0..row_words {
                            let u = data[off0 + t];
                            let w = data[off1 + t];
                            let new_u = u ^ f64_mul(w, tw);
                            data[off0 + t] = new_u;
                            data[off1 + t] = w ^ new_u;
                        }
                    }
                }
            }
        }
        data
    }

    /// Scalar inverse NTT on a single lane of `2^log_d` evaluations (for self-test).
    pub fn inverse_transform_single(&self, data: &mut [u64]) {
        let log_d = data.len().ilog2() as usize;
        assert_eq!(1usize << log_d, data.len());
        for layer in (0..log_d).rev() {
            let num_blocks = 1usize << layer;
            let half = 1usize << (log_d - layer - 1);
            for block in 0..num_blocks {
                let tw = self.twiddle(layer, block);
                let block_start = block << (log_d - layer);
                for idx0 in block_start..(block_start + half) {
                    let idx1 = idx0 | half;
                    let u = data[idx0];
                    let new_v = data[idx1] ^ u;
                    data[idx1] = new_v;
                    data[idx0] = u ^ f64_mul(new_v, tw);
                }
            }
        }
    }
}

// =========================================================================
// Exact Ethereum Keccak-256 & Merkle Tree (matching `keccak256` & `merkle.rs`)
// =========================================================================

pub const KECCAK_RATE_BYTES: usize = 136;
pub const KECCAK_RATE_WORDS: usize = 17;
pub const PAD_FIRST: u8 = 0x01;
pub const PAD_LAST: u8 = 0x80;
pub type Hash = [u8; 32];

pub fn keccak_f_cpu(a: &mut [u64; STATE_LANES]) {
    for &rc in &RC[..ROUNDS] {
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
        }
        let mut d = [0u64; 5];
        for x in 0..5 {
            d[x] = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
        }
        for y in 0..5 {
            for x in 0..5 {
                a[x + 5 * y] ^= d[x];
            }
        }
        let mut b = [0u64; STATE_LANES];
        for y in 0..5 {
            for x in 0..5 {
                let i = x + 5 * y;
                let dest = y + 5 * ((2 * x + 3 * y) % 5);
                b[dest] = a[i].rotate_left(RHO[i]);
            }
        }
        for y in 0..5 {
            let row = 5 * y;
            for x in 0..5 {
                a[row + x] = b[row + x] ^ ((!b[row + (x + 1) % 5]) & b[row + (x + 2) % 5]);
            }
        }
        a[0] ^= rc;
    }
}

/// Sponge state after absorbing `zero_blocks` full all-zero 136-byte rate blocks.
pub fn zero_prefix_state(zero_blocks: usize) -> [u64; STATE_LANES] {
    let mut state = [0u64; STATE_LANES];
    for _ in 0..zero_blocks {
        keccak_f_cpu(&mut state);
    }
    state
}

pub fn keccak256_bytes(input: &[u8]) -> Hash {
    let mut state = [0u64; STATE_LANES];
    let mut chunks = input.chunks_exact(KECCAK_RATE_BYTES);
    for chunk in chunks.by_ref() {
        for i in 0..KECCAK_RATE_WORDS {
            state[i] ^= u64::from_le_bytes(chunk[8 * i..8 * i + 8].try_into().unwrap());
        }
        keccak_f_cpu(&mut state);
    }
    let tail = chunks.remainder();
    let mut last = [0u8; KECCAK_RATE_BYTES];
    last[..tail.len()].copy_from_slice(tail);
    last[tail.len()] ^= PAD_FIRST;
    last[KECCAK_RATE_BYTES - 1] ^= PAD_LAST;
    for i in 0..KECCAK_RATE_WORDS {
        state[i] ^= u64::from_le_bytes(last[8 * i..8 * i + 8].try_into().unwrap());
    }
    keccak_f_cpu(&mut state);

    let mut out = [0u8; 32];
    for i in 0..4 {
        out[8 * i..8 * i + 8].copy_from_slice(&state[i].to_le_bytes());
    }
    out
}

pub fn keccak256_pair(left: &Hash, right: &Hash) -> Hash {
    let mut buf = [0u8; 64];
    buf[..32].copy_from_slice(left);
    buf[32..].copy_from_slice(right);
    keccak256_bytes(&buf)
}

/// Hash one Merkle leaf `zeros(leaf_words - row_words) || row`.
pub fn hash_padded_leaf_cpu(row: &[u64], leaf_words: usize) -> Hash {
    assert!(row.len() <= leaf_words);
    let mut image = vec![0u8; 8 * leaf_words];
    let pad_bytes = 8 * (leaf_words - row.len());
    for (i, &w) in row.iter().enumerate() {
        image[pad_bytes + 8 * i..pad_bytes + 8 * i + 8].copy_from_slice(&w.to_le_bytes());
    }
    keccak256_bytes(&image)
}

/// Exact CPU reference Merkle root over `num_leaves` rows of `row_words`, each padded to `leaf_words`.
pub fn merkle_root_cpu(codeword: &[u64], num_leaves: usize, row_words: usize, leaf_words: usize) -> Hash {
    assert!(num_leaves.is_power_of_two());
    assert_eq!(codeword.len(), num_leaves * row_words);
    let mut level: Vec<Hash> = (0..num_leaves)
        .map(|i| hash_padded_leaf_cpu(&codeword[i * row_words..(i + 1) * row_words], leaf_words))
        .collect();
    while level.len() > 1 {
        level = level
            .chunks_exact(2)
            .map(|pair| keccak256_pair(&pair[0], &pair[1]))
            .collect();
    }
    level[0]
}

/// Verify `F64::inv`, `AdditiveNttF64` roundtrip, and Ethereum `keccak256(b"")` test vector.
pub fn verify_pcs_cpu() {
    // 1. F64 inversion
    let mut rng = crate::field::TestRng::new(0x5151_7373);
    for _ in 0..64 {
        let a = rng.next_u64() | 1;
        assert_eq!(f64_mul(a, f64_inv(a)), 1, "F64 inv failed");
    }
    assert_eq!(f64_inv(0), 0);

    // 2. AdditiveNttF64 forward/inverse consistency:
    // Encode a 1-lane message of 16 words at log_inv_rate=1 -> 32 evaluations -> inverse_transform_single
    // must have upper 16 novel-basis coefficients == 0!
    let ntt = AdditiveNttF64::standard(5);
    let msg: Vec<u64> = (0..16).map(|_| rng.next_u64()).collect();
    let mut cw = ntt.encode_lane_major_cpu(&msg, 1, 1, 4, 1);
    assert_eq!(cw.len(), 32);
    // Low-degree check: degree < 16 -> novel-basis coeffs 16..32 MUST be zero!
    ntt.inverse_transform_single(&mut cw);
    for &c in &cw[16..32] {
        assert_eq!(c, 0, "RS codeword failed low-degree check!");
    }

    // 3. Ethereum Keccak-256 empty string vector
    let empty_hash = keccak256_bytes(b"");
    let expected: Hash = [
        0xc5, 0xd2, 0x46, 0x01, 0x86, 0xf7, 0x23, 0x3c,
        0x92, 0x7e, 0x7d, 0xb2, 0xdc, 0xc7, 0x03, 0xc0,
        0xe5, 0x00, 0xb6, 0x53, 0xca, 0x82, 0x27, 0x3b,
        0x7b, 0xfa, 0xd8, 0x04, 0x5d, 0x85, 0xa4, 0x70,
    ];
    assert_eq!(empty_hash, expected, "Ethereum Keccak-256(b\"\") mismatch!");
}
