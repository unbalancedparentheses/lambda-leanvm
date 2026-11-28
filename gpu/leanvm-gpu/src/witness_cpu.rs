//! Exact CPU reference port of EF `leanVM`'s `Witness::generate`
//! (`repos/leanVM/crates/experimental_prover/keccak_gkr/src/witness.rs` + `keccak256/src/positions.rs`).

use rayon::prelude::*;

use crate::rmfe::{BITS, BLOCK, BLOCK_LEN, BLOCK_WORDS};

pub const STATE_LANES: usize = 25;
pub const ROUNDS: usize = 24;

pub const RC: [u64; ROUNDS] = [
    0x0000_0000_0000_0001, 0x0000_0000_0000_8082, 0x8000_0000_0000_808A, 0x8000_0000_8000_8000,
    0x0000_0000_0000_808B, 0x0000_0000_8000_0001, 0x8000_0000_8000_8081, 0x8000_0000_0000_8009,
    0x0000_0000_0000_008A, 0x0000_0000_0000_0088, 0x0000_0000_8000_8009, 0x0000_0000_8000_000A,
    0x0000_0000_8000_808B, 0x8000_0000_0000_008B, 0x8000_0000_0000_8089, 0x8000_0000_0000_8003,
    0x8000_0000_0000_8002, 0x8000_0000_0000_0080, 0x0000_0000_0000_800A, 0x8000_0000_8000_000A,
    0x8000_0000_8000_8081, 0x8000_0000_0000_8080, 0x0000_0000_8000_0001, 0x8000_0000_8000_8008,
];

pub const RHO: [u32; STATE_LANES] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

pub const PI: [usize; STATE_LANES] = {
    let mut p = [0usize; STATE_LANES];
    let mut i = 0;
    while i < STATE_LANES {
        let (x, y) = (i % 5, i / 5);
        p[i] = y + 5 * ((2 * x + 3 * y) % 5);
        i += 1;
    }
    p
};

#[inline(always)]
fn along(j: usize, k: usize) -> usize {
    let (lane, z) = (j / 64, j % 64);
    64 * ((lane % 5 + k) % 5 + 5 * (lane / 5)) + z
}

fn transpose64(a: &mut [u64; 64]) {
    let mut j = 32;
    let mut mask = 0x0000_0000_ffff_ffffu64;
    while j != 0 {
        for k in (0..64).filter(|k| k & j == 0) {
            let t = ((a[k] >> j) ^ a[k + j]) & mask;
            a[k + j] ^= t;
            a[k] ^= t << j;
        }
        j >>= 1;
        mask ^= mask << j;
    }
}

type Word = [u64; BLOCK_WORDS];

#[inline(always)]
fn xor_word(a: Word, b: Word) -> Word {
    std::array::from_fn(|i| a[i] ^ b[i])
}

fn linear(a: &[Word], out: &mut [Word]) {
    let mut c = [[0u64; BLOCK_WORDS]; 5 * 64];
    for x in 0..5 {
        for z in 0..64 {
            c[64 * x + z] = (1..5).fold(a[64 * x + z], |acc, y| xor_word(acc, a[64 * (x + 5 * y) + z]));
        }
    }
    let mut d = [[0u64; BLOCK_WORDS]; 5 * 64];
    for x in 0..5 {
        for z in 0..64 {
            d[64 * x + z] = xor_word(
                c[64 * ((x + 4) % 5) + z],
                c[64 * ((x + 1) % 5) + (z + 63) % 64],
            );
        }
    }
    for lane in 0..STATE_LANES {
        let rot = RHO[lane] as usize;
        for z in 0..64 {
            out[64 * PI[lane] + (z + rot) % 64] = xor_word(a[64 * lane + z], d[64 * (lane % 5) + z]);
        }
    }
}

/// Generate all 25 bit-sliced rounds (`round = 0..=24`) for a single block of `<= 512` inputs,
/// matching `repos/leanVM/crates/experimental_prover/keccak_gkr/src/witness.rs::block` bit-for-bit.
/// Returns `rounds[round][j * 8 + w]` for `round in 0..=24`.
pub fn generate_block_cpu(inputs: &[[u64; STATE_LANES]]) -> Vec<Vec<u64>> {
    assert!(inputs.len() <= BLOCK);
    let mut state = vec![[0u64; BLOCK_WORDS]; BITS];
    let mut u = vec![[0u64; BLOCK_WORDS]; BITS];
    let mut rows = [0u64; 64];

    for lane in 0..STATE_LANES {
        for w in 0..BLOCK_WORDS {
            for (i, row) in rows.iter_mut().enumerate() {
                *row = inputs.get(64 * w + i).map_or(0, |x| x[lane]);
            }
            transpose64(&mut rows);
            for z in 0..64 {
                state[64 * lane + z][w] = rows[z];
            }
        }
    }

    let mut out = Vec::with_capacity(ROUNDS + 1);
    let flatten = |s: &[Word]| -> Vec<u64> {
        let mut v = Vec::with_capacity(BLOCK_LEN);
        for w in s {
            v.extend_from_slice(w);
        }
        v
    };

    out.push(flatten(&state));
    for round in 1..=ROUNDS {
        linear(&state, &mut u);
        out.push(flatten(&u));
        for lane in 0..STATE_LANES {
            let (a, b, c) = (64 * lane, along(64 * lane, 1), along(64 * lane, 2));
            for z in 0..64 {
                for w in 0..BLOCK_WORDS {
                    state[a + z][w] = u[a + z][w] ^ (!u[b + z][w] & u[c + z][w]);
                }
            }
        }
        for z in (0..64).filter(|z| (RC[round - 1] >> z) & 1 == 1) {
            for w in 0..BLOCK_WORDS {
                state[z][w] = !state[z][w];
            }
        }
    }
    out
}

/// Generate a specific list of rounds for selected blocks (for fast verification on large batches!).
pub fn generate_witness_blocks_cpu(
    inputs: &[[u64; STATE_LANES]],
    block_indices: &[usize],
) -> Vec<Vec<Vec<u64>>> {
    block_indices
        .par_iter()
        .map(|&g| {
            let slice = &inputs[g * BLOCK..((g + 1) * BLOCK).min(inputs.len())];
            generate_block_cpu(slice)
        })
        .collect()
}
