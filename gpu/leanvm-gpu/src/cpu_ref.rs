//! Exact CPU reference implementations of `leanVM`'s `Layer::pack_products`:
//! 1. `pack_products_oracle`: textbook definition directly from the math spec.
//! 2. `pack_products_buckets`: exact port of `leanVM`'s `Layer::pack_products_buckets`
//!    with Rayon multi-threading across blocks.

use rayon::prelude::*;

use crate::field::{F128, F128Unreduced, clmul64};
use crate::rmfe::{BITS, BLOCK_LEN, BLOCK_WORDS, PACKS, PAYLOAD_BITS, PRODUCT_BITS, RMFE, row_positions};

#[inline(always)]
fn words(block: &[u64], j: usize) -> &[u64; BLOCK_WORDS] {
    block[j * BLOCK_WORDS..][..BLOCK_WORDS].try_into().unwrap()
}

#[inline(always)]
fn embed_words(w: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
    std::array::from_fn(|q| RMFE.embed((w[q / 4] >> (16 * (q % 4))) as u16))
}

#[inline(always)]
fn chi_products(a: &[u32; PACKS], b: &[u32; PACKS], c: &[u32; PACKS]) -> [u64; PACKS] {
    let ones = RMFE.ones as u64;
    std::array::from_fn(|q| (clmul64(ones, (a[q] ^ c[q]) as u64) ^ clmul64(b[q] as u64, c[q] as u64)) as u64)
}

/// Direct textbook oracle (unoptimized, crystal-clear math definition):
/// `per_pack[q][c] = sum_{t} task_weights[t] * sum_{j} claim_weights[j] * bit_c(prod(t, q, j))`
pub fn pack_products_oracle(
    blocks: &[u64],
    n_tasks: usize,
    claim_weights: &[F128; BITS],
    task_weights: &[F128],
) -> [[F128; PRODUCT_BITS]; PACKS] {
    assert_eq!(blocks.len(), n_tasks * BLOCK_LEN);
    assert_eq!(task_weights.len(), n_tasks);

    let mut per_pack = [[F128::ZERO; PRODUCT_BITS]; PACKS];
    for t in 0..n_tasks {
        let block = &blocks[t * BLOCK_LEN..(t + 1) * BLOCK_LEN];
        let tw = task_weights[t];
        let mut block_sum = [[F128::ZERO; PRODUCT_BITS]; PACKS];
        for r in 0..5 {
            for z in 0..64 {
                let js = row_positions(r, z);
                let e: [[u32; PACKS]; 5] = std::array::from_fn(|x| embed_words(words(block, js[x])));
                for x in 0..5 {
                    let p = chi_products(&e[x], &e[(x + 1) % 5], &e[(x + 2) % 5]);
                    let wj = claim_weights[js[x]];
                    for q in 0..PACKS {
                        let pq = p[q];
                        for c in 0..PRODUCT_BITS {
                            if (pq >> c) & 1 == 1 {
                                block_sum[q][c] += wj;
                            }
                        }
                    }
                }
            }
        }
        for q in 0..PACKS {
            for c in 0..PRODUCT_BITS {
                per_pack[q][c] += tw * block_sum[q][c];
            }
        }
    }
    per_pack
}

// --- Exact port of `leanVM`'s `Layer::pack_products_buckets` (from `keccak_gkr/src/prover.rs`) ---

const DIGIT_BITS: usize = 8;
const DIGITS: usize = 128 / DIGIT_BITS;
const PART: usize = PACKS; // 32
const PART_WORDS: usize = 48 * PART / 64; // 24

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Part([u64; PART_WORDS]);

impl Part {
    const ZERO: Self = Self([0; PART_WORDS]);

    #[inline(always)]
    fn pack(products: &[u64; PART]) -> Self {
        let mut out = [0u64; PART_WORDS];
        for (out, p) in out.chunks_exact_mut(3).zip(products.chunks_exact(4)) {
            out[0] = p[0] | (p[1] << 48);
            out[1] = (p[1] >> 16) | (p[2] << 32);
            out[2] = (p[2] >> 32) | (p[3] << 16);
        }
        Self(out)
    }

    #[inline(always)]
    fn add(&mut self, other: &Self) {
        for (x, y) in self.0.iter_mut().zip(&other.0) {
            *x ^= *y;
        }
    }
}

#[inline(always)]
fn digit(weight: F128, d: usize) -> usize {
    let w = weight.to_limbs();
    ((w[d / 8] >> (DIGIT_BITS * (d % 8))) as usize) & ((1 << DIGIT_BITS) - 1)
}

struct Groups {
    order: Vec<[u16; BITS]>,
    starts: Vec<[u16; (1 << DIGIT_BITS) + 1]>,
}

impl Groups {
    fn new(weights: &[F128; BITS]) -> Self {
        let mut order = vec![[0u16; BITS]; DIGITS];
        let mut starts = vec![[0u16; (1 << DIGIT_BITS) + 1]; DIGITS];
        for (d, (order, starts)) in order.iter_mut().zip(&mut starts).enumerate() {
            let digits: Vec<usize> = weights.iter().map(|&w| digit(w, d)).collect();
            for &v in &digits {
                starts[v + 1] += 1;
            }
            for v in 0..(1 << DIGIT_BITS) {
                starts[v + 1] += starts[v];
            }
            let mut next = *starts;
            for (p, &v) in digits.iter().enumerate() {
                order[next[v] as usize] = p as u16;
                next[v] += 1;
            }
        }
        Self { order, starts }
    }

    fn add_rows(&self, payloads: &[Part; BITS], rows: &mut [Part; 128]) {
        for (rows, (order, starts)) in rows
            .chunks_exact_mut(DIGIT_BITS)
            .zip(self.order.iter().zip(&self.starts))
        {
            let mut low = [Part::ZERO; 16];
            let mut high: [Part; 16] = std::array::from_fn(|h| {
                let mut nibble = Part::ZERO;
                for (l, low) in low.iter_mut().enumerate() {
                    let v = 16 * h + l;
                    let mut acc = Part::ZERO;
                    for &p in &order[starts[v] as usize..starts[v + 1] as usize] {
                        acc.add(&payloads[p as usize]);
                    }
                    nibble.add(&acc);
                    low.add(&acc);
                }
                nibble
            });
            for (sums, rows) in [&mut low, &mut high].into_iter().zip(rows.chunks_exact_mut(4)) {
                for (i, row) in rows.iter_mut().enumerate().rev() {
                    let (lo, hi) = sums[..2 << i].split_at_mut(1 << i);
                    let mut acc = Part::ZERO;
                    for (lo, hi) in lo.iter_mut().zip(&*hi) {
                        acc.add(hi);
                        lo.add(hi);
                    }
                    *row = acc;
                }
            }
        }
    }
}

fn transpose64_portable(a: &mut [u64; 64]) {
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

/// Multi-threaded exact port of `leanVM`'s `Layer::pack_products_buckets`.
pub fn pack_products_buckets(
    blocks: &[u64],
    n_tasks: usize,
    claim_weights: &[F128; BITS],
    task_weights: &[F128],
) -> [[F128; PRODUCT_BITS]; PACKS] {
    assert_eq!(blocks.len(), n_tasks * BLOCK_LEN);
    assert_eq!(task_weights.len(), n_tasks);

    let groups = Groups::new(claim_weights);
    let sums = (0..n_tasks)
        .into_par_iter()
        .fold(
            || {
                (
                    Box::new([Part::ZERO; BITS]),
                    Box::new([Part::ZERO; 128]),
                    vec![F128Unreduced::ZERO; PAYLOAD_BITS],
                )
            },
            |(mut payloads, mut rows, mut sums), task| {
                let block = &blocks[task * BLOCK_LEN..(task + 1) * BLOCK_LEN];
                for r in 0..5 {
                    for z in 0..64 {
                        let js = row_positions(r, z);
                        let e: [[u32; PACKS]; 5] = std::array::from_fn(|x| embed_words(words(block, js[x])));
                        for x in 0..5 {
                            let p = chi_products(&e[x], &e[(x + 1) % 5], &e[(x + 2) % 5]);
                            payloads[js[x]] = Part::pack(&p);
                        }
                    }
                }
                groups.add_rows(&payloads, &mut rows);
                let mut columns = [[0u64; 64]; 2];
                for m in 0..(PAYLOAD_BITS / 64) {
                    for (k, column) in columns.iter_mut().enumerate() {
                        for (b, word) in column.iter_mut().enumerate() {
                            *word = rows[64 * k + b].0[m];
                        }
                        transpose64_portable(column);
                    }
                    let tw = task_weights[task];
                    for (t, sum) in sums[64 * m..][..64].iter_mut().enumerate() {
                        *sum ^= tw.mul_unreduced(F128::new(columns[0][t], columns[1][t]));
                    }
                }
                (payloads, rows, sums)
            },
        )
        .map(|(_, _, sums)| sums)
        .reduce(
            || vec![F128Unreduced::ZERO; PAYLOAD_BITS],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x ^= y;
                }
                a
            },
        );

    std::array::from_fn(|q| std::array::from_fn(|c| sums[48 * q + c].reduce()))
}
