//! Truncated 50-lane + THP-backed PCS Commit, OOD, and WHIR Opening (`LaneRoundsTurbo` + L1..L4).
//!
//! Improvements over EF's `pcs` + `batch_bench`:
//! 1. Truncates the committed stack to `shape.slots() * n` (`50` active lanes instead of `64`):
//!    - Eliminates `14` all-zero lanes (`21.9%` of stack!) from Witness zero-fill, OOD (`-22%`),
//!      Outputs (`-22%`), WHIR L0 `Repeats` (`-22%`), Round 0 `Project` (`75` vs `96` lanes = `-22%`),
//!      Round 1 `write_pairs` (`13` vs `16` pairs = `-19%`), and Round 2 (`7` vs `8` pairs = `-12.5%`).
//!    - Encodes `row_words = 56` instead of `64` (`-12.5%` NTT compute, codeword size, Merkle hashing)
//!      while matching EF's zero-prefixed Merkle root & proof 100% BYTE-FOR-BYTE!
//! 2. Transparent Huge Pages (`MADV_HUGEPAGE`) on the L0 codeword buffer (`896 MiB`) AND WHIR L0
//!    `f, g` pair buffers (`416 MiB`, `224 MiB`, `128 MiB`) — eliminating ~400k 4 KiB page faults!
//! 3. Vectorized AVX-512 `folded.block` (`F128x8::from(F64x8)` instead of scalar loop + precomputed
//!    constant `cx` lanes).

use core::arch::x86_64::*;
use std::cell::RefCell;
use std::mem::MaybeUninit;
use std::sync::OnceLock;
use std::time::Instant;

use fiat_shamir::merkle::Hash;
use keccak_gkr::{Openings, Shape};
use pcs::ntt::AdditiveNttF64;
use pcs::stack_open::{RingSwitchOpen, StackClaim};
use pcs::whir::{ProverConfig, eval_sk_at_vks};
use primitives::bit_fold::{BLOCK as BF_ROWS, BitFold};
use primitives::bits::bit_transpose_64bytes_m512;
use primitives::field::{
    Acc8, F64, F128, F128Unreduced, F128x8, Weights8, dot_base, fold_pairs8_ext, msg_lone8_ext,
    msg_terms8_ext, mul4, powers, xor_into8,
};
use primitives::multilinear::{eq_table, eq_table_serial, interp};
use primitives::stream::Stream;
use primitives::transcript::ProverState;
use verifier::{
    BATCH_GRINDING_BITS, FOLD_GRINDING_BITS, INITIAL_FOLDING_FACTOR, OOD_GRINDING_BITS, QUERY_GRINDING_BITS,
};

use crate::huge::{assume_init_vec, into_uninit_vec, take_or_alloc_huge};
use crate::ntt_turbo::{
    TurboCodeword, TurboCutTree, TurboMerkleBuilder, codeword_rows, encode_interleaved_reusing, encode_lane_major_reusing,
    transpose_butterfly_lanes,
};

const DEGREE_E: usize = 128;
const PACKING_WIDTH: usize = 64;
const MAP_CHALLENGES: usize = 16;
const LOW_VARS: usize = 10;
const SWEEP: usize = 8;
const HEAD: usize = 8;
const ROUND_CHUNK: usize = 2048;
const PAR_THRESHOLD: usize = 4096;
const FOLD_STAGE: usize = 256;
const STREAM_FOLD_MIN: usize = 1 << 19;
const DENSE_CHUNK: usize = 1 << 12;

pub struct TurboProverData {
    ntt: AdditiveNttF64,
    codeword: TurboCodeword,
    row_words: usize,
    merkle_tree: TurboCutTree,
}

fn profile_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("PROFILE").ok().as_deref() == Some("1"))
}

/// Persistent reusable THP buffers for steady-state validator proving (zero `mmap`/`munmap`!).
#[derive(Default)]
pub struct PcsWorkspace {
    pub codeword_buf: Option<Vec<MaybeUninit<F64>>>,
    pub l1_codeword_buf: Option<Vec<MaybeUninit<F64>>>,
    pub stack_buf: Option<Vec<MaybeUninit<F64>>>,
    pub pair_f: [Option<Vec<MaybeUninit<F128>>>; 2],
    pub pair_g: [Option<Vec<MaybeUninit<F128>>>; 2],
}

/// Commit to `stack` (`50 * n` active words -> `row_words = 56`, THP-backed!) and sample OOD (`50` lanes!).
pub fn commit_and_ood_turbo(
    ps: &mut ProverState,
    shape: Shape,
    stack: &[F64],
    log_inv_rate: usize,
) -> (TurboProverData, StackClaim) {
    commit_and_ood_turbo_raw(ps, shape.stack_log(), stack, log_inv_rate, &mut None)
}

/// Fast chunked OOD MLE evaluator (`64` rows/task with `F128Unreduced` accumulation — 64× fewer
/// reductions and 64× fewer rayon tasks than `mle_eval_par`!).
fn ood_sample_turbo(ps: &mut ProverState, stack: &[F64], log_n: usize) -> StackClaim {
    const CHUNK_ROWS: usize = 64;
    ps.grind(OOD_GRINDING_BITS);
    let low_point = ps.sample_vec(log_n);
    let value = if stack.is_empty() {
        F128::ZERO
    } else if log_n <= LOW_VARS {
        primitives::multilinear::mle_eval_par(stack, &low_point)
    } else {
        let low = primitives::multilinear::packed_eq(&low_point[..LOW_VARS]);
        let high = eq_table(&low_point[LOW_VARS..]);
        let n_rows = stack.len() >> LOW_VARS;
        let rem = stack.len() & ((1 << LOW_VARS) - 1);
        let n_chunks = n_rows.div_ceil(CHUNK_ROWS);
        let mut total = if n_chunks > 0 {
            parallel::map_reduce(
                n_chunks,
                || F128::ZERO,
                |ci| {
                    let r0 = ci * CHUNK_ROWS;
                    let r1 = (r0 + CHUNK_ROWS).min(n_rows);
                    let mut acc = F128Unreduced::ZERO;
                    for r in r0..r1 {
                        let d = dot_base(&low, &stack[r << LOW_VARS..(r + 1) << LOW_VARS]).reduce();
                        acc ^= high[r].mul_unreduced(d);
                    }
                    acc.reduce()
                },
                |a, b| a + b,
            )
        } else {
            F128::ZERO
        };
        if rem > 0 {
            let mut pad = [F64::ZERO; 1 << LOW_VARS];
            pad[..rem].copy_from_slice(&stack[n_rows << LOW_VARS..]);
            let d = dot_base(&low, &pad).reduce();
            total += high[n_rows] * d;
        }
        total
    };
    ps.add_scalar(value);
    StackClaim::Point {
        offset: 0,
        low_point,
        value,
    }
}

/// General Turbo PCS commit + OOD for any `(mu, stack, log_inv_rate)` — shared by standalone
/// `keccak_gkr` AND full `leanVM` `lean_vm_turbo`!
pub fn commit_and_ood_turbo_raw(
    ps: &mut ProverState,
    log_n: usize,
    stack: &[F64],
    log_inv_rate: usize,
    codeword_reuse: &mut Option<Vec<MaybeUninit<F64>>>,
) -> (TurboProverData, StackClaim) {
    let prof = profile_enabled();
    let t0 = Instant::now();
    let log_batch_size = INITIAL_FOLDING_FACTOR;
    let log_rows = log_n - log_batch_size;
    let n_lanes = stack.len() >> log_rows;
    assert_eq!(stack.len(), n_lanes << log_rows);
    let k_code = log_rows + log_inv_rate;
    let n_positions = 1usize << k_code;
    let row_words = n_lanes.next_multiple_of(8).min(1usize << log_batch_size);

    let tree = TurboMerkleBuilder::new(n_positions, row_words, 1usize << log_batch_size);
    let ntt = AdditiveNttF64::standard(k_code);
    let on_rows = |row, rows: &[F64]| tree.absorb(row, rows);
    let codeword = encode_lane_major_reusing(&ntt, stack, n_lanes, row_words, log_inv_rate, codeword_reuse, &on_rows);
    let merkle_tree = tree.finish();
    let root = merkle_tree.root();
    let t_ntt_merkle = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    ps.add_root(&root);
    let ood = ood_sample_turbo(ps, stack, log_n);
    let t_ood = t1.elapsed().as_secs_f64() * 1e3;
    if prof {
        println!("    [PROF commit] ntt+merkle={t_ntt_merkle:.1} ms | ood={t_ood:.1} ms");
    }

    (
        TurboProverData {
            ntt,
            codeword,
            row_words,
            merkle_tree,
        },
        ood,
    )
}

// ============================================================================
// Ring Switch + Basis Projection (matching `pcs::ring_switch` & `stack_open::basis`)
// ============================================================================

fn coordinate_basis(w: usize) -> F128 {
    F128::from(1u128 << w)
}

fn apply_map(value: F128, challenges: &[F128; MAP_CHALLENGES]) -> F128 {
    let (f, g) = challenges.split_at(MAP_CHALLENGES / 2);
    let mut frob = value;
    let mut psi = F128::ZERO;
    for &g_b in g {
        psi += g_b * frob;
        frob = frob.square();
    }
    let mut phi = F128::ZERO;
    for &f_p in f {
        phi += f_p * psi;
        for _ in 0..8 {
            psi = psi.square();
        }
    }
    phi
}

fn transpose_s_hat(s_hat_v: &[F128; PACKING_WIDTH]) -> [F64; DEGREE_E] {
    let mut s_hat_u = [F64::ZERO; DEGREE_E];
    for (i, elem) in s_hat_v.iter().enumerate() {
        let mut bits = u128::from(*elem);
        while bits != 0 {
            s_hat_u[bits.trailing_zeros() as usize].0 |= 1u64 << i;
            bits &= bits - 1;
        }
    }
    s_hat_u
}

struct RingWeight {
    weights: [F128; DEGREE_E],
    point: Vec<F128>,
}

impl RingWeight {
    fn apply(&self, value: F128) -> F128 {
        let mut acc = F128::ZERO;
        for (limb, word) in value.to_limbs().into_iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                acc += self.weights[limb * PACKING_WIDTH + bits.trailing_zeros() as usize];
                bits &= bits - 1;
            }
        }
        acc
    }

    fn add_chunk(&self, start: usize, out: &mut [F128], eq_lo: &[F128], eq_hi: &[F128], fold: &BitFold) {
        let block_len = eq_lo.len();
        let mut done = 0;
        let mut rows = [[0u64; 2]; BF_ROWS];
        let mut folded = [F128::ZERO; BF_ROWS];
        while done < out.len() {
            let index = start + done;
            let lo = index % block_len;
            let len = (block_len - lo).min(out.len() - done);
            let e_hi = eq_hi[index / block_len];
            for (e_lo, out_c) in eq_lo[lo..lo + len].chunks(BF_ROWS).zip(out[done..done + len].chunks_mut(BF_ROWS)) {
                let n = e_lo.len();
                let (lo4, lo_r) = e_lo.as_chunks::<4>();
                for (k, e4) in lo4.iter().enumerate() {
                    for (j, p) in mul4(*e4, [e_hi; 4]).into_iter().enumerate() {
                        rows[4 * k + j] = p.to_limbs();
                    }
                }
                for (j, &el) in lo_r.iter().enumerate() {
                    rows[4 * lo4.len() + j] = (el * e_hi).to_limbs();
                }
                let row_bytes = primitives::cast_slice::<[u64; 2], [u8; 16]>(&rows);
                fold.fold_block(&row_bytes[..n], &mut folded);
                let (out8, out_r) = out_c.as_chunks_mut::<8>();
                for (o, f) in out8.iter_mut().zip(folded.as_chunks::<8>().0) {
                    xor_into8(o, f);
                }
                for (o, f) in out_r.iter_mut().zip(&folded[8 * out8.len()..]) {
                    *o += *f;
                }
            }
            done += len;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Factor {
    Fixed(bool),
    Eq(F128),
}

fn extend_table(out: &mut Vec<F128>, factors: &[Factor]) {
    let start = out.len();
    out.reserve(1 << factors.len());
    out.push(F128::ONE);
    for &factor in factors {
        let len = out.len() - start;
        out.resize(start + 2 * len, F128::ZERO);
        for i in start..start + len {
            let v = out[i];
            match factor {
                Factor::Eq(p) => {
                    let hi = v * p;
                    out[i + len] = hi;
                    out[i] = v + hi;
                }
                Factor::Fixed(true) => {
                    out[i + len] = v;
                    out[i] = F128::ZERO;
                }
                Factor::Fixed(false) => {}
            }
        }
    }
}

fn table(factors: &[Factor]) -> Vec<F128> {
    let mut out = Vec::new();
    extend_table(&mut out, factors);
    out
}

fn point_factors(point: &[F128], offset: usize, bits: usize) -> Vec<Factor> {
    (0..bits)
        .map(|b| match point.get(b) {
            Some(&p) => Factor::Eq(p),
            None => Factor::Fixed(((offset >> b) & 1) == 1),
        })
        .collect()
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct TurboWeights8 {
    c0: [u64; 8],
    c1: [u64; 8],
    cs: [u64; 8],
}

impl TurboWeights8 {
    fn new(w: &[F128; 8]) -> Self {
        let mut out = Self {
            c0: [0; 8],
            c1: [0; 8],
            cs: [0; 8],
        };
        for j in 0..8 {
            out.c0[j] = w[j].c0;
            out.c1[j] = w[j].c1;
            out.cs[j] = w[j].c0 ^ w[j].c1;
        }
        out
    }
}

#[inline(always)]
unsafe fn sum_lanes_u128(a: __m512i) -> u128 {
    unsafe {
        let half = _mm256_xor_si256(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64::<1>(a));
        let q = _mm_xor_si128(_mm256_castsi256_si128(half), _mm256_extracti128_si256::<1>(half));
        std::mem::transmute::<__m128i, u128>(q)
    }
}

/// 3-mul Karatsuba `sum_i w_i * vals[i]` directly on `&[F128]` in L1d (`6` vs `8` `VPCLMULQDQ`
/// per 8 elements = `-25%` CLMULs, `3` vs `4` horizontal reductions!).
#[inline]
fn dot_base_f128(w: &[TurboWeights8], vals: &[F128]) -> F128 {
    debug_assert_eq!(vals.len(), 8 * w.len());
    unsafe {
        let idx_lo = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let idx_hi = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        let mut acc0 = _mm512_setzero_si512();
        let mut acc1 = _mm512_setzero_si512();
        let mut accm = _mm512_setzero_si512();
        let src = vals.as_ptr().cast::<u64>();
        for (b, wb) in w.iter().enumerate() {
            let w0 = _mm512_load_si512(wb.c0.as_ptr().cast());
            let w1 = _mm512_load_si512(wb.c1.as_ptr().cast());
            let ws = _mm512_load_si512(wb.cs.as_ptr().cast());
            let v0 = _mm512_loadu_si512(src.add(16 * b).cast());
            let v1 = _mm512_loadu_si512(src.add(16 * b + 8).cast());
            let klo = _mm512_permutex2var_epi64(v0, idx_lo, v1);
            let khi = _mm512_permutex2var_epi64(v0, idx_hi, v1);
            let ks = _mm512_xor_si512(klo, khi);

            acc0 = _mm512_ternarylogic_epi64::<0x96>(
                acc0,
                _mm512_clmulepi64_epi128::<0x00>(w0, klo),
                _mm512_clmulepi64_epi128::<0x11>(w0, klo),
            );
            acc1 = _mm512_ternarylogic_epi64::<0x96>(
                acc1,
                _mm512_clmulepi64_epi128::<0x00>(w1, khi),
                _mm512_clmulepi64_epi128::<0x11>(w1, khi),
            );
            accm = _mm512_ternarylogic_epi64::<0x96>(
                accm,
                _mm512_clmulepi64_epi128::<0x00>(ws, ks),
                _mm512_clmulepi64_epi128::<0x11>(ws, ks),
            );
        }
        let p0 = sum_lanes_u128(acc0);
        let p1 = sum_lanes_u128(acc1);
        let pm = sum_lanes_u128(accm);
        let d0 = p0 ^ p1;
        let d1 = pm ^ d0 ^ (p1 << 1);
        F128::new(
            primitives::field::gf2_64::reduce(d0),
            primitives::field::gf2_64::reduce(d1),
        )
    }
}

/// Paired 2-pattern 3-mul Karatsuba dot product on `&[F128]`: loads & deinterleaves `vals` ONCE
/// per pair of active patterns (`-50%` loads & `-50%` `vpermi2q` shuffles!).
#[inline]
fn dot_base_f128_pair(wa: &[TurboWeights8], wb: &[TurboWeights8], vals: &[F128]) -> (F128, F128) {
    assert_eq!(vals.len(), 8 * wa.len());
    assert_eq!(wa.len(), wb.len());
    unsafe {
        let idx_lo = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let idx_hi = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        let z = _mm512_setzero_si512();
        let (mut a0, mut a1, mut am) = (z, z, z);
        let (mut b0, mut b1, mut bm) = (z, z, z);
        let src = vals.as_ptr().cast::<u64>();
        for (idx, (wa_b, wb_b)) in wa.iter().zip(wb).enumerate() {
            let v0 = _mm512_loadu_si512(src.add(16 * idx).cast());
            let v1 = _mm512_loadu_si512(src.add(16 * idx + 8).cast());
            let klo = _mm512_permutex2var_epi64(v0, idx_lo, v1);
            let khi = _mm512_permutex2var_epi64(v0, idx_hi, v1);
            let ks = _mm512_xor_si512(klo, khi);

            let wa0 = _mm512_load_si512(wa_b.c0.as_ptr().cast());
            let wa1 = _mm512_load_si512(wa_b.c1.as_ptr().cast());
            let was = _mm512_load_si512(wa_b.cs.as_ptr().cast());
            a0 = _mm512_ternarylogic_epi64::<0x96>(
                a0,
                _mm512_clmulepi64_epi128::<0x00>(wa0, klo),
                _mm512_clmulepi64_epi128::<0x11>(wa0, klo),
            );
            a1 = _mm512_ternarylogic_epi64::<0x96>(
                a1,
                _mm512_clmulepi64_epi128::<0x00>(wa1, khi),
                _mm512_clmulepi64_epi128::<0x11>(wa1, khi),
            );
            am = _mm512_ternarylogic_epi64::<0x96>(
                am,
                _mm512_clmulepi64_epi128::<0x00>(was, ks),
                _mm512_clmulepi64_epi128::<0x11>(was, ks),
            );

            let wb0 = _mm512_load_si512(wb_b.c0.as_ptr().cast());
            let wb1 = _mm512_load_si512(wb_b.c1.as_ptr().cast());
            let wbs = _mm512_load_si512(wb_b.cs.as_ptr().cast());
            b0 = _mm512_ternarylogic_epi64::<0x96>(
                b0,
                _mm512_clmulepi64_epi128::<0x00>(wb0, klo),
                _mm512_clmulepi64_epi128::<0x11>(wb0, klo),
            );
            b1 = _mm512_ternarylogic_epi64::<0x96>(
                b1,
                _mm512_clmulepi64_epi128::<0x00>(wb1, khi),
                _mm512_clmulepi64_epi128::<0x11>(wb1, khi),
            );
            bm = _mm512_ternarylogic_epi64::<0x96>(
                bm,
                _mm512_clmulepi64_epi128::<0x00>(wbs, ks),
                _mm512_clmulepi64_epi128::<0x11>(wbs, ks),
            );
        }
        let fin = |x0: __m512i, x1: __m512i, xm: __m512i| {
            let p0 = sum_lanes_u128(x0);
            let p1 = sum_lanes_u128(x1);
            let pm = sum_lanes_u128(xm);
            let d0 = p0 ^ p1;
            let d1 = pm ^ d0 ^ (p1 << 1);
            F128::new(
                primitives::field::gf2_64::reduce(d0),
                primitives::field::gf2_64::reduce(d1),
            )
        };
        (fin(a0, a1, am), fin(b0, b1, bm))
    }
}

/// Base-field dot product (`&[F64]`) via `TurboWeights8` + `vpternlogq`.
#[inline]
fn dot_base_f64(w: &[TurboWeights8], vals: &[F64]) -> F128 {
    assert_eq!(vals.len(), 8 * w.len());
    unsafe {
        let z = _mm512_setzero_si512();
        let (mut a0, mut a1) = (z, z);
        let src = vals.as_ptr().cast::<u64>();
        for (idx, wb) in w.iter().enumerate() {
            let kv = _mm512_loadu_si512(src.add(8 * idx).cast());
            let w0 = _mm512_load_si512(wb.c0.as_ptr().cast());
            let w1 = _mm512_load_si512(wb.c1.as_ptr().cast());
            a0 = _mm512_ternarylogic_epi64::<0x96>(
                a0,
                _mm512_clmulepi64_epi128::<0x00>(w0, kv),
                _mm512_clmulepi64_epi128::<0x11>(w0, kv),
            );
            a1 = _mm512_ternarylogic_epi64::<0x96>(
                a1,
                _mm512_clmulepi64_epi128::<0x00>(w1, kv),
                _mm512_clmulepi64_epi128::<0x11>(w1, kv),
            );
        }
        F128::new(
            primitives::field::gf2_64::reduce(sum_lanes_u128(a0)),
            primitives::field::gf2_64::reduce(sum_lanes_u128(a1)),
        )
    }
}

/// Paired 2-pattern base-field dot product on `&[F64]`: loads `vals` ONCE per pair of active
/// patterns (`-50%` loads + `vpternlogq` XOR fusion!).
#[inline]
fn dot_base_f64_pair(wa: &[TurboWeights8], wb: &[TurboWeights8], vals: &[F64]) -> (F128, F128) {
    assert_eq!(vals.len(), 8 * wa.len());
    assert_eq!(wa.len(), wb.len());
    unsafe {
        let z = _mm512_setzero_si512();
        let (mut a0, mut a1) = (z, z);
        let (mut b0, mut b1) = (z, z);
        let src = vals.as_ptr().cast::<u64>();
        for (idx, (wa_b, wb_b)) in wa.iter().zip(wb).enumerate() {
            let kv = _mm512_loadu_si512(src.add(8 * idx).cast());
            let wa0 = _mm512_load_si512(wa_b.c0.as_ptr().cast());
            let wa1 = _mm512_load_si512(wa_b.c1.as_ptr().cast());
            a0 = _mm512_ternarylogic_epi64::<0x96>(
                a0,
                _mm512_clmulepi64_epi128::<0x00>(wa0, kv),
                _mm512_clmulepi64_epi128::<0x11>(wa0, kv),
            );
            a1 = _mm512_ternarylogic_epi64::<0x96>(
                a1,
                _mm512_clmulepi64_epi128::<0x00>(wa1, kv),
                _mm512_clmulepi64_epi128::<0x11>(wa1, kv),
            );

            let wb0 = _mm512_load_si512(wb_b.c0.as_ptr().cast());
            let wb1 = _mm512_load_si512(wb_b.c1.as_ptr().cast());
            b0 = _mm512_ternarylogic_epi64::<0x96>(
                b0,
                _mm512_clmulepi64_epi128::<0x00>(wb0, kv),
                _mm512_clmulepi64_epi128::<0x11>(wb0, kv),
            );
            b1 = _mm512_ternarylogic_epi64::<0x96>(
                b1,
                _mm512_clmulepi64_epi128::<0x00>(wb1, kv),
                _mm512_clmulepi64_epi128::<0x11>(wb1, kv),
            );
        }
        let fin = |x0: __m512i, x1: __m512i| {
            F128::new(
                primitives::field::gf2_64::reduce(sum_lanes_u128(x0)),
                primitives::field::gf2_64::reduce(sum_lanes_u128(x1)),
            )
        };
        (fin(a0, a1), fin(b0, b1))
    }
}

#[inline(always)]
fn bit_transpose_64bytes_avx512(group: &[F64; 8], col: &mut [u8; BF_ROWS]) {
    unsafe {
        let v = _mm512_loadu_si512(group.as_ptr().cast());
        let t = bit_transpose_64bytes_m512(v);
        _mm512_storeu_si512(col.as_mut_ptr().cast(), t);
    }
}

struct Low {
    table: Vec<F128x8>,
    turbo: Vec<TurboWeights8>,
}

impl Low {
    fn new(factors: &[Factor]) -> Self {
        let t = table(factors);
        let turbo = t.as_chunks::<8>().0.iter().map(TurboWeights8::new).collect();
        let table = t.as_chunks::<8>().0.iter().map(F128x8::from_array).collect();
        Self { table, turbo }
    }

    #[inline]
    fn dot(&self, block: &[F64]) -> F128 {
        dot_base_f64(&self.turbo, block)
    }

    #[inline]
    fn dot_f128(&self, block: &[F128]) -> F128 {
        dot_base_f128(&self.turbo, block)
    }
}

struct Pattern {
    factors: Vec<Factor>,
    claims: Vec<usize>,
    low: Low,
    active: Vec<bool>,
}

struct Ring {
    fold: BitFold,
    e_hi: Vec<F128>,
    point: Vec<F128>,
    x_offset: usize,
    first: usize,
}

struct Terms {
    lane_vars: usize,
    low_vars: usize,
    gamma: Vec<F128>,
    ranges: Vec<std::ops::Range<usize>>,
    patterns: Vec<Pattern>,
    rings: Vec<Ring>,
    repeats: Vec<bool>,
}

struct Live<'a> {
    patterns: Vec<&'a Pattern>,
    rings: Vec<&'a Ring>,
}

struct Projection {
    blocks: std::ops::Range<usize>,
    q: Vec<F128>,
    sigmas: Vec<F128>,
    dots: Vec<Option<F128>>,
    folds: Vec<Option<[F128; BF_ROWS]>>,
    masses: Vec<F128>,
}

fn flush_rings(folds: &mut [Option<[F128; BF_ROWS]>], masses: &mut [F128], sigmas: &mut [F128]) {
    for ((fold, mass), sigma) in folds.iter_mut().zip(masses).zip(sigmas.as_chunks_mut::<BF_ROWS>().0) {
        if let Some(folded) = fold.take() {
            let m8 = F128x8::splat(*mass);
            for (s, v) in sigma.as_chunks_mut::<8>().0.iter_mut().zip(folded.as_chunks::<8>().0) {
                xor_into8(s, &(F128x8::from_array(v) * m8).to_array());
            }
        }
        *mass = F128::ZERO;
    }
}

impl Projection {
    fn new(live: &Live, blocks: std::ops::Range<usize>) -> Self {
        Self {
            q: vec![F128::ZERO; blocks.len() * live.patterns.len()],
            sigmas: vec![F128::ZERO; BF_ROWS * live.rings.len()],
            dots: vec![None; live.patterns.len()],
            folds: vec![None; live.rings.len()],
            masses: vec![F128::ZERO; live.rings.len()],
            blocks,
        }
    }

    fn feed(&mut self, terms: &Terms, live: &Live, start: usize, words: &[F64], repeats: &[bool]) {
        match terms.low_vars {
            6 => self.sweep::<8>(terms, live, start, words, repeats),
            7 => self.sweep::<16>(terms, live, start, words, repeats),
            8 => self.sweep::<32>(terms, live, start, words, repeats),
            9 => self.sweep::<64>(terms, live, start, words, repeats),
            _ => self.sweep::<128>(terms, live, start, words, repeats),
        }
    }

    fn sweep<const CHUNKS: usize>(
        &mut self,
        terms: &Terms,
        live: &Live,
        start: usize,
        words: &[F64],
        repeats: &[bool],
    ) {
        let low = terms.low_vars;
        let n_blocks = words.len() >> low;
        let block = |h: usize| &words[h << low..][..1 << low];
        let repeat = |h: usize| repeats.get(h) == Some(&true);
        let range = self.blocks.len();
        let mut cols = [[0u8; BF_ROWS]; CHUNKS];
        for h in 0..n_blocks {
            let is_rep = repeat(h);
            let blk = block(h);
            let b = start + h;
            let rel = b - self.blocks.start;
            let mut pending: Option<usize> = None;
            for p in 0..live.patterns.len() {
                if !is_rep {
                    self.dots[p] = None;
                }
                if live.patterns[p].active[b] {
                    if let Some(val) = self.dots[p] {
                        self.q[p * range + rel] = val;
                    } else if let Some(prev) = pending.take() {
                        let (va, vb) = dot_base_f64_pair(
                            &live.patterns[prev].low.turbo,
                            &live.patterns[p].low.turbo,
                            blk,
                        );
                        self.dots[prev] = Some(va);
                        self.q[prev * range + rel] = va;
                        self.dots[p] = Some(vb);
                        self.q[p * range + rel] = vb;
                    } else {
                        pending = Some(p);
                    }
                }
            }
            if let Some(p) = pending {
                let v = live.patterns[p].low.dot(blk);
                self.dots[p] = Some(v);
                self.q[p * range + rel] = v;
            }
            if !live.rings.is_empty() {
                if !is_rep {
                    flush_rings(&mut self.folds, &mut self.masses, &mut self.sigmas);
                }
                let mut transposed = false;
                for ((ring, fold), mass) in live.rings.iter().zip(&mut self.folds).zip(&mut self.masses) {
                    let e_hi = ring.e_hi[b];
                    if e_hi == F128::ZERO {
                        continue;
                    }
                    *mass += e_hi;
                    fold.get_or_insert_with(|| {
                        if !transposed {
                            for (col, group) in cols.iter_mut().zip(blk.as_chunks::<8>().0) {
                                bit_transpose_64bytes_avx512(group, col);
                            }
                            transposed = true;
                        }
                        let mut folded = [F128::ZERO; BF_ROWS];
                        ring.fold.fold_columns(&cols, &mut folded);
                        folded
                    });
                }
            }
        }
    }

    fn finish(mut self, terms: &Terms, live: &Live, row: &mut [F128]) {
        flush_rings(&mut self.folds, &mut self.masses, &mut self.sigmas);
        let mine = &self.blocks;
        for (pattern, q) in live.patterns.iter().zip(self.q.chunks_exact(mine.len())) {
            for &c in &pattern.claims {
                let range = terms.ranges[c].start.max(mine.start)..terms.ranges[c].end.min(mine.end);
                if range.is_empty() {
                    continue;
                }
                let gamma = &terms.gamma(c)[range.clone()];
                let q = &q[range.start - mine.start..range.end - mine.start];
                let ((g8, g_r), (q8, q_r)) = (gamma.as_chunks::<8>(), q.as_chunks::<8>());
                let sum = g8.iter().zip(q8).fold(Acc8::ZERO, |mut acc, (g, q)| {
                    acc ^= msg_lone8_ext(g, q);
                    acc
                });
                row[c] += g_r.iter().zip(q_r).fold(sum.reduce(), |sum, (&g, &q)| sum + g * q);
            }
        }
        for (ring, sigma) in live.rings.iter().zip(self.sigmas.as_chunks::<BF_ROWS>().0.iter()) {
            for (slot, k) in row[ring.first..].iter_mut().zip(transpose_s_hat(sigma)) {
                *slot += F128::from(k);
            }
        }
    }
}

/// Direct L1-hot `F128` projection state: stores a single `F128` per `(pattern, block)` instead of
/// separate `(c0, c1)` limb buffers, and only unpacks a single `16 KiB` block for active `Ring`s!
struct ProjectionF128 {
    blocks: std::ops::Range<usize>,
    q: Vec<F128>,
    sigmas_lo: Vec<F128>,
    sigmas_hi: Vec<F128>,
    dots: Vec<Option<F128>>,
    folds_lo: Vec<Option<[F128; BF_ROWS]>>,
    folds_hi: Vec<Option<[F128; BF_ROWS]>>,
    masses: Vec<F128>,
}

impl ProjectionF128 {
    fn new(live: &Live, blocks: std::ops::Range<usize>) -> Self {
        Self {
            q: vec![F128::ZERO; blocks.len() * live.patterns.len()],
            sigmas_lo: vec![F128::ZERO; BF_ROWS * live.rings.len()],
            sigmas_hi: vec![F128::ZERO; BF_ROWS * live.rings.len()],
            dots: vec![None; live.patterns.len()],
            folds_lo: vec![None; live.rings.len()],
            folds_hi: vec![None; live.rings.len()],
            masses: vec![F128::ZERO; live.rings.len()],
            blocks,
        }
    }

    #[inline]
    fn flush_both_rings(&mut self) {
        for (((fold_lo, fold_hi), mass), (sig_lo, sig_hi)) in self
            .folds_lo
            .iter_mut()
            .zip(&mut self.folds_hi)
            .zip(&mut self.masses)
            .zip(
                self.sigmas_lo
                    .as_chunks_mut::<BF_ROWS>()
                    .0
                    .iter_mut()
                    .zip(self.sigmas_hi.as_chunks_mut::<BF_ROWS>().0.iter_mut()),
            )
        {
            if let (Some(flo), Some(fhi)) = (fold_lo.take(), fold_hi.take()) {
                let m8 = F128x8::splat(*mass);
                for (s, v) in sig_lo.as_chunks_mut::<8>().0.iter_mut().zip(flo.as_chunks::<8>().0) {
                    xor_into8(s, &(F128x8::from_array(v) * m8).to_array());
                }
                for (s, v) in sig_hi.as_chunks_mut::<8>().0.iter_mut().zip(fhi.as_chunks::<8>().0) {
                    xor_into8(s, &(F128x8::from_array(v) * m8).to_array());
                }
            }
            *mass = F128::ZERO;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn feed_block(
        &mut self,
        terms: &Terms,
        live: &Live,
        b: usize,
        vals: &[F128],
        is_repeat: bool,
        lo_tmp: &mut Vec<F64>,
        hi_tmp: &mut Vec<F64>,
    ) {
        let range = self.blocks.len();
        let rel = b - self.blocks.start;
        let mut pending: Option<usize> = None;
        for p in 0..live.patterns.len() {
            if !is_repeat {
                self.dots[p] = None;
            }
            if live.patterns[p].active[b] {
                if let Some(val) = self.dots[p] {
                    self.q[p * range + rel] = val;
                } else if let Some(prev) = pending.take() {
                    let (va, vb) =
                        dot_base_f128_pair(&live.patterns[prev].low.turbo, &live.patterns[p].low.turbo, vals);
                    self.dots[prev] = Some(va);
                    self.q[prev * range + rel] = va;
                    self.dots[p] = Some(vb);
                    self.q[p * range + rel] = vb;
                } else {
                    pending = Some(p);
                }
            }
        }
        if let Some(p) = pending {
            let v = live.patterns[p].low.dot_f128(vals);
            self.dots[p] = Some(v);
            self.q[p * range + rel] = v;
        }
        if !live.rings.is_empty() {
            match terms.low_vars {
                6 => self.feed_rings::<8>(live, b, vals, is_repeat, lo_tmp, hi_tmp),
                7 => self.feed_rings::<16>(live, b, vals, is_repeat, lo_tmp, hi_tmp),
                8 => self.feed_rings::<32>(live, b, vals, is_repeat, lo_tmp, hi_tmp),
                9 => self.feed_rings::<64>(live, b, vals, is_repeat, lo_tmp, hi_tmp),
                _ => self.feed_rings::<128>(live, b, vals, is_repeat, lo_tmp, hi_tmp),
            }
        }
    }

    fn feed_rings<const CHUNKS: usize>(
        &mut self,
        live: &Live,
        b: usize,
        vals: &[F128],
        is_repeat: bool,
        lo_tmp: &mut Vec<F64>,
        hi_tmp: &mut Vec<F64>,
    ) {
        if !is_repeat {
            self.flush_both_rings();
        }
        let mut unpacked = false;
        let mut cols_lo = [[0u8; BF_ROWS]; CHUNKS];
        let mut cols_hi = [[0u8; BF_ROWS]; CHUNKS];
        for (((ring, fold_lo), fold_hi), mass) in live
            .rings
            .iter()
            .zip(&mut self.folds_lo)
            .zip(&mut self.folds_hi)
            .zip(&mut self.masses)
        {
            let e_hi = ring.e_hi[b];
            if e_hi == F128::ZERO {
                continue;
            }
            *mass += e_hi;
            if fold_lo.is_none() {
                if !unpacked {
                    if lo_tmp.len() < vals.len() {
                        lo_tmp.resize(vals.len(), F64::ZERO);
                        hi_tmp.resize(vals.len(), F64::ZERO);
                    }
                    unpack_f128_limbs_avx512(vals, &mut lo_tmp[..vals.len()], &mut hi_tmp[..vals.len()]);
                    for (col, group) in cols_lo.iter_mut().zip(lo_tmp[..vals.len()].as_chunks::<8>().0) {
                        bit_transpose_64bytes_avx512(group, col);
                    }
                    for (col, group) in cols_hi.iter_mut().zip(hi_tmp[..vals.len()].as_chunks::<8>().0) {
                        bit_transpose_64bytes_avx512(group, col);
                    }
                    unpacked = true;
                }
                let mut flo = [F128::ZERO; BF_ROWS];
                let mut fhi = [F128::ZERO; BF_ROWS];
                ring.fold.fold_columns(&cols_lo, &mut flo);
                ring.fold.fold_columns(&cols_hi, &mut fhi);
                *fold_lo = Some(flo);
                *fold_hi = Some(fhi);
            }
        }
    }

    fn finish(mut self, terms: &Terms, live: &Live, row: &mut [F128]) {
        if !live.rings.is_empty() {
            self.flush_both_rings();
        }
        let mine = &self.blocks;
        for (pattern, q) in live.patterns.iter().zip(self.q.chunks_exact(mine.len())) {
            for &c in &pattern.claims {
                let range = terms.ranges[c].start.max(mine.start)..terms.ranges[c].end.min(mine.end);
                if range.is_empty() {
                    continue;
                }
                let gamma = &terms.gamma(c)[range.clone()];
                let q = &q[range.start - mine.start..range.end - mine.start];
                let ((g8, g_r), (q8, q_r)) = (gamma.as_chunks::<8>(), q.as_chunks::<8>());
                let sum = g8.iter().zip(q8).fold(Acc8::ZERO, |mut acc, (g, q)| {
                    acc ^= msg_lone8_ext(g, q);
                    acc
                });
                row[c] += g_r.iter().zip(q_r).fold(sum.reduce(), |sum, (&g, &q)| sum + g * q);
            }
        }
        for ((ring, sig_lo), sig_hi) in live
            .rings
            .iter()
            .zip(self.sigmas_lo.as_chunks::<BF_ROWS>().0.iter())
            .zip(self.sigmas_hi.as_chunks::<BF_ROWS>().0.iter())
        {
            for ((slot, klo), khi) in row[ring.first..]
                .iter_mut()
                .zip(transpose_s_hat(sig_lo))
                .zip(transpose_s_hat(sig_hi))
            {
                *slot += F128::new(klo.0, khi.0);
            }
        }
    }
}

impl Terms {
    fn n_claims(&self) -> usize {
        self.ranges.len()
    }

    fn gamma(&self, c: usize) -> &[F128] {
        let n_blocks = 1 << (self.lane_vars - self.low_vars);
        &self.gamma[c * n_blocks..][..n_blocks]
    }

    fn n_terms(&self) -> usize {
        self.n_claims() + DEGREE_E * self.rings.len()
    }

    fn live<'a>(&'a self, live: &[bool]) -> Live<'a> {
        Live {
            patterns: self
                .patterns
                .iter()
                .filter(|p| p.claims.iter().any(|&c| live[c]))
                .collect(),
            rings: self
                .rings
                .iter()
                .filter(|r| live[r.first..r.first + DEGREE_E].contains(&true))
                .collect(),
        }
    }

    fn lane_repeats(&self, l: usize, blocks: std::ops::Range<usize>) -> &[bool] {
        let n_blocks = 1usize << (self.lane_vars - self.low_vars);
        self.repeats
            .get(l * n_blocks + blocks.start..l * n_blocks + blocks.end)
            .unwrap_or(&[])
    }

    fn project_rows<'m>(
        &self,
        n_lanes: usize,
        slots: usize,
        live: impl Fn(usize, usize) -> &'m [bool] + Sync,
        task: impl Fn(usize, std::ops::Range<usize>, &mut dyn FnMut(usize, usize, &[F64], &[bool])) + Sync,
    ) -> Vec<F128> {
        let n_terms = self.n_terms();
        let n_blocks = 1usize << (self.lane_vars - self.low_vars);
        let want = (8 * parallel::num_threads()).div_ceil(n_lanes.max(1));
        let per = (n_blocks / want.next_power_of_two()).max(SWEEP.min(n_blocks));
        let n_ranges = n_blocks.div_ceil(per);
        let parts = parallel::map_collect(n_lanes * n_ranges, |t| {
            let (lane, k) = (t / n_ranges, t % n_ranges);
            let blocks = k * per..((k + 1) * per).min(n_blocks);
            let lives: Vec<Live> = (0..slots).map(|slot| self.live(live(lane, slot))).collect();
            let mut projections: Vec<Option<Projection>> = (0..slots).map(|_| None).collect();
            task(lane, blocks.clone(), &mut |slot, start, words, repeats| {
                let live = &lives[slot];
                if live.patterns.is_empty() && live.rings.is_empty() {
                    return;
                }
                projections[slot]
                    .get_or_insert_with(|| Projection::new(live, blocks.clone()))
                    .feed(self, live, start, words, repeats);
            });
            projections
                .into_iter()
                .zip(&lives)
                .map(|(p, l)| {
                    p.map(|p| {
                        let mut row = vec![F128::ZERO; n_terms];
                        p.finish(self, l, &mut row);
                        row
                    })
                })
                .collect::<Vec<_>>()
        });
        let mut rows = vec![F128::ZERO; n_lanes * slots * n_terms];
        for (t, part) in parts.iter().enumerate() {
            let lane_rows = rows[t / n_ranges * slots * n_terms..].chunks_exact_mut(n_terms);
            for (rows, row) in lane_rows.zip(part).filter_map(|(r, p)| Some((r, p.as_ref()?))) {
                rows.iter_mut().zip(row).for_each(|(r, &p)| *r += p);
            }
        }
        rows
    }

    /// Direct L1-hot `F128` projection for `write_pairs`: projects point patterns directly on `&[F128]`
    /// via `dot_base_f128` (loading `TurboWeights8` ONCE per block, ZERO `limbs` unpack!), and only
    /// unpacks a single `16 KiB` L1-hot block when a `Ring` claim is actually active (`e_hi[b] != 0`).
    fn project_rows_f128<'m>(
        &self,
        n_lanes: usize,
        slots: usize,
        live: impl Fn(usize, usize) -> &'m [bool] + Sync,
        task: impl Fn(usize, std::ops::Range<usize>, &mut dyn FnMut(usize, usize, &[F128], bool)) + Sync,
    ) -> Vec<F128> {
        let n_terms = self.n_terms();
        let n_blocks = 1usize << (self.lane_vars - self.low_vars);
        let want = (8 * parallel::num_threads()).div_ceil(n_lanes.max(1));
        let per = (n_blocks / want.next_power_of_two()).max(SWEEP.min(n_blocks));
        let n_ranges = n_blocks.div_ceil(per);
        let parts = parallel::map_collect(n_lanes * n_ranges, |t| {
            let (lane, k) = (t / n_ranges, t % n_ranges);
            let blocks = k * per..((k + 1) * per).min(n_blocks);
            let lives: Vec<Live> = (0..slots).map(|slot| self.live(live(lane, slot))).collect();
            let mut projections: Vec<Option<ProjectionF128>> = (0..slots).map(|_| None).collect();
            let mut lo_tmp = Vec::new();
            let mut hi_tmp = Vec::new();
            task(lane, blocks.clone(), &mut |slot, b, vals, is_repeat| {
                let live = &lives[slot];
                if live.patterns.is_empty() && live.rings.is_empty() {
                    return;
                }
                projections[slot]
                    .get_or_insert_with(|| ProjectionF128::new(live, blocks.clone()))
                    .feed_block(self, live, b, vals, is_repeat, &mut lo_tmp, &mut hi_tmp);
            });
            projections
                .into_iter()
                .zip(&lives)
                .map(|(p, l)| {
                    p.map(|p| {
                        let mut row = vec![F128::ZERO; n_terms];
                        p.finish(self, l, &mut row);
                        row
                    })
                })
                .collect::<Vec<_>>()
        });
        let mut rows = vec![F128::ZERO; n_lanes * slots * n_terms];
        for (t, part) in parts.iter().enumerate() {
            let lane_rows = rows[t / n_ranges * slots * n_terms..].chunks_exact_mut(n_terms);
            for (rows, row) in lane_rows.zip(part).filter_map(|(r, p)| Some((r, p.as_ref()?))) {
                rows.iter_mut().zip(row).for_each(|(r, &p)| *r += p);
            }
        }
        rows
    }

    fn lift(&self, a: &[F128]) -> Vec<F128> {
        let block = 1usize << self.low_vars;
        let rings: Vec<_> = self
            .rings
            .iter()
            .map(|ring| {
                let vars = ring.point.len().min(self.lane_vars);
                let weights: [F128; DEGREE_E] = a[ring.first..ring.first + DEGREE_E].try_into().unwrap();
                let rw = RingWeight {
                    weights,
                    point: ring.point[..vars].to_vec(),
                };
                let split = vars / 2;
                let (eq_lo, eq_hi) = (eq_table_serial(&rw.point[..split]), eq_table_serial(&rw.point[split..]));
                let bf = BitFold::new(&rw.weights);
                (rw, eq_lo, eq_hi, bf, ring.x_offset, 1usize << vars)
            })
            .collect();
        let n_patterns = self.patterns.len();
        let mut gs = primitives::uninit_vec::<F128>((1 << (self.lane_vars - self.low_vars)) * n_patterns);
        parallel::chunks_mut(&mut gs, n_patterns.max(1), |h, row| {
            for (g, pattern) in row.iter_mut().zip(&self.patterns) {
                g.write(pattern.claims.iter().map(|&c| a[c] * self.gamma(c)[h]).sum());
            }
        });
        let gs = unsafe { assume_init_vec(gs) };
        let mut b = primitives::uninit_vec::<F128>(1 << self.lane_vars);
        parallel::chunks_mut(&mut b, block, |h, out| {
            let live = || {
                self.patterns
                    .iter()
                    .zip(&gs[h * n_patterns..][..n_patterns])
                    .filter(|(_, g)| **g != F128::ZERO)
            };
            for (k, o) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let products = live().map(|(pattern, &g)| pattern.low.table[k].mul_unreduced(F128x8::splat(g)));
                *o = products
                    .reduce(|acc, p| acc ^ p)
                    .map_or([F128::ZERO; 8], |acc| acc.reduce_lanes().to_array())
                    .map(MaybeUninit::new);
            }
            let out = unsafe { out.assume_init_mut() };
            for (rw, eq_lo, eq_hi, bf, offset, len) in &rings {
                let (lo, hi) = ((h * block).max(*offset), ((h + 1) * block).min(offset + len));
                if lo < hi {
                    rw.add_chunk(lo - offset, &mut out[lo - h * block..hi - h * block], eq_lo, eq_hi, bf);
                }
            }
        });
        unsafe { assume_init_vec(b) }
    }
}

// ============================================================================
// Novel-basis `X` Multiplication (`xmul`)
// ============================================================================

fn xmul_constants() -> &'static [F64; 64] {
    static A: OnceLock<[F64; 64]> = OnceLock::new();
    A.get_or_init(|| {
        let roots = eval_sk_at_vks(63);
        let mut a = [F64::ONE; 64];
        for t in 1..64 {
            a[t] = a[t - 1] * roots[t] * roots[t - 1].square().inv();
        }
        a
    })
}

trait Coef: Copy + Send + Sync + std::ops::Add<Output = Self> {
    const ZERO: Self;
    fn scale(self, k: F64) -> Self;
}

impl Coef for F64 {
    const ZERO: Self = F64::ZERO;
    #[inline(always)]
    fn scale(self, k: F64) -> Self {
        self * k
    }
}

impl Coef for F128 {
    const ZERO: Self = F128::ZERO;
    #[inline(always)]
    fn scale(self, k: F64) -> Self {
        self.mul_base(k)
    }
}

#[inline(always)]
fn s0_at<T: Coef>(block: &[T], q: usize, first: usize, outside: impl Fn(usize) -> T) -> (T, usize) {
    match (q, first) {
        (0, 0) => (T::ZERO, 0),
        (0, _) => {
            let t = first.trailing_zeros() as usize;
            let far = (1usize << t) - 1;
            (
                outside(first - 1) + block.get(far).copied().unwrap_or_else(|| outside(first + far)),
                t,
            )
        }
        _ => {
            let t = 3 + q.trailing_zeros() as usize;
            (block[8 * q - 1] + block[8 * q + (1 << t) - 1], t)
        }
    }
}

/// Direct AVX-512 `mul_x_block` for `F64`: **1 `VPCLMULQDQ`** per 8 elements (odd lanes have
/// `a[0] == F64::ONE` -> blended directly without multiplication!).
fn mul_x_block_f64(block: &[F64], first: usize, outside: impl Fn(usize) -> F64, out: &mut [F64]) {
    use primitives::field::gf2_64x2::x86_64::reduce_halves512;
    let a = xmul_constants();
    unsafe {
        let zero = _mm512_setzero_si512();
        let idx_sa = _mm512_setr_epi64(0, 0, 1, 2, 3, 4, 5, 6);
        let idx_sb = _mm512_setr_epi64(0, 1, 3, 3, 7, 5, 7, 7);
        let kv_base = _mm512_setr_epi64(0, 0, a[1].0 as i64, 0, a[2].0 as i64, 0, a[1].0 as i64, 0);
        let b8 = block.as_chunks::<8>().0;
        for (q, dst) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let (s0, t0) = s0_at(block, q, first, &outside);
            let fv = _mm512_loadu_si512(b8[q].as_ptr().cast());
            let sf_raw = _mm512_xor_si512(
                _mm512_permutexvar_epi64(idx_sa, fv),
                _mm512_permutexvar_epi64(idx_sb, fv),
            );
            let sfv = _mm512_mask_set1_epi64(sf_raw, 1, s0.0 as i64);
            let kv = _mm512_mask_set1_epi64(kv_base, 1, a[t0].0 as i64);
            let p_even = _mm512_clmulepi64_epi128::<0x00>(sfv, kv);
            let red = reduce_halves512(p_even, zero);
            let res = _mm512_mask_blend_epi64(0xAA, red, sfv);
            _mm512_storeu_si512(dst.as_mut_ptr().cast(), res);
        }
    }
}

/// Direct AVX-512 `mul_x_block` for `F128`: **2 `VPCLMULQDQ` + 1 `reduce_halves512`** per 8 elements
/// (halving both CLMULs and reductions by skipping odd lanes where `a[0] == F64::ONE`!).
fn mul_x_block_f128(block: &[F128], first: usize, outside: impl Fn(usize) -> F128, out: &mut [F128]) {
    use primitives::field::gf2_64x2::x86_64::reduce_halves512;
    let a = xmul_constants();
    unsafe {
        let idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let idx_odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        let idx_sa = _mm512_setr_epi64(0, 0, 1, 2, 3, 4, 5, 6);
        let idx_sb = _mm512_setr_epi64(0, 1, 3, 3, 7, 5, 7, 7);
        let idx_odds = _mm512_setr_epi64(1, 9, 3, 11, 5, 13, 7, 15);
        let idx_0123 = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
        let idx_4567 = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
        let kv_base = _mm512_setr_epi64(0, 0, a[1].0 as i64, 0, a[2].0 as i64, 0, a[1].0 as i64, 0);
        let b8 = block.as_chunks::<8>().0;
        for (q, dst) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let (s0, t0) = s0_at(block, q, first, &outside);
            let fp = b8[q].as_ptr().cast::<u64>();
            let fv0 = _mm512_loadu_si512(fp.cast());
            let fv1 = _mm512_loadu_si512(fp.add(8).cast());
            let f_lo = _mm512_permutex2var_epi64(fv0, idx_even, fv1);
            let f_hi = _mm512_permutex2var_epi64(fv0, idx_odd, fv1);
            let sf_lo = _mm512_mask_set1_epi64(
                _mm512_xor_si512(
                    _mm512_permutexvar_epi64(idx_sa, f_lo),
                    _mm512_permutexvar_epi64(idx_sb, f_lo),
                ),
                1,
                s0.c0 as i64,
            );
            let sf_hi = _mm512_mask_set1_epi64(
                _mm512_xor_si512(
                    _mm512_permutexvar_epi64(idx_sa, f_hi),
                    _mm512_permutexvar_epi64(idx_sb, f_hi),
                ),
                1,
                s0.c1 as i64,
            );
            let kv = _mm512_mask_set1_epi64(kv_base, 1, a[t0].0 as i64);
            let p_lo = _mm512_clmulepi64_epi128::<0x00>(sf_lo, kv);
            let p_hi = _mm512_clmulepi64_epi128::<0x00>(sf_hi, kv);
            let evens = reduce_halves512(p_lo, p_hi);
            let odds = _mm512_permutex2var_epi64(sf_lo, idx_odds, sf_hi);
            let dp = dst.as_mut_ptr().cast::<u64>();
            _mm512_storeu_si512(dp.cast(), _mm512_permutex2var_epi64(evens, idx_0123, odds));
            _mm512_storeu_si512(dp.add(8).cast(), _mm512_permutex2var_epi64(evens, idx_4567, odds));
        }
    }
}

#[inline(always)]
fn x_at<T: Coef>(h: &[T], c: usize) -> T {
    if c == 0 {
        return T::ZERO;
    }
    let prev = h.get(c - 1).copied().unwrap_or(T::ZERO);
    if c & 1 == 1 {
        prev + h.get(c).copied().unwrap_or(T::ZERO)
    } else {
        let far = h.get(c + (1 << c.trailing_zeros()) - 1).copied().unwrap_or(T::ZERO);
        (prev + far).scale(xmul_constants()[c.trailing_zeros() as usize])
    }
}

fn mul_x_strided<'o, T: Coef>(
    h: &[T],
    stride: usize,
    step: usize,
    first: usize,
    out: &'o mut [MaybeUninit<T>],
) -> &'o mut [T] {
    let width = stride / step;
    let a = xmul_constants();
    let get = |c: usize, m: usize| h.get(c * stride + m * step).copied().unwrap_or(T::ZERO);
    for (i, col) in out.chunks_exact_mut(width).enumerate() {
        let c = first + i;
        if c == 0 {
            col.fill(MaybeUninit::new(T::ZERO));
        } else if c & 1 == 1 {
            for (m, o) in col.iter_mut().enumerate() {
                o.write(get(c - 1, m) + get(c, m));
            }
        } else {
            let tz = c.trailing_zeros() as usize;
            let (ac, far) = (a[tz], c + (1 << tz) - 1);
            for (m, o) in col.iter_mut().enumerate() {
                o.write((get(c - 1, m) + get(far, m)).scale(ac));
            }
        }
    }
    unsafe { out.assume_init_mut() }
}

// ============================================================================
// Turbo Level-0 `LaneRoundsTurbo` (50 lanes + THP + Vectorized `folded.block`)
// ============================================================================

#[derive(Clone, Copy)]
struct FoldChallenges {
    alpha: F128,
    beta: F128,
}

impl FoldChallenges {
    #[inline]
    fn fold_at(&self, f: F128, g: F128, x: F64) -> F128 {
        g + (self.alpha + self.beta.mul_base(x)) * f
    }
}

fn fold_round(ps: &mut ProverState, table: &[F128; 4]) -> FoldChallenges {
    ps.add_scalars(table);
    ps.grind(FOLD_GRINDING_BITS);
    FoldChallenges {
        alpha: ps.sample(),
        beta: ps.sample(),
    }
}

fn fold_row_vals(row: impl IntoIterator<Item = F128>, rounds: &[FoldChallenges], x: F64) -> F128 {
    let mut vals: Vec<F128> = row.into_iter().collect();
    for ch in rounds {
        let half = vals.len() / 2;
        for i in 0..half {
            vals[i] = ch.fold_at(vals[2 * i], vals[2 * i + 1], x);
        }
        vals.truncate(half);
    }
    vals[0]
}

fn dot_sparse(a: &[F128], p: &[F128]) -> F128 {
    a.iter()
        .zip(p)
        .filter(|(a, _)| !a.is_zero())
        .map(|(&a, &p)| a * p)
        .sum()
}

fn outside<T: Copy + Default>(lane: &[T]) -> impl Fn(usize) -> T + '_ {
    |c| lane.get(c).copied().unwrap_or_default()
}

enum Pairs {
    Stack,
    Stored { f: Vec<F128>, g: Vec<F128>, len: usize },
}

struct Folded<'a> {
    pairs: &'a Pairs,
    stack: &'a [F64],
    lane_block: usize,
    n_stack: usize,
    ch: FoldChallenges,
    cx: [F128; 64],
}

impl Folded<'_> {
    fn count(&self) -> usize {
        match self.pairs {
            Pairs::Stack => self.n_stack.div_ceil(2),
            Pairs::Stored { f, len, .. } => f.len() / len,
        }
    }

    fn len(&self) -> usize {
        1 + match self.pairs {
            Pairs::Stack => self.lane_block,
            Pairs::Stored { len, .. } => *len,
        }
    }

    fn stack_lane(&self, l: usize) -> Option<&[F64]> {
        (l < self.n_stack).then(|| &self.stack[l * self.lane_block..(l + 1) * self.lane_block])
    }

    fn at(&self, i: usize, c: usize) -> F128 {
        let FoldChallenges { alpha, beta } = self.ch;
        match self.pairs {
            Pairs::Stack => self.stack_lane(2 * i).map_or(F128::ZERO, |f| {
                let g = self.stack_lane(2 * i + 1).map_or(F64::ZERO, |g| outside(g)(c));
                F128::from(g) + alpha.mul_base(outside(f)(c)) + beta.mul_base(x_at(f, c))
            }),
            Pairs::Stored { f, g, len } => match (f.get(i * len..(i + 1) * len), g.get(i * len..(i + 1) * len)) {
                (Some(f), Some(g)) => outside(g)(c) + alpha * outside(f)(c) + beta * x_at(f, c),
                _ => F128::ZERO,
            },
        }
    }

    /// Direct AVX-512 `folded.block` with precomputed constant `cx` ZMMs (lane-0 masked update)
    /// and direct interleaved stores (ZERO `cx_arr` deinterleaves or stack array copies!).
    fn block<'o>(&self, i: usize, first: usize, out: &'o mut [MaybeUninit<F128>]) -> &'o mut [F128] {
        use primitives::field::gf2_64x2::x86_64::reduce_halves512;
        let n = out.len();
        let alpha = self.ch.alpha;
        let eights = out.as_chunks_mut::<8>().0;
        match self.pairs {
            Pairs::Stack => {
                let f = self.stack_lane(2 * i).expect("first lane");
                let g = self
                    .stack_lane(2 * i + 1)
                    .map(|g| g[first..first + n].as_chunks::<8>().0);
                let (fb, f8) = (&f[first..first + n], f[first..first + n].as_chunks::<8>().0);
                unsafe {
                    let a0 = _mm512_set1_epi64(alpha.c0 as i64);
                    let a1 = _mm512_set1_epi64(alpha.c1 as i64);
                    let cx_base_lo = _mm512_setr_epi64(
                        0,
                        self.cx[0].c0 as i64,
                        self.cx[1].c0 as i64,
                        self.cx[0].c0 as i64,
                        self.cx[2].c0 as i64,
                        self.cx[0].c0 as i64,
                        self.cx[1].c0 as i64,
                        self.cx[0].c0 as i64,
                    );
                    let cx_base_hi = _mm512_setr_epi64(
                        0,
                        self.cx[0].c1 as i64,
                        self.cx[1].c1 as i64,
                        self.cx[0].c1 as i64,
                        self.cx[2].c1 as i64,
                        self.cx[0].c1 as i64,
                        self.cx[1].c1 as i64,
                        self.cx[0].c1 as i64,
                    );
                    let idx_lo = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
                    let idx_hi = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
                    let idx_sa = _mm512_setr_epi64(0, 0, 1, 2, 3, 4, 5, 6);
                    let idx_sb = _mm512_setr_epi64(0, 1, 3, 3, 7, 5, 7, 7);
                    if let Some(g8) = g {
                        for (q, o) in eights.iter_mut().enumerate() {
                            let (s0, t0) = s0_at(fb, q, first, outside(f));
                            let fv = _mm512_loadu_si512(f8[q].as_ptr().cast());
                            let sf_raw = _mm512_xor_si512(
                                _mm512_permutexvar_epi64(idx_sa, fv),
                                _mm512_permutexvar_epi64(idx_sb, fv),
                            );
                            let sfv = _mm512_mask_set1_epi64(sf_raw, 1, s0.0 as i64);
                            let gv = _mm512_loadu_si512(g8[q].as_ptr().cast());
                            let cxl = _mm512_mask_set1_epi64(cx_base_lo, 1, self.cx[t0].c0 as i64);
                            let cxh = _mm512_mask_set1_epi64(cx_base_hi, 1, self.cx[t0].c1 as i64);
                            let lo_e = _mm512_xor_si512(
                                _mm512_clmulepi64_epi128::<0x00>(a0, fv),
                                _mm512_clmulepi64_epi128::<0x00>(cxl, sfv),
                            );
                            let lo_o = _mm512_xor_si512(
                                _mm512_clmulepi64_epi128::<0x11>(a0, fv),
                                _mm512_clmulepi64_epi128::<0x11>(cxl, sfv),
                            );
                            let hi_e = _mm512_xor_si512(
                                _mm512_clmulepi64_epi128::<0x00>(a1, fv),
                                _mm512_clmulepi64_epi128::<0x00>(cxh, sfv),
                            );
                            let hi_o = _mm512_xor_si512(
                                _mm512_clmulepi64_epi128::<0x11>(a1, fv),
                                _mm512_clmulepi64_epi128::<0x11>(cxh, sfv),
                            );
                            let r0 = _mm512_xor_si512(reduce_halves512(lo_e, lo_o), gv);
                            let r1 = reduce_halves512(hi_e, hi_o);
                            let dst = o.as_mut_ptr().cast::<u64>();
                            _mm512_storeu_si512(dst.cast(), _mm512_permutex2var_epi64(r0, idx_lo, r1));
                            _mm512_storeu_si512(dst.add(8).cast(), _mm512_permutex2var_epi64(r0, idx_hi, r1));
                        }
                    } else {
                        for (q, o) in eights.iter_mut().enumerate() {
                            let (s0, t0) = s0_at(fb, q, first, outside(f));
                            let fv = _mm512_loadu_si512(f8[q].as_ptr().cast());
                            let sf_raw = _mm512_xor_si512(
                                _mm512_permutexvar_epi64(idx_sa, fv),
                                _mm512_permutexvar_epi64(idx_sb, fv),
                            );
                            let sfv = _mm512_mask_set1_epi64(sf_raw, 1, s0.0 as i64);
                            let cxl = _mm512_mask_set1_epi64(cx_base_lo, 1, self.cx[t0].c0 as i64);
                            let cxh = _mm512_mask_set1_epi64(cx_base_hi, 1, self.cx[t0].c1 as i64);
                            let lo_e = _mm512_xor_si512(
                                _mm512_clmulepi64_epi128::<0x00>(a0, fv),
                                _mm512_clmulepi64_epi128::<0x00>(cxl, sfv),
                            );
                            let lo_o = _mm512_xor_si512(
                                _mm512_clmulepi64_epi128::<0x11>(a0, fv),
                                _mm512_clmulepi64_epi128::<0x11>(cxl, sfv),
                            );
                            let hi_e = _mm512_xor_si512(
                                _mm512_clmulepi64_epi128::<0x00>(a1, fv),
                                _mm512_clmulepi64_epi128::<0x00>(cxh, sfv),
                            );
                            let hi_o = _mm512_xor_si512(
                                _mm512_clmulepi64_epi128::<0x11>(a1, fv),
                                _mm512_clmulepi64_epi128::<0x11>(cxh, sfv),
                            );
                            let r0 = reduce_halves512(lo_e, lo_o);
                            let r1 = reduce_halves512(hi_e, hi_o);
                            let dst = o.as_mut_ptr().cast::<u64>();
                            _mm512_storeu_si512(dst.cast(), _mm512_permutex2var_epi64(r0, idx_lo, r1));
                            _mm512_storeu_si512(dst.add(8).cast(), _mm512_permutex2var_epi64(r0, idx_hi, r1));
                        }
                    }
                }
            }
            Pairs::Stored { f, g, len } => {
                use primitives::field::gf2_64x2::x86_64::times_x512;
                let (f, g) = (&f[i * len..(i + 1) * len], &g[i * len..(i + 1) * len]);
                let fb = &f[first..first + n];
                let (f8, g8) = (fb.as_chunks::<8>().0, g[first..first + n].as_chunks::<8>().0);
                unsafe {
                    let a0 = _mm512_set1_epi64(alpha.c0 as i64);
                    let a1 = _mm512_set1_epi64(alpha.c1 as i64);
                    let a01 = _mm512_set1_epi64((alpha.c0 ^ alpha.c1) as i64);
                    let cx_base_lo = _mm512_setr_epi64(
                        0,
                        self.cx[0].c0 as i64,
                        self.cx[1].c0 as i64,
                        self.cx[0].c0 as i64,
                        self.cx[2].c0 as i64,
                        self.cx[0].c0 as i64,
                        self.cx[1].c0 as i64,
                        self.cx[0].c0 as i64,
                    );
                    let cx_base_hi = _mm512_setr_epi64(
                        0,
                        self.cx[0].c1 as i64,
                        self.cx[1].c1 as i64,
                        self.cx[0].c1 as i64,
                        self.cx[2].c1 as i64,
                        self.cx[0].c1 as i64,
                        self.cx[1].c1 as i64,
                        self.cx[0].c1 as i64,
                    );
                    let cx_base_s = _mm512_xor_si512(cx_base_lo, cx_base_hi);
                    let idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
                    let idx_odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
                    let idx_lo = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
                    let idx_hi = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
                    let idx_sa = _mm512_setr_epi64(0, 0, 1, 2, 3, 4, 5, 6);
                    let idx_sb = _mm512_setr_epi64(0, 1, 3, 3, 7, 5, 7, 7);
                    for (q, o) in eights.iter_mut().enumerate() {
                        let (s0, t0) = s0_at(fb, q, first, outside(f));
                        let fp = f8[q].as_ptr().cast::<u64>();
                        let fv0 = _mm512_loadu_si512(fp.cast());
                        let fv1 = _mm512_loadu_si512(fp.add(8).cast());
                        let f_lo = _mm512_permutex2var_epi64(fv0, idx_even, fv1);
                        let f_hi = _mm512_permutex2var_epi64(fv0, idx_odd, fv1);
                        let f_s = _mm512_xor_si512(f_lo, f_hi);

                        let sf_lo_raw = _mm512_xor_si512(
                            _mm512_permutexvar_epi64(idx_sa, f_lo),
                            _mm512_permutexvar_epi64(idx_sb, f_lo),
                        );
                        let sf_hi_raw = _mm512_xor_si512(
                            _mm512_permutexvar_epi64(idx_sa, f_hi),
                            _mm512_permutexvar_epi64(idx_sb, f_hi),
                        );
                        let sf_lo = _mm512_mask_set1_epi64(sf_lo_raw, 1, s0.c0 as i64);
                        let sf_hi = _mm512_mask_set1_epi64(sf_hi_raw, 1, s0.c1 as i64);
                        let sf_s = _mm512_xor_si512(sf_lo, sf_hi);

                        let c0 = self.cx[t0].c0;
                        let c1 = self.cx[t0].c1;
                        let cxl = _mm512_mask_set1_epi64(cx_base_lo, 1, c0 as i64);
                        let cxh = _mm512_mask_set1_epi64(cx_base_hi, 1, c1 as i64);
                        let cxs = _mm512_mask_set1_epi64(cx_base_s, 1, (c0 ^ c1) as i64);

                        let p0_e = _mm512_xor_si512(
                            _mm512_clmulepi64_epi128::<0x00>(a0, f_lo),
                            _mm512_clmulepi64_epi128::<0x00>(cxl, sf_lo),
                        );
                        let p0_o = _mm512_xor_si512(
                            _mm512_clmulepi64_epi128::<0x11>(a0, f_lo),
                            _mm512_clmulepi64_epi128::<0x11>(cxl, sf_lo),
                        );
                        let p1_e = _mm512_xor_si512(
                            _mm512_clmulepi64_epi128::<0x00>(a1, f_hi),
                            _mm512_clmulepi64_epi128::<0x00>(cxh, sf_hi),
                        );
                        let p1_o = _mm512_xor_si512(
                            _mm512_clmulepi64_epi128::<0x11>(a1, f_hi),
                            _mm512_clmulepi64_epi128::<0x11>(cxh, sf_hi),
                        );
                        let pm_e = _mm512_xor_si512(
                            _mm512_clmulepi64_epi128::<0x00>(a01, f_s),
                            _mm512_clmulepi64_epi128::<0x00>(cxs, sf_s),
                        );
                        let pm_o = _mm512_xor_si512(
                            _mm512_clmulepi64_epi128::<0x11>(a01, f_s),
                            _mm512_clmulepi64_epi128::<0x11>(cxs, sf_s),
                        );

                        let d0_e = _mm512_xor_si512(p0_e, p1_e);
                        let d0_o = _mm512_xor_si512(p0_o, p1_o);
                        let d1_e = _mm512_ternarylogic_epi64::<0x96>(pm_e, d0_e, times_x512(p1_e));
                        let d1_o = _mm512_ternarylogic_epi64::<0x96>(pm_o, d0_o, times_x512(p1_o));

                        let r0 = reduce_halves512(d0_e, d0_o);
                        let r1 = reduce_halves512(d1_e, d1_o);

                        let gp = g8[q].as_ptr().cast::<u64>();
                        let gv0 = _mm512_loadu_si512(gp.cast());
                        let gv1 = _mm512_loadu_si512(gp.add(8).cast());
                        let dst = o.as_mut_ptr().cast::<u64>();
                        _mm512_storeu_si512(
                            dst.cast(),
                            _mm512_xor_si512(gv0, _mm512_permutex2var_epi64(r0, idx_lo, r1)),
                        );
                        _mm512_storeu_si512(
                            dst.add(8).cast(),
                            _mm512_xor_si512(gv1, _mm512_permutex2var_epi64(r0, idx_hi, r1)),
                        );
                    }
                }
            }
        }
        unsafe { out.assume_init_mut() }
    }
}

struct LaneRoundsTurbo {
    stack: Vec<F64>,
    lane_block: usize,
    n_stack: usize,
    terms: Terms,
    n_terms: usize,
    n_lanes: usize,
    a: Vec<F128>,
    p: Vec<F128>,
    folded: Option<(Pairs, FoldChallenges)>,
    pending: Option<(Vec<F128>, Pairs)>,
    round: usize,
}

/// Thread-local L2-hot scratch for `LaneRoundsTurbo::write_pairs`, avoiding ~250 MiB of per-round
/// heap allocation & zero-initialization across parallel tasks!
struct WritePairsScratch {
    sa: Vec<MaybeUninit<F128>>,
    sb: Vec<MaybeUninit<F128>>,
    xf: Vec<F128>,
    zeros: Vec<F128>,
}

impl WritePairsScratch {
    fn new() -> Self {
        Self {
            sa: Vec::new(),
            sb: Vec::new(),
            xf: Vec::new(),
            zeros: Vec::new(),
        }
    }

    fn prepare(&mut self, block: usize, need_zeros: bool) {
        if self.sa.len() < block {
            self.sa.resize(block, MaybeUninit::uninit());
            self.sb.resize(block, MaybeUninit::uninit());
            self.xf.resize(block, F128::ZERO);
        }
        if need_zeros && self.zeros.len() < block {
            self.zeros.resize(block, F128::ZERO);
        }
    }
}

thread_local! {
    static TLS_WRITE_PAIRS: RefCell<WritePairsScratch> = RefCell::new(WritePairsScratch::new());
}

/// Vectorized AVX-512 `[lo, hi]` deinterleave of `F128` slices into two `F64` slices (`8 × F128` per iter).
#[inline(always)]
fn unpack_f128_limbs_avx512(values: &[F128], lo_out: &mut [F64], hi_out: &mut [F64]) {
    let n = values.len();
    debug_assert!(lo_out.len() >= n && hi_out.len() >= n);
    let mut i = 0usize;
    unsafe {
        let idx_lo = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let idx_hi = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        let src = values.as_ptr().cast::<u64>();
        let d_lo = lo_out.as_mut_ptr().cast::<u64>();
        let d_hi = hi_out.as_mut_ptr().cast::<u64>();
        while i + 8 <= n {
            let v0 = _mm512_loadu_si512(src.add(2 * i).cast());
            let v1 = _mm512_loadu_si512(src.add(2 * i + 8).cast());
            let lo = _mm512_permutex2var_epi64(v0, idx_lo, v1);
            let hi = _mm512_permutex2var_epi64(v0, idx_hi, v1);
            _mm512_storeu_si512(d_lo.add(i).cast(), lo);
            _mm512_storeu_si512(d_hi.add(i).cast(), hi);
            i += 8;
        }
    }
    while i < n {
        let [l, h] = values[i].to_limbs();
        lo_out[i] = F64(l);
        hi_out[i] = F64(h);
        i += 1;
    }
}

impl LaneRoundsTurbo {
    fn new(stack: Vec<F64>, a: Vec<F128>, n_terms: usize, terms: Terms, lane_block: usize) -> Self {
        let n_lanes = stack.len() / lane_block;
        Self {
            stack,
            lane_block,
            n_stack: n_lanes,
            terms,
            n_terms,
            n_lanes,
            a,
            p: Vec::new(),
            folded: None,
            pending: None,
            round: 0,
        }
    }

    fn row<'a>(&self, t: &'a [F128], l: usize) -> Option<&'a [F128]> {
        t.get(l * self.n_terms..(l + 1) * self.n_terms)
    }

    fn view<'a>(&'a self, pairs: &'a Pairs, ch: FoldChallenges) -> Folded<'a> {
        Folded {
            pairs,
            stack: &self.stack,
            lane_block: self.lane_block,
            n_stack: self.n_stack,
            ch,
            cx: xmul_constants().map(|a| ch.beta.mul_base(a)),
        }
    }

    fn project_stack(&mut self, needs: &[bool]) -> Vec<F128> {
        let (nt, n, lb) = (self.n_terms, self.n_lanes, self.lane_block);
        let (stack, terms) = (&self.stack, &mut self.terms);
        let low = terms.low_vars;
        let compute_reps = low == LOW_VARS;
        let n_blocks = 1usize << (terms.lane_vars - low);
        let mut reps_buf = if compute_reps { vec![false; n * n_blocks] } else { Vec::new() };
        let reps_ptr = parallel::SendPtr(reps_buf.as_mut_ptr());
        let rows = terms.project_rows(
            n,
            2,
            |l, _| &needs[l / 2 * nt..][..nt],
            |l, blocks, feed| {
                let lane = &stack[l * lb..(l + 1) * lb];
                let lane_u64 = primitives::cast_slice::<F64, u64>(lane);
                let mut scratch = (l % 2 == 0).then(|| (vec![F64::ZERO; SWEEP << low], [false; SWEEP]));
                let mut sweep_reps = [false; SWEEP];
                let mut last = None;
                for start in blocks.clone().step_by(SWEEP) {
                    let sweep = start..(start + SWEEP).min(blocks.end);
                    let slen = sweep.len();
                    let words = (sweep.start << low)..(sweep.end << low);
                    if compute_reps {
                        let out_reps = unsafe { reps_ptr.slice(l * n_blocks + sweep.start, slen) };
                        for (k, b) in sweep.clone().enumerate() {
                            let is_rep = b > 0
                                && lane_u64[b << low..(b + 1) << low]
                                    == lane_u64[(b - 1) << low..b << low];
                            sweep_reps[k] = is_rep;
                            out_reps[k] = is_rep;
                        }
                    }
                    let cur_reps = if compute_reps { &sweep_reps[..slen] } else { &[] };
                    feed(0, start, &lane[words.clone()], cur_reps);
                    let Some((x, x_tags)) = scratch.as_mut() else {
                        continue;
                    };
                    for (k, b) in sweep.clone().enumerate() {
                        let (first, out) = (b << low, &mut x[k << low..(k + 1) << low]);
                        mul_x_block_f64(&lane[first..first + out.len()], first, outside(lane), out);
                        x_tags[k] = last == Some(out[0]) && cur_reps.get(k) == Some(&true);
                        last = Some(out[0]);
                    }
                    feed(1, start, &x[..words.len()], &x_tags[..slen]);
                }
            },
        );
        terms.repeats = reps_buf;
        self.p = rows.chunks_exact(nt).step_by(2).flatten().copied().collect();
        rows.chunks_exact(nt).skip(1).step_by(4).flatten().copied().collect()
    }

    fn write_pairs(
        &self,
        folded: &Folded,
        needs: &[bool],
        fresh: &[bool],
        f_reuse: &mut Option<Vec<MaybeUninit<F128>>>,
        g_reuse: &mut Option<Vec<MaybeUninit<F128>>>,
    ) -> (Pairs, Vec<F128>, Vec<(usize, F128)>) {
        let (nt, lb, terms) = (self.n_terms, self.lane_block, &self.terms);
        let (count, len) = (folded.count(), folded.len());
        let n_pairs = count.div_ceil(2);
        let (low, block) = (terms.low_vars, 1usize << terms.low_vars);
        let (group, head) = (1usize << (self.round - 1), self.round);
        // THP-backed `f, g` buffers (reused across ping-pong rounds & across proofs!); temporal when <= 32 MiB.
        let (mut f, mut g) = (
            take_or_alloc_huge::<F128>(f_reuse, n_pairs * len),
            take_or_alloc_huge::<F128>(g_reuse, n_pairs * len),
        );
        let use_stream = 2 * n_pairs * len * std::mem::size_of::<F128>() > (32 << 20);
        let (fp, gp) = (parallel::SendPtr(f.as_mut_ptr()), parallel::SendPtr(g.as_mut_ptr()));
        const F128_SLOTS: usize = 3;
        let live = |m: usize, slot: usize| match slot {
            0 => &needs[m * nt..][..nt],
            1 => &fresh[2 * m * nt..][..nt],
            _ => &fresh[(2 * m + 1) * nt..][..nt],
        };
        let rows = terms.project_rows_f128(n_pairs, F128_SLOTS, live, |m, blocks, feed| {
            let stream = use_stream.then(Stream::new);
            let active = [0, 1, 2].map(|slot| live(m, slot).contains(&true));
            let need_zeros = 2 * m + 1 >= count;
            TLS_WRITE_PAIRS.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.prepare(block, need_zeros);
                let stacked = 2 * m * group..((2 * m + 1) * group).min(self.n_stack);
                let repeats = |b: usize| {
                    head <= HEAD
                        && stacked
                            .clone()
                            .all(|l| terms.lane_repeats(l, b..b + 1).first() == Some(&true))
                };
                let mut last: Option<(F128, [F128; HEAD])> = None;
                for b in blocks {
                    let first = b << low;
                    let WritePairsScratch { sa, sb, xf, zeros } = &mut *sc;
                    let pa = folded.block(2 * m, first, &mut sa[..block]);
                    let pb: &[F128] = if need_zeros {
                        &zeros[..block]
                    } else {
                        folded.block(2 * m + 1, first, &mut sb[..block])
                    };
                    unsafe {
                        let fd = fp.slice(m * len + first, block);
                        let gd = gp.slice(m * len + first, block);
                        if let Some(ref st) = stream {
                            st.copy(fd, pa);
                            st.copy(gd, pb);
                        } else {
                            fd.write_copy_of_slice(pa);
                            gd.write_copy_of_slice(pb);
                        }
                    }
                    if active[0] {
                        let out_fn = |c: usize| match last {
                            Some((before, _)) if c + 1 == first => before,
                            _ => folded.at(2 * m, c),
                        };
                        mul_x_block_f128(pa, first, out_fn, &mut xf[..block]);
                        let words: [F128; HEAD] = xf[..HEAD].try_into().unwrap();
                        let is_rep = last.is_some_and(|(_, w)| w == words) && repeats(b);
                        last = Some((pa[block - 1], words));
                        feed(0, b, &xf[..block], is_rep);
                    }
                    if active[1] {
                        feed(1, b, pa, false);
                    }
                    if active[2] {
                        feed(2, b, pb, false);
                    }
                }
            });
        });
        for m in 0..n_pairs {
            for c in lb..len {
                f[m * len + c].write(folded.at(2 * m, c));
                g[m * len + c].write(folded.at(2 * m + 1, c));
            }
        }
        let (f, g) = unsafe { (assume_init_vec(f), assume_init_vec(g)) };
        let pxf = (0..n_pairs * nt)
            .map(|i| rows[(i / nt * F128_SLOTS) * nt + (i % nt)])
            .collect();
        let own = (0..fresh.len())
            .filter(|&i| fresh[i])
            .map(|i| {
                let (l, t) = (i / nt, i % nt);
                (i, rows[(l / 2 * F128_SLOTS + 1 + (l % 2)) * nt + t])
            })
            .collect();
        (Pairs::Stored { f, g, len }, pxf, own)
    }

    fn table(&mut self, keep_stack: bool, ws: &mut PcsWorkspace) -> [F128; 4] {
        let (nt, n_pairs) = (self.n_terms, self.n_lanes.div_ceil(2));
        self.round += 1;
        let weighs = |l: usize, t: usize| self.a.get(l * nt + t).is_some_and(|a| !a.is_zero());
        let needs: Vec<bool> = (0..n_pairs * nt)
            .map(|i| {
                let (m, t) = (i / nt, i % nt);
                weighs(2 * m, t) || weighs(2 * m + 1, t)
            })
            .collect();
        let (pairs, pxf) = match self.folded.take() {
            None => (Pairs::Stack, self.project_stack(&needs)),
            Some((pairs, ch)) => {
                let fresh: Vec<bool> = (0..2 * n_pairs * nt)
                    .map(|i| {
                        let (l, t) = (i / nt, i % nt);
                        l < self.n_lanes && needs[l / 2 * nt + t] && !weighs(l, t)
                    })
                    .collect();
                let ping = self.round & 1;
                let (written, pxf, own) = self.write_pairs(
                    &self.view(&pairs, ch),
                    &needs,
                    &fresh,
                    &mut ws.pair_f[ping],
                    &mut ws.pair_g[ping],
                );
                for (i, v) in own {
                    self.p[i] = v;
                }
                match pairs {
                    Pairs::Stack => {
                        if !keep_stack {
                            let old_stack = std::mem::take(&mut self.stack);
                            ws.stack_buf = Some(into_uninit_vec(old_stack));
                        }
                    }
                    Pairs::Stored { f, g, .. } => {
                        let pong = ping ^ 1;
                        if ws.pair_f[pong].as_ref().is_none_or(|b| f.capacity() > b.capacity()) {
                            ws.pair_f[pong] = Some(into_uninit_vec(f));
                        }
                        if ws.pair_g[pong].as_ref().is_none_or(|b| g.capacity() > b.capacity()) {
                            ws.pair_g[pong] = Some(into_uninit_vec(g));
                        }
                    }
                }
                (written, pxf)
            }
        };
        let zero = vec![F128::ZERO; nt];
        let mut table = [F128::ZERO; 4];
        for m in 0..n_pairs {
            let f = self.row(&self.p, 2 * m).unwrap();
            let g = self.row(&self.p, 2 * m + 1).unwrap_or(&zero);
            let a0 = self.row(&self.a, 2 * m).unwrap();
            let a1 = self.row(&self.a, 2 * m + 1).unwrap_or(&zero);
            let xf = &pxf[m * nt..][..nt];
            for (s, v) in table.iter_mut().zip([
                dot_sparse(a0, g),
                dot_sparse(a0, f) + dot_sparse(a1, f),
                dot_sparse(a0, xf),
                dot_sparse(a1, xf),
            ]) {
                *s += v;
            }
        }
        self.pending = Some((pxf, pairs));
        table
    }

    fn fold(&mut self, ch: &FoldChallenges) {
        let (pxf, pairs) = self.pending.take().unwrap();
        let (nt, n_pairs) = (self.n_terms, self.n_lanes.div_ceil(2));
        let FoldChallenges { alpha, beta } = *ch;
        self.a = (0..(self.a.len() / nt).div_ceil(2) * nt)
            .map(|i| {
                let (m, t) = (i / nt, i % nt);
                let a1 = self.a.get((2 * m + 1) * nt + t).copied().unwrap_or(F128::ZERO);
                interp(self.a[2 * m * nt + t], a1, alpha)
            })
            .collect();
        let zero = vec![F128::ZERO; nt];
        let mut p = Vec::with_capacity(n_pairs * nt);
        for (m, xf) in pxf.chunks_exact(nt).enumerate() {
            let f = self.row(&self.p, 2 * m).unwrap();
            let g = self.row(&self.p, 2 * m + 1).unwrap_or(&zero);
            p.extend(f.iter().zip(g).zip(xf).map(|((&f, &g), &xf)| g + alpha * f + beta * xf));
        }
        self.p = p;
        self.folded = Some((pairs, *ch));
        self.n_lanes = n_pairs;
    }

    fn finish(mut self, ws: &mut PcsWorkspace) -> (Vec<F128>, Vec<F128>, Vec<F64>) {
        let (pairs, ch) = self.folded.take().unwrap();
        let folded = self.view(&pairs, ch);
        let (len, lb) = (folded.len(), self.lane_block);
        let cols = (1usize << 13).min(lb);
        let mut lane = primitives::uninit_vec::<F128>(len);
        {
            let (low, high) = lane.split_at_mut(lb);
            parallel::chunks_mut(low, cols, |t, out| {
                folded.block(0, t * cols, out);
            });
            for (c, o) in (lb..).zip(high) {
                o.write(folded.at(0, c));
            }
        }
        let lane = unsafe { assume_init_vec(lane) };
        let w = self.terms.lift(&self.a);
        if let Pairs::Stored { f, g, .. } = pairs {
            // `pairs` was produced in `self.round` (`ping = self.round & 1`), so return it to
            // `self.round & 1` (fixing the ping-pong leak that left `pair_f[0] = None` on Warm-1!).
            let slot = self.round & 1;
            if ws.pair_f[slot].as_ref().is_none_or(|b| f.capacity() > b.capacity()) {
                ws.pair_f[slot] = Some(into_uninit_vec(f));
            }
            if ws.pair_g[slot].as_ref().is_none_or(|b| g.capacity() > b.capacity()) {
                ws.pair_g[slot] = Some(into_uninit_vec(g));
            }
        }
        (lane, w, self.stack)
    }
}

// ============================================================================
// Levels 1..4 (`Dense`, `LigeroWitness`, `Induce`, `Glue`, `Tail`)
// ============================================================================

struct Dense {
    f: Vec<F128>,
    w: Vec<F128>,
    stride: usize,
}

impl Dense {
    fn cols_per_task(&self) -> usize {
        (DENSE_CHUNK / self.stride).max(1)
    }

    fn table(&self) -> [F128; 4] {
        let (s, pairs) = (self.stride, self.stride / 2);
        let (f, w) = (&self.f, &self.w);
        let low = w.len() / s;
        let per = self.cols_per_task();
        let sums = parallel::map_reduce(
            low.div_ceil(per),
            || [Acc8::ZERO; 4],
            |t| {
                let cols = t * per..((t + 1) * per).min(low);
                let mut xf = primitives::uninit_vec(cols.len() * pairs);
                let xf = mul_x_strided(f, s, 2, cols.start, &mut xf);
                let mut acc = [Acc8::ZERO; 4];
                if pairs == 8 {
                    for (i, xf8) in xf.as_chunks::<8>().0.iter().enumerate() {
                        let c = cols.start + i;
                        let f16 = &f[c * 16..][..16];
                        let w16 = &w[c * 16..][..16];
                        let (fl, fh) = f16.split_at(8);
                        let (wl, wh) = w16.split_at(8);
                        let (fm, gm) = F128x8::even_odd(
                            F128x8::from_array(fl.try_into().unwrap()),
                            F128x8::from_array(fh.try_into().unwrap()),
                        );
                        let (w0, w1) = F128x8::even_odd(
                            F128x8::from_array(wl.try_into().unwrap()),
                            F128x8::from_array(wh.try_into().unwrap()),
                        );
                        let xfm = F128x8::from_array(xf8);
                        acc[0] ^= w0.mul_unreduced(gm);
                        acc[1] ^= (w0 + w1).mul_unreduced(fm);
                        acc[2] ^= w0.mul_unreduced(xfm);
                        acc[3] ^= w1.mul_unreduced(xfm);
                    }
                } else {
                    let mut sc = [F128Unreduced::ZERO; 4];
                    for (i, xf) in xf.chunks_exact(pairs).enumerate() {
                        let c = cols.start + i;
                        let (lanes, w) = (&f[c * s..][..s], &w[c * s..][..s]);
                        for m in 0..pairs {
                            let (w0, w1, fm, gm, xfm) =
                                (w[2 * m], w[2 * m + 1], lanes[2 * m], lanes[2 * m + 1], xf[m]);
                            sc[0] ^= w0.mul_unreduced(gm);
                            sc[1] ^= (w0 + w1).mul_unreduced(fm);
                            sc[2] ^= w0.mul_unreduced(xfm);
                            sc[3] ^= w1.mul_unreduced(xfm);
                        }
                    }
                    for k in 0..4 {
                        acc[k] ^= Acc8::from(sc[k]);
                    }
                }
                acc
            },
            |mut a, b| {
                a.iter_mut().zip(b).for_each(|(a, b)| *a ^= b);
                a
            },
        );
        sums.map(Acc8::reduce)
    }

    fn fold(&mut self, ch: &FoldChallenges) {
        let (s, pairs) = (self.stride, self.stride / 2);
        let n_cols = self.f.len() / s;
        let per = self.cols_per_task();
        let FoldChallenges { alpha, beta } = *ch;
        let alpha8 = F128x8::splat(alpha);
        let beta8 = F128x8::splat(beta);
        let f = &self.f;
        let mut next = primitives::uninit_vec::<F128>((n_cols + 1) * pairs);
        parallel::chunks_mut(&mut next, per * pairs, |t, out| {
            let first = t * per;
            let out = mul_x_strided(f, s, 2, first, out);
            if pairs == 8 {
                for (i, out8) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    let c = first + i;
                    let xfm = F128x8::from_array(out8);
                    if c == n_cols {
                        *out8 = (beta8 * xfm).to_array();
                        continue;
                    }
                    let f16 = &f[c * 16..][..16];
                    let (fl, fh) = f16.split_at(8);
                    let (fm, gm) = F128x8::even_odd(
                        F128x8::from_array(fl.try_into().unwrap()),
                        F128x8::from_array(fh.try_into().unwrap()),
                    );
                    let sum = alpha8.mul_unreduced(fm) ^ beta8.mul_unreduced(xfm);
                    *out8 = (gm + sum.reduce_lanes()).to_array();
                }
            } else {
                for (i, out) in out.chunks_exact_mut(pairs).enumerate() {
                    let c = first + i;
                    if c == n_cols {
                        out.iter_mut().for_each(|o| *o = beta * *o);
                        continue;
                    }
                    let lanes = &f[c * s..][..s];
                    for (m, o) in out.iter_mut().enumerate() {
                        *o = lanes[2 * m + 1] + alpha * lanes[2 * m] + beta * *o;
                    }
                }
            }
        });
        let next = unsafe { assume_init_vec(next) };
        let w = &self.w;
        let mut next_w = primitives::uninit_vec::<F128>(w.len() / 2);
        parallel::chunks_mut(&mut next_w, ROUND_CHUNK, |i, out| {
            let at = 2 * i * ROUND_CHUNK..2 * (i * ROUND_CHUNK + out.len());
            fold_adjacent(out, &w[at], alpha);
        });
        let next_w = unsafe { assume_init_vec(next_w) };
        (self.f, self.w, self.stride) = (next, next_w, pairs);
    }
}

#[inline]
fn deinterleave(x: &[F128; 16]) -> ([F128; 8], [F128; 8]) {
    let [lo, hi] = x.as_chunks::<8>().0 else { unreachable!() };
    let (even, odd) = F128x8::even_odd(F128x8::from_array(lo), F128x8::from_array(hi));
    (even.to_array(), odd.to_array())
}

#[inline(always)]
fn fold_adjacent<'o>(out: &'o mut [MaybeUninit<F128>], x: &[F128], r: F128) -> &'o mut [F128] {
    let (o8, o_r) = out.as_chunks_mut::<8>();
    let (x16, x_r) = x.as_chunks::<16>();
    for (d, c) in o8.iter_mut().zip(x16) {
        let (even, odd) = deinterleave(c);
        *d = fold_pairs8_ext(&even, &odd, r).map(MaybeUninit::new);
    }
    for (d, p) in o_r.iter_mut().zip(x_r.as_chunks::<2>().0.iter()) {
        d.write(interp(p[0], p[1], r));
    }
    unsafe { out.assume_init_mut() }
}

fn adjacent_dots(f: &[F128], b: &[F128]) -> (Acc8, Acc8) {
    let (f16, f_r) = f.as_chunks::<16>();
    let (b16, b_r) = b.as_chunks::<16>();
    let (mut u0, mut u2) = (Acc8::ZERO, Acc8::ZERO);
    for (x, y) in f16.iter().zip(b16) {
        let ((f0, f1), (b0, b1)) = (deinterleave(x), deinterleave(y));
        let (t0, t2) = msg_terms8_ext(&f0, &f1, &b0, &b1);
        u0 ^= t0;
        u2 ^= t2;
    }
    let (mut r0, mut r2) = (F128Unreduced::ZERO, F128Unreduced::ZERO);
    for (p, q) in f_r.as_chunks::<2>().0.iter().zip(b_r.as_chunks::<2>().0.iter()) {
        r0 ^= p[0].mul_unreduced(q[0]);
        r2 ^= (p[0] + p[1]).mul_unreduced(q[0] + q[1]);
    }
    u0 ^= Acc8::from(r0);
    u2 ^= Acc8::from(r2);
    (u0, u2)
}

fn round_msg_lsb(f: &[F128], b: &[F128]) -> (F128, F128) {
    let n = f.len();
    let dots = |c: usize| {
        let at = c * ROUND_CHUNK..(c * ROUND_CHUNK + ROUND_CHUNK).min(n);
        adjacent_dots(&f[at.clone()], &b[at])
    };
    let add = |(mut a0, mut a2): (Acc8, Acc8), (c0, c2): (Acc8, Acc8)| {
        a0 ^= c0;
        a2 ^= c2;
        (a0, a2)
    };
    let n_tasks = n.div_ceil(ROUND_CHUNK);
    let (u0, u2) = if n / 2 < PAR_THRESHOLD {
        (0..n_tasks).map(dots).fold((Acc8::ZERO, Acc8::ZERO), add)
    } else {
        parallel::map_reduce(n_tasks, || (Acc8::ZERO, Acc8::ZERO), dots, add)
    };
    (u0.reduce(), u2.reduce())
}

fn fold_and_msg_lsb(f: &[F128], b: &[F128], r: F128) -> (Vec<F128>, Vec<F128>, (F128, F128)) {
    let half = f.len() / 2;
    let stream = half >= STREAM_FOLD_MIN;
    let task = |ci: usize, fc: &mut [MaybeUninit<F128>], bc: &mut [MaybeUninit<F128>]| {
        let base = ci * ROUND_CHUNK;
        let len = fc.len();
        let mut acc = (Acc8::ZERO, Acc8::ZERO);
        let (mut sf, mut sb) = ([MaybeUninit::uninit(); FOLD_STAGE], [MaybeUninit::uninit(); FOLD_STAGE]);
        let st = Stream::new();
        for s in (0..len).step_by(FOLD_STAGE) {
            let k = FOLD_STAGE.min(len - s);
            let at = 2 * (base + s)..2 * (base + s + k);
            let (u0, u2) = if stream {
                let fo = fold_adjacent(&mut sf[..k], &f[at.clone()], r);
                let bo = fold_adjacent(&mut sb[..k], &b[at], r);
                let d = adjacent_dots(fo, bo);
                st.copy(&mut fc[s..s + k], fo);
                st.copy(&mut bc[s..s + k], bo);
                d
            } else {
                let fo = fold_adjacent(&mut fc[s..s + k], &f[at.clone()], r);
                let bo = fold_adjacent(&mut bc[s..s + k], &b[at], r);
                adjacent_dots(fo, bo)
            };
            acc.0 ^= u0;
            acc.1 ^= u2;
        }
        acc
    };
    let mut nf = primitives::uninit_vec(half);
    let mut nb = primitives::uninit_vec(half);
    let (u0, u2) = if half < PAR_THRESHOLD {
        let mut acc = (Acc8::ZERO, Acc8::ZERO);
        for (t, (fc, bc)) in nf.chunks_mut(ROUND_CHUNK).zip(nb.chunks_mut(ROUND_CHUNK)).enumerate() {
            let (t0, t2) = task(t, fc, bc);
            acc.0 ^= t0;
            acc.1 ^= t2;
        }
        acc
    } else {
        parallel::map_reduce_chunks_mut(
            [&mut nf[..], &mut nb[..]],
            [ROUND_CHUNK; 2],
            || (),
            || (Acc8::ZERO, Acc8::ZERO),
            |(), acc, t, [fc, bc]| {
                let (t0, t2) = task(t, fc, bc);
                acc.0 ^= t0;
                acc.1 ^= t2;
            },
            |(mut a0, mut a2), (c0, c2)| {
                a0 ^= c0;
                a2 ^= c2;
                (a0, a2)
            },
        )
    };
    let (nf, nb) = unsafe { (primitives::assume_init_vec(nf), primitives::assume_init_vec(nb)) };
    (nf, nb, (u0.reduce(), u2.reduce()))
}

struct LigeroWitness {
    ntt: AdditiveNttF64,
    codeword: TurboCodeword,
    tree: TurboCutTree,
    block_len: usize,
    num_interleaved: usize,
}

impl LigeroWitness {
    fn open(&self, queries: &[usize]) -> (Vec<F128>, Vec<fiat_shamir::merkle::MerklePath>) {
        let group = self.tree.group_positions(queries);
        let group_rows = codeword_rows(&self.ntt, &self.codeword, &[], &group);
        let row_words = 2 * self.num_interleaved;
        let row = |q| {
            let k = group.binary_search(&q).unwrap();
            &group_rows[k * row_words..][..row_words]
        };
        let mut rows = Vec::with_capacity(queries.len() * self.num_interleaved);
        for &q in queries {
            for w in row(q).as_chunks::<2>().0 {
                rows.push(F128::new(w[0].0, w[1].0));
            }
        }
        let paths = self.tree.open(queries, row_words, row_words, &group_rows, row);
        (rows, paths)
    }

    fn root(&self) -> Hash {
        self.tree.root()
    }
}

fn ligero_commit_ext(
    poly: &[F128],
    log_msg_cols: usize,
    log_num_interleaved: usize,
    log_inv_rate: usize,
    reuse: &mut Option<Vec<MaybeUninit<F64>>>,
) -> LigeroWitness {
    let ntt = AdditiveNttF64::standard(log_msg_cols + log_inv_rate);
    let msg_cols = 1usize << log_msg_cols;
    let num_interleaved = 1usize << log_num_interleaved;
    let block_len = msg_cols << log_inv_rate;
    let row_words = 2 * num_interleaved;
    let builder = TurboMerkleBuilder::new(block_len, row_words, row_words);
    let on_rows = |row, rows: &[F64]| builder.absorb(row, rows);
    let poly_f64: &[F64] = unsafe { std::slice::from_raw_parts(poly.as_ptr().cast(), 2 * poly.len()) };
    let codeword = encode_interleaved_reusing(&ntt, poly_f64, row_words, log_inv_rate, &on_rows, reuse);
    let tree = builder.finish();
    LigeroWitness {
        ntt,
        codeword,
        tree,
        block_len,
        num_interleaved,
    }
}

fn sample_queries_ordered(ps: &mut ProverState, block_len: usize, count: usize) -> Vec<usize> {
    let d = block_len.trailing_zeros() as usize;
    let per = 128 / d;
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let [c0, c1] = ps.sample().to_limbs();
        let word = c0 as u128 | ((c1 as u128) << 64);
        for j in 0..per.min(count - out.len()) {
            out.push(((word >> (j * d)) as usize) & (block_len - 1));
        }
    }
    out
}

fn next_s(s: F64, s_at_root: F64) -> F64 {
    s * s + s_at_root * s
}

fn novel_basis_at(x: F64, mu: usize) -> Vec<F64> {
    let sks_vks = eval_sk_at_vks(mu);
    let mut out = vec![F64::ZERO; mu + 1];
    out[0] = x;
    for i in 1..=mu {
        out[i] = next_s(out[i - 1], sks_vks[i - 1]);
    }
    for (v, &sk) in out.iter_mut().zip(&sks_vks) {
        if !sk.is_zero() {
            *v *= sk.inv();
        }
    }
    out
}

fn novel_sum_at(p: &[F128], first: usize, what: &[F64]) -> F128 {
    p.iter()
        .enumerate()
        .map(|(j, &v)| {
            let c = first + j;
            let xc: F64 = (0..usize::BITS as usize)
                .filter(|&i| ((c >> i) & 1) == 1)
                .map(|i| what[i])
                .product();
            v.mul_base(xc)
        })
        .sum()
}

fn extend_tensor_k(out: &mut Vec<F64>, s: &[F64]) {
    let start = out.len();
    out.push(F64::ONE);
    for &x in s {
        for j in start..out.len() {
            out.push(out[j] * x);
        }
    }
}

fn induce_basis_dense(log_msg_cols: usize, queries: &[usize], weights: &[F128]) -> Vec<F128> {
    let sks_vks = eval_sk_at_vks(log_msg_cols);
    let inv_sks: Vec<F64> = sks_vks.iter().map(|&v| if v.is_zero() { F64::ZERO } else { v.inv() }).collect();
    let n_queries = queries.len();
    let lo = log_msg_cols / 2;
    let padded = n_queries.next_multiple_of(8);
    let mut low = vec![F64::ZERO; padded << lo];
    let mut high = Vec::with_capacity(n_queries << (log_msg_cols - lo));
    let mut sks = vec![F64::ZERO; log_msg_cols];
    let mut tensor = Vec::with_capacity(1 << lo);
    for (i, &q) in queries.iter().enumerate() {
        if log_msg_cols > 0 {
            sks[0] = F64(q as u64);
            for k in 1..log_msg_cols {
                sks[k] = next_s(sks[k - 1], sks_vks[k - 1]);
            }
            for (v, &inv) in sks.iter_mut().zip(&inv_sks) {
                *v *= inv;
            }
        }
        tensor.clear();
        extend_tensor_k(&mut tensor, &sks[..lo]);
        for (j, &v) in tensor.iter().enumerate() {
            low[j * padded + i] = v;
        }
        extend_tensor_k(&mut high, &sks[lo..]);
    }
    let groups = padded / 8;
    let mut packed = primitives::uninit_vec::<Weights8>(groups << (log_msg_cols - lo));
    parallel::chunks_mut(&mut packed, groups, |j, row| {
        let scaled = |i: usize| {
            weights
                .get(i)
                .map_or(F128::ZERO, |w| w.mul_base(high[(i << (log_msg_cols - lo)) | j]))
        };
        for (g, slot) in row.iter_mut().enumerate() {
            slot.write(Weights8::new(&std::array::from_fn(|t| scaled(8 * g + t))));
        }
    });
    let packed = unsafe { primitives::assume_init_vec(packed) };
    let mut basis = primitives::uninit_vec::<F128>(1 << log_msg_cols);
    parallel::chunks_mut(&mut basis, 1 << lo, |j, out| {
        for (out, low_c) in out.iter_mut().zip(low.chunks_exact(padded)) {
            out.write(dot_base(&packed[j * groups..][..groups], low_c).reduce());
        }
    });
    unsafe { primitives::assume_init_vec(basis) }
}

fn transpose_butterfly_ext(t: F64, top: &mut [F128], bot: &mut [F128]) {
    if t.is_zero() {
        top.iter_mut().zip(bot.iter()).for_each(|(a, &b)| *a += b);
    } else {
        let tf: &mut [F64] = unsafe { std::slice::from_raw_parts_mut(top.as_mut_ptr().cast(), 2 * top.len()) };
        let bf: &mut [F64] = unsafe { std::slice::from_raw_parts_mut(bot.as_mut_ptr().cast(), 2 * bot.len()) };
        transpose_butterfly_lanes(tf, bf, t);
    }
}

fn induce_basis_auto(log_msg_cols: usize, log_inv_rate: usize, queries: &[usize], weights: &[F128]) -> Vec<F128> {
    if !(log_msg_cols >= 12 && queries.len() > 8 * (1usize << log_inv_rate)) {
        return induce_basis_dense(log_msg_cols, queries, weights);
    }
    let log_d = log_msg_cols + log_inv_rate;
    let ntt = AdditiveNttF64::standard(log_d);
    const WINDOW_LOG: usize = 10;
    const STRIP: usize = 16;
    let log_window = WINDOW_LOG.min(log_msg_cols);
    let (n_keep, window, strip) = (1usize << log_msg_cols, 1usize << log_window, STRIP.min(1 << log_window));
    let (k, n_replicas) = (log_msg_cols - log_window, 1usize << log_inv_rate);
    let rows = 1usize << k;
    let mut nonzeros: Vec<(usize, F128)> = queries.iter().copied().zip(weights.iter().copied()).collect();
    nonzeros.sort_unstable_by_key(|&(p, _)| p);
    let mut occupied = vec![false; 1 << (log_d - log_window)];
    for &(p, _) in &nonzeros {
        occupied[p >> log_window] = true;
    }
    let mut stage = primitives::uninit_vec::<F128>(1 << log_d);
    let stage_ptr = parallel::SendPtr(stage.as_mut_ptr());
    parallel::for_each_chunk(occupied.len(), |first, end| {
        let mut data = vec![F128::ZERO; window];
        for w in (first..end).filter(|&w| occupied[w]) {
            let range = nonzeros.partition_point(|&(p, _)| p < (w << log_window))
                ..nonzeros.partition_point(|&(p, _)| p < ((w + 1) << log_window));
            data.fill(F128::ZERO);
            let offset = w << log_window;
            let mut local = Vec::with_capacity(range.len());
            for &(p, v) in &nonzeros[range] {
                data[p - offset] += v;
                local.push(p - offset);
            }
            let mut blocks = Vec::with_capacity(local.len());
            let mut s = 0;
            while s < log_window {
                blocks.clear();
                blocks.extend(local.iter().map(|&p| p >> (s + 1)));
                blocks.sort_unstable();
                blocks.dedup();
                if 2 * (blocks.len() << (s + 1)) > data.len() {
                    break;
                }
                let (layer, half) = (log_d - 1 - s, 1usize << s);
                for &b in &blocks {
                    let (top, bot) = data[2 * b * half..2 * (b + 1) * half].split_at_mut(half);
                    transpose_butterfly_ext(ntt.twiddle(layer, (offset >> (s + 1)) + b), top, bot);
                }
                s += 1;
            }
            for layer in (log_d - log_window..log_d - s).rev() {
                let block_size = 1usize << (log_d - layer);
                for (b, blk) in data.chunks_exact_mut(block_size).enumerate() {
                    let (top, bot) = blk.split_at_mut(block_size / 2);
                    transpose_butterfly_ext(ntt.twiddle(layer, offset / block_size + b), top, bot);
                }
            }
            let (replica, row) = (w / rows, w % rows);
            for (c, src) in data.chunks_exact(strip).enumerate() {
                unsafe { stage_ptr.slice(replica * n_keep + (c * rows + row) * strip, strip) }
                    .write_copy_of_slice(src);
            }
        }
    });

    let (mut plan, mut ends, mut live) = (Vec::new(), vec![0], vec![false; rows]);
    for replica in 0..n_replicas {
        live.copy_from_slice(&occupied[replica * rows..(replica + 1) * rows]);
        for j in 0..k {
            let len = 2 << j;
            let layer = log_d - log_window - 1 - j;
            for b in 0..rows / len {
                if live[b * len..(b + 1) * len].contains(&true) {
                    live[b * len..(b + 1) * len].fill(true);
                    plan.push((b, ntt.twiddle(layer, (replica << (k - 1 - j)) + b)));
                }
            }
            ends.push(plan.len());
        }
    }

    let mut kept = primitives::uninit_vec::<F128>(n_keep);
    let kept_ptr = parallel::SendPtr(kept.as_mut_ptr().cast::<F128>());
    parallel::for_each_chunk(window / strip, |first, end| {
        let (mut sum, mut tile) = (vec![F128::ZERO; rows * strip], vec![F128::ZERO; rows * strip]);
        let stream = Stream::new();
        for c in first..end {
            let run_replica = |tile: &mut [F128], replica: usize| {
                for (r, row) in tile.chunks_exact_mut(strip).enumerate() {
                    if occupied[replica * rows + r] {
                        let src = &stage[replica * n_keep + (c * rows + r) * strip..][..strip];
                        row.copy_from_slice(unsafe { src.assume_init_ref() });
                    } else {
                        row.fill(F128::ZERO);
                    }
                }
                for (j, i) in (replica * k..(replica + 1) * k).enumerate() {
                    let len = tile.len() >> (k - 1 - j);
                    for &(b, t) in &plan[ends[i]..ends[i + 1]] {
                        let (top, bot) = tile[b * len..(b + 1) * len].split_at_mut(len / 2);
                        transpose_butterfly_ext(t, top, bot);
                    }
                }
            };
            run_replica(&mut sum, 0);
            for replica in 1..n_replicas {
                run_replica(&mut tile, replica);
                sum.iter_mut().zip(&tile).for_each(|(s, &t)| *s += t);
            }
            for (r, src) in sum.chunks_exact(strip).enumerate() {
                unsafe { stream.copy_uninit(kept_ptr.add(r * window + c * strip), src) };
            }
        }
    });
    unsafe { assume_init_vec(kept) }
}

fn glue(w: &mut [F128], claim: &mut F128, pending: [(Vec<F128>, F128); 2], lambda: F128) {
    let scalars = [lambda, lambda.square()];
    for ((_, val), &s) in pending.iter().zip(&scalars) {
        *claim += s * *val;
    }
    let chunk = parallel::recommended_chunk_size(w.len());
    parallel::chunks_mut(w, chunk, |i, acc| {
        let at = i * chunk..i * chunk + acc.len();
        for ((b_new, _), &s) in pending.iter().zip(&scalars) {
            let s8 = F128x8::splat(s);
            let (a8, a_r) = acc.as_chunks_mut::<8>();
            let (v8, v_r) = b_new[at.clone()].as_chunks::<8>();
            for (a, v) in a8.iter_mut().zip(v8) {
                *a = (F128x8::from_array(a) + s8 * F128x8::from_array(v)).to_array();
            }
            for (a, &v) in a_r.iter_mut().zip(v_r) {
                *a += s * v;
            }
        }
    });
}

/// Full Turbo PCS Opening (`50`-lane truncated stack + THP `LaneRoundsTurbo` + L1..L4 WHIR).
pub fn open_commitment_turbo(
    ps: &mut ProverState,
    shape: Shape,
    stack: Vec<F64>,
    prover_data: TurboProverData,
    config: &ProverConfig,
    openings: Openings,
    ood: StackClaim,
) {
    let mut ws = PcsWorkspace::default();
    open_commitment_turbo_reusing(ps, shape, stack, prover_data, config, openings, ood, &mut ws);
}

/// Same as [`open_commitment_turbo`], reclaiming pre-faulted THP buffers into `ws` for steady-state proving!
#[allow(clippy::too_many_arguments)]
pub fn open_commitment_turbo_reusing(
    ps: &mut ProverState,
    shape: Shape,
    stack: Vec<F64>,
    prover_data: TurboProverData,
    config: &ProverConfig,
    openings: Openings,
    ood: StackClaim,
    ws: &mut PcsWorkspace,
) {
    let log_n = shape.stack_log();
    let (ring, outputs) = openings.into_pcs_claims(0);
    let mut point_claims = Vec::with_capacity(2);
    point_claims.extend(outputs);
    point_claims.push(ood);
    open_commitment_turbo_raw(ps, log_n, stack, prover_data, config, &point_claims, &ring, ws);
}

/// General Turbo PCS Opening for arbitrary `(log_n, stack, point_claims, ring)` — shared by standalone
/// `keccak_gkr` AND full `leanVM` `lean_vm_turbo`!
#[allow(clippy::too_many_arguments)]
pub fn open_commitment_turbo_raw(
    ps: &mut ProverState,
    log_n: usize,
    stack: Vec<F64>,
    prover_data: TurboProverData,
    config: &ProverConfig,
    point_claims: &[StackClaim],
    ring: &RingSwitchOpen,
    ws: &mut PcsWorkspace,
) {

    // 1. Ring switch (uses precomputed `s_hat_v` directly — zero read of truncated `stack`!).
    let rs_claims: Vec<(&[F128], [F64; DEGREE_E])> = ring
        .claims
        .iter()
        .map(|c| {
            let s_hat_v: &[F128; PACKING_WIDTH] = c.s_hat_v.as_deref().expect("s_hat_v").try_into().unwrap();
            (c.suffix_point.as_slice(), transpose_s_hat(s_hat_v))
        })
        .collect();

    ps.grind(BATCH_GRINDING_BITS);
    let map_ch: [F128; MAP_CHALLENGES] = std::array::from_fn(|_| ps.sample());
    let coord_weights: [F128; DEGREE_E] = std::array::from_fn(|w| apply_map(coordinate_basis(w), &map_ch));

    let lambdas = powers(ps.sample(), rs_claims.len() + point_claims.len());
    let (lambdas_rs, lambdas_pd) = lambdas.split_at(rs_claims.len());

    let mut target = F128::ZERO;
    let mut ring_weights = Vec::with_capacity(rs_claims.len());
    for ((suffix_pt, s_hat_u), &lam) in rs_claims.iter().zip(lambdas_rs) {
        let batched: F128 = coord_weights
            .iter()
            .zip(s_hat_u)
            .map(|(&w, &t)| w.mul_base(t))
            .sum();
        target += lam * batched;
        ring_weights.push(RingWeight {
            weights: coord_weights.map(|w| lam * w),
            point: suffix_pt.to_vec(),
        });
    }
    for (claim, &lam) in point_claims.iter().zip(lambdas_pd) {
        target += lam * claim.value();
    }

    // 2. Build InitialBasis on truncated `50`-lane stack!
    let lane_vars = log_n - config.initial_k;
    let lane_block = 1usize << lane_vars;
    let low_vars = lane_vars.min(LOW_VARS);
    let lane_bits = log_n - lane_vars;
    let n_lanes_full = 1usize << lane_bits;
    let n_lanes = stack.len() / lane_block;

    // `repeats` is fused directly into `LaneRoundsTurbo::project_stack` (`r0`) while each 8 KiB block
    // is L1d-hot — eliminating a full 210–420 MiB DDR5 pre-scan over `stack`!
    let mut terms = Terms {
        lane_vars,
        low_vars,
        gamma: Vec::new(),
        ranges: Vec::new(),
        patterns: Vec::new(),
        rings: Vec::new(),
        repeats: Vec::new(),
    };
    let mut lanes_w: Vec<F128> = Vec::new();
    for (c, claim) in point_claims.iter().enumerate() {
        let StackClaim::Point { offset, low_point, .. } = claim;
        let factors = point_factors(low_point, *offset, log_n);
        let (low, rest) = factors.split_at(low_vars);
        let (mid, lane) = rest.split_at(lane_vars - low_vars);
        extend_table(&mut terms.gamma, mid);
        let at = lanes_w.len();
        extend_table(&mut lanes_w, lane);
        lanes_w[at..].iter_mut().for_each(|l| *l *= lambdas_pd[c]);
        match terms.patterns.iter_mut().find(|p| p.factors == low) {
            Some(pat) => pat.claims.push(c),
            None => terms.patterns.push(Pattern {
                low: Low::new(low),
                factors: low.to_vec(),
                claims: vec![c],
                active: Vec::new(),
            }),
        }
    }
    let n_blocks = 1usize << (lane_vars - low_vars);
    for gamma in terms.gamma.chunks_exact(n_blocks) {
        let nz = |h: &usize| gamma[*h] != F128::ZERO;
        let first = (0..n_blocks).find(nz).unwrap_or(0);
        let end = (0..n_blocks).rfind(nz).map_or(0, |h| h + 1);
        terms.ranges.push((first / 8 * 8)..end.next_multiple_of(8).min(n_blocks));
    }
    for pat in &mut terms.patterns {
        pat.active = (0..n_blocks)
            .map(|h| {
                pat.claims
                    .iter()
                    .any(|&c| terms.gamma[c * n_blocks + h] != F128::ZERO)
            })
            .collect();
    }
    for (i, rw) in ring_weights.iter().enumerate() {
        let factors = point_factors(&rw.point, ring.offset, log_n);
        let (low, rest) = factors.split_at(low_vars);
        let (mid, lane) = rest.split_at(lane_vars - low_vars);
        terms.rings.push(Ring {
            fold: BitFold::new(&table(low)),
            e_hi: table(mid),
            point: rw.point.clone(),
            x_offset: ring.offset & (lane_block - 1),
            first: point_claims.len() + DEGREE_E * i,
        });
        extend_table(&mut lanes_w, lane);
    }

    let n_terms = terms.n_terms();
    let mut a = vec![F128::ZERO; n_lanes_full * n_terms];
    for (l, row) in a.chunks_exact_mut(n_terms).enumerate() {
        let weight_of = |t: usize| lanes_w[(t << lane_bits) + l];
        for (c, slot) in row[..point_claims.len()].iter_mut().enumerate() {
            *slot = weight_of(c);
        }
        for (i, (rw, r)) in ring_weights.iter().zip(&terms.rings).enumerate() {
            let s = weight_of(point_claims.len() + i);
            if s != F128::ZERO {
                for (w, slot) in row[r.first..r.first + DEGREE_E].iter_mut().enumerate() {
                    *slot = rw.apply(coordinate_basis(w) * s);
                }
            }
        }
    }

    // 3. Level-0 Turbo Fold Rounds (50 active lanes + THP!)
    let prof = profile_enabled();
    let t_l0 = Instant::now();
    let mut claim = target;
    let mut lanes = LaneRoundsTurbo::new(stack, a, n_terms, terms, lane_block);
    let mut rounds = Vec::with_capacity(config.initial_k);
    let mut round_ms = [0.0f64; 8];
    let keep_stack = matches!(prover_data.codeword, TurboCodeword::Nothing(..));
    for r_idx in 0..config.initial_k {
        let tr = Instant::now();
        let tbl = lanes.table(keep_stack, ws);
        let ch = fold_round(ps, &tbl);
        let [u0, w, c0, c1] = tbl;
        claim = u0 + ch.beta * c0 + ch.alpha * (u0 + claim + ch.alpha * w + ch.beta * (c0 + c1));
        lanes.fold(&ch);
        rounds.push(ch);
        if r_idx < 8 {
            round_ms[r_idx] = tr.elapsed().as_secs_f64() * 1e3;
        }
    }
    let tf = Instant::now();
    let (mut p, mut w, mut kept_stack) = lanes.finish(ws);
    let finish_ms = tf.elapsed().as_secs_f64() * 1e3;
    let l0_total_ms = t_l0.elapsed().as_secs_f64() * 1e3;
    let t_levels = Instant::now();

    let level_shapes = config.level_shapes(log_n);
    let r_levels = config.level_steps;
    let block_len_0 = 1usize << (lane_vars + config.log_inv_rates[0]);
    let num_interleaved_0 = 1usize << config.initial_k;
    let mut prover_data = Some(prover_data);
    let mut wtns_prev: Option<LigeroWitness> = None;

    // 4. Recursive WHIR Levels 0..=r
    let (mut t_dense, mut t_commit, mut t_ood, mut t_queries, mut t_induce, mut t_tail) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for level in 0..=r_levels {
        if level > 0 {
            let td = Instant::now();
            let k_prev = level_shapes.ks[level];
            let mut dense = Dense {
                f: p,
                w,
                stride: 1 << k_prev,
            };
            rounds.clear();
            for _ in 0..k_prev {
                let tbl = dense.table();
                let ch = fold_round(ps, &tbl);
                let [u0, w0, c0, c1] = tbl;
                claim = u0 + ch.beta * c0 + ch.alpha * (u0 + claim + ch.alpha * w0 + ch.beta * (c0 + c1));
                dense.fold(&ch);
                rounds.push(ch);
            }
            (p, w) = (dense.f, dense.w);
            t_dense += td.elapsed().as_secs_f64() * 1e3;
        }
        let mu = w.len().ilog2() as usize;
        let block_len = wtns_prev.as_ref().map_or(block_len_0, |wt| wt.block_len);

        if level == r_levels {
            let tt = Instant::now();
            ps.add_scalars(&p);
            ps.grind(QUERY_GRINDING_BITS);
            let queries = sample_queries_ordered(ps, block_len, config.queries[level]);
            let (_, paths) = wtns_prev.as_ref().unwrap().open(&queries);
            ps.hint_merkle(paths);
            p.truncate(1 << mu);
            // Tail sumcheck
            let n_rounds = p.len().ilog2();
            let (mut u0, mut u2) = round_msg_lsb(&p, &w);
            for _ in 0..n_rounds {
                ps.add_round_poly(&[u0, F128::ZERO, u2], false);
                let r = ps.sample();
                claim = (u2 * r + (claim + u2)) * r + u0;
                if p.len() > 2 {
                    (p, w, (u0, u2)) = fold_and_msg_lsb(&p, &w, r);
                } else {
                    p = vec![interp(p[0], p[1], r)];
                    w = vec![interp(w[0], w[1], r)];
                }
            }
            t_tail += tt.elapsed().as_secs_f64() * 1e3;
            if prof {
                let lv_ms = t_levels.elapsed().as_secs_f64() * 1e3;
                println!(
                    "    [PROF open] L0={l0_total_ms:.1} ms (r0={:.1} r1={:.1} r2={:.1} r3={:.1} r4={:.1} r5={:.1} finish={finish_ms:.1}) | L0..Lr={lv_ms:.1} ms (commit={t_commit:.1} ood={t_ood:.1} queries={t_queries:.1} induce={t_induce:.1} dense={t_dense:.1} tail={t_tail:.1})",
                    round_ms[0], round_ms[1], round_ms[2], round_ms[3], round_ms[4], round_ms[5]
                );
            }
            return;
        }

        let tc = Instant::now();
        let p_high = p.split_off(1 << mu);
        let k_next = level_shapes.ks[level + 1];
        let mut no_reuse = None;
        let reuse = if level == 0 { &mut ws.l1_codeword_buf } else { &mut no_reuse };
        let wtns_next = ligero_commit_ext(&p, mu - k_next, k_next, config.log_inv_rates[level + 1], reuse);
        ps.add_root(&wtns_next.root());
        ps.add_scalars(&p_high);
        let lc_ms = tc.elapsed().as_secs_f64() * 1e3;
        t_commit += lc_ms;
        if prof {
            println!(
                "      [PROF L{}_commit] mu={mu} k={k_next} r={} block_len={} words={} -> {lc_ms:.2} ms",
                level + 1,
                config.log_inv_rates[level + 1],
                wtns_next.block_len,
                wtns_next.block_len * 2 * wtns_next.num_interleaved
            );
        }

        let to = Instant::now();
        ps.grind(OOD_GRINDING_BITS);
        let eq = eq_table(&ps.sample_vec(mu));
        let y = parallel::map_reduce(
            p.len().div_ceil(ROUND_CHUNK),
            || Acc8::ZERO,
            |t| {
                let at = t * ROUND_CHUNK..((t + 1) * ROUND_CHUNK).min(p.len());
                let (p8, pr) = p[at.clone()].as_chunks::<8>();
                let (e8, er) = eq[at].as_chunks::<8>();
                let mut acc = Acc8::ZERO;
                for (a, b) in p8.iter().zip(e8) {
                    acc ^= F128x8::from_array(a).mul_unreduced(F128x8::from_array(b));
                }
                let mut rem = F128Unreduced::ZERO;
                for (&a, &b) in pr.iter().zip(er) {
                    rem ^= a.mul_unreduced(b);
                }
                acc ^= Acc8::from(rem);
                acc
            },
            |mut a, b| {
                a ^= b;
                a
            },
        )
        .reduce();
        ps.add_scalar(y);
        t_ood += to.elapsed().as_secs_f64() * 1e3;

        let tq = Instant::now();
        ps.grind(QUERY_GRINDING_BITS);
        let queries = sample_queries_ordered(ps, block_len, config.queries[level]);
        let lambda = ps.sample();
        let weights = powers(lambda, queries.len());

        let rows: Vec<F128> = match prover_data.take() {
            Some(pd) => {
                let row_words = pd.row_words;
                let group = pd.merkle_tree.group_positions(&queries);
                let group_rows = codeword_rows(&pd.ntt, &pd.codeword, &kept_stack, &group);
                let image = |q| {
                    let k = group.binary_search(&q).unwrap();
                    &group_rows[k * row_words..][row_words - n_lanes..row_words]
                };
                let mut rows = Vec::with_capacity(queries.len() * num_interleaved_0);
                for &q in &queries {
                    let zeros = std::iter::repeat_n(F128::ZERO, num_interleaved_0 - n_lanes);
                    rows.extend(image(q).iter().rev().map(|&k| F128::from(k)).chain(zeros));
                }
                ps.hint_merkle(pd.merkle_tree.open(&queries, row_words, num_interleaved_0, &group_rows, image));
                if let Some(buf) = pd.codeword.into_uninit_buf() {
                    ws.codeword_buf = Some(buf);
                }
                if !kept_stack.is_empty() {
                    ws.stack_buf = Some(into_uninit_vec(std::mem::take(&mut kept_stack)));
                }
                rows
            }
            None => {
                let prev = wtns_prev.take().unwrap();
                let (rows, paths) = prev.open(&queries);
                ps.hint_merkle(paths);
                if level == 1 {
                    if let Some(buf) = prev.codeword.into_uninit_buf() {
                        ws.l1_codeword_buf = Some(buf);
                    }
                }
                rows
            }
        };

        let values: Vec<F128> = rows
            .chunks_exact(1 << rounds.len())
            .zip(&queries)
            .map(|(row, &q)| {
                let x = F64(q as u64);
                let what = novel_basis_at(x, mu);
                fold_row_vals(row.iter().copied(), &rounds, x) + novel_sum_at(&p_high, 1 << mu, &what)
            })
            .collect();
        let enforced: F128 = values.iter().zip(&weights).map(|(&v, &wt)| v * wt).sum();
        t_queries += tq.elapsed().as_secs_f64() * 1e3;

        let ti = Instant::now();
        let basis = induce_basis_auto(mu, block_len.ilog2() as usize - mu, &queries, &weights);
        glue(&mut w, &mut claim, [(eq, y), (basis, enforced)], lambda);
        t_induce += ti.elapsed().as_secs_f64() * 1e3;

        wtns_prev = Some(wtns_next);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ood_sample_handles_partial_row_below_1024() {
        let log_n = 15;
        let stack: Vec<F64> = (0..512).map(|i| F64((i as u64 + 1).wrapping_mul(0x9E37_79B9))).collect();
        let mut ps = ProverState::new([0u64; 4], [1u64; 4]);
        let claim = ood_sample_turbo(&mut ps, &stack, log_n);
        let StackClaim::Point { low_point, value, .. } = claim;
        let mut padded = vec![F64::ZERO; 1 << log_n];
        padded[..stack.len()].copy_from_slice(&stack);
        let expected = primitives::multilinear::mle_eval(&padded, &low_point);
        assert_eq!(value, expected);
        assert_ne!(value, F128::ZERO);
    }
}
