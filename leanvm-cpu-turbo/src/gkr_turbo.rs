//! Full Turbo CPU GKR Prover (`prove_layer` + `open_outputs` + `open_inputs`).
//!
//! Wires together:
//! - `gkr_products`: 512-bit AVX-512 Phase 1 (2 pts/ZMM) + L1d-tiled Phase 2
//! - `gkr_skip`: Single-pass 512-bit witness load + 22-pt tight CRT (11 vs 12 ZMMs) + `vpternlogq`
//! - `gkr_tables`: Standard-basis `F128` `RowMaps` + L1d row-tiled Pass 0 + 3-cofactor `quad_sums`
//!   (300 vs 520 VPCLMULQDQ) + Standard-`F128` `fold_row` (18 vs 30 VPCLMULQDQ)
//! - `open_outputs` & `open_inputs`: Zero-lane-aware evaluations (skipping trailing zero spare slots!)

use std::cell::RefCell;
use std::mem::MaybeUninit;
use std::time::Instant;

use keccak_gkr::kernels::GROUP;
use keccak_gkr::rmfe::RMFE;

const PACKS: usize = 32;
const SKIP: usize = 4;
const TERNARY: usize = 81;
const MIXED: usize = TERNARY - GROUP;

const HIGH: [(usize, usize); 9] = [
    (0, 0),
    (1, 0),
    (0, 1),
    (1, 1),
    (2, 0),
    (2, 1),
    (0, 2),
    (1, 2),
    (2, 2),
];
const LOW_MIXED: [(usize, usize); 4] = [(2, 0), (2, 1), (0, 2), (1, 2)];

fn mixed_points() -> [usize; MIXED] {
    let index = |(c0, c1): (usize, usize), (c2, c3): (usize, usize)| c0 + 3 * c1 + 9 * c2 + 27 * c3;
    std::array::from_fn(|i| match i {
        0..20 => index(((i % 4) & 1, (i % 4) >> 1), HIGH[4 + i / 4]),
        20..56 => index(LOW_MIXED[(i - 20) % 4], HIGH[(i - 20) / 4]),
        _ => index((2, 2), HIGH[i - 56]),
    })
}
use keccak_gkr::{Opening, Openings, OutputClaim, Shape, WordOpening};
use primitives::bit_fold::{BLOCK as BF_ROWS, BitFold};
use primitives::field::{F64, F128, F128Unreduced, powers};
use primitives::hash::STATE_LANES;
use primitives::multilinear::{eq_table, interp, mle_eval, poly_eval};
use primitives::stream::Stream;
use primitives::transcript::ProverState;
use verifier::keccak::{BITS, EMBED_BITS, LANE_BITS, LOCAL_BITS, PACK, PRODUCT_BITS, along, linear_transpose};

use crate::gkr_products::{
    ProductAcc, ProductSumsTurbo, coefficients as product_coefficients, with_product_scratch,
};
use crate::gkr_skip::{SkipAccF128, SkipEvalGfni128, SkipWeights, with_skip_scratch};
use crate::gkr_tables::{ROW, RoundF128, RowMapsF128, fold_row_f128, fold_row_f128_ky};
use crate::huge::uninit_huge_vec;
use crate::witness_turbo::{TurboWitness, transpose64_avx512, with_advance_scratch};

const BLOCK_WORDS: usize = 8;

/// Detailed GKR timing breakdown across all 12 layers + openings.
#[derive(Default, Clone, Copy, Debug)]
pub struct GkrBreakdown {
    pub outputs_ms: f64,
    pub product_ms: f64,
    pub skip_ms: f64,
    pub tables_ms: f64,
    pub tail_ms: f64,
    pub local_ms: f64,
    pub openings_ms: f64,
}

#[derive(Clone)]
struct Claim {
    value: F128,
    mu: [F128; PACK],
    point: Vec<F128>,
    weights: Vec<F128>,
}

fn mu_at(s: F128) -> [F128; PACK] {
    let p = powers(s, EMBED_BITS);
    std::array::from_fn(|i| {
        (0..EMBED_BITS)
            .filter(|b| (RMFE.emb[i] >> b) & 1 == 1)
            .map(|b| p[b])
            .sum()
    })
}

fn dot(a: &[F128], b: &[F128]) -> F128 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn chi_weights(eq: &[F128], beta: F128) -> Vec<F128> {
    let mut out = vec![F128::ZERO; BITS];
    let b2 = beta.square();
    for j in 0..BITS {
        out[j] += eq[j];
        out[along(j, 1)] += beta * eq[j];
        out[along(j, 2)] += b2 * eq[j];
    }
    out
}

fn first_claim(r_low: &[F128], point: Vec<F128>, r_lane: &[F128]) -> Claim {
    let mu: [F128; PACK] = eq_table(r_low).try_into().expect("four low variables");
    let lanes = eq_table(r_lane);
    Claim {
        value: F128::ZERO,
        mu,
        point,
        weights: (0..BITS)
            .map(|j| lanes[j / 64] * F128::new(1 << (j % 64), 0))
            .collect(),
    }
}

fn ternary(b: usize) -> usize {
    (0..SKIP).fold(0, |acc, k| acc + ((b >> k) & 1) * 3usize.pow(k as u32))
}

/// Minimal `PowerBasis` + `PolyEval` used ONLY for `Skip` (evaluating degree-173 polynomials at `s`).
struct PowerBasis {
    tables: Vec<[[u64; 2]; 256]>,
}

impl PowerBasis {
    fn new(s: F128) -> Option<Self> {
        let mut columns = vec![([0u64; 2], [0u64; 2]); 128];
        let mut power = F128::ONE;
        for (b, column) in columns.iter_mut().enumerate() {
            *column = (power.to_limbs(), [0; 2]);
            column.1[b / 64] = 1 << (b % 64);
            power *= s;
        }
        for r in 0..128 {
            let pivot = (r..128).find(|&b| (columns[b].0[r / 64] >> (r % 64)) & 1 == 1)?;
            columns.swap(r, pivot);
            let (pa, pi) = columns[r];
            for (b, column) in columns.iter_mut().enumerate() {
                let mask = 0u64.wrapping_sub((column.0[r / 64] >> (r % 64)) & u64::from(b != r));
                for k in 0..2 {
                    column.0[k] ^= pa[k] & mask;
                    column.1[k] ^= pi[k] & mask;
                }
            }
        }
        let tables = (0..16)
            .map(|k| {
                let mut t = [[0u64; 2]; 256];
                for byte in 1..256usize {
                    let low = byte.trailing_zeros() as usize;
                    t[byte] = t[byte & (byte - 1)];
                    t[byte][0] ^= columns[8 * k + low].1[0];
                    t[byte][1] ^= columns[8 * k + low].1[1];
                }
                t
            })
            .collect();
        Some(Self { tables })
    }

    #[inline]
    fn to_poly(&self, a: F128) -> [u64; 2] {
        let a = a.to_limbs();
        let mut p = [0u64; 2];
        for (k, table) in self.tables.iter().enumerate() {
            let entry = table[((a[k / 8] >> (8 * (k % 8))) & 0xff) as usize];
            p[0] ^= entry[0];
            p[1] ^= entry[1];
        }
        p
    }
}

#[derive(Clone, Copy)]
struct Rows {
    m: usize,
    live: usize,
    segments: usize,
}

impl Rows {
    fn len(&self) -> usize {
        self.segments * self.live
    }

    fn next(&self) -> Self {
        match self.m {
            2 => Self {
                m: self.segments,
                live: self.segments,
                segments: 1,
            },
            m => Self {
                m: m / 2,
                live: self.live.div_ceil(2),
                ..*self
            },
        }
    }

    unsafe fn row<'t>(&self, table: &'t [MaybeUninit<u64>], pads: &'t [u64], segment: usize, r: usize) -> &'t [u64] {
        if r < self.live {
            let row = &table[(self.live * segment + r) * ROW..][..ROW];
            unsafe { row.assume_init_ref() }
        } else {
            &pads[segment * ROW..][..ROW]
        }
    }
}

struct Quad([F128; 6]);

impl Quad {
    fn at(&self, r: F128) -> (F128, F128) {
        let [f0, f1, q01, q02, q13, q0123] = self.0;
        let r2 = r.square();
        (
            f0 + r * (f0 + f1 + q01) + r2 * q01,
            q02 + r * (q02 + q13 + q0123) + r2 * q0123,
        )
    }
}

#[derive(Clone, Copy, Default)]
struct F128Sums([F128Unreduced; 8]);

impl F128Sums {
    #[inline]
    fn add_weighted(&mut self, terms: [F128; 8], eq: F128) {
        for (s, t) in self.0.iter_mut().zip(terms) {
            *s ^= eq.mul_unreduced(t);
        }
    }

    fn merge(mut self, other: Self) -> Self {
        for (a, b) in self.0.iter_mut().zip(other.0) {
            *a ^= b;
        }
        self
    }
}

pub struct Scratch {
    table: Vec<MaybeUninit<u64>>,
    pads: Vec<u64>,
}

impl Scratch {
    pub fn new(shape: Shape) -> Self {
        let y_vars = (shape.n_log() - 4) + shape.seg_log();
        let rows = 1usize << (y_vars - SKIP);
        // Pass 1 folds 4→1 (`rows / 4`) whenever `m = 2 * n_blocks >= 4` (i.e. `rows >= 4`),
        // saving 52.4 MiB at N_LOG=20 and 13.1 MiB at N_LOG=18 vs the old `rows / 2` over-allocation!
        let dst_rows = if 2 * shape.n_blocks() >= 4 {
            (rows / 4).max(1)
        } else {
            (rows / 2).max(1)
        };
        let table = uninit_huge_vec(rows * ROW + dst_rows * ROW);
        let pads = vec![0u64; ROW << shape.seg_log()];
        Self { table, pads }
    }
}

fn bind(ps: &mut ProverState, coeffs: &[F128; 3], value: &mut F128, point: &mut Vec<F128>) -> F128 {
    ps.add_round_poly(coeffs, true);
    let challenge = ps.sample();
    *value = poly_eval(coeffs, challenge);
    point.push(challenge);
    challenge
}

fn round_coefficients(zero: F128, infinity: F128, value: F128, r: F128) -> [F128; 3] {
    let (c0, c2) = (zero, infinity);
    let c1 = (value + c0) * r.inv() + c2;
    [c0, c1, c2]
}

fn local_round(tables: &[[F128; 4]], kappa: F128) -> [F128; 4] {
    let mut h = [F128::ZERO; 4];
    for pair in tables.as_chunks::<2>().0 {
        let [w, t0, t1, t2] = std::array::from_fn(|k| (pair[0][k], pair[0][k] + pair[1][k]));
        let u = (kappa + t1.0, t1.1);
        let a = [
            kappa * t0.0 + u.0 * t2.0,
            kappa * t0.1 + u.0 * t2.1 + u.1 * t2.0,
            u.1 * t2.1,
        ];
        h[0] += w.0 * a[0];
        h[1] += w.0 * a[1] + w.1 * a[0];
        h[2] += w.0 * a[2] + w.1 * a[1];
        h[3] += w.1 * a[2];
    }
    h
}

thread_local! {
    static TLS_QUAD_ROWS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    static TLS_KY_QUAD: RefCell<Box<KyQuad>> = RefCell::new(Box::new(KyQuad {
        c0: [[0u64; 320]; 4],
        c1: [[0u64; 320]; 4],
    }));
}

#[inline]
fn with_quad_rows<R>(len: usize, f: impl FnOnce(&mut [u64]) -> R) -> R {
    TLS_QUAD_ROWS.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < len {
            buf.resize(len, 0);
        }
        f(&mut buf[..len])
    })
}

#[inline]
fn with_ky_quad<R>(f: impl FnOnce(&mut KyQuad) -> R) -> R {
    TLS_KY_QUAD.with(|cell| f(&mut cell.borrow_mut()))
}

#[repr(C, align(64))]
struct KyQuad {
    c0: [[u64; 320]; 4],
    c1: [[u64; 320]; 4],
}

/// Pass 0 (`Tables`): Standard-basis `RowMapsF128` + Cyclic-5 `alpha` scaling + `quad_sums`
/// + L3-aware contiguous NT stores (`> 16 MiB` streams to DRAM, `<= 16 MiB` stays hot in L3!).
#[allow(clippy::too_many_arguments)]
fn pass_tables_tiled(
    witness: &TurboWitness,
    rounds: &[usize],
    row_maps: &RowMapsF128,
    round_f128: &RoundF128,
    to: Rows,
    dst: &mut [MaybeUninit<u64>],
    pads: &mut [u64],
    point: &[F128],
) -> ((F128, F128), Option<Quad>) {
    // Zero non-existent segment slots if seg_log rounds up.
    dst[rounds.len() * to.live * ROW..to.len() * ROW].fill(MaybeUninit::new(0));
    pads[rounds.len() * ROW..].fill(0);

    let written = witness.written();
    if written < witness.shape.n_blocks() {
        with_advance_scratch(|adv| {
            for (pad, &r) in pads.as_chunks_mut::<ROW>().0.iter_mut().zip(rounds) {
                row_maps.rows_scaled(witness.layer_into(r, written, adv), pad, 1, round_f128);
            }
        });
    }

    let to_active = Rows {
        segments: rounds.len(),
        ..to
    };
    let group = to_active.m.min(4);
    let eq = eq_table(if group == 4 { &point[1..] } else { point });
    let (tasks, groups) = (to_active.live.div_ceil(group), to_active.m / group);
    let ptr = parallel::SendPtr(dst[..to_active.len() * ROW].as_mut_ptr());
    let use_stream = to_active.len() * ROW * std::mem::size_of::<u64>() > (16 << 20);

    let mut sums = crate::l3::map_reduce_with_state(
        to_active.segments * tasks,
        || (),
        F128Sums::default,
        |(), sums, task| {
            let (segment, t) = (task % to_active.segments, task / to_active.segments);
            let r_start = group * t;
            let n = (to_active.live - r_start).min(group);
            let round_idx = rounds[segment];
            let stream = use_stream.then(Stream::new);

            with_quad_rows(group * ROW, |rows| {
                with_advance_scratch(|adv| {
                    if n == 4 {
                        let (blk0, blk1) = witness.layer_into_pair(round_idx, r_start / 2, r_start / 2 + 1, adv);
                        row_maps.rows_scaled_quad(blk0, blk1, rows, round_f128);
                    } else {
                        for (g, chunk) in rows[..n * ROW]
                            .as_chunks_mut::<{ 2 * ROW }>()
                            .0
                            .iter_mut()
                            .enumerate()
                        {
                            let blk = witness.layer_into(round_idx, r_start / 2 + g, adv);
                            row_maps.rows_scaled(blk, chunk, 2, round_f128);
                        }
                        if n % 2 == 1 {
                            let off = (n - 1) * ROW;
                            let blk = witness.layer_into(round_idx, r_start / 2 + n / 2, adv);
                            row_maps.rows_scaled(blk, &mut rows[off..off + ROW], 1, round_f128);
                        }
                    }
                });
                let row_ref = |k: usize| {
                    if k % group < n {
                        &rows[(k % group) * ROW..][..ROW]
                    } else {
                        &pads[segment * ROW..][..ROW]
                    }
                };
                let terms = round_f128.quad_sums(std::array::from_fn(row_ref));
                sums.add_weighted(terms, eq[groups * segment + t]);
                let out = unsafe { ptr.slice((to_active.live * segment + r_start) * ROW, n * ROW) };
                if let Some(ref st) = stream {
                    st.copy(out, &rows[..n * ROW]);
                } else {
                    out.write_copy_of_slice(&rows[..n * ROW]);
                }
            });
        },
        F128Sums::merge,
    );

    if tasks < groups {
        for (pad, eq_seg) in pads.as_chunks::<ROW>().0.iter().zip(eq.chunks_exact(groups)) {
            let terms = round_f128.quad_sums([pad; 4]);
            sums.add_weighted(terms, eq_seg[tasks..].iter().sum());
        }
    }

    let [f0, q01, f2, q23, f1, q02, q13, q0123] = sums.0.map(F128Unreduced::reduce);
    if group < 4 {
        return ((f0, q01), None);
    }
    (
        (interp(f0, f2, point[0]), interp(q01, q23, point[0])),
        Some(Quad([f0, f1, q01, q02, q13, q0123])),
    )
}

/// Fold pass (`Tail`): `ky`-tiled `20.48 KiB` L1d-resident fold + `quad_sums` + L3-aware stores!
fn pass_fold_f128(
    round_f128: &RoundF128,
    src: &[MaybeUninit<u64>],
    from: Rows,
    dst: &mut [MaybeUninit<u64>],
    pads: &[u64],
    challenges: &[F128],
    point: &[F128],
) -> ((F128, F128), Option<Quad>) {
    let to = challenges.iter().fold(from, |layout, _| layout.next());
    let eq_ch = eq_table(challenges);
    let group = to.m.min(4);
    let eq = eq_table(if group == 4 { &point[1..] } else { point });
    let (tasks, groups) = (to.live.div_ceil(group), to.m / group);
    let ptr = parallel::SendPtr(dst[..to.len() * ROW].as_mut_ptr());
    let use_stream = to.len() * ROW * std::mem::size_of::<u64>() > (16 << 20);

    let mut sums = crate::l3::map_reduce_with_state(
        to.segments * tasks,
        || (),
        F128Sums::default,
        |(), sums, task| {
            let (segment, t) = (task % to.segments, task / to.segments);
            let r_start = group * t;
            let n = (to.live - r_start).min(group);

            // Hot path (`n == 4 && scaled`): tile by `ky in 0..5` (`20.48 KiB` L1d-resident)!
            if n == 4 && round_f128.is_scaled() {
                with_ky_quad(|q| {
                    let zero = unsafe { core::arch::x86_64::_mm512_setzero_si512() };
                    let mut acc_lo = [[zero; 3]; 4];
                    let mut acc_hi = [[zero; 3]; 4];
                    let stream = use_stream.then(Stream::new);
                    let row_base = to.live * segment + r_start;
                    let v0 = to.m * segment + r_start;
                    let row = |v: usize, b: usize| {
                        let u = eq_ch.len() * v + b;
                        unsafe { from.row(src, pads, u / from.m, u % from.m) }
                    };
                    for ky in 0..5 {
                        for r in 0..4 {
                            let v = v0 + r;
                            match eq_ch.len() {
                                2 => fold_row_f128_ky(ky, &mut q.c0[r], &mut q.c1[r], row(v, 0), [(row(v, 1), eq_ch[1])]),
                                _ => fold_row_f128_ky(
                                    ky,
                                    &mut q.c0[r],
                                    &mut q.c1[r],
                                    row(v, 0),
                                    [(row(v, 1), eq_ch[1]), (row(v, 2), eq_ch[2]), (row(v, 3), eq_ch[3])],
                                ),
                            }
                        }
                        let rc0 = q.c0.each_ref().map(|a| a.as_ptr());
                        let rc1 = q.c1.each_ref().map(|a| a.as_ptr());
                        unsafe { round_f128.quad_sums_ky_scaled(ky, rc0, rc1, &mut acc_lo, &mut acc_hi) };
                        let off_ky = 320 * ky;
                        if !use_stream {
                            for r in 0..4 {
                                let row_off = (row_base + r) * ROW;
                                unsafe {
                                    ptr.slice(row_off + off_ky, 320).write_copy_of_slice(&q.c0[r]);
                                    ptr.slice(row_off + BITS + off_ky, 320).write_copy_of_slice(&q.c1[r]);
                                }
                            }
                        } else {
                            // Stage into contiguous `4 * ROW` L2-hot scratch so NT stores emit ONE
                            // contiguous `102.4 KiB` stream (zero 8-way non-contiguous WC-buffer thrashing!).
                            with_quad_rows(4 * ROW, |rows| {
                                for r in 0..4 {
                                    rows[r * ROW + off_ky..][..320].copy_from_slice(&q.c0[r]);
                                    rows[r * ROW + BITS + off_ky..][..320].copy_from_slice(&q.c1[r]);
                                }
                            });
                        }
                    }
                    if let Some(ref st) = stream {
                        with_quad_rows(4 * ROW, |rows| {
                            let out = unsafe { ptr.slice(row_base * ROW, 4 * ROW) };
                            st.copy(out, rows);
                        });
                    }
                    let terms = unsafe { round_f128.finish_quad_sums_scaled(acc_lo, acc_hi) };
                    sums.add_weighted(terms, eq[groups * segment + t]);
                });
                return;
            }

            with_quad_rows(group * ROW, |rows| {
                for (v, out) in (to.m * segment + r_start..).zip(rows[..n * ROW].as_chunks_mut::<ROW>().0) {
                    let row = |b: usize| {
                        let u = eq_ch.len() * v + b;
                        unsafe { from.row(src, pads, u / from.m, u % from.m) }
                    };
                    match eq_ch.len() {
                        2 => fold_row_f128(out, row(0), [(row(1), eq_ch[1])]),
                        _ => fold_row_f128(
                            out,
                            row(0),
                            [(row(1), eq_ch[1]), (row(2), eq_ch[2]), (row(3), eq_ch[3])],
                        ),
                    }
                }
                let row_ref = |k: usize| {
                    if k % group < n {
                        &rows[(k % group) * ROW..][..ROW]
                    } else {
                        &pads[segment * ROW..][..ROW]
                    }
                };
                let terms = round_f128.quad_sums(std::array::from_fn(row_ref));
                sums.add_weighted(terms, eq[groups * segment + t]);
                let out = unsafe { ptr.slice((to.live * segment + r_start) * ROW, n * ROW) };
                if use_stream {
                    Stream::new().copy(out, &rows[..n * ROW]);
                } else {
                    out.write_copy_of_slice(&rows[..n * ROW]);
                }
            });
        },
        F128Sums::merge,
    );

    if tasks < groups {
        for (pad, eq_seg) in pads.as_chunks::<ROW>().0.iter().zip(eq.chunks_exact(groups)) {
            let terms = round_f128.quad_sums([pad; 4]);
            sums.add_weighted(terms, eq_seg[tasks..].iter().sum());
        }
    }

    let [f0, q01, f2, q23, f1, q02, q13, q0123] = sums.0.map(F128Unreduced::reduce);
    if group < 4 {
        return ((f0, q01), None);
    }
    (
        (interp(f0, f2, point[0]), interp(q01, q23, point[0])),
        Some(Quad([f0, f1, q01, q02, q13, q0123])),
    )
}

fn prove_layer(
    ps: &mut ProverState,
    witness: &TurboWitness,
    scratch: &mut Scratch,
    step: usize,
    claim: &Claim,
    bd: &mut GkrBreakdown,
) -> Claim {
    let shape = witness.shape;
    let rounds: Vec<usize> = (0..shape.segments()).map(|seg| shape.round(seg, step)).collect();
    let written = witness.written();
    let held = written + usize::from(written < shape.n_blocks());
    let nb = shape.n_blocks();
    let n_tasks = rounds.len() * held;

    // 1. Product polynomial (512-bit AVX-512 Phase 1 + L1d-tiled Phase 2)
    let t = Instant::now();
    let eq_blocks = eq_table(&claim.point[SKIP + 1..]);
    let task_weights: Vec<F128> = (0..n_tasks)
        .map(|task| {
            let (seg, g) = (task % rounds.len(), task / rounds.len());
            let eq = &eq_blocks[nb * seg..][..nb];
            if g < written { eq[g] } else { eq[g..].iter().sum() }
        })
        .collect();
    let prod_kernel = ProductSumsTurbo::new(&claim.weights);
    // Block-major tasks (`g`, then segment) at the same fraction of the range in Product, Skip and Tables: each L3
    // domain keeps its share of the witness blocks across the three passes (`crate::l3`).
    let prod_sums_f128 = crate::l3::map_reduce_with_state(
        n_tasks,
        || (),
        ProductAcc::zero,
        |(), sums, task| {
            let (seg, g) = (task % rounds.len(), task / rounds.len());
            with_product_scratch(|pscratch| {
                with_advance_scratch(|adv| {
                    let blk = witness.layer_into(rounds[seg], g, adv);
                    prod_kernel.block_sums_acc(pscratch, blk, task_weights[task], sums);
                });
            });
        },
        ProductAcc::merge,
    )
    .finalize();
    let per_pack = product_coefficients(&prod_sums_f128);
    let pack_weights = eq_table(&claim.point[..SKIP + 1]);
    let product: [F128; PRODUCT_BITS] =
        std::array::from_fn(|c| (0..PACKS).map(|q| pack_weights[q] * per_pack[q][c]).sum());
    ps.add_scalars(&product);
    let bits = fiat_shamir::grinding_bits(PRODUCT_BITS as u128 - 1);
    let s = ps.grind_sample(bits, |s| s.to_limbs()[1] != 0);
    let mu_s = mu_at(s);
    let kappa: F128 = mu_s.iter().sum();
    let mut value = poly_eval(&product, s);
    bd.product_ms += t.elapsed().as_secs_f64() * 1e3;

    // 2. Skip sums (22-pt tight CRT + 2.75 KiB L1d GFNI direct byte-plane eval + unreduced Karatsuba F128)
    let t = Instant::now();
    let basis = PowerBasis::new(s).expect("an `s` outside `K` has a power basis");
    let binary: [F128; GROUP] = std::array::from_fn(|q| {
        let half = claim.point[SKIP];
        (F128::ONE + half) * poly_eval(&per_pack[q], s) + half * poly_eval(&per_pack[GROUP + q], s)
    });
    let polys: Vec<[u64; 2]> = claim.weights.iter().map(|&w| basis.to_poly(w)).collect();
    let eq_halves_table = eq_table(&claim.point[SKIP..]);
    let skip_eval = SkipEvalGfni128::new(s);
    let skip_weights = SkipWeights::new(&polys);
    let mixed = crate::l3::map_reduce_with_state(
        rounds.len() * written,
        || (),
        SkipAccF128::zero,
        |(), total, task| {
            let (seg, g) = (task % rounds.len(), task / rounds.len());
            let row = g + nb * seg;
            let eq_h = [eq_halves_table[2 * row], eq_halves_table[2 * row + 1]];
            with_skip_scratch(|skip| {
                with_advance_scratch(|adv| {
                    let block = witness.layer_into(rounds[seg], g, adv);
                    skip.run_eval_acc(&skip_weights, &skip_eval, block, eq_h, total);
                });
            });
        },
        SkipAccF128::merge,
    )
    .finalize();
    let mut sums = vec![F128::ZERO; TERNARY];
    for (sl, p) in mixed_points().into_iter().enumerate() {
        sums[p] = mixed[sl];
    }
    for (q, &v) in binary.iter().enumerate() {
        sums[ternary(q)] = v;
    }
    let mut point = Vec::with_capacity(claim.point.len());
    for i in 0..SKIP {
        let later = eq_table(&claim.point[i + 1..SKIP]);
        let mut h = [F128::ZERO; 3];
        for (b, &eq) in later.iter().enumerate() {
            for (d, h) in h.iter_mut().enumerate() {
                *h += eq * sums[d + 3 * ternary(b)];
            }
        }
        let coeffs = [h[0], h[0] + h[1] + h[2], h[2]];
        let challenge = bind(ps, &coeffs, &mut value, &mut point);
        sums = sums
            .as_chunks::<3>()
            .0
            .iter()
            .map(|v| v[0] + challenge * (v[0] + v[1]) + (challenge.square() + challenge) * v[2])
            .collect();
    }
    bd.skip_ms += t.elapsed().as_secs_f64() * 1e3;

    // 3. Tables (Pass 0): Standard-basis F128 RowMaps + L1d row-tiled 3-cofactor quad_sums
    let t = Instant::now();
    let round_f128 = RoundF128::new(&claim.weights, kappa);
    let fold_f128: [F128; GROUP] = eq_table(&point).try_into().expect("GROUP weights");
    let row_maps = RowMapsF128::new(&mu_s, &fold_f128);
    let mut layout = Rows {
        m: 2 * shape.n_blocks(),
        live: 2 * written,
        segments: 1 << shape.seg_log(),
    };
    let (mut src, mut dst) = scratch.table.split_at_mut(layout.m * layout.segments * ROW);
    let pads = &mut scratch.pads;
    let (mut values, mut quad) = pass_tables_tiled(
        witness,
        &rounds,
        &row_maps,
        &round_f128,
        layout,
        src,
        pads,
        &claim.point[SKIP + 1..],
    );
    bd.tables_ms += t.elapsed().as_secs_f64() * 1e3;

    // 4. Tail (Passes 1..): Standard-basis F128 fold_row + 3-cofactor quad_sums
    let t = Instant::now();
    let mut bound = Vec::with_capacity(2);
    for i in SKIP..claim.point.len() {
        let coeffs = round_coefficients(values.0, values.1, value, claim.point[i]);
        let challenge = bind(ps, &coeffs, &mut value, &mut point);
        bound.push(challenge);
        if let Some(q) = quad.take() {
            values = q.at(challenge);
            continue;
        }
        let later = claim.point.get(i + 2..).unwrap_or(&[]);
        (values, quad) = pass_fold_f128(&round_f128, src, layout, dst, pads, &bound, later);
        layout = bound.drain(..).fold(layout, |l, _| l.next());
        (src, dst) = (dst, src);
    }
    let final_row = unsafe { src[..ROW].assume_init_ref() };
    bd.tail_ms += t.elapsed().as_secs_f64() * 1e3;

    // 5. Local sumcheck (already in standard F128 — unscale the single final row in ~2 us!)
    let t = Instant::now();
    let t0: Vec<F128> = (0..BITS)
        .map(|j| F128::new(final_row[j], final_row[BITS + j]) * round_f128.unscale_factor(j))
        .collect();
    let mut tables: Vec<[F128; 4]> = (0..BITS)
        .map(|j| [claim.weights[j], t0[j], t0[along(j, 1)], t0[along(j, 2)]])
        .collect();
    let mut local = Vec::with_capacity(LOCAL_BITS);
    for _ in 0..LOCAL_BITS {
        if tables.len() % 2 == 1 {
            tables.push([F128::ZERO; 4]);
        }
        let coeffs = local_round(&tables, kappa);
        ps.add_round_poly(&coeffs, false);
        let challenge = ps.sample();
        local.push(challenge);
        tables = tables
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[lo, hi]| std::array::from_fn(|k| interp(lo[k], hi[k], challenge)))
            .collect();
    }
    let t_vals = [1, 2, 3].map(|k| tables[0][k]);
    ps.add_scalars(&t_vals);
    ps.grind(fiat_shamir::grinding_bits(2));
    let beta = ps.sample();
    bd.local_ms += t.elapsed().as_secs_f64() * 1e3;

    Claim {
        value: t_vals[0] + beta * (t_vals[1] + beta * t_vals[2]),
        mu: mu_s,
        point,
        weights: linear_transpose(&chi_weights(&eq_table(&local), beta)),
    }
}

// ============================================================================
// Openings (`Outputs` + `Openings`), zero-lane aware!
// ============================================================================

fn slot_weights(shape: Shape, claim: &Claim, first: usize, count: usize) -> Vec<F128> {
    let pack_vars = shape.n_log() - 4;
    let segments = eq_table(&claim.point[pack_vars..]);
    let mut out = vec![F128::ZERO; 64 << shape.slot_log()];
    for segment in 0..count {
        let base = 64 * STATE_LANES * (first + segment);
        for j in 0..BITS {
            out[base + j] = segments[segment] * claim.weights[j];
        }
    }
    out
}

fn word_weights(shape: Shape, claim: &Claim) -> Vec<F128> {
    slot_weights(shape, claim, 1, shape.segments() - 1)
        .into_iter()
        .step_by(64)
        .collect()
}

/// Evaluates `mle_eval` ONLY on the committed active lanes (`committed.len() / n`, e.g. 50 instead of 64!)
/// with shared `packed_eq(&instance[..10])` + `eq_table(&instance[10..])` and load-balanced 64-row chunks
/// (eliminating 50× redundant `packed_eq` builds and 50-on-32-thread tail imbalance!).
fn output_claim_turbo(shape: Shape, committed: &[F64], instance: &[F128], claim: &Claim) -> (Vec<F128>, F128) {
    const LOW_VARS: usize = 10;
    const CHUNK_ROWS: usize = 64;
    let n = shape.n();
    let total_slots = 1usize << shape.slot_log();
    let active_slots = (committed.len() / n).min(total_slots);
    let mut words = vec![F128::ZERO; total_slots];
    if instance.len() >= LOW_VARS {
        let low = crate::pcs_turbo::PackedEqTurbo::new(&instance[..LOW_VARS]);
        let high = eq_table(&instance[LOW_VARS..]);
        let n_rows = high.len();
        let chunks_per_slot = n_rows.div_ceil(CHUNK_ROWS);
        let partials: Vec<F128> = parallel::map_collect(active_slots * chunks_per_slot, |task| {
            let slot = task / chunks_per_slot;
            let ci = task % chunks_per_slot;
            let r0 = ci * CHUNK_ROWS;
            let r1 = (r0 + CHUNK_ROWS).min(n_rows);
            let col = &committed[slot * n..][..n];
            low.eval_rows(col, &high, r0, r1, LOW_VARS)
        });
        for (slot, chunk) in partials.chunks_exact(chunks_per_slot).enumerate() {
            words[slot] = chunk.iter().copied().sum();
        }
    } else {
        let active_words = parallel::map_collect(active_slots, |slot| {
            mle_eval(&committed[slot * n..][..n], instance)
        });
        words[..active_slots].copy_from_slice(&active_words);
    }
    let value = dot(&words, &word_weights(shape, claim));
    (words, value)
}

fn round_values(a: &[F128], b: &[F128], width: usize) -> (F128, F128) {
    let mut zero = F128::ZERO;
    let mut infinity = F128::ZERO;
    for (a, b) in a.chunks_exact(2 * width).zip(b.chunks_exact(2 * width)) {
        for j in 0..width {
            zero += a[j] * b[j];
            infinity += (a[j] + a[width + j]) * (b[j] + b[width + j]);
        }
    }
    (zero, infinity)
}

fn fold_small(table: &[F128], width: usize, challenge: F128) -> Vec<F128> {
    table
        .chunks_exact(2 * width)
        .flat_map(|pair| (0..width).map(move |j| interp(pair[j], pair[width + j], challenge)))
        .collect()
}

fn prove_rounds(
    ps: &mut ProverState,
    mut a: Vec<F128>,
    mut b: Vec<F128>,
    width: usize,
    scale: F128,
    value: &mut F128,
) -> (Vec<F128>, Vec<F128>, Vec<F128>) {
    let mut point = Vec::new();
    while a.len() > width {
        let (zero, infinity) = round_values(&a, &b, width);
        let (zero, infinity) = (scale * zero, scale * infinity);
        let coeffs = [zero, *value + infinity, infinity];
        ps.add_round_poly(&coeffs, false);
        let challenge = ps.sample();
        *value = poly_eval(&coeffs, challenge);
        point.push(challenge);
        a = fold_small(&a, width, challenge);
        b = fold_small(&b, width, challenge);
    }
    (a, b, point)
}

fn open_outputs(
    ps: &mut ProverState,
    shape: Shape,
    instance: &[F128],
    claim: &Claim,
    mut value: F128,
    words: Vec<F128>,
) -> WordOpening {
    let (word, _, slot) = prove_rounds(ps, words, word_weights(shape, claim), 1, F128::ONE, &mut value);
    let word = word[0];
    ps.add_scalar(word);
    WordOpening {
        point: [instance, &slot].concat(),
        value: word,
    }
}

/// Fast `fold_packs` reading directly from `committed` (eliminates storing round 0 AND eliminates
/// recomputing Chi+Iota on round 12!).
///
/// For each lane `s in 0..shape.slots()`, `committed[s * n .. (s + 1) * n]` already holds all `n`
/// instances' 64-bit words of that committed state. One task per lane transposes each 512-instance
/// block in L1 (`8 × transpose64_avx512`) and runs `BitFold::fold_columns` over 16 4-bit-slice groups!
fn fold_packs_from_committed(shape: Shape, committed: &[F64], written: usize, point: &[F128]) -> Vec<F128> {
    let n = shape.n();
    let padding = eq_table(&point[5..])[written..].iter().sum();
    let run_vars = (point.len() - 5).min(3);
    let (low, runs) = (eq_table(&point[..5 + run_vars]), eq_table(&point[5 + run_vars..]));
    let weights: Vec<F128> = (0..8 * 32)
        .map(|b| {
            let (block, p, w) = (b / 32, (b / 8) % 4, b % 8);
            low.get(32 * block + 4 * w + p).copied().unwrap_or(F128::ZERO)
        })
        .collect();
    let fold = BitFold::new(&weights);

    let n_runs = written.div_ceil(1 << run_vars);
    // Split each lane across `splits` run-chunks (`50 * splits` tasks on 32 threads) to eliminate
    // 50-on-32-thread tail imbalance while keeping each task's memory reads contiguous!
    let splits = if n_runs >= 16 { 4 } else if n_runs >= 4 { 2 } else { 1 };
    let runs_per_split = n_runs.div_ceil(splits);
    let slots = shape.slots();
    let partials: Vec<[[F128; BF_ROWS]; 16]> = parallel::map_collect(slots * splits, |task| {
        let lane = task / splits;
        let sp = task % splits;
        let run_lo = sp * runs_per_split;
        let run_hi = (run_lo + runs_per_split).min(n_runs);
        let col_slice = &committed[lane * n..][..n];
        let mut acc = [[F128Unreduced::ZERO; BF_ROWS]; 16];
        let mut cols = [[[0u8; BF_ROWS]; 32]; 16];
        let mut rows64 = [0u64; 64];
        let mut bit_words = [[0u64; BLOCK_WORDS]; 64];

        for run in run_lo..run_hi {
            let scale = runs[run];
            let n_blks = (1 << run_vars).min(written - (run << run_vars));
            for c in cols.iter_mut() {
                *c = [[0u8; BF_ROWS]; 32];
            }
            for blk in 0..n_blks {
                let g = (run << run_vars) + blk;
                let base = g * 512;
                for w in 0..BLOCK_WORDS {
                    let src = &col_slice[base + 64 * w..][..64];
                    rows64.copy_from_slice(primitives::cast_slice::<F64, u64>(src));
                    unsafe { transpose64_avx512(&mut rows64) };
                    for z in 0..64 {
                        bit_words[z][w] = rows64[z];
                    }
                }
                for grp in 0..16 {
                    for dz in 0..4 {
                        let mut gathered = [0u8; 64];
                        let bytes: &[u8; 64] = &primitives::cast_slice::<u64, [u8; 64]>(&bit_words[4 * grp + dz])[0];
                        primitives::bits::bit_transpose_64bytes(bytes, &mut gathered);
                        for (p, gathered) in gathered.as_chunks::<16>().0.iter().enumerate() {
                            cols[grp][4 * blk + p][16 * dz..][..16].copy_from_slice(gathered);
                        }
                    }
                }
            }
            for grp in 0..16 {
                let mut sums = [F128::ZERO; BF_ROWS];
                fold.fold_columns(&cols[grp], &mut sums);
                for (a, s) in acc[grp].iter_mut().zip(sums) {
                    *a ^= scale.mul_unreduced(s);
                }
            }
        }
        std::array::from_fn(|grp| std::array::from_fn(|r| acc[grp][r].reduce()))
    });

    let mut out = vec![F128::ZERO; (16 * 64) << shape.slot_log()];
    for lane in 0..slots {
        let pad_word = if written < shape.n_blocks() {
            committed[lane * n + written * 512].0
        } else {
            0
        };
        for grp in 0..16 {
            let z = 4 * grp;
            for r in 0..BF_ROWS {
                let mut sum = F128::ZERO;
                for sp in 0..splits {
                    sum += partials[lane * splits + sp][grp][r];
                }
                if written < shape.n_blocks() && ((pad_word >> (z + r / 16)) & 1 == 1) {
                    sum += padding;
                }
                out[(r % 16 + 16 * lane) * 64 + z + r / 16] = sum;
            }
        }
    }
    out
}

fn open_inputs(ps: &mut ProverState, witness: &TurboWitness, committed: &[F64], claim: &Claim) -> Opening {
    let shape = witness.shape;
    let pack_vars = shape.n_log() - 4;
    let pack = &claim.point[..pack_vars];
    let folded = fold_packs_from_committed(shape, committed, witness.written(), pack);
    let weights = slot_weights(shape, claim, 0, shape.segments());
    let per_instance: Vec<F128> = (0..16)
        .map(|i| {
            (0..1usize << shape.slot_log())
                .map(|slot| dot(&folded[(i + 16 * slot) * 64..][..64], &weights[slot * 64..][..64]))
                .sum()
        })
        .collect();
    let mut value = claim.value;
    let (_, mu, low) = prove_rounds(ps, per_instance, claim.mu.to_vec(), 1, F128::ONE, &mut value);
    let mut at_instance = vec![F128::ZERO; 64 << shape.slot_log()];
    let low_eq = eq_table(&low);
    for (slot, out) in at_instance.as_chunks_mut::<64>().0.iter_mut().enumerate().take(shape.slots()) {
        for i in 0..16 {
            for z in 0..64 {
                out[z] += low_eq[i] * folded[(i + 16 * slot) * 64 + z];
            }
        }
    }
    // Only evaluate spare slots if `committed` carries data past `shape.slots() * n`!
    let n = shape.n();
    if committed.len() > shape.slots() * n {
        let spare_slice = &committed[shape.slots() * n..];
        if spare_slice.iter().any(|w| w.0 != 0) {
            const CHUNK_VARS: usize = 8;
            let spare = spare_slice.len() / n;
            let instance = [&low[..], pack].concat();
            let (low_i, high_i) = instance.split_at(CHUNK_VARS);
            let (fold_bf, high_eq) = (BitFold::new(&eq_table(low_i)), eq_table(high_i));
            let slices = parallel::fold_reduce(
                (n >> CHUNK_VARS) * spare,
                || vec![[F128Unreduced::ZERO; 64]; spare],
                |acc, task| {
                    let (chunk, slot) = (task / spare, task % spare);
                    let steps = &spare_slice[slot * n + (chunk << CHUNK_VARS)..][..1 << CHUNK_VARS];
                    let mut cols = [[0u8; BF_ROWS]; (1 << CHUNK_VARS) / 8];
                    for (col, steps) in cols.iter_mut().zip(steps.as_chunks::<8>().0) {
                        primitives::bits::bit_transpose_64bytes(&primitives::cast_slice::<F64, [u8; 64]>(steps)[0], col);
                    }
                    let mut sums = [F128::ZERO; BF_ROWS];
                    fold_bf.fold_columns(&cols, &mut sums);
                    for (acc, sum) in acc[slot].iter_mut().zip(sums) {
                        *acc ^= high_eq[chunk].mul_unreduced(sum);
                    }
                },
                |mut a, b| {
                    for (a, b) in a.iter_mut().flatten().zip(b.iter().flatten()) {
                        *a ^= *b;
                    }
                    a
                },
            );
            for (slot, slice) in slices.into_iter().enumerate() {
                at_instance[(shape.slots() + slot) * 64..][..64]
                    .copy_from_slice(&slice.map(F128Unreduced::reduce));
            }
        }
    }
    let (slices, _, slot) = prove_rounds(ps, at_instance, weights, 64, mu[0], &mut value);
    ps.add_scalars(&slices);
    Opening {
        point: [&low, pack, &slot].concat(),
        slices,
    }
}

/// Run the entire Turbo GKR proof (`Outputs` + `12× Layer` + `Openings`), returning `(Openings, GkrBreakdown)`.
pub fn prove_gkr_turbo(
    witness: &TurboWitness,
    ps: &mut ProverState,
    committed: &[F64],
    output: &OutputClaim,
) -> (Openings, GkrBreakdown) {
    let mut scratch = Scratch::new(witness.shape);
    prove_gkr_turbo_with_scratch(witness, ps, committed, output, &mut scratch)
}

/// Run the entire Turbo GKR proof reusing a persistent pre-faulted THP `Scratch`!
pub fn prove_gkr_turbo_with_scratch(
    witness: &TurboWitness,
    ps: &mut ProverState,
    committed: &[F64],
    output: &OutputClaim,
    scratch: &mut Scratch,
) -> (Openings, GkrBreakdown) {
    let shape = witness.shape;
    let mut bd = GkrBreakdown::default();

    ps.grind(fiat_shamir::grinding_bits((shape.seg_log() + LANE_BITS) as u128));
    let (segment, r_lane) = (ps.sample_vec(shape.seg_log()), ps.sample_vec(LANE_BITS));

    let point = [&output.instance[4..], &segment[..]].concat();
    let mut first = first_claim(&output.instance[..4], point, &r_lane);
    let last = eq_table(&segment)[shape.segments() - 1];
    first.value = last * dot(&eq_table(&r_lane)[..STATE_LANES], &output.lanes);

    let instance = &output.instance;
    let t = Instant::now();
    let (folded, committed_value) = output_claim_turbo(shape, committed, instance, &first);
    bd.outputs_ms = t.elapsed().as_secs_f64() * 1e3;

    if shape.segments() > 1 {
        ps.add_scalar(committed_value);
    }
    first.value += committed_value;

    let mut claim = first.clone();
    for step in 0..shape.depth() {
        claim = prove_layer(ps, witness, scratch, step, &claim, &mut bd);
    }

    let t = Instant::now();
    let outputs = (shape.segments() > 1)
        .then(|| open_outputs(ps, shape, instance, &first, committed_value, folded));
    let inputs = open_inputs(ps, witness, committed, &claim);
    bd.openings_ms = t.elapsed().as_secs_f64() * 1e3;

    (Openings { outputs, inputs }, bd)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_sizing_covers_pass0_and_pass1_for_all_shapes() {
        for n_log in [10usize, 12, 14, 16] {
            let shape = Shape::new(n_log, 12);
            let scratch = Scratch::new(shape);
            let m = 2 * shape.n_blocks();
            let segments = 1usize << shape.seg_log();
            let pass0_rows = m * segments;
            let pass1_rows = if m >= 4 { (pass0_rows / 4).max(1) } else { (pass0_rows / 2).max(1) };
            assert!(
                scratch.table.len() >= (pass0_rows + pass1_rows) * ROW,
                "Scratch too small for n_log={n_log}: {} < {}",
                scratch.table.len(),
                (pass0_rows + pass1_rows) * ROW
            );
            assert_eq!(scratch.pads.len(), ROW << shape.seg_log());
        }
    }
}
