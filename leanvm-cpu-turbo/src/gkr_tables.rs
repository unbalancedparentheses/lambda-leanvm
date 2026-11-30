//! Standard-basis `F128` table maps, ZERO-SPILL 3-cofactor `quad_sums`, and `fold_row` (AVX-512 + GFNI).
//!
//! All inner helpers rely on `-C target-cpu=native` (globally enabling AVX-512F/BW/GFNI/VPCLMULQDQ)
//! so `#[inline(always)]` works cleanly and LLVM keeps all accumulators pinned in ZMM registers.

// AVX-512's own intrinsics, or on AVX2 + GFNI the same surface over two YMM registers.
#[cfg(turbo_avx512)]
use core::arch::x86_64::*;
#[cfg(not(turbo_avx512))]
use crate::simd512::*;
use std::sync::OnceLock;

#[cfg(turbo_avx512)]
use primitives::bits::transpose_bytes16x16_per_lane512;
use primitives::field::gf2_64::reduce as reduce_f64;
#[cfg(turbo_avx512)]
use primitives::field::gf2_64x2::x86_64::{reduce_halves512, times_x512};
use primitives::field::F128;
use verifier::keccak::BITS;

use keccak_gkr::kernels::GROUP;

const BLOCK_WORDS: usize = 8;
pub const ROW: usize = 2 * BITS;
const GROUP_BYTES: usize = 32;
const VALUE_BYTES: usize = 16;
const LANE_POS: usize = 64;

/// Standard-basis `F128` byte maps for `Layer::table` (Pass 0).
pub struct RowMapsF128 {
    matrices: [[u64; VALUE_BYTES]; GROUP_BYTES],
}

impl RowMapsF128 {
    pub fn new(mu_s: &[F128; 16], fold: &[F128; GROUP]) -> Self {
        let mut images = [[0u64; 2]; 16 * GROUP];
        for q in 0..GROUP {
            for i in 0..16 {
                images[16 * q + i] = (mu_s[i] * fold[q]).to_limbs();
            }
        }
        let bit = |image: usize, n: usize| ((images[image][n / 64] >> (n % 64)) & 1) as u8;
        let matrices = std::array::from_fn(|t| {
            std::array::from_fn(|o| {
                (0..8).fold(0u64, |m, k| {
                    let row = (0..8).fold(0u8, |row, c| {
                        row | (bit(16 * (t / 2) + 8 * (t % 2) + c, 8 * o + k) << c)
                    });
                    m | (u64::from(row) << (8 * (7 - k)))
                })
            })
        });
        Self { matrices }
    }

    /// Build `halves` (1 or 2) rows and fuse Cyclic-5 `alpha` scaling in registers before storing
    /// (eliminating an entire `102.4 KiB` L1d read+write pass per 4-row quad!).
    pub fn rows_scaled(&self, block: &[u64], rows: &mut [u64], halves: usize, round: &RoundF128) {
        assert!(block.len() >= BITS * BLOCK_WORDS && halves <= 2 && rows.len() >= halves * ROW);
        let scale = round.scaled.then_some(round);
        unsafe { self.rows_avx512(block, rows, halves, scale) };
    }

    /// Build ALL 4 rows of a quad (`blk0` halves 0,1 + `blk1` halves 0,1) together:
    /// shares 100% of GFNI matrix broadcasts (`512 -> 256` per block!) AND 100% of `alpha` loads
    /// across all 4 rows in registers (`16` ZMM accs, zero spills)!
    pub fn rows_scaled_quad(&self, blk0: &[u64], blk1: &[u64], rows: &mut [u64], round: &RoundF128) {
        assert!(
            blk0.len() >= BITS * BLOCK_WORDS && blk1.len() >= BITS * BLOCK_WORDS && rows.len() >= 4 * ROW,
            "rows_scaled_quad slice too short"
        );
        let scale = round.scaled.then_some(round);
        unsafe { self.rows_quad_avx512(blk0, blk1, rows, scale) };
    }

    unsafe fn rows_quad_avx512(&self, blk0: &[u64], blk1: &[u64], rows: &mut [u64], scale: Option<&RoundF128>) {
        for g in 0..BITS / LANE_POS {
            let y0 = unsafe { transpose_position_bytes(blk0.as_ptr().add(LANE_POS * g * BLOCK_WORDS)) };
            let y1 = unsafe { transpose_position_bytes(blk1.as_ptr().add(LANE_POS * g * BLOCK_WORDS)) };
            let (a0, a1, a2, a3) =
                self.accumulate_quad_4(&y0[..GROUP_BYTES], &y0[GROUP_BYTES..], &y1[..GROUP_BYTES], &y1[GROUP_BYTES..], 0);
            let (b0, b1, b2, b3) =
                self.accumulate_quad_4(&y0[..GROUP_BYTES], &y0[GROUP_BYTES..], &y1[..GROUP_BYTES], &y1[GROUP_BYTES..], 4);
            let w0 = [
                byte_planes_to_words(&[a0[0], a0[1], a0[2], a0[3], b0[0], b0[1], b0[2], b0[3]]),
                byte_planes_to_words(&[a1[0], a1[1], a1[2], a1[3], b1[0], b1[1], b1[2], b1[3]]),
                byte_planes_to_words(&[a2[0], a2[1], a2[2], a2[3], b2[0], b2[1], b2[2], b2[3]]),
                byte_planes_to_words(&[a3[0], a3[1], a3[2], a3[3], b3[0], b3[1], b3[2], b3[3]]),
            ];
            let (c0, c1, c2, c3) =
                self.accumulate_quad_4(&y0[..GROUP_BYTES], &y0[GROUP_BYTES..], &y1[..GROUP_BYTES], &y1[GROUP_BYTES..], 8);
            let (d0, d1, d2, d3) = self.accumulate_quad_4(
                &y0[..GROUP_BYTES],
                &y0[GROUP_BYTES..],
                &y1[..GROUP_BYTES],
                &y1[GROUP_BYTES..],
                12,
            );
            let w1 = [
                byte_planes_to_words(&[c0[0], c0[1], c0[2], c0[3], d0[0], d0[1], d0[2], d0[3]]),
                byte_planes_to_words(&[c1[0], c1[1], c1[2], c1[3], d1[0], d1[1], d1[2], d1[3]]),
                byte_planes_to_words(&[c2[0], c2[1], c2[2], c2[3], d2[0], d2[1], d2[2], d2[3]]),
                byte_planes_to_words(&[c3[0], c3[1], c3[2], c3[3], d3[0], d3[1], d3[2], d3[3]]),
            ];

            let base = LANE_POS * g;
            let dst0: [*mut u64; 4] = std::array::from_fn(|q| unsafe { rows.as_mut_ptr().add(q * ROW + base) });
            let dst1: [*mut u64; 4] =
                std::array::from_fn(|q| unsafe { rows.as_mut_ptr().add(q * ROW + BITS + base) });
            if let Some(rnd) = scale {
                let a0p = rnd.alpha0.as_ptr();
                let a1p = rnd.alpha1.as_ptr();
                let asp = rnd.alphas.as_ptr();
                for r in 0..8 {
                    let off = base + 8 * r;
                    let u = unsafe {
                        [
                            _mm512_loadu_si512(a0p.add(off).cast()),
                            _mm512_loadu_si512(a1p.add(off).cast()),
                        ]
                    };
                    let us = unsafe { _mm512_loadu_si512(asp.add(off).cast()) };
                    for q in 0..4 {
                        let v = [w0[q][r], w1[q][r]];
                        let vs = unsafe { _mm512_xor_si512(v[0], v[1]) };
                        let p = mul1_reduce(u, us, v, vs);
                        unsafe {
                            _mm512_storeu_si512(dst0[q].add(8 * r).cast(), p[0]);
                            _mm512_storeu_si512(dst1[q].add(8 * r).cast(), p[1]);
                        }
                    }
                }
            } else {
                for r in 0..8 {
                    for q in 0..4 {
                        unsafe {
                            _mm512_storeu_si512(dst0[q].add(8 * r).cast(), w0[q][r]);
                            _mm512_storeu_si512(dst1[q].add(8 * r).cast(), w1[q][r]);
                        }
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn accumulate_quad_4(
        &self,
        y0: &[__m512i],
        y1: &[__m512i],
        y2: &[__m512i],
        y3: &[__m512i],
        o_base: usize,
    ) -> ([__m512i; 4], [__m512i; 4], [__m512i; 4], [__m512i; 4]) {
        unsafe {
            let z = _mm512_setzero_si512();
            let (mut acc0, mut acc1, mut acc2, mut acc3) = ([z; 4], [z; 4], [z; 4], [z; 4]);
            for t in (0..GROUP_BYTES).step_by(2) {
                let (x00, x01) = (y0[t], y0[t + 1]);
                let (x10, x11) = (y1[t], y1[t + 1]);
                let (x20, x21) = (y2[t], y2[t + 1]);
                let (x30, x31) = (y3[t], y3[t + 1]);
                let (m0, m1) = (&self.matrices[t], &self.matrices[t + 1]);
                for k in 0..4 {
                    let o = o_base + k;
                    let mv0 = _mm512_set1_epi64(m0[o] as i64);
                    let mv1 = _mm512_set1_epi64(m1[o] as i64);
                    acc0[k] = _mm512_ternarylogic_epi64::<0x96>(
                        acc0[k],
                        _mm512_gf2p8affine_epi64_epi8::<0>(x00, mv0),
                        _mm512_gf2p8affine_epi64_epi8::<0>(x01, mv1),
                    );
                    acc1[k] = _mm512_ternarylogic_epi64::<0x96>(
                        acc1[k],
                        _mm512_gf2p8affine_epi64_epi8::<0>(x10, mv0),
                        _mm512_gf2p8affine_epi64_epi8::<0>(x11, mv1),
                    );
                    acc2[k] = _mm512_ternarylogic_epi64::<0x96>(
                        acc2[k],
                        _mm512_gf2p8affine_epi64_epi8::<0>(x20, mv0),
                        _mm512_gf2p8affine_epi64_epi8::<0>(x21, mv1),
                    );
                    acc3[k] = _mm512_ternarylogic_epi64::<0x96>(
                        acc3[k],
                        _mm512_gf2p8affine_epi64_epi8::<0>(x30, mv0),
                        _mm512_gf2p8affine_epi64_epi8::<0>(x31, mv1),
                    );
                }
            }
            (acc0, acc1, acc2, acc3)
        }
    }

    unsafe fn rows_avx512(&self, block: &[u64], rows: &mut [u64], halves: usize, scale: Option<&RoundF128>) {
        for g in 0..BITS / LANE_POS {
            let y = unsafe { transpose_position_bytes(block.as_ptr().add(LANE_POS * g * BLOCK_WORDS)) };
            if halves == 2 {
                // Paired h = 0, 1: shares all 512 GFNI matrix broadcasts AND all 24 alpha ZMM loads!
                let (acc0_lo, acc1_lo) = self.accumulate_pair_half8(&y[..GROUP_BYTES], &y[GROUP_BYTES..], 0);
                let words0_h0 = byte_planes_to_words(&acc0_lo);
                let words0_h1 = byte_planes_to_words(&acc1_lo);
                let (acc0_hi, acc1_hi) = self.accumulate_pair_half8(&y[..GROUP_BYTES], &y[GROUP_BYTES..], 8);
                let words1_h0 = byte_planes_to_words(&acc0_hi);
                let words1_h1 = byte_planes_to_words(&acc1_hi);

                let dst0_h0 = unsafe { rows.as_mut_ptr().add(LANE_POS * g) };
                let dst1_h0 = unsafe { rows.as_mut_ptr().add(BITS + LANE_POS * g) };
                let dst0_h1 = unsafe { rows.as_mut_ptr().add(ROW + LANE_POS * g) };
                let dst1_h1 = unsafe { rows.as_mut_ptr().add(ROW + BITS + LANE_POS * g) };
                if let Some(rnd) = scale {
                    let base = LANE_POS * g;
                    let a0 = rnd.alpha0.as_ptr();
                    let a1 = rnd.alpha1.as_ptr();
                    let a_s = rnd.alphas.as_ptr();
                    for r in 0..8 {
                        let off = base + 8 * r;
                        let u = unsafe {
                            [
                                _mm512_loadu_si512(a0.add(off).cast()),
                                _mm512_loadu_si512(a1.add(off).cast()),
                            ]
                        };
                        let us = unsafe { _mm512_loadu_si512(a_s.add(off).cast()) };
                        let v0 = [words0_h0[r], words1_h0[r]];
                        let v0s = unsafe { _mm512_xor_si512(v0[0], v0[1]) };
                        let p0 = mul1_reduce(u, us, v0, v0s);
                        let v1 = [words0_h1[r], words1_h1[r]];
                        let v1s = unsafe { _mm512_xor_si512(v1[0], v1[1]) };
                        let p1 = mul1_reduce(u, us, v1, v1s);
                        unsafe {
                            _mm512_storeu_si512(dst0_h0.add(8 * r).cast(), p0[0]);
                            _mm512_storeu_si512(dst1_h0.add(8 * r).cast(), p0[1]);
                            _mm512_storeu_si512(dst0_h1.add(8 * r).cast(), p1[0]);
                            _mm512_storeu_si512(dst1_h1.add(8 * r).cast(), p1[1]);
                        }
                    }
                } else {
                    for r in 0..8 {
                        unsafe {
                            _mm512_storeu_si512(dst0_h0.add(8 * r).cast(), words0_h0[r]);
                            _mm512_storeu_si512(dst1_h0.add(8 * r).cast(), words1_h0[r]);
                            _mm512_storeu_si512(dst0_h1.add(8 * r).cast(), words0_h1[r]);
                            _mm512_storeu_si512(dst1_h1.add(8 * r).cast(), words1_h1[r]);
                        }
                    }
                }
            } else if halves == 1 {
                let acc = self.accumulate(&y[..GROUP_BYTES]);
                let words0 = byte_planes_to_words(acc[0..8].try_into().unwrap());
                let words1 = byte_planes_to_words(acc[8..16].try_into().unwrap());
                let dst0 = unsafe { rows.as_mut_ptr().add(LANE_POS * g) };
                let dst1 = unsafe { rows.as_mut_ptr().add(BITS + LANE_POS * g) };
                if let Some(rnd) = scale {
                    let base = LANE_POS * g;
                    let a0 = rnd.alpha0.as_ptr();
                    let a1 = rnd.alpha1.as_ptr();
                    let a_s = rnd.alphas.as_ptr();
                    for r in 0..8 {
                        let off = base + 8 * r;
                        let u = unsafe {
                            [
                                _mm512_loadu_si512(a0.add(off).cast()),
                                _mm512_loadu_si512(a1.add(off).cast()),
                            ]
                        };
                        let us = unsafe { _mm512_loadu_si512(a_s.add(off).cast()) };
                        let v = [words0[r], words1[r]];
                        let vs = unsafe { _mm512_xor_si512(v[0], v[1]) };
                        let p = mul1_reduce(u, us, v, vs);
                        unsafe {
                            _mm512_storeu_si512(dst0.add(8 * r).cast(), p[0]);
                            _mm512_storeu_si512(dst1.add(8 * r).cast(), p[1]);
                        }
                    }
                } else {
                    for r in 0..8 {
                        unsafe {
                            _mm512_storeu_si512(dst0.add(8 * r).cast(), words0[r]);
                            _mm512_storeu_si512(dst1.add(8 * r).cast(), words1[r]);
                        }
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn accumulate_pair_half8(
        &self,
        y0: &[__m512i],
        y1: &[__m512i],
        o_base: usize,
    ) -> ([__m512i; 8], [__m512i; 8]) {
        unsafe {
            let mut acc0 = [_mm512_setzero_si512(); 8];
            let mut acc1 = [_mm512_setzero_si512(); 8];
            for t in (0..GROUP_BYTES).step_by(2) {
                let (x00, x01) = (y0[t], y0[t + 1]);
                let (x10, x11) = (y1[t], y1[t + 1]);
                let (m0, m1) = (&self.matrices[t], &self.matrices[t + 1]);
                for k in 0..8 {
                    let o = o_base + k;
                    let mv0 = _mm512_set1_epi64(m0[o] as i64);
                    let mv1 = _mm512_set1_epi64(m1[o] as i64);
                    let g00 = _mm512_gf2p8affine_epi64_epi8::<0>(x00, mv0);
                    let g01 = _mm512_gf2p8affine_epi64_epi8::<0>(x01, mv1);
                    acc0[k] = _mm512_ternarylogic_epi64::<0x96>(acc0[k], g00, g01);
                    let g10 = _mm512_gf2p8affine_epi64_epi8::<0>(x10, mv0);
                    let g11 = _mm512_gf2p8affine_epi64_epi8::<0>(x11, mv1);
                    acc1[k] = _mm512_ternarylogic_epi64::<0x96>(acc1[k], g10, g11);
                }
            }
            (acc0, acc1)
        }
    }

    #[inline(always)]
    fn accumulate(&self, y: &[__m512i]) -> [__m512i; VALUE_BYTES] {
        unsafe {
            let mut acc = [_mm512_setzero_si512(); VALUE_BYTES];
            for t in (0..GROUP_BYTES).step_by(2) {
                let (x0, x1, m0, m1) = (y[t], y[t + 1], &self.matrices[t], &self.matrices[t + 1]);
                for (o, a) in acc.iter_mut().enumerate() {
                    let g0 = _mm512_gf2p8affine_epi64_epi8::<0>(x0, _mm512_set1_epi64(m0[o] as i64));
                    let g1 = _mm512_gf2p8affine_epi64_epi8::<0>(x1, _mm512_set1_epi64(m1[o] as i64));
                    *a = _mm512_ternarylogic_epi64::<0x96>(*a, g0, g1);
                }
            }
            acc
        }
    }
}

#[inline(always)]
fn transpose_lanes(x: [__m512i; 4]) -> [__m512i; 4] {
    unsafe {
        let t0 = _mm512_shuffle_i64x2::<0b01_00_01_00>(x[0], x[1]);
        let t1 = _mm512_shuffle_i64x2::<0b11_10_11_10>(x[0], x[1]);
        let t2 = _mm512_shuffle_i64x2::<0b01_00_01_00>(x[2], x[3]);
        let t3 = _mm512_shuffle_i64x2::<0b11_10_11_10>(x[2], x[3]);
        [
            _mm512_shuffle_i64x2::<0b10_00_10_00>(t0, t2),
            _mm512_shuffle_i64x2::<0b11_01_11_01>(t0, t2),
            _mm512_shuffle_i64x2::<0b10_00_10_00>(t1, t3),
            _mm512_shuffle_i64x2::<0b11_01_11_01>(t1, t3),
        ]
    }
}

#[inline(always)]
unsafe fn transpose_position_bytes(p: *const u64) -> [__m512i; 64] {
    unsafe {
        let mut y = [[_mm512_setzero_si512(); 16]; 4];
        for (q, yq) in y.iter_mut().enumerate() {
            for (n, v) in yq.iter_mut().enumerate() {
                *v = _mm512_loadu_si512(p.add(BLOCK_WORDS * (16 * q + n)).cast());
            }
            transpose_bytes16x16_per_lane512(yq);
        }
        let mut out = [_mm512_setzero_si512(); 64];
        for k in 0..16 {
            for (l, v) in transpose_lanes([y[0][k], y[1][k], y[2][k], y[3][k]])
                .into_iter()
                .enumerate()
            {
                out[16 * l + k] = v;
            }
        }
        out
    }
}

#[inline(always)]
#[cfg_attr(not(turbo_avx512), allow(unused_unsafe))]
pub(crate) fn byte_planes_to_words(a: &[__m512i; 8]) -> [__m512i; 8] {
    unsafe {
        let u: [__m512i; 8] = std::array::from_fn(|i| {
            let (x, y) = (a[2 * (i / 2)], a[2 * (i / 2) + 1]);
            if i % 2 == 0 {
                _mm512_unpacklo_epi8(x, y)
            } else {
                _mm512_unpackhi_epi8(x, y)
            }
        });
        let v: [__m512i; 8] = std::array::from_fn(|i| {
            let (s, half) = (i / 4, (i % 4) / 2);
            let (x, y) = if i % 2 == 0 {
                (u[s], u[2 + s])
            } else {
                (u[4 + s], u[6 + s])
            };
            if half == 0 {
                _mm512_unpacklo_epi16(x, y)
            } else {
                _mm512_unpackhi_epi16(x, y)
            }
        });
        let w: [__m512i; 8] = std::array::from_fn(|i| {
            let (j, hi) = (i / 2, i % 2);
            let (s, h) = (j / 2, j % 2);
            let (x, y) = (v[4 * s + 2 * h], v[4 * s + 2 * h + 1]);
            if hi == 0 {
                _mm512_unpacklo_epi32(x, y)
            } else {
                _mm512_unpackhi_epi32(x, y)
            }
        });
        let lo = transpose_lanes([w[0], w[1], w[2], w[3]]);
        let hi = transpose_lanes([w[4], w[5], w[6], w[7]]);
        [lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]]
    }
}

// ============================================================================
// ZERO-SPILL Standard-basis F128 3-Cofactor `quad_sums` & `fold_row`
// ============================================================================

/// Precomputed per-position weights, Cyclic-5 `alpha` reparameterization, and linear constants.
///
/// When all 1,600 weights are nonzero (probability `1 - 1600 * 2^-128`, always true in practice),
/// Cyclic-5 reparameterization computes:
///   `S = sqrt(w0 * w1 * w2 * w3 * w4)` in `GF(2^128)` (`S = P^{2^127}`)
///   `alpha[x] = S / (w[x] * w[(x + 2) % 5])`
/// so `alpha[(x + 1) % 5] * alpha[(x + 2) % 5] == w[x]`, turning the weighted quadratic form
///   `sum_x w[x] * t[x+1] * t[x+2]`
/// into the UNWEIGHTED 3-cofactor sum on `tilde_t[x] = alpha[x] * t[x]`:
///   `t2 * (t1 + t3) + t4 * (t3 + t0) + t0 * t1`
/// with ZERO weight multiplications (`build_row_cofactors` eliminated: 348 -> 180 VPCLMULQDQ, -48.3%!)
/// and ZERO `12 KiB` cofactor scratch buffer across ALL 6 passes of `Tail`!
pub struct RoundF128 {
    scaled: bool,
    w0: Vec<u64>,
    w1: Vec<u64>,
    ws: Vec<u64>,
    l0: Vec<u64>,
    l1: Vec<u64>,
    ls: Vec<u64>,
    alpha0: Vec<u64>,
    alpha1: Vec<u64>,
    alphas: Vec<u64>,
    alpha_inv: Vec<F128>,
    /// Scaled linear coefficients packed for the exact 3-product `F(t)` identity:
    /// slot `c=0`: `l0`, `c=1`: `l1 ^ l3`, `c=2`: `l2`, `c=3`: `l3`, `c=4`: `l4`.
    tl0: Vec<u64>,
    tl1: Vec<u64>,
    /// Precomputed layer constant `sum_{ky,z} (l0 * (l1 + l3) + l2 * l3)` added once to `F(r0), F(r2), F(r1)`.
    c_row: F128,
}

/// Fast byte-LUT square root in `GF(2^128)`: `sqrt(a) = a^{2^127}` is F2-linear!
/// 16 table lookups + 15 XORs (~10 ns instead of 127 squarings ~600 ns).
fn sqrt_lut() -> &'static [[F128; 256]; 16] {
    static LUT: OnceLock<Box<[[F128; 256]; 16]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut tables = Box::new([[F128::ZERO; 256]; 16]);
        let slow_sqrt = |mut a: F128| {
            for _ in 0..127 {
                a = a.square();
            }
            a
        };
        for (byte_idx, tbl) in tables.iter_mut().enumerate() {
            let basis: [F128; 8] = std::array::from_fn(|bit| {
                let b = 8 * byte_idx + bit;
                let elem = if b < 64 {
                    F128::new(1u64 << b, 0)
                } else {
                    F128::new(0, 1u64 << (b - 64))
                };
                slow_sqrt(elem)
            });
            for v in 1..256usize {
                let lsb = v.trailing_zeros() as usize;
                tbl[v] = tbl[v & (v - 1)] + basis[lsb];
            }
        }
        tables
    })
}

#[inline(always)]
fn f128_sqrt(a: F128) -> F128 {
    let lut = sqrt_lut();
    let [lo, hi] = a.to_limbs();
    let mut acc = F128::ZERO;
    for k in 0..8 {
        acc += lut[k][((lo >> (8 * k)) & 0xff) as usize];
        acc += lut[8 + k][((hi >> (8 * k)) & 0xff) as usize];
    }
    acc
}

impl RoundF128 {
    pub fn new(weights: &[F128], kappa: F128) -> Self {
        assert_eq!(weights.len(), BITS);
        let scaled = weights.iter().all(|w| !w.is_zero());
        let mut w0 = vec![0u64; BITS];
        let mut w1 = vec![0u64; BITS];
        let mut ws = vec![0u64; BITS];
        let mut l0 = vec![0u64; BITS];
        let mut l1 = vec![0u64; BITS];
        let mut ls = vec![0u64; BITS];
        let mut alpha0 = if scaled { vec![0u64; BITS] } else { Vec::new() };
        let mut alpha1 = if scaled { vec![0u64; BITS] } else { Vec::new() };
        let mut alphas = if scaled { vec![0u64; BITS] } else { Vec::new() };
        let mut alpha_inv = if scaled { vec![F128::ONE; BITS] } else { Vec::new() };
        let mut tl0 = if scaled { vec![0u64; BITS] } else { Vec::new() };
        let mut tl1 = if scaled { vec![0u64; BITS] } else { Vec::new() };
        let mut c_row = F128::ZERO;

        if scaled {
            // Montgomery batch inversion over all 320 `(ky, z)` square roots:
            // ONLY 1 SINGLE `F128::inv()` per layer (instead of 3,200)!
            // Algebra: `S = sqrt(w0*w1*w2*w3*w4)`, `alpha[c] = S^{-1} * w[c+1] * w[c+3] * w[c+4]`,
            //          `alpha[c]^{-1} = S^{-1} * w[c] * w[c+2]`.
            let mut s_vals = [F128::ONE; 320];
            let mut pref = [F128::ONE; 320];
            let mut run = F128::ONE;
            for ky in 0..5 {
                for z in 0..64 {
                    let row_i = 64 * ky + z;
                    let idx = |c: usize| 64 * (5 * ky + c) + z;
                    let prod = weights[idx(0)]
                        * weights[idx(1)]
                        * weights[idx(2)]
                        * weights[idx(3)]
                        * weights[idx(4)];
                    let s = f128_sqrt(prod);
                    debug_assert_eq!(s.square(), prod);
                    s_vals[row_i] = s;
                    pref[row_i] = run;
                    run *= s;
                }
            }
            let mut inv_run = run.inv();
            for row_i in (0..320).rev() {
                let s_inv = inv_run * pref[row_i];
                inv_run *= s_vals[row_i];
                let (ky, z) = (row_i / 64, row_i % 64);
                let idx = |c: usize| 64 * (5 * ky + c) + z;
                let w: [F128; 5] = std::array::from_fn(|c| weights[idx(c)]);
                let mut a = [F128::ZERO; 5];
                let mut tlin = [F128::ZERO; 5];
                for c in 0..5 {
                    let j = idx(c);
                    let w_c_c2 = w[c] * w[(c + 2) % 5];
                    let ainv = s_inv * w_c_c2;
                    let ac = s_inv * w[(c + 1) % 5] * w[(c + 3) % 5] * w[(c + 4) % 5];
                    a[c] = ac;
                    debug_assert_eq!(ac * ainv, F128::ONE);
                    let [a0, a1] = ac.to_limbs();
                    alpha0[j] = a0;
                    alpha1[j] = a1;
                    alphas[j] = a0 ^ a1;
                    alpha_inv[j] = ainv;
                    let lin = kappa * (w[(c + 3) % 5] + w[c]);
                    tlin[c] = lin * ainv;
                }
                // Exact 3-product F(t) identity:
                //   P1 = (t0 + l1 + l3) * (t1 + l0)
                //   P2 = (t2 + l3) * (t1 + t3 + l2)
                //   P3 = t4 * (t3 + t0 + l4)
                //   C  = l0 * (l1 + l3) + l2 * l3
                //   F(t) = P1 + P2 + P3 + C
                let l13 = tlin[1] + tlin[3];
                c_row += tlin[0] * l13 + tlin[2] * tlin[3];
                let packed_l = [tlin[0], l13, tlin[2], tlin[3], tlin[4]];
                for c in 0..5 {
                    let j = idx(c);
                    let [b0, b1] = packed_l[c].to_limbs();
                    tl0[j] = b0;
                    tl1[j] = b1;
                }
                for c in 0..5 {
                    debug_assert_eq!(a[(c + 1) % 5] * a[(c + 2) % 5], w[c]);
                }
            }
        } else {
            for ky in 0..5 {
                for c in 0..5 {
                    let lane = 5 * ky + c;
                    let prev2_lane = 5 * ky + (c + 3) % 5;
                    for z in 0..64 {
                        let j = 64 * lane + z;
                        let j_m2 = 64 * prev2_lane + z;
                        let [a0, a1] = weights[j].to_limbs();
                        w0[j] = a0;
                        w1[j] = a1;
                        ws[j] = a0 ^ a1;
                        let [b0, b1] = (kappa * (weights[j_m2] + weights[j])).to_limbs();
                        l0[j] = b0;
                        l1[j] = b1;
                        ls[j] = b0 ^ b1;
                    }
                }
            }
        }
        Self {
            scaled,
            w0,
            w1,
            ws,
            l0,
            l1,
            ls,
            alpha0,
            alpha1,
            alphas,
            alpha_inv,
            tl0,
            tl1,
            c_row,
        }
    }

    #[inline(always)]
    pub fn is_scaled(&self) -> bool {
        self.scaled
    }

    /// Accumulate one L1d-hot `ky` slice (`320` elements per row across 4 rows) into `(acc_lo, acc_hi)`.
    #[inline(always)]
    pub unsafe fn quad_sums_ky_scaled(
        &self,
        ky: usize,
        r_c0: [*const u64; 4],
        r_c1: [*const u64; 4],
        acc_lo: &mut [[__m512i; 3]; 4],
        acc_hi: &mut [[__m512i; 3]; 4],
    ) {
        let base = 5 * 64 * ky;
        unsafe {
            self.acc_scaled_0123(base, r_c0, r_c1, acc_lo);
            self.acc_scaled_4567(base, r_c0, r_c1, acc_hi);
        }
    }

    /// Finalize accumulated `(acc_lo, acc_hi)` from 5 `quad_sums_ky_scaled` calls into `[F128; 8]`.
    #[inline(always)]
    pub unsafe fn finish_quad_sums_scaled(
        &self,
        acc_lo: [[__m512i; 3]; 4],
        acc_hi: [[__m512i; 3]; 4],
    ) -> [F128; 8] {
        unsafe {
            [
                finish_acc(acc_lo[0]) + self.c_row,
                finish_acc(acc_lo[1]),
                finish_acc(acc_lo[2]) + self.c_row,
                finish_acc(acc_lo[3]),
                finish_acc(acc_hi[0]) + self.c_row,
                finish_acc(acc_hi[1]),
                finish_acc(acc_hi[2]),
                finish_acc(acc_hi[3]),
            ]
        }
    }

    /// Unscale factor `alpha[j]^{-1}` applied ONCE to the single final row after `Tail` (`2 us`).
    #[inline(always)]
    pub fn unscale_factor(&self, j: usize) -> F128 {
        if self.scaled {
            self.alpha_inv[j]
        } else {
            F128::ONE
        }
    }

    /// Zero-spill `quad_sums`: dispatches to Cyclic-5 unweighted `quad_sums_scaled` (180 VPCLMULQDQ,
    /// ZERO `cof` buffer!) when all weights are nonzero, with exact 3-cofactor fallback otherwise.
    #[inline]
    pub fn quad_sums(&self, rows: [&[u64]; 4]) -> [F128; 8] {
        assert!(rows.iter().all(|r| r.len() >= ROW), "quad_sums rows must have length >= {ROW}");
        if self.scaled {
            return unsafe { self.quad_sums_scaled(rows) };
        }
        unsafe {
            let zero = _mm512_setzero_si512();
            let mut acc_lo = [[zero; 3]; 4];
            let mut acc_hi = [[zero; 3]; 4];
            let mut cof = [[[[zero; 2]; 4]; 8]; 3];

            for ky in 0..5 {
                let base = 5 * 64 * ky;
                let r_c0 = rows.map(|r| r.as_ptr().add(base));
                let r_c1 = rows.map(|r| r.as_ptr().add(BITS + base));

                self.build_row_cofactors(base, r_c0, r_c1, &mut cof);
                self.acc_slots_0123(base, r_c0, r_c1, &cof, &mut acc_lo);
                self.acc_slots_4567(base, r_c0, r_c1, &cof, &mut acc_hi);
            }
            [
                finish_acc(acc_lo[0]),
                finish_acc(acc_lo[1]),
                finish_acc(acc_lo[2]),
                finish_acc(acc_lo[3]),
                finish_acc(acc_hi[0]),
                finish_acc(acc_hi[1]),
                finish_acc(acc_hi[2]),
                finish_acc(acc_hi[3]),
            ]
        }
    }

    /// Cyclic-5 unweighted 3-product `quad_sums` on `alpha`-scaled rows:
    /// ZERO `build_row_cofactors`, ZERO `12 KiB` stack buffer, **144 VPCLMULQDQ** per 8 slices (-20% vs M4!).
    #[inline]
    unsafe fn quad_sums_scaled(&self, rows: [&[u64]; 4]) -> [F128; 8] {
        unsafe {
            let zero = _mm512_setzero_si512();
            let mut acc_lo = [[zero; 3]; 4];
            let mut acc_hi = [[zero; 3]; 4];
            for ky in 0..5 {
                let base = 5 * 64 * ky;
                let r_c0 = rows.map(|r| r.as_ptr().add(base));
                let r_c1 = rows.map(|r| r.as_ptr().add(BITS + base));
                self.acc_scaled_0123(base, r_c0, r_c1, &mut acc_lo);
                self.acc_scaled_4567(base, r_c0, r_c1, &mut acc_hi);
            }
            [
                finish_acc(acc_lo[0]) + self.c_row,
                finish_acc(acc_lo[1]),
                finish_acc(acc_lo[2]) + self.c_row,
                finish_acc(acc_lo[3]),
                finish_acc(acc_hi[0]) + self.c_row,
                finish_acc(acc_hi[1]),
                finish_acc(acc_hi[2]),
                finish_acc(acc_hi[3]),
            ]
        }
    }

    #[inline(never)]
    unsafe fn acc_scaled_0123(
        &self,
        base: usize,
        r_c0: [*const u64; 4],
        r_c1: [*const u64; 4],
        acc_in: &mut [[__m512i; 3]; 4],
    ) {
        unsafe {
            let mut a0 = acc_in[0];
            let mut a1 = acc_in[1];
            let mut a2 = acc_in[2];
            let mut a3 = acc_in[3];

            for z in (0..64).step_by(8) {
                let ld_l = |c: usize| {
                    let off = base + 64 * c + z;
                    [
                        _mm512_loadu_si512(self.tl0.as_ptr().add(off).cast()),
                        _mm512_loadu_si512(self.tl1.as_ptr().add(off).cast()),
                    ]
                };
                let ld_t = |r: usize, c: usize| {
                    [
                        _mm512_loadu_si512(r_c0[r].add(64 * c + z).cast()),
                        _mm512_loadu_si512(r_c1[r].add(64 * c + z).cast()),
                    ]
                };

                let l0 = ld_l(0);
                let l13 = ld_l(1);
                let l2 = ld_l(2);
                let l3 = ld_l(3);
                let l4 = ld_l(4);

                let t0_0 = ld_t(0, 0);
                let t1_0 = ld_t(0, 1);
                let t2_0 = ld_t(0, 2);
                let t3_0 = ld_t(0, 3);
                let t4_0 = ld_t(0, 4);
                mul_acc_pair(&mut a0, xor2(t0_0, l13), xor2(t1_0, l0));
                mul_acc_pair(&mut a0, xor2(t2_0, l3), xor3(t1_0, t3_0, l2));
                mul_acc_pair(&mut a0, xor3(t3_0, t0_0, l4), t4_0);

                let d0 = xor2(t0_0, ld_t(1, 0));
                let d1 = xor2(t1_0, ld_t(1, 1));
                let d2 = xor2(t2_0, ld_t(1, 2));
                let d3 = xor2(t3_0, ld_t(1, 3));
                let d4 = xor2(t4_0, ld_t(1, 4));
                mul_acc_pair(&mut a1, xor2(d1, d3), d2);
                mul_acc_pair(&mut a1, xor2(d3, d0), d4);
                mul_acc_pair(&mut a1, d1, d0);

                let t0_2 = ld_t(2, 0);
                let t1_2 = ld_t(2, 1);
                let t2_2 = ld_t(2, 2);
                let t3_2 = ld_t(2, 3);
                let t4_2 = ld_t(2, 4);
                mul_acc_pair(&mut a2, xor2(t0_2, l13), xor2(t1_2, l0));
                mul_acc_pair(&mut a2, xor2(t2_2, l3), xor3(t1_2, t3_2, l2));
                mul_acc_pair(&mut a2, xor3(t3_2, t0_2, l4), t4_2);

                let e0 = xor2(t0_2, ld_t(3, 0));
                let e1 = xor2(t1_2, ld_t(3, 1));
                let e2 = xor2(t2_2, ld_t(3, 2));
                let e3 = xor2(t3_2, ld_t(3, 3));
                let e4 = xor2(t4_2, ld_t(3, 4));
                mul_acc_pair(&mut a3, xor2(e1, e3), e2);
                mul_acc_pair(&mut a3, xor2(e3, e0), e4);
                mul_acc_pair(&mut a3, e1, e0);
            }

            acc_in[0] = a0;
            acc_in[1] = a1;
            acc_in[2] = a2;
            acc_in[3] = a3;
        }
    }

    #[inline(never)]
    unsafe fn acc_scaled_4567(
        &self,
        base: usize,
        r_c0: [*const u64; 4],
        r_c1: [*const u64; 4],
        acc_in: &mut [[__m512i; 3]; 4],
    ) {
        unsafe {
            let mut a4 = acc_in[0];
            let mut a5 = acc_in[1];
            let mut a6 = acc_in[2];
            let mut a7 = acc_in[3];

            for z in (0..64).step_by(8) {
                let ld_l = |c: usize| {
                    let off = base + 64 * c + z;
                    [
                        _mm512_loadu_si512(self.tl0.as_ptr().add(off).cast()),
                        _mm512_loadu_si512(self.tl1.as_ptr().add(off).cast()),
                    ]
                };
                let ld_t = |r: usize, c: usize| {
                    [
                        _mm512_loadu_si512(r_c0[r].add(64 * c + z).cast()),
                        _mm512_loadu_si512(r_c1[r].add(64 * c + z).cast()),
                    ]
                };

                let t0_1 = ld_t(1, 0);
                let t1_1 = ld_t(1, 1);
                let t2_1 = ld_t(1, 2);
                let t3_1 = ld_t(1, 3);
                let t4_1 = ld_t(1, 4);
                mul_acc_pair(&mut a4, xor2(t0_1, ld_l(1)), xor2(t1_1, ld_l(0)));
                mul_acc_pair(&mut a4, xor2(t2_1, ld_l(3)), xor3(t1_1, t3_1, ld_l(2)));
                mul_acc_pair(&mut a4, xor3(t3_1, t0_1, ld_l(4)), t4_1);

                let v0 = xor2(t0_1, ld_t(3, 0));
                let v1 = xor2(t1_1, ld_t(3, 1));
                let v2 = xor2(t2_1, ld_t(3, 2));
                let v3 = xor2(t3_1, ld_t(3, 3));
                let v4 = xor2(t4_1, ld_t(3, 4));
                mul_acc_pair(&mut a6, xor2(v1, v3), v2);
                mul_acc_pair(&mut a6, xor2(v3, v0), v4);
                mul_acc_pair(&mut a6, v1, v0);

                let u0 = xor2(ld_t(0, 0), ld_t(2, 0));
                let u1 = xor2(ld_t(0, 1), ld_t(2, 1));
                let u2 = xor2(ld_t(0, 2), ld_t(2, 2));
                let u3 = xor2(ld_t(0, 3), ld_t(2, 3));
                let u4 = xor2(ld_t(0, 4), ld_t(2, 4));
                mul_acc_pair(&mut a5, xor2(u1, u3), u2);
                mul_acc_pair(&mut a5, xor2(u3, u0), u4);
                mul_acc_pair(&mut a5, u1, u0);

                let w0 = xor2(u0, v0);
                let w1 = xor2(u1, v1);
                let w2 = xor2(u2, v2);
                let w3 = xor2(u3, v3);
                let w4 = xor2(u4, v4);
                mul_acc_pair(&mut a7, xor2(w1, w3), w2);
                mul_acc_pair(&mut a7, xor2(w3, w0), w4);
                mul_acc_pair(&mut a7, w1, w0);
            }

            acc_in[0] = a4;
            acc_in[1] = a5;
            acc_in[2] = a6;
            acc_in[3] = a7;
        }
    }

    /// Phase A: build the 3 reduced cofactors `A, B, D` for one Keccak row (`12 KiB` L1d, ZERO spills).
    #[inline(never)]
    unsafe fn build_row_cofactors(
        &self,
        base: usize,
        r_c0: [*const u64; 4],
        r_c1: [*const u64; 4],
        cof: &mut [[[[__m512i; 2]; 4]; 8]; 3],
    ) {
        unsafe {
            for (zi, z) in (0..64).step_by(8).enumerate() {
                let ld_w = |c: usize| {
                    let off = base + 64 * c + z;
                    (
                        [
                            _mm512_loadu_si512(self.w0.as_ptr().add(off).cast()),
                            _mm512_loadu_si512(self.w1.as_ptr().add(off).cast()),
                        ],
                        _mm512_loadu_si512(self.ws.as_ptr().add(off).cast()),
                    )
                };
                let (w0, w0s) = ld_w(0);
                let (w1, w1s) = ld_w(1);
                let (w2, w2s) = ld_w(2);
                let (w3, w3s) = ld_w(3);
                let (w4, w4s) = ld_w(4);

                for r in 0..4 {
                    let ld_t = |c: usize| {
                        [
                            _mm512_loadu_si512(r_c0[r].add(64 * c + z).cast()),
                            _mm512_loadu_si512(r_c1[r].add(64 * c + z).cast()),
                        ]
                    };
                    let t0 = ld_t(0);
                    let t1 = ld_t(1);
                    let t3 = ld_t(3);
                    let t0s = _mm512_xor_si512(t0[0], t0[1]);
                    let t1s = _mm512_xor_si512(t1[0], t1[1]);
                    let t3s = _mm512_xor_si512(t3[0], t3[1]);

                    cof[0][zi][r] = mul_add2_reduce(w0, w0s, t1, t1s, w1, w1s, t3, t3s);
                    cof[1][zi][r] = mul_add2_reduce(w2, w2s, t3, t3s, w3, w3s, t0, t0s);
                    cof[2][zi][r] = mul1_reduce(w4, w4s, t1, t1s);
                }
            }
        }
    }

    /// Phase B1: accumulate slots `0..4` (`F(r0), Q(r0+r1), F(r2), Q(r2+r3)`).
    /// Only 12 accumulator ZMMs + 8 operand ZMMs live -> 0 stack spills!
    #[inline(never)]
    unsafe fn acc_slots_0123(
        &self,
        base: usize,
        r_c0: [*const u64; 4],
        r_c1: [*const u64; 4],
        cof: &[[[[__m512i; 2]; 4]; 8]; 3],
        acc_in: &mut [[__m512i; 3]; 4],
    ) {
        unsafe {
            let mut a0 = acc_in[0];
            let mut a1 = acc_in[1];
            let mut a2 = acc_in[2];
            let mut a3 = acc_in[3];

            const Y_COLS: [usize; 3] = [2, 4, 0];
            for (cf, &col) in Y_COLS.iter().enumerate() {
                for (zi, z) in (0..64).step_by(8).enumerate() {
                    let off = base + 64 * col + z;
                    let lin = [
                        _mm512_loadu_si512(self.l0.as_ptr().add(off).cast()),
                        _mm512_loadu_si512(self.l1.as_ptr().add(off).cast()),
                    ];
                    let c0 = cof[cf][zi][0];
                    let c1 = cof[cf][zi][1];
                    let y0 = [
                        _mm512_loadu_si512(r_c0[0].add(64 * col + z).cast()),
                        _mm512_loadu_si512(r_c1[0].add(64 * col + z).cast()),
                    ];
                    let y1 = [
                        _mm512_loadu_si512(r_c0[1].add(64 * col + z).cast()),
                        _mm512_loadu_si512(r_c1[1].add(64 * col + z).cast()),
                    ];
                    mul_acc_pair(&mut a0, xor2(c0, lin), y0);
                    mul_acc_pair(&mut a1, xor2(c0, c1), xor2(y0, y1));

                    let c2 = cof[cf][zi][2];
                    let c3 = cof[cf][zi][3];
                    let y2 = [
                        _mm512_loadu_si512(r_c0[2].add(64 * col + z).cast()),
                        _mm512_loadu_si512(r_c1[2].add(64 * col + z).cast()),
                    ];
                    let y3 = [
                        _mm512_loadu_si512(r_c0[3].add(64 * col + z).cast()),
                        _mm512_loadu_si512(r_c1[3].add(64 * col + z).cast()),
                    ];
                    mul_acc_pair(&mut a2, xor2(c2, lin), y2);
                    mul_acc_pair(&mut a3, xor2(c2, c3), xor2(y2, y3));
                }
            }

            // Linear columns 1 and 3 for F(r0) -> a0 and F(r2) -> a2
            for col in [1usize, 3] {
                for z in (0..64).step_by(8) {
                    let off = base + 64 * col + z;
                    let lc = [
                        _mm512_loadu_si512(self.l0.as_ptr().add(off).cast()),
                        _mm512_loadu_si512(self.l1.as_ptr().add(off).cast()),
                    ];
                    let lcs = _mm512_loadu_si512(self.ls.as_ptr().add(off).cast());
                    let t0 = [
                        _mm512_loadu_si512(r_c0[0].add(64 * col + z).cast()),
                        _mm512_loadu_si512(r_c1[0].add(64 * col + z).cast()),
                    ];
                    let t2 = [
                        _mm512_loadu_si512(r_c0[2].add(64 * col + z).cast()),
                        _mm512_loadu_si512(r_c1[2].add(64 * col + z).cast()),
                    ];
                    mul_acc(&mut a0, lc, lcs, t0);
                    mul_acc(&mut a2, lc, lcs, t2);
                }
            }

            acc_in[0] = a0;
            acc_in[1] = a1;
            acc_in[2] = a2;
            acc_in[3] = a3;
        }
    }

    /// Phase B2: accumulate slots `4..8` (`F(r1), Q(r0+r2), Q(r1+r3), Q(r0+r1+r2+r3)`).
    /// Only 12 accumulator ZMMs + 12 operand ZMMs live -> 0 stack spills!
    #[inline(never)]
    unsafe fn acc_slots_4567(
        &self,
        base: usize,
        r_c0: [*const u64; 4],
        r_c1: [*const u64; 4],
        cof: &[[[[__m512i; 2]; 4]; 8]; 3],
        acc_in: &mut [[__m512i; 3]; 4],
    ) {
        unsafe {
            let mut a4 = acc_in[0];
            let mut a5 = acc_in[1];
            let mut a6 = acc_in[2];
            let mut a7 = acc_in[3];

            const Y_COLS: [usize; 3] = [2, 4, 0];
            for (cf, &col) in Y_COLS.iter().enumerate() {
                for (zi, z) in (0..64).step_by(8).enumerate() {
                    let off = base + 64 * col + z;
                    let lin = [
                        _mm512_loadu_si512(self.l0.as_ptr().add(off).cast()),
                        _mm512_loadu_si512(self.l1.as_ptr().add(off).cast()),
                    ];
                    let c1 = cof[cf][zi][1];
                    let y1 = [
                        _mm512_loadu_si512(r_c0[1].add(64 * col + z).cast()),
                        _mm512_loadu_si512(r_c1[1].add(64 * col + z).cast()),
                    ];
                    mul_acc_pair(&mut a4, xor2(c1, lin), y1);

                    let c02 = xor2(cof[cf][zi][0], cof[cf][zi][2]);
                    let y02 = xor2(
                        [
                            _mm512_loadu_si512(r_c0[0].add(64 * col + z).cast()),
                            _mm512_loadu_si512(r_c1[0].add(64 * col + z).cast()),
                        ],
                        [
                            _mm512_loadu_si512(r_c0[2].add(64 * col + z).cast()),
                            _mm512_loadu_si512(r_c1[2].add(64 * col + z).cast()),
                        ],
                    );
                    mul_acc_pair(&mut a5, c02, y02);

                    let c13 = xor2(c1, cof[cf][zi][3]);
                    let y13 = xor2(
                        y1,
                        [
                            _mm512_loadu_si512(r_c0[3].add(64 * col + z).cast()),
                            _mm512_loadu_si512(r_c1[3].add(64 * col + z).cast()),
                        ],
                    );
                    mul_acc_pair(&mut a6, c13, y13);
                    mul_acc_pair(&mut a7, xor2(c02, c13), xor2(y02, y13));
                }
            }

            // Linear columns 1 and 3 for F(r1) -> a4
            for col in [1usize, 3] {
                for z in (0..64).step_by(8) {
                    let off = base + 64 * col + z;
                    let lc = [
                        _mm512_loadu_si512(self.l0.as_ptr().add(off).cast()),
                        _mm512_loadu_si512(self.l1.as_ptr().add(off).cast()),
                    ];
                    let lcs = _mm512_loadu_si512(self.ls.as_ptr().add(off).cast());
                    let t1 = [
                        _mm512_loadu_si512(r_c0[1].add(64 * col + z).cast()),
                        _mm512_loadu_si512(r_c1[1].add(64 * col + z).cast()),
                    ];
                    mul_acc(&mut a4, lc, lcs, t1);
                }
            }

            acc_in[0] = a4;
            acc_in[1] = a5;
            acc_in[2] = a6;
            acc_in[3] = a7;
        }
    }
}

#[inline(always)]
fn xor2(u: [__m512i; 2], v: [__m512i; 2]) -> [__m512i; 2] {
    unsafe { [_mm512_xor_si512(u[0], v[0]), _mm512_xor_si512(u[1], v[1])] }
}

#[inline(always)]
fn xor3(u: [__m512i; 2], v: [__m512i; 2], w: [__m512i; 2]) -> [__m512i; 2] {
    unsafe {
        [
            _mm512_ternarylogic_epi64::<0x96>(u[0], v[0], w[0]),
            _mm512_ternarylogic_epi64::<0x96>(u[1], v[1], w[1]),
        ]
    }
}

#[inline(always)]
fn mul_acc_pair(acc: &mut [__m512i; 3], u: [__m512i; 2], v: [__m512i; 2]) {
    unsafe {
        let us = _mm512_xor_si512(u[0], u[1]);
        mul_acc(acc, u, us, v);
    }
}

#[inline(always)]
fn mul_acc(acc: &mut [__m512i; 3], u: [__m512i; 2], us: __m512i, v: [__m512i; 2]) {
    unsafe {
        let p0_e = _mm512_clmulepi64_epi128::<0x00>(u[0], v[0]);
        let p0_o = _mm512_clmulepi64_epi128::<0x11>(u[0], v[0]);
        let p1_e = _mm512_clmulepi64_epi128::<0x00>(u[1], v[1]);
        let p1_o = _mm512_clmulepi64_epi128::<0x11>(u[1], v[1]);
        let vs = _mm512_xor_si512(v[0], v[1]);
        let pm_e = _mm512_clmulepi64_epi128::<0x00>(us, vs);
        let pm_o = _mm512_clmulepi64_epi128::<0x11>(us, vs);
        acc[0] = _mm512_ternarylogic_epi64::<0x96>(acc[0], p0_e, p0_o);
        acc[1] = _mm512_ternarylogic_epi64::<0x96>(acc[1], p1_e, p1_o);
        acc[2] = _mm512_ternarylogic_epi64::<0x96>(acc[2], pm_e, pm_o);
    }
}

#[inline(always)]
fn mul1_reduce(u: [__m512i; 2], us: __m512i, v: [__m512i; 2], vs: __m512i) -> [__m512i; 2] {
    unsafe {
        let p0_e = _mm512_clmulepi64_epi128::<0x00>(u[0], v[0]);
        let p0_o = _mm512_clmulepi64_epi128::<0x11>(u[0], v[0]);
        let p1_e = _mm512_clmulepi64_epi128::<0x00>(u[1], v[1]);
        let p1_o = _mm512_clmulepi64_epi128::<0x11>(u[1], v[1]);
        let pm_e = _mm512_clmulepi64_epi128::<0x00>(us, vs);
        let pm_o = _mm512_clmulepi64_epi128::<0x11>(us, vs);
        reduce_karatsuba_lanes(p0_e, p0_o, p1_e, p1_o, pm_e, pm_o)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn mul_add2_reduce(
    u0: [__m512i; 2],
    u0s: __m512i,
    v0: [__m512i; 2],
    v0s: __m512i,
    u1: [__m512i; 2],
    u1s: __m512i,
    v1: [__m512i; 2],
    v1s: __m512i,
) -> [__m512i; 2] {
    unsafe {
        let p0_e = _mm512_xor_si512(
            _mm512_clmulepi64_epi128::<0x00>(u0[0], v0[0]),
            _mm512_clmulepi64_epi128::<0x00>(u1[0], v1[0]),
        );
        let p0_o = _mm512_xor_si512(
            _mm512_clmulepi64_epi128::<0x11>(u0[0], v0[0]),
            _mm512_clmulepi64_epi128::<0x11>(u1[0], v1[0]),
        );
        let p1_e = _mm512_xor_si512(
            _mm512_clmulepi64_epi128::<0x00>(u0[1], v0[1]),
            _mm512_clmulepi64_epi128::<0x00>(u1[1], v1[1]),
        );
        let p1_o = _mm512_xor_si512(
            _mm512_clmulepi64_epi128::<0x11>(u0[1], v0[1]),
            _mm512_clmulepi64_epi128::<0x11>(u1[1], v1[1]),
        );
        let pm_e = _mm512_xor_si512(
            _mm512_clmulepi64_epi128::<0x00>(u0s, v0s),
            _mm512_clmulepi64_epi128::<0x00>(u1s, v1s),
        );
        let pm_o = _mm512_xor_si512(
            _mm512_clmulepi64_epi128::<0x11>(u0s, v0s),
            _mm512_clmulepi64_epi128::<0x11>(u1s, v1s),
        );
        reduce_karatsuba_lanes(p0_e, p0_o, p1_e, p1_o, pm_e, pm_o)
    }
}

#[inline(always)]
fn reduce_karatsuba_lanes(
    p0_e: __m512i,
    p0_o: __m512i,
    p1_e: __m512i,
    p1_o: __m512i,
    pm_e: __m512i,
    pm_o: __m512i,
) -> [__m512i; 2] {
    unsafe {
        let d0_e = _mm512_xor_si512(p0_e, p1_e);
        let d0_o = _mm512_xor_si512(p0_o, p1_o);
        let d1_e = _mm512_ternarylogic_epi64::<0x96>(pm_e, d0_e, times_x512(p1_e));
        let d1_o = _mm512_ternarylogic_epi64::<0x96>(pm_o, d0_o, times_x512(p1_o));
        [reduce_halves512(d0_e, d0_o), reduce_halves512(d1_e, d1_o)]
    }
}

#[inline(always)]
unsafe fn sum_lanes_u128(v: __m512i) -> u128 {
    unsafe {
        let lo = _mm512_castsi512_si256(v);
        let hi = _mm512_extracti64x4_epi64::<1>(v);
        let x = _mm256_xor_si256(lo, hi);
        let a = _mm256_castsi256_si128(x);
        let b = _mm256_extracti128_si256::<1>(x);
        let s = _mm_xor_si128(a, b);
        core::mem::transmute::<__m128i, u128>(s)
    }
}

#[inline(always)]
unsafe fn finish_acc(acc: [__m512i; 3]) -> F128 {
    unsafe {
        let p0 = sum_lanes_u128(acc[0]);
        let p1 = sum_lanes_u128(acc[1]);
        let pm = sum_lanes_u128(acc[2]);
        let d0 = p0 ^ p1;
        let d1 = pm ^ d0 ^ (p1 << 1);
        F128::new(reduce_f64(d0), reduce_f64(d1))
    }
}

/// Standard-basis `F128` row fold for a single L1d-hot `ky` slice (`320` elements):
/// `dst[j] = lo[base+j] + sum_k weight_k * (lo[base+j] + row_k[base+j])`.
#[inline]
pub fn fold_row_f128_ky<const N: usize>(
    ky: usize,
    dst_c0: &mut [u64; 320],
    dst_c1: &mut [u64; 320],
    lo: &[u64],
    others: [(&[u64], F128); N],
) {
    assert!(ky < 5 && lo.len() >= ROW && others.iter().all(|(r, _)| r.len() >= ROW));
    let base = 320 * ky;
    unsafe {
        let weights: [(__m512i, __m512i, __m512i); N] = others.map(|(_, w)| {
            let [c0, c1] = w.to_limbs();
            (
                _mm512_set1_epi64(c0 as i64),
                _mm512_set1_epi64(c1 as i64),
                _mm512_set1_epi64((c0 ^ c1) as i64),
            )
        });
        let lo_c0 = lo.as_ptr().add(base);
        let lo_c1 = lo.as_ptr().add(BITS + base);
        let dc0 = dst_c0.as_mut_ptr();
        let dc1 = dst_c1.as_mut_ptr();
        let other_c0 = others.map(|(r, _)| r.as_ptr().add(base));
        let other_c1 = others.map(|(r, _)| r.as_ptr().add(BITS + base));

        if N == 3 {
            let (w0_0, w1_0, ws_0) = weights[0];
            let (w0_1, w1_1, ws_1) = weights[1];
            let (w0_2, w1_2, ws_2) = weights[2];
            for j in (0..320).step_by(8) {
                let l0 = _mm512_loadu_si512(lo_c0.add(j).cast());
                let l1 = _mm512_loadu_si512(lo_c1.add(j).cast());

                let d0_0 = _mm512_xor_si512(l0, _mm512_loadu_si512(other_c0[0].add(j).cast()));
                let d1_0 = _mm512_xor_si512(l1, _mm512_loadu_si512(other_c1[0].add(j).cast()));
                let ds_0 = _mm512_xor_si512(d0_0, d1_0);

                let d0_1 = _mm512_xor_si512(l0, _mm512_loadu_si512(other_c0[1].add(j).cast()));
                let d1_1 = _mm512_xor_si512(l1, _mm512_loadu_si512(other_c1[1].add(j).cast()));
                let ds_1 = _mm512_xor_si512(d0_1, d1_1);

                let d0_2 = _mm512_xor_si512(l0, _mm512_loadu_si512(other_c0[2].add(j).cast()));
                let d1_2 = _mm512_xor_si512(l1, _mm512_loadu_si512(other_c1[2].add(j).cast()));
                let ds_2 = _mm512_xor_si512(d0_2, d1_2);

                let p0_e = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x00>(d0_0, w0_0),
                    _mm512_clmulepi64_epi128::<0x00>(d0_1, w0_1),
                    _mm512_clmulepi64_epi128::<0x00>(d0_2, w0_2),
                );
                let p0_o = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x11>(d0_0, w0_0),
                    _mm512_clmulepi64_epi128::<0x11>(d0_1, w0_1),
                    _mm512_clmulepi64_epi128::<0x11>(d0_2, w0_2),
                );
                let p1_e = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x00>(d1_0, w1_0),
                    _mm512_clmulepi64_epi128::<0x00>(d1_1, w1_1),
                    _mm512_clmulepi64_epi128::<0x00>(d1_2, w1_2),
                );
                let p1_o = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x11>(d1_0, w1_0),
                    _mm512_clmulepi64_epi128::<0x11>(d1_1, w1_1),
                    _mm512_clmulepi64_epi128::<0x11>(d1_2, w1_2),
                );
                let pm_e = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x00>(ds_0, ws_0),
                    _mm512_clmulepi64_epi128::<0x00>(ds_1, ws_1),
                    _mm512_clmulepi64_epi128::<0x00>(ds_2, ws_2),
                );
                let pm_o = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x11>(ds_0, ws_0),
                    _mm512_clmulepi64_epi128::<0x11>(ds_1, ws_1),
                    _mm512_clmulepi64_epi128::<0x11>(ds_2, ws_2),
                );

                let [r0, r1] = reduce_karatsuba_lanes(p0_e, p0_o, p1_e, p1_o, pm_e, pm_o);
                _mm512_storeu_si512(dc0.add(j).cast(), _mm512_xor_si512(l0, r0));
                _mm512_storeu_si512(dc1.add(j).cast(), _mm512_xor_si512(l1, r1));
            }
            return;
        }

        for j in (0..320).step_by(8) {
            let l0 = _mm512_loadu_si512(lo_c0.add(j).cast());
            let l1 = _mm512_loadu_si512(lo_c1.add(j).cast());
            let mut p0_e = _mm512_setzero_si512();
            let mut p0_o = _mm512_setzero_si512();
            let mut p1_e = _mm512_setzero_si512();
            let mut p1_o = _mm512_setzero_si512();
            let mut pm_e = _mm512_setzero_si512();
            let mut pm_o = _mm512_setzero_si512();

            for k in 0..N {
                let d0 = _mm512_xor_si512(l0, _mm512_loadu_si512(other_c0[k].add(j).cast()));
                let d1 = _mm512_xor_si512(l1, _mm512_loadu_si512(other_c1[k].add(j).cast()));
                let ds = _mm512_xor_si512(d0, d1);
                let (w0, w1, ws) = weights[k];
                p0_e = _mm512_xor_si512(p0_e, _mm512_clmulepi64_epi128::<0x00>(d0, w0));
                p0_o = _mm512_xor_si512(p0_o, _mm512_clmulepi64_epi128::<0x11>(d0, w0));
                p1_e = _mm512_xor_si512(p1_e, _mm512_clmulepi64_epi128::<0x00>(d1, w1));
                p1_o = _mm512_xor_si512(p1_o, _mm512_clmulepi64_epi128::<0x11>(d1, w1));
                pm_e = _mm512_xor_si512(pm_e, _mm512_clmulepi64_epi128::<0x00>(ds, ws));
                pm_o = _mm512_xor_si512(pm_o, _mm512_clmulepi64_epi128::<0x11>(ds, ws));
            }

            let [r0, r1] = reduce_karatsuba_lanes(p0_e, p0_o, p1_e, p1_o, pm_e, pm_o);
            _mm512_storeu_si512(dc0.add(j).cast(), _mm512_xor_si512(l0, r0));
            _mm512_storeu_si512(dc1.add(j).cast(), _mm512_xor_si512(l1, r1));
        }
    }
}

/// Standard-basis `F128` row fold:
/// `dst[j] = lo[j] + sum_k weight_k * (lo[j] + row_k[j])`.
#[inline]
pub fn fold_row_f128<const N: usize>(dst: &mut [u64], lo: &[u64], others: [(&[u64], F128); N]) {
    assert!(dst.len() >= ROW && lo.len() >= ROW);
    assert!(others.iter().all(|(r, _)| r.len() >= ROW));
    unsafe { fold_row_f128_avx512(dst, lo, others) }
}

unsafe fn fold_row_f128_avx512<const N: usize>(dst: &mut [u64], lo: &[u64], others: [(&[u64], F128); N]) {
    unsafe {
        let weights: [(__m512i, __m512i, __m512i); N] = others.map(|(_, w)| {
            let [c0, c1] = w.to_limbs();
            (
                _mm512_set1_epi64(c0 as i64),
                _mm512_set1_epi64(c1 as i64),
                _mm512_set1_epi64((c0 ^ c1) as i64),
            )
        });
        let lo_c0 = lo.as_ptr();
        let lo_c1 = lo.as_ptr().add(BITS);
        let dst_c0 = dst.as_mut_ptr();
        let dst_c1 = dst.as_mut_ptr().add(BITS);
        let other_c0 = others.map(|(r, _)| r.as_ptr());
        let other_c1 = others.map(|(r, _)| r.as_ptr().add(BITS));

        if N == 3 {
            let (w0_0, w1_0, ws_0) = weights[0];
            let (w0_1, w1_1, ws_1) = weights[1];
            let (w0_2, w1_2, ws_2) = weights[2];
            for j in (0..BITS).step_by(8) {
                let l0 = _mm512_loadu_si512(lo_c0.add(j).cast());
                let l1 = _mm512_loadu_si512(lo_c1.add(j).cast());

                let d0_0 = _mm512_xor_si512(l0, _mm512_loadu_si512(other_c0[0].add(j).cast()));
                let d1_0 = _mm512_xor_si512(l1, _mm512_loadu_si512(other_c1[0].add(j).cast()));
                let ds_0 = _mm512_xor_si512(d0_0, d1_0);

                let d0_1 = _mm512_xor_si512(l0, _mm512_loadu_si512(other_c0[1].add(j).cast()));
                let d1_1 = _mm512_xor_si512(l1, _mm512_loadu_si512(other_c1[1].add(j).cast()));
                let ds_1 = _mm512_xor_si512(d0_1, d1_1);

                let d0_2 = _mm512_xor_si512(l0, _mm512_loadu_si512(other_c0[2].add(j).cast()));
                let d1_2 = _mm512_xor_si512(l1, _mm512_loadu_si512(other_c1[2].add(j).cast()));
                let ds_2 = _mm512_xor_si512(d0_2, d1_2);

                let p0_e = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x00>(d0_0, w0_0),
                    _mm512_clmulepi64_epi128::<0x00>(d0_1, w0_1),
                    _mm512_clmulepi64_epi128::<0x00>(d0_2, w0_2),
                );
                let p0_o = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x11>(d0_0, w0_0),
                    _mm512_clmulepi64_epi128::<0x11>(d0_1, w0_1),
                    _mm512_clmulepi64_epi128::<0x11>(d0_2, w0_2),
                );
                let p1_e = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x00>(d1_0, w1_0),
                    _mm512_clmulepi64_epi128::<0x00>(d1_1, w1_1),
                    _mm512_clmulepi64_epi128::<0x00>(d1_2, w1_2),
                );
                let p1_o = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x11>(d1_0, w1_0),
                    _mm512_clmulepi64_epi128::<0x11>(d1_1, w1_1),
                    _mm512_clmulepi64_epi128::<0x11>(d1_2, w1_2),
                );
                let pm_e = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x00>(ds_0, ws_0),
                    _mm512_clmulepi64_epi128::<0x00>(ds_1, ws_1),
                    _mm512_clmulepi64_epi128::<0x00>(ds_2, ws_2),
                );
                let pm_o = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x11>(ds_0, ws_0),
                    _mm512_clmulepi64_epi128::<0x11>(ds_1, ws_1),
                    _mm512_clmulepi64_epi128::<0x11>(ds_2, ws_2),
                );

                let [r0, r1] = reduce_karatsuba_lanes(p0_e, p0_o, p1_e, p1_o, pm_e, pm_o);
                _mm512_storeu_si512(dst_c0.add(j).cast(), _mm512_xor_si512(l0, r0));
                _mm512_storeu_si512(dst_c1.add(j).cast(), _mm512_xor_si512(l1, r1));
            }
            return;
        }

        for j in (0..BITS).step_by(8) {
            let l0 = _mm512_loadu_si512(lo_c0.add(j).cast());
            let l1 = _mm512_loadu_si512(lo_c1.add(j).cast());
            let mut p0_e = _mm512_setzero_si512();
            let mut p0_o = _mm512_setzero_si512();
            let mut p1_e = _mm512_setzero_si512();
            let mut p1_o = _mm512_setzero_si512();
            let mut pm_e = _mm512_setzero_si512();
            let mut pm_o = _mm512_setzero_si512();

            for k in 0..N {
                let d0 = _mm512_xor_si512(l0, _mm512_loadu_si512(other_c0[k].add(j).cast()));
                let d1 = _mm512_xor_si512(l1, _mm512_loadu_si512(other_c1[k].add(j).cast()));
                let ds = _mm512_xor_si512(d0, d1);
                let (w0, w1, ws) = weights[k];
                p0_e = _mm512_xor_si512(p0_e, _mm512_clmulepi64_epi128::<0x00>(d0, w0));
                p0_o = _mm512_xor_si512(p0_o, _mm512_clmulepi64_epi128::<0x11>(d0, w0));
                p1_e = _mm512_xor_si512(p1_e, _mm512_clmulepi64_epi128::<0x00>(d1, w1));
                p1_o = _mm512_xor_si512(p1_o, _mm512_clmulepi64_epi128::<0x11>(d1, w1));
                pm_e = _mm512_xor_si512(pm_e, _mm512_clmulepi64_epi128::<0x00>(ds, ws));
                pm_o = _mm512_xor_si512(pm_o, _mm512_clmulepi64_epi128::<0x11>(ds, ws));
            }

            let [r0, r1] = reduce_karatsuba_lanes(p0_e, p0_o, p1_e, p1_o, pm_e, pm_o);
            _mm512_storeu_si512(dst_c0.add(j).cast(), _mm512_xor_si512(l0, r0));
            _mm512_storeu_si512(dst_c1.add(j).cast(), _mm512_xor_si512(l1, r1));
        }
    }
}
