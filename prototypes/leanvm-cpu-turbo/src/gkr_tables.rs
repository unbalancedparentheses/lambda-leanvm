//! Standard-basis `F128` table maps, ZERO-SPILL 3-cofactor `quad_sums`, and `fold_row` (AVX-512 + GFNI).
//!
//! All inner helpers rely on `-C target-cpu=native` (globally enabling AVX-512F/BW/GFNI/VPCLMULQDQ)
//! so `#[inline(always)]` works cleanly and LLVM keeps all accumulators pinned in ZMM registers.

use core::arch::x86_64::*;

use primitives::bits::transpose_bytes16x16_per_lane512;
use primitives::field::gf2_64::reduce as reduce_f64;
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

    /// Build `halves` (1 or 2) full rows (`1600` positions) of `block` into `rows`.
    pub fn rows(&self, block: &[u64], rows: &mut [u64], halves: usize) {
        assert!(block.len() >= BITS * BLOCK_WORDS && halves <= 2 && rows.len() >= halves * ROW);
        unsafe { self.rows_avx512(block, rows, halves) };
    }

    unsafe fn rows_avx512(&self, block: &[u64], rows: &mut [u64], halves: usize) {
        for g in 0..BITS / LANE_POS {
            let y = unsafe { transpose_position_bytes(block.as_ptr().add(LANE_POS * g * BLOCK_WORDS)) };
            for h in 0..halves {
                let acc = self.accumulate(&y[GROUP_BYTES * h..][..GROUP_BYTES]);
                for k in 0..2 {
                    let words = byte_planes_to_words(acc[8 * k..][..8].try_into().unwrap());
                    let dst = unsafe { rows.as_mut_ptr().add(h * ROW + k * BITS + LANE_POS * g) };
                    for (r, &w) in words.iter().enumerate() {
                        unsafe { _mm512_storeu_si512(dst.add(8 * r).cast(), w) };
                    }
                }
            }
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
fn byte_planes_to_words(a: &[__m512i; 8]) -> [__m512i; 8] {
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

/// Precomputed per-position weights and linear constants for 3-cofactor `quad_sums`.
pub struct RoundF128 {
    w0: Vec<u64>,
    w1: Vec<u64>,
    ws: Vec<u64>,
    l0: Vec<u64>,
    l1: Vec<u64>,
    ls: Vec<u64>,
}

/// Per-thread scratch for 3-cofactor `quad_sums`: holds the 3 reduced cofactors
/// (`3 × 4 rows × 5 Keccak rows × 64 slices × 16 B = 61 KiB`, or 12 KiB per Keccak row!).
/// Kept per-row (`12 KiB < 48 KiB L1d`) and split across 2 zero-spill 4-slot accumulator functions!
impl RoundF128 {
    pub fn new(weights: &[F128], kappa: F128) -> Self {
        assert_eq!(weights.len(), BITS);
        let mut w0 = vec![0u64; BITS];
        let mut w1 = vec![0u64; BITS];
        let mut ws = vec![0u64; BITS];
        let mut l0 = vec![0u64; BITS];
        let mut l1 = vec![0u64; BITS];
        let mut ls = vec![0u64; BITS];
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
        Self { w0, w1, ws, l0, l1, ls }
    }

    /// Zero-spill 3-cofactor `quad_sums`:
    /// Processes 5 Keccak rows using three dedicated zero-spill functions:
    ///   1. `build_row_cofactors`: computes 3 reduced cofactors (`12 KiB` L1d buffer, ~14 ZMMs -> 0 spills)
    ///   2. `acc_slots_0123`: accumulates slots `0..4` (`12` acc ZMMs + `10` live temps = `22` ZMMs -> 0 spills!)
    ///   3. `acc_slots_4567`: accumulates slots `4..8` (`12` acc ZMMs + `10` live temps = `22` ZMMs -> 0 spills!)
    #[inline]
    pub fn quad_sums(&self, rows: [&[u64]; 4]) -> [F128; 8] {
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
