//! Turbo L1d-resident branchless AVX-512 + GFNI `Layer::skip_sums` kernel.
//!
//! Improvements over EF's `skip_gfni.rs`:
//! 1. Fully macro-unrolled branchless `extend8` (ZERO runtime branches or match jump tables!)
//!    with `vpternlogq(0x96)` 3-way accumulation and cached `w4 = q0^q1`, `w5 = q2^q3`.
//! 2. Compact single-half L1d accumulators (`3 × 65 × 64 B = 12.48 KiB` for 24-pt or `20.8 KiB`
//!    for 22-pt, well inside Zen 5's 48 KiB L1d; 102.4 KiB witness block stays in 1 MiB L2).
//! 3. Clean `#[inline(always)]` helpers enabled globally by `-C target-cpu=native`.

use core::arch::x86_64::*;

use primitives::field::gf2_64x2::x86_64::{reduce_halves512, times_x512};
use primitives::field::{F128, F128Unreduced, powers};
use primitives::hash::positions::row_positions;
use verifier::keccak::{BITS, EMBED_BITS};

use keccak_gkr::kernels::GROUP;
use keccak_gkr::rmfe::RMFE;

use crate::gkr_tables::byte_planes_to_words;

const BLOCK_WORDS: usize = 8;
const LANES: usize = 8;
/// Tight 22-point CRT (`deg(w * e1 * e2) <= 127 + 22 + 22 = 171 < 176 = 22 * 8`).
const ACTIVE_POINTS: usize = 22;
const POINTS: usize = 24;
const RESIDUES: usize = POINTS / LANES; // 3
pub const HALF_SLOTS: usize = 65;
const WORDS: usize = 3;
const FACTORS: usize = 6;
const COLUMNS: u64 = 0x0102_0408_1020_4080;

const fn gf_mul(a: u8, b: u8) -> u8 {
    let (mut a, mut product) = (a, 0);
    let mut i = 0;
    while i < 8 {
        if (b >> i) & 1 == 1 {
            product ^= a;
        }
        a = (a << 1) ^ if a >> 7 == 1 { 0x1b } else { 0 };
        i += 1;
    }
    product
}

const POWERS: [[u8; 8 * POINTS]; POINTS] = {
    let mut powers = [[1u8; 8 * POINTS]; POINTS];
    let (mut i, mut t) = (0, 0u8);
    while i < POINTS {
        t += 1;
        let (mut conjugate, mut least) = (t, true);
        let mut k = 1;
        while k < 8 {
            conjugate = gf_mul(conjugate, conjugate);
            least &= conjugate > t;
            k += 1;
        }
        if least {
            let mut n = 1;
            while n < 8 * POINTS {
                powers[i][n] = gf_mul(powers[i][n - 1], t);
                n += 1;
            }
            i += 1;
        }
    }
    powers
};

const fn byte_map(images: [u8; 8]) -> u64 {
    let mut matrix = 0u64;
    let mut t = 0;
    while t < 8 {
        let mut i = 0;
        while i < 8 {
            matrix |= (((images[i] >> t) & 1) as u64) << (8 * (7 - t) + i);
            i += 1;
        }
        t += 1;
    }
    matrix
}

type Maps = [[u64; LANES]; RESIDUES];

const EVAL: [Maps; 2] = {
    let mut maps = [[[0u64; LANES]; RESIDUES]; 2];
    let mut h = 0;
    while h < 2 {
        let mut i = 0;
        while i < POINTS {
            let mut images = [0u8; 8];
            let mut c = 0;
            while c < 8 * EMBED_BITS {
                let (b, n) = (c / EMBED_BITS, c % EMBED_BITS);
                if (RMFE.emb[8 * h + b] >> n) & 1 == 1 {
                    images[b] ^= POWERS[i][n];
                }
                c += 1;
            }
            maps[h][i / LANES][i % LANES] = byte_map(images);
            i += 1;
        }
        h += 1;
    }
    maps
};

const WEIGHT: [Maps; 16] = {
    let mut maps = [[[0u64; LANES]; RESIDUES]; 16];
    let mut a = 0;
    while a < 16 {
        let mut i = 0;
        while i < POINTS {
            let mut images = [0u8; 8];
            let mut b = 0;
            while b < 8 {
                images[b] = POWERS[i][8 * a + b];
                b += 1;
            }
            maps[a][i / LANES][i % LANES] = byte_map(images);
            i += 1;
        }
        a += 1;
    }
    maps
};

const CRT: [Maps; ACTIVE_POINTS] = {
    const N: usize = 8 * ACTIVE_POINTS;
    let mut rows = [[0u64; 2 * WORDS]; N];
    let mut r = 0;
    while r < N {
        let mut n = 0;
        while n < N {
            rows[r][n / 64] |= (((POWERS[r / 8][n] >> (r % 8)) & 1) as u64) << (n % 64);
            n += 1;
        }
        rows[r][WORDS + r / 64] |= 1u64 << (r % 64);
        r += 1;
    }
    let mut c = 0;
    while c < N {
        let mut p = c;
        while (rows[p][c / 64] >> (c % 64)) & 1 == 0 {
            p += 1;
        }
        let pivot = rows[p];
        rows.swap(p, c);
        let mut r = 0;
        while r < N {
            if r != c && (rows[r][c / 64] >> (c % 64)) & 1 == 1 {
                let mut k = 0;
                while k < 2 * WORDS {
                    rows[r][k] ^= pivot[k];
                    k += 1;
                }
            }
            r += 1;
        }
        c += 1;
    }
    let mut maps = [[[0u64; LANES]; RESIDUES]; ACTIVE_POINTS];
    let mut n = 0;
    while n < N {
        let mut r = 0;
        while r < N {
            let bit = (rows[n][WORDS + r / 64] >> (r % 64)) & 1;
            maps[r / 8][n / 8 / LANES][n / 8 % LANES] |= bit << (8 * (7 - (n % 8)) + (r % 8));
            r += 1;
        }
        n += 1;
    }
    maps
};

#[inline(always)]
unsafe fn transpose_bytes_256(rows: [[u64; 4]; 8]) -> [u64; 32] {
    unsafe {
        let rows: [__m256i; 8] = rows.map(|row| _mm256_loadu_si256(row.as_ptr().cast()));
        let a: [__m256i; 8] = std::array::from_fn(|i| {
            if i % 2 == 0 {
                _mm256_unpacklo_epi8(rows[i], rows[i + 1])
            } else {
                _mm256_unpackhi_epi8(rows[i - 1], rows[i])
            }
        });
        let b: [__m256i; 8] = std::array::from_fn(|i| {
            let (r, c) = (i / 4, i % 4);
            let (x, y) = (a[4 * r + c / 2], a[4 * r + 2 + c / 2]);
            if c % 2 == 0 {
                _mm256_unpacklo_epi16(x, y)
            } else {
                _mm256_unpackhi_epi16(x, y)
            }
        });
        let mut out = [0u64; 32];
        for d in 0..8 {
            let (x, y) = (b[d / 2], b[4 + d / 2]);
            let v = if d % 2 == 0 {
                _mm256_unpacklo_epi32(x, y)
            } else {
                _mm256_unpackhi_epi32(x, y)
            };
            _mm256_storeu2_m128i(
                out.as_mut_ptr().add(16 + 2 * d).cast(),
                out.as_mut_ptr().add(2 * d).cast(),
                v,
            );
        }
        out
    }
}

/// Emit one slot with `vpternlogq(0x96)` 3-way XOR + accumulate.
#[inline(always)]
unsafe fn emit_slot(acc: &mut [__m512i; HALF_SLOTS], i: usize, v: [__m512i; FACTORS]) {
    unsafe {
        let p0 = _mm512_gf2p8mul_epi8(v[0], v[1]);
        let p1 = _mm512_gf2p8mul_epi8(v[2], v[3]);
        let p2 = _mm512_gf2p8mul_epi8(v[4], v[5]);
        let t = _mm512_ternarylogic_epi64::<0x96>(acc[i], p0, p1);
        acc[i] = _mm512_xor_si512(t, p2);
    }
}

/// Branchless low-4 + sum emission for one `w` group of 4 vectors across 6 factors.
#[inline(always)]
unsafe fn emit_low(acc: &mut [__m512i; HALF_SLOTS], k: usize, w: [[__m512i; 4]; FACTORS]) {
    unsafe {
        let l0 = w.map(|w| _mm512_xor_si512(w[0], w[1]));
        let l1 = w.map(|w| _mm512_xor_si512(w[2], w[3]));
        let l2 = w.map(|w| _mm512_xor_si512(w[0], w[2]));
        let l3 = w.map(|w| _mm512_xor_si512(w[1], w[3]));
        emit_slot(acc, 20 + 4 * k, l0);
        emit_slot(acc, 20 + 4 * k + 1, l1);
        emit_slot(acc, 20 + 4 * k + 2, l2);
        emit_slot(acc, 20 + 4 * k + 3, l3);
        let sum = std::array::from_fn(|f| _mm512_xor_si512(l0[f], l1[f]));
        emit_slot(acc, 56 + k, sum);
    }
}

/// Fully unrolled, 100% branchless `extend8` with `vpternlogq(0x96)` and cached `w4, w5`!
#[inline(always)]
unsafe fn extend8_unrolled(values: &[[__m512i; GROUP]; FACTORS], acc: &mut [__m512i; HALF_SLOTS]) {
    unsafe {
        // k = 0..4 (no high-mixed emission)
        for k in 0..4 {
            let w: [[__m512i; 4]; FACTORS] =
                std::array::from_fn(|f| std::array::from_fn(|l| values[f][4 * k + l]));
            emit_low(acc, k, w);
        }
        // k = 4: q0 ^ q1
        let w4: [[__m512i; 4]; FACTORS] = std::array::from_fn(|f| {
            std::array::from_fn(|l| _mm512_xor_si512(values[f][l], values[f][4 + l]))
        });
        for l in 0..4 {
            emit_slot(acc, l, w4.map(|w| w[l]));
        }
        emit_low(acc, 4, w4);

        // k = 5: q2 ^ q3
        let w5: [[__m512i; 4]; FACTORS] = std::array::from_fn(|f| {
            std::array::from_fn(|l| _mm512_xor_si512(values[f][8 + l], values[f][12 + l]))
        });
        for l in 0..4 {
            emit_slot(acc, 4 + l, w5.map(|w| w[l]));
        }
        emit_low(acc, 5, w5);

        // k = 6: q0 ^ q2
        let w6: [[__m512i; 4]; FACTORS] = std::array::from_fn(|f| {
            std::array::from_fn(|l| _mm512_xor_si512(values[f][l], values[f][8 + l]))
        });
        for l in 0..4 {
            emit_slot(acc, 8 + l, w6.map(|w| w[l]));
        }
        emit_low(acc, 6, w6);

        // k = 7: q1 ^ q3
        let w7: [[__m512i; 4]; FACTORS] = std::array::from_fn(|f| {
            std::array::from_fn(|l| _mm512_xor_si512(values[f][4 + l], values[f][12 + l]))
        });
        for l in 0..4 {
            emit_slot(acc, 12 + l, w7.map(|w| w[l]));
        }
        emit_low(acc, 7, w7);

        // k = 8: w4 ^ w5 (zero redundant q0^q1 or q2^q3 recomputation!)
        let w8: [[__m512i; 4]; FACTORS] = std::array::from_fn(|f| {
            std::array::from_fn(|l| _mm512_xor_si512(w4[f][l], w5[f][l]))
        });
        for l in 0..4 {
            emit_slot(acc, 16 + l, w8.map(|w| w[l]));
        }
        emit_low(acc, 8, w8);
    }
}

/// `2.75 KiB` L1d-resident AVX-512 `GFNI` evaluator for `P(s) in F128` directly on
/// `reconstruct_half_planes`'s 22 native byte-planes!
///
/// Eliminates:
/// - `18×` `transpose_bytes_256` calls/block in `reconstruct_half`,
/// - `self.sums` staging buffer (`3.12 KiB`/thread),
/// - `PowerBasis::to_poly` on `eq_table`,
/// - `780` scalar `mul_wide` (`add_mul`) calls/block, and `PolyEval`!
pub struct SkipEvalGfni128 {
    mats: [[u64; 16]; ACTIVE_POINTS],
}

impl SkipEvalGfni128 {
    pub fn new(s: F128) -> Self {
        let pows = powers(s, 8 * ACTIVE_POINTS);
        let mut mats = [[0u64; 16]; ACTIVE_POINTS];
        for t in 0..ACTIVE_POINTS {
            let imgs: [[u8; 16]; 8] = std::array::from_fn(|c| {
                let [lo, hi] = pows[8 * t + c].to_limbs();
                let mut b = [0u8; 16];
                b[..8].copy_from_slice(&lo.to_le_bytes());
                b[8..].copy_from_slice(&hi.to_le_bytes());
                b
            });
            for o in 0..16 {
                mats[t][o] = (0..8).fold(0u64, |m, k| {
                    let row = (0..8).fold(0u8, |r, c| r | (((imgs[c][o] >> k) & 1) << c));
                    m | (u64::from(row) << (8 * (7 - k)))
                });
            }
        }
        Self { mats }
    }

    #[inline(never)]
    unsafe fn eval_half_65_acc(
        &self,
        planes: &[__m512i; ACTIVE_POINTS],
        last: &[u8; ACTIVE_POINTS],
        eq: F128,
        acc: &mut SkipAccF128,
    ) {
        unsafe {
            let zero = _mm512_setzero_si512();
            let mut out_planes = [zero; 16];
            for t in (0..ACTIVE_POINTS).step_by(2) {
                let (x0, x1) = (planes[t], planes[t + 1]);
                let (m0, m1) = (&self.mats[t], &self.mats[t + 1]);
                for o in 0..16 {
                    let g0 = _mm512_gf2p8affine_epi64_epi8::<0>(x0, _mm512_set1_epi64(m0[o] as i64));
                    let g1 = _mm512_gf2p8affine_epi64_epi8::<0>(x1, _mm512_set1_epi64(m1[o] as i64));
                    out_planes[o] = _mm512_ternarylogic_epi64::<0x96>(out_planes[o], g0, g1);
                }
            }
            let words0 = byte_planes_to_words(out_planes[0..8].try_into().unwrap());
            let words1 = byte_planes_to_words(out_planes[8..16].try_into().unwrap());

            let [wl0, wl1] = eq.to_limbs();
            let w0 = _mm512_set1_epi64(wl0 as i64);
            let w1 = _mm512_set1_epi64(wl1 as i64);
            let ws = _mm512_set1_epi64((wl0 ^ wl1) as i64);
            for r in 0..8 {
                let v0 = words0[r];
                let v1 = words1[r];
                let vs = _mm512_xor_si512(v0, v1);
                let lane = &mut acc.lanes[r];
                lane[0] = _mm512_xor_si512(lane[0], _mm512_clmulepi64_epi128::<0x00>(w0, v0));
                lane[1] = _mm512_xor_si512(lane[1], _mm512_clmulepi64_epi128::<0x11>(w0, v0));
                lane[2] = _mm512_xor_si512(lane[2], _mm512_clmulepi64_epi128::<0x00>(w1, v1));
                lane[3] = _mm512_xor_si512(lane[3], _mm512_clmulepi64_epi128::<0x11>(w1, v1));
                lane[4] = _mm512_xor_si512(lane[4], _mm512_clmulepi64_epi128::<0x00>(ws, vs));
                lane[5] = _mm512_xor_si512(lane[5], _mm512_clmulepi64_epi128::<0x11>(ws, vs));
            }

            // Slot 64 (`HALF_SLOTS - 1`): 2 ZMM accumulators (8 output bytes each) over 22 input bytes!
            let mut acc_last = [zero; 2];
            for t in (0..ACTIVE_POINTS).step_by(2) {
                let b0 = _mm512_set1_epi8(last[t] as i8);
                let b1 = _mm512_set1_epi8(last[t + 1] as i8);
                let m0 = self.mats[t].as_ptr();
                let m1 = self.mats[t + 1].as_ptr();
                for q in 0..2 {
                    let g0 = _mm512_gf2p8affine_epi64_epi8::<0>(b0, _mm512_loadu_si512(m0.add(8 * q).cast()));
                    let g1 = _mm512_gf2p8affine_epi64_epi8::<0>(b1, _mm512_loadu_si512(m1.add(8 * q).cast()));
                    acc_last[q] = _mm512_ternarylogic_epi64::<0x96>(acc_last[q], g0, g1);
                }
            }
            let lo = _mm_cvtsi128_si64(_mm512_cvtepi64_epi8(acc_last[0])) as u64;
            let hi = _mm_cvtsi128_si64(_mm512_cvtepi64_epi8(acc_last[1])) as u64;
            acc.last ^= eq.mul_unreduced(F128::new(lo, hi));
        }
    }
}

/// Unreduced AVX-512 Karatsuba accumulator for all `65` mixed skip slots across blocks!
pub struct SkipAccF128 {
    lanes: [[__m512i; 6]; 8],
    last: F128Unreduced,
}

impl SkipAccF128 {
    #[inline]
    pub fn zero() -> Self {
        let z = unsafe { _mm512_setzero_si512() };
        Self {
            lanes: [[z; 6]; 8],
            last: F128Unreduced::ZERO,
        }
    }

    #[inline]
    pub fn merge(mut self, other: Self) -> Self {
        unsafe {
            for (a, b) in self.lanes.iter_mut().zip(other.lanes) {
                for k in 0..6 {
                    a[k] = _mm512_xor_si512(a[k], b[k]);
                }
            }
        }
        self.last ^= other.last;
        self
    }

    pub fn finalize(self) -> [F128; HALF_SLOTS] {
        let mut out = [F128::ZERO; HALF_SLOTS];
        unsafe {
            for r in 0..8 {
                let [p0_e, p0_o, p1_e, p1_o, pm_e, pm_o] = self.lanes[r];
                let d0_e = _mm512_xor_si512(p0_e, p1_e);
                let d0_o = _mm512_xor_si512(p0_o, p1_o);
                let d1_e = _mm512_ternarylogic_epi64::<0x96>(pm_e, d0_e, times_x512(p1_e));
                let d1_o = _mm512_ternarylogic_epi64::<0x96>(pm_o, d0_o, times_x512(p1_o));
                let d0 = reduce_halves512(d0_e, d0_o);
                let d1 = reduce_halves512(d1_e, d1_o);
                let mut lo = [0u64; 8];
                let mut hi = [0u64; 8];
                _mm512_storeu_si512(lo.as_mut_ptr().cast(), d0);
                _mm512_storeu_si512(hi.as_mut_ptr().cast(), d1);
                for k in 0..8 {
                    out[8 * r + k] = F128::new(lo[k], hi[k]);
                }
            }
        }
        out[HALF_SLOTS - 1] = self.last.reduce();
        out
    }
}

pub struct SkipBlockTurbo {
    /// Compact single-half L1d accumulators: `3 × 65 × 64 B = 12.48 KiB` (26% of 48 KiB L1d!).
    acc: [[__m512i; HALF_SLOTS]; RESIDUES],
    values: [[__m512i; GROUP]; FACTORS],
    weights: Vec<[__m512i; RESIDUES]>,
}

impl SkipBlockTurbo {
    pub fn new(weights: &[[u64; 2]]) -> Box<Self> {
        unsafe {
            let zero = _mm512_setzero_si512();
            let mut residues = vec![[zero; RESIDUES]; BITS / 8];
            for (res, w8) in residues.iter_mut().zip(weights[..BITS].as_chunks::<8>().0) {
                let bytes = transpose_bytes_256(w8.map(|w| [w[0], w[1], 0, 0]));
                for (&b, maps) in bytes.iter().zip(&WEIGHT) {
                    let bv = _mm512_set1_epi64(b as i64);
                    for (acc, m) in res.iter_mut().zip(maps) {
                        let mv = _mm512_loadu_si512(m.as_ptr().cast());
                        *acc = _mm512_xor_si512(*acc, _mm512_gf2p8affine_epi64_epi8::<0>(bv, mv));
                    }
                }
            }
            Box::new(Self {
                acc: [[zero; HALF_SLOTS]; RESIDUES],
                values: [[zero; GROUP]; FACTORS],
                weights: residues,
            })
        }
    }

    /// Fused `run` + direct byte-plane `SkipEvalGfni128` + unreduced AVX-512 Karatsuba accumulation!
    pub fn run_eval_acc(
        &mut self,
        ev: &SkipEvalGfni128,
        block: &[u64],
        eq_halves: [F128; 2],
        out_acc: &mut SkipAccF128,
    ) {
        unsafe {
            let zero = _mm512_setzero_si512();
            let eval_v: [[__m512i; RESIDUES]; 2] = std::array::from_fn(|h| {
                std::array::from_fn(|m| _mm512_loadu_si512(EVAL[h][m].as_ptr().cast()))
            });

            for half in 0..2 {
                self.acc = [[zero; HALF_SLOTS]; RESIDUES];
                for r in 0..5 {
                    for z in (0..64).step_by(8) {
                        let js = row_positions(r, z);
                        let bytes = js.map(|j| {
                            let groups = block[BLOCK_WORDS * j..][..8 * BLOCK_WORDS].as_chunks::<4>().0;
                            transpose_bytes_256(std::array::from_fn(|i| groups[2 * i + half]))
                        });
                        for m in 0..RESIDUES {
                            let w = js.map(|j| self.weights[j / 8][m]);
                            let maps = [eval_v[0][m], eval_v[1][m]];
                            let values = &mut self.values;
                            for q in 0..GROUP {
                                let e: [__m512i; 5] = std::array::from_fn(|x| {
                                    let lo = _mm512_gf2p8affine_epi64_epi8::<0>(
                                        _mm512_set1_epi64(bytes[x][2 * q] as i64),
                                        maps[0],
                                    );
                                    let hi = _mm512_gf2p8affine_epi64_epi8::<0>(
                                        _mm512_set1_epi64(bytes[x][2 * q + 1] as i64),
                                        maps[1],
                                    );
                                    _mm512_xor_si512(lo, hi)
                                });
                                values[0][q] = e[2];
                                values[1][q] = _mm512_xor_si512(
                                    _mm512_gf2p8mul_epi8(e[1], w[0]),
                                    _mm512_gf2p8mul_epi8(e[3], w[1]),
                                );
                                values[2][q] = e[4];
                                values[3][q] = _mm512_xor_si512(
                                    _mm512_gf2p8mul_epi8(e[3], w[2]),
                                    _mm512_gf2p8mul_epi8(e[0], w[3]),
                                );
                                values[4][q] = e[0];
                                values[5][q] = _mm512_gf2p8mul_epi8(e[1], w[4]);
                            }
                            extend8_unrolled(values, &mut self.acc[m]);
                        }
                    }
                }
                let (planes, last) = self.reconstruct_half_planes();
                ev.eval_half_65_acc(&planes, &last, eq_halves[half], out_acc);
            }
        }
    }

    #[inline(never)]
    unsafe fn reconstruct_half_planes(&self) -> ([__m512i; ACTIVE_POINTS], [u8; ACTIVE_POINTS]) {
        unsafe {
            let zero = _mm512_setzero_si512();
            let cols_v = _mm512_set1_epi64(COLUMNS as i64);
            let mut raw_planes = [[0u64; 8]; ACTIVE_POINTS];
            for g in 0..8 {
                let base = 8 * g;
                let mut points = [[0u64; LANES]; RESIDUES];
                for (pts, acc) in points.iter_mut().zip(&self.acc) {
                    let mut residues = zero;
                    for i in 0..8 {
                        let at = _mm512_set1_epi64((0xffu64 << (8 * i)) as i64);
                        let tr = _mm512_gf2p8affine_epi64_epi8::<0>(cols_v, acc[base + i]);
                        residues = _mm512_xor_si512(residues, _mm512_gf2p8affine_epi64_epi8::<0>(at, tr));
                    }
                    _mm512_storeu_si512(pts.as_mut_ptr().cast(), residues);
                }
                let mut bytes = [zero; RESIDUES];
                let pts_flat = points.as_flattened();
                for pt in (0..ACTIVE_POINTS).step_by(2) {
                    let pv0 = _mm512_set1_epi64(pts_flat[pt] as i64);
                    let pv1 = _mm512_set1_epi64(pts_flat[pt + 1] as i64);
                    let maps0 = &CRT[pt];
                    let maps1 = &CRT[pt + 1];
                    for r in 0..RESIDUES {
                        let g0 = _mm512_gf2p8affine_epi64_epi8::<0>(pv0, _mm512_loadu_si512(maps0[r].as_ptr().cast()));
                        let g1 = _mm512_gf2p8affine_epi64_epi8::<0>(pv1, _mm512_loadu_si512(maps1[r].as_ptr().cast()));
                        bytes[r] = _mm512_ternarylogic_epi64::<0x96>(bytes[r], g0, g1);
                    }
                }
                let mut bwords = [[0u64; LANES]; RESIDUES];
                for (dst, &v) in bwords.iter_mut().zip(&bytes) {
                    _mm512_storeu_si512(dst.as_mut_ptr().cast(), v);
                }
                let flat = bwords.as_flattened();
                for b in 0..ACTIVE_POINTS {
                    raw_planes[b][g] = flat[b];
                }
            }

            // Group 8: only slot 64 (lane 0) is needed!
            let mut last_bytes = [0u8; ACTIVE_POINTS];
            {
                let mut points = [[0u64; LANES]; RESIDUES];
                let at0 = _mm512_set1_epi64(0xffi64);
                for (pts, acc) in points.iter_mut().zip(&self.acc) {
                    let tr = _mm512_gf2p8affine_epi64_epi8::<0>(cols_v, acc[64]);
                    let residues = _mm512_gf2p8affine_epi64_epi8::<0>(at0, tr);
                    _mm512_storeu_si512(pts.as_mut_ptr().cast(), residues);
                }
                let mut bytes = [zero; RESIDUES];
                let pts_flat = points.as_flattened();
                for pt in (0..ACTIVE_POINTS).step_by(2) {
                    let pv0 = _mm512_set1_epi64(pts_flat[pt] as i64);
                    let pv1 = _mm512_set1_epi64(pts_flat[pt + 1] as i64);
                    let maps0 = &CRT[pt];
                    let maps1 = &CRT[pt + 1];
                    for r in 0..RESIDUES {
                        let g0 = _mm512_gf2p8affine_epi64_epi8::<0>(pv0, _mm512_loadu_si512(maps0[r].as_ptr().cast()));
                        let g1 = _mm512_gf2p8affine_epi64_epi8::<0>(pv1, _mm512_loadu_si512(maps1[r].as_ptr().cast()));
                        bytes[r] = _mm512_ternarylogic_epi64::<0x96>(bytes[r], g0, g1);
                    }
                }
                let mut bwords = [[0u64; LANES]; RESIDUES];
                for (dst, &v) in bwords.iter_mut().zip(&bytes) {
                    _mm512_storeu_si512(dst.as_mut_ptr().cast(), v);
                }
                let flat = bwords.as_flattened();
                for b in 0..ACTIVE_POINTS {
                    last_bytes[b] = (flat[b] & 0xff) as u8;
                }
            }

            let planes: [__m512i; ACTIVE_POINTS] =
                std::array::from_fn(|b| _mm512_loadu_si512(raw_planes[b].as_ptr().cast()));
            (planes, last_bytes)
        }
    }
}
