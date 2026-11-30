//! Turbo L1d-resident branchless AVX-512 + GFNI `Layer::skip_sums` kernel.
//!
//! Improvements over EF's `skip_gfni.rs`:
//! 1. Fully macro-unrolled branchless `extend8` (ZERO runtime branches or match jump tables!)
//!    with `vpternlogq(0x96)` 3-way accumulation and cached `w4 = q0^q1`, `w5 = q2^q3`.
//! 2. Compact single-half L1d accumulators (`3 × 65 × 64 B = 12.48 KiB` for 24-pt or `20.8 KiB`
//!    for 22-pt, well inside Zen 5's 48 KiB L1d; 102.4 KiB witness block stays in 1 MiB L2).
//! 3. Clean `#[inline(always)]` helpers enabled globally by `-C target-cpu=native`.

// AVX-512's own intrinsics, or on AVX2 + GFNI the same surface over two YMM registers.
#[cfg(turbo_avx512)]
use core::arch::x86_64::*;
#[cfg(not(turbo_avx512))]
use crate::simd512::*;

#[cfg(turbo_avx512)]
use primitives::field::gf2_64x2::x86_64::{reduce_halves512, times_x512};
use primitives::field::{F128, F128Unreduced, powers};
use primitives::hash::positions::row_positions;
use verifier::keccak::{BITS, EMBED_BITS};

use keccak_gkr::kernels::GROUP;
use keccak_gkr::rmfe::RMFE;

use crate::gkr_tables::byte_planes_to_words;
#[cfg(turbo_avx512)]
use primitives::simd::transpose8;

const BLOCK_WORDS: usize = 8;
const LANES: usize = 8;
/// Tight 22-point CRT (`deg(w * e1 * e2) <= 127 + 23 + 23 = 173 < 176 = 22 * 8`).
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

/// Transposed 176×176 CRT inverse columns: `CRT_COLS[8 * pt + c]` holds the 176-bit mask of
/// polynomial degrees `n in 0..176` whose coefficient `c_n` depends on bit `c` of residue `pt`.
/// Composed once per layer with `Eval_s` into a single `22 × 16` GFNI matrix (`DirectCrtEval128`),
/// completely eliminating the per-block `CRT` GFNI loop!
const CRT_COLS: [[u64; WORDS]; 8 * ACTIVE_POINTS] = {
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
    let mut cols = [[0u64; WORDS]; N];
    let mut n = 0;
    while n < N {
        let mut r = 0;
        while r < N {
            let bit = (rows[n][WORDS + r / 64] >> (r % 64)) & 1;
            cols[r][n / 64] |= bit << (n % 64);
            r += 1;
        }
        n += 1;
    }
    cols
};

/// 512-bit AVX-512 dual-half byte transpose: loads all 8 × 64-byte cache lines ONCE and
/// transposes BOTH `half = 0` (low 256b) and `half = 1` (high 256b) in a single 24-op pass!
#[inline(always)]
unsafe fn transpose_bytes_512_pair(ptr: *const u64) -> ([u64; 32], [u64; 32]) {
    unsafe {
        let rows: [__m512i; 8] = std::array::from_fn(|i| _mm512_loadu_si512(ptr.add(BLOCK_WORDS * i).cast()));
        let a: [__m512i; 8] = std::array::from_fn(|i| {
            if i % 2 == 0 {
                _mm512_unpacklo_epi8(rows[i], rows[i + 1])
            } else {
                _mm512_unpackhi_epi8(rows[i - 1], rows[i])
            }
        });
        let b: [__m512i; 8] = std::array::from_fn(|i| {
            let (r, c) = (i / 4, i % 4);
            let (x, y) = (a[4 * r + c / 2], a[4 * r + 2 + c / 2]);
            if c % 2 == 0 {
                _mm512_unpacklo_epi16(x, y)
            } else {
                _mm512_unpackhi_epi16(x, y)
            }
        });
        let mut out0 = [0u64; 32];
        let mut out1 = [0u64; 32];
        for d in 0..8 {
            let (x, y) = (b[d / 2], b[4 + d / 2]);
            let v = if d % 2 == 0 {
                _mm512_unpacklo_epi32(x, y)
            } else {
                _mm512_unpackhi_epi32(x, y)
            };
            let lo256 = _mm512_castsi512_si256(v);
            let hi256 = _mm512_extracti64x4_epi64::<1>(v);
            _mm256_storeu2_m128i(
                out0.as_mut_ptr().add(16 + 2 * d).cast(),
                out0.as_mut_ptr().add(2 * d).cast(),
                lo256,
            );
            _mm256_storeu2_m128i(
                out1.as_mut_ptr().add(16 + 2 * d).cast(),
                out1.as_mut_ptr().add(2 * d).cast(),
                hi256,
            );
        }
        (out0, out1)
    }
}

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

/// Zero-spill 9-slot emission for `k = 4..9`: keeps all 9 slot results in ZMM registers (`9 + 8 + 4 = 21` ZMMs!),
/// reading each factor pair `(0,1), (2,3), (4,5)` once and updating `acc` ONCE per slot!
#[inline(always)]
#[cfg(turbo_avx512)]
unsafe fn emit_high_and_low(
    acc: &mut [__m512i; HALF_SLOTS],
    k: usize,
    high_base: usize,
    mut load_pair: impl FnMut(usize) -> ([__m512i; 4], [__m512i; 4]),
) {
    unsafe {
        let mut sh = [acc[high_base], acc[high_base + 1], acc[high_base + 2], acc[high_base + 3]];
        let mut sl = [
            acc[20 + 4 * k],
            acc[20 + 4 * k + 1],
            acc[20 + 4 * k + 2],
            acc[20 + 4 * k + 3],
            acc[56 + k],
        ];
        for pair in 0..3 {
            let (va, vb) = load_pair(2 * pair);
            for l in 0..4 {
                sh[l] = _mm512_xor_si512(sh[l], _mm512_gf2p8mul_epi8(va[l], vb[l]));
            }
            let a01 = _mm512_xor_si512(va[0], va[1]);
            let b01 = _mm512_xor_si512(vb[0], vb[1]);
            sl[0] = _mm512_xor_si512(sl[0], _mm512_gf2p8mul_epi8(a01, b01));

            let a23 = _mm512_xor_si512(va[2], va[3]);
            let b23 = _mm512_xor_si512(vb[2], vb[3]);
            sl[1] = _mm512_xor_si512(sl[1], _mm512_gf2p8mul_epi8(a23, b23));

            let a02 = _mm512_xor_si512(va[0], va[2]);
            let b02 = _mm512_xor_si512(vb[0], vb[2]);
            sl[2] = _mm512_xor_si512(sl[2], _mm512_gf2p8mul_epi8(a02, b02));

            let a13 = _mm512_xor_si512(va[1], va[3]);
            let b13 = _mm512_xor_si512(vb[1], vb[3]);
            sl[3] = _mm512_xor_si512(sl[3], _mm512_gf2p8mul_epi8(a13, b13));

            let asum = _mm512_xor_si512(a01, a23);
            let bsum = _mm512_xor_si512(b01, b23);
            sl[4] = _mm512_xor_si512(sl[4], _mm512_gf2p8mul_epi8(asum, bsum));
        }
        acc[high_base] = sh[0];
        acc[high_base + 1] = sh[1];
        acc[high_base + 2] = sh[2];
        acc[high_base + 3] = sh[3];
        acc[20 + 4 * k] = sl[0];
        acc[20 + 4 * k + 1] = sl[1];
        acc[20 + 4 * k + 2] = sl[2];
        acc[20 + 4 * k + 3] = sl[3];
        acc[56 + k] = sl[4];
    }
}

/// Zero-spill 5-slot emission for `k = 0..4`: keeps all 5 slot accumulators in ZMM registers (`5 + 8 + 4 = 17` ZMMs!).
#[inline(always)]
#[cfg(turbo_avx512)]
unsafe fn emit_low_only(
    acc: &mut [__m512i; HALF_SLOTS],
    k: usize,
    values: &[[__m512i; GROUP]; FACTORS],
) {
    unsafe {
        let mut sl = [
            acc[20 + 4 * k],
            acc[20 + 4 * k + 1],
            acc[20 + 4 * k + 2],
            acc[20 + 4 * k + 3],
            acc[56 + k],
        ];
        let base = 4 * k;
        for pair in 0..3 {
            let f = 2 * pair;
            let va = [values[f][base], values[f][base + 1], values[f][base + 2], values[f][base + 3]];
            let vb = [
                values[f + 1][base],
                values[f + 1][base + 1],
                values[f + 1][base + 2],
                values[f + 1][base + 3],
            ];
            let a01 = _mm512_xor_si512(va[0], va[1]);
            let b01 = _mm512_xor_si512(vb[0], vb[1]);
            sl[0] = _mm512_xor_si512(sl[0], _mm512_gf2p8mul_epi8(a01, b01));

            let a23 = _mm512_xor_si512(va[2], va[3]);
            let b23 = _mm512_xor_si512(vb[2], vb[3]);
            sl[1] = _mm512_xor_si512(sl[1], _mm512_gf2p8mul_epi8(a23, b23));

            let a02 = _mm512_xor_si512(va[0], va[2]);
            let b02 = _mm512_xor_si512(vb[0], vb[2]);
            sl[2] = _mm512_xor_si512(sl[2], _mm512_gf2p8mul_epi8(a02, b02));

            let a13 = _mm512_xor_si512(va[1], va[3]);
            let b13 = _mm512_xor_si512(vb[1], vb[3]);
            sl[3] = _mm512_xor_si512(sl[3], _mm512_gf2p8mul_epi8(a13, b13));

            let asum = _mm512_xor_si512(a01, a23);
            let bsum = _mm512_xor_si512(b01, b23);
            sl[4] = _mm512_xor_si512(sl[4], _mm512_gf2p8mul_epi8(asum, bsum));
        }
        acc[20 + 4 * k] = sl[0];
        acc[20 + 4 * k + 1] = sl[1];
        acc[20 + 4 * k + 2] = sl[2];
        acc[20 + 4 * k + 3] = sl[3];
        acc[56 + k] = sl[4];
    }
}

/// Zero-spill pair-by-pair branchless `extend8`: peak 21 ZMM registers (ZERO stack spills!).
#[inline(always)]
#[cfg(turbo_avx512)]
unsafe fn extend8_unrolled(values: &[[__m512i; GROUP]; FACTORS], acc: &mut [__m512i; HALF_SLOTS]) {
    unsafe {
        for k in 0..4 {
            emit_low_only(acc, k, values);
        }
        // k = 4: q0 ^ q1
        emit_high_and_low(acc, 4, 0, |f| {
            let va = std::array::from_fn(|l| _mm512_xor_si512(values[f][l], values[f][4 + l]));
            let vb = std::array::from_fn(|l| _mm512_xor_si512(values[f + 1][l], values[f + 1][4 + l]));
            (va, vb)
        });
        // k = 5: q2 ^ q3
        emit_high_and_low(acc, 5, 4, |f| {
            let va = std::array::from_fn(|l| _mm512_xor_si512(values[f][8 + l], values[f][12 + l]));
            let vb = std::array::from_fn(|l| _mm512_xor_si512(values[f + 1][8 + l], values[f + 1][12 + l]));
            (va, vb)
        });
        // k = 6: q0 ^ q2
        emit_high_and_low(acc, 6, 8, |f| {
            let va = std::array::from_fn(|l| _mm512_xor_si512(values[f][l], values[f][8 + l]));
            let vb = std::array::from_fn(|l| _mm512_xor_si512(values[f + 1][l], values[f + 1][8 + l]));
            (va, vb)
        });
        // k = 7: q1 ^ q3
        emit_high_and_low(acc, 7, 12, |f| {
            let va = std::array::from_fn(|l| _mm512_xor_si512(values[f][4 + l], values[f][12 + l]));
            let vb = std::array::from_fn(|l| _mm512_xor_si512(values[f + 1][4 + l], values[f + 1][12 + l]));
            (va, vb)
        });
        // k = 8: q0 ^ q1 ^ q2 ^ q3 (3-way vpternlogq + xor, zero spill!)
        emit_high_and_low(acc, 8, 16, |f| {
            let va = std::array::from_fn(|l| {
                let t = _mm512_ternarylogic_epi64::<0x96>(values[f][l], values[f][4 + l], values[f][8 + l]);
                _mm512_xor_si512(t, values[f][12 + l])
            });
            let vb = std::array::from_fn(|l| {
                let t =
                    _mm512_ternarylogic_epi64::<0x96>(values[f + 1][l], values[f + 1][4 + l], values[f + 1][8 + l]);
                _mm512_xor_si512(t, values[f + 1][12 + l])
            });
            (va, vb)
        });
    }
}

/// `2.75 KiB` L1d-resident fused `Eval_s ∘ CRT` AVX-512 `GFNI` evaluator!
///
/// Composes the `22 × 22` CRT inverse matrix with `P(s) = sum_{n<176} c_n s^n` ONCE per layer
/// into a single `22 × 16` GFNI byte-matrix (`2.75 KiB`), mapping the 22 `GF(2^8)` evaluation
/// residues directly to `P(s) ∈ F128` across BOTH block halves simultaneously!
///
/// Eliminates:
/// - The ENTIRE per-block `CRT` GFNI pass (`-1,188` `vgf2p8affineqb` + `-1,188` loads/block),
/// - `raw_planes` stack scatter/reload (replaced by in-register `transpose8`),
/// - Half of all `vpbroadcastq` matrix loads (paired 2-halves `eval_both_halves_65_acc`),
/// - Half of all `out_acc` load/store round-trips (fused `eq[0] * v0 ^ eq[1] * v1` with `vpternlogq`)!
pub struct SkipEvalGfni128 {
    mats: [[u64; 16]; ACTIVE_POINTS],
}

impl SkipEvalGfni128 {
    pub fn new(s: F128) -> Self {
        let pows = powers(s, 8 * ACTIVE_POINTS);
        let mut mats = [[0u64; 16]; ACTIVE_POINTS];
        for pt in 0..ACTIVE_POINTS {
            let imgs: [[u8; 16]; 8] = std::array::from_fn(|c| {
                let col = CRT_COLS[8 * pt + c];
                let mut val = F128::ZERO;
                for w in 0..WORDS {
                    let mut mask = col[w];
                    let base = 64 * w;
                    while mask != 0 {
                        let bit = mask.trailing_zeros() as usize;
                        val += pows[base + bit];
                        mask &= mask - 1;
                    }
                }
                let [lo, hi] = val.to_limbs();
                let mut b = [0u8; 16];
                b[..8].copy_from_slice(&lo.to_le_bytes());
                b[8..].copy_from_slice(&hi.to_le_bytes());
                b
            });
            for o in 0..16 {
                mats[pt][o] = (0..8).fold(0u64, |m, k| {
                    let row = (0..8).fold(0u8, |r, c| r | (((imgs[c][o] >> k) & 1) << c));
                    m | (u64::from(row) << (8 * (7 - k)))
                });
            }
        }
        Self { mats }
    }

    #[inline(never)]
    unsafe fn eval_both_halves_65_acc(
        &self,
        planes0: &[__m512i; ACTIVE_POINTS],
        last0: &[u8; ACTIVE_POINTS],
        planes1: &[__m512i; ACTIVE_POINTS],
        last1: &[u8; ACTIVE_POINTS],
        eq_halves: [F128; 2],
        acc: &mut SkipAccF128,
    ) {
        unsafe {
            let zero = _mm512_setzero_si512();
            // Paired 2-halves evaluation split into `o = 0..8` and `o = 8..16` (16 ZMM accs, 0 spills),
            // sharing all `22 × 16 = 352` `vpbroadcastq` matrix loads across both halves!
            let mut out0_lo = [zero; 8];
            let mut out1_lo = [zero; 8];
            for t in (0..ACTIVE_POINTS).step_by(2) {
                let (x00, x01) = (planes0[t], planes0[t + 1]);
                let (x10, x11) = (planes1[t], planes1[t + 1]);
                let (m0, m1) = (&self.mats[t], &self.mats[t + 1]);
                for k in 0..8 {
                    let mv0 = _mm512_set1_epi64(m0[k] as i64);
                    let mv1 = _mm512_set1_epi64(m1[k] as i64);
                    let g00 = _mm512_gf2p8affine_epi64_epi8::<0>(x00, mv0);
                    let g01 = _mm512_gf2p8affine_epi64_epi8::<0>(x01, mv1);
                    out0_lo[k] = _mm512_ternarylogic_epi64::<0x96>(out0_lo[k], g00, g01);
                    let g10 = _mm512_gf2p8affine_epi64_epi8::<0>(x10, mv0);
                    let g11 = _mm512_gf2p8affine_epi64_epi8::<0>(x11, mv1);
                    out1_lo[k] = _mm512_ternarylogic_epi64::<0x96>(out1_lo[k], g10, g11);
                }
            }
            let w0_h0 = byte_planes_to_words(&out0_lo);
            let w0_h1 = byte_planes_to_words(&out1_lo);

            let mut out0_hi = [zero; 8];
            let mut out1_hi = [zero; 8];
            for t in (0..ACTIVE_POINTS).step_by(2) {
                let (x00, x01) = (planes0[t], planes0[t + 1]);
                let (x10, x11) = (planes1[t], planes1[t + 1]);
                let (m0, m1) = (&self.mats[t], &self.mats[t + 1]);
                for k in 0..8 {
                    let mv0 = _mm512_set1_epi64(m0[8 + k] as i64);
                    let mv1 = _mm512_set1_epi64(m1[8 + k] as i64);
                    let g00 = _mm512_gf2p8affine_epi64_epi8::<0>(x00, mv0);
                    let g01 = _mm512_gf2p8affine_epi64_epi8::<0>(x01, mv1);
                    out0_hi[k] = _mm512_ternarylogic_epi64::<0x96>(out0_hi[k], g00, g01);
                    let g10 = _mm512_gf2p8affine_epi64_epi8::<0>(x10, mv0);
                    let g11 = _mm512_gf2p8affine_epi64_epi8::<0>(x11, mv1);
                    out1_hi[k] = _mm512_ternarylogic_epi64::<0x96>(out1_hi[k], g10, g11);
                }
            }
            let w1_h0 = byte_planes_to_words(&out0_hi);
            let w1_h1 = byte_planes_to_words(&out1_hi);

            // Fused 2-half `vpternlogq(0x96)` Karatsuba accumulation into `acc.lanes[0..8]`!
            let [e0_l0, e0_l1] = eq_halves[0].to_limbs();
            let [e1_l0, e1_l1] = eq_halves[1].to_limbs();
            let a0 = _mm512_set1_epi64(e0_l0 as i64);
            let a1 = _mm512_set1_epi64(e0_l1 as i64);
            let a_s = _mm512_set1_epi64((e0_l0 ^ e0_l1) as i64);
            let b0 = _mm512_set1_epi64(e1_l0 as i64);
            let b1 = _mm512_set1_epi64(e1_l1 as i64);
            let b_s = _mm512_set1_epi64((e1_l0 ^ e1_l1) as i64);
            for r in 0..8 {
                let (v0_0, v1_0) = (w0_h0[r], w1_h0[r]);
                let vs_0 = _mm512_xor_si512(v0_0, v1_0);
                let (v0_1, v1_1) = (w0_h1[r], w1_h1[r]);
                let vs_1 = _mm512_xor_si512(v0_1, v1_1);
                let lane = &mut acc.lanes[r];
                lane[0] = _mm512_ternarylogic_epi64::<0x96>(
                    lane[0],
                    _mm512_clmulepi64_epi128::<0x00>(a0, v0_0),
                    _mm512_clmulepi64_epi128::<0x00>(b0, v0_1),
                );
                lane[1] = _mm512_ternarylogic_epi64::<0x96>(
                    lane[1],
                    _mm512_clmulepi64_epi128::<0x11>(a0, v0_0),
                    _mm512_clmulepi64_epi128::<0x11>(b0, v0_1),
                );
                lane[2] = _mm512_ternarylogic_epi64::<0x96>(
                    lane[2],
                    _mm512_clmulepi64_epi128::<0x00>(a1, v1_0),
                    _mm512_clmulepi64_epi128::<0x00>(b1, v1_1),
                );
                lane[3] = _mm512_ternarylogic_epi64::<0x96>(
                    lane[3],
                    _mm512_clmulepi64_epi128::<0x11>(a1, v1_0),
                    _mm512_clmulepi64_epi128::<0x11>(b1, v1_1),
                );
                lane[4] = _mm512_ternarylogic_epi64::<0x96>(
                    lane[4],
                    _mm512_clmulepi64_epi128::<0x00>(a_s, vs_0),
                    _mm512_clmulepi64_epi128::<0x00>(b_s, vs_1),
                );
                lane[5] = _mm512_ternarylogic_epi64::<0x96>(
                    lane[5],
                    _mm512_clmulepi64_epi128::<0x11>(a_s, vs_0),
                    _mm512_clmulepi64_epi128::<0x11>(b_s, vs_1),
                );
            }

            // Slot 64 (`HALF_SLOTS - 1`) for both halves simultaneously sharing `m0`/`m1` loads!
            let mut l0_acc = [zero; 2];
            let mut l1_acc = [zero; 2];
            for t in (0..ACTIVE_POINTS).step_by(2) {
                let s00 = _mm512_set1_epi8(last0[t] as i8);
                let s01 = _mm512_set1_epi8(last0[t + 1] as i8);
                let s10 = _mm512_set1_epi8(last1[t] as i8);
                let s11 = _mm512_set1_epi8(last1[t + 1] as i8);
                let m0 = self.mats[t].as_ptr();
                let m1 = self.mats[t + 1].as_ptr();
                for q in 0..2 {
                    let mv0 = _mm512_loadu_si512(m0.add(8 * q).cast());
                    let mv1 = _mm512_loadu_si512(m1.add(8 * q).cast());
                    l0_acc[q] = _mm512_ternarylogic_epi64::<0x96>(
                        l0_acc[q],
                        _mm512_gf2p8affine_epi64_epi8::<0>(s00, mv0),
                        _mm512_gf2p8affine_epi64_epi8::<0>(s01, mv1),
                    );
                    l1_acc[q] = _mm512_ternarylogic_epi64::<0x96>(
                        l1_acc[q],
                        _mm512_gf2p8affine_epi64_epi8::<0>(s10, mv0),
                        _mm512_gf2p8affine_epi64_epi8::<0>(s11, mv1),
                    );
                }
            }
            let lo0 = _mm_cvtsi128_si64(_mm512_cvtepi64_epi8(l0_acc[0])) as u64;
            let hi0 = _mm_cvtsi128_si64(_mm512_cvtepi64_epi8(l0_acc[1])) as u64;
            let lo1 = _mm_cvtsi128_si64(_mm512_cvtepi64_epi8(l1_acc[0])) as u64;
            let hi1 = _mm_cvtsi128_si64(_mm512_cvtepi64_epi8(l1_acc[1])) as u64;
            acc.last ^= eq_halves[0].mul_unreduced(F128::new(lo0, hi0));
            acc.last ^= eq_halves[1].mul_unreduced(F128::new(lo1, hi1));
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

/// Shared per-layer precomputed `Skip` weight residues (computed ONCE per layer instead of 32×!).
pub struct SkipWeights {
    weights: Vec<[__m512i; RESIDUES]>,
}

impl SkipWeights {
    pub fn new(weights: &[[u64; 2]]) -> Self {
        assert!(weights.len() >= BITS, "SkipWeights requires >= {BITS} weights");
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
            Self { weights: residues }
        }
    }
}

pub struct SkipScratch {
    /// Dual-half L1d accumulators: `2 × 3 × 65 × 64 B = 24.96 KiB` (52% of 48 KiB L1d!).
    acc: [[[__m512i; HALF_SLOTS]; RESIDUES]; 2],
    values: [[__m512i; GROUP]; FACTORS],
}

thread_local! {
    static TLS_SKIP_SCRATCH: std::cell::RefCell<Option<Box<SkipScratch>>> = const { std::cell::RefCell::new(None) };
}

/// Borrow a thread-local L1d-hot `SkipScratch` (zero `Box` allocation per layer!).
#[inline]
pub fn with_skip_scratch<R>(f: impl FnOnce(&mut SkipScratch) -> R) -> R {
    TLS_SKIP_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let scratch = guard.get_or_insert_with(|| {
            let zero = unsafe { _mm512_setzero_si512() };
            Box::new(SkipScratch {
                acc: [[[zero; HALF_SLOTS]; RESIDUES]; 2],
                values: [[zero; GROUP]; FACTORS],
            })
        });
        f(scratch)
    })
}

impl SkipScratch {
    /// Fused dual-half 512-bit `run` + direct `Eval_s ∘ CRT` + unreduced AVX-512 Karatsuba accumulation!
    pub fn run_eval_acc(
        &mut self,
        weights: &SkipWeights,
        ev: &SkipEvalGfni128,
        block: &[u64],
        eq_halves: [F128; 2],
        out_acc: &mut SkipAccF128,
    ) {
        assert!(block.len() >= BITS * BLOCK_WORDS, "block slice too short for skip_sums");
        unsafe {
            let zero = _mm512_setzero_si512();
            let eval_v: [[__m512i; RESIDUES]; 2] = std::array::from_fn(|h| {
                std::array::from_fn(|m| _mm512_loadu_si512(EVAL[h][m].as_ptr().cast()))
            });

            self.acc = [[[zero; HALF_SLOTS]; RESIDUES]; 2];
            for r in 0..5 {
                for z in (0..64).step_by(8) {
                    let js = row_positions(r, z);
                    let pairs = js.map(|j| transpose_bytes_512_pair(block.as_ptr().add(BLOCK_WORDS * j)));
                    let bytes_halves = [pairs.map(|p| p.0), pairs.map(|p| p.1)];
                    for m in 0..RESIDUES {
                        let w = js.map(|j| weights.weights[j / 8][m]);
                        let maps = [eval_v[0][m], eval_v[1][m]];
                        let values = &mut self.values;
                        #[cfg(turbo_avx2)]
                        for (half, bytes) in bytes_halves.iter().enumerate() {
                            ymm::run_group(bytes, maps, w, values, &mut self.acc[half][m]);
                        }
                        #[cfg(turbo_avx512)]
                        for (half, bytes) in bytes_halves.iter().enumerate() {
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
                            extend8_unrolled(values, &mut self.acc[half][m]);
                        }
                    }
                }
            }
            let (planes0, last0) = Self::extract_half_residues(&self.acc[0]);
            let (planes1, last1) = Self::extract_half_residues(&self.acc[1]);
            ev.eval_both_halves_65_acc(&planes0, &last0, &planes1, &last1, eq_halves, out_acc);
        }
    }

    /// Extract the 22 native residue byte-planes directly from `acc` via in-register
    /// `transpose8` (ZERO `CRT` GFNI loop, ZERO `raw_planes` stack scatter/reload!).
    #[inline(never)]
    unsafe fn extract_half_residues(
        acc_half: &[[__m512i; HALF_SLOTS]; RESIDUES],
    ) -> ([__m512i; ACTIVE_POINTS], [u8; ACTIVE_POINTS]) {
        unsafe {
            let zero = _mm512_setzero_si512();
            let cols_v = _mm512_set1_epi64(COLUMNS as i64);
            let at_v: [__m512i; 8] = std::array::from_fn(|i| _mm512_set1_epi64((0xffu64 << (8 * i)) as i64));
            let mut planes = [zero; ACTIVE_POINTS];
            let mut last_bytes = [0u8; ACTIVE_POINTS];

            for r_blk in 0..RESIDUES {
                let acc = &acc_half[r_blk];
                let rows: [__m512i; 8] = std::array::from_fn(|g| {
                    let base = 8 * g;
                    let mut res = zero;
                    for pair in 0..4 {
                        let i0 = 2 * pair;
                        let i1 = i0 + 1;
                        let t0 = _mm512_gf2p8affine_epi64_epi8::<0>(cols_v, acc[base + i0]);
                        let t1 = _mm512_gf2p8affine_epi64_epi8::<0>(cols_v, acc[base + i1]);
                        res = _mm512_ternarylogic_epi64::<0x96>(
                            res,
                            _mm512_gf2p8affine_epi64_epi8::<0>(at_v[i0], t0),
                            _mm512_gf2p8affine_epi64_epi8::<0>(at_v[i1], t1),
                        );
                    }
                    res
                });
                let cols = transpose8(rows);
                let pt_base = 8 * r_blk;
                let take = (ACTIVE_POINTS - pt_base).min(8);
                planes[pt_base..pt_base + take].copy_from_slice(&cols[..take]);

                // Slot 64 (lane 0 byte 0 of each point in this residue block)
                let tr64 = _mm512_gf2p8affine_epi64_epi8::<0>(cols_v, acc[64]);
                let res64 = _mm512_gf2p8affine_epi64_epi8::<0>(at_v[0], tr64);
                let mut words = [0u64; 8];
                _mm512_storeu_si512(words.as_mut_ptr().cast(), res64);
                for l in 0..take {
                    last_bytes[pt_base + l] = (words[l] & 0xff) as u8;
                }
            }

            (planes, last_bytes)
        }
    }
}

/// The inner loop on AVX2: [`SkipScratch::run_eval_acc`]'s values and `extend8` one YMM half of the
/// 512-bit layout at a time. Every operation is lane-wise, so the halves are independent, and a half's
/// working set (`9` accumulators and `8` factor vectors) nearly fits AVX2's sixteen registers where the
/// two-register emulation of the whole needs twice that and spills.
#[cfg(turbo_avx2)]
mod ymm {
    use super::{FACTORS, HALF_SLOTS};
    use crate::simd512::__m512i;
    use core::arch::x86_64::{
        __m256i, _mm256_gf2p8affine_epi64_epi8, _mm256_gf2p8mul_epi8, _mm256_set1_epi64x, _mm256_xor_si256,
    };
    use keccak_gkr::kernels::GROUP;

    #[inline(always)]
    fn x(a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: the cfg enables AVX2.
        unsafe { _mm256_xor_si256(a, b) }
    }

    #[inline(always)]
    fn mul(a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: the cfg (`turbo_avx2_gfni`) enables GFNI with AVX2.
        unsafe { _mm256_gf2p8mul_epi8(a, b) }
    }

    #[inline(always)]
    fn map(bytes: u64, m: __m256i) -> __m256i {
        // SAFETY: as `mul`.
        unsafe { _mm256_gf2p8affine_epi64_epi8::<0>(_mm256_set1_epi64x(bytes as i64), m) }
    }

    #[inline(always)]
    pub(super) fn run_group(
        bytes: &[[u64; 32]; 5],
        maps: [__m512i; 2],
        w: [__m512i; 5],
        values: &mut [[__m512i; GROUP]; FACTORS],
        acc: &mut [__m512i; HALF_SLOTS],
    ) {
        half::<0>(bytes, maps, w, values, acc);
        half::<1>(bytes, maps, w, values, acc);
    }

    #[inline(always)]
    fn half<const H: usize>(
        bytes: &[[u64; 32]; 5],
        maps: [__m512i; 2],
        w: [__m512i; 5],
        values: &mut [[__m512i; GROUP]; FACTORS],
        acc: &mut [__m512i; HALF_SLOTS],
    ) {
        let (m0, m1) = (maps[0].0[H], maps[1].0[H]);
        let w = w.map(|w| w.0[H]);
        for q in 0..GROUP {
            let e: [__m256i; 5] = std::array::from_fn(|i| x(map(bytes[i][2 * q], m0), map(bytes[i][2 * q + 1], m1)));
            values[0][q].0[H] = e[2];
            values[1][q].0[H] = x(mul(e[1], w[0]), mul(e[3], w[1]));
            values[2][q].0[H] = e[4];
            values[3][q].0[H] = x(mul(e[3], w[2]), mul(e[0], w[3]));
            values[4][q].0[H] = e[0];
            values[5][q].0[H] = mul(e[1], w[4]);
        }
        emit::<0, H>(values, acc);
        emit::<1, H>(values, acc);
        emit::<2, H>(values, acc);
        emit::<3, H>(values, acc);
        emit::<4, H>(values, acc);
        emit::<5, H>(values, acc);
        emit::<6, H>(values, acc);
        emit::<7, H>(values, acc);
        emit::<8, H>(values, acc);
    }

    /// Extension vector `K` of `extend8_unrolled` on half `H`: its slots' accumulators stay in
    /// registers across the three factor pairs.
    #[inline(always)]
    fn emit<const K: usize, const H: usize>(values: &[[__m512i; GROUP]; FACTORS], acc: &mut [__m512i; HALF_SLOTS]) {
        let high = K >= 4;
        let hb = 4 * K.saturating_sub(4);
        let mut sh: [__m256i; 4] = std::array::from_fn(|l| acc[hb + l].0[H]);
        let mut sl: [__m256i; 5] =
            std::array::from_fn(|l| if l < 4 { acc[20 + 4 * K + l].0[H] } else { acc[56 + K].0[H] });
        for pair in 0..3 {
            let vec = |f: usize| -> [__m256i; 4] {
                std::array::from_fn(|l| {
                    let q = |j: usize| values[f][4 * j + l].0[H];
                    match K {
                        0..4 => q(K),
                        4 => x(q(0), q(1)),
                        5 => x(q(2), q(3)),
                        6 => x(q(0), q(2)),
                        7 => x(q(1), q(3)),
                        _ => x(x(q(0), q(1)), x(q(2), q(3))),
                    }
                })
            };
            let (va, vb) = (vec(2 * pair), vec(2 * pair + 1));
            if high {
                for l in 0..4 {
                    sh[l] = x(sh[l], mul(va[l], vb[l]));
                }
            }
            let (a01, b01) = (x(va[0], va[1]), x(vb[0], vb[1]));
            let (a23, b23) = (x(va[2], va[3]), x(vb[2], vb[3]));
            sl[0] = x(sl[0], mul(a01, b01));
            sl[1] = x(sl[1], mul(a23, b23));
            sl[4] = x(sl[4], mul(x(a01, a23), x(b01, b23)));
            sl[2] = x(sl[2], mul(x(va[0], va[2]), x(vb[0], vb[2])));
            sl[3] = x(sl[3], mul(x(va[1], va[3]), x(vb[1], vb[3])));
        }
        if high {
            for l in 0..4 {
                acc[hb + l].0[H] = sh[l];
            }
        }
        for l in 0..4 {
            acc[20 + 4 * K + l].0[H] = sl[l];
        }
        acc[56 + K].0[H] = sl[4];
    }
}
