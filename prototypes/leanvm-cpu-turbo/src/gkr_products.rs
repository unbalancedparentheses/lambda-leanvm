//! Full-512-bit AVX-512 + GFNI `Layer::pack_products` kernel.
//!
//! Improvements over EF's `products_gfni.rs`:
//! 1. Phase 1 (`evaluate` + `stage_lane_byte`) upgraded from 256-bit AVX2 (`__m256i`, 6 loops)
//!    to 512-bit AVX-512 (`__m512i`, 3 loops packing 2 points per ZMM = 2x fewer instructions!).
//! 2. L1d-tiled Phase 1 -> Phase 2 fusion (`TILE = 20` lane bytes = 30.7 KiB staged buffer
//!    instead of 307 KiB spilling to L2!).
//! 3. Zero-overhead direct ZMM staging matching Phase 2's 24 ZMM pairs.

use core::arch::x86_64::*;

use primitives::bits::transpose_bytes16x16_per_lane256;
use primitives::field::F128;
use verifier::keccak::{BITS, EMBED_BITS, PRODUCT_BITS};

use keccak_gkr::rmfe::RMFE;

const PACKS: usize = 32;

const BLOCK_WORDS: usize = 8;
const POINTS: usize = 6;
const POINT_PAIRS: usize = POINTS / 2; // 3 pairs of points packed into 512-bit ZMMs
const PAYLOAD_BITS: usize = 48 * PACKS;
const STAGED_ZMM: usize = 8 * POINT_PAIRS; // 24 ZMMs (= 48 YMMs)
const WEIGHT_BYTES: usize = 16;
const BIT_TRANSPOSE: i64 = 0x8040_2010_0804_0201_u64 as i64;
const COLUMN_BIT_POSITION: [usize; 8] = [7, 6, 5, 4, 3, 2, 1, 0];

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

const fn value(p: u32, i: usize) -> u8 {
    let (mut v, mut n) = (0, 0);
    while n < EMBED_BITS {
        if (p >> n) & 1 == 1 {
            v ^= POWERS[i][n];
        }
        n += 1;
    }
    v
}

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

/// `EVAL_PAIR[h][p]` holds 8 quadwords: low 4 qwords = `EVAL[h][2*p]`, high 4 qwords = `EVAL[h][2*p+1]`.
const EVAL_PAIR: [[[u64; 8]; POINT_PAIRS]; 2] = {
    let mut eval = [[0u64; POINTS]; 2];
    let mut h = 0;
    while h < 2 {
        let mut i = 0;
        while i < POINTS {
            let mut images = [0u8; 8];
            let mut b = 0;
            while b < 8 {
                images[b] = value(RMFE.emb[8 * h + b], i);
                b += 1;
            }
            eval[h][i] = byte_map(images);
            i += 1;
        }
        h += 1;
    }
    let mut out = [[[0u64; 8]; POINT_PAIRS]; 2];
    let mut h = 0;
    while h < 2 {
        let mut p = 0;
        while p < POINT_PAIRS {
            let e0 = eval[h][2 * p];
            let e1 = eval[h][2 * p + 1];
            out[h][p] = [e0, e0, e0, e0, e1, e1, e1, e1];
            p += 1;
        }
        h += 1;
    }
    out
};

/// `ONES_PAIR[p]` holds 64 bytes: low 32 bytes = `ONES[2*p]`, high 32 bytes = `ONES[2*p+1]`.
const ONES_PAIR: [[u8; 64]; POINT_PAIRS] = {
    let mut ones = [0u8; POINTS];
    let mut i = 0;
    while i < POINTS {
        ones[i] = value(RMFE.ones, i);
        i += 1;
    }
    let mut out = [[0u8; 64]; POINT_PAIRS];
    let mut p = 0;
    while p < POINT_PAIRS {
        let mut k = 0;
        while k < 32 {
            out[p][k] = ones[2 * p];
            out[p][32 + k] = ones[2 * p + 1];
            k += 1;
        }
        p += 1;
    }
    out
};

const CRT: [u64; 8 * POINTS] = {
    const N: usize = 8 * POINTS;
    let mut rows = [[0u64; 2]; N];
    let mut r = 0;
    while r < N {
        let mut n = 0;
        while n < N {
            rows[r][0] |= (((POWERS[r / 8][n] >> (r % 8)) & 1) as u64) << n;
            n += 1;
        }
        rows[r][1] = 1 << r;
        r += 1;
    }
    let mut c = 0;
    while c < N {
        let mut p = c;
        while (rows[p][0] >> c) & 1 == 0 {
            p += 1;
        }
        let pivot = rows[p];
        rows.swap(p, c);
        let mut r = 0;
        while r < N {
            if r != c && (rows[r][0] >> c) & 1 == 1 {
                rows[r][0] ^= pivot[0];
                rows[r][1] ^= pivot[1];
            }
            r += 1;
        }
        c += 1;
    }
    let mut crt = [0u64; N];
    let mut n = 0;
    while n < N {
        crt[n] = rows[n][1];
        n += 1;
    }
    crt
};

/// Slot index in `out[0..PAYLOAD_BITS]` for `(pack q, bit 8*i + t)`.
/// Pair `p = i / 2`, half `h = i % 2`, register `pair = 8 * p + j`,
/// output YMM slot `r = 2 * pair + h = 16 * p + 2 * j + h`.
const SLOT: [[u16; 8 * POINTS]; PACKS] = {
    let mut slot = [[0u16; 8 * POINTS]; PACKS];
    let mut i = 0;
    while i < POINTS {
        let p = i / 2;
        let h = i % 2;
        let mut j = 0;
        while j < 8 {
            let r = 16 * p + 2 * j + h;
            let mut l = 0;
            while l < 2 {
                let mut d = 0;
                while d < 2 {
                    let byte = 2 * j + d;
                    let q = 16 * (byte / 8) + 8 * l + byte % 8;
                    let mut t = 0;
                    while t < 8 {
                        slot[q][8 * i + t] = (32 * r + 8 * (2 * l + d) + t) as u16;
                        t += 1;
                    }
                    d += 1;
                }
                l += 1;
            }
            j += 1;
        }
        i += 1;
    }
    slot
};

const SPLIT_256: [u8; 32] = {
    let mut t = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        let j = i % 16;
        t[i] = if j < 8 { 2 * j as u8 } else { 2 * (j - 8) as u8 + 1 };
        i += 1;
    }
    t
};

#[inline(always)]
fn bit(w: F128, n: usize) -> u8 {
    ((w.to_limbs()[n / 64] >> (n % 64)) & 1) as u8
}

fn lane_byte_matrices(w: &[F128]) -> [u64; WEIGHT_BYTES] {
    std::array::from_fn(|b| {
        (0..8).fold(0u64, |m, i| {
            let row = (0..8).fold(0u8, |row, k| row | (bit(w[COLUMN_BIT_POSITION[k]], 8 * b + i) << k));
            m | ((row as u64) << (8 * (7 - i)))
        })
    })
}

/// Convert accumulated payload bit sums into the 32 packs' degree-46 product polynomials.
pub fn coefficients(sums: &[F128]) -> Vec<[F128; PRODUCT_BITS]> {
    assert_eq!(sums.len(), PAYLOAD_BITS);
    SLOT.iter()
        .map(|slot| {
            let bits: [F128; 8 * POINTS] = std::array::from_fn(|r| sums[slot[r] as usize]);
            std::array::from_fn(|n| {
                let mut mask = CRT[n];
                let mut c = F128::ZERO;
                while mask != 0 {
                    c += bits[mask.trailing_zeros() as usize];
                    mask &= mask - 1;
                }
                c
            })
        })
        .collect()
}

pub struct ProductSumsTurbo {
    row_bytes: Vec<(u8, u8, u8)>,
    matrices: Vec<[u64; WEIGHT_BYTES]>,
}

/// Tile size in active lane bytes for L1d-resident staging (20 * 24 * 64 B = 30.7 KiB < 48 KiB L1d!).
const TILE_BYTES: usize = 20;

pub struct ProductScratch {
    staged: Vec<__m512i>,
    acc: Box<[[__m512i; WEIGHT_BYTES]; STAGED_ZMM]>,
    pub out: Box<[[u64; 2]; PAYLOAD_BITS]>,
}

impl ProductSumsTurbo {
    pub fn new(weights: &[F128]) -> Self {
        assert!(weights.len() >= BITS);
        let lane_bytes: Vec<Option<[u64; WEIGHT_BYTES]>> = (0..BITS / 8)
            .map(|o| {
                let w = &weights[8 * o..8 * o + 8];
                w.iter().any(|&x| x != F128::ZERO).then(|| lane_byte_matrices(w))
            })
            .collect();
        let mut row_bytes = Vec::new();
        let mut matrices = Vec::new();
        for y in 0..5usize {
            for zb in 0..8usize {
                let at = |x: usize| &lane_bytes[8 * (x + 5 * y) + zb];
                let mask = (0..5).fold(0u8, |m, x| m | (u8::from(at(x).is_some()) << x));
                if mask != 0 {
                    row_bytes.push((y as u8, zb as u8, mask));
                    matrices.extend((0..5).filter_map(|x| *at(x)));
                }
            }
        }
        Self { row_bytes, matrices }
    }

    pub fn scratch(&self) -> ProductScratch {
        // SAFETY: AVX-512F enabled via target-cpu=native on Zen 5.
        let zero = unsafe { _mm512_setzero_si512() };
        ProductScratch {
            staged: vec![zero; STAGED_ZMM * (TILE_BYTES + 5)],
            acc: Box::new([[zero; WEIGHT_BYTES]; STAGED_ZMM]),
            out: Box::new([[0u64; 2]; PAYLOAD_BITS]),
        }
    }

    pub fn block_sums(&self, s: &mut ProductScratch, block: &[u64]) {
        // SAFETY: AVX-512F/BW and GFNI enabled via target-cpu=native on Zen 5.
        unsafe { self.block_sums_avx512(s, block) };
    }

    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "gfni")]
    unsafe fn block_sums_avx512(&self, s: &mut ProductScratch, block: &[u64]) {
        let zero = _mm512_setzero_si512();
        for pair_acc in s.acc.iter_mut() {
            *pair_acc = [zero; WEIGHT_BYTES];
        }

        let split = unsafe { _mm256_loadu_si256(SPLIT_256.as_ptr().cast()) };
        let eval0: [__m512i; POINT_PAIRS] =
            std::array::from_fn(|p| unsafe { _mm512_loadu_si512(EVAL_PAIR[0][p].as_ptr().cast()) });
        let eval1: [__m512i; POINT_PAIRS] =
            std::array::from_fn(|p| unsafe { _mm512_loadu_si512(EVAL_PAIR[1][p].as_ptr().cast()) });
        let ones: [__m512i; POINT_PAIRS] =
            std::array::from_fn(|p| unsafe { _mm512_loadu_si512(ONES_PAIR[p].as_ptr().cast()) });
        let bit_transpose = _mm512_set1_epi64(BIT_TRANSPOSE);

        let stride = TILE_BYTES + 5;
        let mut values = [[[zero; POINT_PAIRS]; 8]; 5];
        let mut tile_len = 0usize;
        let mut tile_mat_start = 0usize;

        for &(y, zb, mask) in &self.row_bytes {
            let (y, zb) = (y as usize, zb as usize);
            for (x, lane) in values.iter_mut().enumerate() {
                let base_pos = 64 * (x + 5 * y) + 8 * zb;
                for (k, v) in lane.iter_mut().enumerate() {
                    let wp = unsafe { block.as_ptr().add((base_pos + k) * BLOCK_WORDS) };
                    let w0 = _mm256_shuffle_epi8(unsafe { _mm256_loadu_si256(wp.cast()) }, split);
                    let w1 = _mm256_shuffle_epi8(unsafe { _mm256_loadu_si256(wp.add(4).cast()) }, split);
                    let lo512 = _mm512_broadcast_i64x4(_mm256_unpacklo_epi64(w0, w1));
                    let hi512 = _mm512_broadcast_i64x4(_mm256_unpackhi_epi64(w0, w1));
                    for p in 0..POINT_PAIRS {
                        v[p] = _mm512_xor_si512(
                            _mm512_gf2p8affine_epi64_epi8::<0>(lo512, eval0[p]),
                            _mm512_gf2p8affine_epi64_epi8::<0>(hi512, eval1[p]),
                        );
                    }
                }
            }
            for x in (0..5).filter(|x| (mask >> x) & 1 == 1) {
                let e = [&values[x], &values[(x + 1) % 5], &values[(x + 2) % 5]];
                for p in 0..POINT_PAIRS {
                    let o = ones[p];
                    let prod: [__m512i; 8] = std::array::from_fn(|k| {
                        let (a, b, c) = (e[0][k][p], e[1][k][p], e[2][k][p]);
                        _mm512_xor_si512(
                            _mm512_gf2p8mul_epi8(_mm512_xor_si512(a, c), o),
                            _mm512_gf2p8mul_epi8(b, c),
                        )
                    });
                    let w = interleave_planes_512(prod);
                    for j in 0..8 {
                        let col = _mm512_gf2p8affine_epi64_epi8::<0>(bit_transpose, w[j]);
                        *unsafe { s.staged.get_unchecked_mut((8 * p + j) * stride + tile_len) } = col;
                    }
                }
                tile_len += 1;
            }
            if tile_len >= TILE_BYTES {
                unsafe {
                    self.accumulate_tile(
                        &s.staged,
                        stride,
                        tile_len,
                        &self.matrices[tile_mat_start..tile_mat_start + tile_len],
                        &mut s.acc,
                    );
                }
                tile_mat_start += tile_len;
                tile_len = 0;
            }
        }
        if tile_len > 0 {
            unsafe {
                self.accumulate_tile(
                    &s.staged,
                    stride,
                    tile_len,
                    &self.matrices[tile_mat_start..tile_mat_start + tile_len],
                    &mut s.acc,
                );
            }
        }

        // Transpose 16 output byte-planes per ZMM half to field elements.
        for (pair, pair_acc) in s.acc.iter().enumerate() {
            let lo_planes: [__m256i; WEIGHT_BYTES] =
                std::array::from_fn(|b| _mm512_castsi512_si256(pair_acc[b]));
            let hi_planes: [__m256i; WEIGHT_BYTES] =
                std::array::from_fn(|b| _mm512_extracti64x4_epi64::<1>(pair_acc[b]));
            for (h, mut sums) in [lo_planes, hi_planes].into_iter().enumerate() {
                let r = 2 * pair + h;
                transpose_bytes16x16_per_lane256(&mut sums);
                for (k, &sum) in sums.iter().enumerate() {
                    let h0 = _mm256_castsi256_si128(sum);
                    let h1 = _mm256_extracti128_si256::<1>(sum);
                    unsafe {
                        _mm_storeu_si128(s.out[32 * r + k].as_mut_ptr().cast(), h0);
                        _mm_storeu_si128(s.out[32 * r + 16 + k].as_mut_ptr().cast(), h1);
                    }
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "gfni")]
    unsafe fn accumulate_tile(
        &self,
        staged: &[__m512i],
        stride: usize,
        tile_len: usize,
        matrices: &[[u64; WEIGHT_BYTES]],
        acc: &mut [[__m512i; WEIGHT_BYTES]; STAGED_ZMM],
    ) {
        for (pair, pair_acc) in acc.iter_mut().enumerate() {
            let row = unsafe { staged.as_ptr().add(pair * stride) };
            let mut sums = *pair_acc;
            let mut a = 0usize;
            while a + 1 < tile_len {
                let c0 = unsafe { *row.add(a) };
                let c1 = unsafe { *row.add(a + 1) };
                let m0 = &matrices[a];
                let m1 = &matrices[a + 1];
                for (b, ab) in sums.iter_mut().enumerate() {
                    let g0 = _mm512_gf2p8affine_epi64_epi8::<0>(c0, _mm512_set1_epi64(m0[b] as i64));
                    let g1 = _mm512_gf2p8affine_epi64_epi8::<0>(c1, _mm512_set1_epi64(m1[b] as i64));
                    *ab = _mm512_ternarylogic_epi64::<0x96>(*ab, g0, g1);
                }
                a += 2;
            }
            if a < tile_len {
                let c0 = unsafe { *row.add(a) };
                let m0 = &matrices[a];
                for (b, ab) in sums.iter_mut().enumerate() {
                    *ab = _mm512_xor_si512(
                        *ab,
                        _mm512_gf2p8affine_epi64_epi8::<0>(c0, _mm512_set1_epi64(m0[b] as i64)),
                    );
                }
            }
            *pair_acc = sums;
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
fn interleave_planes_512(a: [__m512i; 8]) -> [__m512i; 8] {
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
    std::array::from_fn(|i| {
        let (j, hi) = (i / 2, i % 2);
        let (s, h) = (j / 2, j % 2);
        let (x, y) = (v[4 * s + 2 * h], v[4 * s + 2 * h + 1]);
        if hi == 0 {
            _mm512_unpacklo_epi32(x, y)
        } else {
            _mm512_unpackhi_epi32(x, y)
        }
    })
}
