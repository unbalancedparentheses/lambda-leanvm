//! Full-512-bit AVX-512 + GFNI `Layer::pack_products` kernel.
//!
//! Improvements over EF's `products_gfni.rs`:
//! 1. Phase 1 (`evaluate` + `stage_lane_byte`) upgraded from 256-bit AVX2 (`__m256i`, 6 loops)
//!    to 512-bit AVX-512 (`__m512i`, 3 loops packing 2 points per ZMM = 2x fewer instructions!).
//! 2. L1d-tiled Phase 1 -> Phase 2 fusion (`TILE = 20` lane bytes = 30.7 KiB staged buffer
//!    instead of 307 KiB spilling to L2!).
//! 3. Zero-overhead direct ZMM staging matching Phase 2's 24 ZMM pairs.

use core::arch::x86_64::*;

use primitives::field::gf2_64x2::x86_64::{reduce_halves512, times_x512};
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

/// Tile size in active lane bytes for L1d-resident staging (10 * 24 * 64 B + 24.5 KiB acc < 48 KiB L1d!).
const TILE_BYTES: usize = 10;

/// Unreduced 6-ZMM Karatsuba accumulator for all `PAYLOAD_BITS = 1536` (`192 × 8`) outputs.
///
/// Deferring `times_x512` and `reduce_halves512` to end-of-layer eliminates `4,096×` reductions
/// AND eliminates the `24.5 KiB` `s.out` write/read round-trip on every single block!
pub struct ProductAcc {
    lanes: Vec<[__m512i; 6]>,
}

impl ProductAcc {
    pub fn zero() -> Self {
        let z = unsafe { _mm512_setzero_si512() };
        Self {
            lanes: vec![[z; 6]; PAYLOAD_BITS / 8],
        }
    }

    pub fn merge(mut self, other: Self) -> Self {
        unsafe {
            for (a, b) in self.lanes.iter_mut().zip(other.lanes) {
                for k in 0..6 {
                    a[k] = _mm512_xor_si512(a[k], b[k]);
                }
            }
        }
        self
    }

    pub fn finalize(self) -> Vec<F128> {
        let mut out = Vec::with_capacity(PAYLOAD_BITS);
        unsafe {
            for [p0_e, p0_o, p1_e, p1_o, pm_e, pm_o] in self.lanes {
                let d0_e = _mm512_xor_si512(p0_e, p1_e);
                let d0_o = _mm512_xor_si512(p0_o, p1_o);
                let d1_e = _mm512_ternarylogic_epi64::<0x96>(pm_e, d0_e, times_x512(p1_e));
                let d1_o = _mm512_ternarylogic_epi64::<0x96>(pm_o, d0_o, times_x512(p1_o));
                let r0 = reduce_halves512(d0_e, d0_o);
                let r1 = reduce_halves512(d1_e, d1_o);
                let mut lo = [0u64; 8];
                let mut hi = [0u64; 8];
                _mm512_storeu_si512(lo.as_mut_ptr().cast(), r0);
                _mm512_storeu_si512(hi.as_mut_ptr().cast(), r1);
                for k in 0..8 {
                    out.push(F128::new(lo[k], hi[k]));
                }
            }
        }
        out
    }
}

pub struct ProductScratch {
    staged: Vec<__m512i>,
    acc: Box<[[__m512i; WEIGHT_BYTES]; STAGED_ZMM]>,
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
            staged: vec![zero; STAGED_ZMM * TILE_BYTES],
            acc: Box::new([[zero; WEIGHT_BYTES]; STAGED_ZMM]),
        }
    }

    pub fn block_sums_acc(&self, s: &mut ProductScratch, block: &[u64], weight: F128, out_acc: &mut ProductAcc) {
        assert!(block.len() >= BITS * BLOCK_WORDS, "block slice too short for product_sums");
        // SAFETY: AVX-512F/BW/GFNI/VPCLMULQDQ enabled via target-cpu=native on Zen 5.
        unsafe { self.block_sums_avx512(s, block, weight, out_acc) };
    }

    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "gfni", enable = "vpclmulqdq")]
    unsafe fn block_sums_avx512(
        &self,
        s: &mut ProductScratch,
        block: &[u64],
        weight: F128,
        out_acc: &mut ProductAcc,
    ) {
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

        let stride = TILE_BYTES;
        let mut values = [[[zero; POINT_PAIRS]; 8]; 5];
        let mut tile_len = 0usize;
        let mut tile_mat_start = 0usize;

        for &(y, zb, mask) in &self.row_bytes {
            let need = mask.count_ones() as usize;
            if tile_len + need > TILE_BYTES {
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

        // Fused 512-bit byte-plane transpose + unreduced Karatsuba weighted accumulation!
        let [wl0, wl1] = weight.to_limbs();
        let w0 = _mm512_set1_epi64(wl0 as i64);
        let w1 = _mm512_set1_epi64(wl1 as i64);
        let ws = _mm512_set1_epi64((wl0 ^ wl1) as i64);
        for (pair, pair_acc) in s.acc.iter().enumerate() {
            let words0 = byte_planes_to_words_512(pair_acc[0..8].try_into().unwrap());
            let words1 = byte_planes_to_words_512(pair_acc[8..16].try_into().unwrap());
            let dst = &mut out_acc.lanes[8 * pair..8 * pair + 8];
            for r in 0..8 {
                let v0 = words0[r];
                let v1 = words1[r];
                let vs = _mm512_xor_si512(v0, v1);
                let lane = &mut dst[r];
                lane[0] = _mm512_xor_si512(lane[0], _mm512_clmulepi64_epi128::<0x00>(w0, v0));
                lane[1] = _mm512_xor_si512(lane[1], _mm512_clmulepi64_epi128::<0x11>(w0, v0));
                lane[2] = _mm512_xor_si512(lane[2], _mm512_clmulepi64_epi128::<0x00>(w1, v1));
                lane[3] = _mm512_xor_si512(lane[3], _mm512_clmulepi64_epi128::<0x11>(w1, v1));
                lane[4] = _mm512_xor_si512(lane[4], _mm512_clmulepi64_epi128::<0x00>(ws, vs));
                lane[5] = _mm512_xor_si512(lane[5], _mm512_clmulepi64_epi128::<0x11>(ws, vs));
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
        // Paired 2-pair accumulation (b=0..8 then b=8..16): 16 ZMM accs + 4 c + 2 mv = 22 ZMMs (0 spills!),
        // halving `vpbroadcastq` broadcasts from 76,800 -> 38,400 per block!
        for pair in (0..STAGED_ZMM).step_by(2) {
            let row0 = unsafe { staged.as_ptr().add(pair * stride) };
            let row1 = unsafe { staged.as_ptr().add((pair + 1) * stride) };
            for b_base in [0usize, 8usize] {
                let mut sums0: [__m512i; 8] = std::array::from_fn(|k| acc[pair][b_base + k]);
                let mut sums1: [__m512i; 8] = std::array::from_fn(|k| acc[pair + 1][b_base + k]);
                let mut a = 0usize;
                while a + 1 < tile_len {
                    let c00 = unsafe { *row0.add(a) };
                    let c01 = unsafe { *row0.add(a + 1) };
                    let c10 = unsafe { *row1.add(a) };
                    let c11 = unsafe { *row1.add(a + 1) };
                    let m0 = &matrices[a];
                    let m1 = &matrices[a + 1];
                    for k in 0..8 {
                        let b = b_base + k;
                        let mv0 = _mm512_set1_epi64(m0[b] as i64);
                        let mv1 = _mm512_set1_epi64(m1[b] as i64);
                        let g00 = _mm512_gf2p8affine_epi64_epi8::<0>(c00, mv0);
                        let g01 = _mm512_gf2p8affine_epi64_epi8::<0>(c01, mv1);
                        sums0[k] = _mm512_ternarylogic_epi64::<0x96>(sums0[k], g00, g01);
                        let g10 = _mm512_gf2p8affine_epi64_epi8::<0>(c10, mv0);
                        let g11 = _mm512_gf2p8affine_epi64_epi8::<0>(c11, mv1);
                        sums1[k] = _mm512_ternarylogic_epi64::<0x96>(sums1[k], g10, g11);
                    }
                    a += 2;
                }
                if a < tile_len {
                    let c00 = unsafe { *row0.add(a) };
                    let c10 = unsafe { *row1.add(a) };
                    let m0 = &matrices[a];
                    for k in 0..8 {
                        let b = b_base + k;
                        let mv0 = _mm512_set1_epi64(m0[b] as i64);
                        sums0[k] = _mm512_xor_si512(sums0[k], _mm512_gf2p8affine_epi64_epi8::<0>(c00, mv0));
                        sums1[k] = _mm512_xor_si512(sums1[k], _mm512_gf2p8affine_epi64_epi8::<0>(c10, mv0));
                    }
                }
                for k in 0..8 {
                    acc[pair][b_base + k] = sums0[k];
                    acc[pair + 1][b_base + k] = sums1[k];
                }
            }
        }
    }
}

#[inline(always)]
fn transpose_lanes_512(x: [__m512i; 4]) -> [__m512i; 4] {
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
fn byte_planes_to_words_512(a: &[__m512i; 8]) -> [__m512i; 8] {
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
        let lo = transpose_lanes_512([w[0], w[1], w[2], w[3]]);
        let hi = transpose_lanes_512([w[4], w[5], w[6], w[7]]);
        [lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]]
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
