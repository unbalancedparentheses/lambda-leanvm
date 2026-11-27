//! Turbo L1d-resident branchless AVX-512 + GFNI `Layer::skip_sums` kernel.
//!
//! Improvements over EF's `skip_gfni.rs`:
//! 1. Fully macro-unrolled branchless `extend8` (ZERO runtime branches or match jump tables!)
//!    with `vpternlogq(0x96)` 3-way accumulation and cached `w4 = q0^q1`, `w5 = q2^q3`.
//! 2. Compact single-half L1d accumulators (`3 × 65 × 64 B = 12.48 KiB` for 24-pt or `20.8 KiB`
//!    for 22-pt, well inside Zen 5's 48 KiB L1d; 102.4 KiB witness block stays in 1 MiB L2).
//! 3. Clean `#[inline(always)]` helpers enabled globally by `-C target-cpu=native`.

use core::arch::x86_64::*;

use primitives::hash::positions::row_positions;
use verifier::keccak::{BITS, EMBED_BITS};

use keccak_gkr::kernels::{GROUP, SLOTS, slot};
use keccak_gkr::rmfe::RMFE;

const BLOCK_WORDS: usize = 8;
const LANES: usize = 8;
/// Tight 22-point CRT (`deg(w * e1 * e2) <= 127 + 22 + 22 = 171 < 176 = 22 * 8`).
const ACTIVE_POINTS: usize = 22;
const POINTS: usize = 24;
const RESIDUES: usize = POINTS / LANES; // 3
const HALF_SLOTS: usize = 65;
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

pub struct SkipBlockTurbo {
    /// Compact single-half L1d accumulators: `3 × 65 × 64 B = 12.48 KiB` (26% of 48 KiB L1d!).
    acc: [[__m512i; HALF_SLOTS]; RESIDUES],
    sums: [[u64; WORDS]; SLOTS],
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
                sums: [[0u64; WORDS]; SLOTS],
                values: [[zero; GROUP]; FACTORS],
                weights: residues,
            })
        }
    }

    pub fn run(&mut self, block: &[u64]) {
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
                self.reconstruct_half(half);
            }
        }
    }

    #[inline(always)]
    unsafe fn reconstruct_half(&mut self, half: usize) {
        unsafe {
            let zero = _mm512_setzero_si512();
            let cols_v = _mm512_set1_epi64(COLUMNS as i64);
            for g in 0..9 {
                let base = 8 * g;
                let count = (HALF_SLOTS - base).min(8);
                let mut points = [[0u64; LANES]; RESIDUES];
                for (pts, acc) in points.iter_mut().zip(&self.acc) {
                    let mut residues = zero;
                    for i in 0..count {
                        let at = _mm512_set1_epi64((0xffu64 << (8 * i)) as i64);
                        let tr = _mm512_gf2p8affine_epi64_epi8::<0>(cols_v, acc[base + i]);
                        residues = _mm512_xor_si512(residues, _mm512_gf2p8affine_epi64_epi8::<0>(at, tr));
                    }
                    _mm512_storeu_si512(pts.as_mut_ptr().cast(), residues);
                }
                let mut bytes = [zero; RESIDUES];
                for (&point, maps) in points.as_flattened()[..ACTIVE_POINTS].iter().zip(&CRT) {
                    let pv = _mm512_set1_epi64(point as i64);
                    for (b, m) in bytes.iter_mut().zip(maps) {
                        let mv = _mm512_loadu_si512(m.as_ptr().cast());
                        *b = _mm512_xor_si512(*b, _mm512_gf2p8affine_epi64_epi8::<0>(pv, mv));
                    }
                }
                let mut bwords = [[0u64; LANES]; RESIDUES];
                for (dst, &v) in bwords.iter_mut().zip(&bytes) {
                    _mm512_storeu_si512(dst.as_mut_ptr().cast(), v);
                }
                let flat = bwords.as_flattened();
                let words = transpose_bytes_256(std::array::from_fn(|z| {
                    [flat[z], flat[8 + z], flat[16 + z], 0]
                }));
                for i in 0..count {
                    self.sums[slot(half, base + i)] = std::array::from_fn(|k| words[8 * k + i]);
                }
            }
        }
    }

    #[inline(always)]
    pub fn get(&self, i: usize) -> [u64; WORDS] {
        self.sums[i]
    }
}
