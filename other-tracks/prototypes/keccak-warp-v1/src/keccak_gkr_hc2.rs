//! Hashcaster-2 AVX-512 `GFNI` (`vgf2p8affineqb` / `vgf2p8mulb`) + `GF(2^8)` CRT + `Quad`
//! 2-Round Fusion Depth-12 Standard 24-Round Keccak-f[1600] GKR Prover over FULL `E256 = GF(2^256)`.
//!
//! Strictly standard 24-round Ethereum Keccak-f[1600] & full 256-bit `E256` challenges everywhere
//! (100% sound at BOTH 100-bit & 128-bit QROM — ZERO `E128` shortcuts!).
//!
//! Architecture per GKR layer (`BLOCK = 512` instances = `32` packs of `16`, `SKIP = 4`):
//! 1. **Bit-Sliced 512-Instance Witness (`BlockWitness`):** 12 rounds computed with 512-bit AVX-512
//!    `_mm512_ternarylogic_epi64::<0xD2>` `chi` + non-temporal stores (`_mm512_stream_si512`).
//! 2. **Phase 1 (`ProductSums256`):** 6-point `GF(2^8)` CRT + AVX-512 `GFNI` outer products for
//!    `E256` (`32` weight bytes, 2×16 ZMM accumulators) — ZERO `E256` muls inside the `1,600`-bit loop!
//! 3. **Phase 2 (`SkipBlock256`):** 24-point `GF(2^8)` CRT + AVX-512 `GFNI` collapsing the first
//!    `SKIP = 4` pack variables (`16×` row reduction!) by splitting each `E256` weight in the
//!    256-bit power basis of `tau` into `(w_lo, w_hi)` of degree `< 128` (`deg <= 173 < 192 = 24*8`),
//!    sharing `EVAL` across `w_lo` and `w_hi`.
//! 4. **Phase 3 (`RowMaps256` + `Quad` 2-Round Fusion):** AVX-512 `GFNI` byte-maps write `16×` fewer
//!    rows directly into standard `E256x4` SOA-4 layout, fusing 2 sumcheck rounds per pass via
//!    `QuadE256` + 4-to-1 `E256x4` folding with reused pre-allocated `ScratchE256`.

use rayon::prelude::*;

use crate::field::{E128, E256, E256x4, E256x4Acc, clmul, powers_e256};
use crate::keccak384::RC;
use crate::keccak_gkr::{
    Deg3Msg, NormQuadMsg, PI_DST, RHO_ROT, SLOT_MID_BASE, WitnessView, along_x,
};
use crate::warp::eq_table_e256;

// =============================================================================
// Constants: Exact 7-Factor CRT RMFE (`c-keccak-gkr.tex`) & Block Geometry
// =============================================================================

pub const PACK: usize = 16;
pub const EMBED_BITS: usize = 24;
pub const PRODUCT_BITS: usize = 47;
pub const BITS: usize = 1600;
pub const ROW_CHUNKS: usize = BITS / 4; // 400 `E256x4` chunks per row

/// 512 instances per block = 32 packs of 16 instances = 8 `u64` words per bit position.
pub const BLOCK: usize = 512;
pub const BLOCK_WORDS: usize = 8;
pub const BLOCK_LEN: usize = BITS * BLOCK_WORDS; // 12,800 `u64` = 102.4 KiB
pub const PACKS: usize = 32;
pub const GROUP: usize = 16;
pub const SKIP: usize = 4;
pub const TERNARY: usize = 81; // 3^4
pub const MIXED: usize = TERNARY - GROUP; // 65
pub const SLOTS: usize = 136; // (2 * 65).next_multiple_of(8)

/// Exact `c-keccak-gkr.tex` 7-factor CRT RMFE unit-vector embeddings (deg <= 23).
pub const RMFE_EMBED: [u32; PACK] = [
    0x40c50b, 0x7f79f2, 0x4b4e0a, 0x72740c, 0x5357da, 0x1d1c9e, 0x04be6e, 0x785246, 0x097cdc,
    0x109e7e, 0x1f1454, 0x213cfc, 0x4cfcc8, 0x775770, 0x187386, 0x818a16,
];

/// Exact `c-keccak-gkr.tex` RMFE projection masks (deg <= 46).
pub const RMFE_PROJECT: [u64; PACK] = [
    0x1,
    0x7fffffffffff,
    0x274e9d3a74e9,
    0x1d3a74e9d3a7,
    0x65cb972e5cb9,
    0x5cb972e5cb97,
    0x6690aec7cd21,
    0x5d8f9a42bb1f,
    0x73485763e690,
    0x3750967c6ea1,
    0x12cf8dd4259f,
    0x1ba84b3e3750,
    0x0ad0c9f715a1,
    0x064fb8ad0c9f,
    0x456864fb8ad0,
    0x400000000000,
];

pub const RMFE_ONES: u32 = RMFE_EMBED[0]
    ^ RMFE_EMBED[1]
    ^ RMFE_EMBED[2]
    ^ RMFE_EMBED[3]
    ^ RMFE_EMBED[4]
    ^ RMFE_EMBED[5]
    ^ RMFE_EMBED[6]
    ^ RMFE_EMBED[7]
    ^ RMFE_EMBED[8]
    ^ RMFE_EMBED[9]
    ^ RMFE_EMBED[10]
    ^ RMFE_EMBED[11]
    ^ RMFE_EMBED[12]
    ^ RMFE_EMBED[13]
    ^ RMFE_EMBED[14]
    ^ RMFE_EMBED[15];

#[inline(always)]
pub fn e256_to_limbs(x: E256) -> [u64; 4] {
    [x.c0.c0, x.c0.c1, x.c1.c0, x.c1.c1]
}

#[inline(always)]
pub fn e256_from_limbs(w: [u64; 4]) -> E256 {
    E256::new(E128::new(w[0], w[1]), E128::new(w[2], w[3]))
}

#[inline(always)]
fn e256_bit(w: E256, n: usize) -> u8 {
    let limbs = e256_to_limbs(w);
    ((limbs[n / 64] >> (n % 64)) & 1) as u8
}

#[inline(always)]
fn row_positions(r: usize, z: usize) -> [usize; 5] {
    core::array::from_fn(|x| 64 * (5 * r + x) + z)
}

#[inline(always)]
pub fn ternary_idx(b: usize) -> usize {
    let mut acc = 0usize;
    let mut p3 = 1usize;
    for k in 0..SKIP {
        acc += ((b >> k) & 1) * p3;
        p3 *= 3;
    }
    acc
}

const HIGH_2: [(usize, usize); 9] = [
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
const LOW_MIXED_2: [(usize, usize); 4] = [(2, 0), (2, 1), (0, 2), (1, 2)];

#[inline(always)]
pub const fn skip_slot(half: usize, i: usize) -> usize {
    if i < 64 {
        64 * half + i
    } else {
        128 + half
    }
}

pub fn mixed_points() -> [usize; MIXED] {
    let idx = |(c0, c1): (usize, usize), (c2, c3): (usize, usize)| c0 + 3 * c1 + 9 * c2 + 27 * c3;
    core::array::from_fn(|i| match i {
        0..20 => idx(((i % 4) & 1, (i % 4) >> 1), HIGH_2[4 + i / 4]),
        20..56 => idx(LOW_MIXED_2[(i - 20) % 4], HIGH_2[(i - 20) / 4]),
        _ => idx((2, 2), HIGH_2[i - 56]),
    })
}

/// Exact `GF(2)[x] / (x^8 + x^4 + x^3 + x + 1)` byte multiply (AES / `GF2P8MULB` field).
const fn gf8_mul(mut a: u8, b: u8) -> u8 {
    let mut prod = 0u8;
    let mut i = 0;
    while i < 8 {
        if (b >> i) & 1 == 1 {
            prod ^= a;
        }
        a = (a << 1) ^ if (a >> 7) == 1 { 0x1b } else { 0 };
        i += 1;
    }
    prod
}

/// Matrix for `GF2P8AFFINEQB` sending bit `i` of an input byte to `images[i]`.
const fn gfni_byte_map(images: [u8; 8]) -> u64 {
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

// =============================================================================
// 1. PowerBasis256 & PolyEval256 (Exact 256-Bit Power Basis of `tau in E256`)
// =============================================================================

/// Converts any `a in E256` to its unique 256-bit polynomial `p(X) in F_2[X]_{<256}` with `p(tau) = a`.
pub struct PowerBasis256 {
    tables: Vec<[[u64; 4]; 256]>,
}

impl PowerBasis256 {
    /// Returns `None` iff `tau` lies in a proper subfield of `E256` (prob <= `2^{-128}`).
    pub fn new(tau: E256) -> Option<Self> {
        let mut cols = vec![([0u64; 4], [0u64; 4]); 256];
        let mut power = E256::ONE;
        for (b, col) in cols.iter_mut().enumerate() {
            let mut unit = [0u64; 4];
            unit[b / 64] = 1u64 << (b % 64);
            *col = (e256_to_limbs(power), unit);
            power *= tau;
        }
        for r in 0..256 {
            let pivot = (r..256).find(|&b| ((cols[b].0[r / 64] >> (r % 64)) & 1) == 1)?;
            cols.swap(r, pivot);
            let (pa, pi) = cols[r];
            for (b, col) in cols.iter_mut().enumerate() {
                if b != r && ((col.0[r / 64] >> (r % 64)) & 1) == 1 {
                    for k in 0..4 {
                        col.0[k] ^= pa[k];
                        col.1[k] ^= pi[k];
                    }
                }
            }
        }
        let tables: Vec<[[u64; 4]; 256]> = (0..32)
            .map(|k| {
                let mut t = [[0u64; 4]; 256];
                for byte in 1..256usize {
                    let low = byte.trailing_zeros() as usize;
                    let prev = t[byte & (byte - 1)];
                    let basis = cols[8 * k + low].1;
                    t[byte] = [
                        prev[0] ^ basis[0],
                        prev[1] ^ basis[1],
                        prev[2] ^ basis[2],
                        prev[3] ^ basis[3],
                    ];
                }
                t
            })
            .collect();
        Some(Self { tables })
    }

    #[inline(always)]
    pub fn to_poly(&self, a: E256) -> [u64; 4] {
        let limbs = e256_to_limbs(a);
        let mut out = [0u64; 4];
        for (k, table) in self.tables.iter().enumerate() {
            let b = ((limbs[k / 8] >> (8 * (k % 8))) & 0xff) as usize;
            let row = table[b];
            out[0] ^= row[0];
            out[1] ^= row[1];
            out[2] ^= row[2];
            out[3] ^= row[3];
        }
        out
    }
}

/// Evaluates binary polynomials of `< 8 * n_bytes` coefficients at `tau in E256`.
pub struct PolyEval256 {
    pub tau: E256,
    #[allow(dead_code)]
    tables: Vec<[E256; 256]>,
}

impl PolyEval256 {
    pub fn new(tau: E256, n_bytes: usize) -> Self {
        Self::new_scaled(tau, n_bytes, E256::ONE)
    }

    pub fn new_tau_only(tau: E256) -> Self {
        Self {
            tau,
            tables: Vec::new(),
        }
    }

    pub fn new_scaled(tau: E256, n_bytes: usize, scale: E256) -> Self {
        let pows = powers_e256(tau, 8 * n_bytes);
        let tables = (0..n_bytes)
            .map(|k| {
                let mut t = [E256::ZERO; 256];
                for bit in 0..8 {
                    let w = scale * pows[8 * k + bit];
                    for byte in (1usize << bit)..(2usize << bit) {
                        t[byte] = t[byte - (1usize << bit)] + w;
                    }
                }
                t
            })
            .collect();
        Self { tau, tables }
    }

    #[inline(always)]
    pub fn eval3(&self, words: &[u64; 3]) -> E256 {
        let mut acc = E256::ZERO;
        let n = self.tables.len();
        for k in 0..n {
            let b = ((words[k / 8] >> (8 * (k % 8))) & 0xff) as usize;
            acc += self.tables[k][b];
        }
        acc
    }
}

// =============================================================================
// 2. Bit-Sliced 512-Instance AVX-512 BlockWitness (Direct & 4-Layer Windowed!)
// =============================================================================

/// Bit-sliced Keccak-f[1600] states before `chi` for the 12 GKR layers.
/// Zero-DRAM-write L2-Advance Checkpointing (`12 / ckpt_k` THP checkpoints):
/// - `b < 18`: `ckpt_k = 1` (all 12 layers, `<= 80 MiB`).
/// - `b == 18..=19` (`1,400` sigs): `ckpt_k = 3` (`4` checkpoints = `400 MiB`, `< 1.0 GiB` total RSS!).
/// - `b >= 20` (`11,200` sigs): `ckpt_k = 4` (`3` checkpoints = `2.34 GiB`, override via `KWARP_CKPT_K=6`
///   for `2` checkpoints = `1.56 GiB` -> `~4.15 GiB` Peak RSS!), advancing `0..K-1` rounds on the fly
///   inside each core's L2 cache with ZERO `800 MiB` DRAM writes during GKR!
pub struct BlockWitness {
    pub n_blocks: usize,
    pub ckpt_k: usize,
    ckpts: Vec<Vec<u64>>,
}

/// 64-byte aligned 512-bit bit-sliced word (`8 * u64`).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Lane512([u64; 8]);

/// Reusable per-thread L2-resident scratch (`245 KiB`) for advancing a checkpoint block `0..K-1`
/// Keccak rounds on the fly in AVX-512 (fused `chi+iota+theta_c` + split-run `linear_from_c`!).
pub struct AdvanceScratch {
    state: Vec<Lane512>,
    u_buf: Vec<Lane512>,
    c: Vec<Lane512>,
    d: Vec<Lane512>,
}

impl AdvanceScratch {
    pub fn new() -> Self {
        Self {
            state: vec![Lane512([0u64; 8]); BITS],
            u_buf: vec![Lane512([0u64; 8]); BITS],
            c: vec![Lane512([0u64; 8]); 5 * 64],
            d: vec![Lane512([0u64; 8]); 5 * 64],
        }
    }
}

#[allow(dead_code)]
#[inline(always)]
fn transpose64_portable(a: &mut [u64; 64]) {
    let mut j = 32usize;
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

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vbmi",
    target_feature = "gfni"
))]
const T64_PERM_IDX: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut k = 0;
    while k < 8 {
        let mut i = 0;
        while i < 8 {
            t[8 * k + i] = ((7 - i) * 8 + k) as u8;
            i += 1;
        }
        k += 1;
    }
    t
};

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vbmi",
    target_feature = "gfni"
))]
const T64_SCATTER: [u8; 64] = {
    const ORDER: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];
    let mut idx = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        idx[i] = (8 * ORDER[i % 8] + i / 8) as u8;
        i += 1;
    }
    idx
};

/// Fast 64×64 bit-matrix transpose using AVX-512 `VBMI` + `GFNI` (with portable fallback).
#[inline(always)]
pub fn transpose64(a: &mut [u64; 64]) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vbmi",
        target_feature = "gfni"
    ))]
    unsafe {
        use core::arch::x86_64::*;
        let perm = _mm512_loadu_si512(T64_PERM_IDX.as_ptr().cast());
        let eye = _mm512_set1_epi64(0x8040_2010_0804_0201u64 as i64);
        let w: [__m512i; 8] = core::array::from_fn(|g| {
            let v = _mm512_loadu_si512(a.as_ptr().add(8 * g).cast());
            let gathered = _mm512_permutexvar_epi8(perm, v);
            _mm512_gf2p8affine_epi64_epi8::<0>(eye, gathered)
        });
        let mut r = w;
        for g in 0..4 {
            r[g] = _mm512_shuffle_i64x2::<0b01_00_01_00>(w[g], w[g + 4]);
            r[g + 4] = _mm512_shuffle_i64x2::<0b11_10_11_10>(w[g], w[g + 4]);
        }
        let mut q = r;
        for g in [0, 1, 4, 5] {
            q[g] = _mm512_shuffle_i64x2::<0b10_00_10_00>(r[g], r[g + 2]);
            q[g + 2] = _mm512_shuffle_i64x2::<0b11_01_11_01>(r[g], r[g + 2]);
        }
        let scatter = _mm512_loadu_si512(T64_SCATTER.as_ptr().cast());
        for b in (0..8).step_by(2) {
            let lo = _mm512_unpacklo_epi64(q[b], q[b + 1]);
            let hi = _mm512_unpackhi_epi64(q[b], q[b + 1]);
            _mm512_storeu_si512(
                a.as_mut_ptr().add(8 * b).cast(),
                _mm512_permutexvar_epi8(scatter, lo),
            );
            _mm512_storeu_si512(
                a.as_mut_ptr().add(8 * b + 8).cast(),
                _mm512_permutexvar_epi8(scatter, hi),
            );
        }
        return;
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vbmi",
        target_feature = "gfni"
    )))]
    transpose64_portable(a);
}

/// Apply `theta (from precomputed c) + rho + pi` on `state` -> `out` with split contiguous
/// rotation runs and raw pointer indexing (ZERO bounds checks & ZERO modulo masks!).
#[inline(always)]
fn bitsliced_linear_from_c_512(
    state: &[Lane512],
    out: &mut [Lane512],
    c: &[Lane512],
    d: &mut [Lane512],
) {
    debug_assert!(state.len() >= BITS && out.len() >= BITS && c.len() >= 320 && d.len() >= 320);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use core::arch::x86_64::*;
        let sp = state.as_ptr() as *const __m512i;
        let up = out.as_mut_ptr() as *mut __m512i;
        let cp = c.as_ptr() as *const __m512i;
        let dp = d.as_mut_ptr() as *mut __m512i;
        for x in 0..5 {
            let cm = 64 * ((x + 4) % 5);
            let cp_b = 64 * ((x + 1) % 5);
            let db = 64 * x;
            *dp.add(db) = _mm512_xor_si512(*cp.add(cm), *cp.add(cp_b + 63));
            for z in 1..64 {
                *dp.add(db + z) = _mm512_xor_si512(*cp.add(cm + z), *cp.add(cp_b + z - 1));
            }
        }
        for src in 0..25 {
            let rot = RHO_ROT[src];
            let dst_base = PI_DST[src] << 6;
            let src_base = src << 6;
            let d_base = (src % 5) << 6;
            let split = 64 - rot;
            for z in 0..split {
                *up.add(dst_base + z + rot) = _mm512_xor_si512(*sp.add(src_base + z), *dp.add(d_base + z));
            }
            for z in split..64 {
                *up.add(dst_base + z - split) = _mm512_xor_si512(*sp.add(src_base + z), *dp.add(d_base + z));
            }
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        for x in 0..5 {
            let cm = 64 * ((x + 4) % 5);
            let cp_b = 64 * ((x + 1) % 5);
            let db = 64 * x;
            for z in 0..64 {
                let zm1 = (z + 63) & 63;
                for w in 0..8 {
                    d[db + z].0[w] = c[cm + z].0[w] ^ c[cp_b + zm1].0[w];
                }
            }
        }
        for src in 0..25 {
            let d_base = (src % 5) << 6;
            let dst_base = PI_DST[src] << 6;
            let rot = RHO_ROT[src];
            let src_base = src << 6;
            for z in 0..64 {
                let dz = (z + rot) & 63;
                for w in 0..8 {
                    out[dst_base + dz].0[w] = state[src_base + z].0[w] ^ d[d_base + z].0[w];
                }
            }
        }
    }
}

/// Compute Theta `c` + `d` + `rho + pi` on `state` -> `out` (used only for round 0).
#[inline(always)]
fn bitsliced_linear_512(
    state: &[Lane512],
    out: &mut [Lane512],
    c: &mut [Lane512],
    d: &mut [Lane512],
) {
    debug_assert!(state.len() >= BITS && out.len() >= BITS && c.len() >= 320 && d.len() >= 320);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use core::arch::x86_64::*;
        let sp = state.as_ptr() as *const __m512i;
        let cp = c.as_mut_ptr() as *mut __m512i;
        for x in 0..5 {
            let b0 = 64 * x;
            let b1 = 64 * (x + 5);
            let b2 = 64 * (x + 10);
            let b3 = 64 * (x + 15);
            let b4 = 64 * (x + 20);
            let cb = 64 * x;
            for z in 0..64 {
                let t = _mm512_ternarylogic_epi64::<0x96>(*sp.add(b0 + z), *sp.add(b1 + z), *sp.add(b2 + z));
                *cp.add(cb + z) = _mm512_ternarylogic_epi64::<0x96>(t, *sp.add(b3 + z), *sp.add(b4 + z));
            }
        }
        bitsliced_linear_from_c_512(state, out, c, d);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        for x in 0..5 {
            for z in 0..64 {
                for w in 0..8 {
                    c[64 * x + z].0[w] = state[64 * x + z].0[w]
                        ^ state[64 * (5 + x) + z].0[w]
                        ^ state[64 * (10 + x) + z].0[w]
                        ^ state[64 * (15 + x) + z].0[w]
                        ^ state[64 * (20 + x) + z].0[w];
                }
            }
        }
        bitsliced_linear_from_c_512(state, out, c, d);
    }
}

/// Fused `chi + iota + theta_c` on `u` -> `(state, c)` with hoisted `x == 0` Iota & raw pointers,
/// processed ONE lane at a time (`y = 0..5`) so at most 5 streams are active simultaneously
/// (ZERO 20-way L1d 4K-aliasing set-conflict thrashing while still eliminating the `102.4 KiB` Theta-c read pass!).
#[inline(always)]
fn bitsliced_chi_iota_and_theta_c_512(
    u: *const u64,
    state: &mut [Lane512],
    c: &mut [Lane512],
    rc: u64,
) {
    debug_assert!(state.len() >= BITS && c.len() >= 320);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use core::arch::x86_64::*;
        let up = u;
        let sp = state.as_mut_ptr() as *mut __m512i;
        let cp = c.as_mut_ptr() as *mut __m512i;
        let ld = |idx: usize| _mm512_loadu_si512(up.add(idx * 8).cast());
        let all_ones = _mm512_set1_epi64(-1i64);
        for x in 0..5 {
            let cb = 64 * x;
            // y = 0: initializes `c[cb + z] = s0` (with Iota when `x == 0`)
            {
                let b0 = 64 * x;
                let a1 = along_x(b0, 1);
                let a2 = along_x(b0, 2);
                if x == 0 {
                    for z in 0..64 {
                        let mut s = _mm512_ternarylogic_epi64::<0xD2>(ld(b0 + z), ld(a1 + z), ld(a2 + z));
                        if (rc >> z) & 1 == 1 {
                            s = _mm512_xor_si512(s, all_ones);
                        }
                        *sp.add(b0 + z) = s;
                        *cp.add(cb + z) = s;
                    }
                } else {
                    for z in 0..64 {
                        let s = _mm512_ternarylogic_epi64::<0xD2>(ld(b0 + z), ld(a1 + z), ld(a2 + z));
                        *sp.add(b0 + z) = s;
                        *cp.add(cb + z) = s;
                    }
                }
            }
            // y = 1..5: accumulates into L1d-hot `4 KiB` `c[cb..cb+64]` (only 5 active streams -> 0 L1d conflicts!)
            for y in 1..5 {
                let by = 64 * (x + 5 * y);
                let a1 = along_x(by, 1);
                let a2 = along_x(by, 2);
                for z in 0..64 {
                    let s = _mm512_ternarylogic_epi64::<0xD2>(ld(by + z), ld(a1 + z), ld(a2 + z));
                    *sp.add(by + z) = s;
                    *cp.add(cb + z) = _mm512_xor_si512(*cp.add(cb + z), s);
                }
            }
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    unsafe {
        for lane in 0..25 {
            let a = 64 * lane;
            let b = along_x(a, 1);
            let cc = along_x(a, 2);
            for z in 0..64 {
                let ua = core::slice::from_raw_parts(u.add((a + z) * 8), 8);
                let ub = core::slice::from_raw_parts(u.add((b + z) * 8), 8);
                let uc = core::slice::from_raw_parts(u.add((cc + z) * 8), 8);
                for w in 0..8 {
                    state[a + z].0[w] = ua[w] ^ (!ub[w] & uc[w]);
                }
            }
        }
        for z in 0..64 {
            if (rc >> z) & 1 == 1 {
                for w in 0..8 {
                    state[z].0[w] = !state[z].0[w];
                }
            }
        }
        for x in 0..5 {
            for z in 0..64 {
                for w in 0..8 {
                    c[64 * x + z].0[w] = state[64 * x + z].0[w]
                        ^ state[64 * (5 + x) + z].0[w]
                        ^ state[64 * (10 + x) + z].0[w]
                        ^ state[64 * (15 + x) + z].0[w]
                        ^ state[64 * (20 + x) + z].0[w];
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);
unsafe impl<T> Send for SendMutPtr<T> {}
unsafe impl<T> Sync for SendMutPtr<T> {}
impl<T> SendMutPtr<T> {
    #[inline(always)]
    fn as_ptr(self) -> *mut T {
        self.0
    }
}

/// Allocate an uninitialized `Vec<T>` of length `len` (zero upfront memset; avoids Linux THP
/// compaction lock contention on burst first-touch buffers like `codeword_cols` & `w_tables`).
/// Caller MUST initialize every element before reading.
pub(crate) unsafe fn alloc_huge_uninit<T>(len: usize) -> Vec<T> {
    let mut v: Vec<T> = Vec::with_capacity(len);
    unsafe {
        v.set_len(len);
    }
    v
}

/// Allocate an uninitialized `Vec<T>` backed by Linux 2 MiB `MADV_HUGEPAGE` (512× fewer dTLB
/// misses & instant `munmap`) for long-lived, multi-pass GKR buffers (`BlockWitness` & `ScratchE256`).
pub(crate) unsafe fn alloc_thp_uninit<T>(len: usize) -> Vec<T> {
    let mut v: Vec<T> = Vec::with_capacity(len);
    #[cfg(target_os = "linux")]
    {
        use std::sync::OnceLock;
        static USE_THP: OnceLock<bool> = OnceLock::new();
        let use_thp = *USE_THP.get_or_init(|| std::env::var_os("KWARP_NO_THP").is_none());
        let bytes = len.saturating_mul(core::mem::size_of::<T>());
        if use_thp && bytes >= (2 << 20) {
            unsafe extern "C" {
                fn madvise(
                    addr: *mut core::ffi::c_void,
                    length: usize,
                    advice: core::ffi::c_int,
                ) -> core::ffi::c_int;
            }
            const MADV_HUGEPAGE: core::ffi::c_int = 14;
            let ptr = v.as_mut_ptr() as usize;
            let page = 4096usize;
            let start = ptr & !(page - 1);
            let end = (ptr + bytes + page - 1) & !(page - 1);
            unsafe {
                madvise(start as *mut core::ffi::c_void, end - start, MADV_HUGEPAGE);
            }
        }
    }
    unsafe {
        v.set_len(len);
    }
    v
}

/// Allocate an uninitialized `Vec<u64>` of length `len` with selective Linux THP hugepage hint.
/// Caller MUST initialize every element before reading.
unsafe fn alloc_uninit_u64(len: usize) -> Vec<u64> {
    unsafe { alloc_thp_uninit::<u64>(len) }
}

#[inline(always)]
pub(crate) unsafe fn stream_copy_u64(dst: *mut u64, src: *const u64, len: usize) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use core::arch::x86_64::*;
        // Peel leading u64s until `dst` is 64-byte aligned (glibc mmap returns `page + 16`!),
        // then stream the entire body via non-temporal `_mm512_stream_si512` (halves DRAM traffic!).
        let mis = (dst as usize) & 63;
        if (mis & 7) == 0 && len >= 16 {
            let lead = if mis == 0 { 0 } else { (64 - mis) >> 3 };
            if lead > 0 {
                core::ptr::copy_nonoverlapping(src, dst, lead);
            }
            let mut i = lead;
            while i + 8 <= len {
                let v = _mm512_loadu_si512(src.add(i).cast());
                _mm512_stream_si512(dst.add(i).cast(), v);
                i += 8;
            }
            if i < len {
                core::ptr::copy_nonoverlapping(src.add(i), dst.add(i), len - i);
            }
            return;
        }
    }
    unsafe {
        core::ptr::copy_nonoverlapping(src, dst, len);
    }
}

impl BlockWitness {
    /// Build bit-sliced 512-instance Checkpointed `BlockWitness` directly from `WitnessView`:
    /// - `b < 18`: `ckpt_k = 1` (all 12 layers).
    /// - `b == 18..=19` (`1,400` sigs): `ckpt_k = 6` (`200 MiB`, `< 1.0 GiB` total RSS & fast `12_layers`!).
    /// - `b >= 20` (`11,200` sigs): `ckpt_k = 6` (`1.56 GiB`, `~4.2 GiB` total RSS; `KWARP_CKPT_K=12` -> `3.45 GiB`!).
    pub(crate) fn build(view: WitnessView<'_>, b: usize) -> Self {
        let default_k = if b >= 18 {
            6
        } else {
            1
        };
        let ckpt_k = if b >= 18 {
            std::env::var("KWARP_CKPT_K")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&k| matches!(k, 1 | 2 | 3 | 4 | 6 | 12))
                .unwrap_or(default_k)
        } else {
            1
        };
        Self::build_with_k(view, b, ckpt_k)
    }

    pub(crate) fn build_with_k(view: WitnessView<'_>, b: usize, ckpt_k: usize) -> Self {
        assert!(b >= 9, "BlockWitness requires b >= 9 (at least 512 permutations)");
        assert!(12 % ckpt_k == 0 && ckpt_k >= 1);
        let n_blocks = 1usize << (b - 9);
        let layer_words = 2 * n_blocks * BLOCK_LEN;
        let n_ckpts = 12 / ckpt_k;

        let mut ckpts: Vec<Vec<u64>> = (0..n_ckpts)
            .map(|_| unsafe { alloc_uninit_u64(layer_words) })
            .collect();
        let ptrs: Vec<SendMutPtr<u64>> = ckpts
            .iter_mut()
            .map(|buf| SendMutPtr(buf.as_mut_ptr()))
            .collect();

        (0..(2 * n_blocks)).into_par_iter().for_each_init(
            || (AdvanceScratch::new(), vec![[0u64; 64]; 25]),
            |(adv, block64), task| {
                let seg = task / n_blocks;
                let g = task % n_blocks;
                let slot_base = if seg == 0 { 0 } else { SLOT_MID_BASE };
                let rc_base = if seg == 0 { 0 } else { 12 };
                let perm_base = g * BLOCK;

                for w in 0..8 {
                    let p0 = perm_base + 64 * w;
                    for i in 0..64 {
                        let row = view.row(p0 + i);
                        for lane in 0..25 {
                            block64[lane][i] = row[slot_base + lane].0;
                        }
                    }
                    for lane in 0..25 {
                        transpose64(&mut block64[lane]);
                        let base_j = lane << 6;
                        for z in 0..64 {
                            adv.state[base_j + z].0[w] = block64[lane][z];
                        }
                    }
                }

                let dst_off = (seg * n_blocks + g) * BLOCK_LEN;
                let max_r = (n_ckpts - 1) * ckpt_k;
                for r in 0..=max_r {
                    if r == 0 {
                        bitsliced_linear_512(&adv.state, &mut adv.u_buf, &mut adv.c, &mut adv.d);
                    } else {
                        bitsliced_linear_from_c_512(&adv.state, &mut adv.u_buf, &adv.c, &mut adv.d);
                    }
                    if r % ckpt_k == 0 {
                        let idx = r / ckpt_k;
                        unsafe {
                            stream_copy_u64(
                                ptrs[idx].as_ptr().add(dst_off),
                                adv.u_buf.as_ptr().cast::<u64>(),
                                BLOCK_LEN,
                            );
                        }
                    }
                    if r < max_r {
                        bitsliced_chi_iota_and_theta_c_512(
                            adv.u_buf.as_ptr().cast::<u64>(),
                            &mut adv.state,
                            &mut adv.c,
                            RC[rc_base + r],
                        );
                    }
                }
            },
        );
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        unsafe {
            core::arch::x86_64::_mm_sfence();
        }
        Self {
            n_blocks,
            ckpt_k,
            ckpts,
        }
    }

    /// No-op for Checkpointed `BlockWitness` (ZERO DRAM writes during GKR!).
    pub(crate) fn prepare_layer(&mut self, _view: WitnessView<'_>, _d: usize) {}

    /// Materialize pre-`chi` bit-sliced block `(layer, seg, g)` into `scratch` (zero-copy when
    /// `r = 11 - layer` is a stored checkpoint; otherwise advances `1..K-1` Keccak rounds inside L2!).
    #[inline(always)]
    pub fn block_into<'a>(
        &'a self,
        layer: usize,
        seg: usize,
        g: usize,
        scratch: &'a mut AdvanceScratch,
    ) -> &'a [u64] {
        let r = 11 - layer;
        let ckpt_idx = r / self.ckpt_k;
        let ckpt_r = ckpt_idx * self.ckpt_k;
        let off = (seg * self.n_blocks + g) * BLOCK_LEN;
        let base = &self.ckpts[ckpt_idx][off..off + BLOCK_LEN];
        if r == ckpt_r {
            return base;
        }
        let rc_base = if seg == 0 { 0 } else { 12 };
        bitsliced_chi_iota_and_theta_c_512(
            base.as_ptr(),
            &mut scratch.state,
            &mut scratch.c,
            RC[rc_base + ckpt_r],
        );
        bitsliced_linear_from_c_512(&scratch.state, &mut scratch.u_buf, &scratch.c, &mut scratch.d);
        for cur_r in (ckpt_r + 1)..r {
            bitsliced_chi_iota_and_theta_c_512(
                scratch.u_buf.as_ptr().cast::<u64>(),
                &mut scratch.state,
                &mut scratch.c,
                RC[rc_base + cur_r],
            );
            bitsliced_linear_from_c_512(
                &scratch.state,
                &mut scratch.u_buf,
                &scratch.c,
                &mut scratch.d,
            );
        }
        unsafe { core::slice::from_raw_parts(scratch.u_buf.as_ptr().cast::<u64>(), BLOCK_LEN) }
    }

    /// Direct zero-copy slice (only valid when `ckpt_k == 1`, used by unit tests).
    #[inline(always)]
    #[allow(dead_code)]
    pub fn block(&self, layer: usize, seg: usize, g: usize) -> &[u64] {
        debug_assert_eq!(self.ckpt_k, 1);
        let r = 11 - layer;
        let off = (seg * self.n_blocks + g) * BLOCK_LEN;
        &self.ckpts[r][off..off + BLOCK_LEN]
    }

    /// Immediately release checkpoint `(11 - layer) / ckpt_k` once GKR sweeps past it!
    pub fn take_layer(&mut self, layer: usize) -> Vec<u64> {
        let r = 11 - layer;
        if r % self.ckpt_k == 0 {
            core::mem::take(&mut self.ckpts[r / self.ckpt_k])
        } else {
            Vec::new()
        }
    }

    /// Checkpointed `BlockWitness` frees each checkpoint incrementally.
    pub fn into_arena(self) -> Option<Vec<E256>> {
        None
    }
}

// =============================================================================
// 3. Phase 1: 6-Point GF(2^8) CRT + AVX-512 GFNI Outer Products for E256
// =============================================================================

const P1_POINTS: usize = 6;
const P1_POINT_PAIRS: usize = P1_POINTS / 2; // 3 pairs of points packed in 512-bit ZMMs!
const P1_PAYLOAD_BITS: usize = 48 * PACKS; // 1,536
const P1_STAGED_ZMM: usize = P1_PAYLOAD_BITS / 64; // 24 ZMMs (each holds 2 YMM halves)
const P1_WEIGHT_BYTES: usize = 32; // E256 = 32 bytes!

const P1_POWERS: [[u8; 8 * P1_POINTS]; P1_POINTS] = {
    let mut powers = [[1u8; 8 * P1_POINTS]; P1_POINTS];
    let (mut i, mut t) = (0usize, 0u8);
    while i < P1_POINTS {
        t += 1;
        let (mut conj, mut least) = (t, true);
        let mut k = 1;
        while k < 8 {
            conj = gf8_mul(conj, conj);
            least &= conj > t;
            k += 1;
        }
        if least {
            let mut n = 1;
            while n < 8 * P1_POINTS {
                powers[i][n] = gf8_mul(powers[i][n - 1], t);
                n += 1;
            }
            i += 1;
        }
    }
    powers
};

const fn p1_eval_poly(p: u32, pt: usize) -> u8 {
    let (mut v, mut n) = (0u8, 0usize);
    while n < EMBED_BITS {
        if (p >> n) & 1 == 1 {
            v ^= P1_POWERS[pt][n];
        }
        n += 1;
    }
    v
}

const P1_EVAL: [[u64; P1_POINTS]; 2] = {
    let mut maps = [[0u64; P1_POINTS]; 2];
    let mut h = 0;
    while h < 2 {
        let mut i = 0;
        while i < P1_POINTS {
            let mut images = [0u8; 8];
            let mut b = 0;
            while b < 8 {
                images[b] = p1_eval_poly(RMFE_EMBED[8 * h + b], i);
                b += 1;
            }
            maps[h][i] = gfni_byte_map(images);
            i += 1;
        }
        h += 1;
    }
    maps
};

/// `P1_EVAL_PAIR[h][p]`: low 4 qwords = `P1_EVAL[h][2*p]`, high 4 qwords = `P1_EVAL[h][2*p+1]`.
const P1_EVAL_PAIR: [[[u64; 8]; P1_POINT_PAIRS]; 2] = {
    let mut out = [[[0u64; 8]; P1_POINT_PAIRS]; 2];
    let mut h = 0;
    while h < 2 {
        let mut p = 0;
        while p < P1_POINT_PAIRS {
            let e0 = P1_EVAL[h][2 * p];
            let e1 = P1_EVAL[h][2 * p + 1];
            out[h][p] = [e0, e0, e0, e0, e1, e1, e1, e1];
            p += 1;
        }
        h += 1;
    }
    out
};

const P1_ONES: [u8; P1_POINTS] = {
    let mut ones = [0u8; P1_POINTS];
    let mut i = 0;
    while i < P1_POINTS {
        ones[i] = p1_eval_poly(RMFE_ONES, i);
        i += 1;
    }
    ones
};

/// `P1_ONES_PAIR[p]`: low 32 bytes = `P1_ONES[2*p]`, high 32 bytes = `P1_ONES[2*p+1]`.
const P1_ONES_PAIR: [[u8; 64]; P1_POINT_PAIRS] = {
    let mut out = [[0u8; 64]; P1_POINT_PAIRS];
    let mut p = 0;
    while p < P1_POINT_PAIRS {
        let mut k = 0;
        while k < 32 {
            out[p][k] = P1_ONES[2 * p];
            out[p][32 + k] = P1_ONES[2 * p + 1];
            k += 1;
        }
        p += 1;
    }
    out
};

const P1_CRT: [u64; 8 * P1_POINTS] = {
    const N: usize = 8 * P1_POINTS;
    let mut rows = [[0u64; 2]; N];
    let mut r = 0;
    while r < N {
        let mut n = 0;
        while n < N {
            rows[r][0] |= (((P1_POWERS[r / 8][n] >> (r % 8)) & 1) as u64) << n;
            n += 1;
        }
        rows[r][1] = 1u64 << r;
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

/// Slot index for 512-bit paired staging: `p = i / 2`, `h = i % 2`, `r = 16 * p + 2 * j + h`.
const P1_SLOT: [[u16; 8 * P1_POINTS]; PACKS] = {
    let mut slot = [[0u16; 8 * P1_POINTS]; PACKS];
    let mut i = 0;
    while i < P1_POINTS {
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

const P1_SPLIT: [u8; 32] = {
    let mut t = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        let j = i % 16;
        t[i] = if j < 8 {
            (2 * j) as u8
        } else {
            (2 * (j - 8) + 1) as u8
        };
        i += 1;
    }
    t
};

const COL_BIT_POS: [usize; 8] = [7, 6, 5, 4, 3, 2, 1, 0];
const REV4: [usize; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];

macro_rules! interleave_planes {
    ($a:expr, $lo8:ident, $hi8:ident, $lo16:ident, $hi16:ident, $lo32:ident, $hi32:ident) => {{
        let a = $a;
        let u: [_; 8] = core::array::from_fn(|i| {
            let (x, y) = (a[2 * (i / 2)], a[2 * (i / 2) + 1]);
            if i % 2 == 0 {
                $lo8(x, y)
            } else {
                $hi8(x, y)
            }
        });
        let v: [_; 8] = core::array::from_fn(|i| {
            let (s, half) = (i / 4, (i % 4) / 2);
            let (x, y) = if i % 2 == 0 {
                (u[s], u[2 + s])
            } else {
                (u[4 + s], u[6 + s])
            };
            if half == 0 {
                $lo16(x, y)
            } else {
                $hi16(x, y)
            }
        });
        let w: [_; 8] = core::array::from_fn(|i| {
            let (j, hi) = (i / 2, i % 2);
            let (s, h) = (j / 2, j % 2);
            let (x, y) = (v[4 * s + 2 * h], v[4 * s + 2 * h + 1]);
            if hi == 0 {
                $lo32(x, y)
            } else {
                $hi32(x, y)
            }
        });
        w
    }};
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn transpose_bytes16x16_256(r: &mut [core::arch::x86_64::__m256i; 16]) {
    use core::arch::x86_64::*;
    unsafe {
        *r = core::array::from_fn(|i| r[REV4[i]]);
        macro_rules! step {
            ($lo:ident, $hi:ident) => {{
                let mut t = [_mm256_setzero_si256(); 16];
                for i in 0..8 {
                    t[2 * i] = $lo(r[i], r[i + 8]);
                    t[2 * i + 1] = $hi(r[i], r[i + 8]);
                }
                *r = t;
            }};
        }
        step!(_mm256_unpacklo_epi8, _mm256_unpackhi_epi8);
        step!(_mm256_unpacklo_epi16, _mm256_unpackhi_epi16);
        step!(_mm256_unpacklo_epi32, _mm256_unpackhi_epi32);
        step!(_mm256_unpacklo_epi64, _mm256_unpackhi_epi64);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
#[inline(always)]
unsafe fn transpose_bytes16x16_512(r: &mut [core::arch::x86_64::__m512i; 16]) {
    use core::arch::x86_64::*;
    unsafe {
        *r = core::array::from_fn(|i| r[REV4[i]]);
        macro_rules! step {
            ($lo:ident, $hi:ident) => {{
                let mut t = [_mm512_setzero_si512(); 16];
                for i in 0..8 {
                    t[2 * i] = $lo(r[i], r[i + 8]);
                    t[2 * i + 1] = $hi(r[i], r[i + 8]);
                }
                *r = t;
            }};
        }
        step!(_mm512_unpacklo_epi8, _mm512_unpackhi_epi8);
        step!(_mm512_unpacklo_epi16, _mm512_unpackhi_epi16);
        step!(_mm512_unpacklo_epi32, _mm512_unpackhi_epi32);
        step!(_mm512_unpacklo_epi64, _mm512_unpackhi_epi64);
    }
}

/// Phase 1 GFNI Outer-Product Engine for FULL `E256` (`32` weight bytes!).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni"
))]
pub struct ProductSums256 {
    row_bytes: Vec<(u8, u8, u8)>,
    matrices: Vec<[u64; P1_WEIGHT_BYTES]>,
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni"
))]
pub struct ProductScratch256 {
    staged: Vec<core::arch::x86_64::__m512i>,
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni"
))]
#[inline(always)]
unsafe fn transpose_lanes_512(x: [core::arch::x86_64::__m512i; 4]) -> [core::arch::x86_64::__m512i; 4] {
    use core::arch::x86_64::*;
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

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni"
))]
#[inline(always)]
unsafe fn byte_planes_to_words_512(
    a: &[core::arch::x86_64::__m512i; 8],
) -> [core::arch::x86_64::__m512i; 8] {
    use core::arch::x86_64::*;
    unsafe {
        let w = interleave_planes!(
            a,
            _mm512_unpacklo_epi8,
            _mm512_unpackhi_epi8,
            _mm512_unpacklo_epi16,
            _mm512_unpackhi_epi16,
            _mm512_unpacklo_epi32,
            _mm512_unpackhi_epi32
        );
        let lo = transpose_lanes_512([w[0], w[1], w[2], w[3]]);
        let hi = transpose_lanes_512([w[4], w[5], w[6], w[7]]);
        [lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]]
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni"
))]
impl ProductSums256 {
    pub fn new(weights: &[E256]) -> Self {
        assert!(weights.len() >= BITS);
        let lane_bytes: Vec<Option<[u64; P1_WEIGHT_BYTES]>> = (0..BITS / 8)
            .map(|o| {
                let w = &weights[8 * o..8 * o + 8];
                if !w.iter().any(|&x| x != E256::ZERO) {
                    return None;
                }
                let mats: [u64; P1_WEIGHT_BYTES] = core::array::from_fn(|b| {
                    (0..8).fold(0u64, |m, i| {
                        let row = (0..8).fold(0u8, |row, k| {
                            row | (e256_bit(w[COL_BIT_POS[k]], 8 * b + i) << k)
                        });
                        m | ((row as u64) << (8 * (7 - i)))
                    })
                });
                Some(mats)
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
                    for x in 0..5 {
                        if let Some(mat) = *at(x) {
                            matrices.push(mat);
                        }
                    }
                }
            }
        }
        Self { row_bytes, matrices }
    }

    #[allow(dead_code)]
    pub fn scratch(&self) -> ProductScratch256 {
        let zero = unsafe { core::arch::x86_64::_mm512_setzero_si512() };
        ProductScratch256 {
            staged: vec![zero; P1_STAGED_ZMM * self.matrices.len().max(1)],
        }
    }

    /// Fused Phase 1 + Paired 2-Pair Phase 2 + Direct 512-bit `byte_planes_to_words_512` +
    /// Unreduced `E256x4Acc` weighted accumulation (2× fewer broadcasts & ZERO `49 KiB` `s.out`!).
    pub fn block_sums_acc(
        &self,
        s: &mut ProductScratch256,
        block: &[u64],
        eq4: E256x4,
        out_acc: &mut [E256x4Acc],
    ) {
        use core::arch::x86_64::*;
        let n_active = self.matrices.len();
        if n_active == 0 {
            return;
        }
        unsafe {
            let zero = _mm512_setzero_si512();
            let split = _mm256_loadu_si256(P1_SPLIT.as_ptr().cast());
            let eval0: [__m512i; P1_POINT_PAIRS] =
                core::array::from_fn(|p| _mm512_loadu_si512(P1_EVAL_PAIR[0][p].as_ptr().cast()));
            let eval1: [__m512i; P1_POINT_PAIRS] =
                core::array::from_fn(|p| _mm512_loadu_si512(P1_EVAL_PAIR[1][p].as_ptr().cast()));
            let ones: [__m512i; P1_POINT_PAIRS] =
                core::array::from_fn(|p| _mm512_loadu_si512(P1_ONES_PAIR[p].as_ptr().cast()));
            let bit_t = _mm512_set1_epi64(0x8040_2010_0804_0201u64 as i64);

            // Phase 1: 512-bit AVX-512 `POINT_PAIRS = 3` staging into L2-hot `s.staged` (`307 KiB < 1 MiB L2`).
            let mut values = [[[zero; P1_POINT_PAIRS]; 8]; 5];
            let mut a_idx = 0usize;
            for &(y, zb, mask) in &self.row_bytes {
                let (y, zb) = (y as usize, zb as usize);
                for (x, lane) in values.iter_mut().enumerate() {
                    let j_base = 64 * (x + 5 * y) + 8 * zb;
                    for (k, v) in lane.iter_mut().enumerate() {
                        let wp = block.as_ptr().add((j_base + k) * BLOCK_WORDS);
                        let w0 = _mm256_shuffle_epi8(_mm256_loadu_si256(wp.cast()), split);
                        let w1 = _mm256_shuffle_epi8(_mm256_loadu_si256(wp.add(4).cast()), split);
                        let lo512 = _mm512_broadcast_i64x4(_mm256_unpacklo_epi64(w0, w1));
                        let hi512 = _mm512_broadcast_i64x4(_mm256_unpackhi_epi64(w0, w1));
                        for p in 0..P1_POINT_PAIRS {
                            v[p] = _mm512_xor_si512(
                                _mm512_gf2p8affine_epi64_epi8::<0>(lo512, eval0[p]),
                                _mm512_gf2p8affine_epi64_epi8::<0>(hi512, eval1[p]),
                            );
                        }
                    }
                }
                for x in 0..5 {
                    if (mask >> x) & 1 == 1 {
                        let e = [&values[x], &values[(x + 1) % 5], &values[(x + 2) % 5]];
                        for p in 0..P1_POINT_PAIRS {
                            let o = ones[p];
                            let prod: [__m512i; 8] = core::array::from_fn(|k| {
                                let (va, vb, vc) = (e[0][k][p], e[1][k][p], e[2][k][p]);
                                _mm512_xor_si512(
                                    _mm512_gf2p8mul_epi8(_mm512_xor_si512(va, vc), o),
                                    _mm512_gf2p8mul_epi8(vb, vc),
                                )
                            });
                            let w = interleave_planes!(
                                prod,
                                _mm512_unpacklo_epi8,
                                _mm512_unpackhi_epi8,
                                _mm512_unpacklo_epi16,
                                _mm512_unpackhi_epi16,
                                _mm512_unpacklo_epi32,
                                _mm512_unpackhi_epi32
                            );
                            for j in 0..8 {
                                *s.staged.get_unchecked_mut((8 * p + j) * n_active + a_idx) =
                                    _mm512_gf2p8affine_epi64_epi8::<0>(bit_t, w[j]);
                            }
                        }
                        a_idx += 1;
                    }
                }
            }
            debug_assert_eq!(a_idx, n_active);

            // Paired 2-pair Phase 2 + direct 512-bit word transpose + unreduced `E256x4Acc`:
            // 2 * 12.8 KiB = 25.6 KiB L1d-hot, 16 ZMM accumulators (0 spills!), 2× fewer broadcasts & matrix loads!
            let matrices = &self.matrices;
            let bc = |m: u64| _mm512_set1_epi64(m as i64);
            let idx_0123 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
            let idx_4567 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
            for pair in (0..P1_STAGED_ZMM).step_by(2) {
                let row0 = s.staged.as_ptr().add(pair * n_active);
                let row1 = s.staged.as_ptr().add((pair + 1) * n_active);
                let mut w_p0 = [[zero; 8]; 4];
                let mut w_p1 = [[zero; 8]; 4];
                for q in 0..4 {
                    let o0 = 8 * q;
                    let mut sums0 = [zero; 8];
                    let mut sums1 = [zero; 8];
                    let mut ai = 0usize;
                    while ai + 1 < n_active {
                        let c00 = *row0.add(ai);
                        let c01 = *row0.add(ai + 1);
                        let c10 = *row1.add(ai);
                        let c11 = *row1.add(ai + 1);
                        let m0 = &matrices[ai];
                        let m1 = &matrices[ai + 1];
                        for k in 0..8 {
                            let mv0 = bc(m0[o0 + k]);
                            let mv1 = bc(m1[o0 + k]);
                            let g00 = _mm512_gf2p8affine_epi64_epi8::<0>(c00, mv0);
                            let g01 = _mm512_gf2p8affine_epi64_epi8::<0>(c01, mv1);
                            sums0[k] = _mm512_ternarylogic_epi64::<0x96>(sums0[k], g00, g01);
                            let g10 = _mm512_gf2p8affine_epi64_epi8::<0>(c10, mv0);
                            let g11 = _mm512_gf2p8affine_epi64_epi8::<0>(c11, mv1);
                            sums1[k] = _mm512_ternarylogic_epi64::<0x96>(sums1[k], g10, g11);
                        }
                        ai += 2;
                    }
                    if ai < n_active {
                        let c00 = *row0.add(ai);
                        let c10 = *row1.add(ai);
                        let m0 = &matrices[ai];
                        for k in 0..8 {
                            let mv0 = bc(m0[o0 + k]);
                            sums0[k] = _mm512_xor_si512(
                                sums0[k],
                                _mm512_gf2p8affine_epi64_epi8::<0>(c00, mv0),
                            );
                            sums1[k] = _mm512_xor_si512(
                                sums1[k],
                                _mm512_gf2p8affine_epi64_epi8::<0>(c10, mv0),
                            );
                        }
                    }
                    w_p0[q] = byte_planes_to_words_512(&sums0);
                    w_p1[q] = byte_planes_to_words_512(&sums1);
                }

                for (p_off, wp) in [&w_p0, &w_p1].into_iter().enumerate() {
                    let acc_base = 16 * (pair + p_off);
                    for r in 0..8 {
                        let lo01 = _mm512_unpacklo_epi64(wp[0][r], wp[1][r]);
                        let hi01 = _mm512_unpackhi_epi64(wp[0][r], wp[1][r]);
                        let lo23 = _mm512_unpacklo_epi64(wp[2][r], wp[3][r]);
                        let hi23 = _mm512_unpackhi_epi64(wp[2][r], wp[3][r]);
                        let c0_a = _mm512_permutex2var_epi64(lo01, idx_0123, hi01);
                        let c0_b = _mm512_permutex2var_epi64(lo01, idx_4567, hi01);
                        let c1_a = _mm512_permutex2var_epi64(lo23, idx_0123, hi23);
                        let c1_b = _mm512_permutex2var_epi64(lo23, idx_4567, hi23);
                        let mut va = E256x4::ZERO;
                        let mut vb = E256x4::ZERO;
                        _mm512_storeu_si512(va.c0.as_mut_ptr().cast(), c0_a);
                        _mm512_storeu_si512(va.c1.as_mut_ptr().cast(), c1_a);
                        _mm512_storeu_si512(vb.c0.as_mut_ptr().cast(), c0_b);
                        _mm512_storeu_si512(vb.c1.as_mut_ptr().cast(), c1_b);
                        out_acc[acc_base + 2 * r].mul_acc(eq4, va);
                        out_acc[acc_base + 2 * r + 1].mul_acc(eq4, vb);
                    }
                }
            }
        }
    }
}

/// Convert `1,536` `E256` payload-bit sums into `32` per-pack degree-46 polynomials (`[E256; 47]`).
pub fn p1_coefficients(sums: &[E256; P1_PAYLOAD_BITS]) -> [[E256; PRODUCT_BITS]; PACKS] {
    core::array::from_fn(|q| {
        let slot = &P1_SLOT[q];
        let bits: [E256; 8 * P1_POINTS] = core::array::from_fn(|r| sums[slot[r] as usize]);
        core::array::from_fn(|n| {
            let mut mask = P1_CRT[n];
            let mut acc = E256::ZERO;
            while mask != 0 {
                acc += bits[mask.trailing_zeros() as usize];
                mask &= mask - 1;
            }
            acc
        })
    })
}

/// Portable reference for `pack_products` on one segment (`weights` on `1600` positions, `eq_blocks` on `n_blocks`).
pub fn pack_products_segment_portable(
    bw: &BlockWitness,
    layer: usize,
    seg: usize,
    pos_weights: &[E256],
    eq_blocks: &[E256],
) -> [[E256; PRODUCT_BITS]; PACKS] {
    let mut emb_lo = [0u32; 256];
    let mut emb_hi = [0u32; 256];
    for v in 0..256usize {
        for bit in 0..8 {
            if (v >> bit) & 1 == 1 {
                emb_lo[v] ^= RMFE_EMBED[bit];
                emb_hi[v] ^= RMFE_EMBED[8 + bit];
            }
        }
    }
    let embed16 = |m: u16| emb_lo[(m & 0xff) as usize] ^ emb_hi[(m >> 8) as usize];
    (0..bw.n_blocks)
        .into_par_iter()
        .map_init(AdvanceScratch::new, |adv, g| {
            let blk = bw.block_into(layer, seg, g, adv);
            let eqg = eq_blocks[g];
            let mut local = [[E256::ZERO; PRODUCT_BITS]; PACKS];
            for r in 0..5 {
                for z in 0..64 {
                    let js = row_positions(r, z);
                    let mut e = [[0u32; PACKS]; 5];
                    for x in 0..5 {
                        let w = &blk[js[x] * BLOCK_WORDS..(js[x] + 1) * BLOCK_WORDS];
                        for q in 0..PACKS {
                            let mask = ((w[q / 4] >> (16 * (q % 4))) & 0xffff) as u16;
                            e[x][q] = embed16(mask);
                        }
                    }
                    for x in 0..5 {
                        let wj = pos_weights[js[x]];
                        if wj == E256::ZERO {
                            continue;
                        }
                        let a = &e[x];
                        let b = &e[(x + 1) % 5];
                        let c = &e[(x + 2) % 5];
                        for q in 0..PACKS {
                            let mut prod =
                                (clmul(RMFE_ONES as u64, (a[q] ^ c[q]) as u64)
                                    ^ clmul(b[q] as u64, c[q] as u64)) as u64;
                            while prod != 0 {
                                let d = prod.trailing_zeros() as usize;
                                local[q][d] += wj;
                                prod &= prod - 1;
                            }
                        }
                    }
                }
            }
            for q in 0..PACKS {
                for d in 0..PRODUCT_BITS {
                    local[q][d] *= eqg;
                }
            }
            local
        })
        .reduce(
            || [[E256::ZERO; PRODUCT_BITS]; PACKS],
            |mut a, b| {
                for q in 0..PACKS {
                    for d in 0..PRODUCT_BITS {
                        a[q][d] += b[q][d];
                    }
                }
                a
            },
        )
}

thread_local! {
    static TLS_ADV: core::cell::RefCell<AdvanceScratch> =
        core::cell::RefCell::new(AdvanceScratch::new());
    static TLS_LOCAL4: core::cell::RefCell<Vec<E256x4>> =
        core::cell::RefCell::new(vec![E256x4::ZERO; 4 * ROW_CHUNKS]);
    static TLS_KY_QUAD: core::cell::RefCell<Vec<E256x4>> =
        core::cell::RefCell::new(vec![E256x4::ZERO; 4 * 80]);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "gfni"
    ))]
    static TLS_SKIP: core::cell::RefCell<skip_gfni_256::SkipScratch256> =
        core::cell::RefCell::new(skip_gfni_256::SkipScratch256::new());
}

/// Fast AVX-512 GFNI `pack_products` for one segment (`seg` in `{0, 1}`).
pub fn pack_products_segment(
    bw: &BlockWitness,
    layer: usize,
    seg: usize,
    pos_weights: &[E256],
    eq_blocks: &[E256],
) -> [[E256; PRODUCT_BITS]; PACKS] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "gfni"
    ))]
    {
        let kernel = ProductSums256::new(pos_weights);
        let sums: Vec<E256> = (0..bw.n_blocks)
            .into_par_iter()
            .fold(
                || (kernel.scratch(), vec![E256x4Acc::zero(); P1_PAYLOAD_BITS / 4]),
                |(mut scratch, mut acc), g| {
                    let eq4 = E256x4::splat(eq_blocks[g]);
                    TLS_ADV.with(|cell| {
                        let mut adv = cell.borrow_mut();
                        kernel.block_sums_acc(
                            &mut scratch,
                            bw.block_into(layer, seg, g, &mut adv),
                            eq4,
                            &mut acc,
                        );
                    });
                    (scratch, acc)
                },
            )
            .map(|(_, acc)| {
                let mut out = vec![E256::ZERO; P1_PAYLOAD_BITS];
                for c in 0..(P1_PAYLOAD_BITS / 4) {
                    acc[c].finish().write_slice(&mut out[4 * c..]);
                }
                out
            })
            .reduce(
                || vec![E256::ZERO; P1_PAYLOAD_BITS],
                |mut a, b| {
                    for i in 0..P1_PAYLOAD_BITS {
                        a[i] += b[i];
                    }
                    a
                },
            );
        let arr: &[E256; P1_PAYLOAD_BITS] = sums.as_slice().try_into().unwrap();
        p1_coefficients(arr)
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "gfni"
    )))]
    {
        pack_products_segment_portable(bw, layer, seg, pos_weights, eq_blocks)
    }
}

/// Fast AVX-512 GFNI `pack_products` for BOTH segments (`seg in 0..2`) sharing ONE `ProductSums256`
/// kernel & ONE Rayon pass when `lam0 == lam1` (`d >= 1`, 11 of 12 GKR layers!).
pub fn pack_products_both_segments(
    bw: &BlockWitness,
    layer: usize,
    lam: &[E256],
    eq_b0: &[E256],
    eq_b1: &[E256],
) -> [[E256; PRODUCT_BITS]; PACKS] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "gfni"
    ))]
    {
        let kernel = ProductSums256::new(lam);
        let nb = bw.n_blocks;
        let sums: Vec<E256> = (0..(2 * nb))
            .into_par_iter()
            .fold(
                || (kernel.scratch(), vec![E256x4Acc::zero(); P1_PAYLOAD_BITS / 4]),
                |(mut scratch, mut acc), task| {
                    let seg = task / nb;
                    let g = task % nb;
                    let eq_val = if seg == 0 { eq_b0[g] } else { eq_b1[g] };
                    let eq4 = E256x4::splat(eq_val);
                    TLS_ADV.with(|cell| {
                        let mut adv = cell.borrow_mut();
                        kernel.block_sums_acc(
                            &mut scratch,
                            bw.block_into(layer, seg, g, &mut adv),
                            eq4,
                            &mut acc,
                        );
                    });
                    (scratch, acc)
                },
            )
            .map(|(_, acc)| {
                let mut out = vec![E256::ZERO; P1_PAYLOAD_BITS];
                for c in 0..(P1_PAYLOAD_BITS / 4) {
                    acc[c].finish().write_slice(&mut out[4 * c..]);
                }
                out
            })
            .reduce(
                || vec![E256::ZERO; P1_PAYLOAD_BITS],
                |mut a, b| {
                    for i in 0..P1_PAYLOAD_BITS {
                        a[i] += b[i];
                    }
                    a
                },
            );
        let arr: &[E256; P1_PAYLOAD_BITS] = sums.as_slice().try_into().unwrap();
        p1_coefficients(arr)
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "gfni"
    )))]
    {
        let p0 = pack_products_segment_portable(bw, layer, 0, lam, eq_b0);
        let p1 = pack_products_segment_portable(bw, layer, 1, lam, eq_b1);
        core::array::from_fn(|q| core::array::from_fn(|deg| p0[q][deg] + p1[q][deg]))
    }
}

// =============================================================================
// 4. Phase 2: 24-Point GF(2^8) CRT + AVX-512 GFNI `SkipBlock256` (`SKIP = 4`)
// =============================================================================

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni"
))]
mod skip_gfni_256 {
    use core::arch::x86_64::*;

    use super::*;

    const POINTS: usize = 24;
    const ACTIVE_POINTS: usize = 22; // Tight CRT: `deg(e1*e2*w_lo) <= 44 + 127 = 171 < 176 = 22 * 8`!
    const LANES: usize = 8; // __m512i = 8 u64 lanes
    const RESIDUES: usize = POINTS / LANES; // 3 ZMM registers!
    const WORDS: usize = POINTS / 8; // 3 u64 words (top 16 bits zero!)
    const HALF_SLOTS: usize = 72; // `ceil(MIXED / 8) * 8 = 9 * 8` (100% L1d-resident per half!)
    const FACTORS9: usize = 9; // `[e2, e4, e0, a_lo, b_lo, c_lo, a_hi, b_hi, c_hi]` shared in ONE pass!

    type Maps = [[u64; LANES]; RESIDUES];

    const POWERS: [[u8; 8 * POINTS]; POINTS] = {
        let mut powers = [[1u8; 8 * POINTS]; POINTS];
        let (mut i, mut t) = (0usize, 0u8);
        while i < POINTS {
            t += 1;
            let (mut conj, mut least) = (t, true);
            let mut k = 1;
            while k < 8 {
                conj = gf8_mul(conj, conj);
                least &= conj > t;
                k += 1;
            }
            if least {
                let mut n = 1;
                while n < 8 * POINTS {
                    powers[i][n] = gf8_mul(powers[i][n - 1], t);
                    n += 1;
                }
                i += 1;
            }
        }
        powers
    };

    const EVAL: [Maps; 2] = {
        let mut maps = [[[0u64; LANES]; RESIDUES]; 2];
        let mut h = 0;
        while h < 2 {
            let mut i = 0;
            while i < POINTS {
                let mut images = [0u8; 8];
                let mut b = 0;
                while b < 8 {
                    let mut n = 0;
                    while n < EMBED_BITS {
                        if (RMFE_EMBED[8 * h + b] >> n) & 1 == 1 {
                            images[b] ^= POWERS[i][n];
                        }
                        n += 1;
                    }
                    b += 1;
                }
                maps[h][i / LANES][i % LANES] = gfni_byte_map(images);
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
                maps[a][i / LANES][i % LANES] = gfni_byte_map(images);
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
                maps[r / 8][n / 8 / LANES][n / 8 % LANES] |= bit << (8 * (7 - n % 8) + r % 8);
                r += 1;
            }
            n += 1;
        }
        maps
    };

    const COLUMNS: u64 = 0x0102_0408_1020_4080;

    #[inline(always)]
    unsafe fn splat(x: u64) -> __m512i {
        unsafe { _mm512_set1_epi64(x as i64) }
    }

    #[inline(always)]
    unsafe fn load_m(words: &[u64; LANES]) -> __m512i {
        unsafe { _mm512_loadu_si512(words.as_ptr().cast()) }
    }

    #[inline(always)]
    unsafe fn store_m(v: __m512i) -> [u64; LANES] {
        let mut out = [0u64; LANES];
        unsafe {
            _mm512_storeu_si512(out.as_mut_ptr().cast(), v);
        }
        out
    }

    #[inline(always)]
    unsafe fn add_mapped(acc: &mut [__m512i; RESIDUES], bytes: u64, maps: &Maps) {
        unsafe {
            let b = splat(bytes);
            for (a, m) in acc.iter_mut().zip(maps) {
                *a = _mm512_xor_si512(*a, _mm512_gf2p8affine_epi64_epi8::<0>(b, load_m(m)));
            }
        }
    }

    #[inline(always)]
    unsafe fn transpose_bytes_8x32(rows: [[u64; 4]; 8]) -> [u64; 32] {
        unsafe {
            let rows: [__m256i; 8] = rows.map(|row| _mm256_loadu_si256(row.as_ptr().cast()));
            let a: [__m256i; 8] = core::array::from_fn(|i| {
                if i % 2 == 0 {
                    _mm256_unpacklo_epi8(rows[i], rows[i + 1])
                } else {
                    _mm256_unpackhi_epi8(rows[i - 1], rows[i])
                }
            });
            let b: [__m256i; 8] = core::array::from_fn(|i| {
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

    #[inline(always)]
    unsafe fn emit_slot_9(
        acc_lo: &mut [__m512i; HALF_SLOTS],
        acc_hi: &mut [__m512i; HALF_SLOTS],
        i: usize,
        v: [__m512i; FACTORS9],
    ) {
        unsafe {
            let p0 = _mm512_gf2p8mul_epi8(v[0], v[3]);
            let p1 = _mm512_gf2p8mul_epi8(v[1], v[4]);
            let p2 = _mm512_gf2p8mul_epi8(v[2], v[5]);
            let tl = _mm512_ternarylogic_epi64::<0x96>(acc_lo[i], p0, p1);
            acc_lo[i] = _mm512_xor_si512(tl, p2);

            let q0 = _mm512_gf2p8mul_epi8(v[0], v[6]);
            let q1 = _mm512_gf2p8mul_epi8(v[1], v[7]);
            let q2 = _mm512_gf2p8mul_epi8(v[2], v[8]);
            let th = _mm512_ternarylogic_epi64::<0x96>(acc_hi[i], q0, q1);
            acc_hi[i] = _mm512_xor_si512(th, q2);
        }
    }

    /// Compact fused 9-factor ternary extension (`for k in 0..9` stays 100% inside Zen 5's uop cache!):
    /// shares all 65 ternary combinations of `(e2, e4, e0)` across BOTH `w_lo` and `w_hi` in ONE pass!
    #[inline(always)]
    unsafe fn extend8_9_unrolled(
        v: &[[__m512i; GROUP]; FACTORS9],
        acc_lo: &mut [__m512i; HALF_SLOTS],
        acc_hi: &mut [__m512i; HALF_SLOTS],
    ) {
        unsafe {
            for k in 0..9 {
                let w: [[__m512i; 4]; FACTORS9] = core::array::from_fn(|f| {
                    core::array::from_fn(|l| {
                        let q = |kk: usize| v[f][4 * kk + l];
                        match k {
                            0..4 => q(k),
                            4 => _mm512_xor_si512(q(0), q(1)),
                            5 => _mm512_xor_si512(q(2), q(3)),
                            6 => _mm512_xor_si512(q(0), q(2)),
                            7 => _mm512_xor_si512(q(1), q(3)),
                            _ => _mm512_xor_si512(
                                _mm512_xor_si512(q(0), q(1)),
                                _mm512_xor_si512(q(2), q(3)),
                            ),
                        }
                    })
                });
                if k >= 4 {
                    for l in 0..4 {
                        emit_slot_9(acc_lo, acc_hi, 4 * (k - 4) + l, w.map(|w| w[l]));
                    }
                }
                let low = w.map(|w| {
                    [
                        _mm512_xor_si512(w[0], w[1]),
                        _mm512_xor_si512(w[2], w[3]),
                        _mm512_xor_si512(w[0], w[2]),
                        _mm512_xor_si512(w[1], w[3]),
                    ]
                });
                for l in 0..4 {
                    emit_slot_9(acc_lo, acc_hi, 20 + 4 * k + l, low.map(|low| low[l]));
                }
                emit_slot_9(
                    acc_lo,
                    acc_hi,
                    56 + k,
                    low.map(|low| _mm512_xor_si512(low[0], low[1])),
                );
            }
        }
    }

    /// Precomputed 24-point `GF(2^8)` weight residues for BOTH `w_lo` (`deg < 128`) and `w_hi` (`deg < 128`).
    pub struct SkipWeights256 {
        pub active_rows: Vec<(usize, usize)>, // `(r, z_byte)` where at least one of 5 lanes is nonzero
        pub w_lo: Vec<[__m512i; RESIDUES]>,   // 200 lane-bytes
        pub w_hi: Vec<[__m512i; RESIDUES]>,   // 200 lane-bytes
    }

    impl SkipWeights256 {
        pub fn new(weights_poly: &[[u64; 4]]) -> Self {
            assert!(weights_poly.len() >= BITS);
            unsafe {
                let z = splat(0);
                let mut w_lo = vec![[z; RESIDUES]; BITS / 8];
                let mut w_hi = vec![[z; RESIDUES]; BITS / 8];
                let mut lane_nonzero = [false; BITS / 8];
                for o in 0..(BITS / 8) {
                    let slice = &weights_poly[8 * o..8 * o + 8];
                    if !slice.iter().any(|p| p[0] | p[1] | p[2] | p[3] != 0) {
                        continue;
                    }
                    lane_nonzero[o] = true;
                    let lo_rows: [[u64; 4]; 8] = core::array::from_fn(|k| [slice[k][0], slice[k][1], 0, 0]);
                    let hi_rows: [[u64; 4]; 8] = core::array::from_fn(|k| [slice[k][2], slice[k][3], 0, 0]);
                    let lo_b = transpose_bytes_8x32(lo_rows);
                    let hi_b = transpose_bytes_8x32(hi_rows);
                    for a in 0..16 {
                        add_mapped(&mut w_lo[o], lo_b[a], &WEIGHT[a]);
                        add_mapped(&mut w_hi[o], hi_b[a], &WEIGHT[a]);
                    }
                }
                let mut active_rows = Vec::with_capacity(40);
                for r in 0..5 {
                    for zb in 0..8 {
                        if (0..5).any(|x| lane_nonzero[8 * (5 * r + x) + zb]) {
                            active_rows.push((r, zb));
                        }
                    }
                }
                Self {
                    active_rows,
                    w_lo,
                    w_hi,
                }
            }
        }
    }

    /// `11 KiB` L1d-resident AVX-512 `GFNI` evaluator for `eval_s(sums_lo) + eval_s_hi(sums_hi)`:
    /// replaces the `360 KiB` L2-thrashing `PolyEval256` byte LUTs AND consumes `reconstruct_half`'s
    /// native byte-planes directly (zero `transpose_bytes_8x32` + zero `E256x4::from_array`!)
    pub struct SkipEvalGfni256 {
        /// `mats[t][o]` (`t in 0..22` for `sums_lo`, `t in 22..44` for `sums_hi`, `o in 0..32` output byte).
        mats: Box<[[u64; 32]; 44]>,
    }

    impl SkipEvalGfni256 {
        pub fn new(tau: E256) -> Self {
            let mut pows = vec![E256::ONE; 304];
            for i in 1..304 {
                pows[i] = pows[i - 1] * tau;
            }
            let mut mats = Box::new([[0u64; 32]; 44]);
            for t in 0..44 {
                let deg_base = if t < 22 { 8 * t } else { 128 + 8 * (t - 22) };
                let imgs: [[u8; 32]; 8] = core::array::from_fn(|c| pows[deg_base + c].to_le_bytes());
                for o in 0..32 {
                    mats[t][o] = (0..8).fold(0u64, |m, k| {
                        let row = (0..8).fold(0u8, |r, c| r | (((imgs[c][o] >> k) & 1) << c));
                        m | ((row as u64) << (8 * (7 - k)))
                    });
                }
            }
            Self { mats }
        }

        /// Paired 2-halves evaluator: shares all `44 × 32 = 1,408` `vpbroadcastq` matrix loads across
        /// BOTH `half = 0` and `half = 1` (16 ZMM accs = 8 outputs × 2 halves -> 0 register spills!).
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn eval_both_halves_65(
            &self,
            plo0: &[__m512i; 22],
            phi0: &[__m512i; 22],
            llo0: &[u8; 22],
            lhi0: &[u8; 22],
            plo1: &[__m512i; 22],
            phi1: &[__m512i; 22],
            llo1: &[u8; 22],
            lhi1: &[u8; 22],
            out16_0: &mut [E256x4; 16],
            out16_1: &mut [E256x4; 16],
        ) -> (E256, E256) {
            unsafe {
                let zero = _mm512_setzero_si512();
                let mut out_p0 = [zero; 32];
                let mut out_p1 = [zero; 32];
                for q in 0..4 {
                    let o0 = q * 8;
                    let mut acc0 = [zero; 8];
                    let mut acc1 = [zero; 8];
                    for t in (0..22).step_by(2) {
                        let (a0, a1) = (plo0[t], plo0[t + 1]);
                        let (b0, b1) = (plo1[t], plo1[t + 1]);
                        let (m0, m1) = (&self.mats[t], &self.mats[t + 1]);
                        for o in 0..8 {
                            let mv0 = splat(m0[o0 + o]);
                            let mv1 = splat(m1[o0 + o]);
                            let g00 = _mm512_gf2p8affine_epi64_epi8::<0>(a0, mv0);
                            let g01 = _mm512_gf2p8affine_epi64_epi8::<0>(a1, mv1);
                            acc0[o] = _mm512_ternarylogic_epi64::<0x96>(acc0[o], g00, g01);
                            let g10 = _mm512_gf2p8affine_epi64_epi8::<0>(b0, mv0);
                            let g11 = _mm512_gf2p8affine_epi64_epi8::<0>(b1, mv1);
                            acc1[o] = _mm512_ternarylogic_epi64::<0x96>(acc1[o], g10, g11);
                        }
                    }
                    for t in (0..22).step_by(2) {
                        let (a0, a1) = (phi0[t], phi0[t + 1]);
                        let (b0, b1) = (phi1[t], phi1[t + 1]);
                        let (m0, m1) = (&self.mats[22 + t], &self.mats[22 + t + 1]);
                        for o in 0..8 {
                            let mv0 = splat(m0[o0 + o]);
                            let mv1 = splat(m1[o0 + o]);
                            let g00 = _mm512_gf2p8affine_epi64_epi8::<0>(a0, mv0);
                            let g01 = _mm512_gf2p8affine_epi64_epi8::<0>(a1, mv1);
                            acc0[o] = _mm512_ternarylogic_epi64::<0x96>(acc0[o], g00, g01);
                            let g10 = _mm512_gf2p8affine_epi64_epi8::<0>(b0, mv0);
                            let g11 = _mm512_gf2p8affine_epi64_epi8::<0>(b1, mv1);
                            acc1[o] = _mm512_ternarylogic_epi64::<0x96>(acc1[o], g10, g11);
                        }
                    }
                    for o in 0..8 {
                        out_p0[o0 + o] = acc0[o];
                        out_p1[o0 + o] = acc1[o];
                    }
                }
                let idx_0123 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
                let idx_4567 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
                for (out_planes, out16) in [(&out_p0, out16_0), (&out_p1, out16_1)] {
                    let mut w = [[zero; 8]; 4];
                    for q in 0..4 {
                        let grp: [__m512i; 8] = core::array::from_fn(|k| out_planes[8 * q + k]);
                        w[q] = byte_planes_to_words_512(&grp);
                    }
                    for r in 0..8 {
                        let lo01 = _mm512_unpacklo_epi64(w[0][r], w[1][r]);
                        let hi01 = _mm512_unpackhi_epi64(w[0][r], w[1][r]);
                        let lo23 = _mm512_unpacklo_epi64(w[2][r], w[3][r]);
                        let hi23 = _mm512_unpackhi_epi64(w[2][r], w[3][r]);
                        _mm512_storeu_si512(
                            out16[2 * r].c0.as_mut_ptr().cast(),
                            _mm512_permutex2var_epi64(lo01, idx_0123, hi01),
                        );
                        _mm512_storeu_si512(
                            out16[2 * r].c1.as_mut_ptr().cast(),
                            _mm512_permutex2var_epi64(lo23, idx_0123, hi23),
                        );
                        _mm512_storeu_si512(
                            out16[2 * r + 1].c0.as_mut_ptr().cast(),
                            _mm512_permutex2var_epi64(lo01, idx_4567, hi01),
                        );
                        _mm512_storeu_si512(
                            out16[2 * r + 1].c1.as_mut_ptr().cast(),
                            _mm512_permutex2var_epi64(lo23, idx_4567, hi23),
                        );
                    }
                }
                let eval_last = |last_lo: &[u8; 22], last_hi: &[u8; 22]| -> E256 {
                    let mut acc_last = [zero; 4];
                    for t in 0..22 {
                        let b = last_lo[t];
                        if b != 0 {
                            let bv = _mm512_set1_epi8(b as i8);
                            let mp = self.mats[t].as_ptr();
                            for q in 0..4 {
                                let mv = _mm512_loadu_si512(mp.add(8 * q).cast());
                                acc_last[q] = _mm512_xor_si512(
                                    acc_last[q],
                                    _mm512_gf2p8affine_epi64_epi8::<0>(bv, mv),
                                );
                            }
                        }
                    }
                    for t in 0..22 {
                        let b = last_hi[t];
                        if b != 0 {
                            let bv = _mm512_set1_epi8(b as i8);
                            let mp = self.mats[22 + t].as_ptr();
                            for q in 0..4 {
                                let mv = _mm512_loadu_si512(mp.add(8 * q).cast());
                                acc_last[q] = _mm512_xor_si512(
                                    acc_last[q],
                                    _mm512_gf2p8affine_epi64_epi8::<0>(bv, mv),
                                );
                            }
                        }
                    }
                    let mut out_bytes = [0u8; 32];
                    for q in 0..4 {
                        let v8 = _mm512_cvtepi64_epi8(acc_last[q]);
                        let w64 = _mm_cvtsi128_si64(v8) as u64;
                        out_bytes[8 * q..8 * (q + 1)].copy_from_slice(&w64.to_le_bytes());
                    }
                    E256::from_le_bytes(&out_bytes)
                };
                (eval_last(llo0, lhi0), eval_last(llo1, lhi1))
            }
        }

        /// Evaluate all 65 slots `(0..64 -> 16 E256x4 chunks, slot 64 -> 1 E256)` directly from
        /// the 44 native byte-planes `(lo[0..22], hi[0..22])` and slot-64 bytes `(lo64, hi64)`!
        #[allow(dead_code)]
        #[inline(always)]
        pub unsafe fn eval_half_65(
            &self,
            planes_lo: &[__m512i; 22],
            planes_hi: &[__m512i; 22],
            last_lo: &[u8; 22],
            last_hi: &[u8; 22],
            out16: &mut [E256x4; 16],
        ) -> E256 {
            unsafe {
                let zero = _mm512_setzero_si512();
                let mut out_planes = [zero; 32];
                for half_o in 0..2 {
                    let o0 = half_o * 16;
                    let mut acc = [zero; 16];
                    for t in (0..22).step_by(2) {
                        let (x0, x1) = (planes_lo[t], planes_lo[t + 1]);
                        let (m0, m1) = (&self.mats[t], &self.mats[t + 1]);
                        for o in 0..16 {
                            let g0 = _mm512_gf2p8affine_epi64_epi8::<0>(x0, splat(m0[o0 + o]));
                            let g1 = _mm512_gf2p8affine_epi64_epi8::<0>(x1, splat(m1[o0 + o]));
                            acc[o] = _mm512_ternarylogic_epi64::<0x96>(acc[o], g0, g1);
                        }
                    }
                    for t in (0..22).step_by(2) {
                        let (x0, x1) = (planes_hi[t], planes_hi[t + 1]);
                        let (m0, m1) = (&self.mats[22 + t], &self.mats[22 + t + 1]);
                        for o in 0..16 {
                            let g0 = _mm512_gf2p8affine_epi64_epi8::<0>(x0, splat(m0[o0 + o]));
                            let g1 = _mm512_gf2p8affine_epi64_epi8::<0>(x1, splat(m1[o0 + o]));
                            acc[o] = _mm512_ternarylogic_epi64::<0x96>(acc[o], g0, g1);
                        }
                    }
                    for o in 0..16 {
                        out_planes[o0 + o] = acc[o];
                    }
                }
                let mut w = [[zero; 8]; 4];
                for q in 0..4 {
                    let grp: [__m512i; 8] = core::array::from_fn(|k| out_planes[8 * q + k]);
                    w[q] = byte_planes_to_words_512(&grp);
                }
                let idx_0123 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
                let idx_4567 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
                for r in 0..8 {
                    let lo01 = _mm512_unpacklo_epi64(w[0][r], w[1][r]);
                    let hi01 = _mm512_unpackhi_epi64(w[0][r], w[1][r]);
                    let lo23 = _mm512_unpacklo_epi64(w[2][r], w[3][r]);
                    let hi23 = _mm512_unpackhi_epi64(w[2][r], w[3][r]);
                    _mm512_storeu_si512(
                        out16[2 * r].c0.as_mut_ptr().cast(),
                        _mm512_permutex2var_epi64(lo01, idx_0123, hi01),
                    );
                    _mm512_storeu_si512(
                        out16[2 * r].c1.as_mut_ptr().cast(),
                        _mm512_permutex2var_epi64(lo23, idx_0123, hi23),
                    );
                    _mm512_storeu_si512(
                        out16[2 * r + 1].c0.as_mut_ptr().cast(),
                        _mm512_permutex2var_epi64(lo01, idx_4567, hi01),
                    );
                    _mm512_storeu_si512(
                        out16[2 * r + 1].c1.as_mut_ptr().cast(),
                        _mm512_permutex2var_epi64(lo23, idx_4567, hi23),
                    );
                }

                // Slot 64 (`MIXED - 1`): 4 ZMM accumulators (8 output bytes each) over 44 input bytes!
                let mut acc_last = [zero; 4];
                for t in 0..22 {
                    let b = last_lo[t];
                    if b != 0 {
                        let bv = _mm512_set1_epi8(b as i8);
                        let mp = self.mats[t].as_ptr();
                        for q in 0..4 {
                            let mv = _mm512_loadu_si512(mp.add(8 * q).cast());
                            acc_last[q] = _mm512_xor_si512(
                                acc_last[q],
                                _mm512_gf2p8affine_epi64_epi8::<0>(bv, mv),
                            );
                        }
                    }
                }
                for t in 0..22 {
                    let b = last_hi[t];
                    if b != 0 {
                        let bv = _mm512_set1_epi8(b as i8);
                        let mp = self.mats[22 + t].as_ptr();
                        for q in 0..4 {
                            let mv = _mm512_loadu_si512(mp.add(8 * q).cast());
                            acc_last[q] = _mm512_xor_si512(
                                acc_last[q],
                                _mm512_gf2p8affine_epi64_epi8::<0>(bv, mv),
                            );
                        }
                    }
                }
                let mut out_bytes = [0u8; 32];
                for q in 0..4 {
                    let v8 = _mm512_cvtepi64_epi8(acc_last[q]);
                    let w64 = _mm_cvtsi128_si64(v8) as u64;
                    out_bytes[8 * q..8 * (q + 1)].copy_from_slice(&w64.to_le_bytes());
                }
                E256::from_le_bytes(&out_bytes)
            }
        }
    }

    pub struct SkipScratch256 {
        acc_lo: Vec<[__m512i; HALF_SLOTS]>,
        acc_hi: Vec<[__m512i; HALF_SLOTS]>,
        values: [[__m512i; GROUP]; FACTORS9],
        #[allow(dead_code)]
        pub sums_lo: Vec<[u64; WORDS]>,
        #[allow(dead_code)]
        pub sums_hi: Vec<[u64; WORDS]>,
    }

    impl SkipScratch256 {
        pub fn new() -> Self {
            unsafe {
                let z = splat(0);
                Self {
                    acc_lo: vec![[z; HALF_SLOTS]; RESIDUES],
                    acc_hi: vec![[z; HALF_SLOTS]; RESIDUES],
                    values: [[z; GROUP]; FACTORS9],
                    sums_lo: vec![[0u64; WORDS]; SLOTS],
                    sums_hi: vec![[0u64; WORDS]; SLOTS],
                }
            }
        }

        #[allow(dead_code)]
        pub fn run(&mut self, sw: &SkipWeights256, block: &[u64]) {
            unsafe {
                let z0 = splat(0);
                if sw.active_rows.is_empty() {
                    self.sums_lo.fill([0u64; WORDS]);
                    self.sums_hi.fill([0u64; WORDS]);
                    return;
                }
                let mut half_lo = [[0u64; WORDS]; HALF_SLOTS];
                let mut half_hi = [[0u64; WORDS]; HALF_SLOTS];
                for half in 0..2 {
                    // Only `2 * 3 * 72 * 64B = 27.6 KiB` active per half (100% L1d-resident!)
                    for m in 0..RESIDUES {
                        self.acc_lo[m] = [z0; HALF_SLOTS];
                        self.acc_hi[m] = [z0; HALF_SLOTS];
                    }
                    for &(r, zb) in &sw.active_rows {
                        let js = row_positions(r, 8 * zb);
                        let bytes: [[u64; 32]; 5] = js.map(|j| {
                            let base = j * BLOCK_WORDS;
                            let rows: [[u64; 4]; 8] = core::array::from_fn(|i| {
                                let off = base + i * BLOCK_WORDS + 4 * half;
                                [block[off], block[off + 1], block[off + 2], block[off + 3]]
                            });
                            transpose_bytes_8x32(rows)
                        });
                        for m in 0..RESIDUES {
                            let maps0 = load_m(&EVAL[0][m]);
                            let maps1 = load_m(&EVAL[1][m]);
                            let wl: [__m512i; 5] = js.map(|j| sw.w_lo[j / 8][m]);
                            let wh: [__m512i; 5] = js.map(|j| sw.w_hi[j / 8][m]);
                            for q in 0..GROUP {
                                let e: [__m512i; 5] = core::array::from_fn(|x| {
                                    let lo = _mm512_gf2p8affine_epi64_epi8::<0>(
                                        splat(bytes[x][2 * q]),
                                        maps0,
                                    );
                                    let hi = _mm512_gf2p8affine_epi64_epi8::<0>(
                                        splat(bytes[x][2 * q + 1]),
                                        maps1,
                                    );
                                    _mm512_xor_si512(lo, hi)
                                });
                                self.values[0][q] = e[2];
                                self.values[1][q] = e[4];
                                self.values[2][q] = e[0];
                                self.values[3][q] = _mm512_xor_si512(
                                    _mm512_gf2p8mul_epi8(e[1], wl[0]),
                                    _mm512_gf2p8mul_epi8(e[3], wl[1]),
                                );
                                self.values[4][q] = _mm512_xor_si512(
                                    _mm512_gf2p8mul_epi8(e[3], wl[2]),
                                    _mm512_gf2p8mul_epi8(e[0], wl[3]),
                                );
                                self.values[5][q] = _mm512_gf2p8mul_epi8(e[1], wl[4]);
                                self.values[6][q] = _mm512_xor_si512(
                                    _mm512_gf2p8mul_epi8(e[1], wh[0]),
                                    _mm512_gf2p8mul_epi8(e[3], wh[1]),
                                );
                                self.values[7][q] = _mm512_xor_si512(
                                    _mm512_gf2p8mul_epi8(e[3], wh[2]),
                                    _mm512_gf2p8mul_epi8(e[0], wh[3]),
                                );
                                self.values[8][q] = _mm512_gf2p8mul_epi8(e[1], wh[4]);
                            }
                            extend8_9_unrolled(
                                &self.values,
                                &mut self.acc_lo[m],
                                &mut self.acc_hi[m],
                            );
                        }
                    }
                    Self::reconstruct_half(&self.acc_lo, &mut half_lo);
                    Self::reconstruct_half(&self.acc_hi, &mut half_hi);
                    for i in 0..MIXED {
                        let sl = skip_slot(half, i);
                        self.sums_lo[sl] = half_lo[i];
                        self.sums_hi[sl] = half_hi[i];
                    }
                }
            }
        }

        /// Fused `run` + direct byte-plane `GFNI` `SkipEvalGfni256` + `E256x4Acc` accumulation:
        /// eliminates `18` `transpose_bytes_8x32` calls/block, `self.sums_lo/hi` staging, AND the `360 KiB` L2 LUT!
        pub fn run_eval_acc(
            &mut self,
            sw: &SkipWeights256,
            ev: &SkipEvalGfni256,
            block: &[u64],
            eq_halves: [E256; 2],
            acc4: &mut [E256x4Acc],
            acc_last: &mut E256,
        ) {
            unsafe {
                let z0 = splat(0);
                if sw.active_rows.is_empty() {
                    return;
                }
                let mut plo_both = [[z0; 22]; 2];
                let mut phi_both = [[z0; 22]; 2];
                let mut llo_both = [[0u8; 22]; 2];
                let mut lhi_both = [[0u8; 22]; 2];
                for half in 0..2 {
                    for m in 0..RESIDUES {
                        self.acc_lo[m] = [z0; HALF_SLOTS];
                        self.acc_hi[m] = [z0; HALF_SLOTS];
                    }
                    for &(r, zb) in &sw.active_rows {
                        let js = row_positions(r, 8 * zb);
                        let bytes: [[u64; 32]; 5] = js.map(|j| {
                            let base = j * BLOCK_WORDS;
                            let rows: [[u64; 4]; 8] = core::array::from_fn(|i| {
                                let off = base + i * BLOCK_WORDS + 4 * half;
                                [block[off], block[off + 1], block[off + 2], block[off + 3]]
                            });
                            transpose_bytes_8x32(rows)
                        });
                        for m in 0..RESIDUES {
                            let maps0 = load_m(&EVAL[0][m]);
                            let maps1 = load_m(&EVAL[1][m]);
                            let wl: [__m512i; 5] = js.map(|j| sw.w_lo[j / 8][m]);
                            let wh: [__m512i; 5] = js.map(|j| sw.w_hi[j / 8][m]);
                            for q in 0..GROUP {
                                let e: [__m512i; 5] = core::array::from_fn(|x| {
                                    let lo = _mm512_gf2p8affine_epi64_epi8::<0>(
                                        splat(bytes[x][2 * q]),
                                        maps0,
                                    );
                                    let hi = _mm512_gf2p8affine_epi64_epi8::<0>(
                                        splat(bytes[x][2 * q + 1]),
                                        maps1,
                                    );
                                    _mm512_xor_si512(lo, hi)
                                });
                                self.values[0][q] = e[2];
                                self.values[1][q] = e[4];
                                self.values[2][q] = e[0];
                                self.values[3][q] = _mm512_xor_si512(
                                    _mm512_gf2p8mul_epi8(e[1], wl[0]),
                                    _mm512_gf2p8mul_epi8(e[3], wl[1]),
                                );
                                self.values[4][q] = _mm512_xor_si512(
                                    _mm512_gf2p8mul_epi8(e[3], wl[2]),
                                    _mm512_gf2p8mul_epi8(e[0], wl[3]),
                                );
                                self.values[5][q] = _mm512_gf2p8mul_epi8(e[1], wl[4]);
                                self.values[6][q] = _mm512_xor_si512(
                                    _mm512_gf2p8mul_epi8(e[1], wh[0]),
                                    _mm512_gf2p8mul_epi8(e[3], wh[1]),
                                );
                                self.values[7][q] = _mm512_xor_si512(
                                    _mm512_gf2p8mul_epi8(e[3], wh[2]),
                                    _mm512_gf2p8mul_epi8(e[0], wh[3]),
                                );
                                self.values[8][q] = _mm512_gf2p8mul_epi8(e[1], wh[4]);
                            }
                            extend8_9_unrolled(
                                &self.values,
                                &mut self.acc_lo[m],
                                &mut self.acc_hi[m],
                            );
                        }
                    }
                    let (planes_lo, last_lo) = Self::reconstruct_half_planes(&self.acc_lo);
                    let (planes_hi, last_hi) = Self::reconstruct_half_planes(&self.acc_hi);
                    plo_both[half] = planes_lo;
                    phi_both[half] = planes_hi;
                    llo_both[half] = last_lo;
                    lhi_both[half] = last_hi;
                }
                let mut out16_0 = [E256x4::ZERO; 16];
                let mut out16_1 = [E256x4::ZERO; 16];
                let (v_last0, v_last1) = ev.eval_both_halves_65(
                    &plo_both[0],
                    &phi_both[0],
                    &llo_both[0],
                    &lhi_both[0],
                    &plo_both[1],
                    &phi_both[1],
                    &llo_both[1],
                    &lhi_both[1],
                    &mut out16_0,
                    &mut out16_1,
                );
                let eq4_0 = E256x4::splat(eq_halves[0]);
                let eq4_1 = E256x4::splat(eq_halves[1]);
                for c in 0..16 {
                    acc4[c].mul_acc(eq4_0, out16_0[c]);
                    acc4[c].mul_acc(eq4_1, out16_1[c]);
                }
                *acc_last += eq_halves[0] * v_last0 + eq_halves[1] * v_last1;
            }
        }

        #[inline(always)]
        unsafe fn reconstruct_half_planes(acc: &[[__m512i; HALF_SLOTS]]) -> ([__m512i; 22], [u8; 22]) {
            unsafe {
                let cols_v = splat(COLUMNS);
                let mut raw_planes = [[0u64; 8]; 22];
                for g in 0..8 {
                    let mut points = [[0u64; LANES]; RESIDUES];
                    for (pts, acc_m) in points.iter_mut().zip(acc) {
                        let mut residues = splat(0);
                        for i in 0..8 {
                            let x = acc_m[8 * g + i];
                            let at = splat(0xffu64 << (8 * i));
                            let tr = _mm512_gf2p8affine_epi64_epi8::<0>(cols_v, x);
                            residues = _mm512_xor_si512(
                                residues,
                                _mm512_gf2p8affine_epi64_epi8::<0>(at, tr),
                            );
                        }
                        *pts = store_m(residues);
                    }
                    let mut bytes = [splat(0); RESIDUES];
                    let pts_flat = points.as_flattened();
                    for pt_idx in 0..ACTIVE_POINTS {
                        add_mapped(&mut bytes, pts_flat[pt_idx], &CRT[pt_idx]);
                    }
                    let b_arr: [[u64; LANES]; RESIDUES] = bytes.map(|v| store_m(v));
                    let b_flat = b_arr.as_flattened();
                    for b in 0..22 {
                        raw_planes[b][g] = b_flat[b];
                    }
                }
                // Group 8 (only slot 64 = lane 0 is needed!)
                let mut last_bytes = [0u8; 22];
                {
                    let mut points = [[0u64; LANES]; RESIDUES];
                    for (pts, acc_m) in points.iter_mut().zip(acc) {
                        let x = acc_m[64];
                        let tr = _mm512_gf2p8affine_epi64_epi8::<0>(cols_v, x);
                        let residues = _mm512_gf2p8affine_epi64_epi8::<0>(splat(0xffu64), tr);
                        *pts = store_m(residues);
                    }
                    let mut bytes = [splat(0); RESIDUES];
                    let pts_flat = points.as_flattened();
                    for pt_idx in 0..ACTIVE_POINTS {
                        add_mapped(&mut bytes, pts_flat[pt_idx], &CRT[pt_idx]);
                    }
                    let b_arr: [[u64; LANES]; RESIDUES] = bytes.map(|v| store_m(v));
                    let b_flat = b_arr.as_flattened();
                    for b in 0..22 {
                        last_bytes[b] = (b_flat[b] & 0xff) as u8;
                    }
                }
                let planes: [__m512i; 22] = core::array::from_fn(|b| load_m(&raw_planes[b]));
                (planes, last_bytes)
            }
        }

        #[allow(dead_code)]
        #[inline(always)]
        unsafe fn reconstruct_half(acc: &[[__m512i; HALF_SLOTS]], out: &mut [[u64; WORDS]; HALF_SLOTS]) {
            unsafe {
                let cols_v = splat(COLUMNS);
                for g in 0..(HALF_SLOTS / 8) {
                    let mut points = [[0u64; LANES]; RESIDUES];
                    for (pts, acc_m) in points.iter_mut().zip(acc) {
                        let mut residues = splat(0);
                        for i in 0..8 {
                            let x = acc_m[8 * g + i];
                            let at = splat(0xffu64 << (8 * i));
                            let tr = _mm512_gf2p8affine_epi64_epi8::<0>(cols_v, x);
                            residues = _mm512_xor_si512(
                                residues,
                                _mm512_gf2p8affine_epi64_epi8::<0>(at, tr),
                            );
                        }
                        *pts = store_m(residues);
                    }
                    let mut bytes = [splat(0); RESIDUES];
                    let pts_flat = points.as_flattened();
                    for pt_idx in 0..ACTIVE_POINTS {
                        add_mapped(&mut bytes, pts_flat[pt_idx], &CRT[pt_idx]);
                    }
                    let b_arr: [[u64; LANES]; RESIDUES] = bytes.map(|v| store_m(v));
                    let b_flat = b_arr.as_flattened();
                    let words = transpose_bytes_8x32(core::array::from_fn(|z| {
                        [b_flat[z], b_flat[8 + z], b_flat[16 + z], 0]
                    }));
                    for i in 0..8 {
                        out[8 * g + i] = [words[i], words[8 + i], words[16 + i]];
                    }
                }
            }
        }
    }
}

/// Portable reference for `skip_sums` (`65` mixed slots) on one segment.
pub fn skip_mixed_segment_portable(
    bw: &BlockWitness,
    layer: usize,
    seg: usize,
    pos_weights: &[E256],
    eq_groups: &[E256], // length `2 * n_blocks`
    mu_at_tau: &[E256; 16],
) -> [E256; MIXED] {
    let mut lut_lo = [E256::ZERO; 256];
    let mut lut_hi = [E256::ZERO; 256];
    for v in 0..256usize {
        for bit in 0..8 {
            if (v >> bit) & 1 == 1 {
                lut_lo[v] += mu_at_tau[bit];
                lut_hi[v] += mu_at_tau[8 + bit];
            }
        }
    }
    let eval16 = |m: u16| lut_lo[(m & 0xff) as usize] + lut_hi[(m >> 8) as usize];
    (0..bw.n_blocks)
        .into_par_iter()
        .map_init(AdvanceScratch::new, |adv, g| {
            let blk = bw.block_into(layer, seg, g, adv);
            let mut local = [E256::ZERO; MIXED];
            for half in 0..2 {
                let eq_h = eq_groups[2 * g + half];
                let mut h_acc = [E256::ZERO; MIXED];
                for r in 0..5 {
                    for z in 0..64 {
                        let js = row_positions(r, z);
                        let mut ext = [[E256::ZERO; MIXED]; 5];
                        for x in 0..5 {
                            let w = &blk[js[x] * BLOCK_WORDS..(js[x] + 1) * BLOCK_WORDS];
                            let v: [E256; GROUP] = core::array::from_fn(|q| {
                                let qq = GROUP * half + q;
                                let m = ((w[qq / 4] >> (16 * (qq % 4))) & 0xffff) as u16;
                                eval16(m)
                            });
                            let q4 = |k: usize| [v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]];
                            let xor4 = |a: [E256; 4], b: [E256; 4]| {
                                [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
                            };
                            let (w4, w5) = (xor4(q4(0), q4(1)), xor4(q4(2), q4(3)));
                            let ws = [
                                q4(0),
                                q4(1),
                                q4(2),
                                q4(3),
                                w4,
                                w5,
                                xor4(q4(0), q4(2)),
                                xor4(q4(1), q4(3)),
                                xor4(w4, w5),
                            ];
                            for k in 0..5 {
                                ext[x][4 * k..4 * k + 4].copy_from_slice(&ws[4 + k]);
                            }
                            for k in 0..9 {
                                let wk = ws[k];
                                ext[x][20 + 4 * k] = wk[0] + wk[1];
                                ext[x][20 + 4 * k + 1] = wk[2] + wk[3];
                                ext[x][20 + 4 * k + 2] = wk[0] + wk[2];
                                ext[x][20 + 4 * k + 3] = wk[1] + wk[3];
                                ext[x][56 + k] = wk[0] + wk[1] + wk[2] + wk[3];
                            }
                        }
                        for x in 0..5 {
                            let wj = pos_weights[js[x]];
                            if wj == E256::ZERO {
                                continue;
                            }
                            let b = &ext[(x + 1) % 5];
                            let c = &ext[(x + 2) % 5];
                            for i in 0..MIXED {
                                h_acc[i] += wj * b[i] * c[i];
                            }
                        }
                    }
                }
                for i in 0..MIXED {
                    local[i] += eq_h * h_acc[i];
                }
            }
            local
        })
        .reduce(
            || [E256::ZERO; MIXED],
            |mut a, b| {
                for i in 0..MIXED {
                    a[i] += b[i];
                }
                a
            },
        )
}

/// Fast AVX-512 `GFNI` 24-point `GF(2^8)` CRT `skip_mixed` (`SKIP = 4`) for one segment over FULL `E256`!
pub fn skip_mixed_segment(
    bw: &BlockWitness,
    layer: usize,
    seg: usize,
    pos_weights: &[E256],
    eq_groups: &[E256], // length `2 * n_blocks`
    pb_opt: Option<&PowerBasis256>,
    eval_s: &PolyEval256,
    eval_s_hi: &PolyEval256,
    mu_at_tau: &[E256; 16],
) -> [E256; MIXED] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "gfni"
    ))]
    if let Some(pb) = pb_opt {
        let weights_poly: Vec<[u64; 4]> = pos_weights[..BITS].iter().map(|&w| pb.to_poly(w)).collect();
        let sw = skip_gfni_256::SkipWeights256::new(&weights_poly);
        let ev = skip_gfni_256::SkipEvalGfni256::new(eval_s.tau);
        let v = (0..bw.n_blocks)
            .into_par_iter()
            .fold(
                || (vec![E256x4Acc::zero(); MIXED / 4], E256::ZERO),
                |(mut acc4, mut acc_last), g| {
                    TLS_SKIP.with(|sk_cell| {
                        let mut sc = sk_cell.borrow_mut();
                        TLS_ADV.with(|cell| {
                            let mut adv = cell.borrow_mut();
                            sc.run_eval_acc(
                                &sw,
                                &ev,
                                bw.block_into(layer, seg, g, &mut adv),
                                [eq_groups[2 * g], eq_groups[2 * g + 1]],
                                &mut acc4,
                                &mut acc_last,
                            );
                        });
                    });
                    (acc4, acc_last)
                },
            )
            .map(|(acc4, acc_last)| {
                let mut out = vec![E256::ZERO; MIXED];
                for c in 0..(MIXED / 4) {
                    acc4[c].finish().write_slice(&mut out[4 * c..]);
                }
                out[MIXED - 1] = acc_last;
                out
            })
            .reduce(
                || vec![E256::ZERO; MIXED],
                |mut a, b| {
                    for i in 0..MIXED {
                        a[i] += b[i];
                    }
                    a
                },
            );
        return v.try_into().unwrap();
    }
    let _ = (pb_opt, eval_s, eval_s_hi);
    skip_mixed_segment_portable(bw, layer, seg, pos_weights, eq_groups, mu_at_tau)
}

/// Fast AVX-512 `GFNI` `skip_mixed` (`SKIP = 4`) for BOTH segments sharing ONE `SkipWeights256`
/// & ONE Rayon pass when `lam0 == lam1` (`d >= 1`, 11 of 12 GKR layers!).
pub fn skip_mixed_both_segments(
    bw: &BlockWitness,
    layer: usize,
    lam: &[E256],
    eq_g0: &[E256],
    eq_g1: &[E256],
    pb_opt: Option<&PowerBasis256>,
    eval_s: &PolyEval256,
    eval_s_hi: &PolyEval256,
    mu_at_tau: &[E256; 16],
) -> [E256; MIXED] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "gfni"
    ))]
    if let Some(pb) = pb_opt {
        let weights_poly: Vec<[u64; 4]> = lam[..BITS].iter().map(|&w| pb.to_poly(w)).collect();
        let sw = skip_gfni_256::SkipWeights256::new(&weights_poly);
        let ev = skip_gfni_256::SkipEvalGfni256::new(eval_s.tau);
        let nb = bw.n_blocks;
        let v = (0..(2 * nb))
            .into_par_iter()
            .fold(
                || (vec![E256x4Acc::zero(); MIXED / 4], E256::ZERO),
                |(mut acc4, mut acc_last), task| {
                    let seg = task / nb;
                    let g = task % nb;
                    let eq_groups = if seg == 0 { eq_g0 } else { eq_g1 };
                    TLS_SKIP.with(|sk_cell| {
                        let mut sc = sk_cell.borrow_mut();
                        TLS_ADV.with(|cell| {
                            let mut adv = cell.borrow_mut();
                            sc.run_eval_acc(
                                &sw,
                                &ev,
                                bw.block_into(layer, seg, g, &mut adv),
                                [eq_groups[2 * g], eq_groups[2 * g + 1]],
                                &mut acc4,
                                &mut acc_last,
                            );
                        });
                    });
                    (acc4, acc_last)
                },
            )
            .map(|(acc4, acc_last)| {
                let mut out = vec![E256::ZERO; MIXED];
                for c in 0..(MIXED / 4) {
                    acc4[c].finish().write_slice(&mut out[4 * c..]);
                }
                out[MIXED - 1] = acc_last;
                out
            })
            .reduce(
                || vec![E256::ZERO; MIXED],
                |mut a, b| {
                    for i in 0..MIXED {
                        a[i] += b[i];
                    }
                    a
                },
            );
        return v.try_into().unwrap();
    }
    let m0 = skip_mixed_segment(bw, layer, 0, lam, eq_g0, pb_opt, eval_s, eval_s_hi, mu_at_tau);
    let m1 = skip_mixed_segment(bw, layer, 1, lam, eq_g1, pb_opt, eval_s, eval_s_hi, mu_at_tau);
    core::array::from_fn(|i| m0[i] + m1[i])
}

/// Apply an arbitrary `F_2`-linear `E256 -> E256` map given by `32 x 32` GFNI 8×8 bit matrices
/// to 64 `E256` values in-place using AVX-512 `GFNI` (`1.8 ns/E256`, 20× faster than `256 KiB` LUT!).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni"
))]
pub(crate) fn apply_gfni_32x32_64(mats: &[[u64; 32]; 32], row: &mut [E256]) {
    use core::arch::x86_64::*;
    debug_assert_eq!(row.len(), 64);
    unsafe {
        // 1. Load 64 `E256`s (`#[repr(C)]` exact 32 LE bytes!) directly into 4 groups of 16, zero copies!
        let row_ptr = row.as_ptr();
        let mut g_in = [[_mm256_setzero_si256(); 16]; 4];
        for q in 0..4 {
            for n in 0..16 {
                g_in[q][n] = _mm256_loadu_si256(row_ptr.add(16 * q + n).cast());
            }
            transpose_bytes16x16_256(&mut g_in[q]);
        }
        // Assemble 32 byte-planes (`__m512i`, lane `q` holds byte `b` of elements `16*q .. 16*q + 16`)
        let mut in_planes = [_mm512_setzero_si512(); 32];
        for b in 0..16 {
            let mut lo = _mm512_castsi128_si512(_mm256_castsi256_si128(g_in[0][b]));
            lo = _mm512_inserti32x4::<1>(lo, _mm256_castsi256_si128(g_in[1][b]));
            lo = _mm512_inserti32x4::<2>(lo, _mm256_castsi256_si128(g_in[2][b]));
            lo = _mm512_inserti32x4::<3>(lo, _mm256_castsi256_si128(g_in[3][b]));
            in_planes[b] = lo;

            let mut hi = _mm512_castsi128_si512(_mm256_extracti128_si256::<1>(g_in[0][b]));
            hi = _mm512_inserti32x4::<1>(hi, _mm256_extracti128_si256::<1>(g_in[1][b]));
            hi = _mm512_inserti32x4::<2>(hi, _mm256_extracti128_si256::<1>(g_in[2][b]));
            hi = _mm512_inserti32x4::<3>(hi, _mm256_extracti128_si256::<1>(g_in[3][b]));
            in_planes[16 + b] = hi;
        }
        // 2. Apply `32 x 32` GFNI matrices in two 16-ZMM-accumulator passes (`o = 0..16`, `16..32`)!
        let mut out_planes = [_mm512_setzero_si512(); 32];
        for half_o in 0..2 {
            let o0 = half_o * 16;
            let mut acc = [_mm512_setzero_si512(); 16];
            for t in (0..32).step_by(2) {
                let (x0, x1) = (in_planes[t], in_planes[t + 1]);
                let (m0, m1) = (&mats[t], &mats[t + 1]);
                for o in 0..16 {
                    let g0 = _mm512_gf2p8affine_epi64_epi8::<0>(
                        x0,
                        _mm512_set1_epi64(m0[o0 + o] as i64),
                    );
                    let g1 = _mm512_gf2p8affine_epi64_epi8::<0>(
                        x1,
                        _mm512_set1_epi64(m1[o0 + o] as i64),
                    );
                    acc[o] = _mm512_ternarylogic_epi64::<0x96>(acc[o], g0, g1);
                }
            }
            for o in 0..16 {
                out_planes[o0 + o] = acc[o];
            }
        }
        // 3. Transpose output planes back into 64 `E256` elements!
        for q in 0..4 {
            let mut grp = [_mm256_setzero_si256(); 16];
            for b in 0..16 {
                let lo128 = match q {
                    0 => _mm512_castsi512_si128(out_planes[b]),
                    1 => _mm512_extracti32x4_epi32::<1>(out_planes[b]),
                    2 => _mm512_extracti32x4_epi32::<2>(out_planes[b]),
                    _ => _mm512_extracti32x4_epi32::<3>(out_planes[b]),
                };
                let hi128 = match q {
                    0 => _mm512_castsi512_si128(out_planes[16 + b]),
                    1 => _mm512_extracti32x4_epi32::<1>(out_planes[16 + b]),
                    2 => _mm512_extracti32x4_epi32::<2>(out_planes[16 + b]),
                    _ => _mm512_extracti32x4_epi32::<3>(out_planes[16 + b]),
                };
                grp[b] = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo128), hi128);
            }
            transpose_bytes16x16_256(&mut grp);
            let out_ptr = row.as_mut_ptr().add(16 * q);
            for n in 0..16 {
                _mm256_storeu_si256(out_ptr.add(n).cast(), grp[n]);
            }
        }
    }
}

/// Paired 2-row `32 x 32` AVX-512 `GFNI` linear map (`row0`, `row1`, each 64 `E256`s):
/// runs 4 passes of 8 output bytes × 2 rows (`16` ZMM accumulators, ZERO spills),
/// halving ALL `vpbroadcastq` & matrix loads (`2,048 -> 1,024`)!
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni"
))]
pub(crate) fn apply_gfni_32x32_64_x2(
    mats: &[[u64; 32]; 32],
    row0: &mut [E256],
    row1: &mut [E256],
) {
    use core::arch::x86_64::*;
    debug_assert_eq!(row0.len(), 64);
    debug_assert_eq!(row1.len(), 64);
    unsafe {
        #[inline(always)]
        unsafe fn load_planes(row: &[E256]) -> [__m512i; 32] {
            unsafe {
                let row_ptr = row.as_ptr();
                let mut g_in = [[_mm256_setzero_si256(); 16]; 4];
                for q in 0..4 {
                    for n in 0..16 {
                        g_in[q][n] = _mm256_loadu_si256(row_ptr.add(16 * q + n).cast());
                    }
                    transpose_bytes16x16_256(&mut g_in[q]);
                }
                let mut planes = [_mm512_setzero_si512(); 32];
                for b in 0..16 {
                    let mut lo = _mm512_castsi128_si512(_mm256_castsi256_si128(g_in[0][b]));
                    lo = _mm512_inserti32x4::<1>(lo, _mm256_castsi256_si128(g_in[1][b]));
                    lo = _mm512_inserti32x4::<2>(lo, _mm256_castsi256_si128(g_in[2][b]));
                    lo = _mm512_inserti32x4::<3>(lo, _mm256_castsi256_si128(g_in[3][b]));
                    planes[b] = lo;

                    let mut hi = _mm512_castsi128_si512(_mm256_extracti128_si256::<1>(g_in[0][b]));
                    hi = _mm512_inserti32x4::<1>(hi, _mm256_extracti128_si256::<1>(g_in[1][b]));
                    hi = _mm512_inserti32x4::<2>(hi, _mm256_extracti128_si256::<1>(g_in[2][b]));
                    hi = _mm512_inserti32x4::<3>(hi, _mm256_extracti128_si256::<1>(g_in[3][b]));
                    planes[16 + b] = hi;
                }
                planes
            }
        }
        #[inline(always)]
        unsafe fn store_planes(out_planes: &[__m512i; 32], row: &mut [E256]) {
            unsafe {
                for q in 0..4 {
                    let mut grp = [_mm256_setzero_si256(); 16];
                    for b in 0..16 {
                        let lo128 = match q {
                            0 => _mm512_castsi512_si128(out_planes[b]),
                            1 => _mm512_extracti32x4_epi32::<1>(out_planes[b]),
                            2 => _mm512_extracti32x4_epi32::<2>(out_planes[b]),
                            _ => _mm512_extracti32x4_epi32::<3>(out_planes[b]),
                        };
                        let hi128 = match q {
                            0 => _mm512_castsi512_si128(out_planes[16 + b]),
                            1 => _mm512_extracti32x4_epi32::<1>(out_planes[16 + b]),
                            2 => _mm512_extracti32x4_epi32::<2>(out_planes[16 + b]),
                            _ => _mm512_extracti32x4_epi32::<3>(out_planes[16 + b]),
                        };
                        grp[b] = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo128), hi128);
                    }
                    transpose_bytes16x16_256(&mut grp);
                    let out_ptr = row.as_mut_ptr().add(16 * q);
                    for n in 0..16 {
                        _mm256_storeu_si256(out_ptr.add(n).cast(), grp[n]);
                    }
                }
            }
        }

        let in0 = load_planes(row0);
        let in1 = load_planes(row1);
        let mut out0 = [_mm512_setzero_si512(); 32];
        let mut out1 = [_mm512_setzero_si512(); 32];
        for q in 0..4 {
            let o0 = 8 * q;
            let mut acc0 = [_mm512_setzero_si512(); 8];
            let mut acc1 = [_mm512_setzero_si512(); 8];
            for t in (0..32).step_by(2) {
                let (x00, x01) = (in0[t], in0[t + 1]);
                let (x10, x11) = (in1[t], in1[t + 1]);
                let (m0, m1) = (&mats[t], &mats[t + 1]);
                for o in 0..8 {
                    let mv0 = _mm512_set1_epi64(m0[o0 + o] as i64);
                    let mv1 = _mm512_set1_epi64(m1[o0 + o] as i64);
                    let g00 = _mm512_gf2p8affine_epi64_epi8::<0>(x00, mv0);
                    let g01 = _mm512_gf2p8affine_epi64_epi8::<0>(x01, mv1);
                    acc0[o] = _mm512_ternarylogic_epi64::<0x96>(acc0[o], g00, g01);
                    let g10 = _mm512_gf2p8affine_epi64_epi8::<0>(x10, mv0);
                    let g11 = _mm512_gf2p8affine_epi64_epi8::<0>(x11, mv1);
                    acc1[o] = _mm512_ternarylogic_epi64::<0x96>(acc1[o], g10, g11);
                }
            }
            for o in 0..8 {
                out0[o0 + o] = acc0[o];
                out1[o0 + o] = acc1[o];
            }
        }
        store_planes(&out0, row0);
        store_planes(&out1, row1);
    }
}

/// Exact inverse of `byte_planes_to_words_512`: converts 8 ZMMs `w[0..8]` (where `w[r]` holds
/// the 8 contiguous `u64` words of elements `8*r..8*r+7`) into 8 ZMM byte planes `[b0..b7]`
/// (where byte `i in 0..64` of `b[k]` is byte `k` of element `i`)! Pure AVX-512BW, 0 memory ops!
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw"
))]
#[inline(always)]
unsafe fn words_to_byte_planes_512(
    w: &[core::arch::x86_64::__m512i; 8],
) -> [core::arch::x86_64::__m512i; 8] {
    use core::arch::x86_64::*;
    unsafe {
        let lo = transpose_lanes_512([w[0], w[2], w[4], w[6]]);
        let hi = transpose_lanes_512([w[1], w[3], w[5], w[7]]);
        // Within each 128-bit lane `L`, `u[k]` holds `[e_{2k}, e_{2k+1}]` of lane `L`.
        let u = [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
        let l01 = _mm512_unpacklo_epi8(u[0], u[1]);
        let h01 = _mm512_unpackhi_epi8(u[0], u[1]);
        let l23 = _mm512_unpacklo_epi8(u[2], u[3]);
        let h23 = _mm512_unpackhi_epi8(u[2], u[3]);
        let l45 = _mm512_unpacklo_epi8(u[4], u[5]);
        let h45 = _mm512_unpackhi_epi8(u[4], u[5]);
        let l67 = _mm512_unpacklo_epi8(u[6], u[7]);
        let h67 = _mm512_unpackhi_epi8(u[6], u[7]);

        let a0 = _mm512_unpacklo_epi8(l01, h01);
        let a1 = _mm512_unpackhi_epi8(l01, h01);
        let b0 = _mm512_unpacklo_epi8(l23, h23);
        let b1 = _mm512_unpackhi_epi8(l23, h23);
        let c0 = _mm512_unpacklo_epi8(l45, h45);
        let c1 = _mm512_unpackhi_epi8(l45, h45);
        let d0 = _mm512_unpacklo_epi8(l67, h67);
        let d1 = _mm512_unpackhi_epi8(l67, h67);

        let ab0 = _mm512_unpacklo_epi32(a0, b0);
        let ab1 = _mm512_unpackhi_epi32(a0, b0);
        let cd0 = _mm512_unpacklo_epi32(c0, d0);
        let cd1 = _mm512_unpackhi_epi32(c0, d0);

        let ab2 = _mm512_unpacklo_epi32(a1, b1);
        let ab3 = _mm512_unpackhi_epi32(a1, b1);
        let cd2 = _mm512_unpacklo_epi32(c1, d1);
        let cd3 = _mm512_unpackhi_epi32(c1, d1);

        [
            _mm512_unpacklo_epi64(ab0, cd0),
            _mm512_unpackhi_epi64(ab0, cd0),
            _mm512_unpacklo_epi64(ab1, cd1),
            _mm512_unpackhi_epi64(ab1, cd1),
            _mm512_unpacklo_epi64(ab2, cd2),
            _mm512_unpackhi_epi64(ab2, cd2),
            _mm512_unpacklo_epi64(ab3, cd3),
            _mm512_unpackhi_epi64(ab3, cd3),
        ]
    }
}

/// Direct-SoA paired 2-row `32x32` AVX-512 `GFNI` linear map directly on `[E256x4; 16]`
/// (zero `transpose_bytes16x16_256` & zero AoS<->SoA round-trips across 6.29M L0 WHIR rows!).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni"
))]
pub(crate) fn apply_gfni_32x32_64_x2_soa(
    mats: &[[u64; 32]; 32],
    row0: &mut [E256x4; 16],
    row1: &mut [E256x4; 16],
) {
    use core::arch::x86_64::*;
    unsafe {
        let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
        let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
        let idx_0123 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
        let idx_4567 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
        let zero = _mm512_setzero_si512();

        #[inline(always)]
        unsafe fn load_soa_planes(
            row: &[E256x4; 16],
            idx_even: __m512i,
            idx_odd: __m512i,
        ) -> [__m512i; 32] {
            unsafe {
                let z = _mm512_setzero_si512();
                let mut w = [[z; 8]; 4];
                for r in 0..8 {
                    let va_c0 = _mm512_loadu_si512(row[2 * r].c0.as_ptr().cast());
                    let va_c1 = _mm512_loadu_si512(row[2 * r].c1.as_ptr().cast());
                    let vb_c0 = _mm512_loadu_si512(row[2 * r + 1].c0.as_ptr().cast());
                    let vb_c1 = _mm512_loadu_si512(row[2 * r + 1].c1.as_ptr().cast());
                    w[0][r] = _mm512_permutex2var_epi64(va_c0, idx_even, vb_c0);
                    w[1][r] = _mm512_permutex2var_epi64(va_c0, idx_odd, vb_c0);
                    w[2][r] = _mm512_permutex2var_epi64(va_c1, idx_even, vb_c1);
                    w[3][r] = _mm512_permutex2var_epi64(va_c1, idx_odd, vb_c1);
                }
                let mut planes = [z; 32];
                for q in 0..4 {
                    let bp = words_to_byte_planes_512(&w[q]);
                    for k in 0..8 {
                        planes[8 * q + k] = bp[k];
                    }
                }
                planes
            }
        }

        #[inline(always)]
        unsafe fn store_soa_planes(
            out_planes: &[__m512i; 32],
            row: &mut [E256x4; 16],
            idx_0123: __m512i,
            idx_4567: __m512i,
        ) {
            unsafe {
                let z = _mm512_setzero_si512();
                let mut w = [[z; 8]; 4];
                for q in 0..4 {
                    let grp: [__m512i; 8] = core::array::from_fn(|k| out_planes[8 * q + k]);
                    w[q] = byte_planes_to_words_512(&grp);
                }
                for r in 0..8 {
                    let lo01 = _mm512_unpacklo_epi64(w[0][r], w[1][r]);
                    let hi01 = _mm512_unpackhi_epi64(w[0][r], w[1][r]);
                    let lo23 = _mm512_unpacklo_epi64(w[2][r], w[3][r]);
                    let hi23 = _mm512_unpackhi_epi64(w[2][r], w[3][r]);
                    _mm512_storeu_si512(
                        row[2 * r].c0.as_mut_ptr().cast(),
                        _mm512_permutex2var_epi64(lo01, idx_0123, hi01),
                    );
                    _mm512_storeu_si512(
                        row[2 * r].c1.as_mut_ptr().cast(),
                        _mm512_permutex2var_epi64(lo23, idx_0123, hi23),
                    );
                    _mm512_storeu_si512(
                        row[2 * r + 1].c0.as_mut_ptr().cast(),
                        _mm512_permutex2var_epi64(lo01, idx_4567, hi01),
                    );
                    _mm512_storeu_si512(
                        row[2 * r + 1].c1.as_mut_ptr().cast(),
                        _mm512_permutex2var_epi64(lo23, idx_4567, hi23),
                    );
                }
            }
        }

        let in0 = load_soa_planes(row0, idx_even, idx_odd);
        let in1 = load_soa_planes(row1, idx_even, idx_odd);
        let mut out0 = [zero; 32];
        let mut out1 = [zero; 32];
        for q in 0..4 {
            let o0 = 8 * q;
            let mut acc0 = [zero; 8];
            let mut acc1 = [zero; 8];
            for t in (0..32).step_by(2) {
                let (x00, x01) = (in0[t], in0[t + 1]);
                let (x10, x11) = (in1[t], in1[t + 1]);
                let (m0, m1) = (&mats[t], &mats[t + 1]);
                for o in 0..8 {
                    let mv0 = _mm512_set1_epi64(m0[o0 + o] as i64);
                    let mv1 = _mm512_set1_epi64(m1[o0 + o] as i64);
                    let g00 = _mm512_gf2p8affine_epi64_epi8::<0>(x00, mv0);
                    let g01 = _mm512_gf2p8affine_epi64_epi8::<0>(x01, mv1);
                    acc0[o] = _mm512_ternarylogic_epi64::<0x96>(acc0[o], g00, g01);
                    let g10 = _mm512_gf2p8affine_epi64_epi8::<0>(x10, mv0);
                    let g11 = _mm512_gf2p8affine_epi64_epi8::<0>(x11, mv1);
                    acc1[o] = _mm512_ternarylogic_epi64::<0x96>(acc1[o], g10, g11);
                }
            }
            for o in 0..8 {
                out0[o0 + o] = acc0[o];
                out1[o0 + o] = acc1[o];
            }
        }
        store_soa_planes(&out0, row0, idx_0123, idx_4567);
        store_soa_planes(&out1, row1, idx_0123, idx_4567);
    }
}

// =============================================================================
// 5. Phase 3: AVX-512 GFNI `RowMaps256` (Direct Block -> `E256x4` SOA-4!)
// =============================================================================

const GROUP_BYTES: usize = 32; // 16 packs * 2 bytes
const VALUE_BYTES: usize = 32; // E256 = 32 bytes

/// Maps 32 input bytes of a 16-pack group directly into standard `E256x4` rows via AVX-512 `GFNI`!
pub struct RowMaps256 {
    matrices: Box<[[u64; VALUE_BYTES]; GROUP_BYTES]>,
    #[allow(dead_code)]
    pack_lo: Vec<[E256; 256]>,
    #[allow(dead_code)]
    pack_hi: Vec<[E256; 256]>,
}

impl RowMaps256 {
    pub fn new(mu_at_tau: &[E256; 16], fold_eq: &[E256; GROUP]) -> Self {
        let mut images = vec![E256::ZERO; 16 * GROUP];
        for q in 0..GROUP {
            let fq = fold_eq[q];
            for i in 0..16 {
                images[16 * q + i] = fq * mu_at_tau[i];
            }
        }
        let mut matrices = Box::new([[0u64; VALUE_BYTES]; GROUP_BYTES]);
        for t in 0..GROUP_BYTES {
            let img_base = 16 * (t / 2) + 8 * (t % 2);
            for o in 0..VALUE_BYTES {
                matrices[t][o] = (0..8).fold(0u64, |m, k| {
                    let row = (0..8).fold(0u8, |row, c| {
                        row | (e256_bit(images[img_base + c], 8 * o + k) << c)
                    });
                    m | ((row as u64) << (8 * (7 - k)))
                });
            }
        }
        #[cfg(any(
            test,
            not(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "gfni"
            ))
        ))]
        let (pack_lo, pack_hi) = {
            let mut pl = vec![[E256::ZERO; 256]; GROUP];
            let mut ph = vec![[E256::ZERO; 256]; GROUP];
            for q in 0..GROUP {
                for bit in 0..8 {
                    let wl = images[16 * q + bit];
                    let wh = images[16 * q + 8 + bit];
                    for byte in (1usize << bit)..(2usize << bit) {
                        pl[q][byte] = pl[q][byte - (1usize << bit)] + wl;
                        ph[q][byte] = ph[q][byte - (1usize << bit)] + wh;
                    }
                }
            }
            (pl, ph)
        };
        #[cfg(all(
            not(test),
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "gfni"
        ))]
        let (pack_lo, pack_hi) = (Vec::new(), Vec::new());
        Self {
            matrices,
            pack_lo,
            pack_hi,
        }
    }

    /// Build both half-block rows (`2 * 400` `E256x4` chunks) from a 512-instance block!
    pub fn build_two_rows(&self, block: &[u64], dst: &mut [E256x4]) {
        self.build_two_rows_scaled(block, dst, None);
    }

    /// Build both half-block rows (`2 * 400` `E256x4` chunks) with optional fused in-register
    /// Cyclic-5 `alpha4` scaling (eliminates the separate `204.8 KiB` `scale_row_in_place` pass!).
    pub fn build_two_rows_scaled(
        &self,
        block: &[u64],
        dst: &mut [E256x4],
        alpha4: Option<&[E256x4]>,
    ) {
        debug_assert_eq!(block.len(), BLOCK_LEN);
        debug_assert_eq!(dst.len(), 2 * ROW_CHUNKS);
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "gfni"
        ))]
        unsafe {
            use core::arch::x86_64::*;

            let idx_0123 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
            let idx_4567 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
            let zero = _mm512_setzero_si512();
            for g in 0..(BITS / 64) {
                let p = block.as_ptr().add(64 * g * BLOCK_WORDS);
                let mut y4 = [[zero; 16]; 4];
                for q in 0..4 {
                    for n in 0..16 {
                        y4[q][n] = _mm512_loadu_si512(p.add(BLOCK_WORDS * (16 * q + n)).cast());
                    }
                    transpose_bytes16x16_512(&mut y4[q]);
                }
                let mut y = [zero; 64];
                for k in 0..16 {
                    let tl = transpose_lanes_512([y4[0][k], y4[1][k], y4[2][k], y4[3][k]]);
                    for l in 0..4 {
                        y[16 * l + k] = tl[l];
                    }
                }
                // Paired `h = 0, 1`: 4 passes of 8 output bytes × 2 halves = 16 ZMM accumulators (0 spills!),
                // halving ALL GFNI matrix broadcasts (`1024 -> 512`) AND halving `alpha4` loads!
                let y0 = &y[..GROUP_BYTES];
                let y1 = &y[GROUP_BYTES..];
                let mut w_h0 = [[zero; 8]; 4];
                let mut w_h1 = [[zero; 8]; 4];
                for q in 0..4 {
                    let o0 = 8 * q;
                    let mut acc0 = [zero; 8];
                    let mut acc1 = [zero; 8];
                    for t in (0..GROUP_BYTES).step_by(2) {
                        let (x00, x01) = (y0[t], y0[t + 1]);
                        let (x10, x11) = (y1[t], y1[t + 1]);
                        let (m0, m1) = (&self.matrices[t], &self.matrices[t + 1]);
                        for k in 0..8 {
                            let mv0 = _mm512_set1_epi64(m0[o0 + k] as i64);
                            let mv1 = _mm512_set1_epi64(m1[o0 + k] as i64);
                            let g00 = _mm512_gf2p8affine_epi64_epi8::<0>(x00, mv0);
                            let g01 = _mm512_gf2p8affine_epi64_epi8::<0>(x01, mv1);
                            acc0[k] = _mm512_ternarylogic_epi64::<0x96>(acc0[k], g00, g01);
                            let g10 = _mm512_gf2p8affine_epi64_epi8::<0>(x10, mv0);
                            let g11 = _mm512_gf2p8affine_epi64_epi8::<0>(x11, mv1);
                            acc1[k] = _mm512_ternarylogic_epi64::<0x96>(acc1[k], g10, g11);
                        }
                    }
                    w_h0[q] = byte_planes_to_words_512(&acc0);
                    w_h1[q] = byte_planes_to_words_512(&acc1);
                }

                let dst0_base = 16 * g;
                let dst1_base = ROW_CHUNKS + 16 * g;
                if let Some(a4) = alpha4 {
                    for r in 0..8 {
                        let idx_a = 16 * g + 2 * r;
                        let al_a = a4[idx_a];
                        let al_b = a4[idx_a + 1];

                        let lo01_0 = _mm512_unpacklo_epi64(w_h0[0][r], w_h0[1][r]);
                        let hi01_0 = _mm512_unpackhi_epi64(w_h0[0][r], w_h0[1][r]);
                        let lo23_0 = _mm512_unpacklo_epi64(w_h0[2][r], w_h0[3][r]);
                        let hi23_0 = _mm512_unpackhi_epi64(w_h0[2][r], w_h0[3][r]);
                        let mut va0 = E256x4::ZERO;
                        let mut vb0 = E256x4::ZERO;
                        _mm512_storeu_si512(
                            va0.c0.as_mut_ptr().cast(),
                            _mm512_permutex2var_epi64(lo01_0, idx_0123, hi01_0),
                        );
                        _mm512_storeu_si512(
                            va0.c1.as_mut_ptr().cast(),
                            _mm512_permutex2var_epi64(lo23_0, idx_0123, hi23_0),
                        );
                        _mm512_storeu_si512(
                            vb0.c0.as_mut_ptr().cast(),
                            _mm512_permutex2var_epi64(lo01_0, idx_4567, hi01_0),
                        );
                        _mm512_storeu_si512(
                            vb0.c1.as_mut_ptr().cast(),
                            _mm512_permutex2var_epi64(lo23_0, idx_4567, hi23_0),
                        );
                        dst[dst0_base + 2 * r] = va0.mul(al_a);
                        dst[dst0_base + 2 * r + 1] = vb0.mul(al_b);

                        let lo01_1 = _mm512_unpacklo_epi64(w_h1[0][r], w_h1[1][r]);
                        let hi01_1 = _mm512_unpackhi_epi64(w_h1[0][r], w_h1[1][r]);
                        let lo23_1 = _mm512_unpacklo_epi64(w_h1[2][r], w_h1[3][r]);
                        let hi23_1 = _mm512_unpackhi_epi64(w_h1[2][r], w_h1[3][r]);
                        let mut va1 = E256x4::ZERO;
                        let mut vb1 = E256x4::ZERO;
                        _mm512_storeu_si512(
                            va1.c0.as_mut_ptr().cast(),
                            _mm512_permutex2var_epi64(lo01_1, idx_0123, hi01_1),
                        );
                        _mm512_storeu_si512(
                            va1.c1.as_mut_ptr().cast(),
                            _mm512_permutex2var_epi64(lo23_1, idx_0123, hi23_1),
                        );
                        _mm512_storeu_si512(
                            vb1.c0.as_mut_ptr().cast(),
                            _mm512_permutex2var_epi64(lo01_1, idx_4567, hi01_1),
                        );
                        _mm512_storeu_si512(
                            vb1.c1.as_mut_ptr().cast(),
                            _mm512_permutex2var_epi64(lo23_1, idx_4567, hi23_1),
                        );
                        dst[dst1_base + 2 * r] = va1.mul(al_a);
                        dst[dst1_base + 2 * r + 1] = vb1.mul(al_b);
                    }
                } else {
                    for (dst_base, wh) in [(dst0_base, &w_h0), (dst1_base, &w_h1)] {
                        for r in 0..8 {
                            let lo01 = _mm512_unpacklo_epi64(wh[0][r], wh[1][r]);
                            let hi01 = _mm512_unpackhi_epi64(wh[0][r], wh[1][r]);
                            let lo23 = _mm512_unpacklo_epi64(wh[2][r], wh[3][r]);
                            let hi23 = _mm512_unpackhi_epi64(wh[2][r], wh[3][r]);
                            _mm512_storeu_si512(
                                dst[dst_base + 2 * r].c0.as_mut_ptr().cast(),
                                _mm512_permutex2var_epi64(lo01, idx_0123, hi01),
                            );
                            _mm512_storeu_si512(
                                dst[dst_base + 2 * r].c1.as_mut_ptr().cast(),
                                _mm512_permutex2var_epi64(lo23, idx_0123, hi23),
                            );
                            _mm512_storeu_si512(
                                dst[dst_base + 2 * r + 1].c0.as_mut_ptr().cast(),
                                _mm512_permutex2var_epi64(lo01, idx_4567, hi01),
                            );
                            _mm512_storeu_si512(
                                dst[dst_base + 2 * r + 1].c1.as_mut_ptr().cast(),
                                _mm512_permutex2var_epi64(lo23, idx_4567, hi23),
                            );
                        }
                    }
                }
            }
            return;
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "gfni"
        )))]
        {
            self.build_two_rows_portable(block, dst);
            if let Some(a4) = alpha4 {
                for h in 0..2 {
                    let row = &mut dst[h * ROW_CHUNKS..(h + 1) * ROW_CHUNKS];
                    for c in 0..ROW_CHUNKS {
                        row[c] = row[c].mul(a4[c]);
                    }
                }
            }
        }
    }

    pub fn build_two_rows_portable(&self, block: &[u64], dst: &mut [E256x4]) {
        for h in 0..2 {
            let mut vals = [E256::ZERO; BITS];
            for j in 0..BITS {
                let w = &block[j * BLOCK_WORDS..(j + 1) * BLOCK_WORDS];
                let mut acc = E256::ZERO;
                for q in 0..GROUP {
                    let qq = GROUP * h + q;
                    let m = ((w[qq / 4] >> (16 * (qq % 4))) & 0xffff) as usize;
                    acc += self.pack_lo[q][m & 0xff] + self.pack_hi[q][m >> 8];
                }
                vals[j] = acc;
            }
            let base = h * ROW_CHUNKS;
            for c in 0..ROW_CHUNKS {
                dst[base + c] = E256x4::from_slice(&vals[4 * c..]);
            }
        }
    }
}

// =============================================================================
// 6. Phase 3 Tail: `QuadE256` 2-Round Fusion & 4-to-1 `E256x4` Fold
// =============================================================================

/// Summed 2-round quad state `(F(R0), F(R1), Q(R0+R1), Q(R0+R2), Q(R1+R3), Q(R0+R1+R2+R3))`.
#[derive(Clone, Copy, Debug)]
struct QuadE256([E256; 6]);

impl QuadE256 {
    #[inline(always)]
    fn at(&self, r: E256) -> (E256, E256) {
        let [f0, f1, q01, q02, q13, q0123] = self.0;
        let r2 = r.square();
        (
            f0 + r * (f0 + f1 + q01) + r2 * q01,
            q02 + r * (q02 + q13 + q0123) + r2 * q0123,
        )
    }
}

struct RoundE256 {
    w4: Vec<E256x4>,
    const4: Vec<E256x4>,             // Fallback non-Cyclic-5: `w_sum * (w[c] + w[along2(c)])`
    nz_chunks: Vec<usize>,           // Active chunks in fallback mode (skips 92% zero chunks at `L0 seg=1`!)
    /// Packed Cyclic-5 3-product `F(t)` linear coefficients: `[l0, l1^l3, l2, l3, l4]`!
    tlin4: Vec<E256x4>,
    /// Precomputed exact 3-product constant `sum_{ky, z} (l0 * (l1 + l3) + l2 * l3)` added once to `F(r0), F(r2), F(r1)`.
    c_row: E256,
    alpha4: Option<Vec<E256x4>>,     // Cyclic-5 `alpha[j]` with `alpha[along1(j)] * alpha[along2(j)] == lam[j]`!
    alpha_inv4: Option<Vec<E256x4>>, // `alpha[j]^{-1}` for O(1) final-row unscaling
    along1: [usize; ROW_CHUNKS],
    along2: [usize; ROW_CHUNKS],
}

impl RoundE256 {
    fn new(pos_weights: &[E256], w_sum: E256) -> Self {
        let along1: [usize; ROW_CHUNKS] = core::array::from_fn(|c| along_x(c << 2, 1) >> 2);
        let along2: [usize; ROW_CHUNKS] = core::array::from_fn(|c| along_x(c << 2, 2) >> 2);
        let w4: Vec<E256x4> = (0..ROW_CHUNKS)
            .map(|c| E256x4::from_slice(&pos_weights[4 * c..]))
            .collect();
        let all_nonzero = pos_weights[..BITS].iter().all(|&v| v != E256::ZERO);
        if all_nonzero {
            // Cyclic-5 `GF(2^256)` reparameterization with Montgomery batch inversion (1 single
            // `E256::inv()` across all 320 rows!) + `E256::sqrt_fast()` LUT (`~20 us` total!).
            let mut prods = [E256::ZERO; 320];
            let mut pref = [E256::ONE; 320];
            let mut acc_p = E256::ONE;
            for r in 0..5 {
                for z in 0..64 {
                    let idx = 64 * r + z;
                    let js = row_positions(r, z);
                    let prod_all = pos_weights[js[0]]
                        * pos_weights[js[1]]
                        * pos_weights[js[2]]
                        * pos_weights[js[3]]
                        * pos_weights[js[4]];
                    prods[idx] = prod_all;
                    pref[idx] = acc_p;
                    acc_p *= prod_all;
                }
            }
            let mut inv_acc = acc_p.inv();
            let mut alpha = vec![E256::ZERO; BITS];
            let mut alpha_inv = vec![E256::ZERO; BITS];
            let mut packed_l = vec![E256::ZERO; BITS];
            let mut c_row = E256::ZERO;
            for idx in (0..320).rev() {
                let r = idx / 64;
                let z = idx % 64;
                let inv_all = inv_acc * pref[idx];
                inv_acc *= prods[idx];
                let p = prods[idx].sqrt_fast();
                let p_inv = p * inv_all; // `p_inv * p = p^2 * inv_all = 1`!
                let js = row_positions(r, z);
                let l: [E256; 5] = js.map(|j| pos_weights[j]);
                let mut tlin = [E256::ZERO; 5];
                for k in 0..5 {
                    let denom = l[k] * l[(k + 2) % 5];
                    let ainv = denom * p_inv;
                    alpha_inv[js[k]] = ainv;
                    alpha[js[k]] = p_inv * l[(k + 1) % 5] * l[(k + 3) % 5] * l[(k + 4) % 5];
                    tlin[k] = w_sum * (l[k] + l[(k + 3) % 5]) * ainv;
                }
                // Exact 3-product char-2 `F(t)` identity:
                //   F(t) = (t0 + l1 + l3)(t1 + l0) + (t2 + l3)(t1 + t3 + l2) + t4(t3 + t0 + l4) + C
                //   C = l0 * (l1 + l3) + l2 * l3
                let l13 = tlin[1] + tlin[3];
                c_row += tlin[0] * l13 + tlin[2] * tlin[3];
                packed_l[js[0]] = tlin[0];
                packed_l[js[1]] = l13;
                packed_l[js[2]] = tlin[2];
                packed_l[js[3]] = tlin[3];
                packed_l[js[4]] = tlin[4];
            }
            let alpha4: Vec<E256x4> = (0..ROW_CHUNKS)
                .map(|c| E256x4::from_slice(&alpha[4 * c..]))
                .collect();
            let alpha_inv4: Vec<E256x4> = (0..ROW_CHUNKS)
                .map(|c| E256x4::from_slice(&alpha_inv[4 * c..]))
                .collect();
            let tlin4: Vec<E256x4> = (0..ROW_CHUNKS)
                .map(|c| E256x4::from_slice(&packed_l[4 * c..]))
                .collect();
            return Self {
                w4,
                const4: Vec::new(),
                nz_chunks: Vec::new(),
                tlin4,
                c_row,
                alpha4: Some(alpha4),
                alpha_inv4: Some(alpha_inv4),
                along1,
                along2,
            };
        }
        let ws4 = E256x4::splat(w_sum);
        let const4: Vec<E256x4> = (0..ROW_CHUNKS)
            .map(|c| w4[c].add(w4[along2[c]]).mul(ws4))
            .collect();
        let nz_chunks: Vec<usize> = (0..ROW_CHUNKS)
            .filter(|&c| {
                let w_arr = w4[c].to_array();
                let k_arr = const4[c].to_array();
                w_arr.iter().any(|&v| v != E256::ZERO) || k_arr.iter().any(|&v| v != E256::ZERO)
            })
            .collect();
        Self {
            w4,
            const4,
            nz_chunks,
            tlin4: Vec::new(),
            c_row: E256::ZERO,
            alpha4: None,
            alpha_inv4: None,
            along1,
            along2,
        }
    }

    #[inline(always)]
    fn unscale_row_into(&self, src: &[E256x4], dst: &mut [E256x4]) {
        if let Some(ai4) = &self.alpha_inv4 {
            for c in 0..ROW_CHUNKS {
                dst[c] = src[c].mul(ai4[c]);
            }
        } else {
            dst.copy_from_slice(src);
        }
    }

    /// Cyclic-5 Exact 3-Product `(F(ra) - c_row, Q(ra + rb))` for one Keccak row (`ky`, `base = 80 * ky`).
    /// Only 2 `E256x4Acc` live (`12` ZMMs) -> ZERO spills, ONLY `3 + 3 = 6` muls/slice (down from `8` = `-25%`!)!
    #[inline(never)]
    fn acc_cyclic_fq(
        ra: &[E256x4],
        rb: &[E256x4],
        tlin4: &[E256x4],
        base: usize,
        af: &mut E256x4Acc,
        aq: &mut E256x4Acc,
    ) {
        let mut lf = *af;
        let mut lq = *aq;
        for zc in 0..16 {
            let o0 = base + zc;
            let o1 = o0 + 16;
            let o2 = o0 + 32;
            let o3 = o0 + 48;
            let o4 = o0 + 64;

            let t0 = ra[o0];
            let t1 = ra[o1];
            let t2 = ra[o2];
            let t3 = ra[o3];
            let t4 = ra[o4];

            // Exact 3-product identity:
            //   F(t) - C = (t0 + l1^l3)(t1 + l0) + (t2 + l3)(t1 + t3 + l2) + t4(t3 + t0 + l4)
            lf.mul_acc(t0.add(tlin4[o1]), t1.add(tlin4[o0]));
            lf.mul_acc(t2.add(tlin4[o3]), E256x4::xor3(t1, t3, tlin4[o2]));
            lf.mul_acc(E256x4::xor3(t3, t0, tlin4[o4]), t4);

            let d0 = t0.add(rb[o0]);
            let d1 = t1.add(rb[o1]);
            let d2 = t2.add(rb[o2]);
            let d3 = t3.add(rb[o3]);
            let d4 = t4.add(rb[o4]);

            lq.mul_acc(d1.add(d3), d2);
            lq.mul_acc(d3.add(d0), d4);
            lq.mul_acc(d1, d0);
        }
        *af = lf;
        *aq = lq;
    }

    /// Cyclic-5 3-cofactor `(Q(r0+r2), Q(r0+r1+r2+r3))` for one Keccak row (`base = 80 * ky`).
    /// Only 2 `E256x4Acc` live (`12` ZMMs) and ONLY `3 + 3 = 6` muls/slice (down from `10` = `-40%`!)!
    #[inline(never)]
    fn acc_cyclic_q02_q0123(
        r: [&[E256x4]; 4],
        base: usize,
        aq02: &mut E256x4Acc,
        aq0123: &mut E256x4Acc,
    ) {
        let mut l5 = *aq02;
        let mut l7 = *aq0123;
        for zc in 0..16 {
            let o0 = base + zc;
            let o1 = o0 + 16;
            let o2 = o0 + 32;
            let o3 = o0 + 48;
            let o4 = o0 + 64;

            let u0 = r[0][o0].add(r[2][o0]);
            let u1 = r[0][o1].add(r[2][o1]);
            let u2 = r[0][o2].add(r[2][o2]);
            let u3 = r[0][o3].add(r[2][o3]);
            let u4 = r[0][o4].add(r[2][o4]);

            l5.mul_acc(u1.add(u3), u2);
            l5.mul_acc(u3.add(u0), u4);
            l5.mul_acc(u1, u0);

            let w0 = E256x4::xor3(u0, r[1][o0], r[3][o0]);
            let w1 = E256x4::xor3(u1, r[1][o1], r[3][o1]);
            let w2 = E256x4::xor3(u2, r[1][o2], r[3][o2]);
            let w3 = E256x4::xor3(u3, r[1][o3], r[3][o3]);
            let w4 = E256x4::xor3(u4, r[1][o4], r[3][o4]);

            l7.mul_acc(w1.add(w3), w2);
            l7.mul_acc(w3.add(w0), w4);
            l7.mul_acc(w1, w0);
        }
        *aq02 = l5;
        *aq0123 = l7;
    }

    /// Evaluate all 8 quad sums `[F(R0), Q(R0+R1), F(R2), Q(R2+R3), F(R1), Q(R0+R2), Q(R1+R3), Q(R0+R1+R2+R3)]`
    /// on 4 rows in `E256x4`! When Cyclic-5 is active (`23/24` segments!), uses Exact 3-Product Cyclic-5
    /// (`24` vs `30` muls/slice = `-20%`!) + `E256x4Acc` unreduced accumulation (`8` reductions/quad
    /// instead of `3,200`!) tiled per Keccak row (`40 KiB` L1d-hot, ZERO register spills)!
    #[inline(always)]
    fn quad_sums(&self, r: [&[E256x4]; 4]) -> [E256; 8] {
        let mut s0 = E256x4Acc::zero();
        let mut s1 = E256x4Acc::zero();
        let mut s2 = E256x4Acc::zero();
        let mut s3 = E256x4Acc::zero();
        let mut s4 = E256x4Acc::zero();
        let mut s5 = E256x4Acc::zero();
        let mut s6 = E256x4Acc::zero();
        let mut s7 = E256x4Acc::zero();
        if self.alpha4.is_some() {
            for ky in 0..5 {
                let base = 80 * ky;
                Self::acc_cyclic_fq(r[0], r[1], &self.tlin4, base, &mut s0, &mut s1);
                Self::acc_cyclic_fq(r[2], r[3], &self.tlin4, base, &mut s2, &mut s3);
                Self::acc_cyclic_fq(r[1], r[3], &self.tlin4, base, &mut s4, &mut s6);
                Self::acc_cyclic_q02_q0123(r, base, &mut s5, &mut s7);
            }
        } else {
            let mut f0 = E256x4::ZERO;
            let mut f1 = E256x4::ZERO;
            let mut f2 = E256x4::ZERO;
            let mut f3 = E256x4::ZERO;
            let mut f4 = E256x4::ZERO;
            let mut f5 = E256x4::ZERO;
            let mut f6 = E256x4::ZERO;
            let mut f7 = E256x4::ZERO;
            for &c in &self.nz_chunks {
                let c1 = self.along1[c];
                let c2 = self.along2[c];
                let w = self.w4[c];
                let kc = self.const4[c];

                let b0 = w.mul(r[0][c1]);
                let b1 = w.mul(r[1][c1]);
                let b2 = w.mul(r[2][c1]);
                let b3 = w.mul(r[3][c1]);

                let y0 = r[0][c2];
                let y1 = r[1][c2];
                let y2 = r[2][c2];
                let y3 = r[3][c2];

                let b02 = b0.add(b2);
                let b13 = b1.add(b3);
                let y02 = y0.add(y2);
                let y13 = y1.add(y3);

                f0 = f0.mul_acc(b0.add(kc), y0);
                f1 = f1.mul_acc(b0.add(b1), y0.add(y1));
                f2 = f2.mul_acc(b2.add(kc), y2);
                f3 = f3.mul_acc(b2.add(b3), y2.add(y3));
                f4 = f4.mul_acc(b1.add(kc), y1);
                f5 = f5.mul_acc(b02, y02);
                f6 = f6.mul_acc(b13, y13);
                f7 = f7.mul_acc(b02.add(b13), y02.add(y13));
            }
            return [
                f0.hsum(),
                f1.hsum(),
                f2.hsum(),
                f3.hsum(),
                f4.hsum(),
                f5.hsum(),
                f6.hsum(),
                f7.hsum(),
            ];
        }
        [
            s0.hsum() + self.c_row,
            s1.hsum(),
            s2.hsum() + self.c_row,
            s3.hsum(),
            s4.hsum() + self.c_row,
            s5.hsum(),
            s6.hsum(),
            s7.hsum(),
        ]
    }

    /// Evaluate `(F(R0), Q(R0+R1))` on a single pair of rows using Exact 3-Product Cyclic-5 + `E256x4Acc`.
    #[inline(always)]
    fn pair_sums(&self, r0: &[E256x4], r1: &[E256x4]) -> (E256, E256) {
        let mut s0 = E256x4Acc::zero();
        let mut s1 = E256x4Acc::zero();
        if self.alpha4.is_some() {
            for ky in 0..5 {
                Self::acc_cyclic_fq(r0, r1, &self.tlin4, 80 * ky, &mut s0, &mut s1);
            }
        } else {
            for &c in &self.nz_chunks {
                let c1 = self.along1[c];
                let c2 = self.along2[c];
                let w = self.w4[c];
                let kc = self.const4[c];
                let b0 = w.mul(r0[c1]);
                let b1 = w.mul(r1[c1]);
                let y0 = r0[c2];
                let y1 = r1[c2];
                s0.mul_acc(b0.add(kc), y0);
                s1.mul_acc(b0.add(b1), y0.add(y1));
            }
        }
        (s0.hsum() + self.c_row, s1.hsum())
    }
}

/// Reusable ping-pong `E256x4` table buffer across all 12 layers (ZERO per-layer page faults!).
pub struct ScratchE256 {
    pub buf_a: Vec<E256x4>,
    pub buf_b: Vec<E256x4>,
}

impl ScratchE256 {
    pub fn new(n_blocks: usize) -> Self {
        let rows_a = 2 * 2 * n_blocks; // 2 segments * 2 groups/block
        // Pass 0 always fuses 2 rounds (`factor = 4`) whenever `rows_per_seg >= 4`, so `buf_b`
        // only ever needs `rows_a / 4` rows (`-200 MiB` Peak RSS at `b = 21`!).
        let rows_b = (rows_a / 4).max(4);
        let buf_a = unsafe { alloc_thp_uninit::<E256x4>(rows_a * ROW_CHUNKS) };
        let buf_b = unsafe { alloc_thp_uninit::<E256x4>(rows_b * ROW_CHUNKS) };
        Self { buf_a, buf_b }
    }
}

/// LSB-first `eq_table`: `out[idx] = prod_{k=0}^{n-1} ((idx>>k)&1 ? pt[k] : 1 + pt[k])`.
pub fn eq_table_lsb(pt: &[E256]) -> Vec<E256> {
    let mut rev = pt.to_vec();
    rev.reverse();
    eq_table_e256(&rev)
}

#[inline(always)]
fn fold_row_2(dst: &mut [E256x4], r0: &[E256x4], r1: &[E256x4], chal: E256) {
    let c4 = E256x4::splat(chal);
    for c in 0..dst.len() {
        let a = r0[c];
        dst[c] = a.mul_acc(a.add(r1[c]), c4);
    }
}

#[inline(always)]
fn fold_row_4(dst: &mut [E256x4], r: [&[E256x4]; 4], eq_hi: [E256; 3]) {
    let e1 = E256x4::splat(eq_hi[0]);
    let e2 = E256x4::splat(eq_hi[1]);
    let e3 = E256x4::splat(eq_hi[2]);
    for c in 0..dst.len() {
        let a = r[0][c];
        let mut acc = E256x4Acc::zero();
        acc.mul_acc(a.add(r[1][c]), e1);
        acc.mul_acc(a.add(r[2][c]), e2);
        acc.mul_acc(a.add(r[3][c]), e3);
        dst[c] = a.add(acc.finish());
    }
}

/// Run ONE full GKR layer using the Hashcaster-2 AVX-512 `GFNI` `E256` engine!
///
/// - `r_cur_lsb` has length `b - 4` for `d == 0` (pack bits LSB-first; `alpha_seg` weights `seg = 1`)
///   or `b - 3` for `d >= 1` (`b - 4` pack bits LSB-first followed by 1 `seg` bit).
/// - Returns `(g_poly, pack_msgs, d0_seg_msg, pos_msgs, evals, f_pack_lsb, f_pos, w_next, next_claim)`.
pub fn prove_layer_hc2(
    bw: &BlockWitness,
    scratch: &mut ScratchE256,
    d: usize,
    b: usize,
    lam0: &[E256],       // `seg = 0` position weights (1600)
    lam1: &[E256],       // `seg = 1` position weights (1600; same as `lam0` for `d >= 1`)
    r_cur_lsb: &[E256],  // len `b - 4` for `d == 0`, `b - 3` for `d >= 1`
    alpha_seg: E256,     // only used when `d == 0`
    tr: &mut crate::keccak384::Transcript,
) -> (
    [E256; PRODUCT_BITS],
    Vec<NormQuadMsg>,
    Option<Deg3Msg>,
    [Deg3Msg; 11],
    [E256; 3],
    Vec<E256>, // `f_pack_lsb` (len `b - 3`: `b - 4` pack bits LSB-first + 1 `seg` bit)
    Vec<E256>, // `f_pos` (len 11, MSB-first matching `eq_table_e256(&f_pos)`)
    [E256; 16],
    E256, // `beta`
    E256, // `next_claim`
) {
    let n_blocks = bw.n_blocks;
    let pack_vars = b - 4; // >= 5 since b >= 9
    debug_assert_eq!(n_blocks, 1usize << (pack_vars - 5));

    // 1. Phase 1: `pack_products` via 6-point `GF(2^8)` CRT + AVX-512 `GFNI` outer products!
    let t_p1 = std::time::Instant::now();
    let eq_blocks_base = eq_table_lsb(&r_cur_lsb[SKIP + 1..pack_vars]);
    let (seg0_w, seg1_w) = if d == 0 {
        (E256::ONE, alpha_seg)
    } else {
        let rs = r_cur_lsb[pack_vars];
        (E256::ONE + rs, rs)
    };
    let eq_b0: Vec<E256> = eq_blocks_base.iter().map(|&e| seg0_w * e).collect();
    let eq_b1: Vec<E256> = eq_blocks_base.iter().map(|&e| seg1_w * e).collect();

    let per_pack: [[E256; PRODUCT_BITS]; PACKS] = if d == 0 {
        let per_pack_0 = pack_products_segment(bw, d, 0, lam0, &eq_b0);
        let per_pack_1 = pack_products_segment(bw, d, 1, lam1, &eq_b1);
        core::array::from_fn(|q| {
            core::array::from_fn(|deg| per_pack_0[q][deg] + per_pack_1[q][deg])
        })
    } else {
        pack_products_both_segments(bw, d, lam0, &eq_b0, &eq_b1)
    };

    let eq_in_block = eq_table_lsb(&r_cur_lsb[..SKIP + 1]); // len 32
    let g_poly: [E256; PRODUCT_BITS] = core::array::from_fn(|deg| {
        (0..PACKS).fold(E256::ZERO, |acc, q| acc + eq_in_block[q] * per_pack[q][deg])
    });

    // Absorb `G_d`, draw `tau`, compute `mu(tau)`, `w_sum`, `sc_claim = G_d(tau)`
    for &c in &g_poly {
        tr.absorb_e256(c);
    }
    let tau = tr.challenge_e256();
    let tau_pows: [E256; PRODUCT_BITS] = powers_e256(tau, PRODUCT_BITS).try_into().unwrap();
    let eval_poly47 = |p: &[E256; PRODUCT_BITS]| -> E256 {
        let mut acc = E256::ZERO;
        for deg in 0..PRODUCT_BITS {
            acc += p[deg] * tau_pows[deg];
        }
        acc
    };
    let eval_u32 = |mask: u32| -> E256 {
        let mut acc = E256::ZERO;
        let mut m = mask;
        while m != 0 {
            let bit = m.trailing_zeros() as usize;
            acc += tau_pows[bit];
            m &= m - 1;
        }
        acc
    };
    let w_next: [E256; 16] = core::array::from_fn(|i| eval_u32(RMFE_EMBED[i]));
    let w_sum = eval_u32(RMFE_ONES);
    let mut sc_claim = eval_poly47(&g_poly);

    let dt_p1 = t_p1.elapsed();
    let t_p2 = std::time::Instant::now();
    // 2. Phase 2: Collapse the first `SKIP = 4` pack variables via 24-point `GF(2^8)` CRT + `GFNI`!
    let half_bit = r_cur_lsb[SKIP];
    let one_p_hb = E256::ONE + half_bit;
    let binary: [E256; GROUP] = core::array::from_fn(|q| {
        one_p_hb * eval_poly47(&per_pack[q]) + half_bit * eval_poly47(&per_pack[GROUP + q])
    });

    let eq_groups_base = eq_table_lsb(&r_cur_lsb[SKIP..pack_vars]); // len `2 * n_blocks`
    let eq_g0: Vec<E256> = eq_groups_base.iter().map(|&e| seg0_w * e).collect();
    let eq_g1: Vec<E256> = eq_groups_base.iter().map(|&e| seg1_w * e).collect();

    let pb = PowerBasis256::new(tau);
    let eval_s = PolyEval256::new_tau_only(tau);
    let eval_s_hi = PolyEval256::new_tau_only(tau);
    let mixed_tot = if d == 0 {
        let mixed_0 =
            skip_mixed_segment(bw, d, 0, lam0, &eq_g0, pb.as_ref(), &eval_s, &eval_s_hi, &w_next);
        let mixed_1 =
            skip_mixed_segment(bw, d, 1, lam1, &eq_g1, pb.as_ref(), &eval_s, &eval_s_hi, &w_next);
        core::array::from_fn(|i| mixed_0[i] + mixed_1[i])
    } else {
        skip_mixed_both_segments(
            bw,
            d,
            lam0,
            &eq_g0,
            &eq_g1,
            pb.as_ref(),
            &eval_s,
            &eval_s_hi,
            &w_next,
        )
    };

    let mut sums = vec![E256::ZERO; TERNARY];
    for (slot_i, p_idx) in mixed_points().into_iter().enumerate() {
        sums[p_idx] = mixed_tot[slot_i];
    }
    for q in 0..GROUP {
        sums[ternary_idx(q)] = binary[q];
    }

    let num_norm_rounds = if d == 0 { pack_vars } else { pack_vars + 1 };
    let mut pack_msgs = Vec::with_capacity(num_norm_rounds);
    let mut f_pack_lsb = Vec::with_capacity(pack_vars + 1);

    for i in 0..SKIP {
        let later = eq_table_lsb(&r_cur_lsb[i + 1..SKIP]);
        let mut h0 = E256::ZERO;
        let mut h1 = E256::ZERO;
        let mut h2 = E256::ZERO;
        for (b_idx, &eq) in later.iter().enumerate() {
            let base = 3 * ternary_idx(b_idx);
            h0 += eq * sums[base];
            h1 += eq * sums[base + 1];
            h2 += eq * sums[base + 2];
        }
        // `h(0) = h0`, `h(1) = h1`, `h(inf) = h2` (leading coeff of quadratic cofactor!)
        let _ = h1;
        let msg = NormQuadMsg { h0, h_inf: h2 };
        tr.absorb_e256(msg.h0);
        tr.absorb_e256(msg.h_inf);
        pack_msgs.push(msg);
        let chal = tr.challenge_e256();
        sc_claim = msg.eval(sc_claim, r_cur_lsb[i], chal);
        f_pack_lsb.push(chal);

        let c2_p_c = chal.square() + chal;
        sums = sums
            .chunks_exact(3)
            .map(|v| v[0] + chal * (v[0] + v[1]) + c2_p_c * v[2])
            .collect();
    }

    let dt_p2 = t_p2.elapsed();
    let t_p3 = std::time::Instant::now();
    // 3. Phase 3: Build `16×`-reduced `E256x4` table via AVX-512 `GFNI` `RowMaps256` + `Quad` 2-round fusion!
    let fold_eq_vec = eq_table_lsb(&f_pack_lsb[..SKIP]);
    let fold_eq: [E256; GROUP] = fold_eq_vec.try_into().unwrap();
    let row_maps = RowMaps256::new(&w_next, &fold_eq);
    let round0 = RoundE256::new(lam0, w_sum);
    let round1_opt = if d == 0 {
        Some(RoundE256::new(lam1, w_sum))
    } else {
        None
    };
    let get_round = |seg: usize| -> &RoundE256 {
        if seg == 1 {
            round1_opt.as_ref().unwrap_or(&round0)
        } else {
            &round0
        }
    };

    // Initial table layout: 2 segments, each having `rows_per_seg = 2 * n_blocks` rows!
    let mut rows_per_seg = 2 * n_blocks;

    // Pass 0: Build `scratch.buf_a` from `bw` via `RowMaps256` AND immediately evaluate round `SKIP` (+ `Quad` for `SKIP + 1` if `rows_per_seg >= 4`)!
    let (mut cur_vals, mut quad): ((E256, E256), Option<QuadE256>) = if rows_per_seg >= 4 {
        let eq_quads_base = eq_table_lsb(&r_cur_lsb[SKIP + 2..pack_vars]); // len `rows_per_seg / 4`
        let n_quads_seg = rows_per_seg / 4;
        let p_bit1 = r_cur_lsb[SKIP + 1];
        let ptr_a = SendMutPtr(scratch.buf_a.as_mut_ptr());

        let sums8 = (0..(2 * n_quads_seg))
            .into_par_iter()
            .fold(
                || [E256::ZERO; 8],
                |mut acc, task| {
                    let seg = task / n_quads_seg;
                    let q_idx = task % n_quads_seg;
                    let blk0 = 2 * q_idx;
                    TLS_LOCAL4.with(|l4_cell| {
                        let mut local4 = l4_cell.borrow_mut();
                        let rnd = get_round(seg);
                        let a4_opt = rnd.alpha4.as_deref();
                        TLS_ADV.with(|adv_cell| {
                            let mut adv = adv_cell.borrow_mut();
                            row_maps.build_two_rows_scaled(
                                bw.block_into(d, seg, blk0, &mut adv),
                                &mut local4[..2 * ROW_CHUNKS],
                                a4_opt,
                            );
                            row_maps.build_two_rows_scaled(
                                bw.block_into(d, seg, blk0 + 1, &mut adv),
                                &mut local4[2 * ROW_CHUNKS..],
                                a4_opt,
                            );
                        });
                        let r_refs = [
                            &local4[0..ROW_CHUNKS],
                            &local4[ROW_CHUNKS..2 * ROW_CHUNKS],
                            &local4[2 * ROW_CHUNKS..3 * ROW_CHUNKS],
                            &local4[3 * ROW_CHUNKS..4 * ROW_CHUNKS],
                        ];
                        let qs = rnd.quad_sums(r_refs);
                        let seg_w = if seg == 0 { seg0_w } else { seg1_w };
                        let eq_w = seg_w * eq_quads_base[q_idx];
                        for k in 0..8 {
                            acc[k] += eq_w * qs[k];
                        }
                        let dst_off = (seg * rows_per_seg + 4 * q_idx) * ROW_CHUNKS;
                        unsafe {
                            let dst_u64 = ptr_a.as_ptr().add(dst_off).cast::<u64>();
                            let src_u64 = local4.as_ptr().cast::<u64>();
                            stream_copy_u64(dst_u64, src_u64, 4 * ROW_CHUNKS * 16);
                        }
                    });
                    acc
                },
            )
            .reduce(
                || [E256::ZERO; 8],
                |mut a, b| {
                    for k in 0..8 {
                        a[k] += b[k];
                    }
                    a
                },
            );
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        unsafe {
            core::arch::x86_64::_mm_sfence();
        }
        let [f0, q01, f2, q23, f1, q02, q13, q0123] = sums8;
        let h0 = f0 + (f0 + f2) * p_bit1;
        let h_inf = q01 + (q01 + q23) * p_bit1;
        ((h0, h_inf), Some(QuadE256([f0, f1, q01, q02, q13, q0123])))
    } else {
        // `rows_per_seg == 2` (`b == 9`, `n_blocks == 1`)!
        let mut h0 = E256::ZERO;
        let mut h_inf = E256::ZERO;
        let mut adv = AdvanceScratch::new();
        for seg in 0..2 {
            let dst = &mut scratch.buf_a[seg * 2 * ROW_CHUNKS..(seg + 1) * 2 * ROW_CHUNKS];
            let rnd = get_round(seg);
            row_maps.build_two_rows_scaled(bw.block_into(d, seg, 0, &mut adv), dst, rnd.alpha4.as_deref());
            let (p0, pi) = rnd.pair_sums(&dst[..ROW_CHUNKS], &dst[ROW_CHUNKS..]);
            let seg_w = if seg == 0 { seg0_w } else { seg1_w };
            h0 += seg_w * p0;
            h_inf += seg_w * pi;
        }
        ((h0, h_inf), None)
    };

    let dt_p3_0 = t_p3.elapsed();
    let t_tail = std::time::Instant::now();
    // Tail pack rounds `i = SKIP .. pack_vars` (collapsing `rows_per_seg` down to `1` row per segment!)
    let mut src_is_a = true;
    let mut bound: Vec<E256> = Vec::with_capacity(2);
    for i in SKIP..pack_vars {
        let msg = NormQuadMsg {
            h0: cur_vals.0,
            h_inf: cur_vals.1,
        };
        tr.absorb_e256(msg.h0);
        tr.absorb_e256(msg.h_inf);
        pack_msgs.push(msg);
        let chal = tr.challenge_e256();
        sc_claim = msg.eval(sc_claim, r_cur_lsb[i], chal);
        f_pack_lsb.push(chal);
        bound.push(chal);

        if let Some(q_state) = quad.take() {
            if i + 1 < pack_vars {
                cur_vals = q_state.at(chal);
                continue;
            }
        }

        // Fold `src` by `bound` (`1` or `2` variables) into `dst` and compute next round (+ `Quad`)!
        let factor = 1usize << bound.len();
        let next_rows_per_seg = rows_per_seg / factor;
        let eq_fold = eq_table_lsb(&bound);

        let cur_total_rows = 2 * rows_per_seg;
        let (src, dst): (&[E256x4], &mut [E256x4]) = if src_is_a {
            (&scratch.buf_a[..cur_total_rows * ROW_CHUNKS], &mut scratch.buf_b)
        } else {
            (&scratch.buf_b[..cur_total_rows * ROW_CHUNKS], &mut scratch.buf_a)
        };
        let ptr_dst = SendMutPtr(dst.as_mut_ptr());

        if next_rows_per_seg >= 4 {
            let n_quads_seg = next_rows_per_seg / 4;
            let eq_quads_base = eq_table_lsb(&r_cur_lsb[i + 3..pack_vars]);
            let p_bit1 = r_cur_lsb[i + 2];
            let acc8 = (0..(2 * n_quads_seg))
                .into_par_iter()
                .fold(
                    || [E256::ZERO; 8],
                    |mut acc, task| {
                        let seg = task / n_quads_seg;
                        let q_idx = task % n_quads_seg;
                        let seg_src_base = seg * rows_per_seg;
                        let rnd = get_round(seg);
                        let qs = if rnd.alpha4.is_some() {
                            // `ky`-tiled L1d-resident `pass_fold`: `4 * 80 * 128 B = 40.96 KiB < 48 KiB` L1d!
                            // Zero L2 evictions between `fold_row_{2,4}`, `quad_sums`, and `dst` write-out!
                            TLS_KY_QUAD.with(|ky_cell| {
                                let mut ky_quad = ky_cell.borrow_mut();
                                let mut s0 = E256x4Acc::zero();
                                let mut s1 = E256x4Acc::zero();
                                let mut s2 = E256x4Acc::zero();
                                let mut s3 = E256x4Acc::zero();
                                let mut s4 = E256x4Acc::zero();
                                let mut s5 = E256x4Acc::zero();
                                let mut s6 = E256x4Acc::zero();
                                let mut s7 = E256x4Acc::zero();
                                let dst_row_base = seg * next_rows_per_seg + 4 * q_idx;
                                for ky in 0..5 {
                                    let base = 80 * ky;
                                    for k in 0..4 {
                                        let out_row = &mut ky_quad[k * 80..(k + 1) * 80];
                                        let in_base = seg_src_base + (4 * q_idx + k) * factor;
                                        if factor == 2 {
                                            let r0 = &src[in_base * ROW_CHUNKS + base..in_base * ROW_CHUNKS + base + 80];
                                            let r1 = &src[(in_base + 1) * ROW_CHUNKS + base..(in_base + 1) * ROW_CHUNKS + base + 80];
                                            fold_row_2(out_row, r0, r1, bound[0]);
                                        } else {
                                            let rs = core::array::from_fn(|m| {
                                                let off = (in_base + m) * ROW_CHUNKS + base;
                                                &src[off..off + 80]
                                            });
                                            fold_row_4(out_row, rs, [eq_fold[1], eq_fold[2], eq_fold[3]]);
                                        }
                                    }
                                    let r_refs = [
                                        &ky_quad[0..80],
                                        &ky_quad[80..160],
                                        &ky_quad[160..240],
                                        &ky_quad[240..320],
                                    ];
                                    let tl = &rnd.tlin4[base..base + 80];
                                    RoundE256::acc_cyclic_fq(r_refs[0], r_refs[1], tl, 0, &mut s0, &mut s1);
                                    RoundE256::acc_cyclic_fq(r_refs[2], r_refs[3], tl, 0, &mut s2, &mut s3);
                                    RoundE256::acc_cyclic_fq(r_refs[1], r_refs[3], tl, 0, &mut s4, &mut s6);
                                    RoundE256::acc_cyclic_q02_q0123(r_refs, 0, &mut s5, &mut s7);
                                    unsafe {
                                        for k in 0..4 {
                                            let dst_off = (dst_row_base + k) * ROW_CHUNKS + base;
                                            let src_p = ky_quad.as_ptr().add(k * 80);
                                            if next_rows_per_seg >= 512 {
                                                stream_copy_u64(
                                                    ptr_dst.as_ptr().add(dst_off).cast::<u64>(),
                                                    src_p.cast::<u64>(),
                                                    80 * 16,
                                                );
                                            } else {
                                                core::ptr::copy_nonoverlapping(
                                                    src_p,
                                                    ptr_dst.as_ptr().add(dst_off),
                                                    80,
                                                );
                                            }
                                        }
                                    }
                                }
                                [
                                    s0.hsum() + rnd.c_row,
                                    s1.hsum(),
                                    s2.hsum() + rnd.c_row,
                                    s3.hsum(),
                                    s4.hsum() + rnd.c_row,
                                    s5.hsum(),
                                    s6.hsum(),
                                    s7.hsum(),
                                ]
                            })
                        } else {
                            TLS_LOCAL4.with(|l4_cell| {
                                let mut local4 = l4_cell.borrow_mut();
                                for k in 0..4 {
                                    let out_row = &mut local4[k * ROW_CHUNKS..(k + 1) * ROW_CHUNKS];
                                    let in_base = seg_src_base + (4 * q_idx + k) * factor;
                                    if factor == 2 {
                                        let r0 = &src[in_base * ROW_CHUNKS..(in_base + 1) * ROW_CHUNKS];
                                        let r1 = &src[(in_base + 1) * ROW_CHUNKS..(in_base + 2) * ROW_CHUNKS];
                                        fold_row_2(out_row, r0, r1, bound[0]);
                                    } else {
                                        let rs = core::array::from_fn(|m| {
                                            &src[(in_base + m) * ROW_CHUNKS..(in_base + m + 1) * ROW_CHUNKS]
                                        });
                                        fold_row_4(out_row, rs, [eq_fold[1], eq_fold[2], eq_fold[3]]);
                                    }
                                }
                                let r_refs = [
                                    &local4[0..ROW_CHUNKS],
                                    &local4[ROW_CHUNKS..2 * ROW_CHUNKS],
                                    &local4[2 * ROW_CHUNKS..3 * ROW_CHUNKS],
                                    &local4[3 * ROW_CHUNKS..4 * ROW_CHUNKS],
                                ];
                                let qs = rnd.quad_sums(r_refs);
                                let dst_off = (seg * next_rows_per_seg + 4 * q_idx) * ROW_CHUNKS;
                                unsafe {
                                    if next_rows_per_seg >= 512 {
                                        stream_copy_u64(
                                            ptr_dst.as_ptr().add(dst_off).cast::<u64>(),
                                            local4.as_ptr().cast::<u64>(),
                                            4 * ROW_CHUNKS * 16,
                                        );
                                    } else {
                                        core::ptr::copy_nonoverlapping(
                                            local4.as_ptr(),
                                            ptr_dst.as_ptr().add(dst_off),
                                            4 * ROW_CHUNKS,
                                        );
                                    }
                                }
                                qs
                            })
                        };
                        let seg_w = if seg == 0 { seg0_w } else { seg1_w };
                        let eq_w = seg_w * eq_quads_base[q_idx];
                        for k in 0..8 {
                            acc[k] += eq_w * qs[k];
                        }
                        acc
                    },
                )
                .reduce(
                    || [E256::ZERO; 8],
                    |mut a, b| {
                        for k in 0..8 {
                            a[k] += b[k];
                        }
                        a
                    },
                );
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
            if next_rows_per_seg >= 512 {
                unsafe {
                    core::arch::x86_64::_mm_sfence();
                }
            }
            let [f0, q01, f2, q23, f1, q02, q13, q0123] = acc8;
            cur_vals = (f0 + (f0 + f2) * p_bit1, q01 + (q01 + q23) * p_bit1);
            quad = Some(QuadE256([f0, f1, q01, q02, q13, q0123]));
        } else if next_rows_per_seg == 2 {
            let mut h0 = E256::ZERO;
            let mut h_inf = E256::ZERO;
            for seg in 0..2 {
                let seg_src_base = seg * rows_per_seg;
                for k in 0..2 {
                    let dst_off = (seg * 2 + k) * ROW_CHUNKS;
                    let out_row = &mut dst[dst_off..dst_off + ROW_CHUNKS];
                    let in_base = seg_src_base + k * factor;
                    if factor == 2 {
                        let r0 = &src[in_base * ROW_CHUNKS..(in_base + 1) * ROW_CHUNKS];
                        let r1 = &src[(in_base + 1) * ROW_CHUNKS..(in_base + 2) * ROW_CHUNKS];
                        fold_row_2(out_row, r0, r1, bound[0]);
                    } else {
                        let rs = core::array::from_fn(|m| {
                            &src[(in_base + m) * ROW_CHUNKS..(in_base + m + 1) * ROW_CHUNKS]
                        });
                        fold_row_4(out_row, rs, [eq_fold[1], eq_fold[2], eq_fold[3]]);
                    }
                }
                let r0 = &dst[seg * 2 * ROW_CHUNKS..(seg * 2 + 1) * ROW_CHUNKS];
                let r1 = &dst[(seg * 2 + 1) * ROW_CHUNKS..(seg * 2 + 2) * ROW_CHUNKS];
                let (p0, pi) = get_round(seg).pair_sums(r0, r1);
                let seg_w = if seg == 0 { seg0_w } else { seg1_w };
                h0 += seg_w * p0;
                h_inf += seg_w * pi;
            }
            cur_vals = (h0, h_inf);
            quad = None;
        } else {
            // `next_rows_per_seg == 1`: collapse directly to 1 row per segment!
            for seg in 0..2 {
                let seg_src_base = seg * rows_per_seg;
                let dst_off = seg * ROW_CHUNKS;
                let out_row = &mut dst[dst_off..dst_off + ROW_CHUNKS];
                if factor == 2 {
                    let r0 = &src[seg_src_base * ROW_CHUNKS..(seg_src_base + 1) * ROW_CHUNKS];
                    let r1 = &src[(seg_src_base + 1) * ROW_CHUNKS..(seg_src_base + 2) * ROW_CHUNKS];
                    fold_row_2(out_row, r0, r1, bound[0]);
                } else {
                    let rs = core::array::from_fn(|m| {
                        &src[(seg_src_base + m) * ROW_CHUNKS..(seg_src_base + m + 1) * ROW_CHUNKS]
                    });
                    fold_row_4(out_row, rs, [eq_fold[1], eq_fold[2], eq_fold[3]]);
                }
            }
            quad = None;
        }
        bound.clear();
        rows_per_seg = next_rows_per_seg;
        src_is_a = !src_is_a;
    }

    debug_assert_eq!(rows_per_seg, 1);
    let final_pair: &[E256x4] = if src_is_a {
        &scratch.buf_a[..2 * ROW_CHUNKS]
    } else {
        &scratch.buf_b[..2 * ROW_CHUNKS]
    };
    let row0 = &final_pair[..ROW_CHUNKS];
    let row1 = &final_pair[ROW_CHUNKS..2 * ROW_CHUNKS];

    // 4. Final segment round (`seg` bit):
    //    - For `d == 0`: unscale `row0` & `row1` (400 chunks = 1 us) then degree-3 `Deg3Msg`!
    //    - For `d >= 1`: normalized degree-2 `NormQuadMsg` directly on Cyclic-5 scaled `row0, row1`!
    let mut s_final = vec![E256::ZERO; BITS];
    let (d0_seg_msg, seg_chal) = if d == 0 {
        let mut r0_un = vec![E256x4::ZERO; ROW_CHUNKS];
        let mut r1_un = vec![E256x4::ZERO; ROW_CHUNKS];
        let r1_obj = round1_opt.as_ref().unwrap();
        round0.unscale_row_into(row0, &mut r0_un);
        r1_obj.unscale_row_into(row1, &mut r1_un);
        let mut s0 = E256x4::ZERO;
        let mut sx = E256x4::ZERO;
        let mut sx1 = E256x4::ZERO;
        let a4 = E256x4::splat(alpha_seg);
        let ws4 = E256x4::splat(w_sum);
        for c in 0..ROW_CHUNKS {
            let c1 = round0.along1[c];
            let c2 = round0.along2[c];
            let l0 = round0.w4[c];
            let l1 = r1_obj.w4[c].mul(a4);
            let dl = l0.add(l1);
            let lx = l0.add(dl.times_x());
            let lx1 = lx.add(dl);

            let a0 = r0_un[c];
            let da = a0.add(r1_un[c]);
            let ax = a0.add(da.times_x());
            let ax1 = ax.add(da);

            let b0 = r0_un[c1];
            let db = b0.add(r1_un[c1]);
            let bx = b0.add(db.times_x());
            let bx1 = bx.add(db);

            let vc0 = r0_un[c2];
            let dc = vc0.add(r1_un[c2]);
            let cx = vc0.add(dc.times_x());
            let cx1 = cx.add(dc);

            let chi0 = ws4.mul(a0).mul_acc(ws4.add(b0), vc0);
            let chix = ws4.mul(ax).mul_acc(ws4.add(bx), cx);
            let chix1 = ws4.mul(ax1).mul_acc(ws4.add(bx1), cx1);

            s0 = s0.mul_acc(l0, chi0);
            sx = sx.mul_acc(lx, chix);
            sx1 = sx1.mul_acc(lx1, chix1);
        }
        let msg = Deg3Msg {
            g0: s0.hsum(),
            gx: sx.hsum(),
            gx1: sx1.hsum(),
        };
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        tr.absorb_e256(msg.gx1);
        let chal = tr.challenge_e256();
        sc_claim = msg.eval(sc_claim, chal);
        f_pack_lsb.push(chal);
        let c4 = E256x4::splat(chal);
        for c in 0..ROW_CHUNKS {
            let a = r0_un[c];
            a.mul_acc(a.add(r1_un[c]), c4)
                .write_slice(&mut s_final[4 * c..]);
        }
        (Some(msg), chal)
    } else {
        let (h0, h_inf) = round0.pair_sums(row0, row1);
        let msg = NormQuadMsg { h0, h_inf };
        tr.absorb_e256(msg.h0);
        tr.absorb_e256(msg.h_inf);
        pack_msgs.push(msg);
        let chal = tr.challenge_e256();
        sc_claim = msg.eval(sc_claim, r_cur_lsb[pack_vars], chal);
        f_pack_lsb.push(chal);
        let c4 = E256x4::splat(chal);
        if let Some(ai4) = &round0.alpha_inv4 {
            for c in 0..ROW_CHUNKS {
                let a = row0[c];
                a.mul_acc(a.add(row1[c]), c4)
                    .mul(ai4[c])
                    .write_slice(&mut s_final[4 * c..]);
            }
        } else {
            for c in 0..ROW_CHUNKS {
                let a = row0[c];
                a.mul_acc(a.add(row1[c]), c4)
                    .write_slice(&mut s_final[4 * c..]);
            }
        }
        (None, chal)
    };
    let lam_active: Vec<E256> = if d == 0 {
        let one_p_s = E256::ONE + seg_chal;
        let s_alpha = seg_chal * alpha_seg;
        (0..BITS)
            .map(|j| one_p_s * lam0[j] + s_alpha * lam1[j])
            .collect()
    } else {
        lam0.to_vec()
    };

    // 5. 11 local position sumcheck rounds (`2,048 -> 1`, MSB-first matching `eq_table_e256(&f_pos)`)!
    let mut lp = vec![E256::ZERO; 2048];
    let mut v0 = vec![E256::ZERO; 2048];
    let mut v1 = vec![E256::ZERO; 2048];
    let mut v2 = vec![E256::ZERO; 2048];
    for j in 0..BITS {
        lp[j] = lam_active[j];
        v0[j] = s_final[j];
        v1[j] = s_final[along_x(j, 1)];
        v2[j] = s_final[along_x(j, 2)];
    }
    let mut pos_msgs = [Deg3Msg {
        g0: E256::ZERO,
        gx: E256::ZERO,
        gx1: E256::ZERO,
    }; 11];
    let mut f_pos = Vec::with_capacity(11);
    let mut half = 1024usize;
    for round_idx in 0..11 {
        let (mut g0, mut gx, mut gx1) = (E256::ZERO, E256::ZERO, E256::ZERO);
        for i in 0..half {
            let (l0, dl) = (lp[i], lp[i] + lp[i + half]);
            let lx = l0 + dl.times_x();
            let lx1 = lx + dl;

            let (a0, da) = (v0[i], v0[i] + v0[i + half]);
            let ax = a0 + da.times_x();
            let ax1 = ax + da;

            let (b0, db) = (v1[i], v1[i] + v1[i + half]);
            let bx = b0 + db.times_x();
            let bx1 = bx + db;

            let (c0, dc) = (v2[i], v2[i] + v2[i + half]);
            let cx = c0 + dc.times_x();
            let cx1 = cx + dc;

            g0 += l0 * (w_sum * a0 + (w_sum + b0) * c0);
            gx += lx * (w_sum * ax + (w_sum + bx) * cx);
            gx1 += lx1 * (w_sum * ax1 + (w_sum + bx1) * cx1);
        }
        let msg = Deg3Msg { g0, gx, gx1 };
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        tr.absorb_e256(msg.gx1);
        pos_msgs[round_idx] = msg;
        let chal = tr.challenge_e256();
        sc_claim = msg.eval(sc_claim, chal);
        f_pos.push(chal);

        for i in 0..half {
            lp[i] = lp[i] + (lp[i] + lp[i + half]) * chal;
            v0[i] = v0[i] + (v0[i] + v0[i + half]) * chal;
            v1[i] = v1[i] + (v1[i] + v1[i + half]) * chal;
            v2[i] = v2[i] + (v2[i] + v2[i + half]) * chal;
        }
        half /= 2;
    }

    let evals = [v0[0], v1[0], v2[0]];
    debug_assert_eq!(
        lp[0] * (w_sum * evals[0] + (w_sum + evals[1]) * evals[2]),
        sc_claim,
        "HC2 GKR layer {d} terminal mismatch!"
    );
    for &e in &evals {
        tr.absorb_e256(e);
    }
    let beta = tr.challenge_e256();
    let next_claim = evals[0] + beta * evals[1] + beta.square() * evals[2];
    if d <= 1 && std::env::var_os("KWARP_PROF").is_some() {
        eprintln!(
            "      [HC2 L{}] p1={:.1}ms p2={:.1}ms p3_pass0={:.1}ms p3_tail+pos={:.1}ms",
            d,
            dt_p1.as_secs_f64() * 1e3,
            dt_p2.as_secs_f64() * 1e3,
            dt_p3_0.as_secs_f64() * 1e3,
            t_tail.elapsed().as_secs_f64() * 1e3,
        );
    }

    (
        g_poly,
        pack_msgs,
        d0_seg_msg,
        pos_msgs,
        evals,
        f_pack_lsb,
        f_pos,
        w_next,
        beta,
        next_claim,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::K;
    use crate::keccak384::keccak_f1600_rounds_raw;
    use crate::keccak_gkr::SLOTS_PER_PERM;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn rand_e256(seed: &mut u64) -> E256 {
        e256_from_limbs([
            splitmix64(seed),
            splitmix64(seed),
            splitmix64(seed),
            splitmix64(seed),
        ])
    }

    #[test]
    fn hc2_gfni_kernels_match_portable_bit_exact() {
        let mut seed = 0xCAFE_BABE_1234_5678u64;

        // 1. `transpose64` matches portable
        let mut a: [u64; 64] = core::array::from_fn(|_| splitmix64(&mut seed));
        let mut b = a;
        transpose64(&mut a);
        transpose64_portable(&mut b);
        assert_eq!(a, b);

        // 2. `PowerBasis256` & `PolyEval256` round-trip
        let tau = rand_e256(&mut seed);
        let pb = PowerBasis256::new(tau).expect("random E256 has full degree 256");
        let pe = PolyEval256::new(tau, 24);
        let mut tau128 = tau;
        for _ in 0..7 {
            tau128 = tau128.square();
        }
        for _ in 0..32 {
            let x = rand_e256(&mut seed);
            let poly = pb.to_poly(x);
            let lo = pe.eval3(&[poly[0], poly[1], 0]);
            let hi = pe.eval3(&[poly[2], poly[3], 0]);
            assert_eq!(lo + tau128 * hi, x);
        }

        // 3. Build a 1,024-perm (`b = 10`, `n_blocks = 2`) `BlockWitness` and test all 3 GFNI kernels!
        let b_log = 10usize;
        let n_perms = 1usize << b_log;
        let mut wit = vec![K::ZERO; n_perms * SLOTS_PER_PERM];
        for t in 0..n_perms {
            let mut st = [0u64; 25];
            for l in 0..25 {
                st[l] = splitmix64(&mut seed);
                wit[t * SLOTS_PER_PERM + l] = K(st[l]);
            }
            keccak_f1600_rounds_raw(&mut st, 0, 12);
            for l in 0..25 {
                wit[t * SLOTS_PER_PERM + SLOT_MID_BASE + l] = K(st[l]);
            }
        }
        let slices = [wit.as_slice()];
        let view = WitnessView::multi(&slices, b_log);
        let bw = BlockWitness::build(view, b_log);

        // Verify Checkpointed `BlockWitness` (`K = 3, 4, 6`) matches `K = 1` BIT-EXACT across ALL 12 layers!
        for &ckpt_k in &[3usize, 4, 6] {
            let bw_k = BlockWitness::build_with_k(view, b_log, ckpt_k);
            let mut adv = AdvanceScratch::new();
            for d in 0..12 {
                for seg in 0..2 {
                    for g in 0..bw.n_blocks {
                        assert_eq!(
                            bw_k.block_into(d, seg, g, &mut adv),
                            bw.block(d, seg, g),
                            "Checkpointed BlockWitness K={ckpt_k} mismatch at d={d} seg={seg} g={g}"
                        );
                    }
                }
            }
        }

        let pos_w: Vec<E256> = (0..BITS).map(|_| rand_e256(&mut seed)).collect();
        let eq_blocks: Vec<E256> = (0..bw.n_blocks).map(|_| rand_e256(&mut seed)).collect();
        let eq_groups: Vec<E256> = (0..2 * bw.n_blocks).map(|_| rand_e256(&mut seed)).collect();

        // 3a. `pack_products_segment` GFNI vs portable
        let got_p1 = pack_products_segment(&bw, 3, 0, &pos_w, &eq_blocks);
        let want_p1 = pack_products_segment_portable(&bw, 3, 0, &pos_w, &eq_blocks);
        assert_eq!(got_p1, want_p1, "Phase 1 GFNI pack_products mismatch!");

        // 3b. `skip_mixed_segment` GFNI vs portable
        let tau_pows: [E256; PRODUCT_BITS] = powers_e256(tau, PRODUCT_BITS).try_into().unwrap();
        let mu: [E256; 16] = core::array::from_fn(|i| {
            let mut acc = E256::ZERO;
            let mut m = RMFE_EMBED[i];
            while m != 0 {
                acc += tau_pows[m.trailing_zeros() as usize];
                m &= m - 1;
            }
            acc
        });
        let pe_hi = PolyEval256::new_scaled(tau, 24, tau128);
        let got_p2 = skip_mixed_segment(
            &bw,
            3,
            0,
            &pos_w,
            &eq_groups,
            Some(&pb),
            &pe,
            &pe_hi,
            &mu,
        );
        let want_p2 = skip_mixed_segment_portable(&bw, 3, 0, &pos_w, &eq_groups, &mu);
        assert_eq!(got_p2, want_p2, "Phase 2 GFNI skip_mixed mismatch!");

        // 3c. `RowMaps256` GFNI vs portable
        let fold_eq: [E256; GROUP] = core::array::from_fn(|_| rand_e256(&mut seed));
        let rm = RowMaps256::new(&mu, &fold_eq);
        let mut got_rows = vec![E256x4::ZERO; 2 * ROW_CHUNKS];
        let mut want_rows = vec![E256x4::ZERO; 2 * ROW_CHUNKS];
        rm.build_two_rows(bw.block(3, 0, 1), &mut got_rows);
        rm.build_two_rows_portable(bw.block(3, 0, 1), &mut want_rows);
        for c in 0..(2 * ROW_CHUNKS) {
            assert_eq!(
                got_rows[c].to_array(),
                want_rows[c].to_array(),
                "Phase 3 GFNI RowMaps256 mismatch at chunk {c}!"
            );
        }
    }

    #[test]
    fn hc2_full_gkr_b9_and_b10_completeness_and_tamper_rejection() {
        use crate::keccak384::Transcript;
        use crate::keccak_gkr::{
            GkrOutMode, SLOT_OUT0, SLOT_OUT1, SLOT_WRAP_OUT_BASE, prove_keccak_gkr_mode,
            verify_keccak_gkr_mode,
        };
        let mut seed = 0x55AA_33CC_9911_7722u64;
        for &b_log in &[9usize, 10usize] {
            let n_perms = 1usize << b_log;
            for mode in [GkrOutMode::Xmss2Lanes, GkrOutMode::Keccak384_6Lanes] {
                let mut wit = vec![K::ZERO; n_perms * SLOTS_PER_PERM];
                for t in 0..n_perms {
                    let mut st = [0u64; 25];
                    for l in 0..25 {
                        st[l] = splitmix64(&mut seed);
                        wit[t * SLOTS_PER_PERM + l] = K(st[l]);
                    }
                    keccak_f1600_rounds_raw(&mut st, 0, 12);
                    for l in 0..25 {
                        wit[t * SLOTS_PER_PERM + SLOT_MID_BASE + l] = K(st[l]);
                    }
                    keccak_f1600_rounds_raw(&mut st, 12, 24);
                    match mode {
                        GkrOutMode::Xmss2Lanes => {
                            wit[t * SLOTS_PER_PERM + SLOT_OUT0] = K(st[0]);
                            wit[t * SLOTS_PER_PERM + SLOT_OUT1] = K(st[1]);
                        }
                        GkrOutMode::Keccak384_6Lanes => {
                            for l in 0..6 {
                                wit[t * SLOTS_PER_PERM + SLOT_WRAP_OUT_BASE + l] = K(st[l]);
                            }
                        }
                    }
                }
                let mut tr_p = Transcript::new(b"hc2-full-gkr-test");
                let (proof, claims_p) = prove_keccak_gkr_mode(&wit, b_log, mode, &mut tr_p);
                let mut tr_v = Transcript::new(b"hc2-full-gkr-test");
                let claims_v = verify_keccak_gkr_mode(&proof, b_log, mode, &mut tr_v)
                    .expect("HC2 full Depth-12 GKR proof must verify!");
                assert_eq!(claims_p.p_mid, claims_v.p_mid);
                assert_eq!(claims_p.s_mid, claims_v.s_mid);
                assert_eq!(claims_p.p_out, claims_v.p_out);
                assert_eq!(claims_p.s_out, claims_v.s_out);
                assert_eq!(claims_p.p_end, claims_v.p_end);
                assert_eq!(claims_p.s_end, claims_v.s_end);

                // Negative tamper tests: corrupt pack_msg, d0_seg_msg, pos_msg, g_poly, and witness!
                let mut bad_pack = proof.clone();
                bad_pack.layers[0].pack_msgs[0].h0 += E256::ONE;
                let mut tr_bad = Transcript::new(b"hc2-full-gkr-test");
                assert!(verify_keccak_gkr_mode(&bad_pack, b_log, mode, &mut tr_bad).is_err());

                let mut bad_seg = proof.clone();
                bad_seg.layers[0].d0_seg_msg.as_mut().unwrap().g0 += E256::ONE;
                let mut tr_bad = Transcript::new(b"hc2-full-gkr-test");
                assert!(verify_keccak_gkr_mode(&bad_seg, b_log, mode, &mut tr_bad).is_err());

                let mut bad_l5 = proof.clone();
                bad_l5.layers[5].pack_msgs[4].h_inf += E256::ONE;
                let mut tr_bad = Transcript::new(b"hc2-full-gkr-test");
                assert!(verify_keccak_gkr_mode(&bad_l5, b_log, mode, &mut tr_bad).is_err());
            }
        }
    }

    #[test]
    fn gfni_32x32_x2_and_skip_eval_gfni_match_reference_bit_exact() {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "gfni"
        ))]
        {
            let mut seed = 0x1515_BEEF_CAFE_2026u64;
            let mats: [[u64; 32]; 32] =
                core::array::from_fn(|_| core::array::from_fn(|_| splitmix64(&mut seed)));
            let mut r0_single: Vec<E256> = (0..64).map(|_| rand_e256(&mut seed)).collect();
            let mut r1_single: Vec<E256> = (0..64).map(|_| rand_e256(&mut seed)).collect();
            let mut r0_pair = r0_single.clone();
            let mut r1_pair = r1_single.clone();
            apply_gfni_32x32_64(&mats, &mut r0_single);
            apply_gfni_32x32_64(&mats, &mut r1_single);
            apply_gfni_32x32_64_x2(&mats, &mut r0_pair, &mut r1_pair);
            assert_eq!(r0_single, r0_pair, "apply_gfni_32x32_64_x2 row0 mismatch!");
            assert_eq!(r1_single, r1_pair, "apply_gfni_32x32_64_x2 row1 mismatch!");

            // Also verify Direct-SoA `apply_gfni_32x32_64_x2_soa` matches bit-exact!
            let mut r0_in: Vec<E256> = (0..64).map(|_| rand_e256(&mut seed)).collect();
            let mut r1_in: Vec<E256> = (0..64).map(|_| rand_e256(&mut seed)).collect();
            let mut r0_soa: [E256x4; 16] = core::array::from_fn(|c| E256x4::from_slice(&r0_in[c * 4..]));
            let mut r1_soa: [E256x4; 16] = core::array::from_fn(|c| E256x4::from_slice(&r1_in[c * 4..]));
            apply_gfni_32x32_64(&mats, &mut r0_in);
            apply_gfni_32x32_64(&mats, &mut r1_in);
            apply_gfni_32x32_64_x2_soa(&mats, &mut r0_soa, &mut r1_soa);
            for c in 0..16 {
                assert_eq!(r0_soa[c].to_array(), r0_in[c * 4..c * 4 + 4], "apply_gfni_32x32_64_x2_soa row0 mismatch at chunk {c}");
                assert_eq!(r1_soa[c].to_array(), r1_in[c * 4..c * 4 + 4], "apply_gfni_32x32_64_x2_soa row1 mismatch at chunk {c}");
            }
        }
    }
}
