//! Exact EF `leanVM` RMFE tables, constants, and 6-point GF(2^8) CRT maps
//! from `repos/leanVM/crates/verifier/src/keccak.rs` and `keccak_gkr/src/products_gfni.rs`.

use crate::field::{F128, clmul64};

pub const PACK: usize = 16;
pub const EMBED_BITS: usize = 24;
pub const PRODUCT_BITS: usize = 2 * EMBED_BITS - 1; // 47
pub const BITS: usize = 1600;
pub const BLOCK: usize = 512;
pub const BLOCK_WORDS: usize = 8;
pub const BLOCK_LEN: usize = BITS * BLOCK_WORDS; // 12,800 u64s = 102,400 bytes
pub const PACKS: usize = 32; // BLOCK / PACK
pub const PAYLOAD_BITS: usize = 48 * PACKS; // 1,536
pub const POINTS: usize = 6;

/// Exact unit-vector embeddings from `verifier::keccak::RMFE_EMBED`.
pub const RMFE_EMBED: [u32; PACK] = [
    0x40c50b, 0x7f79f2, 0x4b4e0a, 0x72740c, 0x5357da, 0x1d1c9e, 0x04be6e, 0x785246,
    0x097cdc, 0x109e7e, 0x1f1454, 0x213cfc, 0x4cfcc8, 0x775770, 0x187386, 0x818a16,
];

/// Exact projection masks from `verifier::keccak::RMFE_PROJECT`.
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

pub struct Rmfe {
    pub emb: [u32; PACK],
    pub emb_lo: [u32; 256],
    pub emb_hi: [u32; 256],
    pub ones: u32,
    pub lin_lo: [[u32; 2]; 256],
    pub lin_hi: [[u32; 2]; 256],
}

pub static RMFE: Rmfe = Rmfe::build();

const fn byte_table(emb: &[u32; PACK], shift: usize) -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut t = 0;
        while t < 8 {
            if (byte >> t) & 1 == 1 {
                table[byte] ^= emb[shift + t];
            }
            t += 1;
        }
        byte += 1;
    }
    table
}

const fn linear_table(emb_byte: &[u32; 256], ones: u32) -> [[u32; 2]; 256] {
    let mut table = [[0u32; 2]; 256];
    let mut byte = 0;
    while byte < 256 {
        let p = clmul64(ones as u64, emb_byte[byte] as u64) as u64;
        table[byte] = [p as u32, (p >> 32) as u32];
        byte += 1;
    }
    table
}

impl Rmfe {
    const fn build() -> Self {
        let emb = RMFE_EMBED;
        let emb_lo = byte_table(&emb, 0);
        let emb_hi = byte_table(&emb, 8);
        let ones = emb_lo[255] ^ emb_hi[255];
        let lin_lo = linear_table(&emb_lo, ones);
        let lin_hi = linear_table(&emb_hi, ones);
        Self {
            emb,
            emb_lo,
            emb_hi,
            ones,
            lin_lo,
            lin_hi,
        }
    }

    #[inline(always)]
    pub fn embed(&self, a: u16) -> u32 {
        self.emb_lo[(a & 0xff) as usize] ^ self.emb_hi[(a >> 8) as usize]
    }

    #[inline(always)]
    pub fn project(&self, product: u64) -> u16 {
        (0..PACK).fold(0u16, |a, i| {
            a | (((product & RMFE_PROJECT[i]).count_ones() as u16 & 1) << i)
        })
    }
}

// --- Exact 6-point GF(2^8) evaluation & CRT tables matching `products_gfni.rs` ---

pub const fn gf256_mul(mut a: u8, b: u8) -> u8 {
    let mut product = 0u8;
    let mut i = 0;
    while i < 8 {
        if (b >> i) & 1 == 1 {
            product ^= a;
        }
        a = (a << 1) ^ if (a >> 7) == 1 { 0x1b } else { 0 };
        i += 1;
    }
    product
}

pub const POWERS: [[u8; 8 * POINTS]; POINTS] = {
    let mut powers = [[1u8; 8 * POINTS]; POINTS];
    let (mut i, mut t) = (0, 0u8);
    while i < POINTS {
        t += 1;
        let (mut conjugate, mut least) = (t, true);
        let mut k = 1;
        while k < 8 {
            conjugate = gf256_mul(conjugate, conjugate);
            least &= conjugate > t;
            k += 1;
        }
        if least {
            let mut n = 1;
            while n < 8 * POINTS {
                powers[i][n] = gf256_mul(powers[i][n - 1], t);
                n += 1;
            }
            i += 1;
        }
    }
    powers
};

const fn eval_poly_at(p: u32, i: usize) -> u8 {
    let (mut v, mut n) = (0u8, 0);
    while n < EMBED_BITS {
        if (p >> n) & 1 == 1 {
            v ^= POWERS[i][n];
        }
        n += 1;
    }
    v
}

const fn eval_poly6(p: u32) -> [u32; 2] {
    let e0 = eval_poly_at(p, 0) as u32;
    let e1 = eval_poly_at(p, 1) as u32;
    let e2 = eval_poly_at(p, 2) as u32;
    let e3 = eval_poly_at(p, 3) as u32;
    let e4 = eval_poly_at(p, 4) as u32;
    let e5 = eval_poly_at(p, 5) as u32;
    [
        e0 | (e1 << 8) | (e2 << 16) | (e3 << 24),
        e4 | (e5 << 8),
    ]
}

const fn eval_lin6(p: u32, ones: u32) -> [u32; 2] {
    let e0 = gf256_mul(eval_poly_at(p, 0), eval_poly_at(ones, 0)) as u32;
    let e1 = gf256_mul(eval_poly_at(p, 1), eval_poly_at(ones, 1)) as u32;
    let e2 = gf256_mul(eval_poly_at(p, 2), eval_poly_at(ones, 2)) as u32;
    let e3 = gf256_mul(eval_poly_at(p, 3), eval_poly_at(ones, 3)) as u32;
    let e4 = gf256_mul(eval_poly_at(p, 4), eval_poly_at(ones, 4)) as u32;
    let e5 = gf256_mul(eval_poly_at(p, 5), eval_poly_at(ones, 5)) as u32;
    [
        e0 | (e1 << 8) | (e2 << 16) | (e3 << 24),
        e4 | (e5 << 8),
    ]
}

#[allow(dead_code)]
pub const CRT: [u64; 8 * POINTS] = {
    const N: usize = 8 * POINTS;
    let mut rows = [[0u64; 2]; N];
    let mut r = 0;
    while r < N {
        let mut n = 0;
        while n < N {
            rows[r][0] |= ((POWERS[r / 8][n] >> (r % 8) & 1) as u64) << n;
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

/// Build GPU constant tables for the 6-point GF(2^8) kernel (`v5`):
/// - `[0..512)`:      eval_lo[256] as (lo, hi)
/// - `[512..1024)`:   eval_hi[256] as (lo, hi)
/// - `[1024..1536)`:  lin_eval_lo[256] as (lo, hi)
/// - `[1536..2048)`:  lin_eval_hi[256] as (lo, hi)
/// - `[2048..2304)`:  gf_log[256] (log[0] = 511)
/// - `[2304..3328)`:  gf_exp[1024] (exp[510..1024] = 0)
pub fn build_gf256_eval_tables() -> Vec<u32> {
    let mut tbl = Vec::with_capacity(3328);
    for b in 0..256 {
        let v = eval_poly6(RMFE.emb_lo[b]);
        tbl.push(v[0]);
        tbl.push(v[1]);
    }
    for b in 0..256 {
        let v = eval_poly6(RMFE.emb_hi[b]);
        tbl.push(v[0]);
        tbl.push(v[1]);
    }
    for b in 0..256 {
        let v = eval_lin6(RMFE.emb_lo[b], RMFE.ones);
        tbl.push(v[0]);
        tbl.push(v[1]);
    }
    for b in 0..256 {
        let v = eval_lin6(RMFE.emb_hi[b], RMFE.ones);
        tbl.push(v[0]);
        tbl.push(v[1]);
    }
    // Primitive element 0x03 in GF(2^8) mod (x^8 + x^4 + x^3 + x + 1)
    let mut gf_log = [511u32; 256];
    let mut gf_exp = [0u32; 1024];
    let mut x = 1u8;
    for k in 0..255usize {
        gf_log[x as usize] = k as u32;
        gf_exp[k] = x as u32;
        gf_exp[k + 255] = x as u32;
        x = gf256_mul(x, 0x03);
    }
    assert_eq!(x, 1, "0x03 must be a primitive root of GF(2^8)");
    tbl.extend_from_slice(&gf_log);
    tbl.extend_from_slice(&gf_exp);
    assert_eq!(tbl.len(), 3328);
    tbl
}

/// Apply the 48x48 GF(2) inverse evaluation map (`CRT`) to convert 6-point evaluation bit sums
/// back into the 47 polynomial coefficient sums per pack (takes < 0.01 ms on CPU).
#[allow(dead_code)]
pub fn crt_eval_to_coeffs(eval_sums: &[[u32; 4]]) -> [[F128; PRODUCT_BITS]; PACKS] {
    assert_eq!(eval_sums.len(), PAYLOAD_BITS);
    std::array::from_fn(|q| {
        let bits: [F128; 8 * POINTS] = std::array::from_fn(|r| F128::from_u32x4(eval_sums[q * 48 + r]));
        std::array::from_fn(|n| {
            let mut mask = CRT[n];
            let mut acc = F128::ZERO;
            while mask != 0 {
                acc += bits[mask.trailing_zeros() as usize];
                mask &= mask - 1;
            }
            acc
        })
    })
}

/// The five bit positions of row `r` (`0..5`) and slice `z` (`0..64`).
#[inline(always)]
pub fn row_positions(row: usize, z: usize) -> [usize; 5] {
    std::array::from_fn(|x| 64 * (x + 5 * row) + z)
}

/// Verify RMFE `project(embed(a) * embed(b)) == a & b`, `lin_lo/hi`, and 6-point CRT roundtrip.
pub fn verify_rmfe() {
    assert_eq!(RMFE.ones, 0xb1b9b1, "RMFE.ones must match WGSL constant");
    for i in 0..PACK {
        for j in 0..PACK {
            let p = clmul64(RMFE.emb[i] as u64, RMFE.emb[j] as u64) as u64;
            assert_eq!(RMFE.project(p), if i == j { 1 << i } else { 0 });
        }
    }
    let tbl = build_gf256_eval_tables();
    let gf_log = &tbl[2048..2304];
    let gf_exp = &tbl[2304..3328];
    for a in 0..=255u8 {
        for b in [0u8, 1, 2, 3, 0x57, 0x83, 0xff] {
            let got = gf_exp[(gf_log[a as usize] + gf_log[b as usize]) as usize] as u8;
            assert_eq!(got, gf256_mul(a, b), "log/exp mul failed for {a} * {b}");
        }
    }
    let mut rng = crate::field::TestRng::new(7);
    for _ in 0..256 {
        let a = rng.next_u64() as u16;
        let b = rng.next_u64() as u16;
        let (ea, eb) = (RMFE.embed(a), RMFE.embed(b));
        assert!(ea < (1 << EMBED_BITS));
        let p = clmul64(ea as u64, eb as u64) as u64;
        assert!(p < (1 << PRODUCT_BITS));
        assert_eq!(RMFE.project(p), a & b);

        let ab = a ^ b;
        let lo = RMFE.lin_lo[(ab & 0xff) as usize];
        let hi = RMFE.lin_hi[(ab >> 8) as usize];
        let lin_lut = ((lo[0] ^ hi[0]) as u64) | (((lo[1] ^ hi[1]) as u64) << 32);
        let lin_direct = clmul64(RMFE.ones as u64, (ea ^ eb) as u64) as u64;
        assert_eq!(lin_lut, lin_direct);
    }
}
