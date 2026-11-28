//! Exact CPU reference implementations bit-identical to `prototypes/keccak-warp-v1/src/`:
//! - `K`, `E128`, `E256` binary field tower (`field.rs`)
//! - Standard 24-round Keccak-f[1600], Keccak-384, SHA3-384, Merkle tree, Transcript (`keccak384.rs`, `merkle.rs`)
//! - Lin-Chung-Han Additive NTT (`ntt.rs`)
//! - 7-Factor CRT RMFE & Depth-12 E256 Keccak GKR (`keccak_gkr.rs`)
//! - WARP M=8 linear-time accumulation (`warp.rs`)

#![allow(dead_code)]

use std::ops::{Add, AddAssign, Mul, MulAssign, Sub, SubAssign};
use std::sync::OnceLock;

use rayon::prelude::*;

// =============================================================================
// 1. Binary Field Tower: K = GF(2^64), E128 = K[y]/(y^2+xy+1), E256 = E128[z]/(z^2+xz+y)
// =============================================================================

#[inline]
const fn clmul_low_sw(a: u64, b: u64) -> u64 {
    const M0: u64 = 0x1111_1111_1111_1111;
    const M1: u64 = M0 << 1;
    const M2: u64 = M0 << 2;
    const M3: u64 = M0 << 3;
    let (x0, x1, x2, x3) = (a & M0, a & M1, a & M2, a & M3);
    let (y0, y1, y2, y3) = (b & M0, b & M1, b & M2, b & M3);
    let z0 = x0.wrapping_mul(y0) ^ x1.wrapping_mul(y3) ^ x2.wrapping_mul(y2) ^ x3.wrapping_mul(y1);
    let z1 = x0.wrapping_mul(y1) ^ x1.wrapping_mul(y0) ^ x2.wrapping_mul(y3) ^ x3.wrapping_mul(y2);
    let z2 = x0.wrapping_mul(y2) ^ x1.wrapping_mul(y1) ^ x2.wrapping_mul(y0) ^ x3.wrapping_mul(y3);
    let z3 = x0.wrapping_mul(y3) ^ x1.wrapping_mul(y2) ^ x2.wrapping_mul(y1) ^ x3.wrapping_mul(y0);
    (z0 & M0) | (z1 & M1) | (z2 & M2) | (z3 & M3)
}

#[inline]
const fn clmul_sw(a: u64, b: u64) -> u128 {
    let low = clmul_low_sw(a, b);
    let high = clmul_low_sw(a.reverse_bits(), b.reverse_bits()).reverse_bits() >> 1;
    ((high as u128) << 64) | (low as u128)
}

#[inline(always)]
pub fn clmul(a: u64, b: u64) -> u128 {
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    unsafe {
        use core::arch::x86_64::{_mm_clmulepi64_si128, _mm_cvtsi64_si128};
        let va = _mm_cvtsi64_si128(a as i64);
        let vb = _mm_cvtsi64_si128(b as i64);
        let prod = _mm_clmulepi64_si128(va, vb, 0x00);
        core::mem::transmute::<_, u128>(prod)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
    {
        clmul_sw(a, b)
    }
}

#[inline(always)]
pub fn spread(a: u64) -> u128 {
    clmul(a, a)
}

#[inline(always)]
pub const fn reduce(p: u128) -> u64 {
    let (lo, hi) = (p as u64, (p >> 64) as u64);
    let spill = (hi >> 63) ^ (hi >> 61) ^ (hi >> 60);
    let v = hi ^ spill;
    lo ^ v ^ (v << 1) ^ (v << 3) ^ (v << 4)
}

#[inline(always)]
pub const fn times_x(value: u64) -> u64 {
    (value << 1) ^ (0u64.wrapping_sub(value >> 63) & 0x1B)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct K(pub u64);

impl K {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);
    pub const X: Self = Self(2);

    #[inline(always)]
    pub const fn to_u32x2(self) -> [u32; 2] {
        [self.0 as u32, (self.0 >> 32) as u32]
    }
    #[inline(always)]
    pub const fn from_u32x2(v: [u32; 2]) -> Self {
        Self((v[0] as u64) | ((v[1] as u64) << 32))
    }
    #[inline(always)]
    pub const fn to_le_bytes(self) -> [u8; 8] {
        self.0.to_le_bytes()
    }
    #[inline(always)]
    pub fn square(self) -> Self {
        Self(reduce(spread(self.0)))
    }
    pub fn inv(self) -> Self {
        let sq = |mut v: Self, n: u32| {
            for _ in 0..n {
                v = v.square();
            }
            v
        };
        let t1 = self;
        let t2 = sq(t1, 1) * t1;
        let t3 = sq(t2, 1) * t1;
        let t6 = sq(t3, 3) * t3;
        let t12 = sq(t6, 6) * t6;
        let t24 = sq(t12, 12) * t12;
        let t48 = sq(t24, 24) * t24;
        let t60 = sq(t48, 12) * t12;
        let t63 = sq(t60, 3) * t3;
        sq(t63, 1)
    }
}

impl Add for K {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self { Self(self.0 ^ rhs.0) }
}
impl AddAssign for K {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) { self.0 ^= rhs.0; }
}
impl Sub for K {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self { Self(self.0 ^ rhs.0) }
}
impl SubAssign for K {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) { self.0 ^= rhs.0; }
}
impl Mul for K {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self { Self(reduce(clmul(self.0, rhs.0))) }
}
impl MulAssign for K {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) { *self = *self * rhs; }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct E128 {
    pub c0: u64,
    pub c1: u64,
}

impl E128 {
    pub const ZERO: Self = Self { c0: 0, c1: 0 };
    pub const ONE: Self = Self { c0: 1, c1: 0 };
    pub const X: Self = Self { c0: 2, c1: 0 };
    pub const Y: Self = Self { c0: 0, c1: 1 };

    #[inline(always)]
    pub const fn new(c0: u64, c1: u64) -> Self { Self { c0, c1 } }
    #[inline(always)]
    pub const fn times_x(self) -> Self { Self::new(times_x(self.c0), times_x(self.c1)) }
    #[inline(always)]
    pub const fn times_y(self) -> Self { Self::new(self.c1, self.c0 ^ times_x(self.c1)) }
    #[inline(always)]
    pub fn square(self) -> Self {
        let s0 = spread(self.c0);
        let s1 = spread(self.c1);
        Self::new(reduce(s0 ^ s1), reduce(s1 << 1))
    }
    #[inline(always)]
    pub const fn frobenius(self) -> Self { Self::new(self.c0 ^ times_x(self.c1), self.c1) }
    pub fn inv(self) -> Self {
        let m = self.frobenius();
        let norm = self * m;
        m * K(norm.c0).inv()
    }
}

impl Add for E128 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self { Self::new(self.c0 ^ rhs.c0, self.c1 ^ rhs.c1) }
}
impl AddAssign for E128 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) { self.c0 ^= rhs.c0; self.c1 ^= rhs.c1; }
}
impl Mul for E128 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let p0 = clmul(self.c0, rhs.c0);
        let p1 = clmul(self.c1, rhs.c1);
        let mid = clmul(self.c0 ^ self.c1, rhs.c0 ^ rhs.c1) ^ p0 ^ p1;
        Self::new(reduce(p0 ^ p1), reduce(mid ^ (p1 << 1)))
    }
}
impl Mul<K> for E128 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: K) -> Self {
        Self::new(reduce(clmul(self.c0, rhs.0)), reduce(clmul(self.c1, rhs.0)))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct E256 {
    pub c0: E128,
    pub c1: E128,
}

impl E256 {
    pub const ZERO: Self = Self { c0: E128::ZERO, c1: E128::ZERO };
    pub const ONE: Self = Self { c0: E128::ONE, c1: E128::ZERO };

    #[inline(always)]
    pub const fn new(c0: E128, c1: E128) -> Self { Self { c0, c1 } }
    #[inline(always)]
    pub const fn from_limbs(limbs: [u64; 4]) -> Self {
        Self { c0: E128::new(limbs[0], limbs[1]), c1: E128::new(limbs[2], limbs[3]) }
    }
    #[inline(always)]
    pub const fn to_limbs(self) -> [u64; 4] {
        [self.c0.c0, self.c0.c1, self.c1.c0, self.c1.c1]
    }
    #[inline(always)]
    pub const fn to_u32x8(self) -> [u32; 8] {
        [
            self.c0.c0 as u32, (self.c0.c0 >> 32) as u32,
            self.c0.c1 as u32, (self.c0.c1 >> 32) as u32,
            self.c1.c0 as u32, (self.c1.c0 >> 32) as u32,
            self.c1.c1 as u32, (self.c1.c1 >> 32) as u32,
        ]
    }
    #[inline(always)]
    pub const fn from_u32x8(v: [u32; 8]) -> Self {
        Self::from_limbs([
            (v[0] as u64) | ((v[1] as u64) << 32),
            (v[2] as u64) | ((v[3] as u64) << 32),
            (v[4] as u64) | ((v[5] as u64) << 32),
            (v[6] as u64) | ((v[7] as u64) << 32),
        ])
    }
    #[inline(always)]
    pub fn to_le_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        let l = self.to_limbs();
        for i in 0..4 {
            out[i * 8..(i + 1) * 8].copy_from_slice(&l[i].to_le_bytes());
        }
        out
    }
    #[inline(always)]
    pub const fn times_x(self) -> Self { Self::new(self.c0.times_x(), self.c1.times_x()) }
    #[inline(always)]
    pub const fn times_x2(self) -> Self { self.times_x().times_x() }
    #[inline(always)]
    pub fn square(self) -> Self {
        let s0 = self.c0.square();
        let s1 = self.c1.square();
        Self::new(s0 + s1.times_y(), s1.times_x())
    }
    #[inline(always)]
    pub const fn frobenius(self) -> Self {
        Self::new(
            E128::new(self.c0.c0 ^ times_x(self.c1.c0), self.c0.c1 ^ times_x(self.c1.c1)),
            self.c1,
        )
    }
    pub fn inv(self) -> Self {
        let conj = self.frobenius();
        let norm = self * conj;
        let norm_inv = norm.c0.inv();
        Self::new(conj.c0 * norm_inv, conj.c1 * norm_inv)
    }

    /// Unique square root in `GF(2^256)` (`x^{2^{255}}`), via precomputed 32x256 byte-linear LUT (~15 ns).
    #[inline]
    pub fn sqrt(self) -> Self {
        static SQRT_LUT: OnceLock<Vec<[E256; 256]>> = OnceLock::new();
        let lut = SQRT_LUT.get_or_init(|| {
            let mut tables = vec![[E256::ZERO; 256]; 32];
            for byte_idx in 0..32 {
                let limb = byte_idx >> 3;
                let shift = (byte_idx & 7) * 8;
                for bit in 0..8 {
                    let mut limbs = [0u64; 4];
                    limbs[limb] = 1u64 << (shift + bit);
                    let mut v = E256::from_limbs(limbs);
                    for _ in 0..255 {
                        v = v.square();
                    }
                    let step = 1usize << bit;
                    for m in 0..step {
                        tables[byte_idx][m + step] = tables[byte_idx][m] + v;
                    }
                }
            }
            tables
        });
        let bytes = self.to_le_bytes();
        let mut acc = E256::ZERO;
        for i in 0..32 {
            acc += lut[i][bytes[i] as usize];
        }
        acc
    }
}

impl From<K> for E256 {
    #[inline(always)]
    fn from(v: K) -> Self { Self::new(E128::new(v.0, 0), E128::ZERO) }
}
impl Add for E256 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self { Self::new(self.c0 + rhs.c0, self.c1 + rhs.c1) }
}
impl AddAssign for E256 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) { self.c0 += rhs.c0; self.c1 += rhs.c1; }
}
impl Mul for E256 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let p0 = self.c0 * rhs.c0;
        let p1 = self.c1 * rhs.c1;
        let mid = (self.c0 + self.c1) * (rhs.c0 + rhs.c1) + p0 + p1;
        Self::new(p0 + p1.times_y(), mid + p1.times_x())
    }
}
impl Mul<K> for E256 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: K) -> Self { Self::new(self.c0 * rhs, self.c1 * rhs) }
}
impl MulAssign for E256 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) { *self = *self * rhs; }
}

pub fn powers_e256(base: E256, count: usize) -> Vec<E256> {
    let mut out = Vec::with_capacity(count);
    let mut cur = E256::ONE;
    for _ in 0..count {
        out.push(cur);
        cur *= base;
    }
    out
}

pub fn eq_table_e256(r: &[E256]) -> Vec<E256> {
    let mut cur = vec![E256::ONE];
    for &ri in r {
        let one_p_r = E256::ONE + ri;
        let mut next = Vec::with_capacity(cur.len() * 2);
        for &v in &cur {
            next.push(v * one_p_r);
            next.push(v * ri);
        }
        cur = next;
    }
    cur
}

// =============================================================================
// 2. Standard 24-Round Keccak-f[1600], Keccak-384, SHA3-384, Merkle Tree, Transcript
// =============================================================================

pub const KECCAK384_RATE: usize = 104;
pub const DIGEST_BYTES: usize = 48;
pub type Digest384 = [u8; DIGEST_BYTES];

pub const RC: [u64; 24] = [
    0x0000_0000_0000_0001, 0x0000_0000_0000_8082, 0x8000_0000_0000_808a, 0x8000_0000_8000_8000,
    0x0000_0000_0000_808b, 0x0000_0000_8000_0001, 0x8000_0000_8000_8081, 0x8000_0000_0000_8009,
    0x0000_0000_0000_008a, 0x0000_0000_0000_0088, 0x0000_0000_8000_8009, 0x0000_0000_8000_000a,
    0x0000_0000_8000_808b, 0x8000_0000_0000_008b, 0x8000_0000_0000_8089, 0x8000_0000_0000_8003,
    0x8000_0000_0000_8002, 0x8000_0000_0000_0080, 0x0000_0000_0000_800a, 0x8000_0000_8000_000a,
    0x8000_0000_8000_8081, 0x8000_0000_0000_8080, 0x0000_0000_8000_0001, 0x8000_0000_8000_8008,
];

#[inline]
pub fn keccak_f1600_rounds_raw(s: &mut [u64; 25], start: usize, end: usize) {
    for &rc in &RC[start..end] {
        let c0 = s[0] ^ s[5] ^ s[10] ^ s[15] ^ s[20];
        let c1 = s[1] ^ s[6] ^ s[11] ^ s[16] ^ s[21];
        let c2 = s[2] ^ s[7] ^ s[12] ^ s[17] ^ s[22];
        let c3 = s[3] ^ s[8] ^ s[13] ^ s[18] ^ s[23];
        let c4 = s[4] ^ s[9] ^ s[14] ^ s[19] ^ s[24];

        let d0 = c4 ^ c1.rotate_left(1);
        let d1 = c0 ^ c2.rotate_left(1);
        let d2 = c1 ^ c3.rotate_left(1);
        let d3 = c2 ^ c4.rotate_left(1);
        let d4 = c3 ^ c0.rotate_left(1);

        s[0] ^= d0; s[5] ^= d0; s[10] ^= d0; s[15] ^= d0; s[20] ^= d0;
        s[1] ^= d1; s[6] ^= d1; s[11] ^= d1; s[16] ^= d1; s[21] ^= d1;
        s[2] ^= d2; s[7] ^= d2; s[12] ^= d2; s[17] ^= d2; s[22] ^= d2;
        s[3] ^= d3; s[8] ^= d3; s[13] ^= d3; s[18] ^= d3; s[23] ^= d3;
        s[4] ^= d4; s[9] ^= d4; s[14] ^= d4; s[19] ^= d4; s[24] ^= d4;

        let mut b = [0u64; 25];
        b[0] = s[0];
        b[10] = s[1].rotate_left(1);
        b[20] = s[2].rotate_left(62);
        b[5] = s[3].rotate_left(28);
        b[15] = s[4].rotate_left(27);
        b[16] = s[5].rotate_left(36);
        b[1] = s[6].rotate_left(44);
        b[11] = s[7].rotate_left(6);
        b[21] = s[8].rotate_left(55);
        b[6] = s[9].rotate_left(20);
        b[7] = s[10].rotate_left(3);
        b[17] = s[11].rotate_left(10);
        b[2] = s[12].rotate_left(43);
        b[12] = s[13].rotate_left(25);
        b[22] = s[14].rotate_left(39);
        b[23] = s[15].rotate_left(41);
        b[8] = s[16].rotate_left(45);
        b[18] = s[17].rotate_left(15);
        b[3] = s[18].rotate_left(21);
        b[13] = s[19].rotate_left(8);
        b[14] = s[20].rotate_left(18);
        b[24] = s[21].rotate_left(2);
        b[9] = s[22].rotate_left(61);
        b[19] = s[23].rotate_left(56);
        b[4] = s[24].rotate_left(14);

        for row in 0..5 {
            let r = row * 5;
            s[r] = b[r] ^ ((!b[r + 1]) & b[r + 2]);
            s[r + 1] = b[r + 1] ^ ((!b[r + 2]) & b[r + 3]);
            s[r + 2] = b[r + 2] ^ ((!b[r + 3]) & b[r + 4]);
            s[r + 3] = b[r + 3] ^ ((!b[r + 4]) & b[r]);
            s[r + 4] = b[r + 4] ^ ((!b[r]) & b[r + 1]);
        }
        s[0] ^= rc;
    }
}

#[inline]
pub fn keccak_f1600_raw(s: &mut [u64; 25]) {
    keccak_f1600_rounds_raw(s, 0, 24);
}

pub fn sponge_384(data: &[u8], domain_byte: u8) -> Digest384 {
    let mut state = [0u64; 25];
    let mut chunks = data.chunks_exact(KECCAK384_RATE);
    for chunk in &mut chunks {
        for i in 0..13 {
            state[i] ^= u64::from_le_bytes(chunk[i * 8..(i + 1) * 8].try_into().unwrap());
        }
        keccak_f1600_raw(&mut state);
    }
    let rem = chunks.remainder();
    let mut block = [0u8; KECCAK384_RATE];
    block[..rem.len()].copy_from_slice(rem);
    block[rem.len()] ^= domain_byte;
    block[KECCAK384_RATE - 1] ^= 0x80;
    for i in 0..13 {
        state[i] ^= u64::from_le_bytes(block[i * 8..(i + 1) * 8].try_into().unwrap());
    }
    keccak_f1600_raw(&mut state);
    let mut out = [0u8; DIGEST_BYTES];
    for i in 0..6 {
        out[i * 8..(i + 1) * 8].copy_from_slice(&state[i].to_le_bytes());
    }
    out
}

pub fn sha3_384(data: &[u8]) -> Digest384 { sponge_384(data, 0x06) }

/// Lane-aligned Keccak-384 Merkle leaf hash (`payload || 0x00 || pad_byte ... 0x80`),
/// 100% bit-exact with Track 2 M7 `prototypes/keccak-warp-v1/src/keccak384.rs`.
pub fn hash_leaf_384_raw(payload: &[u8], pad_byte: u8) -> Digest384 {
    let mut state = [0u64; 25];
    let mut buf = [0u8; KECCAK384_RATE];
    let mut pos = 0usize;
    let mut offset = 0usize;
    while offset < payload.len() {
        let take = (KECCAK384_RATE - pos).min(payload.len() - offset);
        buf[pos..pos + take].copy_from_slice(&payload[offset..offset + take]);
        pos += take;
        offset += take;
        if pos == KECCAK384_RATE {
            for i in 0..13 {
                state[i] ^= u64::from_le_bytes(buf[i * 8..(i + 1) * 8].try_into().unwrap());
            }
            keccak_f1600_raw(&mut state);
            buf = [0u8; KECCAK384_RATE];
            pos = 0;
        }
    }
    // Trailing 0x00 domain tag (prefix-free vs compress_384's trailing 0x01)
    buf[pos] = 0x00;
    pos += 1;
    if pos == KECCAK384_RATE {
        for i in 0..13 {
            state[i] ^= u64::from_le_bytes(buf[i * 8..(i + 1) * 8].try_into().unwrap());
        }
        keccak_f1600_raw(&mut state);
        buf = [0u8; KECCAK384_RATE];
        pos = 0;
    }
    buf[pos] ^= pad_byte;
    buf[KECCAK384_RATE - 1] ^= 0x80;
    for i in 0..13 {
        state[i] ^= u64::from_le_bytes(buf[i * 8..(i + 1) * 8].try_into().unwrap());
    }
    keccak_f1600_raw(&mut state);
    let mut out = [0u8; DIGEST_BYTES];
    for i in 0..6 {
        out[i * 8..(i + 1) * 8].copy_from_slice(&state[i].to_le_bytes());
    }
    out
}

/// Lane-aligned single-permutation Keccak-384 Merkle internal compression (`left || right || 0x01`),
/// 100% bit-exact with Track 2 M7 `prototypes/keccak-warp-v1/src/keccak384.rs` (`COMPRESS_384_PAD_LANE12`).
pub fn compress_384_raw(left: &Digest384, right: &Digest384, pad_byte: u8) -> Digest384 {
    let mut state = [0u64; 25];
    for i in 0..6 {
        state[i] = u64::from_le_bytes(left[i * 8..(i + 1) * 8].try_into().unwrap());
        state[6 + i] = u64::from_le_bytes(right[i * 8..(i + 1) * 8].try_into().unwrap());
    }
    state[12] = 0x01u64 | ((pad_byte as u64) << 8) | 0x8000_0000_0000_0000u64;
    keccak_f1600_raw(&mut state);
    let mut out = [0u8; DIGEST_BYTES];
    for i in 0..6 {
        out[i * 8..(i + 1) * 8].copy_from_slice(&state[i].to_le_bytes());
    }
    out
}

pub fn merkle_root_cpu(leaf_data: &[u8], leaf_stride: usize, pad_byte: u8) -> Digest384 {
    let num_leaves = leaf_data.len() / leaf_stride;
    assert!(num_leaves.is_power_of_two() && num_leaves >= 2);
    let mut cur: Vec<Digest384> = (0..num_leaves)
        .into_par_iter()
        .map(|i| hash_leaf_384_raw(&leaf_data[i * leaf_stride..(i + 1) * leaf_stride], pad_byte))
        .collect();
    while cur.len() > 1 {
        let next: Vec<Digest384> = (0..cur.len() / 2)
            .into_par_iter()
            .map(|i| compress_384_raw(&cur[2 * i], &cur[2 * i + 1], pad_byte))
            .collect();
        cur = next;
    }
    cur[0]
}

#[derive(Clone)]
pub struct Transcript {
    state: [u64; 25],
    buf: [u8; KECCAK384_RATE],
    pos: usize,
}

impl Transcript {
    pub fn new(domain_sep: &[u8]) -> Self {
        let mut t = Self { state: [0u64; 25], buf: [0u8; KECCAK384_RATE], pos: 0 };
        t.absorb_bytes(domain_sep);
        t.permute();
        t
    }
    fn permute(&mut self) {
        self.buf[self.pos] ^= 0x01;
        self.buf[KECCAK384_RATE - 1] ^= 0x80;
        for i in 0..13 {
            self.state[i] ^= u64::from_le_bytes(self.buf[i * 8..(i + 1) * 8].try_into().unwrap());
        }
        keccak_f1600_raw(&mut self.state);
        self.buf = [0u8; KECCAK384_RATE];
        self.pos = 0;
    }
    pub fn absorb_bytes(&mut self, data: &[u8]) {
        let mut off = 0;
        while off < data.len() {
            let take = (KECCAK384_RATE - self.pos).min(data.len() - off);
            self.buf[self.pos..self.pos + take].copy_from_slice(&data[off..off + take]);
            self.pos += take;
            off += take;
            if self.pos == KECCAK384_RATE {
                for i in 0..13 {
                    self.state[i] ^= u64::from_le_bytes(self.buf[i * 8..(i + 1) * 8].try_into().unwrap());
                }
                keccak_f1600_raw(&mut self.state);
                self.buf = [0u8; KECCAK384_RATE];
                self.pos = 0;
            }
        }
    }
    pub fn absorb_e256(&mut self, v: E256) { self.absorb_bytes(&v.to_le_bytes()); }
    pub fn absorb_u64(&mut self, v: u64) { self.absorb_bytes(&v.to_le_bytes()); }
    pub fn challenge_e256(&mut self) -> E256 {
        self.permute();
        E256::from_limbs([self.state[0], self.state[1], self.state[2], self.state[3]])
    }
}

// =============================================================================
// 3. Lin-Chung-Han Additive NTT (exact match with `ntt.rs`)
// =============================================================================

pub struct AdditiveNtt {
    pub max_log_n: usize,
    pub coset_evals: Vec<Vec<K>>,
    /// Per-level 3-byte LUT (`768` K-elements per level) for GPU O(1) twiddle lookup.
    pub gpu_tw_tables: Vec<[u32; 2]>,
}

impl AdditiveNtt {
    pub fn new(max_log_n: usize) -> Self {
        assert!(max_log_n <= 24);
        let mut cur_basis: Vec<K> = (0..max_log_n).map(|i| K(1u64 << i)).collect();
        let mut coset_evals = Vec::with_capacity(max_log_n);
        let mut gpu_tw_tables = vec![[0u32; 2]; max_log_n * 768];

        for level in 0..max_log_n {
            let pivot = cur_basis[0];
            let pivot_inv = pivot.inv();
            let rem = cur_basis.len() - 1;
            let norm_basis: Vec<K> = cur_basis[1..].iter().map(|&v| v * pivot_inv).collect();

            // Build 3-byte GPU LUT for `block in 0..2^rem`
            let base = level * 768;
            for byte_idx in 0..3 {
                for bit in 0..8 {
                    let b_idx = byte_idx * 8 + bit;
                    if b_idx < norm_basis.len() {
                        let nb = norm_basis[b_idx].to_u32x2();
                        let step = 1usize << bit;
                        for j in 0..step {
                            let prev = gpu_tw_tables[base + byte_idx * 256 + j];
                            gpu_tw_tables[base + byte_idx * 256 + step + j] = [prev[0] ^ nb[0], prev[1] ^ nb[1]];
                        }
                    }
                }
            }

            let mut evals = vec![K::ZERO; 1 << rem];
            for (bit, &nb) in norm_basis.iter().enumerate() {
                let half = 1 << bit;
                for j in 0..half {
                    evals[half + j] = evals[j] + nb;
                }
            }
            coset_evals.push(evals);

            cur_basis = cur_basis[1..].iter().map(|&v| v.square() + pivot * v).collect();
        }
        Self { max_log_n, coset_evals, gpu_tw_tables }
    }

    pub fn forward_k(&self, data: &mut [K]) {
        let n = data.len();
        let log_n = n.trailing_zeros() as usize;
        for level in (0..log_n).rev() {
            let half = 1 << level;
            let step = half << 1;
            let num_blocks = n >> (level + 1);
            let tws = &self.coset_evals[level];
            for block in 0..num_blocks {
                let tw = tws[block];
                let base = block * step;
                if tw == K::ZERO {
                    for j in 0..half {
                        data[base + half + j] = data[base + j] + data[base + half + j];
                    }
                } else {
                    for j in 0..half {
                        let u = data[base + j];
                        let v = data[base + half + j];
                        let t = u + v * tw;
                        data[base + j] = t;
                        data[base + half + j] = t + v;
                    }
                }
            }
        }
    }

    pub fn encode_rs_k(&self, msg: &[K], log_inv_rate: usize) -> Vec<K> {
        let n = msg.len() << log_inv_rate;
        let mut out = vec![K::ZERO; n];
        out[..msg.len()].copy_from_slice(msg);
        self.forward_k(&mut out);
        out
    }
}

// =============================================================================
// 4. Exact 7-Factor CRT RMFE & Depth-12 Keccak GKR Helpers (`keccak_gkr.rs`)
// =============================================================================

pub struct RmfeTables {
    pub emb_basis: [u32; 16],
    pub emb_all1: u32,
    pub emb_lo: [u32; 256],
    pub emb_hi: [u32; 256],
    /// `lin_lo[u] = clmul(emb_all1, emb_lo[u])` (47-bit `[lo, hi]`)
    pub lin_lo: [[u32; 2]; 256],
    pub lin_hi: [[u32; 2]; 256],
    pub proj_masks: [u64; 16],
}

fn poly_mul_f2(a: u64, b: u64) -> u64 { clmul(a, b) as u64 }
fn poly_deg_f2(a: u64) -> isize { if a == 0 { -1 } else { 63 - a.leading_zeros() as isize } }
fn poly_divrem_f2(mut a: u64, b: u64) -> (u64, u64) {
    let db = poly_deg_f2(b);
    let mut q = 0u64;
    while poly_deg_f2(a) >= db {
        let shift = (poly_deg_f2(a) - db) as u32;
        q ^= 1u64 << shift;
        a ^= b << shift;
    }
    (q, a)
}
fn poly_inv_mod_f2(a: u64, m: u64) -> u64 {
    let (mut r0, mut r1) = (m, a);
    let (mut t0, mut t1) = (0u64, 1u64);
    while r1 != 0 {
        let (q, r2) = poly_divrem_f2(r0, r1);
        let t2 = t0 ^ poly_mul_f2(q, t1);
        r0 = r1; r1 = r2; t0 = t1; t1 = t2;
    }
    assert_eq!(r0, 1);
    t0
}

pub fn rmfe_tables() -> &'static RmfeTables {
    static TABLES: OnceLock<RmfeTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let factors: [u64; 7] = [0b10, 0b11, 0b1011, 0b1101, 0b100101, 0b101001, 0b101111];
        let mut prod_f = 1u64;
        for &g in &factors { prod_f = poly_mul_f2(prod_f, g); }
        let mut idemp = [0u64; 7];
        for (i, &g) in factors.iter().enumerate() {
            let (fg, _) = poly_divrem_f2(prod_f, g);
            let inv = poly_inv_mod_f2(poly_divrem_f2(fg, g).1, g);
            idemp[i] = poly_divrem_f2(poly_mul_f2(fg, inv), prod_f).1;
        }
        let mut emb_basis = [0u32; 16];
        let mut set_bit = |bit: usize, f_idx: usize, h_poly: u64| {
            emb_basis[bit] = poly_divrem_f2(poly_mul_f2(h_poly, idemp[f_idx]), prod_f).1 as u32;
        };
        set_bit(0, 0, 0b1);
        set_bit(1, 1, 0b1);
        for (k, f_idx) in [(2, 2), (4, 3)] {
            set_bit(k, f_idx, 0b11);
            set_bit(k + 1, f_idx, 0b10);
        }
        for (k, f_idx) in [(6, 4), (9, 5), (12, 6)] {
            set_bit(k, f_idx, 0b011);
            set_bit(k + 1, f_idx, 0b010);
            set_bit(k + 2, f_idx, 0b110);
        }
        emb_basis[15] = prod_f as u32;
        let mut emb_all1 = 0u32;
        for &b in &emb_basis { emb_all1 ^= b; }
        let mut emb_lo = [0u32; 256];
        let mut emb_hi = [0u32; 256];
        let mut lin_lo = [[0u32; 2]; 256];
        let mut lin_hi = [[0u32; 2]; 256];
        for v in 0..256usize {
            let (mut lo, mut hi) = (0u32, 0u32);
            for bit in 0..8 {
                if (v >> bit) & 1 == 1 {
                    lo ^= emb_basis[bit];
                    hi ^= emb_basis[8 + bit];
                }
            }
            emb_lo[v] = lo;
            emb_hi[v] = hi;
            let pl = clmul(emb_all1 as u64, lo as u64) as u64;
            let ph = clmul(emb_all1 as u64, hi as u64) as u64;
            lin_lo[v] = [pl as u32, (pl >> 32) as u32];
            lin_hi[v] = [ph as u32, (ph >> 32) as u32];
        }
        let mut proj_masks = [0u64; 16];
        for d in 0..47usize {
            let mon = 1u64 << d;
            if (poly_divrem_f2(mon, factors[0]).1 & 1) != 0 { proj_masks[0] |= mon; }
            if (poly_divrem_f2(mon, factors[1]).1 & 1) != 0 { proj_masks[1] |= mon; }
            for (bit_base, f_idx) in [(2, 2), (4, 3)] {
                let r = poly_divrem_f2(mon, factors[f_idx]).1;
                if (r & 1) != 0 { proj_masks[bit_base] |= mon; }
                if (r.count_ones() & 1) != 0 { proj_masks[bit_base + 1] |= mon; }
            }
            for (bit_base, f_idx) in [(6, 4), (9, 5), (12, 6)] {
                let r = poly_divrem_f2(mon, factors[f_idx]).1;
                if (r & 1) != 0 { proj_masks[bit_base] |= mon; }
                if (r.count_ones() & 1) != 0 { proj_masks[bit_base + 1] |= mon; }
                if ((r >> 4) & 1) != 0 { proj_masks[bit_base + 2] |= mon; }
            }
            if d == 46 { proj_masks[15] |= mon; }
        }
        RmfeTables { emb_basis, emb_all1, emb_lo, emb_hi, lin_lo, lin_hi, proj_masks }
    })
}

pub fn build_gpu_rmfe_table() -> Vec<u32> {
    let t = rmfe_tables();
    let mut out = Vec::with_capacity(1536);
    out.extend_from_slice(&t.emb_lo);
    out.extend_from_slice(&t.emb_hi);
    for p in &t.lin_lo { out.push(p[0]); out.push(p[1]); }
    for p in &t.lin_hi { out.push(p[0]); out.push(p[1]); }
    assert_eq!(out.len(), 1536);
    out
}

#[inline(always)]
pub fn rmfe_emb(u: u16) -> u32 {
    let t = rmfe_tables();
    t.emb_lo[(u & 0xff) as usize] ^ t.emb_hi[(u >> 8) as usize]
}

pub fn eval_poly_u32_e256(poly: u32, tau_pows: &[E256]) -> E256 {
    let mut m = poly;
    let mut acc = E256::ZERO;
    while m != 0 {
        let bit = m.trailing_zeros() as usize;
        acc += tau_pows[bit];
        m &= m - 1;
    }
    acc
}

pub fn eval_poly47_e256(coeffs: &[E256; 47], tau: E256) -> E256 {
    let mut acc = E256::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * tau + c;
    }
    acc
}

pub fn rmfe_proj_e256(g: &[E256; 47]) -> [E256; 16] {
    let masks = &rmfe_tables().proj_masks;
    let mut out = [E256::ZERO; 16];
    for i in 0..16 {
        let mut m = masks[i];
        let mut acc = E256::ZERO;
        while m != 0 {
            let bit = m.trailing_zeros() as usize;
            acc += g[bit];
            m &= m - 1;
        }
        out[i] = acc;
    }
    out
}

pub const PI_DST: [usize; 25] = [
    0, 10, 20, 5, 15, 16, 1, 11, 21, 6, 7, 17, 2, 12, 22, 23, 8, 18, 3, 13, 14, 24, 9, 19, 4,
];
pub const RHO_ROT: [usize; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

#[inline(always)]
pub const fn along_x(j: usize, dx: usize) -> usize {
    let lane = j >> 6;
    let z = j & 63;
    let y = lane / 5;
    let x = lane % 5;
    ((5 * y + ((x + dx) % 5)) << 6) | z
}

#[inline]
pub fn keccak_linear_layer_u64(s: &[u64; 25]) -> [u64; 25] {
    let mut t = *s;
    let c0 = t[0] ^ t[5] ^ t[10] ^ t[15] ^ t[20];
    let c1 = t[1] ^ t[6] ^ t[11] ^ t[16] ^ t[21];
    let c2 = t[2] ^ t[7] ^ t[12] ^ t[17] ^ t[22];
    let c3 = t[3] ^ t[8] ^ t[13] ^ t[18] ^ t[23];
    let c4 = t[4] ^ t[9] ^ t[14] ^ t[19] ^ t[24];
    let d = [
        c4 ^ c1.rotate_left(1),
        c0 ^ c2.rotate_left(1),
        c1 ^ c3.rotate_left(1),
        c2 ^ c4.rotate_left(1),
        c3 ^ c0.rotate_left(1),
    ];
    for y in 0..5 {
        for x in 0..5 {
            t[5 * y + x] ^= d[x];
        }
    }
    let mut b = [0u64; 25];
    for src in 0..25 {
        b[PI_DST[src]] = t[src].rotate_left(RHO_ROT[src] as u32);
    }
    b
}

pub fn keccak_linear_transpose_e256(lam_b: &[E256]) -> Vec<E256> {
    let mut lam_t = vec![E256::ZERO; 1600];
    for src in 0..25 {
        let dst = PI_DST[src];
        let rot = RHO_ROT[src];
        let src_base = src << 6;
        let dst_base = dst << 6;
        for dst_z in 0..64 {
            let src_z = (dst_z + 64 - rot) & 63;
            lam_t[src_base + src_z] = lam_b[dst_base + dst_z];
        }
    }
    let mut col_sum = vec![[E256::ZERO; 64]; 5];
    for x in 0..5 {
        for z in 0..64 {
            col_sum[x][z] = lam_t[x * 64 + z]
                + lam_t[(5 + x) * 64 + z]
                + lam_t[(10 + x) * 64 + z]
                + lam_t[(15 + x) * 64 + z]
                + lam_t[(20 + x) * 64 + z];
        }
    }
    let mut out = vec![E256::ZERO; 1600];
    for x in 0..5 {
        let xp1 = (x + 1) % 5;
        let xm1 = (x + 4) % 5;
        for z in 0..64 {
            let zp1 = (z + 1) & 63;
            let delta = col_sum[xp1][z] + col_sum[xm1][zp1];
            for y in 0..5 {
                let idx = ((5 * y + x) << 6) | z;
                out[idx] = lam_t[idx] + delta;
            }
        }
    }
    out
}

pub fn transpose_16_states(states: &[[u64; 25]; 16]) -> [u16; 1600] {
    let mut out = [0u16; 1600];
    for lane in 0..25 {
        let base = lane << 6;
        for i in 0..16 {
            let mut w = states[i][lane];
            let bit_mask = 1u16 << i;
            while w != 0 {
                let z = w.trailing_zeros() as usize;
                out[base + z] |= bit_mask;
                w &= w - 1;
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Deg3Msg {
    pub g0: E256,
    pub gx: E256,
    pub gx1: E256,
}

impl Deg3Msg {
    pub fn eval(&self, claim: E256, r: E256) -> E256 {
        let g0 = self.g0;
        let g1 = claim + g0;
        let gx = self.gx;
        let gx1 = self.gx1;
        let x = K::X;
        let x1 = K(3);
        let d0 = g0;
        let d1 = g0 + g1;
        let x_inv = x.inv();
        let x1_inv = x1.inv();
        let f12 = (gx + g1) * x1_inv;
        let f23 = gx + gx1;
        let d2 = (f12 + d1) * x_inv;
        let f123 = (f23 + f12) * x_inv;
        let d3 = (f123 + d2) * x1_inv;
        d0 + r * (d1 + (r + E256::ONE) * (d2 + (r + E256::from(x)) * d3))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GkrLayerOutput {
    pub g_poly: [E256; 47],
    pub sumcheck_msgs: Vec<Deg3Msg>,
    pub evals: [E256; 3],
}

/// Exact CPU reference for the 12-layer Depth-12 `E256` Keccak GKR loop (matching `keccak_gkr.rs` bit-for-bit!).
pub fn prove_keccak_gkr_12layers_cpu(
    input_states: &[[u64; 25]],
    b: usize,
    tr: &mut Transcript,
) -> (Vec<GkrLayerOutput>, Vec<E256>, E256) {
    let n_perms = 1usize << b;
    let n_packs = 1usize << (b - 4);
    let n_half_packs = 2 * n_packs;
    assert_eq!(input_states.len(), n_perms);

    let r_pack: Vec<E256> = (0..(b - 4)).map(|_| tr.challenge_e256()).collect();
    let r_inpack: Vec<E256> = (0..4).map(|_| tr.challenge_e256()).collect();
    let r_mid_lane: Vec<E256> = (0..5).map(|_| tr.challenge_e256()).collect();
    let r_mid_bit: Vec<E256> = (0..6).map(|_| tr.challenge_e256()).collect();
    let r_out_lane0 = tr.challenge_e256();
    let r_out_bit: Vec<E256> = (0..6).map(|_| tr.challenge_e256()).collect();
    let alpha_seg = tr.challenge_e256();

    let eq_mid_lane = eq_table_e256(&r_mid_lane);
    let eq_mid_bit = eq_table_e256(&r_mid_bit);
    let eq_out_bit = eq_table_e256(&r_out_bit);
    let mut lambda_mid = vec![E256::ZERO; 1600];
    for lane in 0..25 {
        for z in 0..64 {
            lambda_mid[(lane << 6) | z] = eq_mid_lane[lane] * eq_mid_bit[z];
        }
    }
    let mut lambda_out = vec![E256::ZERO; 1600];
    let eq_ol = [E256::ONE + r_out_lane0, r_out_lane0];
    for lane in 0..2 {
        for z in 0..64 {
            lambda_out[(lane << 6) | z] = eq_ol[lane] * eq_out_bit[z];
        }
    }

    // Precompute all 12 layers' bit-transposed pre-Chi states
    let mut layer_b_states: Vec<Vec<[u16; 1600]>> = (0..12)
        .map(|_| vec![[0u16; 1600]; n_half_packs])
        .collect();
    let mut mid_states = vec![[0u64; 25]; n_perms];
    let mut out_states = vec![[0u64; 25]; n_perms];
    for pack in 0..n_packs {
        let mut states = [[0u64; 25]; 16];
        for i in 0..16 {
            states[i] = input_states[(pack << 4) | i];
        }
        for r in 0..12 {
            let mut b_states = [[0u64; 25]; 16];
            for i in 0..16 {
                b_states[i] = keccak_linear_layer_u64(&states[i]);
            }
            layer_b_states[11 - r][pack] = transpose_16_states(&b_states);
            let rc = RC[r];
            for i in 0..16 {
                let bs = &b_states[i];
                for row in 0..5 {
                    let base = row * 5;
                    states[i][base] = bs[base] ^ ((!bs[base + 1]) & bs[base + 2]);
                    states[i][base + 1] = bs[base + 1] ^ ((!bs[base + 2]) & bs[base + 3]);
                    states[i][base + 2] = bs[base + 2] ^ ((!bs[base + 3]) & bs[base + 4]);
                    states[i][base + 3] = bs[base + 3] ^ ((!bs[base + 4]) & bs[base]);
                    states[i][base + 4] = bs[base + 4] ^ ((!bs[base]) & bs[base + 1]);
                }
                states[i][0] ^= rc;
            }
        }
        for i in 0..16 {
            mid_states[(pack << 4) | i] = states[i];
        }
        for r in 0..12 {
            let mut b_states = [[0u64; 25]; 16];
            for i in 0..16 {
                b_states[i] = keccak_linear_layer_u64(&states[i]);
            }
            layer_b_states[11 - r][n_packs + pack] = transpose_16_states(&b_states);
            let rc = RC[12 + r];
            for i in 0..16 {
                let bs = &b_states[i];
                for row in 0..5 {
                    let base = row * 5;
                    states[i][base] = bs[base] ^ ((!bs[base + 1]) & bs[base + 2]);
                    states[i][base + 1] = bs[base + 1] ^ ((!bs[base + 2]) & bs[base + 3]);
                    states[i][base + 2] = bs[base + 2] ^ ((!bs[base + 3]) & bs[base + 4]);
                    states[i][base + 3] = bs[base + 3] ^ ((!bs[base + 4]) & bs[base]);
                    states[i][base + 4] = bs[base + 4] ^ ((!bs[base]) & bs[base + 1]);
                }
                states[i][0] ^= rc;
            }
        }
        for i in 0..16 {
            out_states[(pack << 4) | i] = states[i];
        }
    }

    // Compute initial true claim `c_mid + alpha_seg * c_out`
    let mut r_perm = r_pack.clone();
    r_perm.extend_from_slice(&r_inpack);
    let eq_perm = eq_table_e256(&r_perm);
    let mut c_mid = E256::ZERO;
    let mut c_out = E256::ZERO;
    for p in 0..n_perms {
        let ep = eq_perm[p];
        let mut sm = E256::ZERO;
        for lane in 0..25 {
            let mut bits = mid_states[p][lane];
            while bits != 0 {
                let z = bits.trailing_zeros() as usize;
                sm += lambda_mid[(lane << 6) | z];
                bits &= bits - 1;
            }
        }
        c_mid += ep * sm;
        let mut so = E256::ZERO;
        for lane in 0..2 {
            let mut bits = out_states[p][lane];
            while bits != 0 {
                let z = bits.trailing_zeros() as usize;
                so += lambda_out[(lane << 6) | z];
                bits &= bits - 1;
            }
        }
        c_out += ep * so;
    }

    let mut w_cur: [E256; 16] = eq_table_e256(&r_inpack).try_into().unwrap();
    let mut r_cur = Vec::with_capacity(b - 3);
    r_cur.push(E256::ZERO);
    r_cur.extend_from_slice(&r_pack);
    let mut lam_cur = lambda_mid.clone();
    let mut claim_cur = c_mid + alpha_seg * c_out;

    let rmfe = rmfe_tables();
    let one_poly = rmfe.emb_all1;
    let mut layers = Vec::with_capacity(12);
    let mut s_buf = vec![E256::ZERO; n_packs * 1600];

    for d in 0..12usize {
        let packs = &layer_b_states[d];
        let eq_hp: Vec<E256> = if d == 0 {
            let ep = eq_table_e256(&r_pack);
            let mut v = Vec::with_capacity(n_half_packs);
            v.extend_from_slice(&ep);
            for &e in &ep { v.push(e * alpha_seg); }
            v
        } else {
            eq_table_e256(&r_cur)
        };

        // 5a: G_d(X)
        let mut g_poly = [E256::ZERO; 47];
        for hp in 0..n_half_packs {
            let seg = hp >> (b - 4);
            let eq_w = eq_hp[hp];
            let lam = if d == 0 && seg == 1 { &lambda_out } else { &lam_cur };
            let max_j = if d == 0 && seg == 1 { 128 } else { 1600 };
            let bits = &packs[hp];
            let mut local_g = [E256::ZERO; 47];
            for j in 0..max_j {
                let lj = lam[j];
                let s0 = rmfe_emb(bits[j]);
                let s1 = rmfe_emb(bits[along_x(j, 1)]);
                let s2 = rmfe_emb(bits[along_x(j, 2)]);
                let poly = clmul(one_poly as u64, s0 as u64) as u64
                    ^ clmul((one_poly ^ s1) as u64, s2 as u64) as u64;
                let mut m = poly;
                while m != 0 {
                    let deg = m.trailing_zeros() as usize;
                    local_g[deg] += lj;
                    m &= m - 1;
                }
            }
            for deg in 0..47 {
                g_poly[deg] += eq_w * local_g[deg];
            }
        }

        // Verify claim consistency
        let proj_g = rmfe_proj_e256(&g_poly);
        let w_sum_prev = w_cur.iter().fold(E256::ZERO, |a, &x| a + x);
        let mut iota_term = E256::ZERO;
        let (s0_w, s1_w) = if d == 0 { (E256::ONE, alpha_seg) } else { (E256::ONE + r_cur[0], r_cur[0]) };
        for z in 0..64 {
            if (RC[11 - d] >> z) & 1 == 1 { iota_term += s0_w * lam_cur[z]; }
            if (RC[23 - d] >> z) & 1 == 1 {
                let l1 = if d == 0 { lambda_out[z] } else { lam_cur[z] };
                iota_term += s1_w * l1;
            }
        }
        let lhs = (0..16).fold(E256::ZERO, |a, i| a + w_cur[i] * proj_g[i]) + w_sum_prev * iota_term;
        assert_eq!(lhs, claim_cur, "CPU ref GKR layer {d} G_poly claim mismatch!");

        for &c in &g_poly { tr.absorb_e256(c); }
        let tau = tr.challenge_e256();
        let tau_pows: [E256; 47] = powers_e256(tau, 47).try_into().unwrap();
        let mut w_next = [E256::ZERO; 16];
        for i in 0..16 { w_next[i] = eval_poly_u32_e256(rmfe.emb_basis[i], &tau_pows); }
        let w_sum = eval_poly_u32_e256(one_poly, &tau_pows);
        let mut sc_claim = eval_poly47_e256(&g_poly, tau);

        let eval_poly47_u64 = |poly: u64| -> E256 {
            let mut m = poly;
            let mut acc = E256::ZERO;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                acc += tau_pows[bit];
                m &= m - 1;
            }
            acc
        };
        let eval_mask16 = |mask: u16| -> E256 {
            let mut acc = E256::ZERO;
            for i in 0..16 {
                if (mask >> i) & 1 == 1 { acc += w_next[i]; }
            }
            acc
        };

        let num_pack_rounds = b - 3;
        let mut sumcheck_msgs = Vec::with_capacity(num_pack_rounds + 11);
        let mut f_pack = Vec::with_capacity(num_pack_rounds);

        // 5b: Round 0
        let half0 = n_packs;
        let (g0_r0, gx_r0, gx1_r0) = if d == 0 {
            let eq_p = eq_table_e256(&r_pack);
            let (mut t0, mut tx, mut tx1) = (E256::ZERO, E256::ZERO, E256::ZERO);
            for p in 0..half0 {
                let b0 = &packs[p];
                let b1 = &packs[p + half0];
                let (mut a0, mut ax, mut ax1) = (E256::ZERO, E256::ZERO, E256::ZERO);
                for j in 0..1600 {
                    let l0 = lambda_mid[j];
                    let l1 = if j < 128 { alpha_seg * lambda_out[j] } else { E256::ZERO };
                    let dl = l0 + l1;
                    let lx = l0 + dl.times_x();
                    let lx1 = lx + dl;
                    let s0a = rmfe_emb(b0[j]);
                    let s0b = rmfe_emb(b0[along_x(j, 1)]);
                    let s0c = rmfe_emb(b0[along_x(j, 2)]);
                    let da = rmfe_emb(b0[j] ^ b1[j]);
                    let db = rmfe_emb(b0[along_x(j, 1)] ^ b1[along_x(j, 1)]);
                    let dc = rmfe_emb(b0[along_x(j, 2)] ^ b1[along_x(j, 2)]);
                    let p0 = clmul(one_poly as u64, s0a as u64) as u64 ^ clmul((one_poly ^ s0b) as u64, s0c as u64) as u64;
                    let p1 = clmul(one_poly as u64, da as u64) as u64 ^ clmul((one_poly ^ s0b) as u64, dc as u64) as u64 ^ clmul(db as u64, s0c as u64) as u64;
                    let p2 = clmul(db as u64, dc as u64) as u64;
                    let c0 = eval_poly47_u64(p0);
                    let c1 = eval_poly47_u64(p1);
                    let c2 = eval_poly47_u64(p2);
                    let cx = c0 + c1.times_x() + c2.times_x2();
                    let cx1 = cx + c1 + c2;
                    a0 += l0 * c0;
                    ax += lx * cx;
                    ax1 += lx1 * cx1;
                }
                let ep = eq_p[p];
                t0 += ep * a0; tx += ep * ax; tx1 += ep * ax1;
            }
            (t0, tx, tx1)
        } else {
            let (mut t0, mut tx, mut tx1) = (E256::ZERO, E256::ZERO, E256::ZERO);
            for p in 0..half0 {
                let b0 = &packs[p];
                let b1 = &packs[p + half0];
                let (mut s0_acc, mut s1_acc, mut s2_acc) = (E256::ZERO, E256::ZERO, E256::ZERO);
                for j in 0..1600 {
                    let lj = lam_cur[j];
                    let s0a = rmfe_emb(b0[j]);
                    let s0b = rmfe_emb(b0[along_x(j, 1)]);
                    let s0c = rmfe_emb(b0[along_x(j, 2)]);
                    let da = rmfe_emb(b0[j] ^ b1[j]);
                    let db = rmfe_emb(b0[along_x(j, 1)] ^ b1[along_x(j, 1)]);
                    let dc = rmfe_emb(b0[along_x(j, 2)] ^ b1[along_x(j, 2)]);
                    let p0 = clmul(one_poly as u64, s0a as u64) as u64 ^ clmul((one_poly ^ s0b) as u64, s0c as u64) as u64;
                    let p1 = clmul(one_poly as u64, da as u64) as u64 ^ clmul((one_poly ^ s0b) as u64, dc as u64) as u64 ^ clmul(db as u64, s0c as u64) as u64;
                    let p2 = clmul(db as u64, dc as u64) as u64;
                    s0_acc += lj * eval_poly47_u64(p0);
                    s1_acc += lj * eval_poly47_u64(p1);
                    s2_acc += lj * eval_poly47_u64(p2);
                }
                let chi_0 = s0_acc;
                let chi_x = s0_acc + s1_acc.times_x() + s2_acc.times_x2();
                let chi_x1 = chi_x + s1_acc + s2_acc;
                let (e0, e1) = (eq_hp[p], eq_hp[p + half0]);
                let de = e0 + e1;
                let ex = e0 + de.times_x();
                let ex1 = ex + de;
                t0 += e0 * chi_0; tx += ex * chi_x; tx1 += ex1 * chi_x1;
            }
            (t0, tx, tx1)
        };

        let msg0 = Deg3Msg { g0: g0_r0, gx: gx_r0, gx1: gx1_r0 };
        tr.absorb_e256(msg0.g0); tr.absorb_e256(msg0.gx); tr.absorb_e256(msg0.gx1);
        sumcheck_msgs.push(msg0);
        let chal0 = tr.challenge_e256();
        sc_claim = msg0.eval(sc_claim, chal0);
        f_pack.push(chal0);

        let lam_active: Vec<E256> = if d == 0 {
            let one_p_c = E256::ONE + chal0;
            let c_alpha = chal0 * alpha_seg;
            (0..1600).map(|j| if j < 128 { one_p_c * lambda_mid[j] + c_alpha * lambda_out[j] } else { one_p_c * lambda_mid[j] }).collect()
        } else {
            lam_cur.clone()
        };
        let lam_w: Vec<E256> = lam_active.iter().map(|&l| l * w_sum).collect();
        let mut eq_cur: Vec<E256> = if d == 0 {
            eq_table_e256(&r_pack)
        } else {
            (0..half0).map(|p| eq_hp[p] + (eq_hp[p] + eq_hp[p + half0]) * chal0).collect()
        };

        for p in 0..half0 {
            let b0 = &packs[p];
            let b1 = &packs[p + half0];
            for j in 0..1600 {
                let v0 = eval_mask16(b0[j]);
                let dv = eval_mask16(b0[j] ^ b1[j]);
                s_buf[p * 1600 + j] = v0 + dv * chal0;
            }
        }

        // 5c: Remaining pack rounds
        let mut cur_len = half0;
        for _ in 1..num_pack_rounds {
            let h = cur_len / 2;
            let (mut g0, mut gx, mut gx1) = (E256::ZERO, E256::ZERO, E256::ZERO);
            for p in 0..h {
                let r0 = &s_buf[p * 1600..(p + 1) * 1600];
                let r1 = &s_buf[(p + h) * 1600..(p + h + 1) * 1600];
                let (mut sum_a0, mut sum_da) = (E256::ZERO, E256::ZERO);
                let (mut sum_q0, mut sum_qx, mut sum_qx1) = (E256::ZERO, E256::ZERO, E256::ZERO);
                for j in 0..1600 {
                    let lj = lam_active[j];
                    let lw = lam_w[j];
                    let j1 = along_x(j, 1);
                    let j2 = along_x(j, 2);
                    let a0 = r0[j]; let da = a0 + r1[j];
                    sum_a0 += lw * a0; sum_da += lw * da;
                    let b0 = r0[j1]; let db = b0 + r1[j1];
                    let c0 = r0[j2]; let dc = c0 + r1[j2];
                    let lb0 = lw + lj * b0; let ldb = lj * db;
                    let lbx = lb0 + ldb.times_x(); let lbx1 = lbx + ldb;
                    let cx = c0 + dc.times_x(); let cx1 = cx + dc;
                    sum_q0 += lb0 * c0; sum_qx += lbx * cx; sum_qx1 += lbx1 * cx1;
                }
                let ax_sum = sum_a0 + sum_da.times_x();
                let ax1_sum = ax_sum + sum_da;
                let (e0, e1) = (eq_cur[p], eq_cur[p + h]);
                let de = e0 + e1; let ex = e0 + de.times_x(); let ex1 = ex + de;
                g0 += e0 * (sum_a0 + sum_q0);
                gx += ex * (ax_sum + sum_qx);
                gx1 += ex1 * (ax1_sum + sum_qx1);
            }
            let msg = Deg3Msg { g0, gx, gx1 };
            tr.absorb_e256(msg.g0); tr.absorb_e256(msg.gx); tr.absorb_e256(msg.gx1);
            sumcheck_msgs.push(msg);
            let chal = tr.challenge_e256();
            sc_claim = msg.eval(sc_claim, chal);
            f_pack.push(chal);

            for p in 0..h {
                eq_cur[p] = eq_cur[p] + (eq_cur[p] + eq_cur[p + h]) * chal;
                for j in 0..1600 {
                    let a = s_buf[p * 1600 + j];
                    let b_v = s_buf[(p + h) * 1600 + j];
                    s_buf[p * 1600 + j] = a + (a + b_v) * chal;
                }
            }
            eq_cur.truncate(h);
            cur_len = h;
        }

        // 5d: 11 rounds over bit position j in 0..2048
        let eq_pack_val = eq_cur[0];
        let mut l_pos = vec![E256::ZERO; 2048];
        let mut a_pos = vec![E256::ZERO; 2048];
        let mut b_pos = vec![E256::ZERO; 2048];
        let mut c_pos = vec![E256::ZERO; 2048];
        for j in 0..1600 {
            l_pos[j] = eq_pack_val * lam_active[j];
            a_pos[j] = s_buf[j];
            b_pos[j] = s_buf[along_x(j, 1)];
            c_pos[j] = s_buf[along_x(j, 2)];
        }
        let mut f_pos = Vec::with_capacity(11);
        let mut pos_half = 1024usize;
        for _ in 0..11 {
            let (mut g0, mut gx, mut gx1) = (E256::ZERO, E256::ZERO, E256::ZERO);
            for j in 0..pos_half {
                let (l0, dl) = (l_pos[j], l_pos[j] + l_pos[j + pos_half]);
                let (a0, da) = (a_pos[j], a_pos[j] + a_pos[j + pos_half]);
                let (b0, db) = (b_pos[j], b_pos[j] + b_pos[j + pos_half]);
                let (c0, dc) = (c_pos[j], c_pos[j] + c_pos[j + pos_half]);
                let (lx, ax, bx, cx) = (l0 + dl.times_x(), a0 + da.times_x(), b0 + db.times_x(), c0 + dc.times_x());
                let (lx1, ax1, bx1, cx1) = (lx + dl, ax + da, bx + db, cx + dc);
                g0 += l0 * (w_sum * a0 + (w_sum + b0) * c0);
                gx += lx * (w_sum * ax + (w_sum + bx) * cx);
                gx1 += lx1 * (w_sum * ax1 + (w_sum + bx1) * cx1);
            }
            let msg = Deg3Msg { g0, gx, gx1 };
            tr.absorb_e256(msg.g0); tr.absorb_e256(msg.gx); tr.absorb_e256(msg.gx1);
            sumcheck_msgs.push(msg);
            let chal = tr.challenge_e256();
            sc_claim = msg.eval(sc_claim, chal);
            f_pos.push(chal);
            for j in 0..pos_half {
                l_pos[j] = l_pos[j] + (l_pos[j] + l_pos[j + pos_half]) * chal;
                a_pos[j] = a_pos[j] + (a_pos[j] + a_pos[j + pos_half]) * chal;
                b_pos[j] = b_pos[j] + (b_pos[j] + b_pos[j + pos_half]) * chal;
                c_pos[j] = c_pos[j] + (c_pos[j] + c_pos[j + pos_half]) * chal;
            }
            pos_half /= 2;
        }
        let evals = [a_pos[0], b_pos[0], c_pos[0]];
        assert_eq!(l_pos[0] * (w_sum * evals[0] + (w_sum + evals[1]) * evals[2]), sc_claim);
        for &e in &evals { tr.absorb_e256(e); }

        let beta = tr.challenge_e256();
        let beta2 = beta.square();
        claim_cur = evals[0] + beta * evals[1] + beta2 * evals[2];
        let eq_fpos = eq_table_e256(&f_pos);
        let mut lam_flat = vec![E256::ZERO; 1600];
        for j in 0..1600 {
            lam_flat[j] = eq_fpos[j] + beta * eq_fpos[along_x(j, 4)] + beta2 * eq_fpos[along_x(j, 3)];
        }
        lam_cur = keccak_linear_transpose_e256(&lam_flat);
        w_cur = w_next;
        r_cur = f_pack;
        layers.push(GkrLayerOutput { g_poly, sumcheck_msgs, evals });
    }
    (layers, r_cur, claim_cur)
}
