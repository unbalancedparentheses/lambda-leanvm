//! Exact EF `leanVM` binary fields:
//! - `K = GF(2)[x]/(x^64 + x^4 + x^3 + x + 1)`
//! - `E = K[y]/(y^2 + x*y + 1)` (`F128`)
//!
//! Matches `repos/leanVM/crates/verifier/src/field.rs` bit-for-bit.

use std::ops::{Add, AddAssign, BitXor, BitXorAssign, Mul, MulAssign};

/// Low 64 bits of a 64x64 carry-less product.
#[inline(always)]
pub const fn clmul_low(a: u64, b: u64) -> u64 {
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

/// 64x64 carry-less product -> 128-bit polynomial.
#[inline(always)]
pub const fn clmul64(a: u64, b: u64) -> u128 {
    let low = clmul_low(a, b);
    let high = clmul_low(a.reverse_bits(), b.reverse_bits()).reverse_bits() >> 1;
    ((high as u128) << 64) | (low as u128)
}

/// Reduce a 128-bit carry-less product modulo `x^64 + x^4 + x^3 + x + 1`.
#[inline(always)]
pub const fn reduce64(p: u128) -> u64 {
    let (lo, hi) = (p as u64, (p >> 64) as u64);
    let spill = (hi >> 63) ^ (hi >> 61) ^ (hi >> 60);
    let v = hi ^ spill;
    lo ^ v ^ (v << 1) ^ (v << 3) ^ (v << 4)
}

/// `E = F128 = K[y]/(y^2 + x*y + 1)` with limbs `[c0, c1]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct F128 {
    pub c0: u64,
    pub c1: u64,
}

impl F128 {
    pub const ZERO: Self = Self { c0: 0, c1: 0 };
    pub const ONE: Self = Self { c0: 1, c1: 0 };

    #[inline(always)]
    pub const fn new(c0: u64, c1: u64) -> Self {
        Self { c0, c1 }
    }

    #[inline(always)]
    pub const fn to_limbs(self) -> [u64; 2] {
        [self.c0, self.c1]
    }

    #[inline(always)]
    pub const fn to_u32x4(self) -> [u32; 4] {
        [
            self.c0 as u32,
            (self.c0 >> 32) as u32,
            self.c1 as u32,
            (self.c1 >> 32) as u32,
        ]
    }

    #[inline(always)]
    pub const fn from_u32x4(v: [u32; 4]) -> Self {
        Self {
            c0: (v[0] as u64) | ((v[1] as u64) << 32),
            c1: (v[2] as u64) | ((v[3] as u64) << 32),
        }
    }

    #[inline(always)]
    pub const fn mul_const(self, rhs: Self) -> Self {
        let p0 = clmul64(self.c0, rhs.c0);
        let p1 = clmul64(self.c1, rhs.c1);
        let middle = clmul64(self.c0 ^ self.c1, rhs.c0 ^ rhs.c1) ^ p0 ^ p1;
        Self::new(reduce64(p0 ^ p1), reduce64(middle ^ (p1 << 1)))
    }

    #[inline(always)]
    pub const fn mul_unreduced(self, rhs: Self) -> F128Unreduced {
        let p0 = clmul64(self.c0, rhs.c0);
        let p1 = clmul64(self.c1, rhs.c1);
        let middle = clmul64(self.c0 ^ self.c1, rhs.c0 ^ rhs.c1) ^ p0 ^ p1;
        F128Unreduced {
            lo: p0 ^ p1,
            hi: middle ^ (p1 << 1),
        }
    }
}

/// Deferred-reduction `F128` accumulator, matching `leanVM`'s `F128Unreduced`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct F128Unreduced {
    pub lo: u128,
    pub hi: u128,
}

impl F128Unreduced {
    pub const ZERO: Self = Self { lo: 0, hi: 0 };

    #[inline(always)]
    pub const fn reduce(self) -> F128 {
        F128::new(reduce64(self.lo), reduce64(self.hi))
    }
}

impl BitXorAssign for F128Unreduced {
    #[inline(always)]
    fn bitxor_assign(&mut self, rhs: Self) {
        self.lo ^= rhs.lo;
        self.hi ^= rhs.hi;
    }
}

impl Add for F128 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.c0 ^ rhs.c0, self.c1 ^ rhs.c1)
    }
}

impl AddAssign for F128 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.c0 ^= rhs.c0;
        self.c1 ^= rhs.c1;
    }
}

impl BitXor for F128 {
    type Output = Self;
    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        Self::new(self.c0 ^ rhs.c0, self.c1 ^ rhs.c1)
    }
}

impl BitXorAssign for F128 {
    #[inline(always)]
    fn bitxor_assign(&mut self, rhs: Self) {
        self.c0 ^= rhs.c0;
        self.c1 ^= rhs.c1;
    }
}

impl Mul for F128 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self.mul_const(rhs)
    }
}

impl MulAssign for F128 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.mul_const(rhs);
    }
}

/// Exact `eq_table` matching `leanVM`'s `primitives::multilinear::eq_table` (LSB-first).
pub fn eq_table(r: &[F128]) -> Vec<F128> {
    let mut out = vec![F128::ZERO; 1usize << r.len()];
    out[0] = F128::ONE;
    for (i, &rk) in r.iter().enumerate() {
        let half = 1usize << i;
        let (lo, hi) = out[..2 * half].split_at_mut(half);
        for (l, h) in lo.iter_mut().zip(hi.iter_mut()) {
            let p = *l * rk;
            *h = p;
            *l += p;
        }
    }
    out
}

/// Deterministic PRNG matching `leanVM`'s `SplitMix64` / LCG style for reproducible test vectors.
pub struct TestRng(u64);

impl TestRng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline(always)]
    pub fn next_f128(&mut self) -> F128 {
        F128::new(self.next_u64(), self.next_u64())
    }
}

/// Verify against `repos/leanVM/crates/verifier/src/field.rs` exact reference vectors.
pub fn verify_field_vectors() {
    let k_vectors: [(u64, u64, u64); 3] = [
        (0x01090913877ed8ed, 0x66ab35ac2768468f, 0x50c4519dc383744a),
        (0xa7715ae18f12a3b5, 0x05743059f43fa4f5, 0xeb64cd9cd9cda6df),
        (0xbd3efb4705e79ddd, 0x3aff618604de4ae0, 0xc3d7a95fa9cb59bb),
    ];
    for (a, b, c) in k_vectors {
        assert_eq!(reduce64(clmul64(a, b)), c, "K mul mismatch");
    }

    let e_vectors: [([u64; 2], [u64; 2], [u64; 2]); 4] = [
        (
            [0x8a1d921ca352a3c3, 0xa10d04b240699a83],
            [0x936d4747ab0e6d1c, 0xe46ab5adb68f9c7d],
            [0xfbbffa3000b331c0, 0xbf494d14ce4eadf8],
        ),
        (
            [0x4ced30628e0cd071, 0xc694494e11044370],
            [0x079184601cbc456d, 0xc2b90e2d4a7acb31],
            [0x1df92a5bbf394f60, 0x4f9871091371b5d2],
        ),
        (
            [0x1f7678795f345ff4, 0xd584a285e92195e8],
            [0xa4fab233b7895f8e, 0xe8c4546870efc3e0],
            [0x39944740fab79b32, 0x677a979829fc8fea],
        ),
        (
            [0xf8a7e4e12a61d563, 0x852495966643d5c8],
            [0x5b2495d1eb090346, 0x786d6f68d7273a2f],
            [0x6617b862c301fca8, 0x1edae1e051362791],
        ),
    ];
    for (a, b, c) in e_vectors {
        let fa = F128::new(a[0], a[1]);
        let fb = F128::new(b[0], b[1]);
        let fc = F128::new(c[0], c[1]);
        assert_eq!(fa * fb, fc, "E mul mismatch");
        assert_eq!(fa.mul_unreduced(fb).reduce(), fc, "E mul_unreduced mismatch");
    }
}
