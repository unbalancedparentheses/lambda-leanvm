//! Binary field tower matching leanVM + 256-bit QROM challenge extension:
//! - `K`    = GF(2)[x] / (x^64 + x^4 + x^3 + x + 1)
//! - `E128` = K[y] / (y^2 + x*y + 1)
//! - `E256` = E128[z] / (z^2 + x*z + y)
//!
//! Irreducibility proof for `E256`:
//!   Over char-2 `E128`, `z^2 + x*z + y` is irreducible iff `Tr_{E128/F2}(y / x^2) = 1`.
//!   Since `Tr_{E128/K}(y) = y + (y + x) = x`, we have `Tr_{E128/K}(y / x^2) = x^{-1}`.
//!   For `x^64 + x^4 + x^3 + x + 1`, `x^{-1} = x^63 + x^3 + x^2 + 1`, whose reciprocal
//!   minimal polynomial `t^64 + t^63 + t^61 + t^60 + 1` has `t^63` coefficient 1,
//!   so `Tr_{K/F2}(x^{-1}) = 1`. Verified by unit test below!

use std::ops::{Add, AddAssign, Mul, MulAssign, Sub, SubAssign};

/// Portable 64x64 carry-less multiply (low 64 bits), identical to leanVM's verifier.
#[allow(dead_code)]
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

#[allow(dead_code)]
#[inline]
const fn clmul_sw(a: u64, b: u64) -> u128 {
    let low = clmul_low_sw(a, b);
    let high = clmul_low_sw(a.reverse_bits(), b.reverse_bits()).reverse_bits() >> 1;
    ((high as u128) << 64) | (low as u128)
}

/// Hardware-accelerated 64x64 carry-less multiply when compiled with `pclmulqdq`.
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

/// Carry-less square: spread bits of `a` to even positions.
#[inline(always)]
pub fn spread(a: u64) -> u128 {
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    {
        clmul(a, a)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
    {
        let mut x = a as u128;
        x = (x | (x << 32)) & 0x0000_0000_FFFF_FFFF_0000_0000_FFFF_FFFF;
        x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF_0000_FFFF_0000_FFFF;
        x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF_00FF_00FF_00FF_00FF;
        x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F_0F0F_0F0F_0F0F_0F0F;
        x = (x | (x << 2)) & 0x3333_3333_3333_3333_3333_3333_3333_3333;
        (x | (x << 1)) & 0x5555_5555_5555_5555_5555_5555_5555_5555
    }
}

/// Reduce 128-bit carry-less product modulo `x^64 + x^4 + x^3 + x + 1`.
#[inline(always)]
pub const fn reduce(p: u128) -> u64 {
    let (lo, hi) = (p as u64, (p >> 64) as u64);
    let spill = (hi >> 63) ^ (hi >> 61) ^ (hi >> 60);
    let v = hi ^ spill;
    lo ^ v ^ (v << 1) ^ (v << 3) ^ (v << 4)
}

/// `x * value` in `K`.
#[inline(always)]
pub const fn times_x(value: u64) -> u64 {
    (value << 1) ^ (0u64.wrapping_sub(value >> 63) & 0x1B)
}

// =============================================================================
// Base Field K = GF(2^64)
// =============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct K(pub u64);

impl K {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);
    pub const X: Self = Self(2);

    #[inline(always)]
    pub const fn to_le_bytes(self) -> [u8; 8] {
        self.0.to_le_bytes()
    }

    #[inline(always)]
    pub const fn from_le_bytes(bytes: [u8; 8]) -> Self {
        Self(u64::from_le_bytes(bytes))
    }

    #[inline(always)]
    pub fn square(self) -> Self {
        Self(reduce(spread(self.0)))
    }

    pub fn pow(self, mut exp: u64) -> Self {
        let mut base = self;
        let mut acc = Self::ONE;
        while exp != 0 {
            if exp & 1 == 1 {
                acc *= base;
            }
            base = base.square();
            exp >>= 1;
        }
        acc
    }

    /// `self^(2^64 - 2)` via Itoh-Tsujii; zero maps to zero.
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

    /// Absolute trace `Tr_{K/F2}(self) in {0, 1}`.
    pub fn trace(self) -> u64 {
        let mut acc = self;
        let mut cur = self;
        for _ in 1..64 {
            cur = cur.square();
            acc += cur;
        }
        acc.0
    }
}

impl Add for K {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}
impl AddAssign for K {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}
impl Sub for K {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}
impl SubAssign for K {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}
impl Mul for K {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(reduce(clmul(self.0, rhs.0)))
    }
}
impl MulAssign for K {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

// =============================================================================
// Intermediate Extension E128 = K[y] / (y^2 + x*y + 1)
// =============================================================================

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
    pub const fn new(c0: u64, c1: u64) -> Self {
        Self { c0, c1 }
    }

    #[inline(always)]
    pub const fn from_k(k: K) -> Self {
        Self { c0: k.0, c1: 0 }
    }

    /// `x * self` in `E128`.
    #[inline(always)]
    pub const fn times_x(self) -> Self {
        Self::new(times_x(self.c0), times_x(self.c1))
    }

    /// `y * self` in `E128`, using `y^2 = x*y + 1`.
    #[inline(always)]
    pub const fn times_y(self) -> Self {
        Self::new(self.c1, self.c0 ^ times_x(self.c1))
    }

    #[inline(always)]
    pub fn square(self) -> Self {
        let s0 = spread(self.c0);
        let s1 = spread(self.c1);
        Self::new(reduce(s0 ^ s1), reduce(s1 << 1))
    }

    /// `self^(2^64)`: K is fixed, `y -> y + x`.
    #[inline(always)]
    pub const fn frobenius(self) -> Self {
        Self::new(self.c0 ^ times_x(self.c1), self.c1)
    }

    pub fn inv(self) -> Self {
        let m = self.frobenius();
        let norm = self * m;
        m * K(norm.c0).inv()
    }

    pub fn trace(self) -> u64 {
        // Tr_{E128/K}(c0 + c1*y) = c1 * x
        K(times_x(self.c1)).trace()
    }
}

impl From<K> for E128 {
    #[inline(always)]
    fn from(v: K) -> Self {
        Self::new(v.0, 0)
    }
}

impl Add for E128 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.c0 ^ rhs.c0, self.c1 ^ rhs.c1)
    }
}
impl AddAssign for E128 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.c0 ^= rhs.c0;
        self.c1 ^= rhs.c1;
    }
}
impl Sub for E128 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self + rhs
    }
}
impl SubAssign for E128 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self += rhs;
    }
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
impl MulAssign for E128 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

// =============================================================================
// 256-Bit QROM Challenge Field E256 = E128[z] / (z^2 + x*z + y)
// =============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct E256 {
    pub c0: E128,
    pub c1: E128,
}

impl E256 {
    pub const ZERO: Self = Self {
        c0: E128::ZERO,
        c1: E128::ZERO,
    };
    pub const ONE: Self = Self {
        c0: E128::ONE,
        c1: E128::ZERO,
    };
    pub const Z: Self = Self {
        c0: E128::ZERO,
        c1: E128::ONE,
    };

    #[inline(always)]
    pub const fn new(c0: E128, c1: E128) -> Self {
        Self { c0, c1 }
    }

    #[inline(always)]
    pub const fn from_limbs(limbs: [u64; 4]) -> Self {
        Self {
            c0: E128::new(limbs[0], limbs[1]),
            c1: E128::new(limbs[2], limbs[3]),
        }
    }

    #[inline(always)]
    pub const fn to_limbs(self) -> [u64; 4] {
        [self.c0.c0, self.c0.c1, self.c1.c0, self.c1.c1]
    }

    #[inline(always)]
    pub fn to_le_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        let limbs = self.to_limbs();
        for i in 0..4 {
            out[i * 8..(i + 1) * 8].copy_from_slice(&limbs[i].to_le_bytes());
        }
        out
    }

    #[inline(always)]
    pub fn from_le_bytes(bytes: &[u8; 32]) -> Self {
        let mut limbs = [0u64; 4];
        for i in 0..4 {
            limbs[i] = u64::from_le_bytes(bytes[i * 8..(i + 1) * 8].try_into().unwrap());
        }
        Self::from_limbs(limbs)
    }

    /// `x * self` in `E256` (ZERO `clmul`s — 4 shifts + 4 masked XORs!).
    #[inline(always)]
    pub const fn times_x(self) -> Self {
        Self::new(self.c0.times_x(), self.c1.times_x())
    }

    /// `x^2 * self` in `E256` (ZERO `clmul`s!).
    #[inline(always)]
    pub const fn times_x2(self) -> Self {
        self.times_x().times_x()
    }

    /// `(a0 + a1*z)^2 = (a0^2 + y*a1^2) + (x*a1^2)*z`.
    #[inline(always)]
    pub fn square(self) -> Self {
        let s0 = self.c0.square();
        let s1 = self.c1.square();
        Self::new(s0 + s1.times_y(), s1.times_x())
    }

    /// `self^(2^128)`: `E128` is fixed, `z -> z + x`.
    #[inline(always)]
    pub const fn frobenius(self) -> Self {
        let new_c0 = E128::new(
            self.c0.c0 ^ times_x(self.c1.c0),
            self.c0.c1 ^ times_x(self.c1.c1),
        );
        Self::new(new_c0, self.c1)
    }

    pub fn pow(self, mut exp: u64) -> Self {
        let mut base = self;
        let mut acc = Self::ONE;
        while exp != 0 {
            if exp & 1 == 1 {
                acc *= base;
            }
            base = base.square();
            exp >>= 1;
        }
        acc
    }

    /// Norm inversion via `E128`: `self * self^(2^128) in E128`; zero maps to zero.
    pub fn inv(self) -> Self {
        let conj = self.frobenius();
        let norm = self * conj;
        debug_assert_eq!(norm.c1, E128::ZERO);
        let norm_inv = norm.c0.inv();
        Self::new(conj.c0 * norm_inv, conj.c1 * norm_inv)
    }
}

impl From<K> for E256 {
    #[inline(always)]
    fn from(v: K) -> Self {
        Self::new(E128::from(v), E128::ZERO)
    }
}

impl From<E128> for E256 {
    #[inline(always)]
    fn from(v: E128) -> Self {
        Self::new(v, E128::ZERO)
    }
}

impl Add for E256 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.c0 + rhs.c0, self.c1 + rhs.c1)
    }
}
impl AddAssign for E256 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.c0 += rhs.c0;
        self.c1 += rhs.c1;
    }
}
impl Sub for E256 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self + rhs
    }
}
impl SubAssign for E256 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self += rhs;
    }
}
impl Mul for E256 {
    type Output = Self;
    /// Karatsuba: 3 `E128` multiplications (= 9 hardware `clmul`s) + shifts/XORs.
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
    fn mul(self, rhs: K) -> Self {
        Self::new(self.c0 * rhs, self.c1 * rhs)
    }
}
impl Mul<E128> for E256 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: E128) -> Self {
        Self::new(self.c0 * rhs, self.c1 * rhs)
    }
}
impl MulAssign for E256 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

/// `[1, base, base^2, ..., base^(count-1)]`.
pub fn powers_e256(base: E256, count: usize) -> Vec<E256> {
    let mut out = Vec::with_capacity(count);
    let mut cur = E256::ONE;
    for _ in 0..count {
        out.push(cur);
        cur *= base;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact leanVM K reference vectors from `repos/leanVM/crates/verifier/src/field.rs`.
    const K_VECTORS: [(u64, u64, u64); 3] = [
        (0x01090913877ed8ed, 0x66ab35ac2768468f, 0x50c4519dc383744a),
        (0xa7715ae18f12a3b5, 0x05743059f43fa4f5, 0xeb64cd9cd9cda6df),
        (0xbd3efb4705e79ddd, 0x3aff618604de4ae0, 0xc3d7a95fa9cb59bb),
    ];

    /// Exact leanVM E128 reference vectors: (a, b, a*b, a^2, a^-1).
    const E128_VECTORS: [([u64; 2], [u64; 2], [u64; 2], [u64; 2], [u64; 2]); 4] = [
        (
            [0x8a1d921ca352a3c3, 0xa10d04b240699a83],
            [0x936d4747ab0e6d1c, 0xe46ab5adb68f9c7d],
            [0xfbbffa3000b331c0, 0xbf494d14ce4eadf8],
            [0x3eb21e43df9bbb1c, 0x7836265481e5ee7d],
            [0x4dbcb8833d2c881c, 0x01d5fd8ef4de46b1],
        ),
        (
            [0x4ced30628e0cd071, 0xc694494e11044370],
            [0x079184601cbc456d, 0xc2b90e2d4a7acb31],
            [0x1df92a5bbf394f60, 0x4f9871091371b5d2],
            [0x87f8c19a80de6b2b, 0xe1b7b5434dbf44ba],
            [0xe5886c008822ac39, 0x5014981d45105c3b],
        ),
        (
            [0x1f7678795f345ff4, 0xd584a285e92195e8],
            [0xa4fab233b7895f8e, 0xe8c4546870efc3e0],
            [0x39944740fab79b32, 0x677a979829fc8fea],
            [0x33bf067a3def0161, 0x7dd98b6fdaf72b54],
            [0x126bd1f8da56668e, 0xf1e4a54eaa0dc2d0],
        ),
        (
            [0xf8a7e4e12a61d563, 0x852495966643d5c8],
            [0x5b2495d1eb090346, 0x786d6f68d7273a2f],
            [0x6617b862c301fca8, 0x1edae1e051362791],
            [0xd03dc472c71a8299, 0xab7efb6717791597],
            [0x36a2e97ec7233d69, 0xb5f24753a7ede4d1],
        ),
    ];

    #[test]
    fn k_and_e128_match_leanvm_bit_exact() {
        for (a, b, c) in K_VECTORS {
            assert_eq!(K(a) * K(b), K(c));
            assert_eq!(clmul(a, b), clmul_sw(a, b));
            assert_eq!(K(a) * K(a).inv(), K::ONE);
        }
        assert_eq!(K::ZERO.inv(), K::ZERO);
        for (a, b, ab, sq, inv) in E128_VECTORS {
            let ea = E128::new(a[0], a[1]);
            let eb = E128::new(b[0], b[1]);
            assert_eq!(ea * eb, E128::new(ab[0], ab[1]));
            assert_eq!(ea.square(), E128::new(sq[0], sq[1]));
            assert_eq!(ea.inv(), E128::new(inv[0], inv[1]));
            assert_eq!(ea * ea.inv(), E128::ONE);
        }
    }

    #[test]
    fn e256_irreducibility_and_field_axioms() {
        // 1. Artin-Schreier irreducibility proof: Tr_{E128/F2}(y / x^2) == 1
        let x2_inv = (E128::X * E128::X).inv();
        assert_eq!((E128::Y * x2_inv).trace(), 1, "z^2 + x*z + y must be irreducible over E128!");

        // 2. Modulus relation z^2 == x*z + y and Frobenius z^(2^128) == z + x
        let z = E256::Z;
        let expected_z2 = E256::new(E128::Y, E128::X);
        assert_eq!(z * z, expected_z2);
        assert_eq!(z.square(), expected_z2);

        let mut z_frob = z;
        for _ in 0..128 {
            z_frob = z_frob.square();
        }
        assert_eq!(z_frob, z + E256::from(E128::X));
        assert_eq!(z_frob, z.frobenius());
        // Check z^(2^256) == z (order divides 2^256 - 1, and z not in E128)
        let mut z_256 = z_frob;
        for _ in 0..128 {
            z_256 = z_256.square();
        }
        assert_eq!(z_256, z);

        // 3. Field axioms on random elements: commutativity, associativity, distributivity, inversion, Frobenius
        let mut state = 0x2026_1127_cafe_babe_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut rand_e256 = || E256::from_limbs([next(), next(), next(), next()]);
        for _ in 0..50 {
            let (a, b, c) = (rand_e256(), rand_e256(), rand_e256());
            assert_eq!(a * b, b * a);
            assert_eq!((a * b) * c, a * (b * c));
            assert_eq!(a * (b + c), a * b + a * c);
            assert_eq!(a * a, a.square());
            assert_eq!(a * a.inv(), E256::ONE);
            let f128 = (0..128).fold(a, |v, _| v.square());
            assert_eq!(a.frobenius(), f128);
            assert_eq!(E256::from_le_bytes(&a.to_le_bytes()), a);
        }
        assert_eq!(E256::ZERO.inv(), E256::ZERO);
    }
}
