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
#[repr(transparent)]
pub struct K(pub u64);

/// Zero-copy little-endian byte view of `&[K]` (sound on little-endian targets via `#[repr(transparent)]`).
#[cfg(target_endian = "little")]
#[inline(always)]
pub fn k_slice_as_le_bytes(ks: &[K]) -> &[u8] {
    unsafe { core::slice::from_raw_parts(ks.as_ptr() as *const u8, ks.len() * 8) }
}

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
    pub const fn times_x(self) -> Self {
        let mask = (((self.0 as i64) >> 63) as u64) & 0x1b;
        Self((self.0 << 1) ^ mask)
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

#[repr(C)]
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

#[repr(C)]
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

    /// Exact characteristic-2 square root `self^(2^255) = (self^(2^128))^(2^127)` in `GF(2^256)`.
    #[inline]
    pub fn sqrt(self) -> Self {
        let mut v = self.frobenius();
        for _ in 0..127 {
            v = v.square();
        }
        v
    }

    /// Fast byte-LUT characteristic-2 square root in `GF(2^256)`: `32` lookups + XORs (~15 ns vs 1,000 ns!).
    #[inline]
    pub fn sqrt_fast(self) -> Self {
        use std::sync::OnceLock;
        static LUT: OnceLock<Box<[[E256; 256]; 32]>> = OnceLock::new();
        let lut = LUT.get_or_init(|| {
            let mut tables = Box::new([[E256::ZERO; 256]; 32]);
            for byte_idx in 0..32 {
                let mut basis = [E256::ZERO; 8];
                for bit in 0..8 {
                    let mut raw = [0u8; 32];
                    raw[byte_idx] = 1u8 << bit;
                    basis[bit] = E256::from_le_bytes(&raw).sqrt();
                }
                for v in 1..256usize {
                    let lsb = v.trailing_zeros() as usize;
                    tables[byte_idx][v] = tables[byte_idx][v & (v - 1)] + basis[lsb];
                }
            }
            tables
        });
        let limbs = self.to_limbs();
        let mut acc = E256::ZERO;
        for w in 0..4 {
            let lw = limbs[w];
            let base = w * 8;
            for k in 0..8 {
                acc += lut[base + k][((lw >> (8 * k)) & 0xff) as usize];
            }
        }
        acc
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

// =============================================================================
// 4-Way AVX-512 VPCLMULQDQ Vectorized `E256` (`E256x4`)
// =============================================================================
//
// Layout: two 512-bit chunks `[E128; 4]` (64-byte aligned for single-cycle AVX-512 loads/stores!):
//   `c0`: `[e0.c0, e1.c0, e2.c0, e3.c0]` (4 packed 128-bit `E128` elements = 1 `__m512i`!)
//   `c1`: `[e0.c1, e1.c1, e2.c1, e3.c1]` (4 packed 128-bit `E128` elements = 1 `__m512i`!)
//
// Each 4-way `E256` multiplication runs 3 Karatsuba calls to `e128x4_mul`
// (= 12 `vpclmulqdq` + 3 8-wide GF(2^64) reductions = 3 `vpclmulqdq` per `E256` mul!).

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C, align(64))]
pub struct E256x4 {
    pub c0: [E128; 4],
    pub c1: [E128; 4],
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq",
    target_feature = "avx512vl"
))]
mod e256x4_avx512 {
    use super::{E128, E256x4, K};
    use core::arch::x86_64::{
        __m512i, _mm512_and_si512, _mm512_clmulepi64_epi128, _mm512_load_si512,
        _mm512_maskz_mov_epi64, _mm512_set_epi64, _mm512_set1_epi64, _mm512_setzero_si512,
        _mm512_shuffle_epi32, _mm512_slli_epi64, _mm512_srli_epi64, _mm512_store_si512,
        _mm512_sub_epi64, _mm512_ternarylogic_epi64, _mm512_unpackhi_epi64, _mm512_unpacklo_epi64,
        _mm512_xor_si512,
    };

    #[inline(always)]
    pub unsafe fn load4(a: &[E128; 4]) -> __m512i {
        unsafe { _mm512_load_si512(a.as_ptr() as *const __m512i) }
    }

    #[inline(always)]
    pub unsafe fn store4(dst: &mut [E128; 4], v: __m512i) {
        unsafe { _mm512_store_si512(dst.as_mut_ptr() as *mut __m512i, v) }
    }

    /// 8-wide `times_x` modulo `x^64 + x^4 + x^3 + x + 1` on 4 packed `E128` elements.
    #[inline(always)]
    pub unsafe fn e128x4_times_x(v: __m512i) -> __m512i {
        unsafe {
            let shl1 = _mm512_slli_epi64::<1>(v);
            let top = _mm512_srli_epi64::<63>(v);
            let mask = _mm512_sub_epi64(_mm512_setzero_si512(), top);
            let poly = _mm512_and_si512(mask, _mm512_set1_epi64(0x1B));
            _mm512_xor_si512(shl1, poly)
        }
    }

    /// 4-wide `E128::times_y`: `(c0, c1) -> (c1, c0 ^ times_x(c1))`.
    #[inline(always)]
    pub unsafe fn e128x4_times_y(v: __m512i) -> __m512i {
        unsafe {
            let swapped = _mm512_shuffle_epi32::<0x4E>(v);
            let tx = e128x4_times_x(v);
            let tx_hi = _mm512_maskz_mov_epi64(0xAA, tx);
            _mm512_xor_si512(swapped, tx_hi)
        }
    }

    /// 4-wide unreduced `E128 * E128` fused XOR-accumulate (`vpternlogq(0x96)` saves 2 XORs per call!).
    #[inline(always)]
    pub unsafe fn e128x4_mul_acc_unreduced(
        lo_acc: &mut __m512i,
        hi_acc: &mut __m512i,
        a: __m512i,
        b: __m512i,
    ) {
        unsafe {
            let p0 = _mm512_clmulepi64_epi128::<0x00>(a, b);
            let p1 = _mm512_clmulepi64_epi128::<0x11>(a, b);
            let a_sw = _mm512_shuffle_epi32::<0x4E>(a);
            let b_sw = _mm512_shuffle_epi32::<0x4E>(b);
            let a_xor = _mm512_xor_si512(a, a_sw);
            let b_xor = _mm512_xor_si512(b, b_sw);
            let p_mid = _mm512_clmulepi64_epi128::<0x00>(a_xor, b_xor);

            let lo_bit63 = _mm512_srli_epi64::<63>(p1);
            let carry_hi = _mm512_maskz_mov_epi64(0xAA, _mm512_shuffle_epi32::<0x4E>(lo_bit63));
            let p1_shl1 = _mm512_xor_si512(_mm512_slli_epi64::<1>(p1), carry_hi);

            *lo_acc = _mm512_ternarylogic_epi64(*lo_acc, p0, p1, 0x96);
            let mid = _mm512_ternarylogic_epi64(p_mid, p0, p1, 0x96);
            *hi_acc = _mm512_ternarylogic_epi64(*hi_acc, mid, p1_shl1, 0x96);
        }
    }

    /// 4-wide unreduced `E128 * E128` (`(lo_128, hi_128)` BEFORE GF(2^64) reduction — linear under XOR!).
    #[inline(always)]
    pub unsafe fn e128x4_mul_unreduced(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
        unsafe {
            let p0 = _mm512_clmulepi64_epi128::<0x00>(a, b);
            let p1 = _mm512_clmulepi64_epi128::<0x11>(a, b);
            let a_sw = _mm512_shuffle_epi32::<0x4E>(a);
            let b_sw = _mm512_shuffle_epi32::<0x4E>(b);
            let a_xor = _mm512_xor_si512(a, a_sw);
            let b_xor = _mm512_xor_si512(b, b_sw);
            let p_mid = _mm512_clmulepi64_epi128::<0x00>(a_xor, b_xor);

            let lo_bit63 = _mm512_srli_epi64::<63>(p1);
            let carry_hi = _mm512_maskz_mov_epi64(0xAA, _mm512_shuffle_epi32::<0x4E>(lo_bit63));
            let p1_shl1 = _mm512_xor_si512(_mm512_slli_epi64::<1>(p1), carry_hi);

            let lo_128 = _mm512_xor_si512(p0, p1);
            let mid = _mm512_ternarylogic_epi64(p_mid, p0, p1, 0x96);
            let hi_128 = _mm512_xor_si512(mid, p1_shl1);
            (lo_128, hi_128)
        }
    }

    /// Single 8-wide `GF(2^64)` reduction of an unreduced `(lo_128, hi_128)` `E128x4` accumulator!
    #[inline(always)]
    pub unsafe fn e128x4_reduce_unreduced(lo_128: __m512i, hi_128: __m512i) -> __m512i {
        unsafe {
            let lo_vec = _mm512_unpacklo_epi64(lo_128, hi_128);
            let hi_vec = _mm512_unpackhi_epi64(lo_128, hi_128);
            let s63 = _mm512_srli_epi64::<63>(hi_vec);
            let s61 = _mm512_srli_epi64::<61>(hi_vec);
            let s60 = _mm512_srli_epi64::<60>(hi_vec);
            let v = _mm512_ternarylogic_epi64(hi_vec, s63, _mm512_xor_si512(s61, s60), 0x96);
            let v1 = _mm512_slli_epi64::<1>(v);
            let v3 = _mm512_slli_epi64::<3>(v);
            let v4 = _mm512_slli_epi64::<4>(v);
            let t = _mm512_ternarylogic_epi64(lo_vec, v, v1, 0x96);
            _mm512_ternarylogic_epi64(t, v3, v4, 0x96)
        }
    }

    /// 4-wide `E128 * E128` using 3-`vpclmulqdq` Karatsuba + 1 single 8-wide GF(2^64) reduction!
    #[inline(always)]
    pub unsafe fn e128x4_mul(a: __m512i, b: __m512i) -> __m512i {
        unsafe {
            let (lo_128, hi_128) = e128x4_mul_unreduced(a, b);
            e128x4_reduce_unreduced(lo_128, hi_128)
        }
    }

    /// 4-wide `E128 * K` (`k_rep = [k0, k0, k1, k1, k2, k2, k3, k3]`) using ONLY 2 `vpclmulqdq`s
    /// + 1 single 8-wide GF(2^64) reduction!
    #[inline(always)]
    pub unsafe fn e128x4_mul_krep(a: __m512i, k_rep: __m512i) -> __m512i {
        unsafe {
            let p0 = _mm512_clmulepi64_epi128::<0x00>(a, k_rep);
            let p1 = _mm512_clmulepi64_epi128::<0x11>(a, k_rep);
            let lo_vec = _mm512_unpacklo_epi64(p0, p1);
            let hi_vec = _mm512_unpackhi_epi64(p0, p1);
            let s63 = _mm512_srli_epi64::<63>(hi_vec);
            let s61 = _mm512_srli_epi64::<61>(hi_vec);
            let s60 = _mm512_srli_epi64::<60>(hi_vec);
            let v = _mm512_ternarylogic_epi64(hi_vec, s63, _mm512_xor_si512(s61, s60), 0x96);
            let v1 = _mm512_slli_epi64::<1>(v);
            let v3 = _mm512_slli_epi64::<3>(v);
            let v4 = _mm512_slli_epi64::<4>(v);
            let t = _mm512_ternarylogic_epi64(lo_vec, v, v1, 0x96);
            _mm512_ternarylogic_epi64(t, v3, v4, 0x96)
        }
    }

    #[inline(always)]
    pub unsafe fn e256x4_mul_k4(a: E256x4, k: [K; 4]) -> E256x4 {
        let mut out = E256x4::ZERO;
        unsafe {
            let k_rep = _mm512_set_epi64(
                k[3].0 as i64,
                k[3].0 as i64,
                k[2].0 as i64,
                k[2].0 as i64,
                k[1].0 as i64,
                k[1].0 as i64,
                k[0].0 as i64,
                k[0].0 as i64,
            );
            store4(&mut out.c0, e128x4_mul_krep(load4(&a.c0), k_rep));
            store4(&mut out.c1, e128x4_mul_krep(load4(&a.c1), k_rep));
        }
        out
    }

    #[inline(always)]
    pub unsafe fn e256x4_mul_k_scalar(a: E256x4, k: K) -> E256x4 {
        let mut out = E256x4::ZERO;
        unsafe {
            let k_rep = _mm512_set1_epi64(k.0 as i64);
            store4(&mut out.c0, e128x4_mul_krep(load4(&a.c0), k_rep));
            store4(&mut out.c1, e128x4_mul_krep(load4(&a.c1), k_rep));
        }
        out
    }

    #[inline(always)]
    pub unsafe fn e256x4_add(a: E256x4, b: E256x4) -> E256x4 {
        let mut out = E256x4::ZERO;
        unsafe {
            store4(&mut out.c0, _mm512_xor_si512(load4(&a.c0), load4(&b.c0)));
            store4(&mut out.c1, _mm512_xor_si512(load4(&a.c1), load4(&b.c1)));
        }
        out
    }

    #[inline(always)]
    pub unsafe fn e256x4_xor3(a: E256x4, b: E256x4, c: E256x4) -> E256x4 {
        let mut out = E256x4::ZERO;
        unsafe {
            store4(
                &mut out.c0,
                _mm512_ternarylogic_epi64(load4(&a.c0), load4(&b.c0), load4(&c.c0), 0x96),
            );
            store4(
                &mut out.c1,
                _mm512_ternarylogic_epi64(load4(&a.c1), load4(&b.c1), load4(&c.c1), 0x96),
            );
        }
        out
    }

    #[inline(always)]
    pub unsafe fn e256x4_times_x(a: E256x4) -> E256x4 {
        let mut out = E256x4::ZERO;
        unsafe {
            store4(&mut out.c0, e128x4_times_x(load4(&a.c0)));
            store4(&mut out.c1, e128x4_times_x(load4(&a.c1)));
        }
        out
    }

    #[inline(always)]
    pub unsafe fn e256x4_mul(a: E256x4, b: E256x4) -> E256x4 {
        let mut out = E256x4::ZERO;
        unsafe {
            let a0 = load4(&a.c0);
            let a1 = load4(&a.c1);
            let b0 = load4(&b.c0);
            let b1 = load4(&b.c1);
            let p0 = e128x4_mul(a0, b0);
            let p1 = e128x4_mul(a1, b1);
            let mid = _mm512_ternarylogic_epi64(
                e128x4_mul(_mm512_xor_si512(a0, a1), _mm512_xor_si512(b0, b1)),
                p0,
                p1,
                0x96,
            );
            store4(&mut out.c0, _mm512_xor_si512(p0, e128x4_times_y(p1)));
            store4(&mut out.c1, _mm512_xor_si512(mid, e128x4_times_x(p1)));
        }
        out
    }
}

/// Unreduced 4-way AVX-512 `E256 * E256` Karatsuba accumulator: delays ALL `GF(2^64)` reductions,
/// `times_x`, and `times_y` until `finish()` (2× fewer instructions in `quad_sums` & WHIR dot products!).
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct E256x4Acc {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq",
        target_feature = "avx512vl"
    ))]
    p: [core::arch::x86_64::__m512i; 6],
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq",
        target_feature = "avx512vl"
    )))]
    acc: E256x4,
}

impl E256x4Acc {
    #[inline(always)]
    pub fn zero() -> Self {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        ))]
        unsafe {
            let z = core::arch::x86_64::_mm512_setzero_si512();
            Self { p: [z; 6] }
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        )))]
        Self { acc: E256x4::ZERO }
    }

    #[inline(always)]
    pub fn mul_acc(&mut self, a: E256x4, b: E256x4) {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        ))]
        unsafe {
            use core::arch::x86_64::_mm512_xor_si512;
            let a0 = e256x4_avx512::load4(&a.c0);
            let a1 = e256x4_avx512::load4(&a.c1);
            let b0 = e256x4_avx512::load4(&b.c0);
            let b1 = e256x4_avx512::load4(&b.c1);
            let [mut p0, mut p1, mut p2, mut p3, mut p4, mut p5] = self.p;
            e256x4_avx512::e128x4_mul_acc_unreduced(&mut p0, &mut p1, a0, b0);
            e256x4_avx512::e128x4_mul_acc_unreduced(&mut p2, &mut p3, a1, b1);
            e256x4_avx512::e128x4_mul_acc_unreduced(
                &mut p4,
                &mut p5,
                _mm512_xor_si512(a0, a1),
                _mm512_xor_si512(b0, b1),
            );
            self.p = [p0, p1, p2, p3, p4, p5];
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        )))]
        {
            self.acc = self.acc.mul_acc(a, b);
        }
    }

    #[inline(always)]
    pub fn finish(self) -> E256x4 {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        ))]
        unsafe {
            use core::arch::x86_64::{_mm512_ternarylogic_epi64, _mm512_xor_si512};
            let r0 = e256x4_avx512::e128x4_reduce_unreduced(self.p[0], self.p[1]);
            let r1 = e256x4_avx512::e128x4_reduce_unreduced(self.p[2], self.p[3]);
            let rm = e256x4_avx512::e128x4_reduce_unreduced(self.p[4], self.p[5]);
            let mid = _mm512_ternarylogic_epi64(rm, r0, r1, 0x96);
            let mut out = E256x4::ZERO;
            e256x4_avx512::store4(&mut out.c0, _mm512_xor_si512(r0, e256x4_avx512::e128x4_times_y(r1)));
            e256x4_avx512::store4(&mut out.c1, _mm512_xor_si512(mid, e256x4_avx512::e128x4_times_x(r1)));
            out
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        )))]
        self.acc
    }

    #[inline(always)]
    pub fn hsum(self) -> E256 {
        self.finish().hsum()
    }
}

/// Unreduced 4-way AVX-512 `E256 * [K; 4]` accumulator: ONLY 4 `vpclmulqdq` + 4 XORs per step
/// (delays ALL `GF(2^64)` reductions until `finish()` — 3× fewer instructions in WHIR L0!).
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct E256x4KAcc {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq",
        target_feature = "avx512vl"
    ))]
    p: [core::arch::x86_64::__m512i; 4],
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq",
        target_feature = "avx512vl"
    )))]
    acc: E256x4,
}

impl E256x4KAcc {
    #[inline(always)]
    pub fn zero() -> Self {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        ))]
        unsafe {
            let z = core::arch::x86_64::_mm512_setzero_si512();
            Self { p: [z; 4] }
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        )))]
        Self { acc: E256x4::ZERO }
    }

    #[inline(always)]
    pub fn mul_k4_acc(&mut self, a: E256x4, k: [K; 4]) {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        ))]
        unsafe {
            use core::arch::x86_64::{_mm512_clmulepi64_epi128, _mm512_set_epi64, _mm512_xor_si512};
            let k_rep = _mm512_set_epi64(
                k[3].0 as i64,
                k[3].0 as i64,
                k[2].0 as i64,
                k[2].0 as i64,
                k[1].0 as i64,
                k[1].0 as i64,
                k[0].0 as i64,
                k[0].0 as i64,
            );
            let a0 = e256x4_avx512::load4(&a.c0);
            let a1 = e256x4_avx512::load4(&a.c1);
            self.p[0] = _mm512_xor_si512(self.p[0], _mm512_clmulepi64_epi128::<0x00>(a0, k_rep));
            self.p[1] = _mm512_xor_si512(self.p[1], _mm512_clmulepi64_epi128::<0x11>(a0, k_rep));
            self.p[2] = _mm512_xor_si512(self.p[2], _mm512_clmulepi64_epi128::<0x00>(a1, k_rep));
            self.p[3] = _mm512_xor_si512(self.p[3], _mm512_clmulepi64_epi128::<0x11>(a1, k_rep));
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        )))]
        {
            self.acc = self.acc.add(a.mul_k4(k));
        }
    }

    #[inline(always)]
    pub fn finish(self) -> E256x4 {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        ))]
        unsafe {
            let mut out = E256x4::ZERO;
            e256x4_avx512::store4(
                &mut out.c0,
                e256x4_avx512::e128x4_reduce_unreduced(self.p[0], self.p[1]),
            );
            e256x4_avx512::store4(
                &mut out.c1,
                e256x4_avx512::e128x4_reduce_unreduced(self.p[2], self.p[3]),
            );
            out
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        )))]
        self.acc
    }

    #[inline(always)]
    pub fn hsum(self) -> E256 {
        self.finish().hsum()
    }
}

impl E256x4 {
    pub const ZERO: Self = Self {
        c0: [E128::ZERO; 4],
        c1: [E128::ZERO; 4],
    };

    #[inline(always)]
    pub const fn splat(v: E256) -> Self {
        Self {
            c0: [v.c0; 4],
            c1: [v.c1; 4],
        }
    }

    #[inline(always)]
    pub const fn from_array(vals: [E256; 4]) -> Self {
        Self {
            c0: [vals[0].c0, vals[1].c0, vals[2].c0, vals[3].c0],
            c1: [vals[0].c1, vals[1].c1, vals[2].c1, vals[3].c1],
        }
    }

    #[inline(always)]
    pub fn from_slice(s: &[E256]) -> Self {
        Self::from_array([s[0], s[1], s[2], s[3]])
    }

    #[inline(always)]
    pub const fn to_array(self) -> [E256; 4] {
        [
            E256::new(self.c0[0], self.c1[0]),
            E256::new(self.c0[1], self.c1[1]),
            E256::new(self.c0[2], self.c1[2]),
            E256::new(self.c0[3], self.c1[3]),
        ]
    }

    #[inline(always)]
    pub fn write_slice(self, dst: &mut [E256]) {
        let a = self.to_array();
        dst[0] = a[0];
        dst[1] = a[1];
        dst[2] = a[2];
        dst[3] = a[3];
    }

    /// Horizontal XOR sum of all 4 lanes into a single `E256`.
    #[inline(always)]
    pub fn hsum(self) -> E256 {
        E256::new(
            self.c0[0] + self.c0[1] + self.c0[2] + self.c0[3],
            self.c1[0] + self.c1[1] + self.c1[2] + self.c1[3],
        )
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        ))]
        unsafe {
            e256x4_avx512::e256x4_add(self, rhs)
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        )))]
        {
            Self {
                c0: [
                    self.c0[0] + rhs.c0[0],
                    self.c0[1] + rhs.c0[1],
                    self.c0[2] + rhs.c0[2],
                    self.c0[3] + rhs.c0[3],
                ],
                c1: [
                    self.c1[0] + rhs.c1[0],
                    self.c1[1] + rhs.c1[1],
                    self.c1[2] + rhs.c1[2],
                    self.c1[3] + rhs.c1[3],
                ],
            }
        }
    }

    /// 3-way XOR `a ^ b ^ c` in a single `vpternlogq(0x96)` instruction per half!
    #[inline(always)]
    pub fn xor3(a: Self, b: Self, c: Self) -> Self {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        ))]
        unsafe {
            e256x4_avx512::e256x4_xor3(a, b, c)
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        )))]
        {
            a.add(b).add(c)
        }
    }

    #[inline(always)]
    pub fn times_x(self) -> Self {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        ))]
        unsafe {
            e256x4_avx512::e256x4_times_x(self)
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        )))]
        {
            Self {
                c0: [
                    self.c0[0].times_x(),
                    self.c0[1].times_x(),
                    self.c0[2].times_x(),
                    self.c0[3].times_x(),
                ],
                c1: [
                    self.c1[0].times_x(),
                    self.c1[1].times_x(),
                    self.c1[2].times_x(),
                    self.c1[3].times_x(),
                ],
            }
        }
    }

    #[inline(always)]
    pub fn times_x2(self) -> Self {
        self.times_x().times_x()
    }

    #[inline(always)]
    pub fn mul(self, rhs: Self) -> Self {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        ))]
        unsafe {
            e256x4_avx512::e256x4_mul(self, rhs)
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        )))]
        {
            let a = self.to_array();
            let b = rhs.to_array();
            Self::from_array([a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]])
        }
    }

    #[inline(always)]
    pub fn mul_acc(self, a: Self, b: Self) -> Self {
        self.add(a.mul(b))
    }

    /// 4-wide `E256 * K` with 4 distinct base-field scalars (`4` `vpclmulqdq`s total!).
    #[inline(always)]
    pub fn mul_k4(self, k: [K; 4]) -> Self {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        ))]
        unsafe {
            e256x4_avx512::e256x4_mul_k4(self, k)
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        )))]
        {
            let a = self.to_array();
            Self::from_array([a[0] * k[0], a[1] * k[1], a[2] * k[2], a[3] * k[3]])
        }
    }

    /// 4-wide `E256 * K` with 1 broadcast base-field scalar (`4` `vpclmulqdq`s total!).
    #[inline(always)]
    pub fn mul_k(self, k: K) -> Self {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        ))]
        unsafe {
            e256x4_avx512::e256x4_mul_k_scalar(self, k)
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq",
            target_feature = "avx512vl"
        )))]
        {
            let a = self.to_array();
            Self::from_array([a[0] * k, a[1] * k, a[2] * k, a[3] * k])
        }
    }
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
            assert_eq!(a.sqrt().square(), a);
            assert_eq!(a * a.inv(), E256::ONE);
            let f128 = (0..128).fold(a, |v, _| v.square());
            assert_eq!(a.frobenius(), f128);
            assert_eq!(E256::from_le_bytes(&a.to_le_bytes()), a);
        }
        assert_eq!(E256::ZERO.inv(), E256::ZERO);
    }

    #[test]
    fn e256x4_avx512_vpclmulqdq_matches_scalar_bit_exact() {
        let mut state = 0x2026_1127_dead_beef_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut rand_e256 = || E256::from_limbs([next(), next(), next(), next()]);

        // Include edge cases (0, 1, MSB set in every limb) + 256 random 4-wide vectors!
        let edges = [
            E256::ZERO,
            E256::ONE,
            E256::Z,
            E256::from_limbs([u64::MAX, u64::MAX, u64::MAX, u64::MAX]),
        ];
        let ea = E256x4::from_array(edges);
        let eb = E256x4::from_array([
            E256::from_limbs([1 << 63, 1 << 63, 1 << 63, 1 << 63]),
            E256::from_limbs([0x8000_0000_0000_0001, 0x1b, 0xdead, 0xbeef]),
            E256::ONE,
            E256::from_limbs([u64::MAX, 0, u64::MAX, 1 << 63]),
        ]);
        let prod_e = ea.mul(eb).to_array();
        let sum_e = ea.add(eb).to_array();
        let tx_e = eb.times_x().to_array();
        for i in 0..4 {
            assert_eq!(prod_e[i], edges[i] * eb.to_array()[i]);
            assert_eq!(sum_e[i], edges[i] + eb.to_array()[i]);
            assert_eq!(tx_e[i], eb.to_array()[i].times_x());
        }

        for _ in 0..256 {
            let a = [rand_e256(), rand_e256(), rand_e256(), rand_e256()];
            let b = [rand_e256(), rand_e256(), rand_e256(), rand_e256()];
            let c = [rand_e256(), rand_e256(), rand_e256(), rand_e256()];
            let va = E256x4::from_array(a);
            let vb = E256x4::from_array(b);
            let vc = E256x4::from_array(c);

            let got_add = va.add(vb).to_array();
            let got_mul = va.mul(vb).to_array();
            let got_mac = vc.mul_acc(va, vb).to_array();
            let got_tx = va.times_x().to_array();
            let got_tx2 = va.times_x2().to_array();
            let ks = [
                K(a[0].c0.c0 ^ b[1].c1.c0),
                K(a[1].c0.c1 ^ b[2].c1.c1),
                K(a[2].c1.c0 ^ b[3].c0.c0),
                K(a[3].c1.c1 ^ b[0].c0.c1),
            ];
            let got_mk4 = va.mul_k4(ks).to_array();
            let got_mks = va.mul_k(ks[0]).to_array();
            for i in 0..4 {
                assert_eq!(got_add[i], a[i] + b[i]);
                assert_eq!(got_mul[i], a[i] * b[i]);
                assert_eq!(got_mac[i], c[i] + a[i] * b[i]);
                assert_eq!(got_tx[i], a[i].times_x());
                assert_eq!(got_tx2[i], a[i].times_x2());
                assert_eq!(got_mk4[i], a[i] * ks[i]);
                assert_eq!(got_mks[i], a[i] * ks[0]);
                assert_eq!(a[i].sqrt_fast(), a[i].sqrt());
            }
            assert_eq!(va.hsum(), a[0] + a[1] + a[2] + a[3]);
        }

        // Verify unreduced AVX-512 accumulators (`E256x4Acc` & `E256x4KAcc`) match scalar bit-exact!
        let mut acc_ee = E256x4Acc::zero();
        let mut acc_ek = E256x4KAcc::zero();
        let mut want_ee = [E256::ZERO; 4];
        let mut want_ek = [E256::ZERO; 4];
        for _ in 0..64 {
            let a = [rand_e256(), rand_e256(), rand_e256(), rand_e256()];
            let b = [rand_e256(), rand_e256(), rand_e256(), rand_e256()];
            let ks = [
                K(a[0].c0.c0 ^ b[1].c1.c1),
                K(a[1].c0.c1 ^ b[2].c1.c0),
                K(a[2].c1.c0 ^ b[3].c0.c1),
                K(a[3].c1.c1 ^ b[0].c0.c0),
            ];
            acc_ee.mul_acc(E256x4::from_array(a), E256x4::from_array(b));
            acc_ek.mul_k4_acc(E256x4::from_array(a), ks);
            for i in 0..4 {
                want_ee[i] += a[i] * b[i];
                want_ek[i] += a[i] * ks[i];
            }
        }
        assert_eq!(acc_ee.finish().to_array(), want_ee);
        assert_eq!(acc_ek.finish().to_array(), want_ek);
        assert_eq!(acc_ee.hsum(), want_ee[0] + want_ee[1] + want_ee[2] + want_ee[3]);
        assert_eq!(acc_ek.hsum(), want_ek[0] + want_ek[1] + want_ek[2] + want_ek[3]);
    }
}
