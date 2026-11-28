//! Cache-Tiled + AVX-512 VPCLMULQDQ + Rayon Factor-641 Binary Folded Reed-Solomon (FRS)
//! Good-Thomas Prime-Factor FFT (PFA) Encoder over `leanVM`'s `K = GF(2^64)`.
//!
//! Full Factor-641 domain:
//!   `N_full = 3 * 5 * 17 * 257 * 641 = 42,007,935` (`GAMMA_42M = K(0x08c8_ee86_3f5b_df91)`)
//!
//! Key Milestone 4 Optimizations:
//! 1. **Cache-Optimal Dimension Layout & Execution Order:**
//!    Using factor order `&[5, 17, 3, 257, 641]` puts `641` at `stride = 1` (100% L1-cache contiguous!)
//!    and `257` at `stride = 641` (fits inside 1.3 MiB L2/L3 cache blocks!). Executing `641 -> 257 -> 3 -> 17 -> 5`
//!    eliminates 320 MiB strided cache-miss thrashing!
//! 2. **4-Way AVX-512 `VPCLMULQDQ` (`K4`):**
//!    Executes 4 independent `GF(2^64)` multiplications in a single `__m512i` `_mm512_clmulepi64_epi128`
//!    instruction + vectorized modular reduction, tiling 4 contiguous `inner` lanes at once across
//!    `p = 257, 3, 17, 5` for 4x cache-line utilization + 4x CLMUL throughput!
//! 3. **Rayon Multi-Core Parallelism:**
//!    Zero-overhead work-stealing across all 16 Zen 5 cores / 32 threads.

use rayon::prelude::*;

use crate::field::K;

/// Exact generator of the order `42,007,935 = 3*5*17*257*641` subgroup of `leanVM`'s `K*`.
pub const GAMMA_42M: K = K(0x08c8_ee86_3f5b_df91);

/// Direct Horner evaluation `sum_{k=0}^{coeffs.len()-1} coeffs[k] * x^k` (oracle for unit tests).
pub fn horner_eval_k(coeffs: &[K], x: K) -> K {
    let mut acc = K::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

// =============================================================================
// 4-Way Vectorized GF(2^64) (`K4`) using AVX-512 VPCLMULQDQ
// =============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(align(32))]
pub struct K4(pub [u64; 4]);

impl K4 {
    pub const ZERO: Self = Self([0; 4]);

    #[inline(always)]
    pub fn from_slice(s: &[K]) -> Self {
        Self([s[0].0, s[1].0, s[2].0, s[3].0])
    }

    #[inline(always)]
    pub fn write_slice(self, dst: &mut [K]) {
        dst[0] = K(self.0[0]);
        dst[1] = K(self.0[1]);
        dst[2] = K(self.0[2]);
        dst[3] = K(self.0[3]);
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] ^ rhs.0[0],
            self.0[1] ^ rhs.0[1],
            self.0[2] ^ rhs.0[2],
            self.0[3] ^ rhs.0[3],
        ])
    }

    /// Multiply 4 independent `K` elements by 4 distinct `K` elements in 1 AVX-512 `vpclmulqdq`!
    #[inline(always)]
    pub fn mul_k4(self, rhs: Self) -> Self {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        unsafe {
            use core::arch::x86_64::{
                _mm512_clmulepi64_epi128, _mm512_set_epi64, _mm512_shuffle_epi32,
                _mm512_slli_epi64, _mm512_srli_epi64, _mm512_storeu_si512, _mm512_xor_si512,
            };
            let va = _mm512_set_epi64(
                0, self.0[3] as i64, 0, self.0[2] as i64, 0, self.0[1] as i64, 0, self.0[0] as i64,
            );
            let vb = _mm512_set_epi64(
                0, rhs.0[3] as i64, 0, rhs.0[2] as i64, 0, rhs.0[1] as i64, 0, rhs.0[0] as i64,
            );
            let prod = _mm512_clmulepi64_epi128::<0x00>(va, vb);
            let hi = _mm512_shuffle_epi32::<0xEE>(prod);
            let s63 = _mm512_srli_epi64::<63>(hi);
            let s61 = _mm512_srli_epi64::<61>(hi);
            let s60 = _mm512_srli_epi64::<60>(hi);
            let v = _mm512_xor_si512(_mm512_xor_si512(hi, s63), _mm512_xor_si512(s61, s60));
            let v1 = _mm512_slli_epi64::<1>(v);
            let v3 = _mm512_slli_epi64::<3>(v);
            let v4 = _mm512_slli_epi64::<4>(v);
            let red = _mm512_xor_si512(
                _mm512_xor_si512(prod, v),
                _mm512_xor_si512(v1, _mm512_xor_si512(v3, v4)),
            );
            let mut tmp = [0u64; 8];
            _mm512_storeu_si512(tmp.as_mut_ptr() as *mut _, red);
            Self([tmp[0], tmp[2], tmp[4], tmp[6]])
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        )))]
        {
            Self([
                (K(self.0[0]) * K(rhs.0[0])).0,
                (K(self.0[1]) * K(rhs.0[1])).0,
                (K(self.0[2]) * K(rhs.0[2])).0,
                (K(self.0[3]) * K(rhs.0[3])).0,
            ])
        }
    }

    /// Multiply 4 independent `K` elements by a broadcast scalar `c: K` using 1 AVX-512 `vpclmulqdq`!
    #[inline(always)]
    pub fn mul_scalar(self, c: K) -> Self {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        unsafe {
            use core::arch::x86_64::{
                _mm512_clmulepi64_epi128, _mm512_set_epi64, _mm512_set1_epi64, _mm512_slli_epi64,
                _mm512_srli_epi64, _mm512_storeu_si512, _mm512_xor_si512,
            };
            // Pack 4 K elements into the even 64-bit lanes of a 512-bit ZMM register:
            // [a0, 0, a1, 0, a2, 0, a3, 0]
            let va = _mm512_set_epi64(
                0,
                self.0[3] as i64,
                0,
                self.0[2] as i64,
                0,
                self.0[1] as i64,
                0,
                self.0[0] as i64,
            );
            let vb = _mm512_set1_epi64(c.0 as i64);
            // 4 parallel 64x64 -> 128-bit carry-less products!
            // Each 128-bit lane holds (lo_i, hi_i) at (2*i, 2*i+1)
            let prod = _mm512_clmulepi64_epi128::<0x00>(va, vb);
            // Move hi_i into even lanes via 64-bit shift within each 128-bit lane?
            // Actually just extract hi via shuffle or store 8 u64s? Even faster:
            // `_mm512_srli_epi64` operates on every 64-bit lane independently!
            // Align hi_i to even lanes using `_mm512_shuffle_epi32::<0xEE>(prod)` (moves high 64b -> low 64b in every 128b lane!)
            let hi = core::arch::x86_64::_mm512_shuffle_epi32::<0xEE>(prod);
            // spill = (hi >> 63) ^ (hi >> 61) ^ (hi >> 60)
            let s63 = _mm512_srli_epi64::<63>(hi);
            let s61 = _mm512_srli_epi64::<61>(hi);
            let s60 = _mm512_srli_epi64::<60>(hi);
            let v = _mm512_xor_si512(_mm512_xor_si512(hi, s63), _mm512_xor_si512(s61, s60));
            // res = lo ^ v ^ (v << 1) ^ (v << 3) ^ (v << 4)
            let v1 = _mm512_slli_epi64::<1>(v);
            let v3 = _mm512_slli_epi64::<3>(v);
            let v4 = _mm512_slli_epi64::<4>(v);
            let red = _mm512_xor_si512(
                _mm512_xor_si512(prod, v),
                _mm512_xor_si512(v1, _mm512_xor_si512(v3, v4)),
            );
            let mut tmp = [0u64; 8];
            _mm512_storeu_si512(tmp.as_mut_ptr() as *mut _, red);
            Self([tmp[0], tmp[2], tmp[4], tmp[6]])
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        )))]
        {
            Self([
                (K(self.0[0]) * c).0,
                (K(self.0[1]) * c).0,
                (K(self.0[2]) * c).0,
                (K(self.0[3]) * c).0,
            ])
        }
    }
}

// =============================================================================
// 8-Way Vectorized GF(2^64) (`K8`) using AVX-512 VPCLMULQDQ (1.5 insns/mul!)
// =============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(align(64))]
pub struct K8(pub [u64; 8]);

impl K8 {
    pub const ZERO: Self = Self([0; 8]);

    #[inline(always)]
    pub fn from_slice(s: &[K]) -> Self {
        Self([
            s[0].0, s[1].0, s[2].0, s[3].0, s[4].0, s[5].0, s[6].0, s[7].0,
        ])
    }

    #[inline(always)]
    pub fn write_slice(self, dst: &mut [K]) {
        for i in 0..8 {
            dst[i] = K(self.0[i]);
        }
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        unsafe {
            use core::arch::x86_64::*;
            let a = _mm512_loadu_si512(self.0.as_ptr().cast());
            let b = _mm512_loadu_si512(rhs.0.as_ptr().cast());
            let mut out = [0u64; 8];
            _mm512_storeu_si512(out.as_mut_ptr().cast(), _mm512_xor_si512(a, b));
            Self(out)
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
        {
            Self(core::array::from_fn(|i| self.0[i] ^ rhs.0[i]))
        }
    }

    /// Multiply 8 independent `K` elements by broadcast scalar `c: K` using 2 `vpclmulqdq` + ONE shared reduction!
    #[inline(always)]
    pub fn mul_scalar(self, c: K) -> Self {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        unsafe {
            use core::arch::x86_64::*;
            let v = _mm512_loadu_si512(self.0.as_ptr().cast());
            let cb = _mm512_set1_epi64(c.0 as i64);
            let pe = _mm512_clmulepi64_epi128::<0x00>(v, cb);
            let po = _mm512_clmulepi64_epi128::<0x01>(v, cb);
            let lo = _mm512_unpacklo_epi64(pe, po);
            let hi = _mm512_unpackhi_epi64(pe, po);
            let s63 = _mm512_srli_epi64::<63>(hi);
            let s61 = _mm512_srli_epi64::<61>(hi);
            let s60 = _mm512_srli_epi64::<60>(hi);
            let rv = _mm512_ternarylogic_epi64::<0x96>(hi, s63, _mm512_xor_si512(s61, s60));
            let red = _mm512_ternarylogic_epi64::<0x96>(
                lo,
                rv,
                _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_slli_epi64::<1>(rv),
                    _mm512_slli_epi64::<3>(rv),
                    _mm512_slli_epi64::<4>(rv),
                ),
            );
            let mut out = [0u64; 8];
            _mm512_storeu_si512(out.as_mut_ptr().cast(), red);
            Self(out)
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        )))]
        {
            Self(core::array::from_fn(|i| (K(self.0[i]) * c).0))
        }
    }
}

fn mod_inv(a: u64, m: u64) -> u64 {
    let (mut t, mut new_t) = (0i128, 1i128);
    let (mut r, mut new_r) = (m as i128, (a % m) as i128);
    while new_r != 0 {
        let q = r / new_r;
        (t, new_t) = (new_t, t - q * new_t);
        (r, new_r) = (new_r, r - q * new_r);
    }
    assert_eq!(r, 1);
    if t < 0 {
        t += m as i128;
    }
    t as u64
}

// =============================================================================
// Scalar & 4-Way Vectorized Karatsuba Cyclic Convolution
// =============================================================================

fn karatsuba_mul(a: &[K], b: &[K], out: &mut [K]) {
    let n = a.len();
    if n <= 8 {
        for x in &mut out[..2 * n] {
            *x = K::ZERO;
        }
        for i in 0..n {
            let ai = a[i];
            if ai == K::ZERO {
                continue;
            }
            for j in 0..n {
                out[i + j] += ai * b[j];
            }
        }
        return;
    }
    let h = n / 2;
    let (a0, a1) = a.split_at(h);
    let (b0, b1) = b.split_at(h);

    karatsuba_mul(a0, b0, &mut out[..n]);
    karatsuba_mul(a1, b1, &mut out[n..2 * n]);

    let mut sa = [K::ZERO; 128];
    let mut sb = [K::ZERO; 128];
    let mut p1 = [K::ZERO; 256];
    for i in 0..h {
        sa[i] = a0[i] + a1[i];
        sb[i] = b0[i] + b1[i];
    }
    karatsuba_mul(&sa[..h], &sb[..h], &mut p1[..n]);

    for i in 0..n {
        p1[i] += out[i] + out[n + i];
    }
    for i in 0..n {
        out[h + i] += p1[i];
    }
}

/// 4-way vectorized Karatsuba: multiplies 4 independent polynomials `a[i]: K4` by 1 fixed scalar polynomial `b[i]: K`.
#[inline(never)]
fn karatsuba_mul_k4(a: &[K4], b: &[K], out: &mut [K4]) {
    let n = a.len();
    if n <= 8 {
        for x in &mut out[..2 * n] {
            *x = K4::ZERO;
        }
        for i in 0..n {
            let ai = a[i];
            if ai == K4::ZERO {
                continue;
            }
            for j in 0..n {
                out[i + j] = out[i + j].add(ai.mul_scalar(b[j]));
            }
        }
        return;
    }
    let h = n / 2;
    let (a0, a1) = a.split_at(h);
    let (b0, b1) = b.split_at(h);

    karatsuba_mul_k4(a0, b0, &mut out[..n]);
    karatsuba_mul_k4(a1, b1, &mut out[n..2 * n]);

    let mut sa = [K4::ZERO; 128];
    let mut sb = [K::ZERO; 128];
    let mut p1 = [K4::ZERO; 256];
    for i in 0..h {
        sa[i] = a0[i].add(a1[i]);
        sb[i] = b0[i] + b1[i];
    }
    karatsuba_mul_k4(&sa[..h], &sb[..h], &mut p1[..n]);

    for i in 0..n {
        p1[i] = p1[i].add(out[i]).add(out[n + i]);
    }
    for i in 0..n {
        out[h + i] = out[h + i].add(p1[i]);
    }
}

#[inline]
fn cyclic_conv_pow2(a: &[K], b: &[K], out: &mut [K]) {
    let n = a.len();
    let mut prod = [K::ZERO; 512];
    karatsuba_mul(a, b, &mut prod[..2 * n]);
    for i in 0..n {
        out[i] = prod[i] + prod[i + n];
    }
}

#[inline]
fn cyclic_conv_pow2_k4(a: &[K4], b: &[K], out: &mut [K4]) {
    let n = a.len();
    let mut prod = [K4::ZERO; 512];
    karatsuba_mul_k4(a, b, &mut prod[..2 * n]);
    for i in 0..n {
        out[i] = prod[i].add(prod[i + n]);
    }
}

/// Heap-allocated per-thread scratch for 8-way `RaderPlan::dft_k8` + `karatsuba_mul_k8`
/// (reduces Rayon worker stack usage from ~350 KiB -> <256 bytes and eliminates per-call zeroing!).
pub struct RaderScratchK8 {
    pub a_seq: Vec<K8>,     // 256
    pub conv: Vec<K8>,      // 256
    pub a_grid: Vec<K8>,    // 5 * 128
    pub c_hat: Vec<K8>,     // 5 * 128
    pub conv_grid: Vec<K8>, // 5 * 128
    pub row_a: Vec<K8>,     // 128
    pub prod: Vec<K8>,      // 512
    pub k_tmp: Vec<K8>,     // 1024 (enough for recursive Karatsuba up to n=256!)
    pub sb_tmp: Vec<K>,     // 256
}

impl RaderScratchK8 {
    pub fn new() -> Self {
        Self {
            a_seq: vec![K8::ZERO; 256],
            conv: vec![K8::ZERO; 256],
            a_grid: vec![K8::ZERO; 5 * 128],
            c_hat: vec![K8::ZERO; 5 * 128],
            conv_grid: vec![K8::ZERO; 5 * 128],
            row_a: vec![K8::ZERO; 128],
            prod: vec![K8::ZERO; 512],
            k_tmp: vec![K8::ZERO; 1024],
            sb_tmp: vec![K::ZERO; 256],
        }
    }
}

/// Register-resident AVX-512 `8 x 8 -> 16` `K8` schoolbook multiplication (keeps all 8 `a`s and
/// all 16 `out` accumulators in 24 ZMM registers — eliminates 168 L1 load/stores per call!).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
#[inline(always)]
unsafe fn schoolbook_8_k8_avx512(a: &[K8], b: &[K], out: &mut [K8]) {
    use core::arch::x86_64::*;
    unsafe {
        let va: [__m512i; 8] =
            core::array::from_fn(|i| _mm512_loadu_si512(a[i].0.as_ptr().cast()));
        let mut acc = [_mm512_setzero_si512(); 16];
        for j in 0..8 {
            let bj = b[j];
            if bj == K::ZERO {
                continue;
            }
            let cb = _mm512_set1_epi64(bj.0 as i64);
            for i in 0..8 {
                let v = va[i];
                let pe = _mm512_clmulepi64_epi128::<0x00>(v, cb);
                let po = _mm512_clmulepi64_epi128::<0x01>(v, cb);
                let lo = _mm512_unpacklo_epi64(pe, po);
                let hi = _mm512_unpackhi_epi64(pe, po);
                let s63 = _mm512_srli_epi64::<63>(hi);
                let s61 = _mm512_srli_epi64::<61>(hi);
                let s60 = _mm512_srli_epi64::<60>(hi);
                let rv = _mm512_ternarylogic_epi64::<0x96>(hi, s63, _mm512_xor_si512(s61, s60));
                let red = _mm512_ternarylogic_epi64::<0x96>(
                    lo,
                    rv,
                    _mm512_ternarylogic_epi64::<0x96>(
                        _mm512_slli_epi64::<1>(rv),
                        _mm512_slli_epi64::<3>(rv),
                        _mm512_slli_epi64::<4>(rv),
                    ),
                );
                acc[i + j] = _mm512_xor_si512(acc[i + j], red);
            }
        }
        for k in 0..16 {
            _mm512_storeu_si512(out[k].0.as_mut_ptr().cast(), acc[k]);
        }
    }
}

/// 8-way AVX-512 VPCLMULQDQ Karatsuba using caller-owned heap scratch (ZERO big stack arrays!).
#[inline(never)]
fn karatsuba_mul_k8(a: &[K8], b: &[K], out: &mut [K8], k_tmp: &mut [K8], sb_tmp: &mut [K]) {
    let n = a.len();
    if n == 8 {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        unsafe {
            schoolbook_8_k8_avx512(a, b, out);
            return;
        }
    }
    if n <= 8 {
        for x in &mut out[..2 * n] {
            *x = K8::ZERO;
        }
        for i in 0..n {
            let ai = a[i];
            if ai == K8::ZERO {
                continue;
            }
            for j in 0..n {
                out[i + j] = out[i + j].add(ai.mul_scalar(b[j]));
            }
        }
        return;
    }
    let h = n / 2;
    let (a0, a1) = a.split_at(h);
    let (b0, b1) = b.split_at(h);

    karatsuba_mul_k8(a0, b0, &mut out[..n], k_tmp, sb_tmp);
    karatsuba_mul_k8(a1, b1, &mut out[n..2 * n], k_tmp, sb_tmp);

    let (sa, rest) = k_tmp.split_at_mut(h);
    let (p1, child_k) = rest.split_at_mut(n);
    let (sb, child_sb) = sb_tmp.split_at_mut(h);
    for i in 0..h {
        sa[i] = a0[i].add(a1[i]);
        sb[i] = b0[i] + b1[i];
    }
    karatsuba_mul_k8(sa, sb, p1, child_k, child_sb);

    for i in 0..n {
        p1[i] = p1[i].add(out[i]).add(out[n + i]);
    }
    for i in 0..n {
        out[h + i] = out[h + i].add(p1[i]);
    }
}

#[inline]
fn cyclic_conv_pow2_k8(a: &[K8], b: &[K], out: &mut [K8], prod: &mut [K8], k_tmp: &mut [K8], sb_tmp: &mut [K]) {
    let n = a.len();
    karatsuba_mul_k8(a, b, &mut prod[..2 * n], k_tmp, sb_tmp);
    for i in 0..n {
        out[i] = prod[i].add(prod[i + n]);
    }
}

// =============================================================================
// Rader Plans (`p = 257`, `p = 641`) & Small DFTs (`p = 3, 5, 17`)
// =============================================================================

pub struct RaderPlan {
    pub p: usize,
    perm_in: Vec<usize>,
    perm_out: Vec<usize>,
    b_256: Vec<K>,
    b_640_dft5: Vec<[K; 128]>,
    w5_pows: [K; 5],
    inv_w5_pows: [K; 5],
}

impl RaderPlan {
    pub fn new(p: usize, omega: K) -> Self {
        assert!(p == 257 || p == 641);
        assert_eq!(omega.pow(p as u64), K::ONE);
        assert_ne!(omega, K::ONE);

        let g: usize = 3;
        let pm1 = p - 1;
        let mut perm_in = vec![0usize; pm1];
        let mut cur = 1usize;
        for q in 0..pm1 {
            perm_in[q] = cur;
            cur = (cur * g) % p;
        }
        let g_inv = mod_inv(g as u64, p as u64) as usize;
        let mut perm_out = vec![0usize; pm1];
        let mut cur_inv = 1usize;
        for q in 0..pm1 {
            perm_out[q] = cur_inv;
            cur_inv = (cur_inv * g_inv) % p;
        }

        let mut w_pows = vec![K::ONE; p];
        for k in 1..p {
            w_pows[k] = w_pows[k - 1] * omega;
        }

        let w5 = GAMMA_42M.pow(42_007_935 / 5);
        let w5_pows = [K::ONE, w5, w5.pow(2), w5.pow(3), w5.pow(4)];
        let inv_w5_pows = [K::ONE, w5_pows[4], w5_pows[3], w5_pows[2], w5_pows[1]];

        if p == 257 {
            let b_256: Vec<K> = (0..256).map(|q| w_pows[perm_out[q]]).collect();
            Self {
                p,
                perm_in,
                perm_out,
                b_256,
                b_640_dft5: Vec::new(),
                w5_pows,
                inv_w5_pows,
            }
        } else {
            let mut b_grid = [[K::ZERO; 128]; 5];
            for q in 0..640 {
                b_grid[q % 5][q % 128] = w_pows[perm_out[q]];
            }
            let mut b_640_dft5 = vec![[K::ZERO; 128]; 5];
            for c in 0..128 {
                for r_out in 0..5 {
                    let mut acc = K::ZERO;
                    for r_in in 0..5 {
                        acc += b_grid[r_in][c] * w5_pows[(r_out * r_in) % 5];
                    }
                    b_640_dft5[r_out][c] = acc;
                }
            }
            Self {
                p,
                perm_in,
                perm_out,
                b_256: Vec::new(),
                b_640_dft5,
                w5_pows,
                inv_w5_pows,
            }
        }
    }

    #[inline]
    pub fn dft(&self, inp: &[K], out: &mut [K]) {
        let p = self.p;
        let x0 = inp[0];
        let mut sum_nz = K::ZERO;
        for &v in &inp[1..] {
            sum_nz += v;
        }
        out[0] = x0 + sum_nz;

        if p == 257 {
            let mut a_seq = [K::ZERO; 256];
            for q in 0..256 {
                a_seq[q] = inp[self.perm_in[q]];
            }
            let mut conv = [K::ZERO; 256];
            cyclic_conv_pow2(&a_seq, &self.b_256, &mut conv);
            for q in 0..256 {
                out[self.perm_out[q]] = x0 + conv[q];
            }
        } else {
            let mut a_grid = [[K::ZERO; 128]; 5];
            for q in 0..640 {
                a_grid[q % 5][q % 128] = inp[self.perm_in[q]];
            }
            let mut c_hat = [[K::ZERO; 128]; 5];
            let mut row_a = [K::ZERO; 128];
            for r_out in 0..5 {
                let w1 = self.w5_pows[r_out % 5];
                let w2 = self.w5_pows[(2 * r_out) % 5];
                let w3 = self.w5_pows[(3 * r_out) % 5];
                let w4 = self.w5_pows[(4 * r_out) % 5];
                for c in 0..128 {
                    row_a[c] = a_grid[0][c]
                        + a_grid[1][c] * w1
                        + a_grid[2][c] * w2
                        + a_grid[3][c] * w3
                        + a_grid[4][c] * w4;
                }
                cyclic_conv_pow2(&row_a, &self.b_640_dft5[r_out], &mut c_hat[r_out]);
            }
            let mut conv_grid = [[K::ZERO; 128]; 5];
            for r_out in 0..5 {
                let iw1 = self.inv_w5_pows[r_out % 5];
                let iw2 = self.inv_w5_pows[(2 * r_out) % 5];
                let iw3 = self.inv_w5_pows[(3 * r_out) % 5];
                let iw4 = self.inv_w5_pows[(4 * r_out) % 5];
                for c in 0..128 {
                    conv_grid[r_out][c] = c_hat[0][c]
                        + c_hat[1][c] * iw1
                        + c_hat[2][c] * iw2
                        + c_hat[3][c] * iw3
                        + c_hat[4][c] * iw4;
                }
            }
            for q in 0..640 {
                out[self.perm_out[q]] = x0 + conv_grid[q % 5][q % 128];
            }
        }
    }

    /// 4-way VPCLMULQDQ batched Rader DFT (4 independent length-`p` transforms simultaneously!).
    #[inline(never)]
    pub fn dft_k4(&self, inp: &[K4], out: &mut [K4]) {
        let p = self.p;
        let x0 = inp[0];
        let mut sum_nz = K4::ZERO;
        for &v in &inp[1..] {
            sum_nz = sum_nz.add(v);
        }
        out[0] = x0.add(sum_nz);

        if p == 257 {
            let mut a_seq = [K4::ZERO; 256];
            for q in 0..256 {
                a_seq[q] = inp[self.perm_in[q]];
            }
            let mut conv = [K4::ZERO; 256];
            cyclic_conv_pow2_k4(&a_seq, &self.b_256, &mut conv);
            for q in 0..256 {
                out[self.perm_out[q]] = x0.add(conv[q]);
            }
        } else {
            let mut a_grid = [[K4::ZERO; 128]; 5];
            for q in 0..640 {
                a_grid[q % 5][q % 128] = inp[self.perm_in[q]];
            }
            let mut c_hat = [[K4::ZERO; 128]; 5];
            let mut row_a = [K4::ZERO; 128];
            for r_out in 0..5 {
                let w1 = self.w5_pows[r_out % 5];
                let w2 = self.w5_pows[(2 * r_out) % 5];
                let w3 = self.w5_pows[(3 * r_out) % 5];
                let w4 = self.w5_pows[(4 * r_out) % 5];
                for c in 0..128 {
                    row_a[c] = a_grid[0][c]
                        .add(a_grid[1][c].mul_scalar(w1))
                        .add(a_grid[2][c].mul_scalar(w2))
                        .add(a_grid[3][c].mul_scalar(w3))
                        .add(a_grid[4][c].mul_scalar(w4));
                }
                cyclic_conv_pow2_k4(&row_a, &self.b_640_dft5[r_out], &mut c_hat[r_out]);
            }
            let mut conv_grid = [[K4::ZERO; 128]; 5];
            for r_out in 0..5 {
                let iw1 = self.inv_w5_pows[r_out % 5];
                let iw2 = self.inv_w5_pows[(2 * r_out) % 5];
                let iw3 = self.inv_w5_pows[(3 * r_out) % 5];
                let iw4 = self.inv_w5_pows[(4 * r_out) % 5];
                for c in 0..128 {
                    conv_grid[r_out][c] = c_hat[0][c]
                        .add(c_hat[1][c].mul_scalar(iw1))
                        .add(c_hat[2][c].mul_scalar(iw2))
                        .add(c_hat[3][c].mul_scalar(iw3))
                        .add(c_hat[4][c].mul_scalar(iw4));
                }
            }
            for q in 0..640 {
                out[self.perm_out[q]] = x0.add(conv_grid[q % 5][q % 128]);
            }
        }
    }

    /// 8-way AVX-512 VPCLMULQDQ batched Rader DFT (8 independent length-`p` transforms simultaneously!).
    /// Uses caller-owned heap `RaderScratchK8` (ZERO big stack arrays!).
    #[inline(never)]
    pub fn dft_k8(&self, inp: &[K8], out: &mut [K8], sc: &mut RaderScratchK8) {
        let p = self.p;
        let x0 = inp[0];
        let mut sum_nz = K8::ZERO;
        for &v in &inp[1..] {
            sum_nz = sum_nz.add(v);
        }
        out[0] = x0.add(sum_nz);

        if p == 257 {
            for q in 0..256 {
                sc.a_seq[q] = inp[self.perm_in[q]];
            }
            cyclic_conv_pow2_k8(
                &sc.a_seq[..256],
                &self.b_256,
                &mut sc.conv[..256],
                &mut sc.prod,
                &mut sc.k_tmp,
                &mut sc.sb_tmp,
            );
            for q in 0..256 {
                out[self.perm_out[q]] = x0.add(sc.conv[q]);
            }
        } else {
            for q in 0..640 {
                sc.a_grid[(q % 5) * 128 + (q % 128)] = inp[self.perm_in[q]];
            }
            for r_out in 0..5 {
                let w1 = self.w5_pows[r_out % 5];
                let w2 = self.w5_pows[(2 * r_out) % 5];
                let w3 = self.w5_pows[(3 * r_out) % 5];
                let w4 = self.w5_pows[(4 * r_out) % 5];
                for c in 0..128 {
                    sc.row_a[c] = sc.a_grid[c]
                        .add(sc.a_grid[128 + c].mul_scalar(w1))
                        .add(sc.a_grid[256 + c].mul_scalar(w2))
                        .add(sc.a_grid[384 + c].mul_scalar(w3))
                        .add(sc.a_grid[512 + c].mul_scalar(w4));
                }
                cyclic_conv_pow2_k8(
                    &sc.row_a[..128],
                    &self.b_640_dft5[r_out],
                    &mut sc.c_hat[r_out * 128..(r_out + 1) * 128],
                    &mut sc.prod,
                    &mut sc.k_tmp,
                    &mut sc.sb_tmp,
                );
            }
            for r_out in 0..5 {
                let iw1 = self.inv_w5_pows[r_out % 5];
                let iw2 = self.inv_w5_pows[(2 * r_out) % 5];
                let iw3 = self.inv_w5_pows[(3 * r_out) % 5];
                let iw4 = self.inv_w5_pows[(4 * r_out) % 5];
                let dst = &mut sc.conv_grid[r_out * 128..(r_out + 1) * 128];
                for c in 0..128 {
                    dst[c] = sc.c_hat[c]
                        .add(sc.c_hat[128 + c].mul_scalar(iw1))
                        .add(sc.c_hat[256 + c].mul_scalar(iw2))
                        .add(sc.c_hat[384 + c].mul_scalar(iw3))
                        .add(sc.c_hat[512 + c].mul_scalar(iw4));
                }
            }
            for q in 0..640 {
                out[self.perm_out[q]] = x0.add(sc.conv_grid[(q % 5) * 128 + (q % 128)]);
            }
        }
    }
}

pub struct SmallDft {
    pub p: usize,
    table: Vec<K>,
}

impl SmallDft {
    pub fn new(p: usize, omega: K) -> Self {
        assert_eq!(omega.pow(p as u64), K::ONE);
        assert_ne!(omega, K::ONE);
        let mut w_pows = vec![K::ONE; p];
        for i in 1..p {
            w_pows[i] = w_pows[i - 1] * omega;
        }
        let mut table = vec![K::ZERO; p * p];
        for j in 0..p {
            for k in 0..p {
                table[j * p + k] = w_pows[(j * k) % p];
            }
        }
        Self { p, table }
    }

    #[inline]
    pub fn dft(&self, inp: &[K], out: &mut [K]) {
        let p = self.p;
        for j in 0..p {
            let row = &self.table[j * p..(j + 1) * p];
            let mut acc = inp[0];
            for k in 1..p {
                acc += inp[k] * row[k];
            }
            out[j] = acc;
        }
    }

    #[inline]
    pub fn dft_k4(&self, inp: &[K4], out: &mut [K4]) {
        let p = self.p;
        for j in 0..p {
            let row = &self.table[j * p..(j + 1) * p];
            let mut acc = inp[0];
            for k in 1..p {
                acc = acc.add(inp[k].mul_scalar(row[k]));
            }
            out[j] = acc;
        }
    }

    #[inline]
    pub fn dft_k8(&self, inp: &[K8], out: &mut [K8]) {
        let p = self.p;
        for j in 0..p {
            let row = &self.table[j * p..(j + 1) * p];
            let mut acc = inp[0];
            for k in 1..p {
                acc = acc.add(inp[k].mul_scalar(row[k]));
            }
            out[j] = acc;
        }
    }
}

pub enum DimKernel {
    Small(SmallDft),
    Rader(RaderPlan),
}

impl DimKernel {
    #[inline]
    pub fn dft(&self, inp: &[K], out: &mut [K]) {
        match self {
            Self::Small(s) => s.dft(inp, out),
            Self::Rader(r) => r.dft(inp, out),
        }
    }

    #[inline]
    pub fn dft_k4(&self, inp: &[K4], out: &mut [K4]) {
        match self {
            Self::Small(s) => s.dft_k4(inp, out),
            Self::Rader(r) => r.dft_k4(inp, out),
        }
    }

    #[inline]
    pub fn dft_k8(&self, inp: &[K8], out: &mut [K8], sc: &mut RaderScratchK8) {
        match self {
            Self::Small(s) => s.dft_k8(inp, out),
            Self::Rader(r) => r.dft_k8(inp, out, sc),
        }
    }
}

/// Cache-Tiled + VPCLMULQDQ + Rayon Good-Thomas Prime-Factor FFT (PFA) over `K = GF(2^64)`.
pub struct BinaryFrsPfa {
    pub n: usize,
    pub gamma: K,
    pub factors: Vec<usize>,
    strides: Vec<usize>,
    crt_e: Vec<usize>,
    kernels: Vec<DimKernel>,
}

impl BinaryFrsPfa {
    /// Recommended factor order for full 42M domain: `&[5, 17, 3, 257, 641]` (stride-1 `641`!).
    pub fn new(factors: &[usize]) -> Self {
        let n: usize = factors.iter().product();
        assert_eq!(42_007_935 % n, 0, "N must divide 3*5*17*257*641");
        let gamma = GAMMA_42M.pow((42_007_935 / n) as u64);
        assert_eq!(gamma.pow(n as u64), K::ONE);

        let r = factors.len();
        let mut strides = vec![1usize; r];
        for i in (0..r - 1).rev() {
            strides[i] = strides[i + 1] * factors[i + 1];
        }

        let mut crt_e = Vec::with_capacity(r);
        let mut kernels = Vec::with_capacity(r);
        for &p in factors {
            let m_i = (n / p) as u64;
            let inv = mod_inv(m_i, p as u64);
            let e_i = ((m_i * inv) % (n as u64)) as usize;
            crt_e.push(e_i);

            let omega_i = gamma.pow(e_i as u64);
            let kernel = if p <= 17 {
                DimKernel::Small(SmallDft::new(p, omega_i))
            } else {
                DimKernel::Rader(RaderPlan::new(p, omega_i))
            };
            kernels.push(kernel);
        }

        Self {
            n,
            gamma,
            factors: factors.to_vec(),
            strides,
            crt_e,
            kernels,
        }
    }

    #[inline]
    pub fn crt_index(&self, idx: usize) -> usize {
        let mut pos = 0usize;
        for (&p, &st) in self.factors.iter().zip(&self.strides) {
            pos += (idx % p) * st;
        }
        pos
    }

    /// Encode polynomial `coeffs` into a pre-allocated CRT-grid `buf` (`buf.len() == self.n`)
    /// using parallel zeroing, parallel CRT scatter, 8-way AVX-512 `VPCLMULQDQ` (`K8`), and zero per-chunk allocs!
    pub fn encode_crt_grid_into(&self, coeffs: &[K], buf: &mut [K]) {
        assert!(coeffs.len() <= self.n);
        assert_eq!(buf.len(), self.n);

        // 0. Parallel zeroing (touches MADV_HUGEPAGE buffer across all cores!)
        buf.par_chunks_mut(65536).for_each(|c| c.fill(K::ZERO));

        // 1. Parallel input CRT scatter (bijective `idx -> crt_index(idx)`: zero collisions across chunks!)
        let r = self.factors.len();
        let scatter_chunk = (coeffs.len() / (rayon::current_num_threads() * 2)).clamp(4096, 262_144);
        let buf_addr = buf.as_mut_ptr() as usize;
        coeffs.par_chunks(scatter_chunk).enumerate().for_each(|(cid, ch)| {
            let ptr = buf_addr as *mut K;
            let start = cid * scatter_chunk;
            let mut rem = [0usize; 8];
            let mut pos = 0usize;
            for i in 0..r {
                rem[i] = start % self.factors[i];
                pos += rem[i] * self.strides[i];
            }
            for &c in ch {
                if c != K::ZERO {
                    // SAFETY: `crt_index` is a bijection on `0..self.n`, so distinct indices write distinct slots!
                    unsafe {
                        *ptr.add(pos) = c;
                    }
                }
                for i in 0..r {
                    rem[i] += 1;
                    pos += self.strides[i];
                    if rem[i] == self.factors[i] {
                        rem[i] = 0;
                        pos -= self.factors[i] * self.strides[i];
                    }
                }
            }
        });

        // 2. Transform axes from innermost (`r-1`, stride=1!) to outermost (`0`) using 8-way `K8` (`1.5 insns/mul`)!
        for dim in (0..r).rev() {
            let p = self.factors[dim];
            let stride = self.strides[dim];
            let block_size = p * stride;
            let outer = self.n / block_size;
            let kernel = &self.kernels[dim];

            if stride == 1 {
                // Contiguous stride-1 slices: batch 8 adjacent slices per `dft_k8` with per-thread scratch reuse!
                buf.par_chunks_mut(block_size * 8).for_each_init(
                    || (vec![K8::ZERO; p], vec![K8::ZERO; p], vec![K::ZERO; p], vec![K::ZERO; p], RaderScratchK8::new()),
                    |(inp8, out8, tmp_in, tmp_out, rsc), chunk| {
                        let count = chunk.len() / block_size;
                        if count == 8 {
                            let mut any_nz = false;
                            for k in 0..p {
                                let v = K8([
                                    chunk[k].0,
                                    chunk[block_size + k].0,
                                    chunk[2 * block_size + k].0,
                                    chunk[3 * block_size + k].0,
                                    chunk[4 * block_size + k].0,
                                    chunk[5 * block_size + k].0,
                                    chunk[6 * block_size + k].0,
                                    chunk[7 * block_size + k].0,
                                ]);
                                any_nz |= v != K8::ZERO;
                                inp8[k] = v;
                            }
                            if any_nz {
                                kernel.dft_k8(inp8, out8, rsc);
                                for j in 0..p {
                                    let o = out8[j].0;
                                    chunk[j] = K(o[0]);
                                    chunk[block_size + j] = K(o[1]);
                                    chunk[2 * block_size + j] = K(o[2]);
                                    chunk[3 * block_size + j] = K(o[3]);
                                    chunk[4 * block_size + j] = K(o[4]);
                                    chunk[5 * block_size + j] = K(o[5]);
                                    chunk[6 * block_size + j] = K(o[6]);
                                    chunk[7 * block_size + j] = K(o[7]);
                                }
                            }
                        } else {
                            for blk in chunk.chunks_mut(block_size) {
                                if blk.iter().any(|&x| x != K::ZERO) {
                                    tmp_in.copy_from_slice(blk);
                                    kernel.dft(tmp_in, tmp_out);
                                    blk.copy_from_slice(tmp_out);
                                }
                            }
                        }
                    },
                );
            } else if outer >= 16 {
                // Parallelize across `outer` blocks; inside each block tile 8 contiguous `inner` lanes via `dft_k8`!
                buf.par_chunks_mut(block_size).for_each_init(
                    || (vec![K8::ZERO; p], vec![K8::ZERO; p], vec![K::ZERO; p], vec![K::ZERO; p], RaderScratchK8::new()),
                    |(inp8, out8, tmp_in, tmp_out, rsc), blk| {
                        let mut inner = 0usize;
                        while inner + 8 <= stride {
                            let mut any_nz = false;
                            for k in 0..p {
                                let v = K8::from_slice(&blk[k * stride + inner..k * stride + inner + 8]);
                                any_nz |= v != K8::ZERO;
                                inp8[k] = v;
                            }
                            if any_nz {
                                kernel.dft_k8(inp8, out8, rsc);
                                for j in 0..p {
                                    out8[j].write_slice(&mut blk[j * stride + inner..j * stride + inner + 8]);
                                }
                            }
                            inner += 8;
                        }
                        if inner < stride {
                            for i in inner..stride {
                                let mut any_nz = false;
                                for k in 0..p {
                                    let v = blk[k * stride + i];
                                    tmp_in[k] = v;
                                    any_nz |= v != K::ZERO;
                                }
                                if any_nz {
                                    kernel.dft(tmp_in, tmp_out);
                                    for j in 0..p {
                                        blk[j * stride + i] = tmp_out[j];
                                    }
                                }
                            }
                        }
                    },
                );
            } else {
                // Small `outer` (e.g. dim = 0, outer = 1, stride = 8.4M!): parallelize across 8-wide tiles of `stride`!
                let tile_cols = 256usize;
                let num_tiles = stride.div_ceil(tile_cols);
                for blk in buf.chunks_mut(block_size) {
                    let ptr_addr = blk.as_mut_ptr() as usize;
                    (0..num_tiles).into_par_iter().for_each_init(
                        || (vec![K8::ZERO; p], vec![K8::ZERO; p], vec![K::ZERO; p], vec![K::ZERO; p], RaderScratchK8::new()),
                        |(inp8, out8, tmp_in, tmp_out, rsc), tile_id| {
                            let start = tile_id * tile_cols;
                            let end = (start + tile_cols).min(stride);
                            let ptr = ptr_addr as *mut K;
                            let mut inner = start;
                            while inner + 8 <= end {
                                let mut any_nz = false;
                                for k in 0..p {
                                    let base = k * stride + inner;
                                    let v = unsafe {
                                        K8([
                                            (*ptr.add(base)).0,
                                            (*ptr.add(base + 1)).0,
                                            (*ptr.add(base + 2)).0,
                                            (*ptr.add(base + 3)).0,
                                            (*ptr.add(base + 4)).0,
                                            (*ptr.add(base + 5)).0,
                                            (*ptr.add(base + 6)).0,
                                            (*ptr.add(base + 7)).0,
                                        ])
                                    };
                                    any_nz |= v != K8::ZERO;
                                    inp8[k] = v;
                                }
                                if any_nz {
                                    kernel.dft_k8(inp8, out8, rsc);
                                    for j in 0..p {
                                        let base = j * stride + inner;
                                        let o = out8[j].0;
                                        unsafe {
                                            for t in 0..8 {
                                                *ptr.add(base + t) = K(o[t]);
                                            }
                                        }
                                    }
                                }
                                inner += 8;
                            }
                            if inner < end {
                                for i in inner..end {
                                    for k in 0..p {
                                        tmp_in[k] = unsafe { *ptr.add(k * stride + i) };
                                    }
                                    kernel.dft(tmp_in, tmp_out);
                                    for j in 0..p {
                                        unsafe {
                                            *ptr.add(j * stride + i) = tmp_out[j];
                                        }
                                    }
                                }
                            }
                        },
                    );
                }
            }
        }
    }

    /// Interleaved 2-lane CRT-grid encoder (`buf: &mut [[K; 2]]`, len `self.n`)!
    /// Packs 4 `[K; 2]` pairs (`8 K` elements) directly into ONE `K8` register so all 5 Good-Thomas
    /// PFA axes run ONCE across both lanes, AND halves random DRAM cache-line misses during scatter+hash!
    pub fn encode_crt_grid_2lanes_into(&self, c0: &[K], c1: &[K], buf: &mut [[K; 2]]) {
        assert_eq!(c0.len(), c1.len());
        assert!(c0.len() <= self.n);
        assert_eq!(buf.len(), self.n);

        let prof = self.n >= 2_000_000 && std::env::var_os("KWARP_PROF").is_some();
        let t0 = std::time::Instant::now();
        // 0. Parallel zeroing
        buf.par_chunks_mut(65536).for_each(|c| c.fill([K::ZERO; 2]));
        let t_zero = t0.elapsed().as_secs_f64() * 1e3;

        // 1. Parallel 2-lane CRT input scatter (1 DRAM cache-line write for BOTH lanes!)
        let t1 = std::time::Instant::now();
        let r = self.factors.len();
        let scatter_chunk = (c0.len() / (rayon::current_num_threads() * 2)).clamp(4096, 262_144);
        let buf_addr = buf.as_mut_ptr() as usize;
        c0.par_chunks(scatter_chunk)
            .zip(c1.par_chunks(scatter_chunk))
            .enumerate()
            .for_each(|(cid, (ch0, ch1))| {
                let ptr = buf_addr as *mut [K; 2];
                let start = cid * scatter_chunk;
                let mut rem = [0usize; 8];
                let mut pos = 0usize;
                for i in 0..r {
                    rem[i] = start % self.factors[i];
                    pos += rem[i] * self.strides[i];
                }
                for (&v0, &v1) in ch0.iter().zip(ch1) {
                    if v0 != K::ZERO || v1 != K::ZERO {
                        // SAFETY: `crt_index` is a bijection on `0..self.n`.
                        unsafe {
                            *ptr.add(pos) = [v0, v1];
                        }
                    }
                    for i in 0..r {
                        rem[i] += 1;
                        pos += self.strides[i];
                        if rem[i] == self.factors[i] {
                            rem[i] = 0;
                            pos -= self.factors[i] * self.strides[i];
                        }
                    }
                }
            });

        let t_scatter = t1.elapsed().as_secs_f64() * 1e3;

        // Fast-path for full Factor-641 42M layout `[5, 17, 3, 257, 641]`:
        //   Stage A: Fused L2/L3 `(257 x 641)` per `2.63 MiB` block (`255` parallel blocks!) —
        //            eliminates `672 MiB` DRAM round-trip between `p=641` and `p=257`!
        //   Stage B: Fused L1d `(5 x 17 x 3 = 255)` 3D DFT inside a `16.3 KiB` `[K8; 255]` tile —
        //            replaces THREE `672 MiB` DRAM sweeps (`153 ms`) with ONE (`~48 ms`)!
        if self.factors.as_slice() == [5, 17, 3, 257, 641] {
            let td_a = std::time::Instant::now();
            let k641 = &self.kernels[4];
            let k257 = &self.kernels[3];
            const BLK257X641: usize = 257 * 641;
            buf.par_chunks_mut(BLK257X641).for_each_init(
                || {
                    (
                        vec![K8::ZERO; 641],
                        vec![K8::ZERO; 641],
                        vec![K::ZERO; 641],
                        vec![K::ZERO; 641],
                        RaderScratchK8::new(),
                    )
                },
                |(inp8, out8, tmp_in, tmp_out, rsc), blk| {
                    // 1. All 257 length-641 rows (`64` batches of 4 rows in `K8` + 1 tail row!)
                    for r4 in 0..64 {
                        let base0 = (r4 * 4) * 641;
                        let base1 = base0 + 641;
                        let base2 = base1 + 641;
                        let base3 = base2 + 641;
                        let mut any_nz = false;
                        for k in 0..641 {
                            let a0 = blk[base0 + k];
                            let a1 = blk[base1 + k];
                            let a2 = blk[base2 + k];
                            let a3 = blk[base3 + k];
                            let v = K8([
                                a0[0].0, a0[1].0, a1[0].0, a1[1].0, a2[0].0, a2[1].0, a3[0].0,
                                a3[1].0,
                            ]);
                            any_nz |= v != K8::ZERO;
                            inp8[k] = v;
                        }
                        if any_nz {
                            k641.dft_k8(&inp8[..641], &mut out8[..641], rsc);
                            for j in 0..641 {
                                let o = out8[j].0;
                                blk[base0 + j] = [K(o[0]), K(o[1])];
                                blk[base1 + j] = [K(o[2]), K(o[3])];
                                blk[base2 + j] = [K(o[4]), K(o[5])];
                                blk[base3 + j] = [K(o[6]), K(o[7])];
                            }
                        }
                    }
                    // Tail row 256
                    let base_tail = 256 * 641;
                    for lane in 0..2 {
                        let mut any_nz = false;
                        for k in 0..641 {
                            tmp_in[k] = blk[base_tail + k][lane];
                            any_nz |= tmp_in[k] != K::ZERO;
                        }
                        if any_nz {
                            k641.dft(&tmp_in[..641], &mut tmp_out[..641]);
                            for j in 0..641 {
                                blk[base_tail + j][lane] = tmp_out[j];
                            }
                        }
                    }

                    // 2. Immediately transform all 641 length-257 columns while `blk` (`2.63 MiB`) is HOT in L2/L3!
                    let mut inner = 0usize;
                    while inner + 4 <= 641 {
                        for k in 0..257 {
                            let s = &blk[k * 641 + inner..k * 641 + inner + 4];
                            inp8[k] = K8([
                                s[0][0].0, s[0][1].0, s[1][0].0, s[1][1].0, s[2][0].0, s[2][1].0,
                                s[3][0].0, s[3][1].0,
                            ]);
                        }
                        k257.dft_k8(&inp8[..257], &mut out8[..257], rsc);
                        for j in 0..257 {
                            let o = out8[j].0;
                            let d = &mut blk[j * 641 + inner..j * 641 + inner + 4];
                            d[0] = [K(o[0]), K(o[1])];
                            d[1] = [K(o[2]), K(o[3])];
                            d[2] = [K(o[4]), K(o[5])];
                            d[3] = [K(o[6]), K(o[7])];
                        }
                        inner += 4;
                    }
                    // Tail column 640
                    for lane in 0..2 {
                        for k in 0..257 {
                            tmp_in[k] = blk[k * 641 + 640][lane];
                        }
                        k257.dft(&tmp_in[..257], &mut tmp_out[..257]);
                        for j in 0..257 {
                            blk[j * 641 + 640][lane] = tmp_out[j];
                        }
                    }
                },
            );
            let t_a = td_a.elapsed().as_secs_f64() * 1e3;

            // Stage B: Fused L1d `(5 x 17 x 3 = 255)` 3D DFT across all `164,737` inner coords in ONE DRAM pass!
            let td_b = std::time::Instant::now();
            let k3 = &self.kernels[2];
            let k17 = &self.kernels[1];
            let k5 = &self.kernels[0];
            let ptr_addr = buf.as_mut_ptr() as usize;
            let n_groups4 = BLK257X641 / 4; // 41,184 groups of 4 `[K; 2]` (= 1 `K8`) + 1 tail!
            let tile_groups = 64usize;
            let num_tiles = n_groups4.div_ceil(tile_groups);
            (0..num_tiles).into_par_iter().for_each_init(
                || {
                    (
                        vec![K8::ZERO; 255],
                        [K8::ZERO; 17],
                        [K8::ZERO; 17],
                        RaderScratchK8::new(),
                    )
                },
                |(cube, tmp_in8, tmp_out8, rsc), tile_id| {
                    let ptr = ptr_addr as *mut [K; 2];
                    let g_start = tile_id * tile_groups;
                    let g_end = (g_start + tile_groups).min(n_groups4);
                    for g in g_start..g_end {
                        let u = g * 4;
                        // Gather `[K8; 255]` (`16.3 KiB` — 100% L1d resident!)
                        for i in 0..255 {
                            let base = i * BLK257X641 + u;
                            cube[i] = unsafe {
                                let s0 = *ptr.add(base);
                                let s1 = *ptr.add(base + 1);
                                let s2 = *ptr.add(base + 2);
                                let s3 = *ptr.add(base + 3);
                                K8([
                                    s0[0].0, s0[1].0, s1[0].0, s1[1].0, s2[0].0, s2[1].0,
                                    s3[0].0, s3[1].0,
                                ])
                            };
                        }
                        // Dim 2 (`p = 3`, stride 1 in `cube`: 85 contiguous triples!)
                        for blk in 0..85 {
                            let off = blk * 3;
                            k3.dft_k8(&cube[off..off + 3], &mut tmp_out8[..3], rsc);
                            cube[off] = tmp_out8[0];
                            cube[off + 1] = tmp_out8[1];
                            cube[off + 2] = tmp_out8[2];
                        }
                        // Dim 1 (`p = 17`, stride 3 in `cube`: 5 blocks * 3 inner = 15 DFT-17s!)
                        for b5 in 0..5 {
                            let base5 = b5 * 51;
                            for r3 in 0..3 {
                                for k in 0..17 {
                                    tmp_in8[k] = cube[base5 + k * 3 + r3];
                                }
                                k17.dft_k8(&tmp_in8[..17], &mut tmp_out8[..17], rsc);
                                for j in 0..17 {
                                    cube[base5 + j * 3 + r3] = tmp_out8[j];
                                }
                            }
                        }
                        // Dim 0 (`p = 5`, stride 51 in `cube`: 51 DFT-5s!)
                        for r51 in 0..51 {
                            for k in 0..5 {
                                tmp_in8[k] = cube[k * 51 + r51];
                            }
                            k5.dft_k8(&tmp_in8[..5], &mut tmp_out8[..5], rsc);
                            for j in 0..5 {
                                cube[j * 51 + r51] = tmp_out8[j];
                            }
                        }
                        // Scatter `[K8; 255]` back to `buf` ONCE!
                        for i in 0..255 {
                            let base = i * BLK257X641 + u;
                            let o = cube[i].0;
                            unsafe {
                                *ptr.add(base) = [K(o[0]), K(o[1])];
                                *ptr.add(base + 1) = [K(o[2]), K(o[3])];
                                *ptr.add(base + 2) = [K(o[4]), K(o[5])];
                                *ptr.add(base + 3) = [K(o[6]), K(o[7])];
                            }
                        }
                    }
                },
            );
            // Tail `u = 164,736` (1 single `[K; 2]` fiber of length 255!)
            {
                let u = BLK257X641 - 1;
                let mut cube = [[K::ZERO; 2]; 255];
                for i in 0..255 {
                    cube[i] = buf[i * BLK257X641 + u];
                }
                let mut ti = [K::ZERO; 17];
                let mut to = [K::ZERO; 17];
                for lane in 0..2 {
                    for blk in 0..85 {
                        let off = blk * 3;
                        for k in 0..3 {
                            ti[k] = cube[off + k][lane];
                        }
                        k3.dft(&ti[..3], &mut to[..3]);
                        for j in 0..3 {
                            cube[off + j][lane] = to[j];
                        }
                    }
                    for b5 in 0..5 {
                        let base5 = b5 * 51;
                        for r3 in 0..3 {
                            for k in 0..17 {
                                ti[k] = cube[base5 + k * 3 + r3][lane];
                            }
                            k17.dft(&ti[..17], &mut to[..17]);
                            for j in 0..17 {
                                cube[base5 + j * 3 + r3][lane] = to[j];
                            }
                        }
                    }
                    for r51 in 0..51 {
                        for k in 0..5 {
                            ti[k] = cube[k * 51 + r51][lane];
                        }
                        k5.dft(&ti[..5], &mut to[..5]);
                        for j in 0..5 {
                            cube[j * 51 + r51][lane] = to[j];
                        }
                    }
                }
                for i in 0..255 {
                    buf[i * BLK257X641 + u] = cube[i];
                }
            }
            if prof {
                eprintln!(
                    "      [pfa2-fused] zero={:.1}ms scatter={:.1}ms blk_641x257={:.1}ms l1d_255={:.1}ms",
                    t_zero,
                    t_scatter,
                    t_a,
                    td_b.elapsed().as_secs_f64() * 1e3
                );
            }
            return;
        }

        let mut dim_ms = [0.0f64; 8];
        // 2. Transform all 5 axes using `K8` on 4 `[K; 2]` pairs (`= 8 K`) simultaneously!
        for dim in (0..r).rev() {
            let td = std::time::Instant::now();
            let p = self.factors[dim];
            let stride = self.strides[dim];
            let block_size = p * stride;
            let outer = self.n / block_size;
            let kernel = &self.kernels[dim];

            if stride == 1 {
                // Batch 4 consecutive blocks of `[K; 2]` (= 8 independent length-`p` transforms!) into ONE `K8`!
                buf.par_chunks_mut(block_size * 4).for_each_init(
                    || {
                        (
                            vec![K8::ZERO; p],
                            vec![K8::ZERO; p],
                            vec![K::ZERO; p],
                            vec![K::ZERO; p],
                            RaderScratchK8::new(),
                        )
                    },
                    |(inp8, out8, tmp_in, tmp_out, rsc), chunk| {
                        let count = chunk.len() / block_size;
                        if count == 4 {
                            let mut any_nz = false;
                            for k in 0..p {
                                let a0 = chunk[k];
                                let a1 = chunk[block_size + k];
                                let a2 = chunk[2 * block_size + k];
                                let a3 = chunk[3 * block_size + k];
                                let v = K8([
                                    a0[0].0, a0[1].0, a1[0].0, a1[1].0, a2[0].0, a2[1].0, a3[0].0,
                                    a3[1].0,
                                ]);
                                any_nz |= v != K8::ZERO;
                                inp8[k] = v;
                            }
                            if any_nz {
                                kernel.dft_k8(inp8, out8, rsc);
                                for j in 0..p {
                                    let o = out8[j].0;
                                    chunk[j] = [K(o[0]), K(o[1])];
                                    chunk[block_size + j] = [K(o[2]), K(o[3])];
                                    chunk[2 * block_size + j] = [K(o[4]), K(o[5])];
                                    chunk[3 * block_size + j] = [K(o[6]), K(o[7])];
                                }
                            }
                        } else {
                            for blk in chunk.chunks_mut(block_size) {
                                for lane in 0..2 {
                                    let mut any_nz = false;
                                    for k in 0..p {
                                        tmp_in[k] = blk[k][lane];
                                        any_nz |= tmp_in[k] != K::ZERO;
                                    }
                                    if any_nz {
                                        kernel.dft(tmp_in, tmp_out);
                                        for j in 0..p {
                                            blk[j][lane] = tmp_out[j];
                                        }
                                    }
                                }
                            }
                        }
                    },
                );
            } else if outer >= 16 {
                buf.par_chunks_mut(block_size).for_each_init(
                    || {
                        (
                            vec![K8::ZERO; p],
                            vec![K8::ZERO; p],
                            vec![K::ZERO; p],
                            vec![K::ZERO; p],
                            RaderScratchK8::new(),
                        )
                    },
                    |(inp8, out8, tmp_in, tmp_out, rsc), blk| {
                        let mut inner = 0usize;
                        while inner + 4 <= stride {
                            let mut any_nz = false;
                            for k in 0..p {
                                let s = &blk[k * stride + inner..k * stride + inner + 4];
                                let v = K8([
                                    s[0][0].0, s[0][1].0, s[1][0].0, s[1][1].0, s[2][0].0,
                                    s[2][1].0, s[3][0].0, s[3][1].0,
                                ]);
                                any_nz |= v != K8::ZERO;
                                inp8[k] = v;
                            }
                            if any_nz {
                                kernel.dft_k8(inp8, out8, rsc);
                                for j in 0..p {
                                    let o = out8[j].0;
                                    let d = &mut blk[j * stride + inner..j * stride + inner + 4];
                                    d[0] = [K(o[0]), K(o[1])];
                                    d[1] = [K(o[2]), K(o[3])];
                                    d[2] = [K(o[4]), K(o[5])];
                                    d[3] = [K(o[6]), K(o[7])];
                                }
                            }
                            inner += 4;
                        }
                        if inner < stride {
                            for i in inner..stride {
                                for lane in 0..2 {
                                    let mut any_nz = false;
                                    for k in 0..p {
                                        tmp_in[k] = blk[k * stride + i][lane];
                                        any_nz |= tmp_in[k] != K::ZERO;
                                    }
                                    if any_nz {
                                        kernel.dft(tmp_in, tmp_out);
                                        for j in 0..p {
                                            blk[j * stride + i][lane] = tmp_out[j];
                                        }
                                    }
                                }
                            }
                        }
                    },
                );
            } else {
                let tile_cols = 256usize;
                let num_tiles = stride.div_ceil(tile_cols);
                for blk in buf.chunks_mut(block_size) {
                    let ptr_addr = blk.as_mut_ptr() as usize;
                    (0..num_tiles).into_par_iter().for_each_init(
                        || {
                            (
                                vec![K8::ZERO; p],
                                vec![K8::ZERO; p],
                                vec![K::ZERO; p],
                                vec![K::ZERO; p],
                                RaderScratchK8::new(),
                            )
                        },
                        |(inp8, out8, tmp_in, tmp_out, rsc), tile_id| {
                            let start = tile_id * tile_cols;
                            let end = (start + tile_cols).min(stride);
                            let ptr = ptr_addr as *mut [K; 2];
                            let mut inner = start;
                            while inner + 4 <= end {
                                let mut any_nz = false;
                                for k in 0..p {
                                    let base = k * stride + inner;
                                    let v = unsafe {
                                        let s0 = *ptr.add(base);
                                        let s1 = *ptr.add(base + 1);
                                        let s2 = *ptr.add(base + 2);
                                        let s3 = *ptr.add(base + 3);
                                        K8([
                                            s0[0].0, s0[1].0, s1[0].0, s1[1].0, s2[0].0, s2[1].0,
                                            s3[0].0, s3[1].0,
                                        ])
                                    };
                                    any_nz |= v != K8::ZERO;
                                    inp8[k] = v;
                                }
                                if any_nz {
                                    kernel.dft_k8(inp8, out8, rsc);
                                    for j in 0..p {
                                        let base = j * stride + inner;
                                        let o = out8[j].0;
                                        unsafe {
                                            *ptr.add(base) = [K(o[0]), K(o[1])];
                                            *ptr.add(base + 1) = [K(o[2]), K(o[3])];
                                            *ptr.add(base + 2) = [K(o[4]), K(o[5])];
                                            *ptr.add(base + 3) = [K(o[6]), K(o[7])];
                                        }
                                    }
                                }
                                inner += 4;
                            }
                            if inner < end {
                                for i in inner..end {
                                    for lane in 0..2 {
                                        for k in 0..p {
                                            tmp_in[k] = unsafe { (*ptr.add(k * stride + i))[lane] };
                                        }
                                        kernel.dft(tmp_in, tmp_out);
                                        for j in 0..p {
                                            unsafe {
                                                (*ptr.add(j * stride + i))[lane] = tmp_out[j];
                                            }
                                        }
                                    }
                                }
                            }
                        },
                    );
                }
            }
            dim_ms[dim] = td.elapsed().as_secs_f64() * 1e3;
        }
        if prof {
            eprintln!(
                "      [pfa2] zero={:.1}ms scatter={:.1}ms dims={:?}({:.1?})",
                t_zero,
                t_scatter,
                self.factors,
                &dim_ms[..r]
            );
        }
    }

    /// Encode polynomial `coeffs` into CRT-grid codeword using Rayon + 8-way `VPCLMULQDQ` tiling.
    /// Executes axes from innermost (`stride = 1`, L1-resident!) to outermost so large transforms
    /// (`641`, `257`) have maximum cache locality!
    pub fn encode_crt_grid(&self, coeffs: &[K]) -> Vec<K> {
        let mut buf: Vec<K> = unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(self.n) };
        self.encode_crt_grid_into(coeffs, &mut buf);
        buf
    }

    #[inline]
    pub fn eval_at_power(&self, grid: &[K], j: usize) -> K {
        grid[self.crt_index(j % self.n)]
    }

    pub fn unscramble_canonical(&self, grid: &[K]) -> Vec<K> {
        let mut out = vec![K::ZERO; self.n];
        let r = self.factors.len();
        let mut rem = vec![0usize; r];
        let mut pos = 0usize;
        for dst in &mut out {
            *dst = grid[pos];
            for i in 0..r {
                rem[i] += 1;
                pos += self.strides[i];
                if rem[i] == self.factors[i] {
                    rem[i] = 0;
                    pos -= self.factors[i] * self.strides[i];
                }
            }
        }
        out
    }

    pub fn crt_idempotents(&self) -> &[usize] {
        &self.crt_e
    }
}

/// Exact Factor-641 Binary Folded Reed-Solomon (`FRS`) L0 specification for a given witness size `2^mu`.
///
/// Uses Chen-Zhang STOC 2025 (`arXiv:2408.15925`, Theorem 1.2) capacity list-decoding radius
/// `eta = (s / (s + 1)) * (1 - rho)` in characteristic 2 over exact multiplicative subgroups of
/// `leanVM`'s `K* = GF(2^64)*` dividing `42,007,935 = 3 * 5 * 17 * 257 * 641`.
#[derive(Clone, Debug)]
pub struct FrsL0Spec {
    pub mu: usize,
    pub k0: usize,
    pub s: usize,
    pub factors: Vec<usize>,
    pub n_frs: usize,
    pub num_blocks: usize,
    pub rate: f64,
    pub radius: f64,
    pub gamma: K,
}

impl FrsL0Spec {
    pub fn for_mu(mu: usize) -> Self {
        let (k0, s, factors): (usize, usize, Vec<usize>) = if mu <= 16 {
            // `M_lane <= 16,384`, `N = 65,535 = 3*5*17*257`, `s = 15`, `num_blocks = 4,369`
            (2, 15, vec![3, 5, 17, 257])
        } else if mu <= 20 {
            // `M_lane <= 524,288`, `N = 2,471,055 = 3*5*257*641`, `s = 15`, `num_blocks = 164,737`, `rate <= 0.2122`
            (1, 15, vec![3, 5, 257, 641])
        } else if mu == 21 {
            // `M_lane = 524,288`, `N = 2,471,055 = 3*5*257*641`, `s = 15`, `num_blocks = 164,737`, `rate = 0.2122`
            (2, 15, vec![3, 5, 257, 641])
        } else {
            // `mu in 22..=24`: `M_lane <= 8,388,608`, full Factor-641 `N = 42,007,935`, `s = 15`,
            // `num_blocks = 2,800,529`, `rate = 0.19969`!
            assert!(mu <= 24, "Factor-641 subgroup supports up to mu=24 at rate ~1/5");
            (1, 15, vec![5, 17, 3, 257, 641])
        };
        let n_frs: usize = factors.iter().product();
        assert_eq!(n_frs % s, 0);
        let num_blocks = n_frs / s;
        let lane_msg = 1usize << (mu - k0);
        assert!(lane_msg * 3 < n_frs, "FRS rate must be < 1/3 for capacity gain");
        let rate = (lane_msg as f64) / (n_frs as f64);
        let radius = ((s as f64) / ((s + 1) as f64)) * (1.0 - rate);
        let gamma = GAMMA_42M.pow((42_007_935 / n_frs) as u64);
        Self {
            mu,
            k0,
            s,
            factors,
            n_frs,
            num_blocks,
            rate,
            radius,
            gamma,
        }
    }

    pub fn build_pfa(&self) -> BinaryFrsPfa {
        BinaryFrsPfa::new(&self.factors)
    }

    /// Exact capacity-bound L0 query count for `rbr_bits` (200 for 100b QROM, 256 for 128b QROM)
    /// with `query_grind_bits` (20) PoW grinding and safety margin.
    pub fn capacity_queries(&self, rbr_bits: usize, query_grind_bits: u32) -> usize {
        let bits_per_query = -(1.0 - self.radius).log2();
        let eff_bits = (rbr_bits - query_grind_bits as usize) as f64;
        let margin = if rbr_bits >= 256 { 2 } else { 1 };
        (eff_bits / bits_per_query).ceil() as usize + margin
    }

    #[inline]
    pub fn point_at(&self, block_idx: usize, fold_offset: usize) -> K {
        self.gamma.pow((block_idx * self.s + fold_offset) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_coeffs(len: usize, seed: u64) -> Vec<K> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                K(s)
            })
            .collect()
    }

    #[test]
    fn k4_vpclmulqdq_matches_scalar_k_bit_exact() {
        let vals = rand_coeffs(100, 0xabcd_1234_5678_90ef);
        for chunk in vals.chunks_exact(4) {
            let v4 = K4::from_slice(chunk);
            for &c in &vals[..10] {
                let got = v4.mul_scalar(c);
                for i in 0..4 {
                    assert_eq!(K(got.0[i]), chunk[i] * c);
                }
            }
        }
        for chunk in vals.chunks_exact(8) {
            let v8 = K8::from_slice(chunk);
            for &c in &vals[..10] {
                let got = v8.mul_scalar(c);
                for i in 0..8 {
                    assert_eq!(K(got.0[i]), chunk[i] * c);
                }
            }
        }
    }

    #[test]
    fn rader_257_and_641_match_direct_dft_bit_exact() {
        for &p in &[257usize, 641usize] {
            let omega = GAMMA_42M.pow((42_007_935 / p) as u64);
            let plan = RaderPlan::new(p, omega);
            let inp = rand_coeffs(p, 0x1111_2222_3333_4444 ^ (p as u64));
            let mut got = vec![K::ZERO; p];
            plan.dft(&inp, &mut got);
            for j in 0..p {
                assert_eq!(got[j], horner_eval_k(&inp, omega.pow(j as u64)));
            }
            // Verify 4-way batched Rader DFT matches scalar!
            let inps: Vec<Vec<K>> = (0..4).map(|t| rand_coeffs(p, 0x9999 ^ (t as u64) ^ (p as u64))).collect();
            let inp4: Vec<K4> = (0..p)
                .map(|k| K4([inps[0][k].0, inps[1][k].0, inps[2][k].0, inps[3][k].0]))
                .collect();
            let mut out4 = vec![K4::ZERO; p];
            plan.dft_k4(&inp4, &mut out4);
            for t in 0..4 {
                let mut ref_out = vec![K::ZERO; p];
                plan.dft(&inps[t], &mut ref_out);
                for j in 0..p {
                    assert_eq!(K(out4[j].0[t]), ref_out[j]);
                }
            }
        }
    }

    #[test]
    fn pfa_65k_and_163k_match_horner_bit_exact() {
        let pfa_65k = BinaryFrsPfa::new(&[5, 17, 3, 257]);
        assert_eq!(pfa_65k.n, 65_535);
        let coeffs1 = rand_coeffs(1024, 0xabcd_ef01_2345_6789);
        let grid1 = pfa_65k.encode_crt_grid(&coeffs1);
        let canon1 = pfa_65k.unscramble_canonical(&grid1);
        for &j in &[0usize, 1, 2, 17, 256, 257, 1023, 4369, 32768, 65534] {
            let expected = horner_eval_k(&coeffs1, pfa_65k.gamma.pow(j as u64));
            assert_eq!(canon1[j], expected);
            assert_eq!(pfa_65k.eval_at_power(&grid1, j), expected);
        }

        let pfa_163k = BinaryFrsPfa::new(&[5, 17, 3, 641]);
        assert_eq!(pfa_163k.n, 163_455);
        let coeffs2 = rand_coeffs(2048, 0x9876_5432_10fe_dcba);
        let grid2 = pfa_163k.encode_crt_grid(&coeffs2);
        for &j in &[0usize, 1, 3, 5, 17, 51, 640, 641, 8192, 100_000, 163_454] {
            let expected = horner_eval_k(&coeffs2, pfa_163k.gamma.pow(j as u64));
            assert_eq!(pfa_163k.eval_at_power(&grid2, j), expected);
        }
        // Verify 2-lane interleaved `[K; 2]` PFA matches 1-lane PFA bit-exact!
        let coeffs2b = rand_coeffs(2048, 0x1357_2468_ace0_bdf1);
        let grid2b = pfa_163k.encode_crt_grid(&coeffs2b);
        let mut g_interleaved = vec![[K::ZERO; 2]; pfa_163k.n];
        pfa_163k.encode_crt_grid_2lanes_into(&coeffs2, &coeffs2b, &mut g_interleaved);
        for i in 0..pfa_163k.n {
            assert_eq!(g_interleaved[i], [grid2[i], grid2b[i]]);
        }
    }

    #[test]
    fn pfa_full_42m_matches_horner_bit_exact() {
        // Cache-optimal layout: `641` stride-1 contiguous, `257` stride-641!
        let pfa = BinaryFrsPfa::new(&[5, 17, 3, 257, 641]);
        assert_eq!(pfa.n, 42_007_935);
        let coeffs = rand_coeffs(16_384, 0xface_b00c_2026_1127);
        let grid = pfa.encode_crt_grid(&coeffs);
        for &j in &[
            0usize,
            1,
            2,
            51,
            257,
            641,
            65_535,
            1_000_000,
            21_003_967,
            42_007_934,
        ] {
            let expected = horner_eval_k(&coeffs, pfa.gamma.pow(j as u64));
            assert_eq!(pfa.eval_at_power(&grid, j), expected);
        }
        // Verify fused 2-lane `[5, 17, 3, 257, 641]` encoder matches Horner bit-exact!
        let coeffs_b = rand_coeffs(16_384, 0x0123_4567_89ab_cdef);
        let mut grid2: Vec<[K; 2]> =
            unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(pfa.n) };
        pfa.encode_crt_grid_2lanes_into(&coeffs, &coeffs_b, &mut grid2);
        for &j in &[0usize, 1, 2, 51, 257, 641, 65_535, 1_000_000, 21_003_967, 42_007_934] {
            let idx = pfa.crt_index(j);
            assert_eq!(grid2[idx][0], horner_eval_k(&coeffs, pfa.gamma.pow(j as u64)));
            assert_eq!(grid2[idx][1], horner_eval_k(&coeffs_b, pfa.gamma.pow(j as u64)));
        }
    }
}
