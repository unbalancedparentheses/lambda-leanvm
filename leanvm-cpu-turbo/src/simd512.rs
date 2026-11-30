//! The 512-bit vector surface the Turbo PCS, NTT and witness kernels are written against.
//!
//! - `x86_64` with AVX-512 (`turbo_avx512`): the real intrinsics and EF's AVX-512 helpers, re-exported, so the
//!   kernels compile to exactly what they did before this module existed.
//! - `aarch64` with AES + SHA3 (`turbo_neon`): the same names over four NEON registers. `vpclmulqdq` is four
//!   `PMULL`s, `vpternlogq` 0x96 / 0xD2 are `EOR3` / `BCAX`, `vprolq` is `XAR`. Only the intrinsics and immediates
//!   the kernels use are provided, each with AVX-512's exact semantics; hot paths that would map poorly (the
//!   8-way Keccak) have NEON-specific code at their call sites instead.
//! - `x86_64` with AVX2 + PCLMULQDQ and no AVX-512 (`turbo_avx2`): the same names over two YMM registers.
//!   `vpclmulqdq` is two 256-bit VPCLMULQDQs where the CPU has them, else four PCLMULQDQs; the in-lane shuffles and unpacks and (with `gfni`) the GFNI affine maps are their 256-bit forms
//!   twice; cross-lane permutes and masks are built from blends or word arrays. Only named real intrinsics are
//!   re-exported, so no AVX-512 instruction can reach an AVX2-only CPU. The Keccak leaf hashing runs on EF's
//!   four-way AVX2 Keccak instead of the 8-way one.

#[cfg(turbo_avx512)]
pub use core::arch::x86_64::*;
#[cfg(turbo_avx512)]
pub use primitives::bits::bit_transpose_64bytes_m512;
#[cfg(turbo_avx512)]
pub use primitives::field::gf2_64x2::x86_64::{reduce_halves512, times_x512};
#[cfg(turbo_avx512)]
pub use primitives::simd::{from_words, load, load_prefix, store, store_prefix, transpose8, xor};

#[cfg(turbo_neon)]
pub use neon::*;

#[cfg(turbo_avx2)]
pub use avx2::*;

/// The AVX-512 surface over two YMM registers, for x86-64 with AVX2 + VPCLMULQDQ but no AVX-512 (`turbo_avx2`).
/// Each intrinsic has AVX-512's exact semantics. Only named real intrinsics are re-exported, so a kernel that
/// reaches for an AVX-512 instruction not provided here fails to compile rather than faulting at run time.
#[cfg(turbo_avx2)]
#[allow(non_camel_case_types, non_snake_case, clippy::missing_safety_doc)]
mod avx2 {
    use core::arch::x86_64 as x;
    use core::mem::transmute;

    pub use core::arch::x86_64::{
        _MM_HINT_T0, __m128i, __m256i, _mm_cvtsi128_si64, _mm_prefetch, _mm_unpackhi_epi64, _mm_xor_si128,
        _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_shuffle_epi8, _mm256_storeu2_m128i,
        _mm256_unpackhi_epi8, _mm256_unpackhi_epi16, _mm256_unpackhi_epi32, _mm256_unpackhi_epi64, _mm256_unpacklo_epi8,
        _mm256_unpacklo_epi16, _mm256_unpacklo_epi32, _mm256_unpacklo_epi64, _mm256_xor_si256,
    };

    use primitives::Plain;

    /// Eight qwords in two YMM registers, qwords 0-3 in register 0.
    #[derive(Clone, Copy)]
    #[repr(C, align(64))]
    pub struct __m512i(pub [__m256i; 2]);

    pub type __mmask8 = u8;

    #[inline(always)]
    fn words(a: __m512i) -> [u64; 8] {
        // SAFETY: both are 64 bytes of plain integers.
        unsafe { transmute(a) }
    }

    #[inline(always)]
    fn vector(w: [u64; 8]) -> __m512i {
        // SAFETY: both are 64 bytes of plain integers.
        unsafe { transmute(w) }
    }

    #[inline(always)]
    fn map(a: __m512i, f: impl Fn(__m256i) -> __m256i) -> __m512i {
        __m512i(a.0.map(f))
    }

    #[inline(always)]
    fn zip(a: __m512i, b: __m512i, f: impl Fn(__m256i, __m256i) -> __m256i) -> __m512i {
        __m512i([f(a.0[0], b.0[0]), f(a.0[1], b.0[1])])
    }

    /// The YMM mask whose qword `i` is all ones where bit `4 h + i` of `k` is set.
    #[inline(always)]
    fn mask_half(k: __mmask8, h: usize) -> __m256i {
        let m: [u64; 4] = core::array::from_fn(|i| 0u64.wrapping_sub((k as u64 >> (4 * h + i)) & 1));
        // SAFETY: 32 bytes of plain integers.
        unsafe { transmute(m) }
    }

    // ---- Constants and lane moves ----

    /// The vector of eight words, the first in the low qword.
    pub const fn from_words(w: [u64; 8]) -> __m512i {
        // SAFETY: both types are 64 bytes and every bit pattern is a valid vector.
        unsafe { transmute::<[u64; 8], __m512i>(w) }
    }

    #[inline(always)]
    pub unsafe fn _mm512_setzero_si512() -> __m512i {
        from_words([0; 8])
    }

    #[inline(always)]
    pub unsafe fn _mm512_set1_epi64(a: i64) -> __m512i {
        // SAFETY: the module's cfg enables AVX2.
        let v = unsafe { x::_mm256_set1_epi64x(a) };
        __m512i([v; 2])
    }

    /// `e0` in qword 0.
    #[inline(always)]
    pub unsafe fn _mm512_setr_epi64(e0: i64, e1: i64, e2: i64, e3: i64, e4: i64, e5: i64, e6: i64, e7: i64) -> __m512i {
        vector([e0, e1, e2, e3, e4, e5, e6, e7].map(|e| e as u64))
    }

    /// `e0` in qword 0, given last.
    #[inline(always)]
    pub unsafe fn _mm512_set_epi64(e7: i64, e6: i64, e5: i64, e4: i64, e3: i64, e2: i64, e1: i64, e0: i64) -> __m512i {
        // SAFETY: register-only.
        unsafe { _mm512_setr_epi64(e0, e1, e2, e3, e4, e5, e6, e7) }
    }

    /// Qword `i` is `a` where bit `i` of `k` is set, else qword `i` of `src`.
    #[inline(always)]
    pub unsafe fn _mm512_mask_set1_epi64(src: __m512i, k: __mmask8, a: i64) -> __m512i {
        // SAFETY: register-only.
        unsafe { _mm512_mask_blend_epi64(k, src, _mm512_set1_epi64(a)) }
    }

    /// Qword `i` of `b` where bit `i` of `k` is set, else of `a`.
    #[inline(always)]
    pub unsafe fn _mm512_mask_blend_epi64(k: __mmask8, a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: the module's cfg enables AVX2.
        __m512i(core::array::from_fn(|h| unsafe { x::_mm256_blendv_epi8(a.0[h], b.0[h], mask_half(k, h)) }))
    }

    /// Qword `i` is qword `idx[i] & 7` of `a`.
    #[inline(always)]
    pub unsafe fn _mm512_permutexvar_epi64(idx: __m512i, a: __m512i) -> __m512i {
        let (i, a) = (words(idx), words(a));
        vector(core::array::from_fn(|k| a[(i[k] & 7) as usize]))
    }

    /// Qword `i` is qword `idx[i] & 7` of `b` if bit 3 of `idx[i]` is set, else of `a`.
    #[inline(always)]
    pub unsafe fn _mm512_permutex2var_epi64(a: __m512i, idx: __m512i, b: __m512i) -> __m512i {
        let (i, a, b) = (words(idx), words(a), words(b));
        vector(core::array::from_fn(|k| {
            let j = i[k] as usize;
            if j & 8 == 0 { a[j & 7] } else { b[j & 7] }
        }))
    }

    /// Byte `i` is byte `idx[i] & 63` of `a`.
    #[inline(always)]
    pub unsafe fn _mm512_permutexvar_epi8(idx: __m512i, a: __m512i) -> __m512i {
        // SAFETY: both are 64 plain bytes.
        let (i, a) = unsafe { (transmute::<__m512i, [u8; 64]>(idx), transmute::<__m512i, [u8; 64]>(a)) };
        let out: [u8; 64] = core::array::from_fn(|k| a[(i[k] & 63) as usize]);
        // SAFETY: as above.
        unsafe { transmute(out) }
    }

    /// In each 128-bit lane, byte `i` is byte `b[i] & 15` of the lane of `a`, or zero where bit 7 of `b[i]` is set:
    /// `VPSHUFB`'s semantics at either width.
    #[inline(always)]
    pub unsafe fn _mm512_shuffle_epi8(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: the module's cfg enables AVX2.
        zip(a, b, |a, b| unsafe { x::_mm256_shuffle_epi8(a, b) })
    }

    /// The dword shuffle within each 128-bit lane.
    #[inline(always)]
    pub unsafe fn _mm512_shuffle_epi32<const IMM: i32>(a: __m512i) -> __m512i {
        // SAFETY: the module's cfg enables AVX2.
        map(a, |v| unsafe { x::_mm256_shuffle_epi32::<IMM>(v) })
    }

    /// 128-bit lane `s` of `a` (lanes 0, 1 in register 0).
    #[inline(always)]
    fn lane_pair(a: __m512i, lo: usize, hi: usize) -> __m256i {
        // SAFETY: the module's cfg enables AVX2. `0x20` takes both registers' low lanes, `0x31` the high ones, and
        // `0x30` / `0x21` one of each; the match folds once `lo` and `hi` are constants.
        unsafe {
            let (p, q) = (a.0[lo >> 1], a.0[hi >> 1]);
            match (lo & 1, hi & 1) {
                (0, 0) => x::_mm256_permute2x128_si256::<0x20>(p, q),
                (1, 1) => x::_mm256_permute2x128_si256::<0x31>(p, q),
                (0, _) => x::_mm256_permute2x128_si256::<0x30>(p, q),
                _ => x::_mm256_permute2x128_si256::<0x21>(p, q),
            }
        }
    }

    /// Lanes 0, 1 from `a` and 2, 3 from `b`, each picked by two bits of `IMM`.
    #[inline(always)]
    pub unsafe fn _mm512_shuffle_i64x2<const IMM: i32>(a: __m512i, b: __m512i) -> __m512i {
        let s = |k: i32| ((IMM >> (2 * k)) & 3) as usize;
        __m512i([lane_pair(a, s(0), s(1)), lane_pair(b, s(2), s(3))])
    }

    /// The low qwords of each lane of `a` and `b`, interleaved.
    #[inline(always)]
    pub unsafe fn _mm512_unpacklo_epi64(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: the module's cfg enables AVX2.
        zip(a, b, |a, b| unsafe { x::_mm256_unpacklo_epi64(a, b) })
    }

    /// The high qwords of each lane of `a` and `b`, interleaved.
    #[inline(always)]
    pub unsafe fn _mm512_unpackhi_epi64(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: the module's cfg enables AVX2.
        zip(a, b, |a, b| unsafe { x::_mm256_unpackhi_epi64(a, b) })
    }

    macro_rules! per_half2 {
        ($($(#[$m:meta])* $name:ident => $ymm:ident;)*) => {$(
            $(#[$m])*
            #[inline(always)]
            pub fn $name(a: __m512i, b: __m512i) -> __m512i {
                // SAFETY: the module's cfg enables AVX2, whose 256-bit form acts on each 128-bit lane alike.
                zip(a, b, |a, b| unsafe { x::$ymm(a, b) })
            }
        )*};
    }

    per_half2! {
        /// The low bytes of each lane of `a` and `b`, interleaved.
        _mm512_unpacklo_epi8 => _mm256_unpacklo_epi8;
        /// The high bytes of each lane of `a` and `b`, interleaved.
        _mm512_unpackhi_epi8 => _mm256_unpackhi_epi8;
        /// The low words of each lane of `a` and `b`, interleaved.
        _mm512_unpacklo_epi16 => _mm256_unpacklo_epi16;
        /// The high words of each lane of `a` and `b`, interleaved.
        _mm512_unpackhi_epi16 => _mm256_unpackhi_epi16;
        /// The low dwords of each lane of `a` and `b`, interleaved.
        _mm512_unpacklo_epi32 => _mm256_unpacklo_epi32;
        /// The high dwords of each lane of `a` and `b`, interleaved.
        _mm512_unpackhi_epi32 => _mm256_unpackhi_epi32;
    }

    #[inline(always)]
    pub unsafe fn _mm512_set1_epi8(a: i8) -> __m512i {
        // SAFETY: the module's cfg enables AVX2.
        let v = unsafe { x::_mm256_set1_epi8(a) };
        __m512i([v; 2])
    }

    /// `a` in both 256-bit halves.
    #[inline(always)]
    pub unsafe fn _mm512_broadcast_i64x4(a: __m256i) -> __m512i {
        __m512i([a; 2])
    }

    /// The low byte of each qword, in bytes 0-7; the high qword zero.
    #[inline(always)]
    pub unsafe fn _mm512_cvtepi64_epi8(a: __m512i) -> __m128i {
        let w = words(a);
        let lo = w.iter().enumerate().fold(0u64, |acc, (i, &v)| acc | (v & 0xFF) << (8 * i));
        // SAFETY: SSE2 is baseline.
        unsafe { x::_mm_set_epi64x(0, lo as i64) }
    }

    #[inline(always)]
    pub unsafe fn _mm512_castsi512_si256(a: __m512i) -> __m256i {
        a.0[0]
    }

    #[inline(always)]
    pub unsafe fn _mm512_extracti64x4_epi64<const IMM: i32>(a: __m512i) -> __m256i {
        a.0[(IMM & 1) as usize]
    }

    // ---- GFNI (`turbo_avx2_gfni`: the VEX-encoded 256-bit forms, same per-byte semantics) ----

    /// Each byte of `x` times the 8x8 bit matrix of its qword of `a`, plus `B`.
    #[cfg(target_feature = "gfni")]
    #[inline(always)]
    pub unsafe fn _mm512_gf2p8affine_epi64_epi8<const B: i32>(x_: __m512i, a: __m512i) -> __m512i {
        // SAFETY: the cfg enables GFNI, and the module's AVX2 the VEX form.
        zip(x_, a, |x_, a| unsafe { x::_mm256_gf2p8affine_epi64_epi8::<B>(x_, a) })
    }

    /// The bytewise product in GF(2^8) mod `x^8 + x^4 + x^3 + x + 1`.
    #[cfg(target_feature = "gfni")]
    #[inline(always)]
    pub unsafe fn _mm512_gf2p8mul_epi8(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: the cfg enables GFNI, and the module's AVX2 the VEX form.
        zip(a, b, |a, b| unsafe { x::_mm256_gf2p8mul_epi8(a, b) })
    }

    /// EF's in-lane 16x16 byte transpose of sixteen registers: on each 256-bit half, EF's AVX2 one.
    #[inline(always)]
    pub fn transpose_bytes16x16_per_lane512(r: &mut [__m512i; 16]) {
        for h in 0..2 {
            let mut half: [__m256i; 16] = core::array::from_fn(|i| r[i].0[h]);
            // SAFETY: the module's cfg enables AVX2.
            unsafe { primitives::bits::transpose_bytes16x16_per_lane256(&mut half) };
            for (r, v) in r.iter_mut().zip(half) {
                r.0[h] = v;
            }
        }
    }

    // ---- Bitwise ----

    #[inline(always)]
    pub unsafe fn _mm512_xor_si512(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: the module's cfg enables AVX2.
        zip(a, b, |a, b| unsafe { x::_mm256_xor_si256(a, b) })
    }

    #[inline(always)]
    pub unsafe fn _mm512_or_si512(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: the module's cfg enables AVX2.
        zip(a, b, |a, b| unsafe { x::_mm256_or_si256(a, b) })
    }

    #[inline(always)]
    pub unsafe fn _mm512_and_si512(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: the module's cfg enables AVX2.
        zip(a, b, |a, b| unsafe { x::_mm256_and_si256(a, b) })
    }

    /// The bitwise function of `a`, `b`, `c` whose truth table is `IMM`, indexed by `a << 2 | b << 1 | c`.
    #[inline(always)]
    pub unsafe fn _mm512_ternarylogic_epi64<const IMM: i32>(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
        // SAFETY: the module's cfg enables AVX2.
        unsafe {
            let f = |a: __m256i, b: __m256i, c: __m256i| match IMM & 0xFF {
                // a ^ b ^ c
                0x96 => x::_mm256_xor_si256(x::_mm256_xor_si256(a, b), c),
                // a ^ (!b & c)
                0xD2 => x::_mm256_xor_si256(a, x::_mm256_andnot_si256(b, c)),
                _ => {
                    let ones = x::_mm256_set1_epi64x(-1);
                    let mut r = x::_mm256_setzero_si256();
                    for t in 0..8 {
                        if IMM >> t & 1 == 1 {
                            let pick = |v: __m256i, bit: i32| if t >> bit & 1 == 1 { v } else { x::_mm256_xor_si256(v, ones) };
                            r = x::_mm256_or_si256(r, x::_mm256_and_si256(x::_mm256_and_si256(pick(a, 2), pick(b, 1)), pick(c, 0)));
                        }
                    }
                    r
                }
            };
            __m512i([f(a.0[0], b.0[0], c.0[0]), f(a.0[1], b.0[1], c.0[1])])
        }
    }

    /// Each qword shifted left by `IMM` (zero from 64 on, as `VPSLLQ` by a register count).
    #[inline(always)]
    pub unsafe fn _mm512_slli_epi64<const IMM: u32>(a: __m512i) -> __m512i {
        // SAFETY: the module's cfg enables AVX2.
        unsafe {
            let n = x::_mm_cvtsi64_si128(IMM as i64);
            map(a, |v| x::_mm256_sll_epi64(v, n))
        }
    }

    /// Each qword shifted right by `IMM` (zero from 64 on).
    #[inline(always)]
    pub unsafe fn _mm512_srli_epi64<const IMM: u32>(a: __m512i) -> __m512i {
        // SAFETY: the module's cfg enables AVX2.
        unsafe {
            let n = x::_mm_cvtsi64_si128(IMM as i64);
            map(a, |v| x::_mm256_srl_epi64(v, n))
        }
    }

    /// Each qword rotated left by `IMM`.
    #[inline(always)]
    pub unsafe fn _mm512_rol_epi64<const IMM: u32>(a: __m512i) -> __m512i {
        let r = IMM % 64;
        if r == 0 {
            return a;
        }
        // SAFETY: the module's cfg enables AVX2.
        unsafe {
            let (l, rr) = (x::_mm_cvtsi64_si128(r as i64), x::_mm_cvtsi64_si128(64 - r as i64));
            map(a, |v| x::_mm256_or_si256(x::_mm256_sll_epi64(v, l), x::_mm256_srl_epi64(v, rr)))
        }
    }

    /// Qword `i` is `a ^ b` where bit `i` of `k` is set, else qword `i` of `src`.
    #[inline(always)]
    pub unsafe fn _mm512_mask_xor_epi64(src: __m512i, k: __mmask8, a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: register-only.
        unsafe { _mm512_mask_blend_epi64(k, src, _mm512_xor_si512(a, b)) }
    }

    /// Bit `i` is the top bit of qword `i`.
    #[inline(always)]
    pub unsafe fn _mm512_movepi64_mask(a: __m512i) -> __mmask8 {
        // SAFETY: the module's cfg enables AVX2; `VMOVMSKPD` reads each qword's sign bit.
        unsafe {
            let h = |v: __m256i| x::_mm256_movemask_pd(x::_mm256_castsi256_pd(v)) as u8;
            h(a.0[0]) | h(a.0[1]) << 4
        }
    }

    /// Each 128-bit lane shifted left by `IMM` bytes, zeros shifted in.
    #[inline(always)]
    pub unsafe fn _mm512_bslli_epi128<const IMM: i32>(a: __m512i) -> __m512i {
        // SAFETY: the module's cfg enables AVX2, whose `VPSLLDQ` shifts each 128-bit lane alike.
        map(a, |v| unsafe { x::_mm256_bslli_epi128::<IMM>(v) })
    }

    // ---- Carry-less multiplication ----

    /// In each 128-bit lane, the carry-less product of qword `IMM & 1` of `a` and qword `IMM >> 4 & 1` of `b`.
    #[inline(always)]
    pub unsafe fn _mm512_clmulepi64_epi128<const IMM: i32>(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: the 256-bit VPCLMULQDQ has the same per-lane semantics; without it (Haswell, Skylake, Zen 1/2)
        // each 128-bit lane is one PCLMULQDQ, which the module's cfg enables.
        #[cfg(target_feature = "vpclmulqdq")]
        return zip(a, b, |a, b| unsafe { x::_mm256_clmulepi64_epi128::<IMM>(a, b) });
        #[cfg(not(target_feature = "vpclmulqdq"))]
        zip(a, b, |a, b| unsafe {
            let lo = x::_mm_clmulepi64_si128::<IMM>(x::_mm256_castsi256_si128(a), x::_mm256_castsi256_si128(b));
            let hi = x::_mm_clmulepi64_si128::<IMM>(
                x::_mm256_extracti128_si256::<1>(a),
                x::_mm256_extracti128_si256::<1>(b),
            );
            x::_mm256_set_m128i(hi, lo)
        })
    }

    // ---- Memory ----

    #[inline(always)]
    pub unsafe fn _mm512_loadu_si512(p: *const __m512i) -> __m512i {
        // SAFETY: the caller keeps the 64 bytes readable.
        unsafe {
            let p = p.cast::<__m256i>();
            __m512i([x::_mm256_loadu_si256(p), x::_mm256_loadu_si256(p.add(1))])
        }
    }

    #[inline(always)]
    pub unsafe fn _mm512_load_si512(p: *const __m512i) -> __m512i {
        // SAFETY: forwarded to the caller.
        unsafe { _mm512_loadu_si512(p) }
    }

    #[inline(always)]
    pub unsafe fn _mm512_storeu_si512(p: *mut __m512i, a: __m512i) {
        // SAFETY: the caller keeps the 64 bytes writable.
        unsafe {
            let p = p.cast::<__m256i>();
            x::_mm256_storeu_si256(p, a.0[0]);
            x::_mm256_storeu_si256(p.add(1), a.0[1]);
        }
    }

    #[inline(always)]
    pub unsafe fn _mm512_store_si512(p: *mut __m512i, a: __m512i) {
        // SAFETY: forwarded to the caller.
        unsafe { _mm512_storeu_si512(p, a) }
    }

    /// Qword `i` read from `p + 8 i` where bit `i` of `k` is set, else zero; the other qwords are not accessed
    /// (`VPMASKMOVQ` does not fault on masked-off elements).
    #[inline(always)]
    pub unsafe fn _mm512_maskz_loadu_epi64(k: __mmask8, p: *const i64) -> __m512i {
        if k == 0xFF {
            // SAFETY: every qword is in the mask, so the caller keeps all 64 bytes readable.
            return unsafe { _mm512_loadu_si512(p.cast()) };
        }
        // SAFETY: only the qwords in the mask are read, which the caller keeps readable.
        unsafe {
            __m512i([
                x::_mm256_maskload_epi64(p.cast(), mask_half(k, 0)),
                x::_mm256_maskload_epi64(p.wrapping_add(4).cast(), mask_half(k, 1)),
            ])
        }
    }

    /// Qword `i` of `a` written to `p + 8 i` where bit `i` of `k` is set; the other qwords are not accessed.
    #[inline(always)]
    pub unsafe fn _mm512_mask_storeu_epi64(p: *mut i64, k: __mmask8, a: __m512i) {
        if k == 0xFF {
            // SAFETY: every qword is in the mask, so the caller keeps all 64 bytes writable.
            return unsafe { _mm512_storeu_si512(p.cast(), a) };
        }
        // SAFETY: only the qwords in the mask are written, which the caller keeps writable.
        unsafe {
            x::_mm256_maskstore_epi64(p.cast(), mask_half(k, 0), a.0[0]);
            x::_mm256_maskstore_epi64(p.wrapping_add(4).cast(), mask_half(k, 1), a.0[1]);
        }
    }

    // ---- EF's `primitives::simd` helpers ----

    /// Register `i` of `src`: bytes `64 * i..64 * i + 64`, read unaligned.
    #[inline(always)]
    pub fn load<T: Plain>(src: &[T], i: usize) -> __m512i {
        assert!(i < size_of_val(src) / 64);
        // SAFETY: the assert keeps the 64 bytes inside `src`, and any bytes of a `Plain` type are readable.
        unsafe { _mm512_loadu_si512(src.as_ptr().cast::<u8>().add(64 * i).cast()) }
    }

    /// Write `v` over register `i` of `dst`: bytes `64 * i..64 * i + 64`, unaligned.
    #[inline(always)]
    pub fn store<T: Plain>(dst: &mut [T], i: usize, v: __m512i) {
        assert!(i < size_of_val(dst) / 64);
        // SAFETY: the assert keeps the 64 bytes inside `dst`, and any bytes are a valid `Plain` value.
        unsafe { _mm512_storeu_si512(dst.as_mut_ptr().cast::<u8>().add(64 * i).cast(), v) }
    }

    /// The first `n <= 8` words of register `i` of `src`, and zeros after them.
    #[inline(always)]
    pub fn load_prefix<T: Plain>(src: &[T], i: usize, n: usize) -> __m512i {
        let words = size_of_val(src) / 8;
        assert!(n <= 8 && (n == 0 || (n <= words && i <= (words - n) / 8)));
        // SAFETY: the assert keeps the first `n` words inside `src`; the others are not accessed.
        unsafe {
            _mm512_maskz_loadu_epi64(((1u16 << n) - 1) as u8, src.as_ptr().cast::<u8>().wrapping_add(64 * i).cast())
        }
    }

    /// Write the first `n <= 8` words of `v` over register `i` of `dst`, and leave the others as they are.
    #[inline(always)]
    pub fn store_prefix<T: Plain>(dst: &mut [T], i: usize, n: usize, v: __m512i) {
        let words = size_of_val(dst) / 8;
        assert!(n <= 8 && (n == 0 || (n <= words && i <= (words - n) / 8)));
        // SAFETY: the assert keeps the first `n` words inside `dst`; the others are not accessed.
        unsafe {
            _mm512_mask_storeu_epi64(
                dst.as_mut_ptr().cast::<u8>().wrapping_add(64 * i).cast(),
                ((1u16 << n) - 1) as u8,
                v,
            )
        }
    }

    /// The 8x8 transpose of qwords: qword `j` of `out[p]` is qword `p` of `r[j]`. Four 4x4 transposes, one per
    /// quadrant: `UNPCK{L,H}QDQ` within lanes, then `VPERM2I128` across them.
    #[inline(always)]
    pub fn transpose8(r: [__m512i; 8]) -> [__m512i; 8] {
        // SAFETY: the module's cfg enables AVX2.
        unsafe {
            let t4 = |v: [__m256i; 4]| -> [__m256i; 4] {
                let (t0, t1) = (x::_mm256_unpacklo_epi64(v[0], v[1]), x::_mm256_unpackhi_epi64(v[0], v[1]));
                let (t2, t3) = (x::_mm256_unpacklo_epi64(v[2], v[3]), x::_mm256_unpackhi_epi64(v[2], v[3]));
                [
                    x::_mm256_permute2x128_si256::<0x20>(t0, t2),
                    x::_mm256_permute2x128_si256::<0x20>(t1, t3),
                    x::_mm256_permute2x128_si256::<0x31>(t0, t2),
                    x::_mm256_permute2x128_si256::<0x31>(t1, t3),
                ]
            };
            // Block (R, C): rows 4R..4R+4, half C. Its transpose's row j is half R of output 4C + j.
            let b = |rb: usize, c: usize| t4(core::array::from_fn(|i| r[4 * rb + i].0[c]));
            let (b00, b01, b10, b11) = (b(0, 0), b(0, 1), b(1, 0), b(1, 1));
            core::array::from_fn(|p| {
                let (c, j) = (p / 4, p % 4);
                if c == 0 { __m512i([b00[j], b10[j]]) } else { __m512i([b01[j], b11[j]]) }
            })
        }
    }

    /// The bitwise XOR.
    #[inline(always)]
    pub fn xor(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: register-only.
        unsafe { _mm512_xor_si512(a, b) }
    }

    // ---- EF's AVX-512 field and bit helpers ----

    /// [`primitives::bits::bit_transpose_64bytes`] in a register.
    #[inline(always)]
    pub fn bit_transpose_64bytes_m512(input: __m512i) -> __m512i {
        // SAFETY: both are 64 plain bytes.
        let input: [u8; 64] = unsafe { transmute(input) };
        let mut out = [0u8; 64];
        primitives::bits::bit_transpose_64bytes(&input, &mut out);
        // SAFETY: both are 64 plain bytes.
        unsafe { transmute(out) }
    }

    /// `g(spill)` per top nibble of a high word, laid out for the in-lane byte lookup (as EF's `G_SPILL`).
    const G_SPILL: __m512i = {
        let mut words = [0u64; 8];
        let mut n = 0;
        while n < 16 {
            let spill = n ^ (n >> 1) ^ (n >> 3);
            let g = (spill ^ (spill << 1) ^ (spill << 3) ^ (spill << 4)) as u8 as u64;
            let mut lane = 0;
            while lane < 4 {
                words[2 * lane + n / 8] |= g << (8 * (n % 8));
                lane += 1;
            }
            n += 1;
        }
        from_words(words)
    };

    /// Lane-wise base reduction on eight qwords: `lo ^ g(hi) ^ g(spill)` (EF's `reduce_lanes512`).
    #[inline(always)]
    fn reduce_lanes512(lo: __m512i, hi: __m512i) -> __m512i {
        // SAFETY: register-only.
        unsafe {
            let g_spill = _mm512_shuffle_epi8(G_SPILL, _mm512_srli_epi64::<60>(hi));
            let z = _mm512_xor_si512(hi, _mm512_slli_epi64::<1>(hi));
            _mm512_xor_si512(_mm512_ternarylogic_epi64::<0x96>(lo, z, g_spill), _mm512_slli_epi64::<3>(z))
        }
    }

    /// EF's `reduce_halves512`: each 128-bit lane of `even` and `odd` holds an unreduced product's halves.
    #[inline(always)]
    pub fn reduce_halves512(even: __m512i, odd: __m512i) -> __m512i {
        // SAFETY: register-only.
        unsafe { reduce_lanes512(_mm512_unpacklo_epi64(even, odd), _mm512_unpackhi_epi64(even, odd)) }
    }

    /// `x * p` for each 128-bit lane: a one-bit shift across the lane's qwords (EF's `times_x512`).
    #[inline(always)]
    pub fn times_x512(p: __m512i) -> __m512i {
        // SAFETY: the module's cfg enables AVX2. The carry is the low qword's top bit, moved up a qword in its lane.
        unsafe { map(p, |v| x::_mm256_or_si256(x::_mm256_slli_epi64::<1>(v), x::_mm256_bslli_epi128::<8>(x::_mm256_srli_epi64::<63>(v)))) }
    }
}

#[cfg(turbo_neon)]
#[allow(non_camel_case_types, non_snake_case, clippy::missing_safety_doc)]
mod neon {
    use core::arch::aarch64::*;
    use core::mem::transmute;

    use primitives::Plain;

    /// Eight qwords in four NEON registers, qword 0 in the low half of register 0.
    #[derive(Clone, Copy)]
    #[repr(C, align(64))]
    pub struct __m512i(pub [uint64x2_t; 4]);

    /// Four qwords in two NEON registers.
    #[derive(Clone, Copy)]
    #[repr(C, align(32))]
    pub struct __m256i(pub [uint64x2_t; 2]);

    pub type __m128i = uint64x2_t;
    pub type __mmask8 = u8;

    pub const _MM_HINT_T0: i32 = 3;

    #[inline(always)]
    fn words(a: __m512i) -> [u64; 8] {
        // SAFETY: both are 64 bytes of plain integers.
        unsafe { transmute(a) }
    }

    #[inline(always)]
    fn vector(w: [u64; 8]) -> __m512i {
        // SAFETY: both are 64 bytes of plain integers.
        unsafe { transmute(w) }
    }

    #[inline(always)]
    fn map(a: __m512i, f: impl Fn(uint64x2_t) -> uint64x2_t) -> __m512i {
        __m512i(a.0.map(f))
    }

    #[inline(always)]
    fn zip(a: __m512i, b: __m512i, f: impl Fn(uint64x2_t, uint64x2_t) -> uint64x2_t) -> __m512i {
        __m512i(core::array::from_fn(|i| f(a.0[i], b.0[i])))
    }

    #[inline(always)]
    fn zip3(
        a: __m512i,
        b: __m512i,
        c: __m512i,
        f: impl Fn(uint64x2_t, uint64x2_t, uint64x2_t) -> uint64x2_t,
    ) -> __m512i {
        __m512i(core::array::from_fn(|i| f(a.0[i], b.0[i], c.0[i])))
    }

    // ---- Constants and lane moves ----

    /// The vector of eight words, the first in the low qword.
    pub const fn from_words(w: [u64; 8]) -> __m512i {
        // SAFETY: both types are 64 bytes and every bit pattern is a valid vector.
        unsafe { transmute::<[u64; 8], __m512i>(w) }
    }

    #[inline(always)]
    pub unsafe fn _mm512_setzero_si512() -> __m512i {
        from_words([0; 8])
    }

    #[inline(always)]
    pub unsafe fn _mm512_set1_epi64(a: i64) -> __m512i {
        // SAFETY: NEON is baseline.
        let v = unsafe { vdupq_n_u64(a as u64) };
        __m512i([v; 4])
    }

    /// `e0` in qword 0.
    #[inline(always)]
    pub unsafe fn _mm512_setr_epi64(e0: i64, e1: i64, e2: i64, e3: i64, e4: i64, e5: i64, e6: i64, e7: i64) -> __m512i {
        vector([e0, e1, e2, e3, e4, e5, e6, e7].map(|e| e as u64))
    }

    /// `e0` in qword 0, given last.
    #[inline(always)]
    pub unsafe fn _mm512_set_epi64(e7: i64, e6: i64, e5: i64, e4: i64, e3: i64, e2: i64, e1: i64, e0: i64) -> __m512i {
        // SAFETY: register-only.
        unsafe { _mm512_setr_epi64(e0, e1, e2, e3, e4, e5, e6, e7) }
    }

    /// Qword `i` is `a` where bit `i` of `k` is set, else qword `i` of `src`.
    #[inline(always)]
    pub unsafe fn _mm512_mask_set1_epi64(src: __m512i, k: __mmask8, a: i64) -> __m512i {
        // SAFETY: register-only.
        unsafe { _mm512_mask_blend_epi64(k, src, _mm512_set1_epi64(a)) }
    }

    /// Qword `i` of `b` where bit `i` of `k` is set, else of `a`.
    #[inline(always)]
    pub unsafe fn _mm512_mask_blend_epi64(k: __mmask8, a: __m512i, b: __m512i) -> __m512i {
        let m = from_words(core::array::from_fn(|i| 0u64.wrapping_sub((k as u64 >> i) & 1)));
        // SAFETY: NEON is baseline.
        __m512i(core::array::from_fn(|i| unsafe { vbslq_u64(m.0[i], b.0[i], a.0[i]) }))
    }

    /// Qword `i` is qword `idx[i] & 7` of `a`.
    #[inline(always)]
    pub unsafe fn _mm512_permutexvar_epi64(idx: __m512i, a: __m512i) -> __m512i {
        let (i, a) = (words(idx), words(a));
        vector(core::array::from_fn(|k| a[(i[k] & 7) as usize]))
    }

    /// Qword `i` is qword `idx[i] & 7` of `b` if bit 3 of `idx[i]` is set, else of `a`.
    #[inline(always)]
    pub unsafe fn _mm512_permutex2var_epi64(a: __m512i, idx: __m512i, b: __m512i) -> __m512i {
        let (i, a, b) = (words(idx), words(a), words(b));
        vector(core::array::from_fn(|k| {
            let j = i[k] as usize;
            if j & 8 == 0 { a[j & 7] } else { b[j & 7] }
        }))
    }

    /// Byte `i` is byte `idx[i] & 63` of `a`.
    #[inline(always)]
    pub unsafe fn _mm512_permutexvar_epi8(idx: __m512i, a: __m512i) -> __m512i {
        // SAFETY: NEON is baseline; the reinterprets are between 128-bit vectors.
        unsafe {
            let t = uint8x16x4_t(
                vreinterpretq_u8_u64(a.0[0]),
                vreinterpretq_u8_u64(a.0[1]),
                vreinterpretq_u8_u64(a.0[2]),
                vreinterpretq_u8_u64(a.0[3]),
            );
            let m = vdupq_n_u8(63);
            map(idx, |i| vreinterpretq_u64_u8(vqtbl4q_u8(t, vandq_u8(vreinterpretq_u8_u64(i), m))))
        }
    }

    /// In each 128-bit lane, byte `i` is byte `b[i] & 15` of the lane of `a`, or zero where bit 7 of `b[i]` is set.
    #[inline(always)]
    pub unsafe fn _mm512_shuffle_epi8(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: NEON is baseline. `TBL` gives zero for indices of 16 or more, which `& 0x8F` keeps for bit 7.
        unsafe {
            let m = vdupq_n_u8(0x8F);
            zip(a, b, |a, b| {
                vreinterpretq_u64_u8(vqtbl1q_u8(vreinterpretq_u8_u64(a), vandq_u8(vreinterpretq_u8_u64(b), m)))
            })
        }
    }

    /// The dword shuffle within each 128-bit lane. Only `0x4E` (swap the qwords) is used.
    #[inline(always)]
    pub unsafe fn _mm512_shuffle_epi32<const IMM: i32>(a: __m512i) -> __m512i {
        assert!(IMM == 0x4E, "only the qword swap is provided");
        // SAFETY: NEON is baseline.
        map(a, |v| unsafe { vextq_u64::<1>(v, v) })
    }

    /// Lanes 0, 1 from `a` and 2, 3 from `b`, each picked by two bits of `IMM`.
    #[inline(always)]
    pub unsafe fn _mm512_shuffle_i64x2<const IMM: i32>(a: __m512i, b: __m512i) -> __m512i {
        let s = |k: i32| ((IMM >> (2 * k)) & 3) as usize;
        __m512i([a.0[s(0)], a.0[s(1)], b.0[s(2)], b.0[s(3)]])
    }

    /// The low qwords of each lane of `a` and `b`, interleaved.
    #[inline(always)]
    pub unsafe fn _mm512_unpacklo_epi64(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: NEON is baseline.
        zip(a, b, |a, b| unsafe { vzip1q_u64(a, b) })
    }

    /// The high qwords of each lane of `a` and `b`, interleaved.
    #[inline(always)]
    pub unsafe fn _mm512_unpackhi_epi64(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: NEON is baseline.
        zip(a, b, |a, b| unsafe { vzip2q_u64(a, b) })
    }

    #[inline(always)]
    pub unsafe fn _mm512_castsi512_si256(a: __m512i) -> __m256i {
        __m256i([a.0[0], a.0[1]])
    }

    #[inline(always)]
    pub unsafe fn _mm512_extracti64x4_epi64<const IMM: i32>(a: __m512i) -> __m256i {
        let h = (IMM & 1) as usize * 2;
        __m256i([a.0[h], a.0[h + 1]])
    }

    #[inline(always)]
    pub unsafe fn _mm256_xor_si256(a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: NEON is baseline.
        __m256i(core::array::from_fn(|i| unsafe { veorq_u64(a.0[i], b.0[i]) }))
    }

    #[inline(always)]
    pub unsafe fn _mm256_castsi256_si128(a: __m256i) -> __m128i {
        a.0[0]
    }

    #[inline(always)]
    pub unsafe fn _mm256_extracti128_si256<const IMM: i32>(a: __m256i) -> __m128i {
        a.0[(IMM & 1) as usize]
    }

    #[inline(always)]
    pub unsafe fn _mm_xor_si128(a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: NEON is baseline.
        unsafe { veorq_u64(a, b) }
    }

    // ---- Bitwise ----

    #[inline(always)]
    pub unsafe fn _mm512_xor_si512(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: NEON is baseline.
        zip(a, b, |a, b| unsafe { veorq_u64(a, b) })
    }

    #[inline(always)]
    pub unsafe fn _mm512_or_si512(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: NEON is baseline.
        zip(a, b, |a, b| unsafe { vorrq_u64(a, b) })
    }

    #[inline(always)]
    pub unsafe fn _mm512_and_si512(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: NEON is baseline.
        zip(a, b, |a, b| unsafe { vandq_u64(a, b) })
    }

    /// The bitwise function of `a`, `b`, `c` whose truth table is `IMM`, indexed by `a << 2 | b << 1 | c`.
    #[inline(always)]
    pub unsafe fn _mm512_ternarylogic_epi64<const IMM: i32>(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
        // SAFETY: the module's cfg enables sha3.
        unsafe {
            match IMM & 0xFF {
                // a ^ b ^ c
                0x96 => zip3(a, b, c, |a, b, c| veor3q_u64(a, b, c)),
                // a ^ (!b & c)
                0xD2 => zip3(a, b, c, |a, b, c| vbcaxq_u64(a, c, b)),
                _ => zip3(a, b, c, |a, b, c| {
                    let mut r = vdupq_n_u64(0);
                    for t in 0..8 {
                        if IMM >> t & 1 == 1 {
                            let pick = |x: uint64x2_t, bit: i32| if t >> bit & 1 == 1 { x } else { vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(x))) };
                            r = vorrq_u64(r, vandq_u64(vandq_u64(pick(a, 2), pick(b, 1)), pick(c, 0)));
                        }
                    }
                    r
                }),
            }
        }
    }

    /// Each qword shifted right arithmetically by `IMM`: copies of its top bit come in.
    #[inline(always)]
    pub unsafe fn _mm512_srai_epi64<const IMM: u32>(a: __m512i) -> __m512i {
        // SAFETY: NEON is baseline. `SSHL` by a negative register count shifts right arithmetically.
        unsafe {
            let n = vdupq_n_s64(-(IMM.min(63) as i64));
            map(a, |v| vreinterpretq_u64_s64(vshlq_s64(vreinterpretq_s64_u64(v), n)))
        }
    }

    /// Each 128-bit lane shifted left by `IMM` bytes, zeros shifted in.
    #[inline(always)]
    pub unsafe fn _mm512_bslli_epi128<const IMM: i32>(a: __m512i) -> __m512i {
        // SAFETY: NEON is baseline.
        unsafe {
            let zero = vdupq_n_u64(0);
            match IMM {
                0 => a,
                8 => map(a, |v| vextq_u64::<1>(zero, v)),
                16.. => _mm512_setzero_si512(),
                _ => {
                    let w = words(a);
                    vector(core::array::from_fn(|i| {
                        let lane = (w[i & !1] as u128 | (w[i | 1] as u128) << 64) << (8 * IMM as u32);
                        (lane >> (64 * (i & 1))) as u64
                    }))
                }
            }
        }
    }

    /// Bit `i` is the top bit of qword `i`.
    #[inline(always)]
    pub unsafe fn _mm512_movepi64_mask(a: __m512i) -> __mmask8 {
        words(a).iter().enumerate().fold(0, |m, (i, w)| m | ((w >> 63) as u8) << i)
    }

    /// `a ^ b` in the qwords `k` selects, `src` in the others.
    #[inline(always)]
    pub unsafe fn _mm512_mask_xor_epi64(src: __m512i, k: __mmask8, a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: register-only.
        unsafe { _mm512_mask_blend_epi64(k, src, _mm512_xor_si512(a, b)) }
    }

    /// Each qword shifted left by `IMM`.
    #[inline(always)]
    pub unsafe fn _mm512_slli_epi64<const IMM: u32>(a: __m512i) -> __m512i {
        // SAFETY: NEON is baseline. `USHL` by a register shifts left for positive counts and gives 0 from 64 on.
        unsafe {
            let n = vdupq_n_s64(IMM.min(64) as i64);
            map(a, |v| vshlq_u64(v, n))
        }
    }

    /// Each qword shifted right by `IMM`.
    #[inline(always)]
    pub unsafe fn _mm512_srli_epi64<const IMM: u32>(a: __m512i) -> __m512i {
        // SAFETY: NEON is baseline. `USHL` by a negative register count shifts right.
        unsafe {
            let n = vdupq_n_s64(-(IMM.min(64) as i64));
            map(a, |v| vshlq_u64(v, n))
        }
    }

    /// Each qword rotated left by `IMM`, as one `XAR` (a right rotation of `v ^ 0` by `64 - IMM`).
    #[inline(always)]
    pub unsafe fn _mm512_rol_epi64<const IMM: u32>(a: __m512i) -> __m512i {
        macro_rules! xar {
            ($($n:literal)*) => {
                match IMM % 64 {
                    0 => a,
                    // SAFETY: the module's cfg enables sha3.
                    $($n => map(a, |v| unsafe { vxarq_u64::<{ 64 - $n }>(v, vdupq_n_u64(0)) }),)*
                    _ => unreachable!(),
                }
            };
        }
        xar!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32
             33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63)
    }

    // ---- Carry-less multiplication ----

    /// In each 128-bit lane, the carry-less product of qword `IMM & 1` of `a` and qword `IMM >> 4 & 1` of `b`.
    #[inline(always)]
    pub unsafe fn _mm512_clmulepi64_epi128<const IMM: i32>(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: the module's cfg enables aes (`PMULL`), and the reinterprets are between 128-bit types.
        unsafe {
            match (IMM & 1, IMM >> 4 & 1) {
                (0, 0) => zip(a, b, |a, b| {
                    transmute::<u128, uint64x2_t>(vmull_p64(vgetq_lane_u64::<0>(a), vgetq_lane_u64::<0>(b)))
                }),
                (1, 1) => zip(a, b, |a, b| {
                    transmute::<u128, uint64x2_t>(vmull_high_p64(vreinterpretq_p64_u64(a), vreinterpretq_p64_u64(b)))
                }),
                (1, 0) => zip(a, b, |a, b| {
                    transmute::<u128, uint64x2_t>(vmull_p64(vgetq_lane_u64::<1>(a), vgetq_lane_u64::<0>(b)))
                }),
                _ => zip(a, b, |a, b| {
                    transmute::<u128, uint64x2_t>(vmull_p64(vgetq_lane_u64::<0>(a), vgetq_lane_u64::<1>(b)))
                }),
            }
        }
    }

    // ---- Memory ----

    #[inline(always)]
    pub unsafe fn _mm512_loadu_si512(p: *const __m512i) -> __m512i {
        // SAFETY: the caller keeps the 64 bytes readable.
        unsafe {
            let x = vld1q_u64_x4(p.cast());
            __m512i([x.0, x.1, x.2, x.3])
        }
    }

    #[inline(always)]
    pub unsafe fn _mm512_load_si512(p: *const __m512i) -> __m512i {
        // SAFETY: forwarded to the caller.
        unsafe { _mm512_loadu_si512(p) }
    }

    #[inline(always)]
    pub unsafe fn _mm512_storeu_si512(p: *mut __m512i, a: __m512i) {
        // SAFETY: the caller keeps the 64 bytes writable.
        unsafe { vst1q_u64_x4(p.cast(), uint64x2x4_t(a.0[0], a.0[1], a.0[2], a.0[3])) }
    }

    #[inline(always)]
    pub unsafe fn _mm512_store_si512(p: *mut __m512i, a: __m512i) {
        // SAFETY: forwarded to the caller.
        unsafe { _mm512_storeu_si512(p, a) }
    }

    /// Qword `i` read from `p + 8 i` where bit `i` of `k` is set, else zero; the other qwords are not accessed.
    #[inline(always)]
    pub unsafe fn _mm512_maskz_loadu_epi64(k: __mmask8, p: *const i64) -> __m512i {
        if k == 0xFF {
            // SAFETY: every qword is in the mask, so the caller keeps all 64 bytes readable.
            return unsafe { _mm512_loadu_si512(p.cast()) };
        }
        // SAFETY: only the qwords in the mask are read, which the caller keeps readable.
        vector(core::array::from_fn(|i| if k >> i & 1 == 1 { unsafe { p.add(i).read_unaligned() as u64 } } else { 0 }))
    }

    /// Qword `i` of `a` written to `p + 8 i` where bit `i` of `k` is set; the other qwords are not accessed.
    #[inline(always)]
    pub unsafe fn _mm512_mask_storeu_epi64(p: *mut i64, k: __mmask8, a: __m512i) {
        let w = words(a);
        for (i, &w) in w.iter().enumerate() {
            if k >> i & 1 == 1 {
                // SAFETY: only the qwords in the mask are written, which the caller keeps writable.
                unsafe { p.add(i).write_unaligned(w as i64) };
            }
        }
    }

    /// A hint to bring the line at `p` into L1.
    #[inline(always)]
    pub unsafe fn _mm_prefetch<const STRATEGY: i32>(p: *const i8) {
        // SAFETY: a prefetch never faults, whatever the address.
        unsafe { core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p, options(nostack, preserves_flags, readonly)) }
    }

    // ---- EF's `primitives::simd` helpers ----

    /// Register `i` of `src`: bytes `64 * i..64 * i + 64`, read unaligned.
    #[inline(always)]
    pub fn load<T: Plain>(src: &[T], i: usize) -> __m512i {
        assert!(i < size_of_val(src) / 64);
        // SAFETY: the assert keeps the 64 bytes inside `src`, and any bytes of a `Plain` type are readable.
        unsafe { _mm512_loadu_si512(src.as_ptr().cast::<u8>().add(64 * i).cast()) }
    }

    /// Write `v` over register `i` of `dst`: bytes `64 * i..64 * i + 64`, unaligned.
    #[inline(always)]
    pub fn store<T: Plain>(dst: &mut [T], i: usize, v: __m512i) {
        assert!(i < size_of_val(dst) / 64);
        // SAFETY: the assert keeps the 64 bytes inside `dst`, and any bytes are a valid `Plain` value.
        unsafe { _mm512_storeu_si512(dst.as_mut_ptr().cast::<u8>().add(64 * i).cast(), v) }
    }

    /// The first `n <= 8` words of register `i` of `src`, and zeros after them.
    #[inline(always)]
    pub fn load_prefix<T: Plain>(src: &[T], i: usize, n: usize) -> __m512i {
        let words = size_of_val(src) / 8;
        assert!(n <= 8 && (n == 0 || (n <= words && i <= (words - n) / 8)));
        // SAFETY: the assert keeps the first `n` words inside `src`; the others are not accessed.
        unsafe {
            _mm512_maskz_loadu_epi64(((1u16 << n) - 1) as u8, src.as_ptr().cast::<u8>().wrapping_add(64 * i).cast())
        }
    }

    /// Write the first `n <= 8` words of `v` over register `i` of `dst`, and leave the others as they are.
    #[inline(always)]
    pub fn store_prefix<T: Plain>(dst: &mut [T], i: usize, n: usize, v: __m512i) {
        let words = size_of_val(dst) / 8;
        assert!(n <= 8 && (n == 0 || (n <= words && i <= (words - n) / 8)));
        // SAFETY: the assert keeps the first `n` words inside `dst`; the others are not accessed.
        unsafe {
            _mm512_mask_storeu_epi64(
                dst.as_mut_ptr().cast::<u8>().wrapping_add(64 * i).cast(),
                ((1u16 << n) - 1) as u8,
                v,
            )
        }
    }

    /// The 8x8 transpose of qwords: qword `j` of `out[p]` is qword `p` of `r[j]`.
    #[inline(always)]
    pub fn transpose8(r: [__m512i; 8]) -> [__m512i; 8] {
        // Register `p` of the output is lane `p / 2`, half `p % 2`, of every input: zip pairs of rows per lane.
        // SAFETY: NEON is baseline.
        unsafe {
            core::array::from_fn(|p| {
                let (lane, half) = (p / 2, p % 2);
                __m512i(core::array::from_fn(|k| {
                    let (x, y) = (r[2 * k].0[lane], r[2 * k + 1].0[lane]);
                    if half == 0 { vzip1q_u64(x, y) } else { vzip2q_u64(x, y) }
                }))
            })
        }
    }

    /// The bitwise XOR.
    #[inline(always)]
    pub fn xor(a: __m512i, b: __m512i) -> __m512i {
        // SAFETY: register-only.
        unsafe { _mm512_xor_si512(a, b) }
    }

    // ---- EF's AVX-512 field and bit helpers ----

    /// [`primitives::bits::bit_transpose_64bytes`] in a register.
    #[inline(always)]
    pub fn bit_transpose_64bytes_m512(input: __m512i) -> __m512i {
        let input: [u8; 64] = unsafe { transmute(input) };
        let mut out = [0u8; 64];
        primitives::bits::bit_transpose_64bytes(&input, &mut out);
        // SAFETY: both are 64 plain bytes.
        unsafe { transmute(out) }
    }

    /// `g(spill)` per top nibble of a high word, laid out for the in-lane byte lookup (as EF's `G_SPILL`).
    const G_SPILL: __m512i = {
        let mut words = [0u64; 8];
        let mut n = 0;
        while n < 16 {
            let spill = n ^ (n >> 1) ^ (n >> 3);
            let g = (spill ^ (spill << 1) ^ (spill << 3) ^ (spill << 4)) as u8 as u64;
            let mut lane = 0;
            while lane < 4 {
                words[2 * lane + n / 8] |= g << (8 * (n % 8));
                lane += 1;
            }
            n += 1;
        }
        from_words(words)
    };

    /// Lane-wise base reduction on eight qwords: `lo ^ g(hi) ^ g(spill)` (EF's `reduce_lanes512`).
    #[inline(always)]
    fn reduce_lanes512(lo: __m512i, hi: __m512i) -> __m512i {
        // SAFETY: register-only.
        unsafe {
            let g_spill = _mm512_shuffle_epi8(G_SPILL, _mm512_srli_epi64::<60>(hi));
            let z = _mm512_xor_si512(hi, _mm512_slli_epi64::<1>(hi));
            _mm512_xor_si512(_mm512_ternarylogic_epi64::<0x96>(lo, z, g_spill), _mm512_slli_epi64::<3>(z))
        }
    }

    /// EF's `reduce_halves512`: each 128-bit lane of `even` and `odd` holds an unreduced product's halves.
    #[inline(always)]
    pub fn reduce_halves512(even: __m512i, odd: __m512i) -> __m512i {
        // SAFETY: register-only.
        unsafe { reduce_lanes512(_mm512_unpacklo_epi64(even, odd), _mm512_unpackhi_epi64(even, odd)) }
    }

    /// `x * p` for each 128-bit lane: a one-bit shift across the lane's qwords (EF's `times_x512`).
    #[inline(always)]
    pub fn times_x512(p: __m512i) -> __m512i {
        // SAFETY: NEON is baseline.
        unsafe {
            let z = vdupq_n_u64(0);
            map(p, |v| vorrq_u64(vshlq_n_u64::<1>(v), vextq_u64::<1>(z, vshrq_n_u64::<63>(v))))
        }
    }
}

#[cfg(all(test, any(turbo_neon, turbo_avx2)))]
mod tests {
    use super::*;
    use primitives::test_rng::Rng;

    fn w(a: __m512i) -> [u64; 8] {
        unsafe { core::mem::transmute(a) }
    }

    fn clmul(a: u64, b: u64) -> u128 {
        (0..64).filter(|i| b >> i & 1 == 1).fold(0, |acc, i| acc ^ ((a as u128) << i))
    }

    #[test]
    fn ops_match_their_avx512_definitions() {
        // SAFETY: register-only intrinsics.
        unsafe { ops() }
    }

    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn ops() {
        let mut rng = Rng::new(3);
        for _ in 0..100 {
            let x: [u64; 8] = core::array::from_fn(|_| rng.next_u64());
            let y: [u64; 8] = core::array::from_fn(|_| rng.next_u64());
            let z: [u64; 8] = core::array::from_fn(|_| rng.next_u64());
            let (a, b, c) = (from_words(x), from_words(y), from_words(z));
            let e = |f: &dyn Fn(usize) -> u64| -> [u64; 8] { core::array::from_fn(f) };
            assert_eq!(w(_mm512_ternarylogic_epi64::<0x96>(a, b, c)), e(&|i| x[i] ^ y[i] ^ z[i]));
            assert_eq!(w(_mm512_ternarylogic_epi64::<0xD2>(a, b, c)), e(&|i| x[i] ^ (!y[i] & z[i])));
            assert_eq!(w(_mm512_ternarylogic_epi64::<0xE8>(a, b, c)), e(&|i| (x[i] & y[i]) | (x[i] & z[i]) | (y[i] & z[i])));
            assert_eq!(w(_mm512_rol_epi64::<1>(a)), e(&|i| x[i].rotate_left(1)));
            assert_eq!(w(_mm512_rol_epi64::<44>(a)), e(&|i| x[i].rotate_left(44)));
            assert_eq!(w(_mm512_slli_epi64::<3>(a)), e(&|i| x[i] << 3));
            assert_eq!(w(_mm512_srli_epi64::<60>(a)), e(&|i| x[i] >> 60));
            let lo = w(_mm512_clmulepi64_epi128::<0x00>(a, b));
            let hi = w(_mm512_clmulepi64_epi128::<0x11>(a, b));
            for l in 0..4 {
                let p = clmul(x[2 * l], y[2 * l]);
                assert_eq!([lo[2 * l], lo[2 * l + 1]], [p as u64, (p >> 64) as u64]);
                let p = clmul(x[2 * l + 1], y[2 * l + 1]);
                assert_eq!([hi[2 * l], hi[2 * l + 1]], [p as u64, (p >> 64) as u64]);
            }
            assert_eq!(w(_mm512_unpacklo_epi64(a, b)), e(&|i| if i % 2 == 0 { x[i] } else { y[i - 1] }));
            assert_eq!(w(_mm512_unpackhi_epi64(a, b)), e(&|i| if i % 2 == 0 { x[i + 1] } else { y[i] }));
            assert_eq!(w(_mm512_shuffle_epi32::<0x4E>(a)), e(&|i| x[i ^ 1]));
            assert_eq!(
                w(_mm512_shuffle_i64x2::<0b11_01_10_00>(a, b)),
                [x[0], x[1], x[4], x[5], y[2], y[3], y[6], y[7]]
            );
            let idx = from_words(core::array::from_fn(|i| z[i] & 15));
            assert_eq!(w(_mm512_permutexvar_epi64(idx, a)), e(&|i| x[(z[i] & 7) as usize]));
            assert_eq!(
                w(_mm512_permutex2var_epi64(a, idx, b)),
                e(&|i| if z[i] & 8 == 0 { x[(z[i] & 7) as usize] } else { y[(z[i] & 7) as usize] })
            );
            assert_eq!(w(_mm512_mask_blend_epi64(0xA5, a, b)), e(&|i| if 0xA5 >> i & 1 == 1 { y[i] } else { x[i] }));
            #[cfg(any(turbo_avx2, turbo_neon))]
            {
                let k = (z[0] & 0xFF) as u8;
                assert_eq!(w(_mm512_mask_xor_epi64(c, k, a, b)), e(&|i| if k >> i & 1 == 1 { x[i] ^ y[i] } else { z[i] }));
                assert_eq!(_mm512_movepi64_mask(a), (0..8).fold(0u8, |m, i| m | ((x[i] >> 63) as u8) << i));
                let lane = |v: [u64; 8], l: usize| v[2 * l] as u128 | (v[2 * l + 1] as u128) << 64;
                let s8 = w(_mm512_bslli_epi128::<8>(a));
                let s3 = w(_mm512_bslli_epi128::<3>(a));
                for l in 0..4 {
                    assert_eq!(lane(s8, l), lane(x, l) << 64);
                    assert_eq!(lane(s3, l), lane(x, l) << 24);
                }
            }
            #[cfg(turbo_neon)]
            assert_eq!(w(_mm512_srai_epi64::<63>(a)), e(&|i| ((x[i] as i64) >> 63) as u64));
            #[cfg(turbo_avx2)]
            {
                let k = (z[0] & 0xFF) as u8;
                assert_eq!(w(_mm512_mask_xor_epi64(c, k, a, b)), e(&|i| if k >> i & 1 == 1 { x[i] ^ y[i] } else { z[i] }));
                assert_eq!(_mm512_movepi64_mask(a), (0..8).fold(0u8, |m, i| m | ((x[i] >> 63) as u8) << i));
                let xb: [u8; 64] = core::mem::transmute(x);
                let got: [u8; 64] = core::mem::transmute(_mm512_bslli_epi128::<5>(a));
                assert_eq!(got, core::array::from_fn(|i| if i % 16 < 5 { 0 } else { xb[i - 5] }));
                let mut buf = [0i64; 8];
                _mm512_mask_storeu_epi64(buf.as_mut_ptr(), k, a);
                assert_eq!(buf.map(|v| v as u64), e(&|i| if k >> i & 1 == 1 { x[i] } else { 0 }));
                assert_eq!(w(_mm512_maskz_loadu_epi64(k, x.as_ptr().cast())), e(&|i| if k >> i & 1 == 1 { x[i] } else { 0 }));
            }
            let rows: [__m512i; 8] = core::array::from_fn(|r| from_words(core::array::from_fn(|q| x[r] ^ q as u64)));
            let t = transpose8(rows);
            for (p, t) in t.iter().enumerate() {
                assert_eq!(w(*t), e(&|j| x[j] ^ p as u64));
            }
            let xb: [u8; 64] = unsafe { core::mem::transmute(x) };
            let zb: [u8; 64] = unsafe { core::mem::transmute(z) };
            let pb: [u8; 64] = unsafe { core::mem::transmute(_mm512_permutexvar_epi8(c, a)) };
            assert_eq!(pb, core::array::from_fn(|i| xb[(zb[i] & 63) as usize]));
            let sb: [u8; 64] = unsafe { core::mem::transmute(_mm512_shuffle_epi8(a, c)) };
            assert_eq!(
                sb,
                core::array::from_fn(|i| if zb[i] & 0x80 != 0 { 0 } else { xb[i / 16 * 16 + (zb[i] & 15) as usize] })
            );
            assert_eq!(
                w(times_x512(a)),
                e(&|i| if i % 2 == 0 { x[i] << 1 } else { (x[i] << 1) | (x[i - 1] >> 63) })
            );
        }
    }

    /// `v mod x^64 + x^4 + x^3 + x + 1`, by long division.
    fn reduce64(mut v: u128) -> u64 {
        for i in (64..128).rev() {
            if v >> i & 1 == 1 {
                v ^= 0x1B << (i - 64) | 1 << i;
            }
        }
        v as u64
    }

    #[test]
    fn reduce_halves512_reduces_each_lane_pair() {
        let mut rng = Rng::new(9);
        for _ in 0..1000 {
            let x: [u64; 8] = core::array::from_fn(|_| rng.next_u64());
            let y: [u64; 8] = core::array::from_fn(|_| rng.next_u64());
            // Lane `l`: (lo, hi) of the even product in `x`, of the odd one in `y`.
            let got = w(reduce_halves512(from_words(x), from_words(y)));
            for l in 0..4 {
                let even = (x[2 * l + 1] as u128) << 64 | x[2 * l] as u128;
                let odd = (y[2 * l + 1] as u128) << 64 | y[2 * l] as u128;
                assert_eq!([got[2 * l], got[2 * l + 1]], [reduce64(even), reduce64(odd)]);
            }
        }
    }
}
