//! Standard 24-round Keccak-f[1600] (scalar + 8-way AVX-512 SIMD), Keccak-384
//! (48-byte digest, 104-byte rate, 128-bit BHT QROM collision), and a domain-separated
//! Duplex Sponge Transcript for E256 challenges + multi-threaded AVX-512 PoW grinding.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rayon::prelude::*;

use crate::field::E256;

/// Keccak-384 sponge rate in bytes (13 lanes = 104 bytes; capacity = 96 bytes = 768 bits).
pub const KECCAK384_RATE: usize = 104;
/// Keccak-384 digest length in bytes (6 lanes = 48 bytes = 384 bits -> 128-bit BHT QROM).
pub const DIGEST_BYTES: usize = 48;

pub type Digest384 = [u8; DIGEST_BYTES];

static PERM_COUNTER: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn reset_keccak_count() {
    PERM_COUNTER.store(0, Ordering::Relaxed);
}

#[inline]
pub fn keccak_count() -> u64 {
    PERM_COUNTER.load(Ordering::Relaxed)
}

#[inline]
pub fn add_keccak_count(n: u64) {
    PERM_COUNTER.fetch_add(n, Ordering::Relaxed);
}

pub const RC: [u64; 24] = [
    0x0000_0000_0000_0001, 0x0000_0000_0000_8082, 0x8000_0000_0000_808a, 0x8000_0000_8000_8000,
    0x0000_0000_0000_808b, 0x0000_0000_8000_0001, 0x8000_0000_8000_8081, 0x8000_0000_0000_8009,
    0x0000_0000_0000_008a, 0x0000_0000_0000_0088, 0x0000_0000_8000_8009, 0x0000_0000_8000_000a,
    0x0000_0000_8000_808b, 0x8000_0000_0000_008b, 0x8000_0000_0000_8089, 0x8000_0000_0000_8003,
    0x8000_0000_0000_8002, 0x8000_0000_0000_0080, 0x0000_0000_0000_800a, 0x8000_0000_8000_000a,
    0x8000_0000_8000_8081, 0x8000_0000_0000_8080, 0x0000_0000_8000_0001, 0x8000_0000_8000_8008,
];

/// Raw uncounted standard 24-round Keccak-f[1600] permutation.
#[inline]
pub fn keccak_f1600_raw(s: &mut [u64; 25]) {
    keccak_f1600_rounds_raw(s, 0, 24);
}

/// Run rounds `start..end` of standard 24-round Keccak-f[1600] (used for `depth=12` GKR mid-state!).
#[inline]
pub fn keccak_f1600_rounds_raw(s: &mut [u64; 25], start: usize, end: usize) {
    for &rc in &RC[start..end] {
        // Theta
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

        // Rho + Pi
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

        // Chi
        for row in 0..5 {
            let r = row * 5;
            s[r] = b[r] ^ ((!b[r + 1]) & b[r + 2]);
            s[r + 1] = b[r + 1] ^ ((!b[r + 2]) & b[r + 3]);
            s[r + 2] = b[r + 2] ^ ((!b[r + 3]) & b[r + 4]);
            s[r + 3] = b[r + 3] ^ ((!b[r + 4]) & b[r]);
            s[r + 4] = b[r + 4] ^ ((!b[r]) & b[r + 1]);
        }

        // Iota
        s[0] ^= rc;
    }
}

/// Standard counted 24-round Keccak-f[1600] permutation.
#[inline]
pub fn keccak_f1600(s: &mut [u64; 25]) {
    PERM_COUNTER.fetch_add(1, Ordering::Relaxed);
    keccak_f1600_raw(s);
}

/// 8-way AVX-512 batched standard 24-round Keccak-f[1600] operating on 25 transposed `__m512i` lanes
/// (each lane holds 8 independent 64-bit words from 8 parallel permutations).
/// Uses native AVX-512 `vprolq` (`_mm512_rol_epi64`) and `vpternlogq` (`_mm512_ternarylogic_epi64`)!
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline]
pub fn keccak_f1600_x8_transposed(s: &mut [core::arch::x86_64::__m512i; 25]) {
    use core::arch::x86_64::{
        _mm512_rol_epi64, _mm512_set1_epi64, _mm512_ternarylogic_epi64, _mm512_xor_si512,
    };
    unsafe {
        for &rc in &RC {
            // Theta: 5-input XOR via two 3-input vpternlogq (imm8 = 0x96 = a ^ b ^ c)
            let c0 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(s[0], s[5], s[10], 0x96),
                s[15],
                s[20],
                0x96,
            );
            let c1 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(s[1], s[6], s[11], 0x96),
                s[16],
                s[21],
                0x96,
            );
            let c2 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(s[2], s[7], s[12], 0x96),
                s[17],
                s[22],
                0x96,
            );
            let c3 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(s[3], s[8], s[13], 0x96),
                s[18],
                s[23],
                0x96,
            );
            let c4 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(s[4], s[9], s[14], 0x96),
                s[19],
                s[24],
                0x96,
            );

            let d0 = _mm512_xor_si512(c4, _mm512_rol_epi64::<1>(c1));
            let d1 = _mm512_xor_si512(c0, _mm512_rol_epi64::<1>(c2));
            let d2 = _mm512_xor_si512(c1, _mm512_rol_epi64::<1>(c3));
            let d3 = _mm512_xor_si512(c2, _mm512_rol_epi64::<1>(c4));
            let d4 = _mm512_xor_si512(c3, _mm512_rol_epi64::<1>(c0));

            s[0] = _mm512_xor_si512(s[0], d0);
            s[5] = _mm512_xor_si512(s[5], d0);
            s[10] = _mm512_xor_si512(s[10], d0);
            s[15] = _mm512_xor_si512(s[15], d0);
            s[20] = _mm512_xor_si512(s[20], d0);

            s[1] = _mm512_xor_si512(s[1], d1);
            s[6] = _mm512_xor_si512(s[6], d1);
            s[11] = _mm512_xor_si512(s[11], d1);
            s[16] = _mm512_xor_si512(s[16], d1);
            s[21] = _mm512_xor_si512(s[21], d1);

            s[2] = _mm512_xor_si512(s[2], d2);
            s[7] = _mm512_xor_si512(s[7], d2);
            s[12] = _mm512_xor_si512(s[12], d2);
            s[17] = _mm512_xor_si512(s[17], d2);
            s[22] = _mm512_xor_si512(s[22], d2);

            s[3] = _mm512_xor_si512(s[3], d3);
            s[8] = _mm512_xor_si512(s[8], d3);
            s[13] = _mm512_xor_si512(s[13], d3);
            s[18] = _mm512_xor_si512(s[18], d3);
            s[23] = _mm512_xor_si512(s[23], d3);

            s[4] = _mm512_xor_si512(s[4], d4);
            s[9] = _mm512_xor_si512(s[9], d4);
            s[14] = _mm512_xor_si512(s[14], d4);
            s[19] = _mm512_xor_si512(s[19], d4);
            s[24] = _mm512_xor_si512(s[24], d4);

            // Rho + Pi
            let mut b = *s;
            b[0] = s[0];
            b[10] = _mm512_rol_epi64::<1>(s[1]);
            b[20] = _mm512_rol_epi64::<62>(s[2]);
            b[5] = _mm512_rol_epi64::<28>(s[3]);
            b[15] = _mm512_rol_epi64::<27>(s[4]);
            b[16] = _mm512_rol_epi64::<36>(s[5]);
            b[1] = _mm512_rol_epi64::<44>(s[6]);
            b[11] = _mm512_rol_epi64::<6>(s[7]);
            b[21] = _mm512_rol_epi64::<55>(s[8]);
            b[6] = _mm512_rol_epi64::<20>(s[9]);
            b[7] = _mm512_rol_epi64::<3>(s[10]);
            b[17] = _mm512_rol_epi64::<10>(s[11]);
            b[2] = _mm512_rol_epi64::<43>(s[12]);
            b[12] = _mm512_rol_epi64::<25>(s[13]);
            b[22] = _mm512_rol_epi64::<39>(s[14]);
            b[23] = _mm512_rol_epi64::<41>(s[15]);
            b[8] = _mm512_rol_epi64::<45>(s[16]);
            b[18] = _mm512_rol_epi64::<15>(s[17]);
            b[3] = _mm512_rol_epi64::<21>(s[18]);
            b[13] = _mm512_rol_epi64::<8>(s[19]);
            b[14] = _mm512_rol_epi64::<18>(s[20]);
            b[24] = _mm512_rol_epi64::<2>(s[21]);
            b[9] = _mm512_rol_epi64::<61>(s[22]);
            b[19] = _mm512_rol_epi64::<56>(s[23]);
            b[4] = _mm512_rol_epi64::<14>(s[24]);

            // Chi: a ^ ((!b) & c) = vpternlogq(a, b, c, 0xD2)!
            for row in 0..5 {
                let r = row * 5;
                s[r] = _mm512_ternarylogic_epi64(b[r], b[r + 1], b[r + 2], 0xD2);
                s[r + 1] = _mm512_ternarylogic_epi64(b[r + 1], b[r + 2], b[r + 3], 0xD2);
                s[r + 2] = _mm512_ternarylogic_epi64(b[r + 2], b[r + 3], b[r + 4], 0xD2);
                s[r + 3] = _mm512_ternarylogic_epi64(b[r + 3], b[r + 4], b[r], 0xD2);
                s[r + 4] = _mm512_ternarylogic_epi64(b[r + 4], b[r], b[r + 1], 0xD2);
            }

            // Iota
            s[0] = _mm512_xor_si512(s[0], _mm512_set1_epi64(rc as i64));
        }
    }
}

/// Lane-aligned Keccak-384 Merkle compression domain/pad constant for lane 12:
/// `block[96] = 0x01` (internal-node domain tag), `block[97] = 0x01` (Keccak pad), `block[103] = 0x80`.
/// Leaves `left` cleanly in `lanes 0..6` and `right` cleanly in `lanes 6..12` (zero byte shifts!),
/// while `hash_leaf_384` appends `0x00` before `0x01` pad (100% prefix-free domain separation!).
pub const COMPRESS_384_PAD_LANE12: u64 = 0x8000_0000_0000_0101;

/// 8-way batched Keccak-384 Merkle internal-node compression (exact 1 AVX-512 Keccak-f[1600]x8!).
#[inline]
pub fn compress_384_x8_raw(lefts: &[Digest384; 8], rights: &[Digest384; 8]) -> [Digest384; 8] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use core::arch::x86_64::{
            __m512i, _mm512_loadu_si512, _mm512_set1_epi64, _mm512_setzero_si512,
            _mm512_storeu_si512,
        };
        let mut blocks = [[0u64; 8]; 12];
        for lane_idx in 0..8 {
            for w in 0..6 {
                blocks[w][lane_idx] =
                    u64::from_le_bytes(lefts[lane_idx][w * 8..(w + 1) * 8].try_into().unwrap());
                blocks[6 + w][lane_idx] =
                    u64::from_le_bytes(rights[lane_idx][w * 8..(w + 1) * 8].try_into().unwrap());
            }
        }
        let mut s = [_mm512_setzero_si512(); 25];
        for w in 0..12 {
            s[w] = _mm512_loadu_si512(blocks[w].as_ptr() as *const __m512i);
        }
        s[12] = _mm512_set1_epi64(COMPRESS_384_PAD_LANE12 as i64);
        keccak_f1600_x8_transposed(&mut s);
        let mut out_words = [[0u64; 8]; 6];
        for w in 0..6 {
            _mm512_storeu_si512(out_words[w].as_mut_ptr() as *mut __m512i, s[w]);
        }
        let mut out = [[0u8; DIGEST_BYTES]; 8];
        for lane_idx in 0..8 {
            for w in 0..6 {
                out[lane_idx][w * 8..(w + 1) * 8]
                    .copy_from_slice(&out_words[w][lane_idx].to_le_bytes());
            }
        }
        out
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        let mut out = [[0u8; DIGEST_BYTES]; 8];
        for i in 0..8 {
            out[i] = compress_384_raw(&lefts[i], &rights[i]);
        }
        out
    }
}

/// 8-way batched Keccak-384 Merkle leaf hashing (`payload || 0x00`, prefix-free vs `compress_384`!).
/// Returns `(digests, total_perms)`.
#[inline]
pub fn hash_leaf_384_x8_raw(payloads: &[&[u8]; 8]) -> ([Digest384; 8], u64) {
    let stride = payloads[0].len();
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use core::arch::x86_64::{
            __m512i, _mm512_loadu_si512, _mm512_setzero_si512, _mm512_storeu_si512, _mm512_xor_si512,
        };
        let mut s = [_mm512_setzero_si512(); 25];
        let total_len = stride + 1; // payload + 0x00 trailing domain byte
        let full_blocks = total_len / KECCAK384_RATE;
        let mut perms = 0u64;

        let mut bufs = [[0u8; KECCAK384_RATE]; 8];
        let mut offset = 0usize;

        for _ in 0..full_blocks {
            let mut words = [[0u64; 8]; 13];
            for k in 0..8 {
                let take = (stride.saturating_sub(offset)).min(KECCAK384_RATE);
                bufs[k][..take].copy_from_slice(&payloads[k][offset..offset + take]);
                if take < KECCAK384_RATE {
                    // Exact boundary: trailing 0x00 domain byte fills the final byte of this block!
                    bufs[k][take] = 0x00;
                }
                for w in 0..13 {
                    words[w][k] =
                        u64::from_le_bytes(bufs[k][w * 8..(w + 1) * 8].try_into().unwrap());
                }
            }
            offset += KECCAK384_RATE;
            for w in 0..13 {
                let v = _mm512_loadu_si512(words[w].as_ptr() as *const __m512i);
                s[w] = _mm512_xor_si512(s[w], v);
            }
            keccak_f1600_x8_transposed(&mut s);
            perms += 8;
        }

        // Final padded block
        let mut words = [[0u64; 8]; 13];
        for k in 0..8 {
            bufs[k] = [0u8; KECCAK384_RATE];
            let pos = if offset <= stride {
                let rem = stride - offset;
                bufs[k][..rem].copy_from_slice(&payloads[k][offset..]);
                bufs[k][rem] = 0x00; // trailing domain tag
                rem + 1
            } else {
                // `0x00` domain tag was already absorbed in the last full block
                0
            };
            bufs[k][pos] ^= 0x01;
            bufs[k][KECCAK384_RATE - 1] ^= 0x80;
            for w in 0..13 {
                words[w][k] = u64::from_le_bytes(bufs[k][w * 8..(w + 1) * 8].try_into().unwrap());
            }
        }
        for w in 0..13 {
            let v = _mm512_loadu_si512(words[w].as_ptr() as *const __m512i);
            s[w] = _mm512_xor_si512(s[w], v);
        }
        keccak_f1600_x8_transposed(&mut s);
        perms += 8;

        let mut out_words = [[0u64; 8]; 6];
        for w in 0..6 {
            _mm512_storeu_si512(out_words[w].as_mut_ptr() as *mut __m512i, s[w]);
        }
        let mut out = [[0u8; DIGEST_BYTES]; 8];
        for k in 0..8 {
            for w in 0..6 {
                out[k][w * 8..(w + 1) * 8].copy_from_slice(&out_words[w][k].to_le_bytes());
            }
        }
        (out, perms)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        let _ = stride;
        let mut out = [[0u8; DIGEST_BYTES]; 8];
        let mut perms = 0u64;
        for i in 0..8 {
            let (d, p) = hash_leaf_384_raw(payloads[i]);
            out[i] = d;
            perms += p;
        }
        (out, perms)
    }
}

/// Zero-copy, zero-transpose 8-way AVX-512 Keccak-384 Merkle leaf hashing DIRECTLY from
/// lane-major `enc[lane * lane_stride + col_base .. col_base + 8]` (`K = u64` elements)!
/// Bit-exact with `hash_leaf_384_x8_raw` on the `8` transposed `lanes * 8`-byte columns,
/// eliminating ALL `bufs` byte copies and `words` transposes!
#[inline]
pub fn hash_leaf_384_x8_from_lanes_k(
    enc: &[crate::field::K],
    lanes: usize,
    lane_stride: usize,
    col_base: usize,
) -> ([Digest384; 8], u64) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use core::arch::x86_64::{
            __m512i, _mm512_loadu_si512, _mm512_set1_epi64, _mm512_setzero_si512,
            _mm512_storeu_si512, _mm512_xor_si512,
        };
        let mut s = [_mm512_setzero_si512(); 25];
        let base_ptr = enc.as_ptr().add(col_base) as *const u64;
        let full_blocks = lanes / 13;
        let rem_words = lanes % 13;
        let mut perms = 0u64;

        let mut lane_idx = 0usize;
        for _ in 0..full_blocks {
            for w in 0..13 {
                let v = _mm512_loadu_si512(base_ptr.add((lane_idx + w) * lane_stride) as *const __m512i);
                s[w] = _mm512_xor_si512(s[w], v);
            }
            keccak_f1600_x8_transposed(&mut s);
            lane_idx += 13;
            perms += 8;
        }

        // Final padded block: `rem_words <= 12`, so `0x00` domain byte + `0x01` pad + `0x80` pad
        // ALWAYS fit cleanly in ONE single 13-word rate block!
        for w in 0..rem_words {
            let v = _mm512_loadu_si512(base_ptr.add((lane_idx + w) * lane_stride) as *const __m512i);
            s[w] = _mm512_xor_si512(s[w], v);
        }
        s[rem_words] = _mm512_xor_si512(s[rem_words], _mm512_set1_epi64(0x0000_0000_0000_0100u64 as i64));
        s[12] = _mm512_xor_si512(s[12], _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64));
        keccak_f1600_x8_transposed(&mut s);
        perms += 8;

        let mut out_words = [[0u64; 8]; 6];
        for w in 0..6 {
            _mm512_storeu_si512(out_words[w].as_mut_ptr() as *mut __m512i, s[w]);
        }
        let mut out = [[0u8; DIGEST_BYTES]; 8];
        for k in 0..8 {
            for w in 0..6 {
                out[k][w * 8..(w + 1) * 8].copy_from_slice(&out_words[w][k].to_le_bytes());
            }
        }
        (out, perms)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        let mut cw = vec![crate::field::K::ZERO; 8 * lanes];
        for lane in 0..lanes {
            let off = lane * lane_stride + col_base;
            for k in 0..8 {
                cw[k * lanes + lane] = enc[off + k];
            }
        }
        let raw = crate::field::k_slice_as_le_bytes(&cw);
        let leaf_stride = lanes * 8;
        let refs: [&[u8]; 8] =
            core::array::from_fn(|k| &raw[k * leaf_stride..(k + 1) * leaf_stride]);
        hash_leaf_384_x8_raw(&refs)
    }
}

/// Fused single-read lane-major `Keccak-384` x8 leaf hasher + AVX-512 8×8 `u64` transpose into `tmp`
/// (`8 * lanes` `K`s): reads the 64 strided `16 MiB` streams of `enc` ONCE instead of twice!
#[inline]
pub fn hash_and_transpose_leaf_384_x8_from_lanes_k(
    enc: &[crate::field::K],
    lanes: usize,
    lane_stride: usize,
    col_base: usize,
    tmp: &mut [crate::field::K],
) -> ([Digest384; 8], u64) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if lanes % 8 == 0 && lanes <= 64 {
        unsafe {
            use core::arch::x86_64::*;
            let base_ptr = enc.as_ptr().add(col_base) as *const u64;
            let tp = tmp.as_mut_ptr() as *mut u64;
            let mut zbuf = [_mm512_setzero_si512(); 64];
            for l in 0..lanes {
                zbuf[l] = _mm512_loadu_si512(base_ptr.add(l * lane_stride).cast());
            }

            // 1. Absorb into 8-way Keccak-384 directly from L1d-hot `zbuf`!
            let mut s = [_mm512_setzero_si512(); 25];
            let full_blocks = lanes / 13;
            let rem_words = lanes % 13;
            let mut perms = 0u64;
            let mut lane_idx = 0usize;
            for _ in 0..full_blocks {
                for w in 0..13 {
                    s[w] = _mm512_xor_si512(s[w], zbuf[lane_idx + w]);
                }
                keccak_f1600_x8_transposed(&mut s);
                lane_idx += 13;
                perms += 8;
            }
            for w in 0..rem_words {
                s[w] = _mm512_xor_si512(s[w], zbuf[lane_idx + w]);
            }
            s[rem_words] =
                _mm512_xor_si512(s[rem_words], _mm512_set1_epi64(0x0000_0000_0000_0100u64 as i64));
            s[12] = _mm512_xor_si512(s[12], _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64));
            keccak_f1600_x8_transposed(&mut s);
            perms += 8;

            let mut out_words = [[0u64; 8]; 6];
            for w in 0..6 {
                _mm512_storeu_si512(out_words[w].as_mut_ptr() as *mut __m512i, s[w]);
            }
            let mut out = [[0u8; DIGEST_BYTES]; 8];
            for k in 0..8 {
                for w in 0..6 {
                    out[k][w * 8..(w + 1) * 8].copy_from_slice(&out_words[w][k].to_le_bytes());
                }
            }

            // 2. AVX-512 8×8 `u64` transpose from the EXACT SAME L1d-hot `zbuf`:
            //    stream directly via non-temporal `_mm512_stream_si512` when 64-byte aligned (zero `tmp` copy!).
            let aligned = ((tp as usize) & 63) == 0;
            let mut lb = 0usize;
            while lb < lanes {
                let (r0, r1, r2, r3, r4, r5, r6, r7) = (
                    zbuf[lb],
                    zbuf[lb + 1],
                    zbuf[lb + 2],
                    zbuf[lb + 3],
                    zbuf[lb + 4],
                    zbuf[lb + 5],
                    zbuf[lb + 6],
                    zbuf[lb + 7],
                );
                let t0 = _mm512_unpacklo_epi64(r0, r1);
                let t1 = _mm512_unpackhi_epi64(r0, r1);
                let t2 = _mm512_unpacklo_epi64(r2, r3);
                let t3 = _mm512_unpackhi_epi64(r2, r3);
                let t4 = _mm512_unpacklo_epi64(r4, r5);
                let t5 = _mm512_unpackhi_epi64(r4, r5);
                let t6 = _mm512_unpacklo_epi64(r6, r7);
                let t7 = _mm512_unpackhi_epi64(r6, r7);

                let u0 = _mm512_shuffle_i64x2::<0b10_00_10_00>(t0, t2);
                let u1 = _mm512_shuffle_i64x2::<0b10_00_10_00>(t1, t3);
                let u2 = _mm512_shuffle_i64x2::<0b11_01_11_01>(t0, t2);
                let u3 = _mm512_shuffle_i64x2::<0b11_01_11_01>(t1, t3);
                let u4 = _mm512_shuffle_i64x2::<0b10_00_10_00>(t4, t6);
                let u5 = _mm512_shuffle_i64x2::<0b10_00_10_00>(t5, t7);
                let u6 = _mm512_shuffle_i64x2::<0b11_01_11_01>(t4, t6);
                let u7 = _mm512_shuffle_i64x2::<0b11_01_11_01>(t5, t7);

                let v0 = _mm512_shuffle_i64x2::<0b10_00_10_00>(u0, u4);
                let v1 = _mm512_shuffle_i64x2::<0b10_00_10_00>(u1, u5);
                let v2 = _mm512_shuffle_i64x2::<0b10_00_10_00>(u2, u6);
                let v3 = _mm512_shuffle_i64x2::<0b10_00_10_00>(u3, u7);
                let v4 = _mm512_shuffle_i64x2::<0b11_01_11_01>(u0, u4);
                let v5 = _mm512_shuffle_i64x2::<0b11_01_11_01>(u1, u5);
                let v6 = _mm512_shuffle_i64x2::<0b11_01_11_01>(u2, u6);
                let v7 = _mm512_shuffle_i64x2::<0b11_01_11_01>(u3, u7);

                if aligned {
                    _mm512_stream_si512(tp.add(lb).cast(), v0);
                    _mm512_stream_si512(tp.add(lanes + lb).cast(), v1);
                    _mm512_stream_si512(tp.add(2 * lanes + lb).cast(), v2);
                    _mm512_stream_si512(tp.add(3 * lanes + lb).cast(), v3);
                    _mm512_stream_si512(tp.add(4 * lanes + lb).cast(), v4);
                    _mm512_stream_si512(tp.add(5 * lanes + lb).cast(), v5);
                    _mm512_stream_si512(tp.add(6 * lanes + lb).cast(), v6);
                    _mm512_stream_si512(tp.add(7 * lanes + lb).cast(), v7);
                } else {
                    _mm512_storeu_si512(tp.add(lb).cast(), v0);
                    _mm512_storeu_si512(tp.add(lanes + lb).cast(), v1);
                    _mm512_storeu_si512(tp.add(2 * lanes + lb).cast(), v2);
                    _mm512_storeu_si512(tp.add(3 * lanes + lb).cast(), v3);
                    _mm512_storeu_si512(tp.add(4 * lanes + lb).cast(), v4);
                    _mm512_storeu_si512(tp.add(5 * lanes + lb).cast(), v5);
                    _mm512_storeu_si512(tp.add(6 * lanes + lb).cast(), v6);
                    _mm512_storeu_si512(tp.add(7 * lanes + lb).cast(), v7);
                }
                lb += 8;
            }
            return (out, perms);
        }
    }
    for lane in 0..lanes {
        let off = lane * lane_stride + col_base;
        let src = &enc[off..off + 8];
        for k in 0..8 {
            tmp[k * lanes + lane] = src[k];
        }
    }
    hash_leaf_384_x8_from_lanes_k(enc, lanes, lane_stride, col_base)
}

/// Core sponge for Keccak-384 (`domain_byte = 0x01`) or FIPS-202 SHA3-384 (`domain_byte = 0x06`).
fn sponge_384(data: &[u8], domain_byte: u8) -> Digest384 {
    let mut state = [0u64; 25];
    let mut chunks = data.chunks_exact(KECCAK384_RATE);
    for chunk in &mut chunks {
        for i in 0..13 {
            let word = u64::from_le_bytes(chunk[i * 8..(i + 1) * 8].try_into().unwrap());
            state[i] ^= word;
        }
        keccak_f1600(&mut state);
    }
    let rem = chunks.remainder();
    let mut block = [0u8; KECCAK384_RATE];
    block[..rem.len()].copy_from_slice(rem);
    block[rem.len()] ^= domain_byte;
    block[KECCAK384_RATE - 1] ^= 0x80;
    for i in 0..13 {
        let word = u64::from_le_bytes(block[i * 8..(i + 1) * 8].try_into().unwrap());
        state[i] ^= word;
    }
    keccak_f1600(&mut state);
    let mut out = [0u8; DIGEST_BYTES];
    for i in 0..6 {
        out[i * 8..(i + 1) * 8].copy_from_slice(&state[i].to_le_bytes());
    }
    out
}

/// Ethereum-style Keccak-384 (`0x01` pad, 104-byte rate, 48-byte digest).
#[inline]
pub fn keccak384(data: &[u8]) -> Digest384 {
    sponge_384(data, 0x01)
}

/// FIPS-202 SHA3-384 (`0x06` pad) — used for NIST test-vector verification.
#[inline]
pub fn sha3_384(data: &[u8]) -> Digest384 {
    sponge_384(data, 0x06)
}

/// Raw uncounted single-permutation lane-aligned 2-to-1 Merkle internal node compression
/// (`left || right || 0x01`, standard 24-round Keccak-f[1600]).
#[inline]
pub fn compress_384_raw(left: &Digest384, right: &Digest384) -> Digest384 {
    let mut state = [0u64; 25];
    for i in 0..6 {
        state[i] = u64::from_le_bytes(left[i * 8..(i + 1) * 8].try_into().unwrap());
        state[6 + i] = u64::from_le_bytes(right[i * 8..(i + 1) * 8].try_into().unwrap());
    }
    state[12] = COMPRESS_384_PAD_LANE12;
    keccak_f1600_raw(&mut state);
    let mut out = [0u8; DIGEST_BYTES];
    for i in 0..6 {
        out[i * 8..(i + 1) * 8].copy_from_slice(&state[i].to_le_bytes());
    }
    out
}

#[inline]
pub fn compress_384(left: &Digest384, right: &Digest384) -> Digest384 {
    add_keccak_count(1);
    compress_384_raw(left, right)
}

/// Raw uncounted domain-separated Merkle leaf hash (`payload || 0x00`), returning `(digest, perms)`.
#[inline]
pub fn hash_leaf_384_raw(payload: &[u8]) -> (Digest384, u64) {
    let mut state = [0u64; 25];
    let mut buf = [0u8; KECCAK384_RATE];
    let mut pos = 0usize;
    let mut offset = 0usize;
    let mut perms = 0u64;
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
            perms += 1;
            buf = [0u8; KECCAK384_RATE];
            pos = 0;
        }
    }
    // Append trailing 0x00 domain tag (prefix-free vs compress_384's trailing 0x01!)
    buf[pos] = 0x00;
    pos += 1;
    if pos == KECCAK384_RATE {
        for i in 0..13 {
            state[i] ^= u64::from_le_bytes(buf[i * 8..(i + 1) * 8].try_into().unwrap());
        }
        keccak_f1600_raw(&mut state);
        perms += 1;
        buf = [0u8; KECCAK384_RATE];
        pos = 0;
    }
    buf[pos] ^= 0x01;
    buf[KECCAK384_RATE - 1] ^= 0x80;
    for i in 0..13 {
        state[i] ^= u64::from_le_bytes(buf[i * 8..(i + 1) * 8].try_into().unwrap());
    }
    keccak_f1600_raw(&mut state);
    perms += 1;
    let mut out = [0u8; DIGEST_BYTES];
    for i in 0..6 {
        out[i * 8..(i + 1) * 8].copy_from_slice(&state[i].to_le_bytes());
    }
    (out, perms)
}

#[inline]
pub fn hash_leaf_384(payload: &[u8]) -> Digest384 {
    let (out, perms) = hash_leaf_384_raw(payload);
    add_keccak_count(perms);
    out
}

/// Keccak-384 Duplex Sponge Fiat-Shamir Transcript (768-bit capacity!).
#[derive(Clone)]
pub struct Transcript {
    state: [u64; 25],
    buf: [u8; KECCAK384_RATE],
    pos: usize,
}

impl Transcript {
    pub fn new(domain_sep: &[u8]) -> Self {
        let mut t = Self {
            state: [0u64; 25],
            buf: [0u8; KECCAK384_RATE],
            pos: 0,
        };
        t.absorb_bytes(domain_sep);
        t.permute();
        t
    }

    #[inline]
    fn permute(&mut self) {
        self.buf[self.pos] ^= 0x01;
        self.buf[KECCAK384_RATE - 1] ^= 0x80;
        for i in 0..13 {
            self.state[i] ^= u64::from_le_bytes(self.buf[i * 8..(i + 1) * 8].try_into().unwrap());
        }
        keccak_f1600(&mut self.state);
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
                    self.state[i] ^=
                        u64::from_le_bytes(self.buf[i * 8..(i + 1) * 8].try_into().unwrap());
                }
                keccak_f1600(&mut self.state);
                self.buf = [0u8; KECCAK384_RATE];
                self.pos = 0;
            }
        }
    }

    pub fn absorb_digest(&mut self, d: &Digest384) {
        self.absorb_bytes(d);
    }

    pub fn absorb_e256(&mut self, v: E256) {
        self.absorb_bytes(&v.to_le_bytes());
    }

    pub fn absorb_u64(&mut self, v: u64) {
        self.absorb_bytes(&v.to_le_bytes());
    }

    pub fn challenge_e256(&mut self) -> E256 {
        self.permute();
        E256::from_limbs([self.state[0], self.state[1], self.state[2], self.state[3]])
    }

    pub fn challenge_indices(&mut self, domain_size: usize, count: usize) -> Vec<usize> {
        assert!(domain_size.is_power_of_two());
        let mask = (domain_size - 1) as u64;
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            self.permute();
            for lane in 0..13 {
                if out.len() == count {
                    break;
                }
                let w = self.state[lane];
                out.push((w & mask) as usize);
                if out.len() < count {
                    out.push(((w >> 32) & mask) as usize);
                }
            }
        }
        out
    }

    /// Unbiased rejection-sampled indices in `0..domain_size` for arbitrary (possibly non-power-of-two)
    /// domains such as Factor-641 Binary FRS folded block counts (`N / s`).
    /// Falls back identically to `challenge_indices` when `domain_size` is a power of two.
    pub fn challenge_indices_mod(&mut self, domain_size: usize, count: usize) -> Vec<usize> {
        assert!(domain_size >= 2);
        if domain_size.is_power_of_two() {
            return self.challenge_indices(domain_size, count);
        }
        let mask = (domain_size.next_power_of_two() - 1) as u64;
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            self.permute();
            for lane in 0..13 {
                if out.len() == count {
                    break;
                }
                let w = self.state[lane];
                let c0 = (w & mask) as usize;
                if c0 < domain_size {
                    out.push(c0);
                }
                if out.len() < count {
                    let c1 = ((w >> 32) & mask) as usize;
                    if c1 < domain_size {
                        out.push(c1);
                    }
                }
            }
        }
        out
    }

    /// Find PoW nonce `n` such that absorbing `n` and permuting leaves low `bits` of lane 0 zero.
    /// Uses 8-way AVX-512 Keccak-f[1600] across all Rayon worker threads!
    pub fn grind(&mut self, bits: u32) -> u64 {
        if bits == 0 {
            return 0;
        }
        assert!(bits <= 32);
        let mask = (1u64 << bits) - 1;
        if self.pos > 0 {
            self.permute();
        }
        let base_state = self.state;

        if bits < 12 {
            let mut nonce = 0u64;
            loop {
                let mut s = base_state;
                s[0] ^= nonce;
                s[1] ^= 0x01;
                s[12] ^= 0x8000_0000_0000_0000;
                keccak_f1600(&mut s);
                if (s[0] & mask) == 0 {
                    self.state = s;
                    return nonce;
                }
                nonce += 1;
            }
        }

        let found = AtomicBool::new(false);
        let winning_nonce = AtomicU64::new(u64::MAX);
        let n_workers = rayon::current_num_threads().max(1);

        (0..n_workers).into_par_iter().for_each(|tid| {
            let mut local_perms = 0u64;
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
            unsafe {
                use core::arch::x86_64::{
                    __m512i, _mm512_loadu_si512, _mm512_set1_epi64, _mm512_storeu_si512,
                    _mm512_xor_si512,
                };
                let mut base_vec = [_mm512_set1_epi64(0); 25];
                for i in 0..25 {
                    let mut v = base_state[i];
                    if i == 1 {
                        v ^= 0x01;
                    } else if i == 12 {
                        v ^= 0x8000_0000_0000_0000;
                    }
                    base_vec[i] = _mm512_set1_epi64(v as i64);
                }
                let mut batch = tid as u64;
                let step = n_workers as u64;
                let mut iter = 0u32;
                loop {
                    if (iter & 0x7f) == 0 && found.load(Ordering::Relaxed) {
                        break;
                    }
                    let base_nonce = batch * 8;
                    let nonces = [
                        base_nonce,
                        base_nonce + 1,
                        base_nonce + 2,
                        base_nonce + 3,
                        base_nonce + 4,
                        base_nonce + 5,
                        base_nonce + 6,
                        base_nonce + 7,
                    ];
                    let mut s = base_vec;
                    let nv = _mm512_loadu_si512(nonces.as_ptr() as *const __m512i);
                    s[0] = _mm512_xor_si512(s[0], nv);
                    keccak_f1600_x8_transposed(&mut s);
                    local_perms += 8;
                    let mut out0 = [0u64; 8];
                    _mm512_storeu_si512(out0.as_mut_ptr() as *mut __m512i, s[0]);
                    for k in 0..8 {
                        if (out0[k] & mask) == 0 {
                            winning_nonce.fetch_min(nonces[k], Ordering::Relaxed);
                            found.store(true, Ordering::Relaxed);
                            add_keccak_count(local_perms);
                            return;
                        }
                    }
                    batch += step;
                    iter = iter.wrapping_add(1);
                }
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
            {
                let mut nonce = tid as u64;
                let step = n_workers as u64;
                let mut iter = 0u32;
                loop {
                    if (iter & 0x3ff) == 0 && found.load(Ordering::Relaxed) {
                        break;
                    }
                    let mut s = base_state;
                    s[0] ^= nonce;
                    s[1] ^= 0x01;
                    s[12] ^= 0x8000_0000_0000_0000;
                    keccak_f1600_raw(&mut s);
                    local_perms += 1;
                    if (s[0] & mask) == 0 {
                        winning_nonce.fetch_min(nonce, Ordering::Relaxed);
                        found.store(true, Ordering::Relaxed);
                        break;
                    }
                    nonce += step;
                    iter = iter.wrapping_add(1);
                }
            }
            add_keccak_count(local_perms);
        });

        let nonce = winning_nonce.load(Ordering::Relaxed);
        let mut s = base_state;
        s[0] ^= nonce;
        s[1] ^= 0x01;
        s[12] ^= 0x8000_0000_0000_0000;
        keccak_f1600(&mut s);
        debug_assert_eq!(s[0] & mask, 0);
        self.state = s;
        nonce
    }

    pub fn verify_grind(&mut self, bits: u32, nonce: u64) -> bool {
        if bits == 0 {
            return nonce == 0;
        }
        assert!(bits <= 32);
        let mask = (1u64 << bits) - 1;
        if self.pos > 0 {
            self.permute();
        }
        self.state[0] ^= nonce;
        self.state[1] ^= 0x01;
        self.state[12] ^= 0x8000_0000_0000_0000;
        keccak_f1600(&mut self.state);
        (self.state[0] & mask) == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_decode(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn sha3_384_matches_nist_fips202_vectors() {
        let empty_expected = hex_decode(
            "0c63a75b845e4f7d01107d852e4c2485c51a50aaaa94fc61995e71bbee983a2ac3713831264adb47fb6bd1e058d5f004",
        );
        assert_eq!(sha3_384(b"").as_slice(), empty_expected.as_slice());

        let abc_expected = hex_decode(
            "ec01498288516fc926459f58e2c6ad8df9b473cb0fc08c2596da7cf0e49be4b298d88cea927ac7f539f1edf228376d25",
        );
        assert_eq!(sha3_384(b"abc").as_slice(), abc_expected.as_slice());
    }

    #[test]
    fn avx512_x8_keccak_matches_scalar_bit_exact() {
        let mut lefts = [[0u8; DIGEST_BYTES]; 8];
        let mut rights = [[0u8; DIGEST_BYTES]; 8];
        for i in 0..8 {
            for b in 0..DIGEST_BYTES {
                lefts[i][b] = ((i * 37 + b * 13) & 0xff) as u8;
                rights[i][b] = ((i * 53 + b * 29 + 7) & 0xff) as u8;
            }
        }
        let batch_out = compress_384_x8_raw(&lefts, &rights);
        for i in 0..8 {
            assert_eq!(batch_out[i], compress_384_raw(&lefts[i], &rights[i]));
        }

        // Test 8-way leaf hashing on both 512B and 2048B leaves (and small 32B leaves)
        for &stride in &[32usize, 103, 104, 512, 2048] {
            let bufs: Vec<Vec<u8>> = (0..8)
                .map(|i| (0..stride).map(|b| ((i * 19 + b * 7) & 0xff) as u8).collect())
                .collect();
            let refs: [&[u8]; 8] = core::array::from_fn(|i| bufs[i].as_slice());
            let (out_x8, _) = hash_leaf_384_x8_raw(&refs);
            for i in 0..8 {
                let (exp, _) = hash_leaf_384_raw(refs[i]);
                assert_eq!(out_x8[i], exp, "leaf x8 mismatch at stride={stride}, i={i}");
            }
        }

        // Test zero-copy lane-major `hash_leaf_384_x8_from_lanes_k` across all lane counts (including 12, 13, 16, 32, 64)!
        for &lanes in &[1usize, 4, 12, 13, 16, 32, 64] {
            let lane_stride = 24usize;
            let col_base = 8usize;
            let enc: Vec<crate::field::K> = (0..(lanes * lane_stride))
                .map(|idx| crate::field::K((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A))
                .collect();
            let (got, perms_got) = hash_leaf_384_x8_from_lanes_k(&enc, lanes, lane_stride, col_base);
            let mut bufs = vec![vec![0u8; lanes * 8]; 8];
            for k in 0..8 {
                for l in 0..lanes {
                    bufs[k][l * 8..(l + 1) * 8]
                        .copy_from_slice(&enc[l * lane_stride + col_base + k].0.to_le_bytes());
                }
            }
            let refs: [&[u8]; 8] = core::array::from_fn(|k| bufs[k].as_slice());
            let (want, perms_want) = hash_leaf_384_x8_raw(&refs);
            assert_eq!(got, want, "from_lanes_k mismatch at lanes={lanes}");
            assert_eq!(perms_got, perms_want, "from_lanes_k perms mismatch at lanes={lanes}");
        }
    }

    #[test]
    fn transcript_grind_roundtrip() {
        for bits in [8u32, 14] {
            let mut p = Transcript::new(b"test-warp");
            p.absorb_u64(42);
            let nonce = p.grind(bits);
            let c_p = p.challenge_e256();

            let mut v = Transcript::new(b"test-warp");
            v.absorb_u64(42);
            assert!(v.verify_grind(bits, nonce));
            let c_v = v.challenge_e256();
            assert_eq!(c_p, c_v);

            let mut v_bad = Transcript::new(b"test-warp");
            v_bad.absorb_u64(42);
            assert!(!v_bad.verify_grind(bits, nonce ^ 1));
        }
    }
}
