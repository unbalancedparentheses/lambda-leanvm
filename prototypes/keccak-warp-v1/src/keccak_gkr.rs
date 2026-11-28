//! Standard 24-Round Keccak-f[1600] Depth-12 RMFE GKR + Binius64 Ring-Switching (`K -> E256`)
//! + Direct `leanXMSS` Chain/Merkle Wiring & Public-Input Zerocheck.
//!
//! Strictly standard 24-round Ethereum Keccak-f[1600] throughout!
//! Follows `leanVM`'s exact Hashcaster 2 16-permutation CRT RMFE (`c-keccak-gkr.tex`) and
//! Frobenius-sum ring-switching (`a-ring-switching.tex`), upgraded to `E256 = GF(2^256)` +
//! `Keccak-384` (0 grinding needed in GKR/ring-switching even at 128-bit QROM!).

use std::sync::OnceLock;

use rayon::prelude::*;

use crate::codec::{ByteReader, ByteWriter, CodecError};
use crate::field::{E256, E256x4, E256x4Acc, E256x4KAcc, K, clmul, powers_e256};
use crate::keccak384::{RC, Transcript, keccak_f1600_rounds_raw};
use crate::warp::{eq_eval_e256, eq_table_e256};
use crate::xmss_direct::{
    DirectXmssBatchTrace, DirectXmssPublicKey, LAYER_HEIGHT, VERIFY_PERMS_PER_SIG, WiringKind,
};

// =============================================================================
// 1. Committed Witness Layout (64 K-slots per Keccak-f[1600] permutation!)
// =============================================================================
//
// `Q_batch : {0, 1}^{b + 6} -> K`, index `u = (perm_idx << 6) | slot`:
//   - `slot 0..25`  (`s5 = 0, lane = 0..25`): `input_state[0..25]` (before round 0)
//   - `slot 26..28` (`011010`, `011011`):     `output_state[0..2]` (128-bit digest after round 24)
//   - `slot 28..30` (`011100`, `011101`):     `prev_output_state[0..2]` (`output_state[0..2]` of `perm - 1`)
//   - `slot 30`:                              `sel_in45_prev` (`K::ONE` iff `in[4..6] == prev_out[0..2]`)
//   - `slot 31`:                              `sel_in67_prev` (`K::ONE` iff `in[6..8] == prev_out[0..2]`)
//   - `slot 32..57` (`s5 = 1, lane = 0..25`): `mid_state[0..25]` (after round 12)
//   - `slot 57..64`:                          `K::ZERO`
//
// Notice `slot = (seg << 5) | lane` for `seg in {0, 1}, lane in 0..25`!

pub const SLOTS_LOG: usize = 6;
pub const SLOTS_PER_PERM: usize = 1 << SLOTS_LOG; // 64
pub const SLOT_OUT0: usize = 26;
pub const SLOT_OUT1: usize = 27;
pub const SLOT_PREV0: usize = 28;
pub const SLOT_PREV1: usize = 29;
pub const SLOT_SEL45: usize = 30;
pub const SLOT_SEL67: usize = 31;
pub const SLOT_MID_BASE: usize = 32;
/// Base slot for 6-lane (384-bit) Keccak-384 output digests in `merkle_wrap` (`slots 25..31`).
pub const SLOT_WRAP_OUT_BASE: usize = 25;

/// Build the exact `2^{b + 6}` `K`-element committed polynomial `Q_batch` from a `DirectXmssBatchTrace`.
/// Ensures `padded_perms >= 16` (`b >= 4`) so 16-permutation RMFE packs are well-defined.
pub fn build_batch_witness_k(trace: &DirectXmssBatchTrace) -> (Vec<K>, usize) {
    let n_perms = trace.padded_perms.max(16);
    assert!(n_perms.is_power_of_two());
    let b = n_perms.trailing_zeros() as usize;
    let mut witness = vec![K::ZERO; n_perms * SLOTS_PER_PERM];

    // Zero-input padding row (used if padded_perms < 16)
    let mut pad_mid = [0u64; 25];
    keccak_f1600_rounds_raw(&mut pad_mid, 0, 12);
    let mut pad_out = pad_mid;
    keccak_f1600_rounds_raw(&mut pad_out, 12, 24);

    let mut prev_out = [0u64; 2];
    for t in 0..n_perms {
        let base = t * SLOTS_PER_PERM;
        let (inp, mid, out, kind) = if t < trace.rows.len() {
            let r = &trace.rows[t];
            (&r.input_state, &r.mid_state, &r.output_state, r.kind)
        } else {
            (&[0u64; 25], &pad_mid, &pad_out, WiringKind::Padding)
        };
        for lane in 0..25 {
            witness[base + lane] = K(inp[lane]);
            witness[base + SLOT_MID_BASE + lane] = K(mid[lane]);
        }
        witness[base + SLOT_OUT0] = K(out[0]);
        witness[base + SLOT_OUT1] = K(out[1]);
        witness[base + SLOT_PREV0] = K(prev_out[0]);
        witness[base + SLOT_PREV1] = K(prev_out[1]);

        let (sel45, sel67) = match kind {
            WiringKind::ChainStep {
                is_continuation: true,
            } => (K::ONE, K::ZERO),
            WiringKind::MerkleStep {
                is_right_child: false,
            } => (K::ONE, K::ZERO),
            WiringKind::MerkleStep {
                is_right_child: true,
            } => (K::ZERO, K::ONE),
            _ => (K::ZERO, K::ZERO),
        };
        witness[base + SLOT_SEL45] = sel45;
        witness[base + SLOT_SEL67] = sel67;
        prev_out = [out[0], out[1]];
    }
    (witness, b)
}

// =============================================================================
// 2. Exact 7-Factor CRT RMFE (`F_2^16 -> F_2^{<=23}[X]`, `proj: F_2^{<=46}[X] -> F_2^16`)
// =============================================================================

struct RmfeTables {
    /// `emb_basis[i]` is the degree `<= 23` polynomial `phi(e_i)` as a 24-bit mask (`0..16`).
    emb_basis: [u32; 16],
    /// `emb_all1 = XOR_i emb_basis[i]`.
    emb_all1: u32,
    /// 8-bit lookup tables for `emb(u: u16) = emb_lo[u & 0xff] ^ emb_hi[u >> 8]`.
    emb_lo: [u32; 256],
    emb_hi: [u32; 256],
    /// `proj_masks[i]` is the 47-bit mask of coefficients of `P(X)` (deg `<= 46`) that XOR to bit `i` of `proj(P)`.
    proj_masks: [u64; 16],
}

fn poly_mul_f2(a: u64, b: u64) -> u64 {
    clmul(a, b) as u64
}

fn poly_deg_f2(a: u64) -> isize {
    if a == 0 {
        -1
    } else {
        63 - a.leading_zeros() as isize
    }
}

fn poly_divrem_f2(mut a: u64, b: u64) -> (u64, u64) {
    let db = poly_deg_f2(b);
    assert!(db >= 0);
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
        r0 = r1;
        r1 = r2;
        t0 = t1;
        t1 = t2;
    }
    assert_eq!(r0, 1, "polynomials not coprime");
    t0
}

fn rmfe_tables() -> &'static RmfeTables {
    static TABLES: OnceLock<RmfeTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        // Exact 7 pairwise coprime irreducibles from `c-keccak-gkr.tex` (product F has degree 23):
        let factors: [u64; 7] = [
            0b10,     // X
            0b11,     // X + 1
            0b1011,   // X^3 + X + 1
            0b1101,   // X^3 + X^2 + 1
            0b100101, // X^5 + X^2 + 1
            0b101001, // X^5 + X^3 + 1
            0b101111, // X^5 + X^3 + X^2 + X + 1
        ];
        let mut prod_f = 1u64;
        for &g in &factors {
            prod_f = poly_mul_f2(prod_f, g);
        }
        assert_eq!(poly_deg_f2(prod_f), 23);

        // Precompute CRT idempotents `e_idx = (F / g) * ((F / g)^{-1} mod g) mod F`
        let mut idemp = [0u64; 7];
        for (i, &g) in factors.iter().enumerate() {
            let (fg, rem) = poly_divrem_f2(prod_f, g);
            assert_eq!(rem, 0);
            let inv = poly_inv_mod_f2(poly_divrem_f2(fg, g).1, g);
            idemp[i] = poly_divrem_f2(poly_mul_f2(fg, inv), prod_f).1;
        }

        // Embed each basis bit `bit in 0..16`:
        //   0 -> g0: a0
        //   1 -> g1: a0
        //   2,3 -> g2: a0 + (a0+a1)X
        //   4,5 -> g3: a0 + (a0+a1)X
        //   6,7,8 -> g4: a0 + (a0+a1+a2)X + a2 X^2
        //   9,10,11 -> g5: a0 + (a0+a1+a2)X + a2 X^2
        //   12,13,14 -> g6: a0 + (a0+a1+a2)X + a2 X^2
        //   15 -> F
        let mut emb_basis = [0u32; 16];
        let mut set_bit = |bit: usize, f_idx: usize, h_poly: u64| {
            let p = poly_divrem_f2(poly_mul_f2(h_poly, idemp[f_idx]), prod_f).1;
            emb_basis[bit] = p as u32;
        };
        set_bit(0, 0, 0b1);
        set_bit(1, 1, 0b1);
        for (k, f_idx) in [(2, 2), (4, 3)] {
            set_bit(k, f_idx, 0b11);     // a0=1 -> 1 + X
            set_bit(k + 1, f_idx, 0b10); // a1=1 -> X
        }
        for (k, f_idx) in [(6, 4), (9, 5), (12, 6)] {
            set_bit(k, f_idx, 0b011);     // a0=1 -> 1 + X
            set_bit(k + 1, f_idx, 0b010); // a1=1 -> X
            set_bit(k + 2, f_idx, 0b110); // a2=1 -> X + X^2
        }
        emb_basis[15] = prod_f as u32;

        let mut emb_all1 = 0u32;
        for &b in &emb_basis {
            emb_all1 ^= b;
        }
        let mut emb_lo = [0u32; 256];
        let mut emb_hi = [0u32; 256];
        for v in 0..256usize {
            let mut lo = 0u32;
            let mut hi = 0u32;
            for bit in 0..8 {
                if (v >> bit) & 1 == 1 {
                    lo ^= emb_basis[bit];
                    hi ^= emb_basis[8 + bit];
                }
            }
            emb_lo[v] = lo;
            emb_hi[v] = hi;
        }

        // Projection `proj: F_2^{<=46}[X] -> F_2^16`: compute bit `i` of `proj(X^d)` for `d in 0..47`
        let mut proj_masks = [0u64; 16];
        for d in 0..47usize {
            let mon = 1u64 << d;
            // g0: R(0)
            let (_, r0) = poly_divrem_f2(mon, factors[0]);
            if (r0 & 1) != 0 {
                proj_masks[0] |= mon;
            }
            // g1: R(0)
            let (_, r1) = poly_divrem_f2(mon, factors[1]);
            if (r1 & 1) != 0 {
                proj_masks[1] |= mon;
            }
            // g2, g3 (deg 3): R(0), R(1)
            for (bit_base, f_idx) in [(2, 2), (4, 3)] {
                let (_, r) = poly_divrem_f2(mon, factors[f_idx]);
                if (r & 1) != 0 {
                    proj_masks[bit_base] |= mon;
                }
                if (r.count_ones() & 1) != 0 {
                    proj_masks[bit_base + 1] |= mon;
                }
            }
            // g4, g5, g6 (deg 5): R(0), R(1), coeff_{X^4}(R)
            for (bit_base, f_idx) in [(6, 4), (9, 5), (12, 6)] {
                let (_, r) = poly_divrem_f2(mon, factors[f_idx]);
                if (r & 1) != 0 {
                    proj_masks[bit_base] |= mon;
                }
                if (r.count_ones() & 1) != 0 {
                    proj_masks[bit_base + 1] |= mon;
                }
                if ((r >> 4) & 1) != 0 {
                    proj_masks[bit_base + 2] |= mon;
                }
            }
            // bit 15: coeff_{X^46}(P)
            if d == 46 {
                proj_masks[15] |= mon;
            }
        }

        RmfeTables {
            emb_basis,
            emb_all1,
            emb_lo,
            emb_hi,
            proj_masks,
        }
    })
}

#[inline(always)]
fn rmfe_emb(u: u16) -> u32 {
    let t = rmfe_tables();
    t.emb_lo[(u & 0xff) as usize] ^ t.emb_hi[(u >> 8) as usize]
}

fn rmfe_proj_e256(g: &[E256; 47]) -> [E256; 16] {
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

fn eval_poly_u32_e256(poly: u32, tau_pows: &[E256]) -> E256 {
    let mut m = poly;
    let mut acc = E256::ZERO;
    while m != 0 {
        let bit = m.trailing_zeros() as usize;
        acc += tau_pows[bit];
        m &= m - 1;
    }
    acc
}

fn eval_poly47_e256(coeffs: &[E256; 47], tau: E256) -> E256 {
    let mut acc = E256::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * tau + c;
    }
    acc
}

/// 2-byte LUT for evaluating `phi(u: u16)(tau)` in 2 XORs!
struct Mask16TauLut {
    lo: Vec<E256>,
    hi: Vec<E256>,
}

impl Mask16TauLut {
    fn new(w: &[E256; 16]) -> Self {
        let mut lo = vec![E256::ZERO; 256];
        let mut hi = vec![E256::ZERO; 256];
        for bit in 0..8 {
            let stride = 1 << bit;
            let vl = w[bit];
            let vh = w[8 + bit];
            for j in 0..stride {
                lo[stride + j] = lo[j] + vl;
                hi[stride + j] = hi[j] + vh;
            }
        }
        Self { lo, hi }
    }

    #[inline(always)]
    fn eval(&self, mask: u16) -> E256 {
        self.lo[(mask & 0xff) as usize] + self.hi[(mask >> 8) as usize]
    }
}

// =============================================================================
// 3. Exact Keccak Linear Layer (`K_lin = Pi o Rho o Theta`) & Its Transpose `K_lin^T`
// =============================================================================

/// Exact `Pi` destination lane for each source lane `0..25` (matching `keccak384.rs#L75-L99`).
pub(crate) const PI_DST: [usize; 25] = [
    0, 10, 20, 5, 15, 16, 1, 11, 21, 6, 7, 17, 2, 12, 22, 23, 8, 18, 3, 13, 14, 24, 9, 19, 4,
];
/// Exact `Rho` left-rotation offset for each source lane `0..25` (matching `keccak384.rs#L75-L99`).
pub(crate) const RHO_ROT: [usize; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

/// Shift bit position `j = 64 * (5*y + x) + z` along row `y` by `dx mod 5`.
#[inline(always)]
pub(crate) const fn along_x(j: usize, dx: usize) -> usize {
    let lane = j >> 6;
    let z = j & 63;
    let y = lane / 5;
    let x = lane % 5;
    ((5 * y + ((x + dx) % 5)) << 6) | z
}

/// Apply `Theta`, `Rho`, `Pi` (linear layer ONLY, before `Chi` and `Iota`) to a 25-lane Keccak state.
#[inline]
fn keccak_linear_layer_u64(s: &[u64; 25]) -> [u64; 25] {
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

/// Apply the transpose `(Pi o Rho o Theta)^T` to a 1,600-element `E256` weight vector!
pub fn keccak_linear_transpose_e256(lam_b: &[E256]) -> Vec<E256> {
    debug_assert_eq!(lam_b.len(), 1600);
    // 1. `(Pi o Rho)^T`: `lam_t[src, (dst_z + 64 - rot) % 64] = lam_b[PI_DST[src], dst_z]`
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

    // 2. `Theta^T`: column sums `S[x][z] = sum_y lam_t[5*y + x, z]`;
    //    `out[5*y + x, z] = lam_t[5*y + x, z] + S[(x+1)%5][z] + S[(x+4)%5][(z+1)%64]`.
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

/// 8x8 byte-gather index table for AVX-512 VBMI + GFNI 8×64 bit-matrix transpose:
/// `idx[8 * k + i] = (7 - i) * 8 + k` places `byte_k(word[7 - i])` into byte `i` of lane `k`,
/// so `_mm512_gf2p8affine_epi64_epi8(0x8040201008040201, gathered, 0)` outputs all 64 transposed
/// bit-masks (`bit r` of `out[8*k + j]` == `bit (8*k + j)` of `word[r]`) in ONE instruction!
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vbmi",
    target_feature = "gfni"
))]
const GFNI_TRANSPOSE_PERM_IDX: [u8; 64] = {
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

/// Transpose 8 `u64` words into 64 `u8` bit-masks (`bit r` of `out[z]` == `bit z` of `words[r]`)
/// in just 4 AVX-512 `VBMI` + `GFNI` instructions (`vmovdqu64`, `vpermb`, `vgf2p8affineqb`, `vmovdqu64`)!
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vbmi",
    target_feature = "gfni"
))]
#[inline(always)]
unsafe fn transpose_8x64_gfni(words: &[u64; 8]) -> [u8; 64] {
    unsafe {
        use core::arch::x86_64::{
            _mm512_gf2p8affine_epi64_epi8, _mm512_loadu_si512, _mm512_permutexvar_epi8,
            _mm512_set1_epi64, _mm512_storeu_si512,
        };
        let v = _mm512_loadu_si512(words.as_ptr() as *const _);
        let idx = _mm512_loadu_si512(GFNI_TRANSPOSE_PERM_IDX.as_ptr() as *const _);
        let gathered = _mm512_permutexvar_epi8(idx, v);
        let eye = _mm512_set1_epi64(0x8040_2010_0804_0201u64 as i64);
        let transposed = _mm512_gf2p8affine_epi64_epi8::<0>(eye, gathered);
        let mut out = [0u8; 64];
        _mm512_storeu_si512(out.as_mut_ptr() as *mut _, transposed);
        out
    }
}

/// Bit-transpose 16 Keccak states (`[u64; 25]`) into `[u16; 1600]` where bit `i` of `out[64*lane + z]`
/// is bit `z` of `states[i][lane]`.
/// Uses AVX-512 `VBMI` + `GFNI` (`vgf2p8affineqb`: 2 instructions per 8×64 block!) with SSE2 fallback.
#[inline]
fn transpose_16_states(states: &[[u64; 25]; 16]) -> [u16; 1600] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vbmi",
        target_feature = "gfni"
    ))]
    unsafe {
        let mut out = [0u16; 1600];
        for lane in 0..25 {
            let lo_w: [u64; 8] = core::array::from_fn(|i| states[i][lane]);
            let hi_w: [u64; 8] = core::array::from_fn(|i| states[8 + i][lane]);
            let lo_b = transpose_8x64_gfni(&lo_w);
            let hi_b = transpose_8x64_gfni(&hi_w);
            let base = lane << 6;
            for z in 0..64 {
                out[base + z] = (lo_b[z] as u16) | ((hi_b[z] as u16) << 8);
            }
        }
        out
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512vbmi",
            target_feature = "gfni"
        ))
    ))]
    unsafe {
        use core::arch::x86_64::{_mm_add_epi8, _mm_loadu_si128, _mm_movemask_epi8};
        let mut out = [0u16; 1600];
        for lane in 0..25 {
            let base = lane << 6;
            for byte_idx in 0..8 {
                let shift = byte_idx * 8;
                let bytes: [u8; 16] =
                    core::array::from_fn(|i| ((states[i][lane] >> shift) & 0xff) as u8);
                let mut v = _mm_loadu_si128(bytes.as_ptr() as *const _);
                for bit in (0..8).rev() {
                    out[base + shift + bit] = _mm_movemask_epi8(v) as u16;
                    v = _mm_add_epi8(v, v);
                }
            }
        }
        out
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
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
}

/// Build `M4RI-8` lookup tables (`num_groups` tables of `256` `E256` entries = `8 KiB` per group,
/// fits 100% inside Zen-5 L1 cache!) for `lam[0..num_groups * 8]`.
fn build_lam_m4ri8_lut(lam: &[E256], num_groups: usize) -> Vec<[E256; 256]> {
    let mut luts = vec![[E256::ZERO; 256]; num_groups];
    for g in 0..num_groups {
        let base = g * 8;
        let tab = &mut luts[g];
        for bit in 0..8 {
            let v = lam[base + bit];
            let stride = 1 << bit;
            for j in 0..stride {
                tab[stride + j] = tab[j] + v;
            }
        }
    }
    luts
}

/// Ultra-fast `8 × 47` bit-matrix transpose: given `polys[0..8]` (8 degree-46 binary polynomials),
/// writes `masks[deg]` = 8-bit mask whose bit `k` is bit `deg` of `polys[k]`.
/// Uses AVX-512 `VBMI` + `GFNI` (`vgf2p8affineqb`, 4 instructions total!) with SSE2 fallback!
#[inline(always)]
fn transpose_8x47_polys(polys: &[u64; 8], masks: &mut [u8; 48]) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vbmi",
        target_feature = "gfni"
    ))]
    unsafe {
        let full = transpose_8x64_gfni(polys);
        masks.copy_from_slice(&full[..48]);
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512vbmi",
            target_feature = "gfni"
        ))
    ))]
    unsafe {
        use core::arch::x86_64::{_mm_add_epi8, _mm_loadu_si128, _mm_movemask_epi8};
        for pair in 0..3 {
            let b_lo = pair * 2;
            let b_hi = b_lo + 1;
            let sh_lo = b_lo * 8;
            let sh_hi = b_hi * 8;
            let buf: [u8; 16] = [
                (polys[0] >> sh_lo) as u8,
                (polys[1] >> sh_lo) as u8,
                (polys[2] >> sh_lo) as u8,
                (polys[3] >> sh_lo) as u8,
                (polys[4] >> sh_lo) as u8,
                (polys[5] >> sh_lo) as u8,
                (polys[6] >> sh_lo) as u8,
                (polys[7] >> sh_lo) as u8,
                (polys[0] >> sh_hi) as u8,
                (polys[1] >> sh_hi) as u8,
                (polys[2] >> sh_hi) as u8,
                (polys[3] >> sh_hi) as u8,
                (polys[4] >> sh_hi) as u8,
                (polys[5] >> sh_hi) as u8,
                (polys[6] >> sh_hi) as u8,
                (polys[7] >> sh_hi) as u8,
            ];
            let mut v = _mm_loadu_si128(buf.as_ptr() as *const _);
            for bit in (0..8).rev() {
                let mm = _mm_movemask_epi8(v) as u32;
                masks[sh_lo + bit] = (mm & 0xff) as u8;
                masks[sh_hi + bit] = ((mm >> 8) & 0xff) as u8;
                v = _mm_add_epi8(v, v);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        for deg in 0..47 {
            let mut m = 0u8;
            for k in 0..8 {
                if ((polys[k] >> deg) & 1) != 0 {
                    m |= 1u8 << k;
                }
            }
            masks[deg] = m;
        }
    }
}

/// Compute 4 RMFE `Chi` polynomials `clmul(one_poly, s0) ^ clmul(one_poly ^ s1, s2)` in parallel
/// using 2 AVX-512 `vpclmulqdq` instructions (with scalar fallback).
#[inline(always)]
fn rmfe_chi_polys_4(one_poly: u32, s0: [u32; 4], s1: [u32; 4], s2: [u32; 4]) -> [u64; 4] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    unsafe {
        use core::arch::x86_64::{
            _mm512_clmulepi64_epi128, _mm512_set_epi64, _mm512_set1_epi64, _mm512_storeu_si512,
            _mm512_xor_si512,
        };
        let vone = _mm512_set1_epi64(one_poly as i64);
        let vs0 = _mm512_set_epi64(
            0, s0[3] as i64, 0, s0[2] as i64, 0, s0[1] as i64, 0, s0[0] as i64,
        );
        let vs1 = _mm512_set_epi64(
            0,
            (one_poly ^ s1[3]) as i64,
            0,
            (one_poly ^ s1[2]) as i64,
            0,
            (one_poly ^ s1[1]) as i64,
            0,
            (one_poly ^ s1[0]) as i64,
        );
        let vs2 = _mm512_set_epi64(
            0, s2[3] as i64, 0, s2[2] as i64, 0, s2[1] as i64, 0, s2[0] as i64,
        );
        let p = _mm512_xor_si512(
            _mm512_clmulepi64_epi128::<0x00>(vone, vs0),
            _mm512_clmulepi64_epi128::<0x00>(vs1, vs2),
        );
        let mut tmp = [0u64; 8];
        _mm512_storeu_si512(tmp.as_mut_ptr() as *mut _, p);
        [tmp[0], tmp[2], tmp[4], tmp[6]]
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    )))]
    {
        core::array::from_fn(|k| {
            clmul(one_poly as u64, s0[k] as u64) as u64
                ^ clmul((one_poly ^ s1[k]) as u64, s2[k] as u64) as u64
        })
    }
}

/// Compute 4 quadratic cross-term polynomials `p2[k] = clmul(db[k], dc[k])` in 1 AVX-512 `VPCLMULQDQ`!
#[cfg(test)]
#[inline(always)]
fn rmfe_p2_polys_4(db: [u32; 4], dc: [u32; 4]) -> [u64; 4] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    unsafe {
        use core::arch::x86_64::{
            _mm512_clmulepi64_epi128, _mm512_set_epi64, _mm512_storeu_si512,
        };
        let vdb = _mm512_set_epi64(
            0, db[3] as i64, 0, db[2] as i64, 0, db[1] as i64, 0, db[0] as i64,
        );
        let vdc = _mm512_set_epi64(
            0, dc[3] as i64, 0, dc[2] as i64, 0, dc[1] as i64, 0, dc[0] as i64,
        );
        let p = _mm512_clmulepi64_epi128::<0x00>(vdb, vdc);
        let mut tmp = [0u64; 8];
        _mm512_storeu_si512(tmp.as_mut_ptr() as *mut _, p);
        [tmp[0], tmp[2], tmp[4], tmp[6]]
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    )))]
    {
        core::array::from_fn(|k| clmul(db[k] as u64, dc[k] as u64) as u64)
    }
}

/// Cache-tiled L1-resident `M4RI-8` + `VPCLMULQDQ` computation of `G_d(X)` (`[E256; 47]`):
/// Processes tiles of 16 half-packs (`24 KiB` tile + `8 KiB` LUT = `32 KiB` < Zen-5 `48 KiB` L1d!)
/// with `g in 0..num_groups` outer so each `8 KiB` `LAM_LUT[g]` stays pinned in L1 cache.
/// When `g_pack_out` is `Some`, also writes each pack's degree-46 polynomial `G_pack[p]` for
/// zero-recompute reuse in Round 0 (`5b`)!
fn compute_g_poly_m4ri8_ex(
    packs: &[[u16; 1600]],
    eq_hp: &[E256],
    lam_lut: &[[E256; 256]],
    num_groups: usize,
    one_poly: u32,
    mut g_pack_out: Option<&mut [[E256; 47]]>,
) -> [E256; 47] {
    let along1_g: Vec<[usize; 8]> = (0..num_groups)
        .map(|g| core::array::from_fn(|k| along_x(g * 8 + k, 1)))
        .collect();
    let along2_g: Vec<[usize; 8]> = (0..num_groups)
        .map(|g| core::array::from_fn(|k| along_x(g * 8 + k, 2)))
        .collect();

    const TILE: usize = 16;
    let n = packs.len();

    if let Some(out_buf) = g_pack_out.as_deref_mut() {
        debug_assert_eq!(out_buf.len(), n);
        out_buf
            .par_chunks_mut(TILE)
            .enumerate()
            .fold(
                || [E256::ZERO; 47],
                |mut acc, (tid, tile_g)| {
                    let start = tid * TILE;
                    let len = tile_g.len();
                    for dst in tile_g.iter_mut() {
                        *dst = [E256::ZERO; 47];
                    }
                    let mut masks = [0u8; 48];

                    for g in 0..num_groups {
                        let base = g * 8;
                        let a1 = &along1_g[g];
                        let a2 = &along2_g[g];
                        let lut = &lam_lut[g];
                        for t in 0..len {
                            let bits = &packs[start + t];
                            let s0_lo = [
                                rmfe_emb(bits[base]),
                                rmfe_emb(bits[base + 1]),
                                rmfe_emb(bits[base + 2]),
                                rmfe_emb(bits[base + 3]),
                            ];
                            let s1_lo = [
                                rmfe_emb(bits[a1[0]]),
                                rmfe_emb(bits[a1[1]]),
                                rmfe_emb(bits[a1[2]]),
                                rmfe_emb(bits[a1[3]]),
                            ];
                            let s2_lo = [
                                rmfe_emb(bits[a2[0]]),
                                rmfe_emb(bits[a2[1]]),
                                rmfe_emb(bits[a2[2]]),
                                rmfe_emb(bits[a2[3]]),
                            ];
                            let p_lo = rmfe_chi_polys_4(one_poly, s0_lo, s1_lo, s2_lo);

                            let s0_hi = [
                                rmfe_emb(bits[base + 4]),
                                rmfe_emb(bits[base + 5]),
                                rmfe_emb(bits[base + 6]),
                                rmfe_emb(bits[base + 7]),
                            ];
                            let s1_hi = [
                                rmfe_emb(bits[a1[4]]),
                                rmfe_emb(bits[a1[5]]),
                                rmfe_emb(bits[a1[6]]),
                                rmfe_emb(bits[a1[7]]),
                            ];
                            let s2_hi = [
                                rmfe_emb(bits[a2[4]]),
                                rmfe_emb(bits[a2[5]]),
                                rmfe_emb(bits[a2[6]]),
                                rmfe_emb(bits[a2[7]]),
                            ];
                            let p_hi = rmfe_chi_polys_4(one_poly, s0_hi, s1_hi, s2_hi);

                            let polys = [
                                p_lo[0], p_lo[1], p_lo[2], p_lo[3], p_hi[0], p_hi[1], p_hi[2],
                                p_hi[3],
                            ];
                            transpose_8x47_polys(&polys, &mut masks);

                            let dst = &mut tile_g[t];
                            for deg in 0..47 {
                                dst[deg] += lut[masks[deg] as usize];
                            }
                        }
                    }

                    for t in 0..len {
                        let eq_w = eq_hp[start + t];
                        let eq_w4 = E256x4::splat(eq_w);
                        let src = &tile_g[t];
                        for blk in 0..11 {
                            let b0 = blk * 4;
                            let prod = E256x4::from_slice(&src[b0..]).mul(eq_w4).to_array();
                            acc[b0] += prod[0];
                            acc[b0 + 1] += prod[1];
                            acc[b0 + 2] += prod[2];
                            acc[b0 + 3] += prod[3];
                        }
                        for deg in 44..47 {
                            acc[deg] += eq_w * src[deg];
                        }
                    }
                    acc
                },
            )
            .reduce(
                || [E256::ZERO; 47],
                |mut a, b| {
                    for deg in 0..47 {
                        a[deg] += b[deg];
                    }
                    a
                },
            )
    } else {
        let num_tiles = n.div_ceil(TILE);
        (0..num_tiles)
            .into_par_iter()
            .fold(
                || [E256::ZERO; 47],
                |mut acc, tid| {
                    let start = tid * TILE;
                    let len = (n - start).min(TILE);
                    let mut tile_g = vec![[E256::ZERO; 47]; len];
                    let mut masks = [0u8; 48];

                    for g in 0..num_groups {
                        let base = g * 8;
                        let a1 = &along1_g[g];
                        let a2 = &along2_g[g];
                        let lut = &lam_lut[g];
                        for t in 0..len {
                            let bits = &packs[start + t];
                            let s0_lo = [
                                rmfe_emb(bits[base]),
                                rmfe_emb(bits[base + 1]),
                                rmfe_emb(bits[base + 2]),
                                rmfe_emb(bits[base + 3]),
                            ];
                            let s1_lo = [
                                rmfe_emb(bits[a1[0]]),
                                rmfe_emb(bits[a1[1]]),
                                rmfe_emb(bits[a1[2]]),
                                rmfe_emb(bits[a1[3]]),
                            ];
                            let s2_lo = [
                                rmfe_emb(bits[a2[0]]),
                                rmfe_emb(bits[a2[1]]),
                                rmfe_emb(bits[a2[2]]),
                                rmfe_emb(bits[a2[3]]),
                            ];
                            let p_lo = rmfe_chi_polys_4(one_poly, s0_lo, s1_lo, s2_lo);

                            let s0_hi = [
                                rmfe_emb(bits[base + 4]),
                                rmfe_emb(bits[base + 5]),
                                rmfe_emb(bits[base + 6]),
                                rmfe_emb(bits[base + 7]),
                            ];
                            let s1_hi = [
                                rmfe_emb(bits[a1[4]]),
                                rmfe_emb(bits[a1[5]]),
                                rmfe_emb(bits[a1[6]]),
                                rmfe_emb(bits[a1[7]]),
                            ];
                            let s2_hi = [
                                rmfe_emb(bits[a2[4]]),
                                rmfe_emb(bits[a2[5]]),
                                rmfe_emb(bits[a2[6]]),
                                rmfe_emb(bits[a2[7]]),
                            ];
                            let p_hi = rmfe_chi_polys_4(one_poly, s0_hi, s1_hi, s2_hi);

                            let polys = [
                                p_lo[0], p_lo[1], p_lo[2], p_lo[3], p_hi[0], p_hi[1], p_hi[2],
                                p_hi[3],
                            ];
                            transpose_8x47_polys(&polys, &mut masks);

                            let dst = &mut tile_g[t];
                            for deg in 0..47 {
                                dst[deg] += lut[masks[deg] as usize];
                            }
                        }
                    }

                    for t in 0..len {
                        let eq_w = eq_hp[start + t];
                        let eq_w4 = E256x4::splat(eq_w);
                        let src = &tile_g[t];
                        for blk in 0..11 {
                            let b0 = blk * 4;
                            let prod = E256x4::from_slice(&src[b0..]).mul(eq_w4).to_array();
                            acc[b0] += prod[0];
                            acc[b0 + 1] += prod[1];
                            acc[b0 + 2] += prod[2];
                            acc[b0 + 3] += prod[3];
                        }
                        for deg in 44..47 {
                            acc[deg] += eq_w * src[deg];
                        }
                    }
                    acc
                },
            )
            .reduce(
                || [E256::ZERO; 47],
                |mut a, b| {
                    for deg in 0..47 {
                        a[deg] += b[deg];
                    }
                    a
                },
            )
    }
}

fn compute_g_poly_m4ri8(
    packs: &[[u16; 1600]],
    eq_hp: &[E256],
    lam_lut: &[[E256; 256]],
    num_groups: usize,
    one_poly: u32,
) -> [E256; 47] {
    compute_g_poly_m4ri8_ex(packs, eq_hp, lam_lut, num_groups, one_poly, None)
}

/// Cache-tiled L1-resident `M4RI-8` + `VPCLMULQDQ` computation of the Round-0 (`5b`) quadratic
/// cross-term `sum_p w[p] * (sum_j lam[j] * clmul(db[j], dc[j]))` (1 `VPCLMULQDQ` per 4 bits,
/// ZERO `E256` multiplications inside the `j` loop!).
#[cfg(test)]
#[allow(dead_code)]
fn compute_p2_poly_m4ri8_single(
    b0_packs: &[[u16; 1600]],
    b1_packs: &[[u16; 1600]],
    w_p: &[E256],
    lam_lut: &[[E256; 256]],
    num_groups: usize,
) -> [E256; 47] {
    let along1_g: Vec<[usize; 8]> = (0..num_groups)
        .map(|g| core::array::from_fn(|k| along_x(g * 8 + k, 1)))
        .collect();
    let along2_g: Vec<[usize; 8]> = (0..num_groups)
        .map(|g| core::array::from_fn(|k| along_x(g * 8 + k, 2)))
        .collect();

    const TILE: usize = 16;
    let n = b0_packs.len();
    let num_tiles = n.div_ceil(TILE);

    (0..num_tiles)
        .into_par_iter()
        .fold(
            || [E256::ZERO; 47],
            |mut acc, tid| {
                let start = tid * TILE;
                let len = (n - start).min(TILE);
                let mut tile_p = vec![[E256::ZERO; 47]; len];
                let mut masks = [0u8; 48];

                for g in 0..num_groups {
                    let a1 = &along1_g[g];
                    let a2 = &along2_g[g];
                    let lut = &lam_lut[g];
                    for t in 0..len {
                        let b0 = &b0_packs[start + t];
                        let b1 = &b1_packs[start + t];
                        let db_lo = [
                            rmfe_emb(b0[a1[0]] ^ b1[a1[0]]),
                            rmfe_emb(b0[a1[1]] ^ b1[a1[1]]),
                            rmfe_emb(b0[a1[2]] ^ b1[a1[2]]),
                            rmfe_emb(b0[a1[3]] ^ b1[a1[3]]),
                        ];
                        let dc_lo = [
                            rmfe_emb(b0[a2[0]] ^ b1[a2[0]]),
                            rmfe_emb(b0[a2[1]] ^ b1[a2[1]]),
                            rmfe_emb(b0[a2[2]] ^ b1[a2[2]]),
                            rmfe_emb(b0[a2[3]] ^ b1[a2[3]]),
                        ];
                        let p_lo = rmfe_p2_polys_4(db_lo, dc_lo);

                        let db_hi = [
                            rmfe_emb(b0[a1[4]] ^ b1[a1[4]]),
                            rmfe_emb(b0[a1[5]] ^ b1[a1[5]]),
                            rmfe_emb(b0[a1[6]] ^ b1[a1[6]]),
                            rmfe_emb(b0[a1[7]] ^ b1[a1[7]]),
                        ];
                        let dc_hi = [
                            rmfe_emb(b0[a2[4]] ^ b1[a2[4]]),
                            rmfe_emb(b0[a2[5]] ^ b1[a2[5]]),
                            rmfe_emb(b0[a2[6]] ^ b1[a2[6]]),
                            rmfe_emb(b0[a2[7]] ^ b1[a2[7]]),
                        ];
                        let p_hi = rmfe_p2_polys_4(db_hi, dc_hi);

                        let polys = [
                            p_lo[0], p_lo[1], p_lo[2], p_lo[3], p_hi[0], p_hi[1], p_hi[2], p_hi[3],
                        ];
                        transpose_8x47_polys(&polys, &mut masks);

                        let dst = &mut tile_p[t];
                        for deg in 0..47 {
                            dst[deg] += lut[masks[deg] as usize];
                        }
                    }
                }

                for t in 0..len {
                    let w = w_p[start + t];
                    let w4 = E256x4::splat(w);
                    let src = &tile_p[t];
                    for blk in 0..11 {
                        let b0 = blk * 4;
                        let prod = E256x4::from_slice(&src[b0..]).mul(w4).to_array();
                        acc[b0] += prod[0];
                        acc[b0 + 1] += prod[1];
                        acc[b0 + 2] += prod[2];
                        acc[b0 + 3] += prod[3];
                    }
                    for deg in 44..47 {
                        acc[deg] += w * src[deg];
                    }
                }
                acc
            },
        )
        .reduce(
            || [E256::ZERO; 47],
            |mut a, b| {
                for deg in 0..47 {
                    a[deg] += b[deg];
                }
                a
            },
        )
}

/// Dual-weight (`ex`, `ex1`) version of `compute_p2_poly_m4ri8_single` for layers `d >= 1`
/// (computes both `sum_p ex[p] * p2_poly[p]` and `sum_p ex1[p] * p2_poly[p]` in ONE single pass!).
#[cfg(test)]
fn compute_p2_poly_m4ri8_dual(
    b0_packs: &[[u16; 1600]],
    b1_packs: &[[u16; 1600]],
    eq_hp: &[E256],
    lam_lut: &[[E256; 256]],
    num_groups: usize,
) -> ([E256; 47], [E256; 47]) {
    let along1_g: Vec<[usize; 8]> = (0..num_groups)
        .map(|g| core::array::from_fn(|k| along_x(g * 8 + k, 1)))
        .collect();
    let along2_g: Vec<[usize; 8]> = (0..num_groups)
        .map(|g| core::array::from_fn(|k| along_x(g * 8 + k, 2)))
        .collect();

    const TILE: usize = 16;
    let half0 = b0_packs.len();
    let num_tiles = half0.div_ceil(TILE);

    (0..num_tiles)
        .into_par_iter()
        .fold(
            || ([E256::ZERO; 47], [E256::ZERO; 47]),
            |(mut acc_x, mut acc_x1), tid| {
                let start = tid * TILE;
                let len = (half0 - start).min(TILE);
                let mut tile_p = vec![[E256::ZERO; 47]; len];
                let mut masks = [0u8; 48];

                for g in 0..num_groups {
                    let a1 = &along1_g[g];
                    let a2 = &along2_g[g];
                    let lut = &lam_lut[g];
                    for t in 0..len {
                        let b0 = &b0_packs[start + t];
                        let b1 = &b1_packs[start + t];
                        let db_lo = [
                            rmfe_emb(b0[a1[0]] ^ b1[a1[0]]),
                            rmfe_emb(b0[a1[1]] ^ b1[a1[1]]),
                            rmfe_emb(b0[a1[2]] ^ b1[a1[2]]),
                            rmfe_emb(b0[a1[3]] ^ b1[a1[3]]),
                        ];
                        let dc_lo = [
                            rmfe_emb(b0[a2[0]] ^ b1[a2[0]]),
                            rmfe_emb(b0[a2[1]] ^ b1[a2[1]]),
                            rmfe_emb(b0[a2[2]] ^ b1[a2[2]]),
                            rmfe_emb(b0[a2[3]] ^ b1[a2[3]]),
                        ];
                        let p_lo = rmfe_p2_polys_4(db_lo, dc_lo);

                        let db_hi = [
                            rmfe_emb(b0[a1[4]] ^ b1[a1[4]]),
                            rmfe_emb(b0[a1[5]] ^ b1[a1[5]]),
                            rmfe_emb(b0[a1[6]] ^ b1[a1[6]]),
                            rmfe_emb(b0[a1[7]] ^ b1[a1[7]]),
                        ];
                        let dc_hi = [
                            rmfe_emb(b0[a2[4]] ^ b1[a2[4]]),
                            rmfe_emb(b0[a2[5]] ^ b1[a2[5]]),
                            rmfe_emb(b0[a2[6]] ^ b1[a2[6]]),
                            rmfe_emb(b0[a2[7]] ^ b1[a2[7]]),
                        ];
                        let p_hi = rmfe_p2_polys_4(db_hi, dc_hi);

                        let polys = [
                            p_lo[0], p_lo[1], p_lo[2], p_lo[3], p_hi[0], p_hi[1], p_hi[2], p_hi[3],
                        ];
                        transpose_8x47_polys(&polys, &mut masks);

                        let dst = &mut tile_p[t];
                        for deg in 0..47 {
                            dst[deg] += lut[masks[deg] as usize];
                        }
                    }
                }

                for t in 0..len {
                    let p = start + t;
                    let (e0, e1) = (eq_hp[p], eq_hp[p + half0]);
                    let de = e0 + e1;
                    let ex = e0 + de.times_x();
                    let ex1 = ex + de;
                    let ex4 = E256x4::splat(ex);
                    let ex1_4 = E256x4::splat(ex1);
                    let src = &tile_p[t];
                    for blk in 0..11 {
                        let b0 = blk * 4;
                        let sv = E256x4::from_slice(&src[b0..]);
                        let px = sv.mul(ex4).to_array();
                        let px1 = sv.mul(ex1_4).to_array();
                        for k in 0..4 {
                            acc_x[b0 + k] += px[k];
                            acc_x1[b0 + k] += px1[k];
                        }
                    }
                    for deg in 44..47 {
                        acc_x[deg] += ex * src[deg];
                        acc_x1[deg] += ex1 * src[deg];
                    }
                }
                (acc_x, acc_x1)
            },
        )
        .reduce(
            || ([E256::ZERO; 47], [E256::ZERO; 47]),
            |(mut ax, mut ax1), (bx, bx1)| {
                for deg in 0..47 {
                    ax[deg] += bx[deg];
                    ax1[deg] += bx1[deg];
                }
                (ax, ax1)
            },
        )
}

// =============================================================================
// 4. Exact Degree-3 & Degree-2 Univariate Interpolation Helpers over E256
// =============================================================================

/// Degree-3 sumcheck message: evaluations at `0`, `x`, and `x + 1` (since `g(1) = claim + g(0)`!).
#[derive(Clone, Copy, Debug)]
pub struct Deg3Msg {
    pub g0: E256,
    pub gx: E256,
    pub gx1: E256,
}

impl Deg3Msg {
    /// Exact char-2 `eq(r_k, x) * Q(x)` factorization (`HyperWarpV6Opts.lean::polyFromEqFactored`):
    /// reconstructs `Deg3Msg { g0, gx, gx1 }` from ONLY `(q0, q2)` of `Q(x) = q0 + q1*x + q2*x^2`
    /// where `P(x) = eq_scalar * ((1 + r_k) + x) * Q(x)` and `P(0) + P(1) = claim`!
    #[inline(always)]
    pub fn from_eq_factored_q0_q2(
        eq_scalar: E256,
        r_k: E256,
        claim: E256,
        q0: E256,
        q2: E256,
    ) -> Self {
        let one_p_r = E256::ONE + r_k;
        let c0 = eq_scalar * one_p_r * q0;
        let denom = eq_scalar * r_k;
        let q_at_1 = (claim + c0) * denom.inv();
        let q1 = q_at_1 + q0 + q2;
        let c2 = eq_scalar * (one_p_r * q2 + q1);
        let c3 = eq_scalar * q2;
        let c1 = claim + c2 + c3;
        // Evaluate `P(t) = c0 + t*(c1 + t*(c2 + t*c3))` at `t = 0, x, x+1` (zero multiplications!).
        let gx = c0 + (c1 + (c2 + c3.times_x()).times_x()).times_x();
        let mul_x1 = |v: E256| v.times_x() + v;
        let gx1 = c0 + mul_x1(c1 + mul_x1(c2 + mul_x1(c3)));
        Self { g0: c0, gx, gx1 }
    }

    /// Evaluate unique degree-3 polynomial `g(t)` with `g(0)=g0, g(1)=claim+g0, g(x)=gx, g(x+1)=gx1` at `r`.
    /// Uses precomputed exact barycentric / Newton coefficients over `{0, 1, x, x+1}`!
    pub fn eval(&self, claim: E256, r: E256) -> E256 {
        let g0 = self.g0;
        let g1 = claim + g0;
        let gx = self.gx;
        let gx1 = self.gx1;
        // Points: p0=0, p1=1, p2=x, p3=x+1 (in K!)
        let x = K::X;
        let x1 = K(3); // x + 1
        // Divided differences (char 2!):
        // d0 = g0
        // d1 = (g1 + g0) / 1 = g1 + g0
        // f[1, x] = (gx + g1) / (x + 1)
        // f[x, x+1] = (gx1 + gx) / 1 = gx1 + gx
        let d0 = g0;
        let d1 = g0 + g1;
        let x_inv = x.inv();
        let x1_inv = x1.inv();
        let f12 = (gx + g1) * x1_inv;
        let f23 = gx + gx1;
        // d2 = f[0, 1, x] = (f[1, x] + f[0, 1]) / x
        let d2 = (f12 + d1) * x_inv;
        // f[1, x, x+1] = (f[x, x+1] + f[1, x]) / x
        let f123 = (f23 + f12) * x_inv;
        // d3 = f[0, 1, x, x+1] = (f[1, x, x+1] + d2) / (x + 1)
        let d3 = (f123 + d2) * x1_inv;
        // Newton form: d0 + r * (d1 + (r + 1) * (d2 + (r + x) * d3))
        d0 + r * (d1 + (r + E256::ONE) * (d2 + (r + E256::from(x)) * d3))
    }

    pub fn write(&self, w: &mut ByteWriter) {
        w.write_e256(self.g0);
        w.write_e256(self.gx);
        w.write_e256(self.gx1);
    }

    pub fn read(r: &mut ByteReader<'_>) -> Result<Self, CodecError> {
        Ok(Self {
            g0: r.read_e256()?,
            gx: r.read_e256()?,
            gx1: r.read_e256()?,
        })
    }
}

/// Degree-2 sumcheck message: evaluations at `0` and `x` (`g(1) = claim + g(0)`).
#[derive(Clone, Copy, Debug)]
pub struct Deg2Msg {
    pub g0: E256,
    pub gx: E256,
}

impl Deg2Msg {
    pub fn eval(&self, claim: E256, r: E256) -> E256 {
        let g0 = self.g0;
        let g1 = claim + g0;
        let gx = self.gx;
        let pt2 = E256::from(K::X);
        let denom_inv = (K::X.square() + K::X).inv();
        let c2 = (gx + g0 + (g0 + g1) * pt2) * denom_inv;
        let c1 = g0 + g1 + c2;
        g0 + c1 * r + c2 * r.square()
    }

    pub fn write(&self, w: &mut ByteWriter) {
        w.write_e256(self.g0);
        w.write_e256(self.gx);
    }

    pub fn read(r: &mut ByteReader<'_>) -> Result<Self, CodecError> {
        Ok(Self {
            g0: r.read_e256()?,
            gx: r.read_e256()?,
        })
    }
}

/// Normalized quadratic cofactor sumcheck message (`c0 = h(0)`, `c2 = h(inf)`),
/// where `(1 + r) * h(0) + r * h(1) == claim` gives `c1 = (claim + c0) / r + c2`.
/// Saves 32 bytes per pack round over `Deg3Msg` (`-6.8 KiB` at `b = 21`) with identical soundness!
#[derive(Clone, Copy, Debug)]
pub struct NormQuadMsg {
    pub h0: E256,
    pub h_inf: E256,
}

impl NormQuadMsg {
    #[inline(always)]
    pub fn eval(&self, claim: E256, r: E256, chal: E256) -> E256 {
        let c0 = self.h0;
        let c2 = self.h_inf;
        let c1 = (claim + c0) * r.inv() + c2;
        c0 + c1 * chal + c2 * chal.square()
    }

    pub fn write(&self, w: &mut ByteWriter) {
        w.write_e256(self.h0);
        w.write_e256(self.h_inf);
    }

    pub fn read(r: &mut ByteReader<'_>) -> Result<Self, CodecError> {
        Ok(Self {
            h0: r.read_e256()?,
            h_inf: r.read_e256()?,
        })
    }
}

// =============================================================================
// 5. Depth-12 Keccak-f[1600] GKR Proof Structures, Prover, & Verifier
// =============================================================================

#[derive(Clone, Debug)]
pub struct GkrLayerProof {
    /// Degree-46 polynomial `G(X)` in `E256[X]`.
    pub g_poly: [E256; 47],
    /// Normalized quadratic cofactor rounds (`b - 4` for layer 0, `b - 3` for layers `1..12`), LSB-first!
    pub pack_msgs: Vec<NormQuadMsg>,
    /// Layer 0 final `seg` degree-3 round (`lambda(X) = (1+X)*lam_mid + X*alpha_seg*lam_out`); `None` for `d >= 1`.
    pub d0_seg_msg: Option<Deg3Msg>,
    /// `11` degree-3 local position rounds over `j in 0..2048`.
    pub pos_msgs: [Deg3Msg; 11],
    /// Final 3 evaluations `(e0, e1, e2)` of `S` at `(f_pack, f_pos + {0, 1, 2})`.
    pub evals: [E256; 3],
}

/// Output digest width mode for Depth-12 Standard 24-Round Keccak-f[1600] GKR:
/// - `Xmss2Lanes`: 128-bit digest (`output_state[0..2]` at slots `26..28`, ZERO mask sumcheck)
/// - `Keccak384_6Lanes`: 384-bit Keccak-384 digest (`output_state[0..6]` at slots `25..31`, 3-round mask sumcheck)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GkrOutMode {
    Xmss2Lanes,
    Keccak384_6Lanes,
}

#[derive(Clone, Debug)]
pub struct KeccakGkrProof {
    /// Claimed half-0 (`mid_state`) initial value before 5-round mask sumcheck.
    pub c_mid: E256,
    /// 5-round degree-2 sumcheck masking out slots `57..64` from `mid_state` (slots `32..57`).
    pub mid_mask_sc: Vec<Deg2Msg>,
    /// 64 bit-slice evaluations of `mid_state` at `p_mid`.
    pub s_mid: [E256; 64],
    /// Claimed half-1 (`output_state[0..6]`) value before 3-round mask sumcheck (only used in `Keccak384_6Lanes`).
    pub c_out: E256,
    /// 3-round degree-2 sumcheck masking `o in 1..=6` in slots `24..32` (empty in `Xmss2Lanes`, len 3 in `Keccak384_6Lanes`).
    pub out_mask_sc: Vec<Deg2Msg>,
    /// 64 bit-slice evaluations of `output_state` at `p_out`.
    pub s_out: [E256; 64],
    /// 12 GKR layers (layer `d` proves rounds `11 - d` of half 0 AND `23 - d` of half 1).
    pub layers: Vec<GkrLayerProof>,
    /// 10-round degree-2 sumcheck reducing terminal GKR claim over `(i: 4b, seg: 1b, lane: 5b)`.
    pub end_sc: Vec<Deg2Msg>,
    /// 64 bit-slice evaluations at `(r_end_pack, r_i, r_s, r_l)`.
    pub s_end: [E256; 64],
}

impl KeccakGkrProof {
    pub fn write(&self, w: &mut ByteWriter) {
        self.write_with_mode(w, GkrOutMode::Xmss2Lanes);
    }

    pub fn write_with_mode(&self, w: &mut ByteWriter, mode: GkrOutMode) {
        w.write_e256(self.c_mid);
        w.write_u32(self.mid_mask_sc.len() as u32);
        for m in &self.mid_mask_sc {
            m.write(w);
        }
        for &v in &self.s_mid {
            w.write_e256(v);
        }
        if mode == GkrOutMode::Keccak384_6Lanes {
            w.write_e256(self.c_out);
            w.write_u32(self.out_mask_sc.len() as u32);
            for m in &self.out_mask_sc {
                m.write(w);
            }
        }
        for &v in &self.s_out {
            w.write_e256(v);
        }
        w.write_u32(self.layers.len() as u32);
        for (d, layer) in self.layers.iter().enumerate() {
            for &c in &layer.g_poly {
                w.write_e256(c);
            }
            w.write_u32(layer.pack_msgs.len() as u32);
            for m in &layer.pack_msgs {
                m.write(w);
            }
            if d == 0 {
                layer
                    .d0_seg_msg
                    .expect("layer 0 requires d0_seg_msg")
                    .write(w);
            }
            for m in &layer.pos_msgs {
                m.write(w);
            }
            for &e in &layer.evals {
                w.write_e256(e);
            }
        }
        w.write_u32(self.end_sc.len() as u32);
        for m in &self.end_sc {
            m.write(w);
        }
        for &v in &self.s_end {
            w.write_e256(v);
        }
    }

    pub fn read(r: &mut ByteReader<'_>, b: usize) -> Result<Self, CodecError> {
        Self::read_with_mode(r, b, GkrOutMode::Xmss2Lanes)
    }

    pub fn read_with_mode(
        r: &mut ByteReader<'_>,
        b: usize,
        mode: GkrOutMode,
    ) -> Result<Self, CodecError> {
        let c_mid = r.read_e256()?;
        let mid_len = r.read_u32()? as usize;
        if mid_len != 5 {
            return Err(CodecError::InvalidLength);
        }
        let mut mid_mask_sc = Vec::with_capacity(5);
        for _ in 0..5 {
            mid_mask_sc.push(Deg2Msg::read(r)?);
        }
        let mut s_mid = [E256::ZERO; 64];
        for v in &mut s_mid {
            *v = r.read_e256()?;
        }
        let (c_out, out_mask_sc) = if mode == GkrOutMode::Keccak384_6Lanes {
            let co = r.read_e256()?;
            let olen = r.read_u32()? as usize;
            if olen != 3 {
                return Err(CodecError::InvalidLength);
            }
            let mut osc = Vec::with_capacity(3);
            for _ in 0..3 {
                osc.push(Deg2Msg::read(r)?);
            }
            (co, osc)
        } else {
            (E256::ZERO, Vec::new())
        };
        let mut s_out = [E256::ZERO; 64];
        for v in &mut s_out {
            *v = r.read_e256()?;
        }
        let num_layers = r.read_u32()? as usize;
        if num_layers != 12 {
            return Err(CodecError::InvalidLength);
        }
        let mut layers = Vec::with_capacity(12);
        for d in 0..12 {
            let mut g_poly = [E256::ZERO; 47];
            for c in &mut g_poly {
                *c = r.read_e256()?;
            }
            let expected_pack = if d == 0 { b - 4 } else { b - 3 };
            let pack_len = r.read_u32()? as usize;
            if pack_len != expected_pack {
                return Err(CodecError::InvalidLength);
            }
            let mut pack_msgs = Vec::with_capacity(pack_len);
            for _ in 0..pack_len {
                pack_msgs.push(NormQuadMsg::read(r)?);
            }
            let d0_seg_msg = if d == 0 {
                Some(Deg3Msg::read(r)?)
            } else {
                None
            };
            let mut pos_msgs = [Deg3Msg {
                g0: E256::ZERO,
                gx: E256::ZERO,
                gx1: E256::ZERO,
            }; 11];
            for m in &mut pos_msgs {
                *m = Deg3Msg::read(r)?;
            }
            let evals = [r.read_e256()?, r.read_e256()?, r.read_e256()?];
            layers.push(GkrLayerProof {
                g_poly,
                pack_msgs,
                d0_seg_msg,
                pos_msgs,
                evals,
            });
        }
        let end_len = r.read_u32()? as usize;
        if end_len != 10 {
            return Err(CodecError::InvalidLength);
        }
        let mut end_sc = Vec::with_capacity(10);
        for _ in 0..10 {
            end_sc.push(Deg2Msg::read(r)?);
        }
        let mut s_end = [E256::ZERO; 64];
        for v in &mut s_end {
            *v = r.read_e256()?;
        }
        Ok(Self {
            c_mid,
            mid_mask_sc,
            s_mid,
            c_out,
            out_mask_sc,
            s_out,
            layers,
            end_sc,
            s_end,
        })
    }
}

/// The 3 bit-slice claim points `(p_mid, p_out, p_end)` (each of length `b + 6`) produced by `KeccakGkr`.
#[derive(Clone, Debug)]
pub struct GkrBitSliceClaims {
    pub p_mid: Vec<E256>,
    pub s_mid: [E256; 64],
    pub p_out: Vec<E256>,
    pub s_out: [E256; 64],
    pub p_end: Vec<E256>,
    pub s_end: [E256; 64],
}

/// Evaluate all 64 bit-slices `Q_{0..63}` of `witness_k` at a single `(b + 6)`-coord point `point`.
/// Uses `u64` bitmask accumulation (zero `E256` multiplications — pure conditional XORs!).
#[cfg(test)]
fn eval_64_bit_slices(witness_k: &[K], point: &[E256]) -> [E256; 64] {
    let eq = eq_table_e256(point);
    debug_assert_eq!(witness_k.len(), eq.len());
    if witness_k.len() >= 4096 {
        witness_k
            .par_chunks(1024)
            .zip(eq.par_chunks(1024))
            .map(|(wc, ec)| {
                let mut acc = [E256::ZERO; 64];
                for (&w, &e) in wc.iter().zip(ec) {
                    let mut bits = w.0;
                    while bits != 0 {
                        let z = bits.trailing_zeros() as usize;
                        acc[z] += e;
                        bits &= bits - 1;
                    }
                }
                acc
            })
            .reduce(
                || [E256::ZERO; 64],
                |mut a, b| {
                    for z in 0..64 {
                        a[z] += b[z];
                    }
                    a
                },
            )
    } else {
        let mut acc = [E256::ZERO; 64];
        for (&w, &e) in witness_k.iter().zip(&eq) {
            let mut bits = w.0;
            while bits != 0 {
                let z = bits.trailing_zeros() as usize;
                acc[z] += e;
                bits &= bits - 1;
            }
        }
        acc
    }
}

/// Zero-copy view over `1` or `M = 2^{m_log}` equal-sized batch witnesses (`2^{b_per_batch + 6}` each),
/// presenting a single virtual hypercube of `2^{b_per_batch + m_log}` permutations with ZERO copy!
#[derive(Clone, Copy)]
pub(crate) struct WitnessView<'a> {
    batches: &'a [&'a [K]],
    b_per_batch: usize,
    inb_mask: usize,
}

impl<'a> WitnessView<'a> {
    pub(crate) fn multi(batches: &'a [&'a [K]], b_per_batch: usize) -> Self {
        debug_assert!(batches.len().is_power_of_two());
        Self {
            batches,
            b_per_batch,
            inb_mask: (1usize << b_per_batch) - 1,
        }
    }

    #[inline(always)]
    pub(crate) fn row(&self, perm: usize) -> &'a [K] {
        let m = perm >> self.b_per_batch;
        let inb = perm & self.inb_mask;
        let off = inb << SLOTS_LOG;
        &self.batches[m][off..off + SLOTS_PER_PERM]
    }
}

#[inline(always)]
fn e256_to_words(e: E256) -> [u64; 4] {
    [e.c0.c0, e.c0.c1, e.c1.c0, e.c1.c1]
}

#[allow(dead_code)]
#[inline(always)]
fn words_to_e256(w: [u64; 4]) -> E256 {
    E256::from_limbs(w)
}

/// Build an 8-table 256-entry M4RI-8 byte-sum LUT for up to 64 `E256` weights (`64 KiB`, L2-hot!).
#[allow(dead_code)]
#[inline(always)]
fn build_m4ri8_eq_lut(eq_slice: &[E256], lut: &mut [[[u64; 4]; 256]; 8]) {
    let n = eq_slice.len().min(64);
    for b in 0..8 {
        lut[b][0] = [0u64; 4];
        for bit in 0..8 {
            let idx = (b << 3) | bit;
            let w = if idx < n {
                e256_to_words(eq_slice[idx])
            } else {
                [0u64; 4]
            };
            let step = 1usize << bit;
            for j in 0..step {
                let prev = lut[b][j];
                lut[b][step + j] = [
                    prev[0] ^ w[0],
                    prev[1] ^ w[1],
                    prev[2] ^ w[2],
                    prev[3] ^ w[3],
                ];
            }
        }
    }
}

/// Accumulate `sum_{t < 64} bit_z(vals[t]) * eq[t]` for all `z in 0..64` via AVX-512 `transpose64` + AVX2 M4RI-8 LUT!
#[allow(dead_code)]
#[inline(always)]
fn accum_transposed_m4ri8(
    acc: &mut [[u64; 4]; 64],
    vals: &mut [u64; 64],
    lut: &[[[u64; 4]; 256]; 8],
) {
    crate::keccak_gkr_hc2::transpose64(vals);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        for z in 0..64 {
            let m = vals[z];
            if m == 0 {
                continue;
            }
            let ld = |b: usize, idx: usize| {
                _mm256_loadu_si256(lut[b][idx].as_ptr().cast::<__m256i>())
            };
            let v01 = _mm256_xor_si256(ld(0, (m & 0xff) as usize), ld(1, ((m >> 8) & 0xff) as usize));
            let v23 = _mm256_xor_si256(ld(2, ((m >> 16) & 0xff) as usize), ld(3, ((m >> 24) & 0xff) as usize));
            let v45 = _mm256_xor_si256(ld(4, ((m >> 32) & 0xff) as usize), ld(5, ((m >> 40) & 0xff) as usize));
            let v67 = _mm256_xor_si256(ld(6, ((m >> 48) & 0xff) as usize), ld(7, (m >> 56) as usize));
            let sum = _mm256_xor_si256(_mm256_xor_si256(v01, v23), _mm256_xor_si256(v45, v67));
            let cur = _mm256_loadu_si256(acc[z].as_ptr().cast::<__m256i>());
            _mm256_storeu_si256(acc[z].as_mut_ptr().cast::<__m256i>(), _mm256_xor_si256(cur, sum));
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for z in 0..64 {
        let m = vals[z];
        if m == 0 {
            continue;
        }
        let t0 = lut[0][(m & 0xff) as usize];
        let t1 = lut[1][((m >> 8) & 0xff) as usize];
        let t2 = lut[2][((m >> 16) & 0xff) as usize];
        let t3 = lut[3][((m >> 24) & 0xff) as usize];
        let t4 = lut[4][((m >> 32) & 0xff) as usize];
        let t5 = lut[5][((m >> 40) & 0xff) as usize];
        let t6 = lut[6][((m >> 48) & 0xff) as usize];
        let t7 = lut[7][(m >> 56) as usize];
        let dst = &mut acc[z];
        for k in 0..4 {
            dst[k] ^= t0[k] ^ t1[k] ^ t2[k] ^ t3[k] ^ t4[k] ^ t5[k] ^ t6[k] ^ t7[k];
        }
    }
}

/// Build `8 x 32` (`2 KiB` L1d-hot!) AVX-512 GFNI byte-map matrices for up to 64 `E256` weights:
/// `mats[bg][ob]` maps an 8-bit mask `m` (`bit i = bit_z(perm (8*bg + i))`) directly to byte `ob`
/// of `sum_{i=0}^7 ((m >> i) & 1) * eq[8*bg + i]` in ONE `vgf2p8affineqb` instruction for all 64 bits `z`!
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni"
))]
#[inline(always)]
fn build_gfni_eq64_mats(eq: &[E256], mats: &mut [[u64; 32]; 8]) {
    use core::arch::x86_64::*;
    let take = eq.len();
    unsafe {
        let idx = _mm512_loadu_si512(GFNI_TRANSPOSE_PERM_IDX.as_ptr().cast());
        let eye_rev = _mm512_set1_epi64(0x0102_0408_1020_4080u64 as i64);
        for bg in 0..8 {
            let base = 8 * bg;
            if base >= take {
                mats[bg] = [0u64; 32];
                continue;
            }
            let mut limbs = [[0u64; 8]; 4];
            let cnt = (take - base).min(8);
            for i in 0..cnt {
                let e = eq[base + i];
                limbs[0][i] = e.c0.c0;
                limbs[1][i] = e.c0.c1;
                limbs[2][i] = e.c1.c0;
                limbs[3][i] = e.c1.c1;
            }
            let dst = mats[bg].as_mut_ptr();
            for q in 0..4 {
                let v = _mm512_loadu_si512(limbs[q].as_ptr().cast());
                let gathered = _mm512_permutexvar_epi8(idx, v);
                let transposed = _mm512_gf2p8affine_epi64_epi8::<0>(eye_rev, gathered);
                _mm512_storeu_si512(dst.add(8 * q).cast(), transposed);
            }
        }
    }
}

/// Paired 2-column `accum_transposed_gfni` sharing all `8 × 32 = 256` `vpbroadcastq` matrix loads!
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni"
))]
#[inline(always)]
fn accum_transposed_gfni_x2(
    acc0: &mut [core::arch::x86_64::__m512i; 32],
    acc1: &mut [core::arch::x86_64::__m512i; 32],
    col0: &mut [u64; 64],
    col1: &mut [u64; 64],
    mats: &[[u64; 32]; 8],
) {
    use core::arch::x86_64::*;
    crate::keccak_gkr_hc2::transpose64(col0);
    crate::keccak_gkr_hc2::transpose64(col1);
    const DEINT_8X8: [u8; 64] = {
        let mut t = [0u8; 64];
        let mut bg = 0;
        while bg < 8 {
            let mut j = 0;
            while j < 8 {
                t[8 * bg + j] = (8 * j + bg) as u8;
                j += 1;
            }
            bg += 1;
        }
        t
    };
    unsafe {
        #[inline(always)]
        unsafe fn col_to_bp(col: &[u64; 64], perm: __m512i) -> [__m512i; 8] {
            unsafe {
                #[inline(always)]
                unsafe fn tl(x: [__m512i; 4]) -> [__m512i; 4] {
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
                let u: [__m512i; 8] = core::array::from_fn(|k| {
                    _mm512_permutexvar_epi8(perm, _mm512_loadu_si512(col.as_ptr().add(8 * k).cast()))
                });
                let a0 = _mm512_unpacklo_epi64(u[0], u[1]);
                let a1 = _mm512_unpackhi_epi64(u[0], u[1]);
                let a2 = _mm512_unpacklo_epi64(u[2], u[3]);
                let a3 = _mm512_unpackhi_epi64(u[2], u[3]);
                let a4 = _mm512_unpacklo_epi64(u[4], u[5]);
                let a5 = _mm512_unpackhi_epi64(u[4], u[5]);
                let a6 = _mm512_unpacklo_epi64(u[6], u[7]);
                let a7 = _mm512_unpackhi_epi64(u[6], u[7]);
                let ev = tl([a0, a2, a4, a6]);
                let od = tl([a1, a3, a5, a7]);
                [ev[0], od[0], ev[1], od[1], ev[2], od[2], ev[3], od[3]]
            }
        }
        let perm = _mm512_loadu_si512(DEINT_8X8.as_ptr().cast());
        let bp0 = col_to_bp(col0, perm);
        let bp1 = col_to_bp(col1, perm);
        for q in 0..4 {
            let o0 = 8 * q;
            let mut s0: [__m512i; 8] = core::array::from_fn(|o| acc0[o0 + o]);
            let mut s1: [__m512i; 8] = core::array::from_fn(|o| acc1[o0 + o]);
            for bg in (0..8).step_by(2) {
                let (x00, x01) = (bp0[bg], bp0[bg + 1]);
                let (x10, x11) = (bp1[bg], bp1[bg + 1]);
                let (m0, m1) = (&mats[bg], &mats[bg + 1]);
                for o in 0..8 {
                    let mv0 = _mm512_set1_epi64(m0[o0 + o] as i64);
                    let mv1 = _mm512_set1_epi64(m1[o0 + o] as i64);
                    s0[o] = _mm512_ternarylogic_epi64::<0x96>(
                        s0[o],
                        _mm512_gf2p8affine_epi64_epi8::<0>(x00, mv0),
                        _mm512_gf2p8affine_epi64_epi8::<0>(x01, mv1),
                    );
                    s1[o] = _mm512_ternarylogic_epi64::<0x96>(
                        s1[o],
                        _mm512_gf2p8affine_epi64_epi8::<0>(x10, mv0),
                        _mm512_gf2p8affine_epi64_epi8::<0>(x11, mv1),
                    );
                }
            }
            for o in 0..8 {
                acc0[o0 + o] = s0[o];
                acc1[o0 + o] = s1[o];
            }
        }
    }
}

/// Transpose `col: [u64; 64]` (already bit-transposed so `col[z]` holds 8 mask bytes for bit `z`)
/// into 8 `__m512i` byte planes `bp[bg]` (`byte z` of `bp[bg]` == `byte bg` of `col[z]`) and
/// accumulate `sum_{t<64} bit_z(perm t) * eq[t]` directly into `acc_planes: [__m512i; 32]` via
/// AVX-512 `GFNI` (`2 KiB` L1d vs `64 KiB` L2 M4RI-8 LUT -> `6×` faster!).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni"
))]
#[inline(always)]
fn accum_transposed_gfni(
    acc_planes: &mut [core::arch::x86_64::__m512i; 32],
    col: &mut [u64; 64],
    mats: &[[u64; 32]; 8],
) {
    use core::arch::x86_64::*;
    crate::keccak_gkr_hc2::transpose64(col);
    const DEINT_8X8: [u8; 64] = {
        let mut t = [0u8; 64];
        let mut bg = 0;
        while bg < 8 {
            let mut j = 0;
            while j < 8 {
                t[8 * bg + j] = (8 * j + bg) as u8;
                j += 1;
            }
            bg += 1;
        }
        t
    };
    unsafe {
        #[inline(always)]
        unsafe fn transpose_lanes(x: [__m512i; 4]) -> [__m512i; 4] {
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
        let perm = _mm512_loadu_si512(DEINT_8X8.as_ptr().cast());
        let u: [__m512i; 8] = core::array::from_fn(|k| {
            _mm512_permutexvar_epi8(perm, _mm512_loadu_si512(col.as_ptr().add(8 * k).cast()))
        });
        let a0 = _mm512_unpacklo_epi64(u[0], u[1]);
        let a1 = _mm512_unpackhi_epi64(u[0], u[1]);
        let a2 = _mm512_unpacklo_epi64(u[2], u[3]);
        let a3 = _mm512_unpackhi_epi64(u[2], u[3]);
        let a4 = _mm512_unpacklo_epi64(u[4], u[5]);
        let a5 = _mm512_unpackhi_epi64(u[4], u[5]);
        let a6 = _mm512_unpacklo_epi64(u[6], u[7]);
        let a7 = _mm512_unpackhi_epi64(u[6], u[7]);
        let ev = transpose_lanes([a0, a2, a4, a6]);
        let od = transpose_lanes([a1, a3, a5, a7]);
        let bp = [ev[0], od[0], ev[1], od[1], ev[2], od[2], ev[3], od[3]];

        for half_o in 0..2 {
            let o0 = half_o * 16;
            let mut acc: [__m512i; 16] = core::array::from_fn(|o| acc_planes[o0 + o]);
            for bg in (0..8).step_by(2) {
                let (x0, x1) = (bp[bg], bp[bg + 1]);
                let (m0, m1) = (&mats[bg], &mats[bg + 1]);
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
                acc_planes[o0 + o] = acc[o];
            }
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni"
))]
#[inline(always)]
fn gfni_planes_to_e256_64(planes: &[core::arch::x86_64::__m512i; 32]) -> [E256; 64] {
    use core::arch::x86_64::*;
    let mut raw = [[0u8; 64]; 32];
    unsafe {
        for ob in 0..32 {
            _mm512_storeu_si512(raw[ob].as_mut_ptr().cast(), planes[ob]);
        }
    }
    core::array::from_fn(|z| {
        let bytes: [u8; 32] = core::array::from_fn(|ob| raw[ob][z]);
        E256::from_le_bytes(&bytes)
    })
}

/// Fused single-pass fold of `SLOT_MID_BASE..+32` AND `out_base..+out_count` using AVX-512 `transpose64` + `GFNI`!
fn fold_perm_bits_mid_and_out(
    view: WitnessView<'_>,
    eq_perm: &[E256],
    out_base: usize,
    out_count: usize,
) -> (Vec<[E256; 64]>, Vec<[E256; 64]>) {
    let n_perms = eq_perm.len();
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni"
    ))]
    {
        use core::arch::x86_64::*;
        let chunk = (n_perms / rayon::current_num_threads().max(1)).clamp(64, 32768);
        let chunk = ((chunk + 63) & !63).max(64);
        let z0 = unsafe { _mm512_setzero_si512() };
        let (mid_raw, out_raw) = eq_perm
            .par_chunks(chunk)
            .enumerate()
            .fold(
                || {
                    (
                        vec![[z0; 32]; 32],
                        vec![[z0; 32]; out_count],
                        [[0u64; 32]; 8],
                        vec![[0u64; 64]; 25 + out_count],
                    )
                },
                |(mut m_acc, mut o_acc, mut mats, mut cols64), (cid, eq_c)| {
                    let p0 = cid * chunk;
                    let mut off = 0usize;
                    while off < eq_c.len() {
                        let take = (eq_c.len() - off).min(64);
                        build_gfni_eq64_mats(&eq_c[off..off + take], &mut mats);
                        if take < 64 {
                            for l in 0..(25 + out_count) {
                                cols64[l][take..64].fill(0);
                            }
                        }
                        for t in 0..take {
                            let row = view.row(p0 + off + t);
                            for lane in 0..out_count {
                                cols64[lane][t] = row[out_base + lane].0;
                            }
                            for lane in 0..25 {
                                cols64[out_count + lane][t] = row[SLOT_MID_BASE + lane].0;
                            }
                        }
                        let mut lane = 0usize;
                        while lane + 1 < out_count {
                            let (a0, a1) = o_acc.split_at_mut(lane + 1);
                            let (c0, c1) = cols64.split_at_mut(lane + 1);
                            accum_transposed_gfni_x2(&mut a0[lane], &mut a1[0], &mut c0[lane], &mut c1[0], &mats);
                            lane += 2;
                        }
                        if lane < out_count {
                            accum_transposed_gfni(&mut o_acc[lane], &mut cols64[lane], &mats);
                        }
                        let mut lane = 0usize;
                        while lane + 1 < 25 {
                            let (a0, a1) = m_acc.split_at_mut(lane + 1);
                            let (c0, c1) = cols64.split_at_mut(out_count + lane + 1);
                            accum_transposed_gfni_x2(
                                &mut a0[lane],
                                &mut a1[0],
                                &mut c0[out_count + lane],
                                &mut c1[0],
                                &mats,
                            );
                            lane += 2;
                        }
                        accum_transposed_gfni(&mut m_acc[24], &mut cols64[out_count + 24], &mats);
                        off += take;
                    }
                    (m_acc, o_acc, mats, cols64)
                },
            )
            .map(|(m, o, _, _)| (m, o))
            .reduce(
                || (vec![[z0; 32]; 32], vec![[z0; 32]; out_count]),
                |(mut ma, mut oa), (mb, ob)| {
                    unsafe {
                        for l in 0..25 {
                            for k in 0..32 {
                                ma[l][k] = _mm512_xor_si512(ma[l][k], mb[l][k]);
                            }
                        }
                        for l in 0..out_count {
                            for k in 0..32 {
                                oa[l][k] = _mm512_xor_si512(oa[l][k], ob[l][k]);
                            }
                        }
                    }
                    (ma, oa)
                },
            );
        let mid = mid_raw.iter().map(gfni_planes_to_e256_64).collect();
        let out = out_raw.iter().map(gfni_planes_to_e256_64).collect();
        return (mid, out);
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni"
    )))]
    {
        let chunk = (n_perms / rayon::current_num_threads().max(1)).clamp(64, 32768);
        let chunk = ((chunk + 63) & !63).max(64);
        let (mid_raw, out_raw) = eq_perm
            .par_chunks(chunk)
            .enumerate()
            .fold(
                || {
                    (
                        vec![[[0u64; 4]; 64]; 32],
                        vec![[[0u64; 4]; 64]; out_count],
                        Box::new([[[0u64; 4]; 256]; 8]),
                        vec![[0u64; 64]; 25 + out_count],
                    )
                },
                |(mut m_acc, mut o_acc, mut lut, mut cols64), (cid, eq_c)| {
                    let p0 = cid * chunk;
                    let mut off = 0usize;
                    while off < eq_c.len() {
                        let take = (eq_c.len() - off).min(64);
                        build_m4ri8_eq_lut(&eq_c[off..off + take], &mut lut);
                        for l in 0..(25 + out_count) {
                            cols64[l].fill(0);
                        }
                        for t in 0..take {
                            let row = view.row(p0 + off + t);
                            for lane in 0..out_count {
                                cols64[lane][t] = row[out_base + lane].0;
                            }
                            for lane in 0..25 {
                                cols64[out_count + lane][t] = row[SLOT_MID_BASE + lane].0;
                            }
                        }
                        for lane in 0..out_count {
                            accum_transposed_m4ri8(&mut o_acc[lane], &mut cols64[lane], &lut);
                        }
                        for lane in 0..25 {
                            accum_transposed_m4ri8(
                                &mut m_acc[lane],
                                &mut cols64[out_count + lane],
                                &lut,
                            );
                        }
                        off += take;
                    }
                    (m_acc, o_acc, lut, cols64)
                },
            )
            .map(|(m, o, _, _)| (m, o))
            .reduce(
                || (vec![[[0u64; 4]; 64]; 32], vec![[[0u64; 4]; 64]; out_count]),
                |(mut ma, mut oa), (mb, ob)| {
                    for l in 0..25 {
                        for z in 0..64 {
                            for k in 0..4 {
                                ma[l][z][k] ^= mb[l][z][k];
                            }
                        }
                    }
                    for l in 0..out_count {
                        for z in 0..64 {
                            for k in 0..4 {
                                oa[l][z][k] ^= ob[l][z][k];
                            }
                        }
                    }
                    (ma, oa)
                },
            );
        let mid = mid_raw
            .into_iter()
            .map(|lane| core::array::from_fn(|z| words_to_e256(lane[z])))
            .collect();
        let out = out_raw
            .into_iter()
            .map(|lane| core::array::from_fn(|z| words_to_e256(lane[z])))
            .collect();
        (mid, out)
    }
}

/// Compute `T[i][seg][lane][z] = sum_{pack} eq_pack[pack] * bit_z(Q((pack<<4)|i, (seg<<5)|lane))`
/// for `i in 0..16, seg in 0..2, lane in 0..32` (`1,024` entries of `[E256; 64]`).
/// Uses ONE sequential DRAM pass per 64-pack tile + AVX-512 `transpose64` + `GFNI` (`2 KiB` L1d!).
fn fold_pack_bits_1024(view: WitnessView<'_>, eq_pack: &[E256]) -> Vec<[E256; 64]> {
    let n_packs = eq_pack.len();
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni"
    ))]
    {
        use core::arch::x86_64::*;
        // Keep `chunk_packs >= 2048` so small `b = 18` uses `8` chunks (`16 MiB` total acc vs `64 MiB`!)
        // and `b = 21` uses `16-32` chunks (`16` threads × `2 MiB`)!
        let target_chunks = (n_packs / 2048).clamp(1, rayon::current_num_threads().min(16).max(1));
        let chunk_packs = (((n_packs / target_chunks) + 63) & !63).max(64);
        let z0 = unsafe { _mm512_setzero_si512() };
        let (raw, _) = eq_pack
            .par_chunks(chunk_packs)
            .enumerate()
            .fold(
                || {
                    (
                        vec![[z0; 32]; 1024],
                        [[0u64; 32]; 8],
                        vec![[0u64; 64]; 1024],
                        vec![0u64; 1024],
                        vec![0u64; 1024],
                    )
                },
                |(mut acc, mut mats, mut tile_cols, mut any_mask, mut used_mask),
                 (cid, eq_chunk)| {
                    let p_base = cid * chunk_packs;
                    let mut tile_off = 0usize;
                    while tile_off < eq_chunk.len() {
                        let tile_len = (eq_chunk.len() - tile_off).min(64);
                        build_gfni_eq64_mats(&eq_chunk[tile_off..tile_off + tile_len], &mut mats);
                        let tile_p0 = p_base + tile_off;
                        if tile_len < 64 {
                            for col in tile_cols.iter_mut() {
                                col[tile_len..64].fill(0);
                            }
                        }
                        any_mask.fill(0);
                        for t in 0..tile_len {
                            let perm_base = (tile_p0 + t) << 4;
                            for i in 0..16 {
                                let row = view.row(perm_base | i);
                                let idx_base = i << 6;
                                for slot in 0..64 {
                                    let v = row[slot].0;
                                    tile_cols[idx_base + slot][t] = v;
                                    any_mask[idx_base + slot] |= v;
                                }
                            }
                        }
                        let mut prev_nz: Option<usize> = None;
                        for idx in 0..1024 {
                            if any_mask[idx] != 0 {
                                used_mask[idx] |= any_mask[idx];
                                if let Some(p_idx) = prev_nz.take() {
                                    let (a0, a1) = acc.split_at_mut(idx);
                                    let (c0, c1) = tile_cols.split_at_mut(idx);
                                    accum_transposed_gfni_x2(&mut a0[p_idx], &mut a1[0], &mut c0[p_idx], &mut c1[0], &mats);
                                } else {
                                    prev_nz = Some(idx);
                                }
                            }
                        }
                        if let Some(p_idx) = prev_nz {
                            accum_transposed_gfni(&mut acc[p_idx], &mut tile_cols[p_idx], &mats);
                        }
                        tile_off += tile_len;
                    }
                    (acc, mats, tile_cols, any_mask, used_mask)
                },
            )
            .map(|(acc, _, _, _, used)| (acc, used))
            .reduce(
                || (vec![[z0; 32]; 1024], vec![0u64; 1024]),
                |(mut a, mut ua), (b, ub)| {
                    unsafe {
                        for idx in 0..1024 {
                            if ub[idx] != 0 {
                                ua[idx] |= ub[idx];
                                for k in 0..32 {
                                    a[idx][k] = _mm512_xor_si512(a[idx][k], b[idx][k]);
                                }
                            }
                        }
                    }
                    (a, ua)
                },
            );
        return raw.iter().map(gfni_planes_to_e256_64).collect();
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni"
    )))]
    {
        let chunk_packs = (n_packs / rayon::current_num_threads().max(1)).clamp(64, 8192);
        let chunk_packs = ((chunk_packs + 63) & !63).max(64);
        let (raw, _) = eq_pack
            .par_chunks(chunk_packs)
            .enumerate()
            .fold(
                || {
                    (
                        vec![[[0u64; 4]; 64]; 1024],
                        Box::new([[[0u64; 4]; 256]; 8]),
                        vec![[0u64; 64]; 1024],
                        vec![0u64; 1024],
                        vec![0u64; 1024],
                    )
                },
                |(mut acc, mut lut, mut tile_cols, mut any_mask, mut used_mask),
                 (cid, eq_chunk)| {
                    let p_base = cid * chunk_packs;
                    let mut tile_off = 0usize;
                    while tile_off < eq_chunk.len() {
                        let tile_len = (eq_chunk.len() - tile_off).min(64);
                        build_m4ri8_eq_lut(&eq_chunk[tile_off..tile_off + tile_len], &mut lut);
                        let tile_p0 = p_base + tile_off;
                        if tile_len < 64 {
                            for col in tile_cols.iter_mut() {
                                col[tile_len..64].fill(0);
                            }
                        }
                        any_mask.fill(0);
                        for t in 0..tile_len {
                            let perm_base = (tile_p0 + t) << 4;
                            for i in 0..16 {
                                let row = view.row(perm_base | i);
                                let idx_base = i << 6;
                                for slot in 0..64 {
                                    let v = row[slot].0;
                                    tile_cols[idx_base + slot][t] = v;
                                    any_mask[idx_base + slot] |= v;
                                }
                            }
                        }
                        for idx in 0..1024 {
                            if any_mask[idx] != 0 {
                                used_mask[idx] |= any_mask[idx];
                                accum_transposed_m4ri8(&mut acc[idx], &mut tile_cols[idx], &lut);
                            }
                        }
                        tile_off += tile_len;
                    }
                    (acc, lut, tile_cols, any_mask, used_mask)
                },
            )
            .map(|(acc, _, _, _, used)| (acc, used))
            .reduce(
                || (vec![[[0u64; 4]; 64]; 1024], vec![0u64; 1024]),
                |(mut a, mut ua), (b, ub)| {
                    for idx in 0..1024 {
                        if ub[idx] != 0 {
                            ua[idx] |= ub[idx];
                            for z in 0..64 {
                                for k in 0..4 {
                                    a[idx][z][k] ^= b[idx][z][k];
                                }
                            }
                        }
                    }
                    (a, ua)
                },
            );
        raw.into_iter()
            .map(|lane| core::array::from_fn(|z| words_to_e256(lane[z])))
            .collect()
    }
}

/// Run the full 12-layer Depth-12 Standard 24-Round Keccak-f[1600] GKR Prover (XMSS 2-lane 128-bit output)!
pub fn prove_keccak_gkr(
    witness_k: &[K],
    b: usize,
    tr: &mut Transcript,
) -> (KeccakGkrProof, GkrBitSliceClaims) {
    prove_keccak_gkr_mode(witness_k, b, GkrOutMode::Xmss2Lanes, tr)
}

/// Run the full 12-layer Depth-12 Standard 24-Round Keccak-f[1600] GKR Prover for Keccak-384
/// (`output_state[0..6]` at slots `25..31`, 384-bit digests for `merkle_wrap`!).
pub fn prove_keccak_gkr_384(
    witness_k: &[K],
    b: usize,
    tr: &mut Transcript,
) -> (KeccakGkrProof, GkrBitSliceClaims) {
    prove_keccak_gkr_mode(witness_k, b, GkrOutMode::Keccak384_6Lanes, tr)
}

pub fn prove_keccak_gkr_mode(
    witness_k: &[K],
    b: usize,
    mode: GkrOutMode,
    tr: &mut Transcript,
) -> (KeccakGkrProof, GkrBitSliceClaims) {
    let slice = [witness_k];
    let (proof, claims, _arena) = prove_keccak_gkr_mode_view(WitnessView::multi(&slice, b), b, mode, tr);
    (proof, claims)
}

/// Run ONE single Depth-12 Standard 24-Round Keccak-f[1600] GKR across `M = 2^{m_log}` equal-height
/// batches (`b_tot = b_per_batch + m_log`, ZERO witness concatenation copy!).
pub fn prove_keccak_gkr_batched(
    witnesses_k: &[&[K]],
    b_per_batch: usize,
    tr: &mut Transcript,
) -> (KeccakGkrProof, GkrBitSliceClaims) {
    let (proof, claims, _arena) = prove_keccak_gkr_batched_with_arena(witnesses_k, b_per_batch, tr);
    (proof, claims)
}

pub fn prove_keccak_gkr_batched_with_arena(
    witnesses_k: &[&[K]],
    b_per_batch: usize,
    tr: &mut Transcript,
) -> (KeccakGkrProof, GkrBitSliceClaims, Option<Vec<E256>>) {
    let m = witnesses_k.len();
    assert!(m.is_power_of_two() && m >= 1);
    let b_tot = b_per_batch + m.trailing_zeros() as usize;
    prove_keccak_gkr_mode_view(
        WitnessView::multi(witnesses_k, b_per_batch),
        b_tot,
        GkrOutMode::Xmss2Lanes,
        tr,
    )
}

fn prove_keccak_gkr_mode_view(
    view: WitnessView<'_>,
    b: usize,
    mode: GkrOutMode,
    tr: &mut Transcript,
) -> (KeccakGkrProof, GkrBitSliceClaims, Option<Vec<E256>>) {
    assert!(b >= 4);
    let n_perms = 1usize << b;
    let n_packs = 1usize << (b - 4);
    let n_half_packs = 2 * n_packs; // `2^{b - 3}` half-packs (`seg=0` then `seg=1`)
    debug_assert_eq!(view.batches.len() * (1usize << view.b_per_batch), n_perms);
    let (out_lanes, _out_bits, out_groups) = match mode {
        GkrOutMode::Xmss2Lanes => (2usize, 128usize, 16usize),
        GkrOutMode::Keccak384_6Lanes => (6usize, 384usize, 48usize),
    };

    // 1. Sample initial query point for Half 0 (`mid_state[0..25]`) and Half 1 (`output_state[0..out_lanes]`).
    let r_pack: Vec<E256> = (0..(b - 4)).map(|_| tr.challenge_e256()).collect();
    let r_inpack: Vec<E256> = (0..4).map(|_| tr.challenge_e256()).collect();
    let r_mid_lane: Vec<E256> = (0..5).map(|_| tr.challenge_e256()).collect();
    let r_mid_bit: Vec<E256> = (0..6).map(|_| tr.challenge_e256()).collect();
    let r_out_lane: Vec<E256> = match mode {
        GkrOutMode::Xmss2Lanes => vec![tr.challenge_e256()],
        GkrOutMode::Keccak384_6Lanes => (0..3).map(|_| tr.challenge_e256()).collect(),
    };
    let r_out_bit: Vec<E256> = (0..6).map(|_| tr.challenge_e256()).collect();
    let alpha_seg = tr.challenge_e256();

    // 2. Build `lambda_mid[0..1600]` and `lambda_out[0..1600]` (zero for `j >= out_bits`).
    let eq_mid_lane = eq_table_e256(&r_mid_lane);
    let eq_mid_bit = eq_table_e256(&r_mid_bit);
    let eq_out_lane = eq_table_e256(&r_out_lane);
    let eq_out_bit = eq_table_e256(&r_out_bit);
    let mut lambda_mid = vec![E256::ZERO; 1600];
    for lane in 0..25 {
        let el = eq_mid_lane[lane];
        for z in 0..64 {
            lambda_mid[(lane << 6) | z] = el * eq_mid_bit[z];
        }
    }
    let mut lambda_out = vec![E256::ZERO; 1600];
    for lane in 0..out_lanes {
        let el = eq_out_lane[lane];
        for z in 0..64 {
            lambda_out[(lane << 6) | z] = el * eq_out_bit[z];
        }
    }

    // 3. Initial Half-0 (`mid_state`) & Half-1 (`output_state`) claims in ONE single witness pass!
    let t_init_fold = std::time::Instant::now();
    let mut r_perm_init = r_pack.clone();
    r_perm_init.extend_from_slice(&r_inpack);
    let eq_perm_init = eq_table_e256(&r_perm_init);
    let (out_base_slot, out_slot_cnt) = match mode {
        GkrOutMode::Xmss2Lanes => (SLOT_OUT0, 2usize),
        GkrOutMode::Keccak384_6Lanes => (24usize, 8usize),
    };
    let (mid_bits_32, out_bits_init) =
        fold_perm_bits_mid_and_out(view, &eq_perm_init, out_base_slot, out_slot_cnt);
    let dt_init_fold = t_init_fold.elapsed();

    // `A_lane[l] = eq_mid_lane[l]` for `l < 25` else `0`; `B_lane[l] = sum_z eq_mid_bit[z] * mid_bits_32[l][z]`
    let mut a_lane: Vec<E256> = (0..32)
        .map(|l| if l < 25 { eq_mid_lane[l] } else { E256::ZERO })
        .collect();
    let mut b_lane: Vec<E256> = (0..32)
        .map(|l| {
            let mut acc = E256::ZERO;
            for z in 0..64 {
                acc += eq_mid_bit[z] * mid_bits_32[l][z];
            }
            acc
        })
        .collect();
    let mut mid_bits_cur: Vec<[E256; 64]> = mid_bits_32.to_vec();

    // True `c_mid` = sum_{l < 25} a_lane[l] * b_lane[l]
    let c_mid = (0..25).fold(E256::ZERO, |acc, l| acc + a_lane[l] * b_lane[l]);

    let pt2 = E256::from(K::X);
    let (c_out, out_mask_sc, s_out, p_out) = match mode {
        GkrOutMode::Xmss2Lanes => {
            // Direct at `p_out = (r_pack, r_inpack, 0, 1, 1, 0, 1, r_out_lane[0])`!
            let mut p_out = r_perm_init.clone();
            p_out.extend_from_slice(&[
                E256::ZERO,
                E256::ONE,
                E256::ONE,
                E256::ZERO,
                E256::ONE,
                r_out_lane[0],
            ]);
            let out_bits_2 = &out_bits_init;
            let r_ol = r_out_lane[0];
            let s_out: [E256; 64] = core::array::from_fn(|z| {
                out_bits_2[0][z] + (out_bits_2[0][z] + out_bits_2[1][z]) * r_ol
            });
            let c_out = (0..64).fold(E256::ZERO, |acc, z| acc + eq_out_bit[z] * s_out[z]);
            for &v in &s_out {
                tr.absorb_e256(v);
            }
            (c_out, Vec::new(), s_out, p_out)
        }
        GkrOutMode::Keccak384_6Lanes => {
            // 3-round degree-2 mask sumcheck over slots `24..32` (`o in 1..=6` holds `output_state[o-1]`!)
            let out_bits_8 = &out_bits_init;
            let mut a_out: Vec<E256> = (0..8)
                .map(|o| {
                    if (1..=6).contains(&o) {
                        eq_out_lane[o - 1]
                    } else {
                        E256::ZERO
                    }
                })
                .collect();
            let mut b_out: Vec<E256> = (0..8)
                .map(|o| {
                    let mut acc = E256::ZERO;
                    for z in 0..64 {
                        acc += eq_out_bit[z] * out_bits_8[o][z];
                    }
                    acc
                })
                .collect();
            let mut out_bits_cur: Vec<[E256; 64]> = out_bits_8[..8].to_vec();
            let c_out = (1..=6).fold(E256::ZERO, |acc, o| acc + a_out[o] * b_out[o]);
            tr.absorb_e256(c_out);

            let mut out_mask_sc = Vec::with_capacity(3);
            let mut r_out_lane_prime = Vec::with_capacity(3);
            let mut ohalf = 4usize;
            for _ in 0..3 {
                let mut g0 = E256::ZERO;
                let mut gx = E256::ZERO;
                for i in 0..ohalf {
                    let (a0, a1) = (a_out[i], a_out[i + ohalf]);
                    let (b0, b1) = (b_out[i], b_out[i + ohalf]);
                    g0 += a0 * b0;
                    gx += (a0 + (a0 + a1) * pt2) * (b0 + (b0 + b1) * pt2);
                }
                let msg = Deg2Msg { g0, gx };
                tr.absorb_e256(msg.g0);
                tr.absorb_e256(msg.gx);
                out_mask_sc.push(msg);
                let chal = tr.challenge_e256();
                r_out_lane_prime.push(chal);

                for i in 0..ohalf {
                    a_out[i] = a_out[i] + (a_out[i] + a_out[i + ohalf]) * chal;
                    b_out[i] = b_out[i] + (b_out[i] + b_out[i + ohalf]) * chal;
                    for z in 0..64 {
                        out_bits_cur[i][z] = out_bits_cur[i][z]
                            + (out_bits_cur[i][z] + out_bits_cur[i + ohalf][z]) * chal;
                    }
                }
                ohalf /= 2;
            }
            let s_out = out_bits_cur[0];
            for &v in &s_out {
                tr.absorb_e256(v);
            }
            let mut p_out = r_perm_init.clone();
            p_out.extend_from_slice(&[E256::ZERO, E256::ONE, E256::ONE]); // slots `24..32`
            p_out.extend_from_slice(&r_out_lane_prime);
            (c_out, out_mask_sc, s_out, p_out)
        }
    };

    tr.absorb_e256(c_mid);

    let mut mid_mask_sc = Vec::with_capacity(5);
    let mut r_mid_lane_prime = Vec::with_capacity(5);
    let mut half = 16usize;
    for _ in 0..5 {
        let mut g0 = E256::ZERO;
        let mut gx = E256::ZERO;
        for i in 0..half {
            let (a0, a1) = (a_lane[i], a_lane[i + half]);
            let (b0, b1) = (b_lane[i], b_lane[i + half]);
            g0 += a0 * b0;
            let ax = a0 + (a0 + a1) * pt2;
            let bx = b0 + (b0 + b1) * pt2;
            gx += ax * bx;
        }
        let msg = Deg2Msg { g0, gx };
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        mid_mask_sc.push(msg);
        let chal = tr.challenge_e256();
        r_mid_lane_prime.push(chal);

        for i in 0..half {
            a_lane[i] = a_lane[i] + (a_lane[i] + a_lane[i + half]) * chal;
            b_lane[i] = b_lane[i] + (b_lane[i] + b_lane[i + half]) * chal;
            for z in 0..64 {
                mid_bits_cur[i][z] =
                    mid_bits_cur[i][z] + (mid_bits_cur[i][z] + mid_bits_cur[i + half][z]) * chal;
            }
        }
        half /= 2;
    }
    let s_mid = mid_bits_cur[0];
    for &v in &s_mid {
        tr.absorb_e256(v);
    }
    let mut p_mid = r_perm_init.clone();
    p_mid.push(E256::ONE); // `s5 = 1` (slots `32..57`)
    p_mid.extend_from_slice(&r_mid_lane_prime);

    // 4 & 5. Run the 12 Depth-12 Keccak-f[1600] GKR layers (`d = 0..12`):
    //   - For `b >= 9` (`n_perms >= 512`, ALL real benchmarks & `merkle_wrap`):
    //     Hashcaster-2 AVX-512 `GFNI` + `GF(2^8)` CRT + `SKIP = 4` + `Quad` 2-round fusion over FULL `E256`!
    //   - For `b < 9` (small unit tests): clean LSB-first normalized reference prover on identical verifier format!
    let mut w_cur: [E256; 16] = eq_table_e256(&r_inpack).try_into().unwrap();
    let mut r_cur_lsb: Vec<E256> = r_pack.iter().rev().copied().collect(); // len `b - 4` (pack LSB-first!)
    let mut lam_cur = lambda_mid.clone();
    let mut claim_cur = c_mid + alpha_seg * c_out;
    let mut layers = Vec::with_capacity(12);

    let mut reusable_arena: Option<Vec<E256>> = None;
    if b >= 9 {
        use crate::keccak_gkr_hc2::{BlockWitness, ScratchE256, prove_layer_hc2};
        let prof = std::env::var_os("KWARP_PROF").is_some();
        let t_bw = std::time::Instant::now();
        let mut bw = BlockWitness::build(view, b);
        let dt_bw = t_bw.elapsed();
        let t_sc = std::time::Instant::now();
        let mut scratch = ScratchE256::new(bw.n_blocks);
        let dt_sc = t_sc.elapsed();
        let t_layers = std::time::Instant::now();
        let mut prev_drop: Option<std::thread::JoinHandle<()>> = None;
        for d in 0..12usize {
            bw.prepare_layer(view, d);
            let lam0: &[E256] = if d == 0 { &lambda_mid } else { &lam_cur };
            let lam1: &[E256] = if d == 0 { &lambda_out } else { &lam_cur };
            let (g_poly, pack_msgs, d0_seg_msg, pos_msgs, evals, f_pack_lsb, f_pos, w_next, beta, next_claim) =
                prove_layer_hc2(&bw, &mut scratch, d, b, lam0, lam1, &r_cur_lsb, alpha_seg, tr);
            // Reclaim finished layer `d` (`838 MiB` at `b=21`) asynchronously while layer `d + 1` runs!
            if let Some(h) = prev_drop.take() {
                let _ = h.join();
            }
            let finished_layer = bw.take_layer(d);
            if finished_layer.len() >= 1_048_576 {
                prev_drop = Some(std::thread::spawn(move || drop(finished_layer)));
            }

            #[cfg(debug_assertions)]
            {
                let proj_g = rmfe_proj_e256(&g_poly);
                let w_sum_prev = w_cur.iter().fold(E256::ZERO, |a, &x| a + x);
                let (s0_w, s1_w) = if d == 0 {
                    (E256::ONE, alpha_seg)
                } else {
                    let rs = r_cur_lsb[b - 4];
                    (E256::ONE + rs, rs)
                };
                let (rc0, rc1) = (RC[11 - d], RC[23 - d]);
                let mut iota_term = E256::ZERO;
                for z in 0..64 {
                    if (rc0 >> z) & 1 == 1 {
                        iota_term += s0_w * lam0[z];
                    }
                    if (rc1 >> z) & 1 == 1 {
                        iota_term += s1_w * lam1[z];
                    }
                }
                let lhs = (0..16).fold(E256::ZERO, |a, i| a + w_cur[i] * proj_g[i])
                    + w_sum_prev * iota_term;
                debug_assert_eq!(lhs, claim_cur, "HC2 GKR layer {d} G_poly claim mismatch!");
            }

            let beta2 = beta.square();
            let eq_fpos = eq_table_e256(&f_pos);
            let mut lam_flat = vec![E256::ZERO; 1600];
            for j in 0..1600 {
                lam_flat[j] = eq_fpos[j]
                    + beta * eq_fpos[along_x(j, 4)]
                    + beta2 * eq_fpos[along_x(j, 3)];
            }
            lam_cur = keccak_linear_transpose_e256(&lam_flat);
            w_cur = w_next;
            r_cur_lsb = f_pack_lsb;
            claim_cur = next_claim;
            layers.push(GkrLayerProof {
                g_poly,
                pack_msgs,
                d0_seg_msg,
                pos_msgs,
                evals,
            });
        }
        if prof {
            eprintln!(
                "    [PROF GKR b={}] bw_build={:.1}ms scratch={:.1}ms 12_layers={:.1}ms",
                b,
                dt_bw.as_secs_f64() * 1e3,
                dt_sc.as_secs_f64() * 1e3,
                t_layers.elapsed().as_secs_f64() * 1e3
            );
        }
        let t_drop = std::time::Instant::now();
        if let Some(h) = prev_drop.take() {
            let _ = h.join();
        }
        reusable_arena = bw.into_arena();
        drop(scratch);
        if prof {
            eprintln!(
                "    [PROF GKR b={}] drop_bw={:.1}ms",
                b,
                t_drop.elapsed().as_secs_f64() * 1e3
            );
        }
    } else {
        // Small `b in 4..9` reference prover (exact same LSB-first normalized protocol as HC2!)
        let mut layer_b_states: Vec<Vec<[u16; 1600]>> = vec![vec![[0u16; 1600]; n_half_packs]; 12];
        for hp in 0..n_half_packs {
            let seg = hp >> (b - 4);
            let pack = hp & (n_packs - 1);
            let slot_base = seg << 5;
            let mut states = [[0u64; 25]; 16];
            for i in 0..16 {
                let row = view.row((pack << 4) | i);
                for lane in 0..25 {
                    states[i][lane] = row[slot_base + lane].0;
                }
            }
            let rc_offset = seg * 12;
            for r in 0..12 {
                let mut b_states = [[0u64; 25]; 16];
                for i in 0..16 {
                    b_states[i] = keccak_linear_layer_u64(&states[i]);
                }
                layer_b_states[11 - r][hp] = transpose_16_states(&b_states);
                let rc = RC[rc_offset + r];
                for i in 0..16 {
                    let b_s = &b_states[i];
                    let dst = &mut states[i];
                    for row in 0..5 {
                        let base = row * 5;
                        dst[base] = b_s[base] ^ ((!b_s[base + 1]) & b_s[base + 2]);
                        dst[base + 1] = b_s[base + 1] ^ ((!b_s[base + 2]) & b_s[base + 3]);
                        dst[base + 2] = b_s[base + 2] ^ ((!b_s[base + 3]) & b_s[base + 4]);
                        dst[base + 3] = b_s[base + 3] ^ ((!b_s[base + 4]) & b_s[base]);
                        dst[base + 4] = b_s[base + 4] ^ ((!b_s[base]) & b_s[base + 1]);
                    }
                    dst[0] ^= rc;
                }
            }
        }
        let rmfe = rmfe_tables();
        let one_poly = rmfe.emb_all1;
        let pack_vars = b - 4;
        for d in 0..12usize {
            let packs = &layer_b_states[d];
            let lam0: &[E256] = if d == 0 { &lambda_mid } else { &lam_cur };
            let lam1: &[E256] = if d == 0 { &lambda_out } else { &lam_cur };
            let (seg0_w, seg1_w) = if d == 0 {
                (E256::ONE, alpha_seg)
            } else {
                let rs = r_cur_lsb[pack_vars];
                (E256::ONE + rs, rs)
            };
            let eq_p = crate::keccak_gkr_hc2::eq_table_lsb(&r_cur_lsb[..pack_vars]);
            let eq_hp0: Vec<E256> = eq_p.iter().map(|&e| seg0_w * e).collect();
            let eq_hp1: Vec<E256> = eq_p.iter().map(|&e| seg1_w * e).collect();
            let lut0 = build_lam_m4ri8_lut(lam0, 200);
            let lut1 = build_lam_m4ri8_lut(lam1, if d == 0 { out_groups } else { 200 });
            let g0_seg = compute_g_poly_m4ri8(&packs[..n_packs], &eq_hp0, &lut0, 200, one_poly);
            let g1_seg = compute_g_poly_m4ri8(
                &packs[n_packs..],
                &eq_hp1,
                &lut1,
                if d == 0 { out_groups } else { 200 },
                one_poly,
            );
            let g_poly: [E256; 47] = core::array::from_fn(|deg| g0_seg[deg] + g1_seg[deg]);

            for &c in &g_poly {
                tr.absorb_e256(c);
            }
            let tau = tr.challenge_e256();
            let tau_pows: [E256; 47] = powers_e256(tau, 47).try_into().unwrap();
            let w_next: [E256; 16] =
                core::array::from_fn(|i| eval_poly_u32_e256(rmfe.emb_basis[i], &tau_pows));
            let w_sum = eval_poly_u32_e256(one_poly, &tau_pows);
            let mut sc_claim = eval_poly47_e256(&g_poly, tau);

            let mask_lut = Mask16TauLut::new(&w_next);
            let mut cur_rows: Vec<Vec<E256>> = (0..n_half_packs)
                .map(|hp| (0..1600).map(|j| mask_lut.eval(packs[hp][j])).collect())
                .collect();
            let mut pack_msgs = Vec::with_capacity(if d == 0 { pack_vars } else { pack_vars + 1 });
            let mut f_pack_lsb = Vec::with_capacity(pack_vars + 1);

            let eval_f = |lam: &[E256], row: &[E256]| -> E256 {
                let mut acc = E256::ZERO;
                for j in 0..1600 {
                    acc += lam[j] * (w_sum * row[j] + (w_sum + row[along_x(j, 1)]) * row[along_x(j, 2)]);
                }
                acc
            };
            let eval_q = |lam: &[E256], r0: &[E256], r1: &[E256]| -> E256 {
                let mut acc = E256::ZERO;
                for j in 0..1600 {
                    let j1 = along_x(j, 1);
                    let j2 = along_x(j, 2);
                    acc += lam[j] * (r0[j1] + r1[j1]) * (r0[j2] + r1[j2]);
                }
                acc
            };

            let mut cur_n = n_packs;
            for i in 0..pack_vars {
                let eq_hi = crate::keccak_gkr_hc2::eq_table_lsb(&r_cur_lsb[i + 1..pack_vars]);
                let half_n = cur_n / 2;
                let (mut h0, mut h_inf) = (E256::ZERO, E256::ZERO);
                for seg in 0..2 {
                    let lam = if seg == 0 { lam0 } else { lam1 };
                    let sw = if seg == 0 { seg0_w } else { seg1_w };
                    let base = seg * cur_n;
                    for k in 0..half_n {
                        let ew = sw * eq_hi[k];
                        let r0 = &cur_rows[base + 2 * k];
                        let r1 = &cur_rows[base + 2 * k + 1];
                        h0 += ew * eval_f(lam, r0);
                        h_inf += ew * eval_q(lam, r0, r1);
                    }
                }
                let msg = NormQuadMsg { h0, h_inf };
                tr.absorb_e256(msg.h0);
                tr.absorb_e256(msg.h_inf);
                pack_msgs.push(msg);
                let chal = tr.challenge_e256();
                sc_claim = msg.eval(sc_claim, r_cur_lsb[i], chal);
                f_pack_lsb.push(chal);

                let mut next_rows = Vec::with_capacity(2 * half_n);
                for seg in 0..2 {
                    let base = seg * cur_n;
                    for k in 0..half_n {
                        let r0 = &cur_rows[base + 2 * k];
                        let r1 = &cur_rows[base + 2 * k + 1];
                        let folded: Vec<E256> =
                            (0..1600).map(|j| r0[j] + (r0[j] + r1[j]) * chal).collect();
                        next_rows.push(folded);
                    }
                }
                cur_rows = next_rows;
                cur_n = half_n;
            }

            let (d0_seg_msg, seg_chal) = if d == 0 {
                let (mut g0, mut gx, mut gx1) = (E256::ZERO, E256::ZERO, E256::ZERO);
                for j in 0..1600 {
                    let j1 = along_x(j, 1);
                    let j2 = along_x(j, 2);
                    let (l0, dl) = (lam0[j], lam0[j] + alpha_seg * lam1[j]);
                    let lx = l0 + dl.times_x();
                    let lx1 = lx + dl;

                    let (a0, da) = (cur_rows[0][j], cur_rows[0][j] + cur_rows[1][j]);
                    let ax = a0 + da.times_x();
                    let ax1 = ax + da;

                    let (b0, db) = (cur_rows[0][j1], cur_rows[0][j1] + cur_rows[1][j1]);
                    let bx = b0 + db.times_x();
                    let bx1 = bx + db;

                    let (c0, dc) = (cur_rows[0][j2], cur_rows[0][j2] + cur_rows[1][j2]);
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
                let chal = tr.challenge_e256();
                sc_claim = msg.eval(sc_claim, chal);
                f_pack_lsb.push(chal);
                (Some(msg), chal)
            } else {
                let h0 = eval_f(lam0, &cur_rows[0]);
                let h_inf = eval_q(lam0, &cur_rows[0], &cur_rows[1]);
                let msg = NormQuadMsg { h0, h_inf };
                tr.absorb_e256(msg.h0);
                tr.absorb_e256(msg.h_inf);
                pack_msgs.push(msg);
                let chal = tr.challenge_e256();
                sc_claim = msg.eval(sc_claim, r_cur_lsb[pack_vars], chal);
                f_pack_lsb.push(chal);
                (None, chal)
            };

            let s_vec: Vec<E256> = (0..1600)
                .map(|j| cur_rows[0][j] + (cur_rows[0][j] + cur_rows[1][j]) * seg_chal)
                .collect();
            let lam_active: Vec<E256> = if d == 0 {
                let one_p_s = E256::ONE + seg_chal;
                let s_alpha = seg_chal * alpha_seg;
                (0..1600)
                    .map(|j| one_p_s * lam0[j] + s_alpha * lam1[j])
                    .collect()
            } else {
                lam0.to_vec()
            };

            let mut l_pos = vec![E256::ZERO; 2048];
            let mut a_pos = vec![E256::ZERO; 2048];
            let mut b_pos = vec![E256::ZERO; 2048];
            let mut c_pos = vec![E256::ZERO; 2048];
            for j in 0..1600 {
                l_pos[j] = lam_active[j];
                a_pos[j] = s_vec[j];
                b_pos[j] = s_vec[along_x(j, 1)];
                c_pos[j] = s_vec[along_x(j, 2)];
            }
            let mut pos_msgs = [Deg3Msg {
                g0: E256::ZERO,
                gx: E256::ZERO,
                gx1: E256::ZERO,
            }; 11];
            let mut f_pos = Vec::with_capacity(11);
            let mut pos_half = 1024usize;
            for r_idx in 0..11 {
                let (mut g0, mut gx, mut gx1) = (E256::ZERO, E256::ZERO, E256::ZERO);
                for j in 0..pos_half {
                    let (l0, dl) = (l_pos[j], l_pos[j] + l_pos[j + pos_half]);
                    let (a0, da) = (a_pos[j], a_pos[j] + a_pos[j + pos_half]);
                    let (b0, db) = (b_pos[j], b_pos[j] + b_pos[j + pos_half]);
                    let (c0, dc) = (c_pos[j], c_pos[j] + c_pos[j + pos_half]);
                    let (lx, ax, bx, cx) = (
                        l0 + dl.times_x(),
                        a0 + da.times_x(),
                        b0 + db.times_x(),
                        c0 + dc.times_x(),
                    );
                    g0 += l0 * (w_sum * a0 + (w_sum + b0) * c0);
                    gx += lx * (w_sum * ax + (w_sum + bx) * cx);
                    gx1 += (lx + dl) * (w_sum * (ax + da) + (w_sum + bx + db) * (cx + dc));
                }
                let msg = Deg3Msg { g0, gx, gx1 };
                tr.absorb_e256(msg.g0);
                tr.absorb_e256(msg.gx);
                tr.absorb_e256(msg.gx1);
                pos_msgs[r_idx] = msg;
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
            debug_assert_eq!(
                l_pos[0] * (w_sum * evals[0] + (w_sum + evals[1]) * evals[2]),
                sc_claim,
                "GKR ref layer {d} terminal mismatch!"
            );
            for &e in &evals {
                tr.absorb_e256(e);
            }
            let beta = tr.challenge_e256();
            let beta2 = beta.square();
            claim_cur = evals[0] + beta * evals[1] + beta2 * evals[2];
            let eq_fpos = eq_table_e256(&f_pos);
            let mut lam_flat = vec![E256::ZERO; 1600];
            for j in 0..1600 {
                lam_flat[j] = eq_fpos[j]
                    + beta * eq_fpos[along_x(j, 4)]
                    + beta2 * eq_fpos[along_x(j, 3)];
            }
            lam_cur = keccak_linear_transpose_e256(&lam_flat);
            w_cur = w_next;
            r_cur_lsb = f_pack_lsb;
            layers.push(GkrLayerProof {
                g_poly,
                pack_msgs,
                d0_seg_msg,
                pos_msgs,
                evals,
            });
        }
    }

    // 6. Terminal 10-round degree-2 sumcheck reducing `claim_cur` over `(i: 4b, seg: 1b, lane: 5b)`
    //    at fixed `r_end_pack` (MSB-first, reversing `r_cur_lsb[..b - 4]`) to `s_end[0..64]`!
    let t_end_fold = std::time::Instant::now();
    let r_end_seg = r_cur_lsb[b - 4];
    let r_end_pack: Vec<E256> = r_cur_lsb[..b - 4].iter().rev().copied().collect();
    let eq_end_pack = eq_table_e256(&r_end_pack);
    let mut t_bits = fold_pack_bits_1024(view, &eq_end_pack);
    if b >= 18 && std::env::var_os("KWARP_PROF").is_some() {
        eprintln!(
            "    [PROF GKR-FOLDS b={}] init_fold={:.1}ms end_fold={:.1}ms",
            b,
            dt_init_fold.as_secs_f64() * 1e3,
            t_end_fold.elapsed().as_secs_f64() * 1e3
        );
    }

    // Build `u_tab[1024]` and `v_tab[1024]`? Wait: `lambda_end` depends on `z`!
    // Look at the sum:
    //   `sum_{i<16, seg<2, lane<32} w_cur[i] * eq(r_end_seg, seg) * (sum_{z<64} lam_cur[64*lane + z] * t_bits[i,seg,lane][z])`
    // Notice for the first 5 rounds (`i` then `seg`), `lam_cur[64*lane + z]` doesn't change,
    // and for the last 5 rounds (`lane`), it is STILL a sum of 64 degree-2 products `sum_z L_z[lane] * T_z[lane]`!
    let eq_seg = [E256::ONE + r_end_seg, r_end_seg];
    let mut w_iseg = vec![E256::ZERO; 32]; // index `(i << 1) | seg`
    for i in 0..16 {
        w_iseg[i << 1] = w_cur[i] * eq_seg[0];
        w_iseg[(i << 1) | 1] = w_cur[i] * eq_seg[1];
    }
    let mut l_lane_z = vec![[E256::ZERO; 64]; 32];
    for lane in 0..25 {
        for z in 0..64 {
            l_lane_z[lane][z] = lam_cur[(lane << 6) | z];
        }
    }
    // Collapse `lane` and `z` into a 32-element `v_iseg[i, seg]` for the first 5 rounds (`i`, `seg`)!
    let mut v_iseg = vec![E256::ZERO; 32];
    for idx_is in 0..32 {
        let mut acc = E256::ZERO;
        for lane in 0..25 {
            let t_row = &t_bits[(idx_is << 5) | lane];
            let l_row = &l_lane_z[lane];
            for z in 0..64 {
                acc += l_row[z] * t_row[z];
            }
        }
        v_iseg[idx_is] = acc;
    }
    debug_assert_eq!(
        (0..32).fold(E256::ZERO, |a, k| a + w_iseg[k] * v_iseg[k]),
        claim_cur,
        "GKR terminal claim mismatch before end_sc!"
    );

    let mut end_sc = Vec::with_capacity(10);
    let mut r_iseg = Vec::with_capacity(5);
    let mut h_is = 16usize;
    for _ in 0..5 {
        let mut g0 = E256::ZERO;
        let mut gx = E256::ZERO;
        for k in 0..h_is {
            let (w0, w1) = (w_iseg[k], w_iseg[k + h_is]);
            let (v0, v1) = (v_iseg[k], v_iseg[k + h_is]);
            g0 += w0 * v0;
            gx += (w0 + (w0 + w1) * pt2) * (v0 + (v0 + v1) * pt2);
        }
        let msg = Deg2Msg { g0, gx };
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        end_sc.push(msg);
        let chal = tr.challenge_e256();
        claim_cur = msg.eval(claim_cur, chal);
        r_iseg.push(chal);

        for k in 0..h_is {
            w_iseg[k] = w_iseg[k] + (w_iseg[k] + w_iseg[k + h_is]) * chal;
            v_iseg[k] = v_iseg[k] + (v_iseg[k] + v_iseg[k + h_is]) * chal;
            for lane in 0..32 {
                let dst = (k << 5) | lane;
                let src = ((k + h_is) << 5) | lane;
                for z in 0..64 {
                    let a = t_bits[dst][z];
                    let b_v = t_bits[src][z];
                    t_bits[dst][z] = a + (a + b_v) * chal;
                }
            }
        }
        h_is /= 2;
    }
    let w_iseg_final = w_iseg[0];

    // Last 5 rounds over `lane in 0..32` (`w_iseg_final * sum_lane sum_z l_lane_z[lane][z] * t_bits[lane][z]`)
    let mut r_lane = Vec::with_capacity(5);
    let mut h_l = 16usize;
    for _ in 0..5 {
        let mut g0 = E256::ZERO;
        let mut gx = E256::ZERO;
        for l in 0..h_l {
            let mut s0 = E256::ZERO;
            let mut sx = E256::ZERO;
            for z in 0..64 {
                let (l0, l1) = (l_lane_z[l][z], l_lane_z[l + h_l][z]);
                let (t0, t1) = (t_bits[l][z], t_bits[l + h_l][z]);
                s0 += l0 * t0;
                sx += (l0 + (l0 + l1) * pt2) * (t0 + (t0 + t1) * pt2);
            }
            g0 += s0;
            gx += sx;
        }
        let msg = Deg2Msg {
            g0: w_iseg_final * g0,
            gx: w_iseg_final * gx,
        };
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        end_sc.push(msg);
        let chal = tr.challenge_e256();
        claim_cur = msg.eval(claim_cur, chal);
        r_lane.push(chal);

        for l in 0..h_l {
            for z in 0..64 {
                l_lane_z[l][z] = l_lane_z[l][z] + (l_lane_z[l][z] + l_lane_z[l + h_l][z]) * chal;
                t_bits[l][z] = t_bits[l][z] + (t_bits[l][z] + t_bits[l + h_l][z]) * chal;
            }
        }
        h_l /= 2;
    }

    let s_end = t_bits[0];
    for &v in &s_end {
        tr.absorb_e256(v);
    }
    let mut p_end = r_end_pack.to_vec();
    p_end.extend_from_slice(&r_iseg); // 4 `in_pack` bits + 1 `seg` (= `s5`) bit!
    p_end.extend_from_slice(&r_lane); // 5 `lane` bits (`s4..s0`)!

    debug_assert_eq!(
        w_iseg_final * (0..64).fold(E256::ZERO, |a, z| a + l_lane_z[0][z] * s_end[z]),
        claim_cur,
        "GKR end_sc terminal mismatch!"
    );

    let proof = KeccakGkrProof {
        c_mid,
        mid_mask_sc,
        s_mid,
        c_out,
        out_mask_sc,
        s_out,
        layers,
        end_sc,
        s_end,
    };
    let claims = GkrBitSliceClaims {
        p_mid,
        s_mid,
        p_out,
        s_out,
        p_end,
        s_end,
    };
    (proof, claims, reusable_arena)
}

/// Standalone verifier for the 12-layer Depth-12 Standard 24-Round Keccak-f[1600] GKR (XMSS 2-lane)!
/// Returns the 3 verified bit-slice claim bundles `(p_mid, p_out, p_end)` to be opened by ring-switching.
pub fn verify_keccak_gkr(
    proof: &KeccakGkrProof,
    b: usize,
    tr: &mut Transcript,
) -> Result<GkrBitSliceClaims, &'static str> {
    verify_keccak_gkr_mode(proof, b, GkrOutMode::Xmss2Lanes, tr)
}

/// Standalone verifier for Keccak-384 6-lane Depth-12 Standard 24-Round Keccak-f[1600] GKR (`merkle_wrap`)!
pub fn verify_keccak_gkr_384(
    proof: &KeccakGkrProof,
    b: usize,
    tr: &mut Transcript,
) -> Result<GkrBitSliceClaims, &'static str> {
    verify_keccak_gkr_mode(proof, b, GkrOutMode::Keccak384_6Lanes, tr)
}

pub fn verify_keccak_gkr_mode(
    proof: &KeccakGkrProof,
    b: usize,
    mode: GkrOutMode,
    tr: &mut Transcript,
) -> Result<GkrBitSliceClaims, &'static str> {
    let expected_out_sc = match mode {
        GkrOutMode::Xmss2Lanes => 0,
        GkrOutMode::Keccak384_6Lanes => 3,
    };
    if b < 4
        || proof.layers.len() != 12
        || proof.mid_mask_sc.len() != 5
        || proof.out_mask_sc.len() != expected_out_sc
        || proof.end_sc.len() != 10
    {
        return Err("keccak GKR shape mismatch");
    }
    let (out_lanes, out_bits) = match mode {
        GkrOutMode::Xmss2Lanes => (2usize, 128usize),
        GkrOutMode::Keccak384_6Lanes => (6usize, 384usize),
    };
    let num_pack_rounds = b - 3;
    let rmfe = rmfe_tables();
    let one_poly = rmfe.emb_all1;

    let r_pack: Vec<E256> = (0..(b - 4)).map(|_| tr.challenge_e256()).collect();
    let r_inpack: Vec<E256> = (0..4).map(|_| tr.challenge_e256()).collect();
    let r_mid_lane: Vec<E256> = (0..5).map(|_| tr.challenge_e256()).collect();
    let r_mid_bit: Vec<E256> = (0..6).map(|_| tr.challenge_e256()).collect();
    let r_out_lane: Vec<E256> = match mode {
        GkrOutMode::Xmss2Lanes => vec![tr.challenge_e256()],
        GkrOutMode::Keccak384_6Lanes => (0..3).map(|_| tr.challenge_e256()).collect(),
    };
    let r_out_bit: Vec<E256> = (0..6).map(|_| tr.challenge_e256()).collect();
    let alpha_seg = tr.challenge_e256();

    let eq_mid_lane = eq_table_e256(&r_mid_lane);
    let eq_mid_bit = eq_table_e256(&r_mid_bit);
    let eq_out_lane = eq_table_e256(&r_out_lane);
    let eq_out_bit = eq_table_e256(&r_out_bit);
    let mut lambda_mid = vec![E256::ZERO; 1600];
    for lane in 0..25 {
        let el = eq_mid_lane[lane];
        for z in 0..64 {
            lambda_mid[(lane << 6) | z] = el * eq_mid_bit[z];
        }
    }
    let mut lambda_out = vec![E256::ZERO; 1600];
    for lane in 0..out_lanes {
        let el = eq_out_lane[lane];
        for z in 0..64 {
            lambda_out[(lane << 6) | z] = el * eq_out_bit[z];
        }
    }

    // 1. Verify `c_out` (and 3-round `out_mask_sc` in `Keccak384_6Lanes`) and 5-round `mid_mask_sc`
    let (c_out, p_out) = match mode {
        GkrOutMode::Xmss2Lanes => {
            let c_out = (0..64).fold(E256::ZERO, |acc, z| acc + eq_out_bit[z] * proof.s_out[z]);
            for &v in &proof.s_out {
                tr.absorb_e256(v);
            }
            let mut p_out = r_pack.clone();
            p_out.extend_from_slice(&r_inpack);
            p_out.extend_from_slice(&[
                E256::ZERO,
                E256::ONE,
                E256::ONE,
                E256::ZERO,
                E256::ONE,
                r_out_lane[0],
            ]);
            (c_out, p_out)
        }
        GkrOutMode::Keccak384_6Lanes => {
            tr.absorb_e256(proof.c_out);
            let mut out_running = proof.c_out;
            let mut r_out_lane_prime = Vec::with_capacity(3);
            for msg in &proof.out_mask_sc {
                tr.absorb_e256(msg.g0);
                tr.absorb_e256(msg.gx);
                let chal = tr.challenge_e256();
                out_running = msg.eval(out_running, chal);
                r_out_lane_prime.push(chal);
            }
            for &v in &proof.s_out {
                tr.absorb_e256(v);
            }
            let eq_out_prime = eq_table_e256(&r_out_lane_prime);
            let a_out_val = (0..6).fold(E256::ZERO, |acc, l| acc + eq_out_lane[l] * eq_out_prime[l + 1]);
            let b_out_val = (0..64).fold(E256::ZERO, |acc, z| acc + eq_out_bit[z] * proof.s_out[z]);
            if a_out_val * b_out_val != out_running {
                return Err("keccak GKR out_mask_sc terminal mismatch");
            }
            let mut p_out = r_pack.clone();
            p_out.extend_from_slice(&r_inpack);
            p_out.extend_from_slice(&[E256::ZERO, E256::ONE, E256::ONE]);
            p_out.extend_from_slice(&r_out_lane_prime);
            (proof.c_out, p_out)
        }
    };
    tr.absorb_e256(proof.c_mid);

    let mut mid_running = proof.c_mid;
    let mut r_mid_lane_prime = Vec::with_capacity(5);
    for msg in &proof.mid_mask_sc {
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        let chal = tr.challenge_e256();
        mid_running = msg.eval(mid_running, chal);
        r_mid_lane_prime.push(chal);
    }
    for &v in &proof.s_mid {
        tr.absorb_e256(v);
    }
    let eq_mid_prime = eq_table_e256(&r_mid_lane_prime);
    let a_mid_val = (0..25).fold(E256::ZERO, |acc, l| acc + eq_mid_lane[l] * eq_mid_prime[l]);
    let b_mid_val = (0..64).fold(E256::ZERO, |acc, z| acc + eq_mid_bit[z] * proof.s_mid[z]);
    if a_mid_val * b_mid_val != mid_running {
        return Err("keccak GKR mid_mask_sc terminal mismatch");
    }

    let mut p_mid = r_pack.clone();
    p_mid.extend_from_slice(&r_inpack);
    p_mid.push(E256::ONE);
    p_mid.extend_from_slice(&r_mid_lane_prime);

    // 2. Verify all 12 GKR layers (unified LSB-first normalized sumcheck)!
    let pack_vars = b - 4;
    let mut w_cur: [E256; 16] = eq_table_e256(&r_inpack).try_into().unwrap();
    let mut r_cur_lsb: Vec<E256> = r_pack.iter().rev().copied().collect();
    let mut lam_cur = lambda_mid.clone();
    let mut claim_cur = proof.c_mid + alpha_seg * c_out;

    for (d, layer) in proof.layers.iter().enumerate() {
        let expected_pack = if d == 0 { pack_vars } else { pack_vars + 1 };
        if layer.pack_msgs.len() != expected_pack || (d == 0) != layer.d0_seg_msg.is_some() {
            return Err("keccak GKR layer sumcheck length mismatch");
        }
        let rc0 = RC[11 - d];
        let rc1 = RC[23 - d];

        // 2a. Check RMFE projection of `G_d` + Iota round constant term == `claim_cur`
        let proj_g = rmfe_proj_e256(&layer.g_poly);
        let w_sum_prev = w_cur.iter().fold(E256::ZERO, |a, &x| a + x);
        let (s0_w, s1_w) = if d == 0 {
            (E256::ONE, alpha_seg)
        } else {
            let rs = r_cur_lsb[pack_vars];
            (E256::ONE + rs, rs)
        };
        let mut iota_term = E256::ZERO;
        for z in 0..64 {
            if (rc0 >> z) & 1 == 1 {
                iota_term += s0_w * lam_cur[z];
            }
            if (rc1 >> z) & 1 == 1 {
                let l1 = if d == 0 { lambda_out[z] } else { lam_cur[z] };
                iota_term += s1_w * l1;
            }
        }
        let lhs = (0..16).fold(E256::ZERO, |a, i| a + w_cur[i] * proj_g[i]) + w_sum_prev * iota_term;
        if lhs != claim_cur {
            return Err("keccak GKR G_poly projection mismatch");
        }

        // 2b. Absorb `G_d`, sample `tau`, verify normalized pack rounds + optional `d == 0` seg round + 11 pos rounds!
        for &c in &layer.g_poly {
            tr.absorb_e256(c);
        }
        let tau = tr.challenge_e256();
        let tau_pows: [E256; 47] = powers_e256(tau, 47).try_into().unwrap();
        let mut w_next = [E256::ZERO; 16];
        for i in 0..16 {
            w_next[i] = eval_poly_u32_e256(rmfe.emb_basis[i], &tau_pows);
        }
        let w_sum = eval_poly_u32_e256(one_poly, &tau_pows);
        let mut sc_claim = eval_poly47_e256(&layer.g_poly, tau);

        let mut f_pack_lsb = Vec::with_capacity(num_pack_rounds);
        for (i, msg) in layer.pack_msgs.iter().enumerate() {
            if r_cur_lsb[i] == E256::ZERO {
                return Err("keccak GKR degenerate zero challenge in normalized sumcheck");
            }
            tr.absorb_e256(msg.h0);
            tr.absorb_e256(msg.h_inf);
            let chal = tr.challenge_e256();
            sc_claim = msg.eval(sc_claim, r_cur_lsb[i], chal);
            f_pack_lsb.push(chal);
        }
        if let Some(seg_msg) = layer.d0_seg_msg {
            tr.absorb_e256(seg_msg.g0);
            tr.absorb_e256(seg_msg.gx);
            tr.absorb_e256(seg_msg.gx1);
            let chal = tr.challenge_e256();
            sc_claim = seg_msg.eval(sc_claim, chal);
            f_pack_lsb.push(chal);
        }
        let mut f_pos = Vec::with_capacity(11);
        for msg in &layer.pos_msgs {
            tr.absorb_e256(msg.g0);
            tr.absorb_e256(msg.gx);
            tr.absorb_e256(msg.gx1);
            let chal = tr.challenge_e256();
            sc_claim = msg.eval(sc_claim, chal);
            f_pos.push(chal);
        }

        // 2c. Check terminal sumcheck evaluation against `(e0, e1, e2)` (normalized `eq_pack` already divided out)!
        let eq_fpos = eq_table_e256(&f_pos);
        let lam_at_fpos = if d == 0 {
            let seg_chal = f_pack_lsb[pack_vars];
            let one_p_c = E256::ONE + seg_chal;
            let c_alpha = seg_chal * alpha_seg;
            let mut acc = E256::ZERO;
            for j in 0..1600 {
                let lj = if j < out_bits {
                    one_p_c * lambda_mid[j] + c_alpha * lambda_out[j]
                } else {
                    one_p_c * lambda_mid[j]
                };
                acc += eq_fpos[j] * lj;
            }
            acc
        } else {
            (0..1600).fold(E256::ZERO, |a, j| a + eq_fpos[j] * lam_cur[j])
        };
        let [e0, e1, e2] = layer.evals;
        let expected_sc = lam_at_fpos * (w_sum * e0 + (w_sum + e1) * e2);
        if expected_sc != sc_claim {
            return Err("keccak GKR layer sumcheck terminal mismatch");
        }
        for &e in &layer.evals {
            tr.absorb_e256(e);
        }

        // 2d. Batch `(e0, e1, e2)` with `beta`, shift weights, apply `(Pi o Rho o Theta)^T`
        let beta = tr.challenge_e256();
        let beta2 = beta.square();
        claim_cur = e0 + beta * e1 + beta2 * e2;

        let mut lam_flat = vec![E256::ZERO; 1600];
        for j in 0..1600 {
            lam_flat[j] =
                eq_fpos[j] + beta * eq_fpos[along_x(j, 4)] + beta2 * eq_fpos[along_x(j, 3)];
        }
        lam_cur = keccak_linear_transpose_e256(&lam_flat);
        w_cur = w_next;
        r_cur_lsb = f_pack_lsb;
    }

    // 3. Verify 10-round `end_sc` reducing `claim_cur` to `s_end[0..64]` at `p_end`!
    let r_end_seg = r_cur_lsb[pack_vars];
    let r_end_pack: Vec<E256> = r_cur_lsb[..pack_vars].iter().rev().copied().collect();
    let mut r_iseg = Vec::with_capacity(5);
    for msg in &proof.end_sc[..5] {
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        let chal = tr.challenge_e256();
        claim_cur = msg.eval(claim_cur, chal);
        r_iseg.push(chal);
    }
    let mut r_lane = Vec::with_capacity(5);
    for msg in &proof.end_sc[5..] {
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        let chal = tr.challenge_e256();
        claim_cur = msg.eval(claim_cur, chal);
        r_lane.push(chal);
    }
    for &v in &proof.s_end {
        tr.absorb_e256(v);
    }

    let eq_ri = eq_table_e256(&r_iseg[..4]);
    let w_at_ri = (0..16).fold(E256::ZERO, |a, i| a + w_cur[i] * eq_ri[i]);
    let eq_rs = E256::ONE + r_end_seg + r_iseg[4];
    let eq_rl = eq_table_e256(&r_lane);
    let mut dot_lz = E256::ZERO;
    for lane in 0..25 {
        let el = eq_rl[lane];
        for z in 0..64 {
            dot_lz += el * lam_cur[(lane << 6) | z] * proof.s_end[z];
        }
    }
    if w_at_ri * eq_rs * dot_lz != claim_cur {
        return Err("keccak GKR end_sc terminal mismatch");
    }

    let mut p_end = r_end_pack.to_vec();
    p_end.extend_from_slice(&r_iseg);
    p_end.extend_from_slice(&r_lane);

    Ok(GkrBitSliceClaims {
        p_mid,
        s_mid: proof.s_mid,
        p_out,
        s_out: proof.s_out,
        p_end,
        s_end: proof.s_end,
    })
}

// =============================================================================
// 6. Exact Binius64 Ring-Switching over `K = GF(2^64) -> E256` (`a-ring-switching.tex`)
// =============================================================================

/// 2-stage Frobenius map `Phi(a) = sum_{k=0}^{63} c_k * a^{2^k}` with `c_{8p+b} = f_p * g_b^{2^{8p}}`.
/// Soundness error `<= 2 / |E256| = 2^{-255}` (exceeds 128-bit QROM with >120 bits margin!).
#[derive(Clone, Debug)]
pub struct RingSwitchMap {
    pub f: [E256; 8],
    pub g: [E256; 8],
    pub c: [E256; 64],
}

impl RingSwitchMap {
    pub fn sample(tr: &mut Transcript) -> Self {
        let f: [E256; 8] = core::array::from_fn(|_| tr.challenge_e256());
        let g: [E256; 8] = core::array::from_fn(|_| tr.challenge_e256());
        let mut c = [E256::ZERO; 64];
        for b in 0..8 {
            let mut gb_pow = g[b];
            for p in 0..8 {
                c[8 * p + b] = f[p] * gb_pow;
                for _ in 0..8 {
                    gb_pow = gb_pow.square();
                }
            }
        }
        Self { f, g, c }
    }

    /// Evaluate `Phi(a) = sum_{p<8} f_p * (sum_{b<8} g_b * a^{2^b})^{2^{8p}}`.
    pub fn apply(&self, a: E256) -> E256 {
        let mut a_pow = a;
        let mut psi = E256::ZERO;
        for b in 0..8 {
            psi += self.g[b] * a_pow;
            a_pow = a_pow.square();
        }
        let mut acc = E256::ZERO;
        let mut cur = psi;
        for p in 0..8 {
            acc += self.f[p] * cur;
            for _ in 0..8 {
                cur = cur.square();
            }
        }
        acc
    }

    /// Build `256 KiB` M4RI-8 byte lookup table + `8 KiB` L1-resident AVX-512 `GFNI` 32×32 matrices
    /// evaluating `Phi(a)` across 64 slots in ~120 ns (`1.8 ns/E256`!).
    pub fn build_lut(&self) -> RingSwitchLut {
        let mut lut = vec![[E256::ZERO; 256]; 32];
        let mut basis_imgs = [[E256::ZERO; 8]; 32];
        for byte_idx in 0..32 {
            for bit in 0..8 {
                let mut raw = [0u8; 32];
                raw[byte_idx] = 1u8 << bit;
                let basis_val = E256::from_le_bytes(&raw);
                let img = self.apply(basis_val);
                basis_imgs[byte_idx][bit] = img;
                let stride = 1 << bit;
                for j in 0..stride {
                    lut[byte_idx][stride + j] = lut[byte_idx][j] + img;
                }
            }
        }
        let mut gfni_mats = Box::new([[0u64; 32]; 32]);
        for t in 0..32 {
            let imgs_bytes: [[u8; 32]; 8] = core::array::from_fn(|c| basis_imgs[t][c].to_le_bytes());
            for o in 0..32 {
                gfni_mats[t][o] = (0..8).fold(0u64, |m, k| {
                    let row = (0..8).fold(0u8, |r, c| r | (((imgs_bytes[c][o] >> k) & 1) << c));
                    m | ((row as u64) << (8 * (7 - k)))
                });
            }
        }
        RingSwitchLut { lut, gfni_mats }
    }

    /// Compute ring-switched target `T = sum_{i=0}^{63} x^i * Phi(s_i)`.
    pub fn target_from_slices(&self, s: &[E256; 64]) -> E256 {
        let mut acc = E256::ZERO;
        for i in (0..64).rev() {
            // Horner in `x`: `acc = acc * K::X + Phi(s_i)`
            acc = acc * K::X + self.apply(s[i]);
        }
        acc
    }

    /// Exact verifier MLE evaluation `W_rs(r') = sum_{k=0}^{63} c_k * eq(p^{2^k}, r')` (`a-ring-switching.tex` §A.5).
    pub fn eval_weight_at(&self, p: &[E256], r_prime: &[E256]) -> E256 {
        debug_assert_eq!(p.len(), r_prime.len());
        let mut p_pow = p.to_vec();
        let mut acc = E256::ZERO;
        for k in 0..64 {
            let eq_val = eq_eval_e256(&p_pow, r_prime);
            acc += self.c[k] * eq_val;
            for v in &mut p_pow {
                *v = v.square();
            }
        }
        acc
    }
}

pub struct RingSwitchLut {
    lut: Vec<[E256; 256]>,
    #[allow(dead_code)]
    gfni_mats: Box<[[u64; 32]; 32]>,
}

impl RingSwitchLut {
    #[inline(always)]
    pub fn apply(&self, a: E256) -> E256 {
        let bytes = a.to_le_bytes();
        let mut acc = E256::ZERO;
        for i in 0..32 {
            acc += self.lut[i][bytes[i] as usize];
        }
        acc
    }

    /// Apply `Phi` in-place to 64 `E256` slots using AVX-512 `GFNI` (`8 KiB` L1 matrices, `~1.8 ns/E256`!).
    #[inline(always)]
    pub fn apply_row64_in_place(&self, row: &mut [E256]) {
        debug_assert_eq!(row.len(), 64);
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "gfni"
        ))]
        {
            crate::keccak_gkr_hc2::apply_gfni_32x32_64(&self.gfni_mats, row);
            return;
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "gfni"
        )))]
        for v in row.iter_mut() {
            *v = self.apply(*v);
        }
    }

    /// Paired 2-row `Phi` in-place (`row0`, `row1`, each 64 `E256` slots) sharing GFNI broadcasts!
    #[inline(always)]
    pub fn apply_row64_x2_in_place(&self, row0: &mut [E256], row1: &mut [E256]) {
        debug_assert_eq!(row0.len(), 64);
        debug_assert_eq!(row1.len(), 64);
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "gfni"
        ))]
        {
            crate::keccak_gkr_hc2::apply_gfni_32x32_64_x2(&self.gfni_mats, row0, row1);
            return;
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "gfni"
        )))]
        {
            for v in row0.iter_mut() {
                *v = self.apply(*v);
            }
            for v in row1.iter_mut() {
                *v = self.apply(*v);
            }
        }
    }

    /// Paired 2-row `Phi` directly in `E256x4` SoA layout (`[E256x4; 16]`, zero AoS<->SoA round-trips!).
    #[inline(always)]
    pub fn apply_row64_x2_soa_in_place(&self, row0: &mut [E256x4; 16], row1: &mut [E256x4; 16]) {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "gfni"
        ))]
        {
            crate::keccak_gkr_hc2::apply_gfni_32x32_64_x2_soa(&self.gfni_mats, row0, row1);
            return;
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "gfni"
        )))]
        {
            for r in [row0, row1] {
                for chunk in r.iter_mut() {
                    let mut arr = chunk.to_array();
                    for v in &mut arr {
                        *v = self.apply(*v);
                    }
                    *chunk = E256x4::from_array(arr);
                }
            }
        }
    }
}

// =============================================================================
// 7. Direct `leanXMSS` Wiring, 1-Shift, & Public-Input Zerocheck (Zero VM Glue!)
// =============================================================================

/// Exact `O(b)` MLE evaluation of the 1-shift kernel:
/// `shift_eq_eval(r, r') = sum_{t=0}^{2^b - 2} eq(r, t + 1) * eq(r', t)`!
pub fn shift_eq_eval(r: &[E256], rp: &[E256]) -> E256 {
    let b = r.len();
    debug_assert_eq!(b, rp.len());
    // `prefix[m] = prod_{i=0}^{m-1} eq(r[i], rp[i])`
    let mut prefix = vec![E256::ONE; b + 1];
    for i in 0..b {
        prefix[i + 1] = prefix[i] * (E256::ONE + r[i] + rp[i]);
    }
    // `suffix_carry`: for `k` trailing ones in `t` (flipped to `0` in `t+1`), factor `(1 + r[j]) * rp[j]`
    let mut total = E256::ZERO;
    let mut suffix = E256::ONE;
    for k in 0..b {
        let bit_pos = b - 1 - k; // position that flips `0 -> 1`
        let flip = r[bit_pos] * (E256::ONE + rp[bit_pos]);
        total += prefix[bit_pos] * flip * suffix;
        suffix *= (E256::ONE + r[bit_pos]) * rp[bit_pos];
    }
    total
}

/// Split-table fast evaluator for `eq(r, idx)` in 1 single `E256` mul per index!
struct SplitEq {
    lo_bits: usize,
    lo_mask: usize,
    hi: Vec<E256>,
    lo: Vec<E256>,
}

impl SplitEq {
    fn new(r: &[E256]) -> Self {
        let b = r.len();
        let hi_bits = b / 2;
        let lo_bits = b - hi_bits;
        let hi = eq_table_e256(&r[..hi_bits]);
        let lo = eq_table_e256(&r[hi_bits..]);
        Self {
            lo_bits,
            lo_mask: (1usize << lo_bits) - 1,
            hi,
            lo,
        }
    }

    #[inline(always)]
    fn at(&self, idx: usize) -> E256 {
        self.hi[idx >> self.lo_bits] * self.lo[idx & self.lo_mask]
    }
}

/// Proof of direct `leanXMSS` chain-continuity + Merkle-path wiring zerocheck (zero VM instructions!).
#[derive(Clone, Debug)]
pub struct XmssWiringProof {
    /// `b`-round degree-3 zerocheck over `t in {0, 1}^b` proving:
    ///   `sel45 * (in4 + prev0) == 0`, `sel45 * (in5 + prev1) == 0`,
    ///   `sel67 * (in6 + prev0) == 0`, `sel67 * (in7 + prev1) == 0`,
    ///   `sel45 * (sel45 + 1) == 0`, `sel67 * (sel67 + 1) == 0`.
    pub wire_sc: Vec<Deg3Msg>,
    /// The 8 committed slot evaluations at `r_wire_prime`:
    /// `[in4, in5, in6, in7, prev0, prev1, sel45, sel67]`.
    pub wire_evals: [E256; 8],
}

impl XmssWiringProof {
    pub fn write(&self, w: &mut ByteWriter) {
        w.write_u32(self.wire_sc.len() as u32);
        for m in &self.wire_sc {
            m.write(w);
        }
        for &e in &self.wire_evals {
            w.write_e256(e);
        }
    }

    pub fn read(r: &mut ByteReader<'_>, b: usize) -> Result<Self, CodecError> {
        let len = r.read_u32()? as usize;
        if len != b {
            return Err(CodecError::InvalidLength);
        }
        let mut wire_sc = Vec::with_capacity(b);
        for _ in 0..b {
            wire_sc.push(Deg3Msg::read(r)?);
        }
        let mut wire_evals = [E256::ZERO; 8];
        for e in &mut wire_evals {
            *e = r.read_e256()?;
        }
        Ok(Self {
            wire_sc,
            wire_evals,
        })
    }
}

/// Complete per-batch proof (Depth-12 Keccak-f[1600] GKR + Direct XMSS Wiring Zerocheck).
#[derive(Clone, Debug)]
pub struct BatchCircuitProof {
    pub gkr: KeccakGkrProof,
    pub wiring: XmssWiringProof,
}

impl BatchCircuitProof {
    pub fn write(&self, w: &mut ByteWriter) {
        self.gkr.write(w);
        self.wiring.write(w);
    }

    pub fn read(r: &mut ByteReader<'_>, b: usize) -> Result<Self, CodecError> {
        let gkr = KeccakGkrProof::read(r, b)?;
        let wiring = XmssWiringProof::read(r, b)?;
        Ok(Self { gkr, wiring })
    }
}

/// Exact verifier-evaluable combined weighted-sum specification on `Q_batch : {0,1}^{b+6} -> K`:
/// `sum_{u in {0,1}^{b+6}} W(u) * Q_batch(u) == target`!
/// Combines:
///  1. Ring-switched Keccak GKR bit-slice claims (`p_mid, p_out, p_end`),
///  2. 1-shift `prev_out(t) == out(t - 1)` linear identity,
///  3. Public-key roots, public params, messages, layer-1 root link, & Merkle selector sum `sel45 + sel67 == 1`,
///  4. The 8 slot evaluations from the wiring zerocheck at `r_wire_prime`.
#[derive(Clone, Debug)]
pub struct BatchWeightSpec {
    pub b: usize,
    pub num_sigs: usize,
    // Ring-switching
    pub rs_map: RingSwitchMap,
    pub eta: E256,
    pub p_mid: Vec<E256>,
    pub p_out: Vec<E256>,
    pub p_end: Vec<E256>,
    // Linear batching weights
    pub w_shift: E256,
    pub w_pub: E256,
    pub w_wire: E256,
    // Shift + public-input challenge point & gamma powers
    pub r_shift: Vec<E256>,
    pub gamma_shift: E256,
    pub r_pub: Vec<E256>,
    pub gamma_pub: E256,
    // Wiring terminal point & gamma powers
    pub r_wire_prime: Vec<E256>,
    pub gamma_wire_evals: E256,
    // Combined target `sum_u W(u) * Q_batch(u)`
    pub target: E256,
}

/// Slot indices bound by `wire_evals`: `[in4, in5, in6, in7, prev0, prev1, sel45, sel67]`.
const WIRE_SLOTS: [usize; 8] = [4, 5, 6, 7, SLOT_PREV0, SLOT_PREV1, SLOT_SEL45, SLOT_SEL67];

impl BatchWeightSpec {
    /// Materialize the full `2^{b+6}` `E256` weight vector `W[u]` in parallel using the `256 KiB`
    /// `M4RI-8` `RingSwitchLut` (~8 ms at `b = 18`!).
    pub fn materialize_weight(&self) -> Vec<E256> {
        let n_perms = 1usize << self.b;
        let total_len = n_perms * SLOTS_PER_PERM;
        let rs_lut = self.rs_map.build_lut();

        let eq_mid_p = eq_table_e256(&self.p_mid[..self.b]);
        let eq_mid_s = eq_table_e256(&self.p_mid[self.b..]);
        let eq_out_p = eq_table_e256(&self.p_out[..self.b]);
        let eq_out_s = eq_table_e256(&self.p_out[self.b..]);
        let eq_end_p = eq_table_e256(&self.p_end[..self.b]);
        let eq_end_s = eq_table_e256(&self.p_end[self.b..]);
        let eta = self.eta;
        let eta2 = eta.square();

        let eq_sh = eq_table_e256(&self.r_shift);
        let eq_wp = eq_table_e256(&self.r_wire_prime);
        let g_we = powers_e256(self.gamma_wire_evals, 8);
        let w_shift = self.w_shift;
        let w_shift_g = w_shift * self.gamma_shift;
        let w_wire = self.w_wire;

        // 1. Parallel per-permutation fill for Ring-Switching + 1-Shift + Wire Evals
        let mut w: Vec<E256> = Vec::with_capacity(total_len);
        // SAFETY: Every slot `0..SLOTS_PER_PERM` of every row `0..n_perms` is overwritten below before any `+=`.
        unsafe { w.set_len(total_len); }
        w.par_chunks_mut(SLOTS_PER_PERM)
            .enumerate()
            .for_each(|(t, row)| {
                let mp = eq_mid_p[t];
                let op = eq_out_p[t] * eta;
                let ep = eq_end_p[t] * eta2;
                for s in 0..SLOTS_PER_PERM {
                    let arg = mp * eq_mid_s[s] + op * eq_out_s[s] + ep * eq_end_s[s];
                    row[s] = rs_lut.apply(arg);
                }
                // 1-shift: `eq(r_shift, t) * (prev0 + g*prev1) + eq(r_shift, t+1) * (out0 + g*out1)`
                let es = eq_sh[t];
                row[SLOT_PREV0] += w_shift * es;
                row[SLOT_PREV1] += w_shift_g * es;
                if t + 1 < n_perms {
                    let es_next = eq_sh[t + 1];
                    row[SLOT_OUT0] += w_shift * es_next;
                    row[SLOT_OUT1] += w_shift_g * es_next;
                }
                // 8 wire slot evals at `r_wire_prime`
                let ew = eq_wp[t] * w_wire;
                for k in 0..8 {
                    row[WIRE_SLOTS[k]] += ew * g_we[k];
                }
            });

        // 2. Sparse public-input, root, layer-1 link, & Merkle-selector sum terms (`O(num_sigs)`!)
        let eq_pub = SplitEq::new(&self.r_pub);
        let gp = powers_e256(self.gamma_pub, 12);
        let wp = self.w_pub;
        for s in 0..self.num_sigs {
            let base_t = s * VERIFY_PERMS_PER_SIG;
            // End row (`s * 186 + 185`): `out0 + gp[1] * out1 == pk.root[0] + gp[1] * pk.root[1]`
            let t_end = base_t + (VERIFY_PERMS_PER_SIG - 1);
            let e_end = wp * eq_pub.at(t_end);
            w[t_end * SLOTS_PER_PERM + SLOT_OUT0] += e_end * gp[0];
            w[t_end * SLOTS_PER_PERM + SLOT_OUT1] += e_end * gp[1];

            // Layer-0 msg digest row (`s * 186 + 0`): `in[0..2] == pk.public_param`, `in[6..10] == msg[0..4]`
            let t_m0 = base_t;
            let e_m0 = wp * eq_pub.at(t_m0);
            w[t_m0 * SLOTS_PER_PERM + 0] += e_m0 * gp[2];
            w[t_m0 * SLOTS_PER_PERM + 1] += e_m0 * gp[3];
            w[t_m0 * SLOTS_PER_PERM + 6] += e_m0 * gp[4];
            w[t_m0 * SLOTS_PER_PERM + 7] += e_m0 * gp[5];
            w[t_m0 * SLOTS_PER_PERM + 8] += e_m0 * gp[6];
            w[t_m0 * SLOTS_PER_PERM + 9] += e_m0 * gp[7];

            // Layer-1 msg digest row (`s * 186 + 93`): `in[0..2] == pk.public_param` and `in[6..8] == prev[0..2]`
            let t_m1 = base_t + 93;
            let e_m1 = wp * eq_pub.at(t_m1);
            w[t_m1 * SLOTS_PER_PERM + 0] += e_m1 * gp[8];
            w[t_m1 * SLOTS_PER_PERM + 1] += e_m1 * gp[9];
            w[t_m1 * SLOTS_PER_PERM + 6] += e_m1 * gp[10];
            w[t_m1 * SLOTS_PER_PERM + SLOT_PREV0] += e_m1 * gp[10];
            w[t_m1 * SLOTS_PER_PERM + 7] += e_m1 * gp[11];
            w[t_m1 * SLOTS_PER_PERM + SLOT_PREV1] += e_m1 * gp[11];

            // Merkle steps (layer 0: `77..93`, layer 1: `170..186`): `sel45 + sel67 == 1`!
            for off in (77..77 + LAYER_HEIGHT).chain(170..170 + LAYER_HEIGHT) {
                let tm = base_t + off;
                let em = wp * eq_pub.at(tm) * gp[11];
                w[tm * SLOTS_PER_PERM + SLOT_SEL45] += em;
                w[tm * SLOTS_PER_PERM + SLOT_SEL67] += em;
            }
        }
        w
    }

    /// Exact fast verifier evaluation of `W_mle(r_acc)` at a single point `r_acc in E256^{b+6}`!
    /// Takes `< 0.15 ms` even for `1,400` signatures!
    pub fn eval_at(&self, r_acc: &[E256]) -> E256 {
        debug_assert_eq!(r_acc.len(), self.b + SLOTS_LOG);
        let r_perm = &r_acc[..self.b];
        let r_slot = &r_acc[self.b..];
        let eq_slot = eq_table_e256(r_slot);

        // 1. Ring-switching MLE weight (`a-ring-switching.tex` §A.5):
        //    `sum_{k=0}^{63} c_k * (eq(p_mid^{2^k}, r_acc) + eta^{2^k}*eq(p_out^{2^k}, r_acc) + (eta^2)^{2^k}*eq(p_end^{2^k}, r_acc))`
        let mut p_mid_pow = self.p_mid.clone();
        let mut p_out_pow = self.p_out.clone();
        let mut p_end_pow = self.p_end.clone();
        let mut eta_pow = self.eta;
        let mut eta2_pow = self.eta.square();
        let mut val_rs = E256::ZERO;
        for k in 0..64 {
            let term = eq_eval_e256(&p_mid_pow, r_acc)
                + eta_pow * eq_eval_e256(&p_out_pow, r_acc)
                + eta2_pow * eq_eval_e256(&p_end_pow, r_acc);
            val_rs += self.rs_map.c[k] * term;
            for v in &mut p_mid_pow {
                *v = v.square();
            }
            for v in &mut p_out_pow {
                *v = v.square();
            }
            for v in &mut p_end_pow {
                *v = v.square();
            }
            eta_pow = eta_pow.square();
            eta2_pow = eta2_pow.square();
        }

        // 2. 1-shift MLE weight (`O(b)` closed form!):
        let eq_sh_r = eq_eval_e256(&self.r_shift, r_perm);
        let sh_eq_r = shift_eq_eval(&self.r_shift, r_perm);
        let val_shift = self.w_shift
            * (eq_sh_r * (eq_slot[SLOT_PREV0] + self.gamma_shift * eq_slot[SLOT_PREV1])
                + sh_eq_r * (eq_slot[SLOT_OUT0] + self.gamma_shift * eq_slot[SLOT_OUT1]));

        // 3. 8 wiring eval claims at `r_wire_prime`
        let eq_wp_r = eq_eval_e256(&self.r_wire_prime, r_perm);
        let g_we = powers_e256(self.gamma_wire_evals, 8);
        let slot_wire_sum = (0..8).fold(E256::ZERO, |a, k| a + g_we[k] * eq_slot[WIRE_SLOTS[k]]);
        let val_wire = self.w_wire * eq_wp_r * slot_wire_sum;

        // 4. Sparse public-input, root, layer-1 link, & Merkle-selector sum terms (`O(num_sigs)` via SplitEq!)
        let eq_pub = SplitEq::new(&self.r_pub);
        let eq_r = SplitEq::new(r_perm);
        let gp = powers_e256(self.gamma_pub, 12);

        let slot_end = gp[0] * eq_slot[SLOT_OUT0] + gp[1] * eq_slot[SLOT_OUT1];
        let slot_m0 = gp[2] * eq_slot[0]
            + gp[3] * eq_slot[1]
            + gp[4] * eq_slot[6]
            + gp[5] * eq_slot[7]
            + gp[6] * eq_slot[8]
            + gp[7] * eq_slot[9];
        let slot_m1 = gp[8] * eq_slot[0]
            + gp[9] * eq_slot[1]
            + gp[10] * (eq_slot[6] + eq_slot[SLOT_PREV0])
            + gp[11] * (eq_slot[7] + eq_slot[SLOT_PREV1]);
        let slot_merkle = gp[11] * (eq_slot[SLOT_SEL45] + eq_slot[SLOT_SEL67]);

        let mut sum_end = E256::ZERO;
        let mut sum_m0 = E256::ZERO;
        let mut sum_m1 = E256::ZERO;
        let mut sum_merkle = E256::ZERO;
        for s in 0..self.num_sigs {
            let base_t = s * VERIFY_PERMS_PER_SIG;
            let t_end = base_t + (VERIFY_PERMS_PER_SIG - 1);
            sum_end += eq_pub.at(t_end) * eq_r.at(t_end);
            sum_m0 += eq_pub.at(base_t) * eq_r.at(base_t);
            let t_m1 = base_t + 93;
            sum_m1 += eq_pub.at(t_m1) * eq_r.at(t_m1);
            for off in (77..77 + LAYER_HEIGHT).chain(170..170 + LAYER_HEIGHT) {
                let tm = base_t + off;
                sum_merkle += eq_pub.at(tm) * eq_r.at(tm);
            }
        }
        let val_pub = self.w_pub
            * (sum_end * slot_end + sum_m0 * slot_m0 + sum_m1 * slot_m1 + sum_merkle * slot_merkle);

        val_rs + val_shift + val_wire + val_pub
    }
}

/// Compute the expected public target `T_pub` from `(pks, msgs)` and `(r_pub, gamma_pub)`.
fn compute_public_target(
    pks: &[DirectXmssPublicKey],
    msgs: &[[u64; 4]],
    r_pub: &[E256],
    gamma_pub: E256,
) -> E256 {
    let eq_pub = SplitEq::new(r_pub);
    let gp = powers_e256(gamma_pub, 12);
    let mut acc = E256::ZERO;
    for (s, (pk, msg)) in pks.iter().zip(msgs).enumerate() {
        let base_t = s * VERIFY_PERMS_PER_SIG;
        let t_end = base_t + (VERIFY_PERMS_PER_SIG - 1);
        acc += eq_pub.at(t_end) * (gp[0] * K(pk.root[0]) + gp[1] * K(pk.root[1]));

        acc += eq_pub.at(base_t)
            * (gp[2] * K(pk.public_param[0])
                + gp[3] * K(pk.public_param[1])
                + gp[4] * K(msg[0])
                + gp[5] * K(msg[1])
                + gp[6] * K(msg[2])
                + gp[7] * K(msg[3]));

        let t_m1 = base_t + 93;
        acc += eq_pub.at(t_m1) * (gp[8] * K(pk.public_param[0]) + gp[9] * K(pk.public_param[1]));

        // Merkle selector sum `sel45 + sel67 == 1` (`K::ONE`)
        for off in (77..77 + LAYER_HEIGHT).chain(170..170 + LAYER_HEIGHT) {
            acc += eq_pub.at(base_t + off) * gp[11];
        }
    }
    acc
}

/// Prove BOTH Depth-12 Standard 24-Round Keccak-f[1600] GKR AND Direct `leanXMSS` Wiring/Public-Input
/// constraints for one batch, returning `(BatchCircuitProof, BatchWeightSpec)`.
pub fn prove_batch_circuit(
    witness_k: &[K],
    b: usize,
    pks: &[DirectXmssPublicKey],
    msgs: &[[u64; 4]],
    tr: &mut Transcript,
) -> (BatchCircuitProof, BatchWeightSpec) {
    let n_perms = 1usize << b;
    assert_eq!(witness_k.len(), n_perms * SLOTS_PER_PERM);
    assert_eq!(pks.len(), msgs.len());

    // 1. Depth-12 Keccak-f[1600] GKR
    let (gkr_proof, gkr_claims) = prove_keccak_gkr(witness_k, b, tr);

    // 2. Direct XMSS Chain & Merkle Wiring Degree-3 Zerocheck over `t in {0, 1}^b`
    let r_wire: Vec<E256> = (0..b).map(|_| tr.challenge_e256()).collect();
    let gamma_w = tr.challenge_e256();
    let gw = powers_e256(gamma_w, 6);

    let mut eq_w = eq_table_e256(&r_wire);
    // Extract the 8 slot columns of length `n_perms` (starts in base field `K`, then folds to `E256`)
    let mut cols: [Vec<E256>; 8] = core::array::from_fn(|k| {
        let slot = WIRE_SLOTS[k];
        (0..n_perms)
            .into_par_iter()
            .map(|t| E256::from(witness_k[t * SLOTS_PER_PERM + slot]))
            .collect()
    });

    let eval_c = |v: [E256; 8]| -> E256 {
        let [in4, in5, in6, in7, prev0, prev1, s45, s67] = v;
        gw[0] * s45 * (in4 + prev0)
            + gw[1] * s45 * (in5 + prev1)
            + gw[2] * s67 * (in6 + prev0)
            + gw[3] * s67 * (in7 + prev1)
            + gw[4] * s45 * (s45 + E256::ONE)
            + gw[5] * s67 * (s67 + E256::ONE)
    };

    let x_k = K::X;
    let mut wire_sc = Vec::with_capacity(b);
    let mut r_wire_prime = Vec::with_capacity(b);
    let mut running = E256::ZERO;
    let mut half = n_perms / 2;

    for _ in 0..b {
        let (g0, gx, gx1) = if half >= 1024 {
            (0..half)
                .into_par_iter()
                .fold(
                    || (E256::ZERO, E256::ZERO, E256::ZERO),
                    |(a0, ax, ax1), i| {
                        let (e0, e1) = (eq_w[i], eq_w[i + half]);
                        let de = e0 + e1;
                        let ex = e0 + de * x_k;
                        let ex1 = ex + de;

                        let mut v0 = [E256::ZERO; 8];
                        let mut vx = [E256::ZERO; 8];
                        let mut vx1 = [E256::ZERO; 8];
                        for k in 0..8 {
                            let c0 = cols[k][i];
                            let dc = c0 + cols[k][i + half];
                            v0[k] = c0;
                            vx[k] = c0 + dc * x_k;
                            vx1[k] = vx[k] + dc;
                        }
                        (
                            a0 + e0 * eval_c(v0),
                            ax + ex * eval_c(vx),
                            ax1 + ex1 * eval_c(vx1),
                        )
                    },
                )
                .reduce(
                    || (E256::ZERO, E256::ZERO, E256::ZERO),
                    |u, v| (u.0 + v.0, u.1 + v.1, u.2 + v.2),
                )
        } else {
            let (mut a0, mut ax, mut ax1) = (E256::ZERO, E256::ZERO, E256::ZERO);
            for i in 0..half {
                let (e0, e1) = (eq_w[i], eq_w[i + half]);
                let de = e0 + e1;
                let ex = e0 + de * x_k;
                let ex1 = ex + de;

                let mut v0 = [E256::ZERO; 8];
                let mut vx = [E256::ZERO; 8];
                let mut vx1 = [E256::ZERO; 8];
                for k in 0..8 {
                    let c0 = cols[k][i];
                    let dc = c0 + cols[k][i + half];
                    v0[k] = c0;
                    vx[k] = c0 + dc * x_k;
                    vx1[k] = vx[k] + dc;
                }
                a0 += e0 * eval_c(v0);
                ax += ex * eval_c(vx);
                ax1 += ex1 * eval_c(vx1);
            }
            (a0, ax, ax1)
        };

        let msg = Deg3Msg { g0, gx, gx1 };
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        tr.absorb_e256(msg.gx1);
        wire_sc.push(msg);

        let chal = tr.challenge_e256();
        running = msg.eval(running, chal);
        r_wire_prime.push(chal);

        let next_eq: Vec<E256> = (0..half)
            .map(|i| eq_w[i] + (eq_w[i] + eq_w[i + half]) * chal)
            .collect();
        eq_w = next_eq;
        for col in &mut cols {
            let next_c: Vec<E256> = if half >= 4096 {
                (0..half)
                    .into_par_iter()
                    .map(|i| col[i] + (col[i] + col[i + half]) * chal)
                    .collect()
            } else {
                (0..half)
                    .map(|i| col[i] + (col[i] + col[i + half]) * chal)
                    .collect()
            };
            *col = next_c;
        }
        half /= 2;
    }

    let wire_evals: [E256; 8] = core::array::from_fn(|k| cols[k][0]);
    debug_assert_eq!(eq_w[0] * eval_c(wire_evals), running, "wire zerocheck terminal mismatch");
    for &e in &wire_evals {
        tr.absorb_e256(e);
    }

    // 3. Draw Ring-Switching map + shift/public/wire batching challenges!
    let rs_map = RingSwitchMap::sample(tr);
    let eta = tr.challenge_e256();
    let eta2 = eta.square();
    let w_shift = tr.challenge_e256();
    let w_pub = tr.challenge_e256();
    let w_wire = tr.challenge_e256();
    let r_shift: Vec<E256> = (0..b).map(|_| tr.challenge_e256()).collect();
    let gamma_shift = tr.challenge_e256();
    let r_pub: Vec<E256> = (0..b).map(|_| tr.challenge_e256()).collect();
    let gamma_pub = tr.challenge_e256();
    let gamma_wire_evals = tr.challenge_e256();

    let combined_slices: [E256; 64] = core::array::from_fn(|z| {
        gkr_claims.s_mid[z] + eta * gkr_claims.s_out[z] + eta2 * gkr_claims.s_end[z]
    });
    let t_rs = rs_map.target_from_slices(&combined_slices);
    let t_pub = compute_public_target(pks, msgs, &r_pub, gamma_pub);
    let g_we = powers_e256(gamma_wire_evals, 8);
    let t_wire = (0..8).fold(E256::ZERO, |a, k| a + g_we[k] * wire_evals[k]);
    let target = t_rs + w_pub * t_pub + w_wire * t_wire; // `t_shift == 0`!

    let proof = BatchCircuitProof {
        gkr: gkr_proof,
        wiring: XmssWiringProof {
            wire_sc,
            wire_evals,
        },
    };
    let spec = BatchWeightSpec {
        b,
        num_sigs: pks.len(),
        rs_map,
        eta,
        p_mid: gkr_claims.p_mid,
        p_out: gkr_claims.p_out,
        p_end: gkr_claims.p_end,
        w_shift,
        w_pub,
        w_wire,
        r_shift,
        gamma_shift,
        r_pub,
        gamma_pub,
        r_wire_prime,
        gamma_wire_evals,
        target,
    };
    (proof, spec)
}

/// Standalone verifier for ONE batch's Depth-12 Keccak-f[1600] GKR + Direct XMSS Wiring Zerocheck!
/// Returns the verified `BatchWeightSpec` (to be folded across all `M=8` batches inside WARP!).
pub fn verify_batch_circuit(
    proof: &BatchCircuitProof,
    b: usize,
    pks: &[DirectXmssPublicKey],
    msgs: &[[u64; 4]],
    tr: &mut Transcript,
) -> Result<BatchWeightSpec, &'static str> {
    if pks.len() != msgs.len() || proof.wiring.wire_sc.len() != b {
        return Err("batch circuit shape mismatch");
    }
    let gkr_claims = verify_keccak_gkr(&proof.gkr, b, tr)?;

    // Verify Direct XMSS Wiring Zerocheck
    let r_wire: Vec<E256> = (0..b).map(|_| tr.challenge_e256()).collect();
    let gamma_w = tr.challenge_e256();
    let gw = powers_e256(gamma_w, 6);

    let mut running = E256::ZERO;
    let mut r_wire_prime = Vec::with_capacity(b);
    for msg in &proof.wiring.wire_sc {
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        tr.absorb_e256(msg.gx1);
        let chal = tr.challenge_e256();
        running = msg.eval(running, chal);
        r_wire_prime.push(chal);
    }
    let [in4, in5, in6, in7, prev0, prev1, s45, s67] = proof.wiring.wire_evals;
    let c_val = gw[0] * s45 * (in4 + prev0)
        + gw[1] * s45 * (in5 + prev1)
        + gw[2] * s67 * (in6 + prev0)
        + gw[3] * s67 * (in7 + prev1)
        + gw[4] * s45 * (s45 + E256::ONE)
        + gw[5] * s67 * (s67 + E256::ONE);
    if eq_eval_e256(&r_wire, &r_wire_prime) * c_val != running {
        return Err("XMSS wiring zerocheck terminal mismatch");
    }
    for &e in &proof.wiring.wire_evals {
        tr.absorb_e256(e);
    }

    // Reconstruct Ring-Switching + Shift + Public + Wire combined weighted-sum target!
    let rs_map = RingSwitchMap::sample(tr);
    let eta = tr.challenge_e256();
    let eta2 = eta.square();
    let w_shift = tr.challenge_e256();
    let w_pub = tr.challenge_e256();
    let w_wire = tr.challenge_e256();
    let r_shift: Vec<E256> = (0..b).map(|_| tr.challenge_e256()).collect();
    let gamma_shift = tr.challenge_e256();
    let r_pub: Vec<E256> = (0..b).map(|_| tr.challenge_e256()).collect();
    let gamma_pub = tr.challenge_e256();
    let gamma_wire_evals = tr.challenge_e256();

    let combined_slices: [E256; 64] = core::array::from_fn(|z| {
        gkr_claims.s_mid[z] + eta * gkr_claims.s_out[z] + eta2 * gkr_claims.s_end[z]
    });
    let t_rs = rs_map.target_from_slices(&combined_slices);
    let t_pub = compute_public_target(pks, msgs, &r_pub, gamma_pub);
    let g_we = powers_e256(gamma_wire_evals, 8);
    let t_wire = (0..8).fold(E256::ZERO, |a, k| a + g_we[k] * proof.wiring.wire_evals[k]);
    let target = t_rs + w_pub * t_pub + w_wire * t_wire;

    Ok(BatchWeightSpec {
        b,
        num_sigs: pks.len(),
        rs_map,
        eta,
        p_mid: gkr_claims.p_mid,
        p_out: gkr_claims.p_out,
        p_end: gkr_claims.p_end,
        w_shift,
        w_pub,
        w_wire,
        r_shift,
        gamma_shift,
        r_pub,
        gamma_pub,
        r_wire_prime,
        gamma_wire_evals,
        target,
    })
}

// =============================================================================
// 8. Sound Batched Single-GKR + Wiring Across All `M = 2^{m_log}` Batches (Milestone 8!)
// =============================================================================
//
// Proves ALL `M = 8` batches of height `b` using ONE single `(b + 3)`-height Depth-12 Keccak-f[1600]
// GKR + ONE `(b + 3)`-round Direct XMSS Wiring Zerocheck (`~60 KiB` instead of `8 × 57 KiB = 456 KiB`,
// saving `-396 KiB` with full `E256` soundness!) and emits `BatchedWeightSpec` directly into `WARP M=8`!

/// Shared precomputed tables across all `M` batches for fast `BatchedWeightSpec::materialize_batch_weight`.
pub struct BatchedSharedTables {
    rs_lut: RingSwitchLut,
    eq_mid_b: Vec<E256>,
    eq_out_b: Vec<E256>,
    eq_end_b: Vec<E256>,
    eq_sh_b: Vec<E256>,
    eq_pub_b: Vec<E256>,
    eq_wire_b: Vec<E256>,
    eq_mid_p: Vec<E256>,
    eq_mid_s: Vec<E256>,
    eq_out_p: Vec<E256>,
    eq_out_s: Vec<E256>,
    eq_end_p: Vec<E256>,
    eq_end_s: Vec<E256>,
    eq_sh_p: Vec<E256>,
    eq_wp_p: Vec<E256>,
    eq_pub_p: SplitEq,
    g_we: Vec<E256>,
    gp: Vec<E256>,
}

/// Exact verifier-evaluable combined weighted-sum specification across all `M = 2^{m_log}` committed
/// batch polynomials `Q_0, ..., Q_{M-1}` (`sum_{m=0}^{M-1} sum_{u in {0,1}^{b+6}} W_m(u) * Q_m(u) == target`)!
#[derive(Clone, Debug)]
pub struct BatchedWeightSpec {
    pub m_batches: usize,
    pub m_log: usize,
    pub b: usize,
    pub sigs_per_batch: usize,
    pub rs_map: RingSwitchMap,
    pub eta: E256,
    /// Full `(m_log + b + 6)`-coord bit-slice claim points from the single `(b + m_log)`-height GKR!
    pub p_mid: Vec<E256>,
    pub p_out: Vec<E256>,
    pub p_end: Vec<E256>,
    pub w_shift: E256,
    pub w_pub: E256,
    pub w_wire: E256,
    /// Full `(m_log + b)`-coord points (`[..m_log]` = batch selector, `[m_log..]` = in-batch perm)!
    pub r_shift: Vec<E256>,
    pub gamma_shift: E256,
    pub r_pub: Vec<E256>,
    pub gamma_pub: E256,
    pub r_wire_prime: Vec<E256>,
    pub gamma_wire_evals: E256,
    pub target: E256,
}

/// Precomputed L2-resident `SplitEq` row evaluator + lane-bucketed sparse public deltas for
/// Milestone 15 Direct-Spec Streaming L0 WHIR (eliminates `256 MiB` `eq_*_p` alloc/munmap + dTLB thrashing!).
pub struct DirectL0WeightEval {
    rs_lut: RingSwitchLut,
    eq_mid_p: SplitEq,
    eq_out_p: Option<SplitEq>,
    eq_end_p: SplitEq,
    eq_sh_p: SplitEq,
    eq_wp_p: SplitEq,
    n_perms: usize,
    w_shift4: E256x4,
    g_we_scaled4: [E256x4; 2],
    /// Pre-scaled slot tables (`mid_s4` fuses `cm*eq_mid_s + co*eq_out_s` when `p_mid[..b] == p_out[..b]`!).
    same_mid_out_p: bool,
    mid_s4: [E256x4; 16],
    out_s4: [E256x4; 16],
    end_s4: [E256x4; 16],
    mid_nz: [bool; 16],
    out_nz: [bool; 16],
    /// Sparse public-input weight deltas bucketed by WHIR L0 lane `m in 0..2^{k0}`:
    /// each entry is `(local_j, delta)` where `local_j in 0..msg_len`!
    pub pub_deltas_by_lane: Vec<Vec<(usize, E256)>>,
}

impl DirectL0WeightEval {
    /// Evaluate `(eq_mid, eq_end, eq_sh, eq_wp)` at permutation `t` in ONE single AVX-512 `E256x4::mul`
    /// from L2-hot `SplitEq` tables (`~480 KiB` total vs `256 MiB`!).
    #[inline(always)]
    fn eval_eq4(&self, t: usize) -> [E256; 4] {
        let hi_i = t >> self.eq_mid_p.lo_bits;
        let lo_i = t & self.eq_mid_p.lo_mask;
        let hi = E256x4::from_array([
            self.eq_mid_p.hi[hi_i],
            self.eq_end_p.hi[hi_i],
            self.eq_sh_p.hi[hi_i],
            self.eq_wp_p.hi[hi_i],
        ]);
        let lo = E256x4::from_array([
            self.eq_mid_p.lo[lo_i],
            self.eq_end_p.lo[lo_i],
            self.eq_sh_p.lo[lo_i],
            self.eq_wp_p.lo[lo_i],
        ]);
        hi.mul(lo).to_array()
    }

    #[inline(always)]
    fn fill_pre_rs(&self, t: usize, mp: E256, ep: E256, row: &mut [E256; SLOTS_PER_PERM]) {
        let mp4 = E256x4::splat(mp);
        let ep4 = E256x4::splat(ep);
        if self.same_mid_out_p {
            for c in 0..16 {
                let mut acc = E256x4Acc::zero();
                acc.mul_acc(ep4, self.end_s4[c]);
                if self.mid_nz[c] {
                    acc.mul_acc(mp4, self.mid_s4[c]);
                }
                acc.finish().write_slice(&mut row[c * 4..]);
            }
        } else {
            let op4 = E256x4::splat(self.eq_out_p.as_ref().unwrap().at(t));
            for c in 0..16 {
                let mut acc = E256x4Acc::zero();
                acc.mul_acc(ep4, self.end_s4[c]);
                if self.mid_nz[c] {
                    acc.mul_acc(mp4, self.mid_s4[c]);
                }
                if self.out_nz[c] {
                    acc.mul_acc(op4, self.out_s4[c]);
                }
                acc.finish().write_slice(&mut row[c * 4..]);
            }
        }
    }

    #[inline(always)]
    fn apply_sparse_shift_wire(&self, t: usize, es: E256, ew: E256, row: &mut [E256; SLOTS_PER_PERM]) {
        let es_next = if t + 1 < self.n_perms {
            self.eq_sh_p.at(t + 1)
        } else {
            E256::ZERO
        };
        let sh_vals = self
            .w_shift4
            .mul(E256x4::from_array([es, es, es_next, es_next]))
            .to_array();
        row[SLOT_PREV0] += sh_vals[0];
        row[SLOT_PREV1] += sh_vals[1];
        row[SLOT_OUT0] += sh_vals[2];
        row[SLOT_OUT1] += sh_vals[3];
        let ew4 = E256x4::splat(ew);
        let w0 = ew4.mul(self.g_we_scaled4[0]).to_array();
        let w1 = ew4.mul(self.g_we_scaled4[1]).to_array();
        for k in 0..4 {
            row[WIRE_SLOTS[k]] += w0[k];
            row[WIRE_SLOTS[4 + k]] += w1[k];
        }
    }

    #[inline(always)]
    fn fill_pre_rs_x4(&self, t: usize, mp: E256, ep: E256, row: &mut [E256x4; 16]) {
        let mp4 = E256x4::splat(mp);
        let ep4 = E256x4::splat(ep);
        if self.same_mid_out_p {
            for c in 0..16 {
                let mut acc = E256x4Acc::zero();
                acc.mul_acc(ep4, self.end_s4[c]);
                if self.mid_nz[c] {
                    acc.mul_acc(mp4, self.mid_s4[c]);
                }
                row[c] = acc.finish();
            }
        } else {
            let op4 = E256x4::splat(self.eq_out_p.as_ref().unwrap().at(t));
            for c in 0..16 {
                let mut acc = E256x4Acc::zero();
                acc.mul_acc(ep4, self.end_s4[c]);
                if self.mid_nz[c] {
                    acc.mul_acc(mp4, self.mid_s4[c]);
                }
                if self.out_nz[c] {
                    acc.mul_acc(op4, self.out_s4[c]);
                }
                row[c] = acc.finish();
            }
        }
    }

    #[inline(always)]
    fn add_slot_x4(row: &mut [E256x4; 16], slot: usize, v: E256) {
        let c = slot >> 2;
        let l = slot & 3;
        row[c].c0[l] += v.c0;
        row[c].c1[l] += v.c1;
    }

    #[inline(always)]
    fn apply_sparse_shift_wire_x4_val(&self, es: E256, es_next: E256, ew: E256, row: &mut [E256x4; 16]) {
        let sh_vals = self
            .w_shift4
            .mul(E256x4::from_array([es, es, es_next, es_next]))
            .to_array();
        Self::add_slot_x4(row, SLOT_PREV0, sh_vals[0]);
        Self::add_slot_x4(row, SLOT_PREV1, sh_vals[1]);
        Self::add_slot_x4(row, SLOT_OUT0, sh_vals[2]);
        Self::add_slot_x4(row, SLOT_OUT1, sh_vals[3]);
        let ew4 = E256x4::splat(ew);
        let w0 = ew4.mul(self.g_we_scaled4[0]).to_array();
        let w1 = ew4.mul(self.g_we_scaled4[1]).to_array();
        for k in 0..4 {
            Self::add_slot_x4(row, WIRE_SLOTS[k], w0[k]);
            Self::add_slot_x4(row, WIRE_SLOTS[4 + k], w1[k]);
        }
    }

    /// Compute TWO 64-slot dense weight rows (`t0`, `t1`) directly into `E256x4` SoA layout
    /// (zero AoS<->SoA round-trips + shared GFNI `32x32` broadcasts + batched AVX-512 `es_next`!).
    #[inline(always)]
    pub fn build_dense_row_2x_x4(
        &self,
        t0: usize,
        t1: usize,
        row0: &mut [E256x4; 16],
        row1: &mut [E256x4; 16],
    ) {
        let [mp0, ep0, es0, ew0] = self.eval_eq4(t0);
        let [mp1, ep1, es1, ew1] = self.eval_eq4(t1);
        let hi_b = self.eq_sh_p.lo_bits;
        let lo_m = self.eq_sh_p.lo_mask;
        let (h0, l0) = if t0 + 1 < self.n_perms {
            (self.eq_sh_p.hi[(t0 + 1) >> hi_b], self.eq_sh_p.lo[(t0 + 1) & lo_m])
        } else {
            (E256::ZERO, E256::ZERO)
        };
        let (h1, l1) = if t1 + 1 < self.n_perms {
            (self.eq_sh_p.hi[(t1 + 1) >> hi_b], self.eq_sh_p.lo[(t1 + 1) & lo_m])
        } else {
            (E256::ZERO, E256::ZERO)
        };
        let es_next_pair = E256x4::from_array([h0, h1, E256::ZERO, E256::ZERO])
            .mul(E256x4::from_array([l0, l1, E256::ZERO, E256::ZERO]))
            .to_array();
        self.fill_pre_rs_x4(t0, mp0, ep0, row0);
        self.fill_pre_rs_x4(t1, mp1, ep1, row1);
        self.rs_lut.apply_row64_x2_soa_in_place(row0, row1);
        self.apply_sparse_shift_wire_x4_val(es0, es_next_pair[0], ew0, row0);
        self.apply_sparse_shift_wire_x4_val(es1, es_next_pair[1], ew1, row1);
    }

    /// Compute ONE 64-slot dense weight row (`t`) directly into `E256x4` SoA layout.
    #[inline(always)]
    pub fn build_dense_row_x4(&self, t: usize, row: &mut [E256x4; 16]) {
        let mut tmp = [E256::ZERO; SLOTS_PER_PERM];
        self.build_dense_row(t, &mut tmp);
        for c in 0..16 {
            row[c] = E256x4::from_slice(&tmp[c * 4..]);
        }
    }

    /// Compute the 64-slot dense weight row (Ring-Switching + 1-Shift + Wiring, excluding sparse
    /// public deltas which live in `pub_deltas_by_lane`) for permutation `t in 0..2^b` in L1 cache!
    #[inline(always)]
    pub fn build_dense_row(&self, t: usize, row: &mut [E256; SLOTS_PER_PERM]) {
        let [mp, ep, es, ew] = self.eval_eq4(t);
        self.fill_pre_rs(t, mp, ep, row);
        self.rs_lut.apply_row64_in_place(row);
        self.apply_sparse_shift_wire(t, es, ew, row);
    }

    /// Compute TWO 64-slot dense weight rows (`t0`, `t1`) together, sharing GFNI `32x32` broadcasts!
    #[inline(always)]
    pub fn build_dense_row_2x(
        &self,
        t0: usize,
        t1: usize,
        row0: &mut [E256; SLOTS_PER_PERM],
        row1: &mut [E256; SLOTS_PER_PERM],
    ) {
        let [mp0, ep0, es0, ew0] = self.eval_eq4(t0);
        let [mp1, ep1, es1, ew1] = self.eval_eq4(t1);
        self.fill_pre_rs(t0, mp0, ep0, row0);
        self.fill_pre_rs(t1, mp1, ep1, row1);
        self.rs_lut.apply_row64_x2_in_place(row0, row1);
        self.apply_sparse_shift_wire(t0, es0, ew0, row0);
        self.apply_sparse_shift_wire(t1, es1, ew1, row1);
    }
}

impl BatchedWeightSpec {
    /// Build an L2-resident `DirectL0WeightEval` for Direct-Spec Streaming L0 WHIR (`m_batches == 1`, `b >= k0`).
    /// Uses `SplitEq` (`~480 KiB` total vs `256 MiB`!) -> zero cold allocations & zero dTLB thrashing!
    pub fn build_direct_l0_eval(&self, k0: usize) -> DirectL0WeightEval {
        assert_eq!(self.m_batches, 1);
        assert_eq!(self.m_log, 0);
        assert!(self.b >= k0);
        let ml = self.m_log;
        let b = self.b;
        let n_perms = 1usize << b;
        let lanes0 = 1usize << k0;
        let perms_per_lane = 1usize << (b - k0);
        let rs_lut = self.rs_map.build_lut();
        let same_mid_out_p = self.p_mid[ml..ml + b] == self.p_out[ml..ml + b];
        let eq_mid_p = SplitEq::new(&self.p_mid[ml..ml + b]);
        let eq_out_p = if same_mid_out_p {
            None
        } else {
            Some(SplitEq::new(&self.p_out[ml..ml + b]))
        };
        let eq_end_p = SplitEq::new(&self.p_end[ml..ml + b]);
        let eq_sh_p = SplitEq::new(&self.r_shift[ml..]);
        let eq_wp_p = SplitEq::new(&self.r_wire_prime[ml..]);
        let eq_pub_p = SplitEq::new(&self.r_pub[ml..]);

        let eq_mid_s = eq_table_e256(&self.p_mid[ml + b..]);
        let eq_out_s = eq_table_e256(&self.p_out[ml + b..]);
        let eq_end_s = eq_table_e256(&self.p_end[ml + b..]);
        let g_we = powers_e256(self.gamma_wire_evals, 8);
        let gp = powers_e256(self.gamma_pub, 12);

        let cm = E256::ONE;
        let co = self.eta;
        let ce = self.eta.square();
        let w_shift = self.w_shift;
        let w_shift_g = w_shift * self.gamma_shift;
        let w_wire = self.w_wire;
        let wp = self.w_pub;
        let g_we_scaled: [E256; 8] = core::array::from_fn(|k| w_wire * g_we[k]);

        let mid_scaled: [E256; SLOTS_PER_PERM] = core::array::from_fn(|s| {
            if same_mid_out_p {
                cm * eq_mid_s[s] + co * eq_out_s[s]
            } else {
                cm * eq_mid_s[s]
            }
        });
        let out_scaled: [E256; SLOTS_PER_PERM] = core::array::from_fn(|s| co * eq_out_s[s]);
        let end_scaled: [E256; SLOTS_PER_PERM] = core::array::from_fn(|s| ce * eq_end_s[s]);

        let mid_s4: [E256x4; 16] =
            core::array::from_fn(|c| E256x4::from_slice(&mid_scaled[c * 4..]));
        let out_s4: [E256x4; 16] =
            core::array::from_fn(|c| E256x4::from_slice(&out_scaled[c * 4..]));
        let end_s4: [E256x4; 16] =
            core::array::from_fn(|c| E256x4::from_slice(&end_scaled[c * 4..]));
        let mid_nz: [bool; 16] =
            core::array::from_fn(|c| (0..4).any(|k| mid_scaled[c * 4 + k] != E256::ZERO));
        let out_nz: [bool; 16] =
            core::array::from_fn(|c| (0..4).any(|k| out_scaled[c * 4 + k] != E256::ZERO));

        const DELTAS_PER_SIG: usize = 14 + 4 * LAYER_HEIGHT;
        let mut pub_deltas_by_lane: Vec<Vec<(usize, E256)>> = vec![Vec::new(); lanes0];
        let per_sig: Vec<[(usize, usize, E256); DELTAS_PER_SIG]> = (0..self.sigs_per_batch)
            .into_par_iter()
            .map(|s| {
                let mut out = [(0usize, 0usize, E256::ZERO); DELTAS_PER_SIG];
                let mut idx = 0usize;
                let mut push = |t: usize, slot: usize, delta: E256| {
                    let lane = t / perms_per_lane;
                    let local_t = t - lane * perms_per_lane;
                    out[idx] = (lane, local_t * SLOTS_PER_PERM + slot, delta);
                    idx += 1;
                };
                let base_t = s * VERIFY_PERMS_PER_SIG;
                let t_end = base_t + (VERIFY_PERMS_PER_SIG - 1);
                let e_end = wp * eq_pub_p.at(t_end);
                push(t_end, SLOT_OUT0, e_end * gp[0]);
                push(t_end, SLOT_OUT1, e_end * gp[1]);

                let t_m0 = base_t;
                let e_m0 = wp * eq_pub_p.at(t_m0);
                push(t_m0, 0, e_m0 * gp[2]);
                push(t_m0, 1, e_m0 * gp[3]);
                push(t_m0, 6, e_m0 * gp[4]);
                push(t_m0, 7, e_m0 * gp[5]);
                push(t_m0, 8, e_m0 * gp[6]);
                push(t_m0, 9, e_m0 * gp[7]);

                let t_m1 = base_t + 93;
                let e_m1 = wp * eq_pub_p.at(t_m1);
                push(t_m1, 0, e_m1 * gp[8]);
                push(t_m1, 1, e_m1 * gp[9]);
                push(t_m1, 6, e_m1 * gp[10]);
                push(t_m1, SLOT_PREV0, e_m1 * gp[10]);
                push(t_m1, 7, e_m1 * gp[11]);
                push(t_m1, SLOT_PREV1, e_m1 * gp[11]);

                for off in (77..77 + LAYER_HEIGHT).chain(170..170 + LAYER_HEIGHT) {
                    let tm = base_t + off;
                    let em = wp * eq_pub_p.at(tm) * gp[11];
                    push(tm, SLOT_SEL45, em);
                    push(tm, SLOT_SEL67, em);
                }
                debug_assert_eq!(idx, DELTAS_PER_SIG);
                out
            })
            .collect();
        for arr in &per_sig {
            for &(lane, local_j, delta) in arr {
                pub_deltas_by_lane[lane].push((local_j, delta));
            }
        }

        let w_shift4 = E256x4::from_array([w_shift, w_shift_g, w_shift, w_shift_g]);
        let g_we_scaled4 = [
            E256x4::from_slice(&g_we_scaled[0..4]),
            E256x4::from_slice(&g_we_scaled[4..8]),
        ];

        DirectL0WeightEval {
            rs_lut,
            eq_mid_p,
            eq_out_p,
            eq_end_p,
            eq_sh_p,
            eq_wp_p,
            n_perms,
            w_shift4,
            g_we_scaled4,
            same_mid_out_p,
            mid_s4,
            out_s4,
            end_s4,
            mid_nz,
            out_nz,
            pub_deltas_by_lane,
        }
    }

    /// Precompute all shared `eq` tables and `RingSwitchLut` ONCE across all `M = 8` batches!
    pub fn build_shared_tables(&self) -> BatchedSharedTables {
        let ml = self.m_log;
        let b = self.b;
        let eq_mid_p = eq_table_e256(&self.p_mid[ml..ml + b]);
        let eq_out_p = if self.p_mid[ml..ml + b] == self.p_out[ml..ml + b] {
            Vec::new()
        } else {
            eq_table_e256(&self.p_out[ml..ml + b])
        };
        BatchedSharedTables {
            rs_lut: self.rs_map.build_lut(),
            eq_mid_b: eq_table_e256(&self.p_mid[..ml]),
            eq_out_b: eq_table_e256(&self.p_out[..ml]),
            eq_end_b: eq_table_e256(&self.p_end[..ml]),
            eq_sh_b: eq_table_e256(&self.r_shift[..ml]),
            eq_pub_b: eq_table_e256(&self.r_pub[..ml]),
            eq_wire_b: eq_table_e256(&self.r_wire_prime[..ml]),
            eq_mid_p,
            eq_mid_s: eq_table_e256(&self.p_mid[ml + b..]),
            eq_out_p,
            eq_out_s: eq_table_e256(&self.p_out[ml + b..]),
            eq_end_p: eq_table_e256(&self.p_end[ml..ml + b]),
            eq_end_s: eq_table_e256(&self.p_end[ml + b..]),
            eq_sh_p: eq_table_e256(&self.r_shift[ml..]),
            eq_wp_p: eq_table_e256(&self.r_wire_prime[ml..]),
            eq_pub_p: SplitEq::new(&self.r_pub[ml..]),
            g_we: powers_e256(self.gamma_wire_evals, 8),
            gp: powers_e256(self.gamma_pub, 12),
        }
    }

    /// Materialize batch `m`'s `2^{b+6}` weight table `W_m` using precomputed `shared` tables!
    pub fn materialize_batch_weight(&self, m: usize, sh: &BatchedSharedTables) -> Vec<E256> {
        let n_perms = 1usize << self.b;
        let total_len = n_perms * SLOTS_PER_PERM;
        let cm = sh.eq_mid_b[m];
        let co = self.eta * sh.eq_out_b[m];
        let ce = self.eta.square() * sh.eq_end_b[m];
        let w_shift = self.w_shift * sh.eq_sh_b[m];
        let w_shift_g = w_shift * self.gamma_shift;
        let w_wire = self.w_wire * sh.eq_wire_b[m];
        let wp = self.w_pub * sh.eq_pub_b[m];

        let mut w: Vec<E256> = unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(total_len) };
        let mid_s4: [E256x4; 16] =
            core::array::from_fn(|c| E256x4::from_slice(&sh.eq_mid_s[c * 4..]));
        let out_s4: [E256x4; 16] =
            core::array::from_fn(|c| E256x4::from_slice(&sh.eq_out_s[c * 4..]));
        let end_s4: [E256x4; 16] =
            core::array::from_fn(|c| E256x4::from_slice(&sh.eq_end_s[c * 4..]));
        let eq_out_p: &[E256] = if sh.eq_out_p.is_empty() {
            &sh.eq_mid_p
        } else {
            &sh.eq_out_p
        };
        w.par_chunks_mut(SLOTS_PER_PERM)
            .enumerate()
            .for_each(|(t, row)| {
                let mp4 = E256x4::splat(cm * sh.eq_mid_p[t]);
                let op4 = E256x4::splat(co * eq_out_p[t]);
                let ep4 = E256x4::splat(ce * sh.eq_end_p[t]);
                for c in 0..16 {
                    mp4.mul(mid_s4[c])
                        .mul_acc(op4, out_s4[c])
                        .mul_acc(ep4, end_s4[c])
                        .write_slice(&mut row[c * 4..]);
                }
                sh.rs_lut.apply_row64_in_place(row);
                let es = sh.eq_sh_p[t];
                row[SLOT_PREV0] += w_shift * es;
                row[SLOT_PREV1] += w_shift_g * es;
                if t + 1 < n_perms {
                    let es_next = sh.eq_sh_p[t + 1];
                    row[SLOT_OUT0] += w_shift * es_next;
                    row[SLOT_OUT1] += w_shift_g * es_next;
                }
                let ew = sh.eq_wp_p[t] * w_wire;
                for k in 0..8 {
                    row[WIRE_SLOTS[k]] += ew * sh.g_we[k];
                }
            });

        let gp = &sh.gp;
        for s in 0..self.sigs_per_batch {
            let base_t = s * VERIFY_PERMS_PER_SIG;
            let t_end = base_t + (VERIFY_PERMS_PER_SIG - 1);
            let e_end = wp * sh.eq_pub_p.at(t_end);
            w[t_end * SLOTS_PER_PERM + SLOT_OUT0] += e_end * gp[0];
            w[t_end * SLOTS_PER_PERM + SLOT_OUT1] += e_end * gp[1];

            let t_m0 = base_t;
            let e_m0 = wp * sh.eq_pub_p.at(t_m0);
            w[t_m0 * SLOTS_PER_PERM + 0] += e_m0 * gp[2];
            w[t_m0 * SLOTS_PER_PERM + 1] += e_m0 * gp[3];
            w[t_m0 * SLOTS_PER_PERM + 6] += e_m0 * gp[4];
            w[t_m0 * SLOTS_PER_PERM + 7] += e_m0 * gp[5];
            w[t_m0 * SLOTS_PER_PERM + 8] += e_m0 * gp[6];
            w[t_m0 * SLOTS_PER_PERM + 9] += e_m0 * gp[7];

            let t_m1 = base_t + 93;
            let e_m1 = wp * sh.eq_pub_p.at(t_m1);
            w[t_m1 * SLOTS_PER_PERM + 0] += e_m1 * gp[8];
            w[t_m1 * SLOTS_PER_PERM + 1] += e_m1 * gp[9];
            w[t_m1 * SLOTS_PER_PERM + 6] += e_m1 * gp[10];
            w[t_m1 * SLOTS_PER_PERM + SLOT_PREV0] += e_m1 * gp[10];
            w[t_m1 * SLOTS_PER_PERM + 7] += e_m1 * gp[11];
            w[t_m1 * SLOTS_PER_PERM + SLOT_PREV1] += e_m1 * gp[11];

            for off in (77..77 + LAYER_HEIGHT).chain(170..170 + LAYER_HEIGHT) {
                let tm = base_t + off;
                let em = wp * sh.eq_pub_p.at(tm) * gp[11];
                w[tm * SLOTS_PER_PERM + SLOT_SEL45] += em;
                w[tm * SLOTS_PER_PERM + SLOT_SEL67] += em;
            }
        }
        w
    }

    /// Fused weight materialization + WARP Round 0 sumcheck `(s0, s2)` in ONE pass!
    /// Eliminates a full `4.29 GiB` cold DRAM re-read of `w_tables` across all `M = 8` batches!
    pub fn materialize_batch_weight_and_r0(
        &self,
        m: usize,
        sh: &BatchedSharedTables,
        witness_k: &[K],
    ) -> (Vec<E256>, E256, E256) {
        let total_len = (1usize << self.b) * SLOTS_PER_PERM;
        let mut w: Vec<E256> = unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(total_len) };
        let (s0, s2) = self.materialize_batch_weight_and_r0_into(m, sh, witness_k, &mut w);
        (w, s0, s2)
    }

    /// Zero-allocation fused weight materialization + WARP Round 0 sumcheck directly into an
    /// already-faulted `&mut [E256]` slice (reused from GKR's `BlockWitness` arena!).
    pub fn materialize_batch_weight_and_r0_into(
        &self,
        m: usize,
        sh: &BatchedSharedTables,
        witness_k: &[K],
        w: &mut [E256],
    ) -> (E256, E256) {
        let n_perms = 1usize << self.b;
        let half_perms = n_perms / 2;
        let total_len = n_perms * SLOTS_PER_PERM;
        let half = total_len / 2;
        debug_assert_eq!(witness_k.len(), total_len);
        debug_assert_eq!(w.len(), total_len);
        let cm = sh.eq_mid_b[m];
        let co = self.eta * sh.eq_out_b[m];
        let ce = self.eta.square() * sh.eq_end_b[m];
        let w_shift = self.w_shift * sh.eq_sh_b[m];
        let w_shift_g = w_shift * self.gamma_shift;
        let w_wire = self.w_wire * sh.eq_wire_b[m];
        let wp = self.w_pub * sh.eq_pub_b[m];

        let mid_s4: [E256x4; 16] =
            core::array::from_fn(|c| E256x4::from_slice(&sh.eq_mid_s[c * 4..]));
        let out_s4: [E256x4; 16] =
            core::array::from_fn(|c| E256x4::from_slice(&sh.eq_out_s[c * 4..]));
        let end_s4: [E256x4; 16] =
            core::array::from_fn(|c| E256x4::from_slice(&sh.eq_end_s[c * 4..]));

        // Exact structural sparsity of `eq_mid_s` (`s5=1` -> `0..32` ALL ZERO!) and `eq_out_s`
        // (`SLOT_OUT0=26, SLOT_OUT1=27` -> ONLY `c == 6` non-zero!): cuts `48 -> 25` `E256x4` muls/row!
        let mid_nz: [bool; 16] =
            core::array::from_fn(|c| (0..4).any(|k| sh.eq_mid_s[c * 4 + k] != E256::ZERO));
        let out_nz: [bool; 16] =
            core::array::from_fn(|c| (0..4).any(|k| sh.eq_out_s[c * 4 + k] != E256::ZERO));

        let (w_lo, w_hi) = w.split_at_mut(half);
        let (f_lo, f_hi) = witness_k.split_at(half);

        let eq_out_p: &[E256] = if sh.eq_out_p.is_empty() {
            &sh.eq_mid_p
        } else {
            &sh.eq_out_p
        };
        let build_row = |t: usize, row: &mut [E256]| {
            let mp4 = E256x4::splat(cm * sh.eq_mid_p[t]);
            let op4 = E256x4::splat(co * eq_out_p[t]);
            let ep4 = E256x4::splat(ce * sh.eq_end_p[t]);
            for c in 0..16 {
                let mut v = ep4.mul(end_s4[c]);
                if mid_nz[c] {
                    v = v.mul_acc(mp4, mid_s4[c]);
                }
                if out_nz[c] {
                    v = v.mul_acc(op4, out_s4[c]);
                }
                v.write_slice(&mut row[c * 4..]);
            }
            sh.rs_lut.apply_row64_in_place(row);
            let es = sh.eq_sh_p[t];
            row[SLOT_PREV0] += w_shift * es;
            row[SLOT_PREV1] += w_shift_g * es;
            if t + 1 < n_perms {
                let es_next = sh.eq_sh_p[t + 1];
                row[SLOT_OUT0] += w_shift * es_next;
                row[SLOT_OUT1] += w_shift_g * es_next;
            }
            let ew = sh.eq_wp_p[t] * w_wire;
            for k in 0..8 {
                row[WIRE_SLOTS[k]] += ew * sh.g_we[k];
            }
        };

        let (mut s0, mut s2) = w_lo
            .par_chunks_mut(SLOTS_PER_PERM * 64)
            .zip(w_hi.par_chunks_mut(SLOTS_PER_PERM * 64))
            .zip(
                f_lo.par_chunks(SLOTS_PER_PERM * 64)
                    .zip(f_hi.par_chunks(SLOTS_PER_PERM * 64)),
            )
            .enumerate()
            .map(|(cid, ((wlc, whc), (flc, fhc)))| {
                let rows_in_chunk = wlc.len() / SLOTS_PER_PERM;
                let t0 = cid * 64;
                let mut a0 = E256x4::ZERO;
                let mut a2 = E256x4::ZERO;
                for r in 0..rows_in_chunk {
                    let off = r * SLOTS_PER_PERM;
                    let rl = &mut wlc[off..off + SLOTS_PER_PERM];
                    let rh = &mut whc[off..off + SLOTS_PER_PERM];
                    build_row(t0 + r, rl);
                    build_row(half_perms + t0 + r, rh);
                    let fl = &flc[off..off + SLOTS_PER_PERM];
                    let fh = &fhc[off..off + SLOTS_PER_PERM];
                    for c in 0..16 {
                        let i = c * 4;
                        let e0 = E256x4::from_slice(&rl[i..]);
                        let e1 = E256x4::from_slice(&rh[i..]);
                        let e2 = e0.add(e0.add(e1).times_x());
                        let f0 = [fl[i], fl[i + 1], fl[i + 2], fl[i + 3]];
                        let f2 = [
                            fl[i] + (fl[i] + fh[i]) * K::X,
                            fl[i + 1] + (fl[i + 1] + fh[i + 1]) * K::X,
                            fl[i + 2] + (fl[i + 2] + fh[i + 2]) * K::X,
                            fl[i + 3] + (fl[i + 3] + fh[i + 3]) * K::X,
                        ];
                        a0 = a0.add(e0.mul_k4(f0));
                        a2 = a2.add(e2.mul_k4(f2));
                    }
                }
                (a0.hsum(), a2.hsum())
            })
            .reduce(|| (E256::ZERO, E256::ZERO), |x, y| (x.0 + y.0, x.1 + y.1));

        // Apply sparse public-input corrections (`<= 4,200` rows!) to BOTH `w` and `(s0, s2)`!
        let mut add_delta = |idx: usize, delta: E256| {
            w[idx] += delta;
            if idx < half {
                let fl = witness_k[idx];
                let fh = witness_k[idx + half];
                let f2 = fl + (fl + fh) * K::X;
                s0 += delta * fl;
                s2 += (delta + delta.times_x()) * f2;
            } else {
                let i = idx - half;
                let fl = witness_k[i];
                let fh = witness_k[idx];
                let f2 = fl + (fl + fh) * K::X;
                s2 += delta.times_x() * f2;
            }
        };

        let gp = &sh.gp;
        for s in 0..self.sigs_per_batch {
            let base_t = s * VERIFY_PERMS_PER_SIG;
            let t_end = base_t + (VERIFY_PERMS_PER_SIG - 1);
            let e_end = wp * sh.eq_pub_p.at(t_end);
            add_delta(t_end * SLOTS_PER_PERM + SLOT_OUT0, e_end * gp[0]);
            add_delta(t_end * SLOTS_PER_PERM + SLOT_OUT1, e_end * gp[1]);

            let t_m0 = base_t;
            let e_m0 = wp * sh.eq_pub_p.at(t_m0);
            add_delta(t_m0 * SLOTS_PER_PERM + 0, e_m0 * gp[2]);
            add_delta(t_m0 * SLOTS_PER_PERM + 1, e_m0 * gp[3]);
            add_delta(t_m0 * SLOTS_PER_PERM + 6, e_m0 * gp[4]);
            add_delta(t_m0 * SLOTS_PER_PERM + 7, e_m0 * gp[5]);
            add_delta(t_m0 * SLOTS_PER_PERM + 8, e_m0 * gp[6]);
            add_delta(t_m0 * SLOTS_PER_PERM + 9, e_m0 * gp[7]);

            let t_m1 = base_t + 93;
            let e_m1 = wp * sh.eq_pub_p.at(t_m1);
            add_delta(t_m1 * SLOTS_PER_PERM + 0, e_m1 * gp[8]);
            add_delta(t_m1 * SLOTS_PER_PERM + 1, e_m1 * gp[9]);
            add_delta(t_m1 * SLOTS_PER_PERM + 6, e_m1 * gp[10]);
            add_delta(t_m1 * SLOTS_PER_PERM + SLOT_PREV0, e_m1 * gp[10]);
            add_delta(t_m1 * SLOTS_PER_PERM + 7, e_m1 * gp[11]);
            add_delta(t_m1 * SLOTS_PER_PERM + SLOT_PREV1, e_m1 * gp[11]);

            for off in (77..77 + LAYER_HEIGHT).chain(170..170 + LAYER_HEIGHT) {
                let tm = base_t + off;
                let em = wp * sh.eq_pub_p.at(tm) * gp[11];
                add_delta(tm * SLOTS_PER_PERM + SLOT_SEL45, em);
                add_delta(tm * SLOTS_PER_PERM + SLOT_SEL67, em);
            }
        }

        (s0, s2)
    }

    /// Evaluate `[W_0(r_acc), ..., W_{M-1}(r_acc)]` for ALL `M` batches in ONE shared pass (`8×` faster verifier!).
    pub fn eval_all_at(&self, r_acc: &[E256]) -> Vec<E256> {
        let ml = self.m_log;
        let b = self.b;
        debug_assert_eq!(r_acc.len(), b + SLOTS_LOG);
        let r_perm = &r_acc[..b];
        let r_slot = &r_acc[b..];
        let eq_slot = eq_table_e256(r_slot);

        let eq_mid_b = eq_table_e256(&self.p_mid[..ml]);
        let eq_out_b = eq_table_e256(&self.p_out[..ml]);
        let eq_end_b = eq_table_e256(&self.p_end[..ml]);
        let eq_sh_b = eq_table_e256(&self.r_shift[..ml]);
        let eq_pub_b = eq_table_e256(&self.r_pub[..ml]);
        let eq_wire_b = eq_table_e256(&self.r_wire_prime[..ml]);

        // 1. Shared Ring-Switching evaluation across all `M` batches (`eq_m, eq_o, eq_e` computed ONCE!)
        let mut p_mid_u = self.p_mid[ml..].to_vec();
        let mut p_out_u = self.p_out[ml..].to_vec();
        let mut p_end_u = self.p_end[ml..].to_vec();
        let eta2 = self.eta.square();
        let mut cm_pow = eq_mid_b;
        let mut co_pow: Vec<E256> = eq_out_b.iter().map(|&v| self.eta * v).collect();
        let mut ce_pow: Vec<E256> = eq_end_b.iter().map(|&v| eta2 * v).collect();
        let mut out = vec![E256::ZERO; self.m_batches];

        for k in 0..64 {
            let eq_m = eq_eval_e256(&p_mid_u, r_acc);
            let eq_o = eq_eval_e256(&p_out_u, r_acc);
            let eq_e = eq_eval_e256(&p_end_u, r_acc);
            let ck = self.rs_map.c[k];
            for m in 0..self.m_batches {
                out[m] += ck * (cm_pow[m] * eq_m + co_pow[m] * eq_o + ce_pow[m] * eq_e);
                cm_pow[m] = cm_pow[m].square();
                co_pow[m] = co_pow[m].square();
                ce_pow[m] = ce_pow[m].square();
            }
            for v in &mut p_mid_u {
                *v = v.square();
            }
            for v in &mut p_out_u {
                *v = v.square();
            }
            for v in &mut p_end_u {
                *v = v.square();
            }
        }

        // 2. Shared 1-shift base
        let eq_sh_r = eq_eval_e256(&self.r_shift[ml..], r_perm);
        let sh_eq_r = shift_eq_eval(&self.r_shift[ml..], r_perm);
        let base_shift = self.w_shift
            * (eq_sh_r * (eq_slot[SLOT_PREV0] + self.gamma_shift * eq_slot[SLOT_PREV1])
                + sh_eq_r * (eq_slot[SLOT_OUT0] + self.gamma_shift * eq_slot[SLOT_OUT1]));

        // 3. Shared wiring base
        let eq_wp_r = eq_eval_e256(&self.r_wire_prime[ml..], r_perm);
        let g_we = powers_e256(self.gamma_wire_evals, 8);
        let slot_wire_sum = (0..8).fold(E256::ZERO, |a, k| a + g_we[k] * eq_slot[WIRE_SLOTS[k]]);
        let base_wire = self.w_wire * eq_wp_r * slot_wire_sum;

        // 4. Shared sparse public-input base (`O(sigs_per_batch)`, ONCE for all 8 batches!)
        let eq_pub = SplitEq::new(&self.r_pub[ml..]);
        let eq_r = SplitEq::new(r_perm);
        let gp = powers_e256(self.gamma_pub, 12);
        let slot_end = gp[0] * eq_slot[SLOT_OUT0] + gp[1] * eq_slot[SLOT_OUT1];
        let slot_m0 = gp[2] * eq_slot[0]
            + gp[3] * eq_slot[1]
            + gp[4] * eq_slot[6]
            + gp[5] * eq_slot[7]
            + gp[6] * eq_slot[8]
            + gp[7] * eq_slot[9];
        let slot_m1 = gp[8] * eq_slot[0]
            + gp[9] * eq_slot[1]
            + gp[10] * (eq_slot[6] + eq_slot[SLOT_PREV0])
            + gp[11] * (eq_slot[7] + eq_slot[SLOT_PREV1]);
        let slot_merkle = gp[11] * (eq_slot[SLOT_SEL45] + eq_slot[SLOT_SEL67]);

        let mut sum_end = E256::ZERO;
        let mut sum_m0 = E256::ZERO;
        let mut sum_m1 = E256::ZERO;
        let mut sum_merkle = E256::ZERO;
        for s in 0..self.sigs_per_batch {
            let base_t = s * VERIFY_PERMS_PER_SIG;
            let t_end = base_t + (VERIFY_PERMS_PER_SIG - 1);
            sum_end += eq_pub.at(t_end) * eq_r.at(t_end);
            sum_m0 += eq_pub.at(base_t) * eq_r.at(base_t);
            let t_m1 = base_t + 93;
            sum_m1 += eq_pub.at(t_m1) * eq_r.at(t_m1);
            for off in (77..77 + LAYER_HEIGHT).chain(170..170 + LAYER_HEIGHT) {
                let tm = base_t + off;
                sum_merkle += eq_pub.at(tm) * eq_r.at(tm);
            }
        }
        let base_pub = self.w_pub
            * (sum_end * slot_end + sum_m0 * slot_m0 + sum_m1 * slot_m1 + sum_merkle * slot_merkle);

        for m in 0..self.m_batches {
            out[m] += eq_sh_b[m] * base_shift + eq_wire_b[m] * base_wire + eq_pub_b[m] * base_pub;
        }
        out
    }

    /// Streaming 2-Round Quad Fusion combine sumcheck for Single-Commit Direct mode (`m_batches == 1`):
    /// Reduces `sum_{u in {0,1}^{b+6}} W(u) * Q(u) == self.target` to ONE point claim `(r_claim, v_claim)`
    /// WITHOUT ever allocating a `2^{b+6}` (`4.00 GiB` at `b = 21`) `E256` weight table!
    ///
    /// - Pass 0 (L1 streaming): builds 4 quadrant rows in L1 cache & accumulates the 9 biquadratic sums
    ///   `P(a, b)` for `(a, b) in {0, 1, X}^2` using `E256x4::mul_k4` -> derives BOTH `chal0` & `chal1`!
    /// - Pass 1 (folded materialization): allocates ONLY `2^{b+4}` (`1.00 GiB` at `b = 21`) for `w_cur`
    ///   & `q_cur`, folding 4 rows by `eq(chal0, chal1)` directly into `quarter`-length tables, then
    ///   finishes Rounds `2..mu` in-place!
    pub fn prove_single_combine_sc(
        &self,
        witness_k: &[K],
        tr: &mut Transcript,
    ) -> (Vec<Deg2Msg>, Vec<E256>, E256) {
        assert_eq!(self.m_batches, 1);
        assert_eq!(self.m_log, 0);
        let mu = self.b + SLOTS_LOG;
        let n_perms = 1usize << self.b;
        let total_len = n_perms * SLOTS_PER_PERM;
        assert_eq!(witness_k.len(), total_len);
        assert!(self.b >= 3);

        let t_all = std::time::Instant::now();
        let sh = self.build_shared_tables();
        let cm = sh.eq_mid_b[0];
        let co = self.eta * sh.eq_out_b[0];
        let ce = self.eta.square() * sh.eq_end_b[0];
        let w_shift = self.w_shift * sh.eq_sh_b[0];
        let w_shift_g = w_shift * self.gamma_shift;
        let w_wire = self.w_wire * sh.eq_wire_b[0];
        let wp = self.w_pub * sh.eq_pub_b[0];

        let mid_s4: [E256x4; 16] =
            core::array::from_fn(|c| E256x4::from_slice(&sh.eq_mid_s[c * 4..]));
        let out_s4: [E256x4; 16] =
            core::array::from_fn(|c| E256x4::from_slice(&sh.eq_out_s[c * 4..]));
        let end_s4: [E256x4; 16] =
            core::array::from_fn(|c| E256x4::from_slice(&sh.eq_end_s[c * 4..]));
        let mid_nz: [bool; 16] =
            core::array::from_fn(|c| (0..4).any(|k| sh.eq_mid_s[c * 4 + k] != E256::ZERO));
        let out_nz: [bool; 16] =
            core::array::from_fn(|c| (0..4).any(|k| sh.eq_out_s[c * 4 + k] != E256::ZERO));

        let eq_out_p: &[E256] = if sh.eq_out_p.is_empty() {
            &sh.eq_mid_p
        } else {
            &sh.eq_out_p
        };
        let build_row = |t: usize, row: &mut [E256; SLOTS_PER_PERM]| {
            let mp4 = E256x4::splat(cm * sh.eq_mid_p[t]);
            let op4 = E256x4::splat(co * eq_out_p[t]);
            let ep4 = E256x4::splat(ce * sh.eq_end_p[t]);
            for c in 0..16 {
                let mut v = ep4.mul(end_s4[c]);
                if mid_nz[c] {
                    v = v.mul_acc(mp4, mid_s4[c]);
                }
                if out_nz[c] {
                    v = v.mul_acc(op4, out_s4[c]);
                }
                v.write_slice(&mut row[c * 4..]);
            }
            sh.rs_lut.apply_row64_in_place(row);
            let es = sh.eq_sh_p[t];
            row[SLOT_PREV0] += w_shift * es;
            row[SLOT_PREV1] += w_shift_g * es;
            if t + 1 < n_perms {
                let es_next = sh.eq_sh_p[t + 1];
                row[SLOT_OUT0] += w_shift * es_next;
                row[SLOT_OUT1] += w_shift_g * es_next;
            }
            let ew = sh.eq_wp_p[t] * w_wire;
            for k in 0..8 {
                row[WIRE_SLOTS[k]] += ew * sh.g_we[k];
            }
        };

        let q_perms = n_perms >> 2;
        let quarter = total_len >> 2;
        let f_q0 = &witness_k[0..quarter];
        let f_q1 = &witness_k[quarter..2 * quarter];
        let f_q2 = &witness_k[2 * quarter..3 * quarter];
        let f_q3 = &witness_k[3 * quarter..4 * quarter];

        // Pass 0: Streaming L1 2-round biquadratic sums `p[a][b]` for `a, b in {0, 1, X}` (`0 B` allocated!)
        let t_p0 = std::time::Instant::now();
        let chunk_rows = 64usize.min(q_perms);
        let n_chunks = q_perms / chunk_rows;
        let mut p_quad = (0..n_chunks)
            .into_par_iter()
            .fold(
                || [[E256x4::ZERO; 3]; 3],
                |mut acc, cid| {
                    let t0 = cid * chunk_rows;
                    let mut r0 = [E256::ZERO; SLOTS_PER_PERM];
                    let mut r1 = [E256::ZERO; SLOTS_PER_PERM];
                    let mut r2 = [E256::ZERO; SLOTS_PER_PERM];
                    let mut r3 = [E256::ZERO; SLOTS_PER_PERM];
                    for r in 0..chunk_rows {
                        let tr_idx = t0 + r;
                        build_row(tr_idx, &mut r0);
                        build_row(q_perms + tr_idx, &mut r1);
                        build_row(2 * q_perms + tr_idx, &mut r2);
                        build_row(3 * q_perms + tr_idx, &mut r3);
                        let off = tr_idx * SLOTS_PER_PERM;
                        let fk0 = &f_q0[off..off + SLOTS_PER_PERM];
                        let fk1 = &f_q1[off..off + SLOTS_PER_PERM];
                        let fk2 = &f_q2[off..off + SLOTS_PER_PERM];
                        let fk3 = &f_q3[off..off + SLOTS_PER_PERM];
                        for c in 0..16 {
                            let i = c * 4;
                            let w00 = E256x4::from_slice(&r0[i..]);
                            let w01 = E256x4::from_slice(&r1[i..]);
                            let w10 = E256x4::from_slice(&r2[i..]);
                            let w11 = E256x4::from_slice(&r3[i..]);
                            let w0x = w00.add(w00.add(w01).times_x());
                            let w1x = w10.add(w10.add(w11).times_x());
                            let wx0 = w00.add(w00.add(w10).times_x());
                            let wx1 = w01.add(w01.add(w11).times_x());
                            let wxx = w0x.add(w0x.add(w1x).times_x());

                            let f00: [K; 4] = [fk0[i], fk0[i + 1], fk0[i + 2], fk0[i + 3]];
                            let f01: [K; 4] = [fk1[i], fk1[i + 1], fk1[i + 2], fk1[i + 3]];
                            let f10: [K; 4] = [fk2[i], fk2[i + 1], fk2[i + 2], fk2[i + 3]];
                            let f11: [K; 4] = [fk3[i], fk3[i + 1], fk3[i + 2], fk3[i + 3]];
                            let f0x: [K; 4] = core::array::from_fn(|u| f00[u] + (f00[u] + f01[u]) * K::X);
                            let f1x: [K; 4] = core::array::from_fn(|u| f10[u] + (f10[u] + f11[u]) * K::X);
                            let fx0: [K; 4] = core::array::from_fn(|u| f00[u] + (f00[u] + f10[u]) * K::X);
                            let fx1: [K; 4] = core::array::from_fn(|u| f01[u] + (f01[u] + f11[u]) * K::X);
                            let fxx: [K; 4] = core::array::from_fn(|u| f0x[u] + (f0x[u] + f1x[u]) * K::X);

                            acc[0][0] = acc[0][0].add(w00.mul_k4(f00));
                            acc[0][1] = acc[0][1].add(w01.mul_k4(f01));
                            acc[0][2] = acc[0][2].add(w0x.mul_k4(f0x));
                            acc[1][0] = acc[1][0].add(w10.mul_k4(f10));
                            acc[1][2] = acc[1][2].add(w1x.mul_k4(f1x));
                            acc[2][0] = acc[2][0].add(wx0.mul_k4(fx0));
                            acc[2][1] = acc[2][1].add(wx1.mul_k4(fx1));
                            acc[2][2] = acc[2][2].add(wxx.mul_k4(fxx));
                        }
                    }
                    acc
                },
            )
            .map(|a| {
                let mut out = [[E256::ZERO; 3]; 3];
                for x in 0..3 {
                    for y in 0..3 {
                        out[x][y] = a[x][y].hsum();
                    }
                }
                out
            })
            .reduce(
                || [[E256::ZERO; 3]; 3],
                |mut a, b| {
                    for x in 0..3 {
                        for y in 0..3 {
                            a[x][y] += b[x][y];
                        }
                    }
                    a
                },
            );

        // Apply sparse public-input deltas directly onto `p_quad` (`< 1 ms`)!
        let mut add_delta_quad = |idx: usize, delta: E256| {
            let q = idx / quarter;
            let rem = idx - q * quarter;
            let x0 = q >> 1;
            let x1 = q & 1;
            let f0 = f_q0[rem];
            let f1 = f_q1[rem];
            let f2 = f_q2[rem];
            let f3 = f_q3[rem];
            let fv02 = f0 + (f0 + f1) * K::X;
            let fv12 = f2 + (f2 + f3) * K::X;
            let fv = [
                [f0, f1, fv02],
                [f2, f3, fv12],
                [
                    f0 + (f0 + f2) * K::X,
                    f1 + (f1 + f3) * K::X,
                    fv02 + (fv02 + fv12) * K::X,
                ],
            ];
            let dx = if x0 == 0 {
                [delta, E256::ZERO, delta + delta.times_x()]
            } else {
                [E256::ZERO, delta, delta.times_x()]
            };
            for a in 0..3 {
                let da = dx[a];
                if da != E256::ZERO {
                    if x1 == 0 {
                        p_quad[a][0] += da * fv[a][0];
                        p_quad[a][2] += (da + da.times_x()) * fv[a][2];
                    } else {
                        if a != 1 {
                            p_quad[a][1] += da * fv[a][1];
                        }
                        p_quad[a][2] += da.times_x() * fv[a][2];
                    }
                }
            }
        };

        let gp = &sh.gp;
        for s in 0..self.sigs_per_batch {
            let base_t = s * VERIFY_PERMS_PER_SIG;
            let t_end = base_t + (VERIFY_PERMS_PER_SIG - 1);
            let e_end = wp * sh.eq_pub_p.at(t_end);
            add_delta_quad(t_end * SLOTS_PER_PERM + SLOT_OUT0, e_end * gp[0]);
            add_delta_quad(t_end * SLOTS_PER_PERM + SLOT_OUT1, e_end * gp[1]);

            let t_m0 = base_t;
            let e_m0 = wp * sh.eq_pub_p.at(t_m0);
            add_delta_quad(t_m0 * SLOTS_PER_PERM + 0, e_m0 * gp[2]);
            add_delta_quad(t_m0 * SLOTS_PER_PERM + 1, e_m0 * gp[3]);
            add_delta_quad(t_m0 * SLOTS_PER_PERM + 6, e_m0 * gp[4]);
            add_delta_quad(t_m0 * SLOTS_PER_PERM + 7, e_m0 * gp[5]);
            add_delta_quad(t_m0 * SLOTS_PER_PERM + 8, e_m0 * gp[6]);
            add_delta_quad(t_m0 * SLOTS_PER_PERM + 9, e_m0 * gp[7]);

            let t_m1 = base_t + 93;
            let e_m1 = wp * sh.eq_pub_p.at(t_m1);
            add_delta_quad(t_m1 * SLOTS_PER_PERM + 0, e_m1 * gp[8]);
            add_delta_quad(t_m1 * SLOTS_PER_PERM + 1, e_m1 * gp[9]);
            add_delta_quad(t_m1 * SLOTS_PER_PERM + 6, e_m1 * gp[10]);
            add_delta_quad(t_m1 * SLOTS_PER_PERM + SLOT_PREV0, e_m1 * gp[10]);
            add_delta_quad(t_m1 * SLOTS_PER_PERM + 7, e_m1 * gp[11]);
            add_delta_quad(t_m1 * SLOTS_PER_PERM + SLOT_PREV1, e_m1 * gp[11]);

            for off in (77..77 + LAYER_HEIGHT).chain(170..170 + LAYER_HEIGHT) {
                let tm = base_t + off;
                let em = wp * sh.eq_pub_p.at(tm) * gp[11];
                add_delta_quad(tm * SLOTS_PER_PERM + SLOT_SEL45, em);
                add_delta_quad(tm * SLOTS_PER_PERM + SLOT_SEL67, em);
            }
        }
        let dt_p0 = t_p0.elapsed();

        let mut combine_sc = Vec::with_capacity(mu);
        let mut r_claim = Vec::with_capacity(mu);
        let mut running_claim = self.target;

        // Round 0 (`x0`)
        let msg0 = Deg2Msg {
            g0: p_quad[0][0] + p_quad[0][1],
            gx: p_quad[2][0] + p_quad[2][1],
        };
        tr.absorb_e256(msg0.g0);
        tr.absorb_e256(msg0.gx);
        combine_sc.push(msg0);
        let chal0 = tr.challenge_e256();
        running_claim = msg0.eval(running_claim, chal0);
        r_claim.push(chal0);

        // Round 1 (`x1`, derived directly from `p_quad` at `x0 = chal0` with ZERO DRAM pass!)
        let g0_r1 = Deg2Msg {
            g0: p_quad[0][0],
            gx: p_quad[2][0],
        }
        .eval(p_quad[0][0] + p_quad[1][0], chal0);
        let gx_r1 = Deg2Msg {
            g0: p_quad[0][2],
            gx: p_quad[2][2],
        }
        .eval(p_quad[0][2] + p_quad[1][2], chal0);
        let msg1 = Deg2Msg {
            g0: g0_r1,
            gx: gx_r1,
        };
        tr.absorb_e256(msg1.g0);
        tr.absorb_e256(msg1.gx);
        combine_sc.push(msg1);
        let chal1 = tr.challenge_e256();
        running_claim = msg1.eval(running_claim, chal1);
        r_claim.push(chal1);

        // Pass 1: Materialize `w_cur` (`quarter`, `1.00 GiB` at `mu = 27`!) and `q_cur` (`quarter`)
        // folded by `eq01 = [(1+c0)(1+c1), (1+c0)c1, c0(1+c1), c0*c1]`!
        let t_p1 = std::time::Instant::now();
        let c0_0 = E256::ONE + chal0;
        let c1_0 = E256::ONE + chal1;
        let eq01 = [c0_0 * c1_0, c0_0 * chal1, chal0 * c1_0, chal0 * chal1];
        let e0_4 = E256x4::splat(eq01[0]);
        let e1_4 = E256x4::splat(eq01[1]);
        let e2_4 = E256x4::splat(eq01[2]);
        let e3_4 = E256x4::splat(eq01[3]);

        let mut w_cur: Vec<E256> = unsafe { crate::keccak_gkr_hc2::alloc_thp_uninit(quarter) };
        let mut q_cur: Vec<E256> = unsafe { crate::keccak_gkr_hc2::alloc_thp_uninit(quarter) };
        w_cur
            .par_chunks_mut(chunk_rows * SLOTS_PER_PERM)
            .zip(q_cur.par_chunks_mut(chunk_rows * SLOTS_PER_PERM))
            .enumerate()
            .for_each(|(cid, (wc, qc))| {
                let t0 = cid * chunk_rows;
                let mut r0 = [E256::ZERO; SLOTS_PER_PERM];
                let mut r1 = [E256::ZERO; SLOTS_PER_PERM];
                let mut r2 = [E256::ZERO; SLOTS_PER_PERM];
                let mut r3 = [E256::ZERO; SLOTS_PER_PERM];
                for r in 0..chunk_rows {
                    let tr_idx = t0 + r;
                    build_row(tr_idx, &mut r0);
                    build_row(q_perms + tr_idx, &mut r1);
                    build_row(2 * q_perms + tr_idx, &mut r2);
                    build_row(3 * q_perms + tr_idx, &mut r3);
                    let off = tr_idx * SLOTS_PER_PERM;
                    let fk0 = &f_q0[off..off + SLOTS_PER_PERM];
                    let fk1 = &f_q1[off..off + SLOTS_PER_PERM];
                    let fk2 = &f_q2[off..off + SLOTS_PER_PERM];
                    let fk3 = &f_q3[off..off + SLOTS_PER_PERM];
                    let dst_off = r * SLOTS_PER_PERM;
                    let w_dst = &mut wc[dst_off..dst_off + SLOTS_PER_PERM];
                    let q_dst = &mut qc[dst_off..dst_off + SLOTS_PER_PERM];
                    for c in 0..16 {
                        let i = c * 4;
                        let wf = e0_4
                            .mul(E256x4::from_slice(&r0[i..]))
                            .mul_acc(e1_4, E256x4::from_slice(&r1[i..]))
                            .mul_acc(e2_4, E256x4::from_slice(&r2[i..]))
                            .mul_acc(e3_4, E256x4::from_slice(&r3[i..]));
                        wf.write_slice(&mut w_dst[i..]);

                        let qf = e0_4
                            .mul_k4([fk0[i], fk0[i + 1], fk0[i + 2], fk0[i + 3]])
                            .add(e1_4.mul_k4([fk1[i], fk1[i + 1], fk1[i + 2], fk1[i + 3]]))
                            .add(e2_4.mul_k4([fk2[i], fk2[i + 1], fk2[i + 2], fk2[i + 3]]))
                            .add(e3_4.mul_k4([fk3[i], fk3[i + 1], fk3[i + 2], fk3[i + 3]]));
                        qf.write_slice(&mut q_dst[i..]);
                    }
                }
            });

        // Apply sparse public-input deltas onto folded `w_cur` (`< 0.5 ms`)!
        let mut add_delta_folded = |idx: usize, delta: E256| {
            let q = idx / quarter;
            let rem = idx - q * quarter;
            w_cur[rem] += eq01[q] * delta;
        };
        for s in 0..self.sigs_per_batch {
            let base_t = s * VERIFY_PERMS_PER_SIG;
            let t_end = base_t + (VERIFY_PERMS_PER_SIG - 1);
            let e_end = wp * sh.eq_pub_p.at(t_end);
            add_delta_folded(t_end * SLOTS_PER_PERM + SLOT_OUT0, e_end * gp[0]);
            add_delta_folded(t_end * SLOTS_PER_PERM + SLOT_OUT1, e_end * gp[1]);

            let t_m0 = base_t;
            let e_m0 = wp * sh.eq_pub_p.at(t_m0);
            add_delta_folded(t_m0 * SLOTS_PER_PERM + 0, e_m0 * gp[2]);
            add_delta_folded(t_m0 * SLOTS_PER_PERM + 1, e_m0 * gp[3]);
            add_delta_folded(t_m0 * SLOTS_PER_PERM + 6, e_m0 * gp[4]);
            add_delta_folded(t_m0 * SLOTS_PER_PERM + 7, e_m0 * gp[5]);
            add_delta_folded(t_m0 * SLOTS_PER_PERM + 8, e_m0 * gp[6]);
            add_delta_folded(t_m0 * SLOTS_PER_PERM + 9, e_m0 * gp[7]);

            let t_m1 = base_t + 93;
            let e_m1 = wp * sh.eq_pub_p.at(t_m1);
            add_delta_folded(t_m1 * SLOTS_PER_PERM + 0, e_m1 * gp[8]);
            add_delta_folded(t_m1 * SLOTS_PER_PERM + 1, e_m1 * gp[9]);
            add_delta_folded(t_m1 * SLOTS_PER_PERM + 6, e_m1 * gp[10]);
            add_delta_folded(t_m1 * SLOTS_PER_PERM + SLOT_PREV0, e_m1 * gp[10]);
            add_delta_folded(t_m1 * SLOTS_PER_PERM + 7, e_m1 * gp[11]);
            add_delta_folded(t_m1 * SLOTS_PER_PERM + SLOT_PREV1, e_m1 * gp[11]);

            for off in (77..77 + LAYER_HEIGHT).chain(170..170 + LAYER_HEIGHT) {
                let tm = base_t + off;
                let em = wp * sh.eq_pub_p.at(tm) * gp[11];
                add_delta_folded(tm * SLOTS_PER_PERM + SLOT_SEL45, em);
                add_delta_folded(tm * SLOTS_PER_PERM + SLOT_SEL67, em);
            }
        }
        let dt_p1 = t_p1.elapsed();

        // Rounds `2..mu`: fused AVX-512 `E256x4` in-place fold + next-round `(g0, gx)` (halves DRAM passes!)
        let t_rem = std::time::Instant::now();
        let mut half = quarter >> 1;
        // Pre-evaluate Round 2 `(g0, gx)` once, then fuse every fold with the NEXT round's `(g0, gx)`!
        let mut next_g0_gx: Option<(E256, E256)> = None;
        for round_idx in 2..mu {
            let (g0, gx) = if let Some(pair) = next_g0_gx.take() {
                pair
            } else if half >= 2048 {
                let (wl, wh) = w_cur[..2 * half].split_at(half);
                let (ql, qh) = q_cur[..2 * half].split_at(half);
                wl.par_chunks(4096)
                    .zip(wh.par_chunks(4096))
                    .zip(ql.par_chunks(4096).zip(qh.par_chunks(4096)))
                    .map(|((wlc, whc), (qlc, qhc))| {
                        let mut a0 = E256x4::ZERO;
                        let mut ax = E256x4::ZERO;
                        let mut i = 0;
                        while i + 4 <= wlc.len() {
                            let w0 = E256x4::from_slice(&wlc[i..]);
                            let w1 = E256x4::from_slice(&whc[i..]);
                            let q0 = E256x4::from_slice(&qlc[i..]);
                            let q1 = E256x4::from_slice(&qhc[i..]);
                            let wx = w0.add(w0.add(w1).times_x());
                            let qx = q0.add(q0.add(q1).times_x());
                            a0 = a0.mul_acc(w0, q0);
                            ax = ax.mul_acc(wx, qx);
                            i += 4;
                        }
                        (a0.hsum(), ax.hsum())
                    })
                    .reduce(|| (E256::ZERO, E256::ZERO), |a, b| (a.0 + b.0, a.1 + b.1))
            } else {
                let (mut a0, mut ax) = (E256::ZERO, E256::ZERO);
                for i in 0..half {
                    let (w0, w1) = (w_cur[i], w_cur[i + half]);
                    let (q0, q1) = (q_cur[i], q_cur[i + half]);
                    a0 += w0 * q0;
                    ax += (w0 + (w0 + w1).times_x()) * (q0 + (q0 + q1).times_x());
                }
                (a0, ax)
            };
            let msg = Deg2Msg { g0, gx };
            tr.absorb_e256(msg.g0);
            tr.absorb_e256(msg.gx);
            combine_sc.push(msg);
            let chal = tr.challenge_e256();
            running_claim = msg.eval(running_claim, chal);
            r_claim.push(chal);

            let c4 = E256x4::splat(chal);
            if half >= 8192 && round_idx + 1 < mu {
                // Fused fold + next-round `(g0, gx)` in ONE pass over `w_cur[..2*half]` & `q_cur[..2*half]`!
                let half2 = half >> 1;
                let (w_lo, w_hi) = w_cur[..2 * half].split_at_mut(half);
                let (w_ll, w_lh) = w_lo.split_at_mut(half2);
                let (w_hl, w_hh) = w_hi.split_at(half2);
                let (q_lo, q_hi) = q_cur[..2 * half].split_at_mut(half);
                let (q_ll, q_lh) = q_lo.split_at_mut(half2);
                let (q_hl, q_hh) = q_hi.split_at(half2);

                let pair = w_ll
                    .par_chunks_mut(4096)
                    .zip(w_lh.par_chunks_mut(4096))
                    .zip(w_hl.par_chunks(4096).zip(w_hh.par_chunks(4096)))
                    .zip(
                        q_ll.par_chunks_mut(4096)
                            .zip(q_lh.par_chunks_mut(4096))
                            .zip(q_hl.par_chunks(4096).zip(q_hh.par_chunks(4096))),
                    )
                    .map(|(((w0c, w1c), (w2c, w3c)), ((q0c, q1c), (q2c, q3c)))| {
                        let mut a0 = E256x4::ZERO;
                        let mut ax = E256x4::ZERO;
                        let mut i = 0;
                        while i + 4 <= w0c.len() {
                            let w0 = E256x4::from_slice(&w0c[i..]);
                            let w2 = E256x4::from_slice(&w2c[i..]);
                            let nw0 = w0.mul_acc(w0.add(w2), c4);
                            nw0.write_slice(&mut w0c[i..]);

                            let w1 = E256x4::from_slice(&w1c[i..]);
                            let w3 = E256x4::from_slice(&w3c[i..]);
                            let nw1 = w1.mul_acc(w1.add(w3), c4);
                            nw1.write_slice(&mut w1c[i..]);

                            let q0 = E256x4::from_slice(&q0c[i..]);
                            let q2 = E256x4::from_slice(&q2c[i..]);
                            let nq0 = q0.mul_acc(q0.add(q2), c4);
                            nq0.write_slice(&mut q0c[i..]);

                            let q1 = E256x4::from_slice(&q1c[i..]);
                            let q3 = E256x4::from_slice(&q3c[i..]);
                            let nq1 = q1.mul_acc(q1.add(q3), c4);
                            nq1.write_slice(&mut q1c[i..]);

                            let nwx = nw0.add(nw0.add(nw1).times_x());
                            let nqx = nq0.add(nq0.add(nq1).times_x());
                            a0 = a0.mul_acc(nw0, nq0);
                            ax = ax.mul_acc(nwx, nqx);
                            i += 4;
                        }
                        (a0.hsum(), ax.hsum())
                    })
                    .reduce(|| (E256::ZERO, E256::ZERO), |a, b| (a.0 + b.0, a.1 + b.1));
                next_g0_gx = Some(pair);
            } else if half >= 4096 {
                let (wl, wh) = w_cur[..2 * half].split_at_mut(half);
                let (ql, qh) = q_cur[..2 * half].split_at_mut(half);
                wl.par_chunks_mut(4096)
                    .zip(wh.par_chunks(4096))
                    .zip(ql.par_chunks_mut(4096).zip(qh.par_chunks(4096)))
                    .for_each(|((wlc, whc), (qlc, qhc))| {
                        let mut i = 0;
                        while i + 4 <= wlc.len() {
                            let w0 = E256x4::from_slice(&wlc[i..]);
                            let w1 = E256x4::from_slice(&whc[i..]);
                            w0.mul_acc(w0.add(w1), c4).write_slice(&mut wlc[i..]);
                            let q0 = E256x4::from_slice(&qlc[i..]);
                            let q1 = E256x4::from_slice(&qhc[i..]);
                            q0.mul_acc(q0.add(q1), c4).write_slice(&mut qlc[i..]);
                            i += 4;
                        }
                    });
            } else {
                for i in 0..half {
                    w_cur[i] = w_cur[i] + (w_cur[i] + w_cur[i + half]) * chal;
                    q_cur[i] = q_cur[i] + (q_cur[i] + q_cur[i + half]) * chal;
                }
            }
            half >>= 1;
        }

        let v_claim = q_cur[0];
        debug_assert_eq!(
            w_cur[0] * v_claim,
            running_claim,
            "direct single combine_sc terminal mismatch!"
        );
        if std::env::var_os("KWARP_PROF").is_some() && mu >= 22 {
            eprintln!(
                "    [PROF COMBINE-SC] p0_quad={:.1}ms p1_mat={:.1}ms rem={:.1}ms total={:.1}ms",
                dt_p0.as_secs_f64() * 1e3,
                dt_p1.as_secs_f64() * 1e3,
                t_rem.elapsed().as_secs_f64() * 1e3,
                t_all.elapsed().as_secs_f64() * 1e3,
            );
        }
        (combine_sc, r_claim, v_claim)
    }
}

/// Prove ALL `M = 2^{m_log}` batches (`M = 8`) in ONE single `(b + m_log)`-height Depth-12 Standard
/// 24-Round Keccak-f[1600] GKR + ONE `(b + m_log)`-round Direct XMSS Wiring Zerocheck!
/// Compresses `8 × 57 KiB = 456 KiB` -> **`~60 KiB`** (`-396 KiB` saved!) with full `E256` soundness!
pub fn prove_batched_circuits(
    witnesses_k: &[&[K]],
    b: usize,
    pks: &[Vec<DirectXmssPublicKey>],
    msgs: &[Vec<[u64; 4]>],
    tr: &mut Transcript,
) -> (BatchCircuitProof, BatchedWeightSpec) {
    let (proof, spec, _arena) = prove_batched_circuits_with_arena(witnesses_k, b, pks, msgs, tr);
    (proof, spec)
}

/// Same as `prove_batched_circuits`, also returning the already-faulted GKR `BlockWitness` arena
/// (`Option<Vec<E256>>`) so `WARP-8` can reuse it directly for `w_tables` (ZERO `4.00 GiB` page faults!).
pub fn prove_batched_circuits_with_arena(
    witnesses_k: &[&[K]],
    b: usize,
    pks: &[Vec<DirectXmssPublicKey>],
    msgs: &[Vec<[u64; 4]>],
    tr: &mut Transcript,
) -> (BatchCircuitProof, BatchedWeightSpec, Option<Vec<E256>>) {
    let m_batches = witnesses_k.len();
    assert!(m_batches.is_power_of_two() && m_batches >= 1);
    assert_eq!(pks.len(), m_batches);
    assert_eq!(msgs.len(), m_batches);
    let sigs_per_batch = pks[0].len();
    for m in 0..m_batches {
        assert_eq!(pks[m].len(), sigs_per_batch);
        assert_eq!(msgs[m].len(), sigs_per_batch);
    }
    let m_log = m_batches.trailing_zeros() as usize;
    let b_tot = b + m_log;
    let n_perms_tot = 1usize << b_tot;
    let view = WitnessView::multi(witnesses_k, b);

    // 1. Single `(b + m_log)`-height Depth-12 Standard 24-Round Keccak-f[1600] GKR!
    let t_gkr = std::time::Instant::now();
    let (gkr_proof, gkr_claims, gkr_arena) = prove_keccak_gkr_batched_with_arena(witnesses_k, b, tr);
    let dt_gkr = t_gkr.elapsed();

    // 2. Single `(b + m_log)`-round Direct `leanXMSS` Wiring Zerocheck over `t_tot in 0..2^{b_tot}`!
    //    Milestone 16: Exact char-2 `eq(r_k, x) * Q(x)` factorization (`poly_from_eq_factored_q0_q2`) +
    //    Zero-Mul Round 0/1 directly from `K` witness (`16 MiB` `eq_rem1`, `128 MiB` cols instead of `256 MiB`,
    //    0 `eq_w` folding, 33% fewer `eval_c` evaluations)!
    let t_wire = std::time::Instant::now();
    let r_wire: Vec<E256> = (0..b_tot).map(|_| tr.challenge_e256()).collect();
    let gamma_w = tr.challenge_e256();
    let gw = powers_e256(gamma_w, 6);

    let eval_c = |v: [E256; 8]| -> E256 {
        let [in4, in5, in6, in7, prev0, prev1, s45, s67] = v;
        gw[0] * s45 * (in4 + prev0)
            + gw[1] * s45 * (in5 + prev1)
            + gw[2] * s67 * (in6 + prev0)
            + gw[3] * s67 * (in7 + prev1)
            + gw[4] * s45 * (s45 + E256::ONE)
            + gw[5] * s67 * (s67 + E256::ONE)
    };
    let eval_c_quad = |dv: [E256; 8]| -> E256 {
        let [din4, din5, din6, din7, dprev0, dprev1, ds45, ds67] = dv;
        gw[0] * ds45 * (din4 + dprev0)
            + gw[1] * ds45 * (din5 + dprev1)
            + gw[2] * ds67 * (din6 + dprev0)
            + gw[3] * ds67 * (din7 + dprev1)
            + gw[4] * ds45.square()
            + gw[5] * ds67.square()
    };

    let gw4: [E256x4; 6] = core::array::from_fn(|k| E256x4::splat(gw[k]));
    let one4 = E256x4::splat(E256::ONE);
    let eval_c4 = |v: [E256x4; 8]| -> E256x4 {
        let [in4, in5, in6, in7, prev0, prev1, s45, s67] = v;
        let mut t45 = E256x4Acc::zero();
        t45.mul_acc(gw4[0], in4.add(prev0));
        t45.mul_acc(gw4[1], in5.add(prev1));
        t45.mul_acc(gw4[4], s45.add(one4));
        let mut t67 = E256x4Acc::zero();
        t67.mul_acc(gw4[2], in6.add(prev0));
        t67.mul_acc(gw4[3], in7.add(prev1));
        t67.mul_acc(gw4[5], s67.add(one4));
        let mut out = E256x4Acc::zero();
        out.mul_acc(s45, t45.finish());
        out.mul_acc(s67, t67.finish());
        out.finish()
    };
    let eval_c_quad4 = |dv: [E256x4; 8]| -> E256x4 {
        let [din4, din5, din6, din7, dprev0, dprev1, ds45, ds67] = dv;
        let mut t45 = E256x4Acc::zero();
        t45.mul_acc(gw4[0], din4.add(dprev0));
        t45.mul_acc(gw4[1], din5.add(dprev1));
        t45.mul_acc(gw4[4], ds45);
        let mut t67 = E256x4Acc::zero();
        t67.mul_acc(gw4[2], din6.add(dprev0));
        t67.mul_acc(gw4[3], din7.add(dprev1));
        t67.mul_acc(gw4[5], ds67);
        let mut out = E256x4Acc::zero();
        out.mul_acc(ds45, t45.finish());
        out.mul_acc(ds67, t67.finish());
        out.finish()
    };

    let mut wire_sc = Vec::with_capacity(b_tot);
    let mut r_wire_prime = Vec::with_capacity(b_tot);
    let mut running = E256::ZERO;
    let mut eq_scalar = E256::ONE;
    let mut half = n_perms_tot / 2;

    // Fast eq-factored Round 0 + Round 1 directly from base-field `K` witness (zero 537 MiB or 256 MiB
    // intermediate `cols`, only `16 MiB` `eq_rem1`, materializes `out_cols` at `n_perms_tot / 4` = `128 MiB`!).
    let mut cols: [Vec<E256>; 8] = if b_tot >= 14 && half >= 4096 && r_wire[0] != E256::ZERO && r_wire[1] != E256::ZERO {
        let q_len = n_perms_tot / 4;
        let eq_rem1 = eq_table_e256(&r_wire[2..]); // length `q_len` (`16 MiB` at `b_tot = 21`!)

        // Round 0: compute `(q0, q2)` using ONLY `eq_rem1` (split into `lo = 0..q_len` and `hi = q_len..2*q_len`).
        // On every valid row `C(v0) == 0`, so checking 6 `K` ORs skips `q0` E256 multiplies on 100% of rows!
        let (q0_lo, q0_hi, q2_lo, q2_hi) = eq_rem1
            .par_chunks(4096)
            .enumerate()
            .map(|(cid, er)| {
                let base = cid * 4096;
                let mut a0_lo = E256x4Acc::zero();
                let mut a0_hi = E256x4Acc::zero();
                let mut a2_lo = E256x4Acc::zero();
                let mut a2_hi = E256x4Acc::zero();
                let mut i = 0;
                while i + 4 <= er.len() {
                    let e_rem = E256x4::from_slice(&er[i..]);
                    for seg_half in 0..2 {
                        let idx0 = base + i + seg_half * q_len;
                        let idx1 = idx0 + half;
                        let mut k0_0 = [K::ZERO; 4];
                        let mut k0_1 = [K::ZERO; 4];
                        let mut k0_2 = [K::ZERO; 4];
                        let mut k0_3 = [K::ZERO; 4];
                        let mut k0_4 = [K::ZERO; 4];
                        let mut k0_5 = [K::ZERO; 4];
                        let mut q2_0 = [K::ZERO; 4];
                        let mut q2_1 = [K::ZERO; 4];
                        let mut q2_2 = [K::ZERO; 4];
                        let mut q2_3 = [K::ZERO; 4];
                        let mut q2_4 = [K::ZERO; 4];
                        let mut q2_5 = [K::ZERO; 4];
                        let mut nz0 = 0u64;
                        let mut nz2 = 0u64;
                        for r in 0..4 {
                            let r0 = view.row(idx0 + r);
                            let r1 = view.row(idx1 + r);
                            let s45 = r0[WIRE_SLOTS[6]];
                            let s67 = r0[WIRE_SLOTS[7]];
                            let s45_1 = r1[WIRE_SLOTS[6]];
                            let s67_1 = r1[WIRE_SLOTS[7]];
                            if (s45.0 | s67.0 | s45_1.0 | s67_1.0) == 0 {
                                continue;
                            }
                            let in4 = r0[WIRE_SLOTS[0]];
                            let in5 = r0[WIRE_SLOTS[1]];
                            let in6 = r0[WIRE_SLOTS[2]];
                            let in7 = r0[WIRE_SLOTS[3]];
                            let p0 = r0[WIRE_SLOTS[4]];
                            let p1 = r0[WIRE_SLOTS[5]];
                            let din4 = in4 + r1[WIRE_SLOTS[0]];
                            let din5 = in5 + r1[WIRE_SLOTS[1]];
                            let din6 = in6 + r1[WIRE_SLOTS[2]];
                            let din7 = in7 + r1[WIRE_SLOTS[3]];
                            let dp0 = p0 + r1[WIRE_SLOTS[4]];
                            let dp1 = p1 + r1[WIRE_SLOTS[5]];
                            let ds45 = s45 + s45_1;
                            let ds67 = s67 + s67_1;

                            if (s45.0 | s67.0 | s45_1.0 | s67_1.0) <= 1 {
                                let m45 = 0u64.wrapping_sub(s45.0);
                                let m67 = 0u64.wrapping_sub(s67.0);
                                let dm45 = 0u64.wrapping_sub(ds45.0);
                                let dm67 = 0u64.wrapping_sub(ds67.0);
                                k0_0[r] = K(m45 & (in4.0 ^ p0.0));
                                k0_1[r] = K(m45 & (in5.0 ^ p1.0));
                                k0_2[r] = K(m67 & (in6.0 ^ p0.0));
                                k0_3[r] = K(m67 & (in7.0 ^ p1.0));
                                nz0 |= k0_0[r].0 | k0_1[r].0 | k0_2[r].0 | k0_3[r].0;
                                q2_0[r] = K(dm45 & (din4.0 ^ dp0.0));
                                q2_1[r] = K(dm45 & (din5.0 ^ dp1.0));
                                q2_2[r] = K(dm67 & (din6.0 ^ dp0.0));
                                q2_3[r] = K(dm67 & (din7.0 ^ dp1.0));
                                q2_4[r] = ds45;
                                q2_5[r] = ds67;
                                nz2 |= q2_0[r].0 | q2_1[r].0 | q2_2[r].0 | q2_3[r].0 | ds45.0 | ds67.0;
                            } else {
                                k0_0[r] = s45 * (in4 + p0);
                                k0_1[r] = s45 * (in5 + p1);
                                k0_2[r] = s67 * (in6 + p0);
                                k0_3[r] = s67 * (in7 + p1);
                                k0_4[r] = s45 * (s45 + K::ONE);
                                k0_5[r] = s67 * (s67 + K::ONE);
                                nz0 |= k0_0[r].0 | k0_1[r].0 | k0_2[r].0 | k0_3[r].0 | k0_4[r].0 | k0_5[r].0;
                                q2_0[r] = ds45 * (din4 + dp0);
                                q2_1[r] = ds45 * (din5 + dp1);
                                q2_2[r] = ds67 * (din6 + dp0);
                                q2_3[r] = ds67 * (din7 + dp1);
                                q2_4[r] = ds45 * ds45;
                                q2_5[r] = ds67 * ds67;
                                nz2 |= q2_0[r].0 | q2_1[r].0 | q2_2[r].0 | q2_3[r].0 | q2_4[r].0 | q2_5[r].0;
                            }
                        }
                        if nz0 != 0 {
                            let mut c0_acc = E256x4KAcc::zero();
                            c0_acc.mul_k4_acc(gw4[0], k0_0);
                            c0_acc.mul_k4_acc(gw4[1], k0_1);
                            c0_acc.mul_k4_acc(gw4[2], k0_2);
                            c0_acc.mul_k4_acc(gw4[3], k0_3);
                            c0_acc.mul_k4_acc(gw4[4], k0_4);
                            c0_acc.mul_k4_acc(gw4[5], k0_5);
                            if seg_half == 0 {
                                a0_lo.mul_acc(e_rem, c0_acc.finish());
                            } else {
                                a0_hi.mul_acc(e_rem, c0_acc.finish());
                            }
                        }
                        if nz2 != 0 {
                            let mut c2_acc = E256x4KAcc::zero();
                            c2_acc.mul_k4_acc(gw4[0], q2_0);
                            c2_acc.mul_k4_acc(gw4[1], q2_1);
                            c2_acc.mul_k4_acc(gw4[2], q2_2);
                            c2_acc.mul_k4_acc(gw4[3], q2_3);
                            c2_acc.mul_k4_acc(gw4[4], q2_4);
                            c2_acc.mul_k4_acc(gw4[5], q2_5);
                            if seg_half == 0 {
                                a2_lo.mul_acc(e_rem, c2_acc.finish());
                            } else {
                                a2_hi.mul_acc(e_rem, c2_acc.finish());
                            }
                        }
                    }
                    i += 4;
                }
                (a0_lo.hsum(), a0_hi.hsum(), a2_lo.hsum(), a2_hi.hsum())
            })
            .reduce(
                || (E256::ZERO, E256::ZERO, E256::ZERO, E256::ZERO),
                |u, v| (u.0 + v.0, u.1 + v.1, u.2 + v.2, u.3 + v.3),
            );
        let r1_w = r_wire[1];
        let one_p_r1 = E256::ONE + r1_w;
        let q0_r0 = one_p_r1 * q0_lo + r1_w * q0_hi;
        let q2_r0 = one_p_r1 * q2_lo + r1_w * q2_hi;
        let msg0 = Deg3Msg::from_eq_factored_q0_q2(eq_scalar, r_wire[0], running, q0_r0, q2_r0);
        tr.absorb_e256(msg0.g0);
        tr.absorb_e256(msg0.gx);
        tr.absorb_e256(msg0.gx1);
        wire_sc.push(msg0);
        let chal0 = tr.challenge_e256();
        running = msg0.eval(running, chal0);
        r_wire_prime.push(chal0);
        eq_scalar *= E256::ONE + r_wire[0] + chal0;

        // Round 1: directly from `view` (`K` -> folded Round-0 in registers, using `eq_rem1`!).
        let chal0_4 = E256x4::splat(chal0);
        let (q0_r1, q2_r1) = eq_rem1
            .par_chunks(4096)
            .enumerate()
            .map(|(cid, er)| {
                let base = cid * 4096;
                let mut a0 = E256x4Acc::zero();
                let mut a2 = E256x4Acc::zero();
                let mut i = 0;
                while i + 4 <= er.len() {
                    let e_rem = E256x4::from_slice(&er[i..]);
                    let idx0 = base + i;
                    let idx1 = idx0 + q_len;
                    let idx2 = idx0 + half;
                    let idx3 = idx1 + half;
                    let r0s = [view.row(idx0), view.row(idx0 + 1), view.row(idx0 + 2), view.row(idx0 + 3)];
                    let r1s = [view.row(idx1), view.row(idx1 + 1), view.row(idx1 + 2), view.row(idx1 + 3)];
                    let r2s = [view.row(idx2), view.row(idx2 + 1), view.row(idx2 + 2), view.row(idx2 + 3)];
                    let r3s = [view.row(idx3), view.row(idx3 + 1), view.row(idx3 + 2), view.row(idx3 + 3)];
                    // Fast sparse-selector check: when `s45` & `s67` are all zero across all 4 rows (`~50%+` of quads!),
                    // both `eval_c4(v0)` and `eval_c_quad4(dv)` are identically zero!
                    let mut sel_or = 0u64;
                    for r in 0..4 {
                        sel_or |= r0s[r][WIRE_SLOTS[6]].0
                            | r0s[r][WIRE_SLOTS[7]].0
                            | r1s[r][WIRE_SLOTS[6]].0
                            | r1s[r][WIRE_SLOTS[7]].0
                            | r2s[r][WIRE_SLOTS[6]].0
                            | r2s[r][WIRE_SLOTS[7]].0
                            | r3s[r][WIRE_SLOTS[6]].0
                            | r3s[r][WIRE_SLOTS[7]].0;
                    }
                    if sel_or == 0 {
                        i += 4;
                        continue;
                    }
                    let mut v0 = [E256x4::ZERO; 8];
                    let mut dv = [E256x4::ZERO; 8];
                    for k in 0..8 {
                        let s = WIRE_SLOTS[k];
                        let b0 = [r0s[0][s], r0s[1][s], r0s[2][s], r0s[3][s]];
                        let d02 = [b0[0] + r2s[0][s], b0[1] + r2s[1][s], b0[2] + r2s[2][s], b0[3] + r2s[3][s]];
                        let f0 = E256x4::from_array([
                            E256::from(b0[0]),
                            E256::from(b0[1]),
                            E256::from(b0[2]),
                            E256::from(b0[3]),
                        ])
                        .add(chal0_4.mul_k4(d02));

                        let b1 = [r1s[0][s], r1s[1][s], r1s[2][s], r1s[3][s]];
                        let d13 = [b1[0] + r3s[0][s], b1[1] + r3s[1][s], b1[2] + r3s[2][s], b1[3] + r3s[3][s]];
                        let db = [b0[0] + b1[0], b0[1] + b1[1], b0[2] + b1[2], b0[3] + b1[3]];
                        let dd = [d02[0] + d13[0], d02[1] + d13[1], d02[2] + d13[2], d02[3] + d13[3]];
                        let df = E256x4::from_array([
                            E256::from(db[0]),
                            E256::from(db[1]),
                            E256::from(db[2]),
                            E256::from(db[3]),
                        ])
                        .add(chal0_4.mul_k4(dd));

                        v0[k] = f0;
                        dv[k] = df;
                    }
                    a0.mul_acc(e_rem, eval_c4(v0));
                    a2.mul_acc(e_rem, eval_c_quad4(dv));
                    i += 4;
                }
                (a0.hsum(), a2.hsum())
            })
            .reduce(|| (E256::ZERO, E256::ZERO), |u, v| (u.0 + v.0, u.1 + v.1));
        let msg1 = Deg3Msg::from_eq_factored_q0_q2(eq_scalar, r_wire[1], running, q0_r1, q2_r1);
        tr.absorb_e256(msg1.g0);
        tr.absorb_e256(msg1.gx);
        tr.absorb_e256(msg1.gx1);
        wire_sc.push(msg1);
        let chal1 = tr.challenge_e256();
        running = msg1.eval(running, chal1);
        r_wire_prime.push(chal1);
        eq_scalar *= E256::ONE + r_wire[1] + chal1;

        // Materialize all 8 doubly-folded `E256` columns directly at length `q_len = n_perms_tot / 4` (`128 MiB`!)
        let eq_c01 = eq_table_e256(&[chal0, chal1]);
        let ec4: [E256x4; 4] = core::array::from_fn(|u| E256x4::splat(eq_c01[u]));
        let mut out_cols: [Vec<E256>; 8] =
            core::array::from_fn(|_| unsafe { crate::keccak_gkr_hc2::alloc_huge_uninit(q_len) });
        let col_ptrs: [usize; 8] = core::array::from_fn(|k| out_cols[k].as_mut_ptr() as usize);
        let chunk_sz = 4096usize.min(q_len);
        let n_chunks = q_len / chunk_sz;
        (0..n_chunks).into_par_iter().for_each(|cid| {
            let base = cid * chunk_sz;
            for i in (0..chunk_sz).step_by(4) {
                let idx0 = base + i;
                let idx1 = idx0 + q_len;
                let idx2 = idx0 + half;
                let idx3 = idx1 + half;
                let r0s = [view.row(idx0), view.row(idx0 + 1), view.row(idx0 + 2), view.row(idx0 + 3)];
                let r1s = [view.row(idx1), view.row(idx1 + 1), view.row(idx1 + 2), view.row(idx1 + 3)];
                let r2s = [view.row(idx2), view.row(idx2 + 1), view.row(idx2 + 2), view.row(idx2 + 3)];
                let r3s = [view.row(idx3), view.row(idx3 + 1), view.row(idx3 + 2), view.row(idx3 + 3)];
                for k in 0..8 {
                    let s = WIRE_SLOTS[k];
                    let mut acc = E256x4KAcc::zero();
                    acc.mul_k4_acc(ec4[0], [r0s[0][s], r0s[1][s], r0s[2][s], r0s[3][s]]);
                    acc.mul_k4_acc(ec4[1], [r1s[0][s], r1s[1][s], r1s[2][s], r1s[3][s]]);
                    acc.mul_k4_acc(ec4[2], [r2s[0][s], r2s[1][s], r2s[2][s], r2s[3][s]]);
                    acc.mul_k4_acc(ec4[3], [r3s[0][s], r3s[1][s], r3s[2][s], r3s[3][s]]);
                    let dst = unsafe {
                        core::slice::from_raw_parts_mut(
                            (col_ptrs[k] as *mut E256).add(idx0),
                            4,
                        )
                    };
                    acc.finish().write_slice(dst);
                }
            }
        });
        half = q_len / 2;
        out_cols
    } else {
        core::array::from_fn(|k| {
            let slot = WIRE_SLOTS[k];
            (0..n_perms_tot)
                .map(|t| E256::from(view.row(t)[slot]))
                .collect()
        })
    };

    let start_round = wire_sc.len();
    for round_idx in start_round..b_tot {
        let eq_rem = eq_table_e256(&r_wire[round_idx + 1..]);
        let r_k = r_wire[round_idx];
        let msg = if eq_scalar * r_k != E256::ZERO {
            let (q0, q2) = if half >= 2048 {
                eq_rem
                    .par_chunks(4096)
                    .enumerate()
                    .map(|(cid, er)| {
                        let base = cid * 4096;
                        let mut a0 = E256x4Acc::zero();
                        let mut a2 = E256x4Acc::zero();
                        let mut i = 0;
                        while i + 4 <= er.len() {
                            let e_rem = E256x4::from_slice(&er[i..]);
                            let idx0 = base + i;
                            let idx1 = idx0 + half;
                            let mut v0 = [E256x4::ZERO; 8];
                            let mut dv = [E256x4::ZERO; 8];
                            for k in 0..8 {
                                let c0 = E256x4::from_slice(&cols[k][idx0..]);
                                let c1 = E256x4::from_slice(&cols[k][idx1..]);
                                v0[k] = c0;
                                dv[k] = c0.add(c1);
                            }
                            a0.mul_acc(e_rem, eval_c4(v0));
                            a2.mul_acc(e_rem, eval_c_quad4(dv));
                            i += 4;
                        }
                        (a0.hsum(), a2.hsum())
                    })
                    .reduce(|| (E256::ZERO, E256::ZERO), |u, v| (u.0 + v.0, u.1 + v.1))
            } else {
                let (mut a0, mut a2) = (E256::ZERO, E256::ZERO);
                for i in 0..half {
                    let e_rem = eq_rem[i];
                    let v0: [E256; 8] = core::array::from_fn(|k| cols[k][i]);
                    let dv: [E256; 8] = core::array::from_fn(|k| v0[k] + cols[k][i + half]);
                    a0 += e_rem * eval_c(v0);
                    a2 += e_rem * eval_c_quad(dv);
                }
                (a0, a2)
            };
            Deg3Msg::from_eq_factored_q0_q2(eq_scalar, r_k, running, q0, q2)
        } else {
            let one_p_r = E256::ONE + r_k;
            let (mut a0, mut ax, mut ax1) = (E256::ZERO, E256::ZERO, E256::ZERO);
            for i in 0..half {
                let e_rem = eq_rem[i] * eq_scalar;
                let e0 = e_rem * one_p_r;
                let e1 = e_rem * r_k;
                let de = e0 + e1;
                let ex = e0 + de.times_x();
                let ex1 = ex + de;
                let v0: [E256; 8] = core::array::from_fn(|k| cols[k][i]);
                let dv: [E256; 8] = core::array::from_fn(|k| v0[k] + cols[k][i + half]);
                let vx: [E256; 8] = core::array::from_fn(|k| v0[k] + dv[k].times_x());
                let vx1: [E256; 8] = core::array::from_fn(|k| vx[k] + dv[k]);
                a0 += e0 * eval_c(v0);
                ax += ex * eval_c(vx);
                ax1 += ex1 * eval_c(vx1);
            }
            Deg3Msg { g0: a0, gx: ax, gx1: ax1 }
        };
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        tr.absorb_e256(msg.gx1);
        wire_sc.push(msg);
        let chal = tr.challenge_e256();
        running = msg.eval(running, chal);
        r_wire_prime.push(chal);
        eq_scalar *= E256::ONE + r_k + chal;

        let chal4 = E256x4::splat(chal);
        if half >= 4096 {
            let col_ptrs: [usize; 8] = core::array::from_fn(|k| cols[k].as_mut_ptr() as usize);
            let n_chunks = half / 4096;
            (0..n_chunks).into_par_iter().for_each(|cid| {
                let base = cid * 4096;
                unsafe {
                    for k in 0..8 {
                        let cp = col_ptrs[k] as *mut E256;
                        let mut i = 0;
                        while i < 4096 {
                            let lo = core::slice::from_raw_parts_mut(cp.add(base + i), 4);
                            let hi = core::slice::from_raw_parts(cp.add(base + half + i), 4);
                            let c0 = E256x4::from_slice(lo);
                            let c1 = E256x4::from_slice(hi);
                            c0.mul_acc(c0.add(c1), chal4).write_slice(lo);
                            i += 4;
                        }
                    }
                }
            });
            for col in &mut cols {
                col.truncate(half);
            }
        } else {
            for col in &mut cols {
                for i in 0..half {
                    col[i] = col[i] + (col[i] + col[i + half]) * chal;
                }
                col.truncate(half);
            }
        }
        half /= 2;
    }

    let wire_evals: [E256; 8] = core::array::from_fn(|k| cols[k][0]);
    if std::env::var_os("KWARP_PROF").is_some() {
        eprintln!(
            "    [PROF CIRCUIT] gkr={:.1}ms wiring={:.1}ms",
            dt_gkr.as_secs_f64() * 1e3,
            t_wire.elapsed().as_secs_f64() * 1e3
        );
    }
    debug_assert_eq!(eq_scalar * eval_c(wire_evals), running, "batched wire zerocheck mismatch");
    for &e in &wire_evals {
        tr.absorb_e256(e);
    }

    // 3. Draw shared Ring-Switching + shift/public/wire batching challenges!
    let rs_map = RingSwitchMap::sample(tr);
    let eta = tr.challenge_e256();
    let eta2 = eta.square();
    let w_shift = tr.challenge_e256();
    let w_pub = tr.challenge_e256();
    let w_wire = tr.challenge_e256();
    let r_shift: Vec<E256> = (0..b_tot).map(|_| tr.challenge_e256()).collect();
    let gamma_shift = tr.challenge_e256();
    let r_pub: Vec<E256> = (0..b_tot).map(|_| tr.challenge_e256()).collect();
    let gamma_pub = tr.challenge_e256();
    let gamma_wire_evals = tr.challenge_e256();

    let combined_slices: [E256; 64] = core::array::from_fn(|z| {
        gkr_claims.s_mid[z] + eta * gkr_claims.s_out[z] + eta2 * gkr_claims.s_end[z]
    });
    let t_rs = rs_map.target_from_slices(&combined_slices);
    let eq_pub_b = eq_table_e256(&r_pub[..m_log]);
    let t_pub = (0..m_batches).fold(E256::ZERO, |acc, m| {
        acc + eq_pub_b[m] * compute_public_target(&pks[m], &msgs[m], &r_pub[m_log..], gamma_pub)
    });
    let g_we = powers_e256(gamma_wire_evals, 8);
    let t_wire = (0..8).fold(E256::ZERO, |a, k| a + g_we[k] * wire_evals[k]);
    let target = t_rs + w_pub * t_pub + w_wire * t_wire;

    let proof = BatchCircuitProof {
        gkr: gkr_proof,
        wiring: XmssWiringProof {
            wire_sc,
            wire_evals,
        },
    };
    let spec = BatchedWeightSpec {
        m_batches,
        m_log,
        b,
        sigs_per_batch,
        rs_map,
        eta,
        p_mid: gkr_claims.p_mid,
        p_out: gkr_claims.p_out,
        p_end: gkr_claims.p_end,
        w_shift,
        w_pub,
        w_wire,
        r_shift,
        gamma_shift,
        r_pub,
        gamma_pub,
        r_wire_prime,
        gamma_wire_evals,
        target,
    };
    (proof, spec, gkr_arena)
}

/// Standalone verifier for ONE Batched Single-GKR + Direct XMSS Wiring proof across all `M = 2^{m_log}` batches!
pub fn verify_batched_circuits(
    proof: &BatchCircuitProof,
    b: usize,
    pks: &[Vec<DirectXmssPublicKey>],
    msgs: &[Vec<[u64; 4]>],
    tr: &mut Transcript,
) -> Result<BatchedWeightSpec, &'static str> {
    let m_batches = pks.len();
    if !m_batches.is_power_of_two() || m_batches == 0 || msgs.len() != m_batches {
        return Err("batched circuit batch count mismatch");
    }
    let sigs_per_batch = pks[0].len();
    for m in 0..m_batches {
        if pks[m].len() != sigs_per_batch || msgs[m].len() != sigs_per_batch {
            return Err("batched circuit per-batch sig count mismatch");
        }
    }
    let m_log = m_batches.trailing_zeros() as usize;
    let b_tot = b + m_log;
    if proof.wiring.wire_sc.len() != b_tot {
        return Err("batched circuit wiring length mismatch");
    }

    let gkr_claims = verify_keccak_gkr(&proof.gkr, b_tot, tr)?;

    let r_wire: Vec<E256> = (0..b_tot).map(|_| tr.challenge_e256()).collect();
    let gamma_w = tr.challenge_e256();
    let gw = powers_e256(gamma_w, 6);

    let mut running = E256::ZERO;
    let mut r_wire_prime = Vec::with_capacity(b_tot);
    for msg in &proof.wiring.wire_sc {
        tr.absorb_e256(msg.g0);
        tr.absorb_e256(msg.gx);
        tr.absorb_e256(msg.gx1);
        let chal = tr.challenge_e256();
        running = msg.eval(running, chal);
        r_wire_prime.push(chal);
    }
    let [in4, in5, in6, in7, prev0, prev1, s45, s67] = proof.wiring.wire_evals;
    let c_val = gw[0] * s45 * (in4 + prev0)
        + gw[1] * s45 * (in5 + prev1)
        + gw[2] * s67 * (in6 + prev0)
        + gw[3] * s67 * (in7 + prev1)
        + gw[4] * s45 * (s45 + E256::ONE)
        + gw[5] * s67 * (s67 + E256::ONE);
    if eq_eval_e256(&r_wire, &r_wire_prime) * c_val != running {
        return Err("batched XMSS wiring zerocheck terminal mismatch");
    }
    for &e in &proof.wiring.wire_evals {
        tr.absorb_e256(e);
    }

    let rs_map = RingSwitchMap::sample(tr);
    let eta = tr.challenge_e256();
    let eta2 = eta.square();
    let w_shift = tr.challenge_e256();
    let w_pub = tr.challenge_e256();
    let w_wire = tr.challenge_e256();
    let r_shift: Vec<E256> = (0..b_tot).map(|_| tr.challenge_e256()).collect();
    let gamma_shift = tr.challenge_e256();
    let r_pub: Vec<E256> = (0..b_tot).map(|_| tr.challenge_e256()).collect();
    let gamma_pub = tr.challenge_e256();
    let gamma_wire_evals = tr.challenge_e256();

    let combined_slices: [E256; 64] = core::array::from_fn(|z| {
        gkr_claims.s_mid[z] + eta * gkr_claims.s_out[z] + eta2 * gkr_claims.s_end[z]
    });
    let t_rs = rs_map.target_from_slices(&combined_slices);
    let eq_pub_b = eq_table_e256(&r_pub[..m_log]);
    let t_pub = (0..m_batches).fold(E256::ZERO, |acc, m| {
        acc + eq_pub_b[m] * compute_public_target(&pks[m], &msgs[m], &r_pub[m_log..], gamma_pub)
    });
    let g_we = powers_e256(gamma_wire_evals, 8);
    let t_wire = (0..8).fold(E256::ZERO, |a, k| a + g_we[k] * proof.wiring.wire_evals[k]);
    let target = t_rs + w_pub * t_pub + w_wire * t_wire;

    Ok(BatchedWeightSpec {
        m_batches,
        m_log,
        b,
        sigs_per_batch,
        rs_map,
        eta,
        p_mid: gkr_claims.p_mid,
        p_out: gkr_claims.p_out,
        p_end: gkr_claims.p_end,
        w_shift,
        w_pub,
        w_wire,
        r_shift,
        gamma_shift,
        r_pub,
        gamma_pub,
        r_wire_prime,
        gamma_wire_evals,
        target,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::E128;
    use crate::warp::mle_eval_e256;
    use crate::xmss_direct::{build_direct_xmss_batch, generate_valid_lean_xmss_sig};

    fn rand_e256(s: &mut u64) -> E256 {
        let mut next = || {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            *s
        };
        E256::new(E128::new(next(), next()), E128::new(next(), next()))
    }

    #[test]
    fn rmfe_16_bit_product_identity_is_exact() {
        let rmfe = rmfe_tables();
        let mut s = 0x1234_5678_9abc_def1u64;
        for case in 0..2000u64 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let (u, v) = if case == 0 {
                (0xffffu16, 0xffffu16)
            } else if case <= 16 {
                (1u16 << (case - 1), 0xffffu16)
            } else {
                (s as u16, (s >> 16) as u16)
            };
            let pu = rmfe_emb(u);
            let pv = rmfe_emb(v);
            let prod = clmul(pu as u64, pv as u64) as u64;
            let mut got = 0u16;
            for bit in 0..16 {
                if ((prod & rmfe.proj_masks[bit]).count_ones() & 1) == 1 {
                    got |= 1u16 << bit;
                }
            }
            assert_eq!(got, u & v, "RMFE failed for u={u:#x}, v={v:#x}");
        }
    }

    #[test]
    fn keccak_linear_transpose_is_exact_adjoint() {
        let mut s = 0xcafe_babe_dead_beefu64;
        for _ in 0..20 {
            let state: [u64; 25] = core::array::from_fn(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s
            });
            let lin = keccak_linear_layer_u64(&state);
            let lam: [E256; 1600] = core::array::from_fn(|_| rand_e256(&mut s));
            let lam_t = keccak_linear_transpose_e256(&lam);

            let mut lhs = E256::ZERO;
            let mut rhs = E256::ZERO;
            for lane in 0..25 {
                for z in 0..64 {
                    let idx = (lane << 6) | z;
                    if (lin[lane] >> z) & 1 == 1 {
                        lhs += lam[idx];
                    }
                    if (state[lane] >> z) & 1 == 1 {
                        rhs += lam_t[idx];
                    }
                }
            }
            assert_eq!(lhs, rhs, "K_lin^T adjoint identity failed!");
        }
    }

    #[test]
    fn shift_eq_and_ring_switching_exactness() {
        let mut s = 0xfeed_face_0123_4567u64;
        // 1. Shift-eq identity on `b = 6`
        let b = 6;
        let r: Vec<E256> = (0..b).map(|_| rand_e256(&mut s)).collect();
        let rp: Vec<E256> = (0..b).map(|_| rand_e256(&mut s)).collect();
        let eq_r = eq_table_e256(&r);
        let eq_rp = eq_table_e256(&rp);
        let direct = (0..(1 << b) - 1).fold(E256::ZERO, |a, t| a + eq_r[t + 1] * eq_rp[t]);
        assert_eq!(shift_eq_eval(&r, &rp), direct);

        // 2. Ring-switching over `K -> E256` + M4RI-8 LUT exactness
        let mu = 8;
        let q: Vec<K> = (0..1 << mu)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                K(s)
            })
            .collect();
        let p: Vec<E256> = (0..mu).map(|_| rand_e256(&mut s)).collect();
        let r_prime: Vec<E256> = (0..mu).map(|_| rand_e256(&mut s)).collect();
        let slices = eval_64_bit_slices(&q, &p);

        let mut tr = Transcript::new(b"test-rs");
        let rs_map = RingSwitchMap::sample(&mut tr);
        let rs_lut = rs_map.build_lut();

        let eq_p = eq_table_e256(&p);
        let w_vec: Vec<E256> = eq_p.iter().map(|&e| rs_lut.apply(e)).collect();
        let lhs = w_vec
            .iter()
            .zip(&q)
            .fold(E256::ZERO, |a, (&wi, &qi)| a + wi * qi);
        let rhs = rs_map.target_from_slices(&slices);
        assert_eq!(lhs, rhs, "Ring-switching target identity failed!");
        assert_eq!(
            mle_eval_e256(&w_vec, &r_prime),
            rs_map.eval_weight_at(&p, &r_prime),
            "Ring-switching MLE weight evaluation failed!"
        );
    }

    #[test]
    fn batch_keccak_gkr_and_xmss_wiring_completeness_and_tamper_rejection() {
        // Generate 2 real valid 2-layer leanXMSS signatures (`2 * 186 = 372` -> `padded_perms = 512`, `b = 9`)
        let triples: Vec<_> = (0..2u64)
            .into_par_iter()
            .map(|i| generate_valid_lean_xmss_sig(5000 + i))
            .collect();
        let (mut pks, mut msgs, mut sigs) = (Vec::new(), Vec::new(), Vec::new());
        for (pk, msg, sig) in triples {
            pks.push(pk);
            msgs.push(msg);
            sigs.push(sig);
        }
        let trace = build_direct_xmss_batch(&pks, &msgs, &sigs).unwrap();
        let (witness_k, b) = build_batch_witness_k(&trace);
        assert_eq!(b, 9);

        let mut tr_p = Transcript::new(b"test-batch-circuit");
        let (proof, spec_p) = prove_batch_circuit(&witness_k, b, &pks, &msgs, &mut tr_p);

        // Verify proof & exact weighted-sum identity on `witness_k`!
        let mut tr_v = Transcript::new(b"test-batch-circuit");
        let spec_v = verify_batch_circuit(&proof, b, &pks, &msgs, &mut tr_v).expect("valid batch");
        assert_eq!(spec_p.target, spec_v.target);

        // Check `sum_u W(u) * witness_k[u] == target` AND `mle_eval(W, r_rand) == spec.eval_at(r_rand)`!
        let w_full = spec_p.materialize_weight();
        let inner = w_full
            .iter()
            .zip(&witness_k)
            .fold(E256::ZERO, |a, (&wu, &qu)| a + wu * qu);
        assert_eq!(inner, spec_p.target, "BatchWeightSpec inner product mismatch!");

        let mut s = 0xabcd_ef01_2345_6789u64;
        let r_rand: Vec<E256> = (0..b + SLOTS_LOG).map(|_| rand_e256(&mut s)).collect();
        assert_eq!(
            mle_eval_e256(&w_full, &r_rand),
            spec_v.eval_at(&r_rand),
            "BatchWeightSpec verifier eval_at mismatch!"
        );

        // Tamper 1: corrupt GKR round poly `g_poly` -> MUST fail!
        let mut bad1 = proof.clone();
        bad1.gkr.layers[5].g_poly[13] += E256::ONE;
        let mut tr1 = Transcript::new(b"test-batch-circuit");
        assert!(verify_batch_circuit(&bad1, b, &pks, &msgs, &mut tr1).is_err());

        // Tamper 2: corrupt GKR sumcheck message -> MUST fail!
        let mut bad2 = proof.clone();
        bad2.gkr.layers[0].pos_msgs[3].gx += E256::ONE;
        let mut tr2 = Transcript::new(b"test-batch-circuit");
        assert!(verify_batch_circuit(&bad2, b, &pks, &msgs, &mut tr2).is_err());

        // Tamper 3: corrupt XMSS wiring zerocheck -> MUST fail!
        let mut bad3 = proof.clone();
        bad3.wiring.wire_sc[2].g0 += E256::ONE;
        let mut tr3 = Transcript::new(b"test-batch-circuit");
        assert!(verify_batch_circuit(&bad3, b, &pks, &msgs, &mut tr3).is_err());

        // Tamper 4: corrupt a public key root -> `spec_v.target != inner`!
        let mut bad_pks = pks.clone();
        bad_pks[1].root[0] ^= 1;
        let mut tr4 = Transcript::new(b"test-batch-circuit");
        let spec_bad = verify_batch_circuit(&proof, b, &bad_pks, &msgs, &mut tr4).unwrap();
        assert_ne!(spec_bad.target, inner, "corrupted pk root must invalidate target!");
    }

    #[test]
    fn m4ri8_g_poly_and_p2_match_scalar_bit_exact() {
        let rmfe = rmfe_tables();
        let one_poly = rmfe.emb_all1;
        let mut s = 0x9988_7766_5544_3322u64;
        let mut next_u16 = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s as u16
        };
        let half0 = 37usize;
        let packs: Vec<[u16; 1600]> = (0..2 * half0)
            .map(|_| core::array::from_fn(|_| next_u16()))
            .collect();
        let lam: Vec<E256> = (0..1600).map(|_| rand_e256(&mut s)).collect();
        let eq_hp: Vec<E256> = (0..2 * half0).map(|_| rand_e256(&mut s)).collect();

        // Scalar reference for `G_d(X)`
        let mut g_ref = [E256::ZERO; 47];
        for p in 0..2 * half0 {
            let bits = &packs[p];
            let mut local = [E256::ZERO; 47];
            for j in 0..1600 {
                let s0 = rmfe_emb(bits[j]);
                let s1 = rmfe_emb(bits[along_x(j, 1)]);
                let s2 = rmfe_emb(bits[along_x(j, 2)]);
                let mut poly = clmul(one_poly as u64, s0 as u64) as u64
                    ^ clmul((one_poly ^ s1) as u64, s2 as u64) as u64;
                let lj = lam[j];
                while poly != 0 {
                    let deg = poly.trailing_zeros() as usize;
                    local[deg] += lj;
                    poly &= poly - 1;
                }
            }
            for deg in 0..47 {
                g_ref[deg] += eq_hp[p] * local[deg];
            }
        }
        let lut = build_lam_m4ri8_lut(&lam, 200);
        let mut g_pack_buf = vec![[E256::ZERO; 47]; 2 * half0];
        let g_fast = compute_g_poly_m4ri8_ex(&packs, &eq_hp, &lut, 200, one_poly, Some(&mut g_pack_buf));
        assert_eq!(g_fast, g_ref, "M4RI-8 G_d(X) must match scalar reference bit-exact!");

        // Scalar reference for `p2` dual (`ex` and `ex1`)
        let mut p2x_ref = [E256::ZERO; 47];
        let mut p2x1_ref = [E256::ZERO; 47];
        for p in 0..half0 {
            let b0 = &packs[p];
            let b1 = &packs[p + half0];
            let mut local = [E256::ZERO; 47];
            for j in 0..1600 {
                let db = rmfe_emb(b0[along_x(j, 1)] ^ b1[along_x(j, 1)]);
                let dc = rmfe_emb(b0[along_x(j, 2)] ^ b1[along_x(j, 2)]);
                let mut poly = clmul(db as u64, dc as u64) as u64;
                let lj = lam[j];
                while poly != 0 {
                    let deg = poly.trailing_zeros() as usize;
                    local[deg] += lj;
                    poly &= poly - 1;
                }
            }
            let (e0, e1) = (eq_hp[p], eq_hp[p + half0]);
            let de = e0 + e1;
            let ex = e0 + de.times_x();
            let ex1 = ex + de;
            for deg in 0..47 {
                p2x_ref[deg] += ex * local[deg];
                p2x1_ref[deg] += ex1 * local[deg];
            }
        }
        let (p2x_fast, p2x1_fast) =
            compute_p2_poly_m4ri8_dual(&packs[..half0], &packs[half0..], &eq_hp, &lut, 200);
        assert_eq!(p2x_fast, p2x_ref, "M4RI-8 p2_x must match scalar bit-exact!");
        assert_eq!(p2x1_fast, p2x1_ref, "M4RI-8 p2_x1 must match scalar bit-exact!");
    }

    #[test]
    fn keccak_gkr_384_completeness_and_tamper_rejection() {
        let b = 5usize; // 32 permutations
        let n_perms = 1usize << b;
        let mut witness = vec![K::ZERO; n_perms * SLOTS_PER_PERM];
        let mut s = 0x3840_3840_1234_5678u64;
        for t in 0..n_perms {
            let mut st = [0u64; 25];
            for lane in 0..12 {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                st[lane] = s;
            }
            st[12] = crate::keccak384::COMPRESS_384_PAD_LANE12;
            let mut mid = st;
            keccak_f1600_rounds_raw(&mut mid, 0, 12);
            let mut out = mid;
            keccak_f1600_rounds_raw(&mut out, 12, 24);
            let base = t * SLOTS_PER_PERM;
            for lane in 0..25 {
                witness[base + lane] = K(st[lane]);
                witness[base + SLOT_MID_BASE + lane] = K(mid[lane]);
            }
            for lane in 0..6 {
                witness[base + SLOT_WRAP_OUT_BASE + lane] = K(out[lane]);
            }
        }
        let mut tr_p = Transcript::new(b"test-gkr-384");
        let (proof, claims_p) = prove_keccak_gkr_384(&witness, b, &mut tr_p);

        let mut bw = ByteWriter::new();
        proof.write_with_mode(&mut bw, GkrOutMode::Keccak384_6Lanes);
        let bytes = bw.into_bytes();
        let mut br = ByteReader::new(&bytes);
        let decoded = KeccakGkrProof::read_with_mode(&mut br, b, GkrOutMode::Keccak384_6Lanes)
            .expect("decode 384 gkr");
        br.finish().unwrap();

        let mut tr_v = Transcript::new(b"test-gkr-384");
        let claims_v = verify_keccak_gkr_384(&decoded, b, &mut tr_v).expect("verify 384 gkr");
        assert_eq!(claims_p.p_out, claims_v.p_out);
        assert_eq!(claims_p.s_out, claims_v.s_out);
        assert_eq!(claims_p.p_mid, claims_v.p_mid);
        assert_eq!(claims_p.p_end, claims_v.p_end);

        // Tamper `out_mask_sc` -> Err!
        let mut bad = decoded.clone();
        bad.out_mask_sc[1].gx += E256::ONE;
        let mut tr_bad = Transcript::new(b"test-gkr-384");
        assert!(verify_keccak_gkr_384(&bad, b, &mut tr_bad).is_err());
    }

    #[test]
    fn gfni_transposes_match_scalar_bit_exact() {
        let mut s = 0x9999_aaaa_bbbb_ccccu64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for _ in 0..32 {
            let polys: [u64; 8] = core::array::from_fn(|_| next() & ((1u64 << 47) - 1));
            let mut got = [0u8; 48];
            transpose_8x47_polys(&polys, &mut got);
            for deg in 0..47 {
                let mut exp = 0u8;
                for k in 0..8 {
                    if ((polys[k] >> deg) & 1) != 0 {
                        exp |= 1u8 << k;
                    }
                }
                assert_eq!(got[deg], exp, "transpose_8x47_polys mismatch at deg {deg}");
            }
            let states: [[u64; 25]; 16] =
                core::array::from_fn(|_| core::array::from_fn(|_| next()));
            let got_st = transpose_16_states(&states);
            for lane in 0..25 {
                for z in 0..64 {
                    let mut exp = 0u16;
                    for i in 0..16 {
                        if ((states[i][lane] >> z) & 1) != 0 {
                            exp |= 1u16 << i;
                        }
                    }
                    assert_eq!(got_st[(lane << 6) | z], exp, "transpose_16_states mismatch");
                }
            }
        }
    }

    #[test]
    fn batched_keccak_gkr_and_xmss_wiring_completeness_and_tamper_rejection() {
        let m_batches = 8usize;
        let sigs_per_batch = 1usize;
        let all: Vec<_> = (0..(m_batches * sigs_per_batch) as u64)
            .into_par_iter()
            .map(|i| generate_valid_lean_xmss_sig(7000 + i))
            .collect();
        let mut pks = Vec::with_capacity(m_batches);
        let mut msgs = Vec::with_capacity(m_batches);
        let mut witnesses = Vec::with_capacity(m_batches);
        let mut b = 0usize;
        for m in 0..m_batches {
            let (pk, msg, sig) = &all[m];
            let bp = vec![pk.clone()];
            let bm = vec![*msg];
            let bs = vec![sig.clone()];
            let trace = build_direct_xmss_batch(&bp, &bm, &bs).unwrap();
            let (wk, bm_val) = build_batch_witness_k(&trace);
            b = bm_val;
            pks.push(bp);
            msgs.push(bm);
            witnesses.push(wk);
        }
        let w_refs: Vec<&[K]> = witnesses.iter().map(|v| v.as_slice()).collect();

        let mut tr_p = Transcript::new(b"test-batched-circuit");
        let (proof, spec_p) = prove_batched_circuits(&w_refs, b, &pks, &msgs, &mut tr_p);

        let mut tr_v = Transcript::new(b"test-batched-circuit");
        let spec_v = verify_batched_circuits(&proof, b, &pks, &msgs, &mut tr_v)
            .expect("valid batched circuit");
        assert_eq!(spec_p.target, spec_v.target);

        let sh = spec_p.build_shared_tables();
        let mut total_inner = E256::ZERO;
        let mut s = 0xfeed_babe_1234_5678u64;
        let r_rand: Vec<E256> = (0..b + SLOTS_LOG).map(|_| rand_e256(&mut s)).collect();
        let evals_v = spec_v.eval_all_at(&r_rand);
        for m in 0..m_batches {
            let wm = spec_p.materialize_batch_weight(m, &sh);
            total_inner += wm
                .iter()
                .zip(&witnesses[m])
                .fold(E256::ZERO, |a, (&wi, &qi)| a + wi * qi);
            assert_eq!(
                mle_eval_e256(&wm, &r_rand),
                evals_v[m],
                "BatchedWeightSpec eval_all_at mismatch for batch {m}!"
            );
        }
        assert_eq!(total_inner, spec_p.target, "BatchedWeightSpec inner product mismatch!");

        // Corrupt batch 0, batch 3, and batch 7 pk roots -> MUST invalidate target!
        for bad_m in [0usize, 3, 7] {
            let mut bad_pks = pks.clone();
            bad_pks[bad_m][0].root[0] ^= 1;
            let mut tr_bad = Transcript::new(b"test-batched-circuit");
            let spec_bad = verify_batched_circuits(&proof, b, &bad_pks, &msgs, &mut tr_bad).unwrap();
            assert_ne!(spec_bad.target, total_inner, "corrupted batch {bad_m} pk root must fail!");
        }

        // Corrupt batched GKR round poly -> MUST fail!
        let mut bad_gkr = proof.clone();
        bad_gkr.gkr.layers[7].g_poly[3] += E256::ONE;
        let mut tr_g = Transcript::new(b"test-batched-circuit");
        assert!(verify_batched_circuits(&bad_gkr, b, &pks, &msgs, &mut tr_g).is_err());
    }

    #[test]
    fn deg3_from_eq_factored_q0_q2_matches_direct_bit_exact() {
        let mut s = 0x1616_CAFE_BABE_9999u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut rand_e256 = || E256::from_limbs([next(), next(), next(), next()]);
        for _ in 0..64 {
            let eq_scalar = rand_e256();
            let r_k = rand_e256();
            let q0 = rand_e256();
            let q1 = rand_e256();
            let q2 = rand_e256();
            let eval_p = |x: E256| eq_scalar * (E256::ONE + r_k + x) * (q0 + x * (q1 + x * q2));
            let claim = eval_p(E256::ZERO) + eval_p(E256::ONE);
            let msg = Deg3Msg::from_eq_factored_q0_q2(eq_scalar, r_k, claim, q0, q2);
            assert_eq!(msg.g0, eval_p(E256::ZERO));
            assert_eq!(msg.gx, eval_p(E256::from(K::X)));
            assert_eq!(msg.gx1, eval_p(E256::from(K(3))));
            let chal = rand_e256();
            assert_eq!(msg.eval(claim, chal), eval_p(chal));
        }
    }
}
