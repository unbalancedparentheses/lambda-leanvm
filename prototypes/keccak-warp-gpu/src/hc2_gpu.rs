//! Portable `wgpu` Hashcaster-2 `E256` Depth-12 Standard 24-Round Keccak-f[1600] GKR Prover!
//!
//! Strictly 100% bit-exact with `keccak_warp_v1::keccak_gkr::prove_keccak_gkr` (`Xmss2Lanes`)
//! and verified by unmodified `keccak_warp_v1::keccak_gkr::verify_keccak_gkr`:
//!   - 3-window checkpointed 512-instance bit-sliced witness (`hc2_witness.wgsl`, 2.0 KiB LDS, 4.0 GiB VRAM at b=21!)
//!   - Phase 1 `hc2_pack_products.wgsl` (16.00 KiB LDS, 4 WGs/CU, SoA-64 M4RI-4, 48 KiB readback)
//!   - Phase 2 `hc2_skip_sums_bs.wgsl` (7.6875 KiB LDS, 8 WGs/CU, 22-pt tight CRT, FUSED `w_lo + w_hi`, 2.08 KiB readback)
//!   - Phase 3 `hc2_table_maps.wgsl` (4.00 KiB LDS, 8 WGs/CU, fused Cyclic-5 `alpha[j]`)
//!   - Phase 3 `hc2_round_quad.wgsl` (8.00 KiB LDS, 8 WGs/CU, 8-mul Cyclic-5, 256 B readback) + `hc2_round_fold.wgsl` (ZERO LDS)
//!   - Persistent `Hc2GpuWorkspace` (ZERO per-proof VRAM allocations or `vkCmdFillBuffer` clears!)

use std::sync::OnceLock;
use std::time::Instant;

use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::cpu_ref::along_x;
use keccak_warp_v1::field::{E128, E256, K, clmul, powers_e256};
use keccak_warp_v1::keccak384::{RC, Transcript};
use keccak_warp_v1::keccak_gkr::{
    Deg2Msg, Deg3Msg, GkrBitSliceClaims, GkrLayerProof, KeccakGkrProof, NormQuadMsg, SLOT_MID_BASE,
    SLOT_OUT0, keccak_linear_transpose_e256,
};
use keccak_warp_v1::keccak_gkr_hc2::{
    BITS, GROUP, MIXED, PACKS, PRODUCT_BITS, PowerBasis256, RMFE_EMBED, RMFE_ONES, SKIP, TERNARY,
    e256_from_limbs, e256_to_limbs, eq_table_lsb, mixed_points, ternary_idx, transpose64,
};
use keccak_warp_v1::warp::eq_table_e256;

// =============================================================================
// 1. Wire-Format Conversions & Static Tables
// =============================================================================

#[inline(always)]
pub fn e256_to_u32x8(x: E256) -> [u32; 8] {
    let w = e256_to_limbs(x);
    [
        w[0] as u32,
        (w[0] >> 32) as u32,
        w[1] as u32,
        (w[1] >> 32) as u32,
        w[2] as u32,
        (w[2] >> 32) as u32,
        w[3] as u32,
        (w[3] >> 32) as u32,
    ]
}

#[inline(always)]
pub fn e256_from_u32x8(w: [u32; 8]) -> E256 {
    e256_from_limbs([
        (w[0] as u64) | ((w[1] as u64) << 32),
        (w[2] as u64) | ((w[3] as u64) << 32),
        (w[4] as u64) | ((w[5] as u64) << 32),
        (w[6] as u64) | ((w[7] as u64) << 32),
    ])
}

#[inline(always)]
fn row_positions(r: usize, z: usize) -> [usize; 5] {
    core::array::from_fn(|x| 64 * (5 * r + x) + z)
}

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

const POINTS24: usize = 24;
const POINTS22: usize = 22;

const POWERS24: [[u8; 8 * POINTS24]; POINTS24] = {
    let mut powers = [[1u8; 8 * POINTS24]; POINTS24];
    let (mut i, mut t) = (0usize, 0u8);
    while i < POINTS24 {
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
            while n < 8 * POINTS24 {
                powers[i][n] = gf8_mul(powers[i][n - 1], t);
                n += 1;
            }
            i += 1;
        }
    }
    powers
};

fn build_hc2_rmfe_table() -> Vec<u32> {
    let mut out = vec![0u32; 1536];
    let mut emb_lo = [0u32; 256];
    let mut emb_hi = [0u32; 256];
    for v in 0..256usize {
        let mut lo = 0u32;
        let mut hi = 0u32;
        for bit in 0..8 {
            if (v >> bit) & 1 == 1 {
                lo ^= RMFE_EMBED[bit];
                hi ^= RMFE_EMBED[8 + bit];
            }
        }
        emb_lo[v] = lo;
        emb_hi[v] = hi;
        out[v] = lo;
        out[256 + v] = hi;
        let p_lo = clmul(RMFE_ONES as u64, lo as u64) as u64;
        let p_hi = clmul(RMFE_ONES as u64, hi as u64) as u64;
        out[512 + 2 * v] = p_lo as u32;
        out[512 + 2 * v + 1] = (p_lo >> 32) as u32;
        out[1024 + 2 * v] = p_hi as u32;
        out[1024 + 2 * v + 1] = (p_hi >> 32) as u32;
    }
    out
}

fn build_hc2_skip_static_eval() -> Vec<u32> {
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
    let mut pt_lo = [[0u8; 256]; POINTS22];
    let mut pt_hi = [[0u8; 256]; POINTS22];
    for pt in 0..POINTS22 {
        for byte in 0..256 {
            let p_lo = emb_lo[byte];
            let p_hi = emb_hi[byte];
            let (mut v_lo, mut v_hi) = (0u8, 0u8);
            for n in 0..24 {
                if (p_lo >> n) & 1 == 1 {
                    v_lo ^= POWERS24[pt][n];
                }
                if (p_hi >> n) & 1 == 1 {
                    v_hi ^= POWERS24[pt][n];
                }
            }
            pt_lo[pt][byte] = v_lo;
            pt_hi[pt][byte] = v_hi;
        }
    }
    let mut eval24 = vec![0u32; 6 * 512];
    for batch in 0..5 {
        let p0 = batch * 4;
        let base = batch * 512;
        for byte in 0..256 {
            eval24[base + byte] = (pt_lo[p0][byte] as u32)
                | ((pt_lo[p0 + 1][byte] as u32) << 8)
                | ((pt_lo[p0 + 2][byte] as u32) << 16)
                | ((pt_lo[p0 + 3][byte] as u32) << 24);
            eval24[base + 256 + byte] = (pt_hi[p0][byte] as u32)
                | ((pt_hi[p0 + 1][byte] as u32) << 8)
                | ((pt_hi[p0 + 2][byte] as u32) << 16)
                | ((pt_hi[p0 + 3][byte] as u32) << 24);
        }
    }
    let base5 = 5 * 512;
    for byte in 0..256 {
        eval24[base5 + byte] = (pt_lo[20][byte] as u32) | ((pt_lo[21][byte] as u32) << 8);
        eval24[base5 + 256 + byte] = (pt_hi[20][byte] as u32) | ((pt_hi[21][byte] as u32) << 8);
    }
    eval24
}

struct SkipCrtStatic {
    w_byte_tbl: Box<[[[u8; 256]; 16]; POINTS22]>,
    crt_inv_cols: Box<[[u64; 3]; 8 * POINTS22]>,
}

fn skip_crt_static() -> &'static SkipCrtStatic {
    const N: usize = 8 * POINTS22; // 176
    static STATIC: OnceLock<SkipCrtStatic> = OnceLock::new();
    STATIC.get_or_init(|| {
        let mut w_byte_tbl = Box::new([[[0u8; 256]; 16]; POINTS22]);
        for pt in 0..POINTS22 {
            for a in 0..16 {
                for byte in 0..256 {
                    let mut v = 0u8;
                    for b in 0..8 {
                        if (byte >> b) & 1 == 1 {
                            v ^= POWERS24[pt][8 * a + b];
                        }
                    }
                    w_byte_tbl[pt][a][byte] = v;
                }
            }
        }
        let mut rows = vec![[0u64; 6]; N];
        for r in 0..N {
            for n in 0..N {
                rows[r][n / 64] |= (((POWERS24[r / 8][n] >> (r % 8)) & 1) as u64) << (n % 64);
            }
            rows[r][3 + r / 64] |= 1u64 << (r % 64);
        }
        for c in 0..N {
            let mut p = c;
            while (rows[p][c / 64] >> (c % 64)) & 1 == 0 {
                p += 1;
            }
            rows.swap(p, c);
            let pivot = rows[c];
            for r in 0..N {
                if r != c && ((rows[r][c / 64] >> (c % 64)) & 1) == 1 {
                    for k in 0..6 {
                        rows[r][k] ^= pivot[k];
                    }
                }
            }
        }
        let mut crt_inv_cols = Box::new([[0u64; 3]; N]);
        for r in 0..N {
            for n in 0..N {
                if (rows[n][3 + r / 64] >> (r % 64)) & 1 == 1 {
                    crt_inv_cols[r][n / 64] |= 1u64 << (n % 64);
                }
            }
        }
        SkipCrtStatic {
            w_byte_tbl,
            crt_inv_cols,
        }
    })
}

/// Build per-layer `weight_bs` (`2 * 9,600 = 19,200 u32s` = `w_lo || w_hi`) for `hc2_skip_sums_bs.wgsl`.
pub(crate) fn build_hc2_skip_weight_bs(weight_polys: &[[u64; 4]; BITS]) -> Vec<u32> {
    let st = skip_crt_static();
    let mut weight_bs = vec![0u32; 2 * 6 * 5 * 8 * 5 * 8];
    let (w_lo_slice, w_hi_slice) = weight_bs.split_at_mut(6 * 5 * 8 * 5 * 8);

    let fill_half = |out_slice: &mut [u32], word_off: usize| {
        out_slice
            .par_chunks_mut(5 * 8 * 5 * 8)
            .enumerate()
            .for_each(|(batch, batch_out)| {
                if batch < 5 {
                    for pi in 0..4 {
                        let pt = batch * 4 + pi;
                        let tbl = &st.w_byte_tbl[pt];
                        for y in 0..5 {
                            for zc in 0..8 {
                                for x in 0..5 {
                                    let lane = 5 * y + x;
                                    let base = ((y * 8 + zc) * 5 + x) * 8;
                                    for dz in 0..8 {
                                        let j = lane * 64 + zc * 8 + dz;
                                        let wp = weight_polys[j];
                                        let w0 = wp[word_off];
                                        let w1 = wp[word_off + 1];
                                        let mut v = 0u8;
                                        for a in 0..8 {
                                            v ^= tbl[a][((w0 >> (8 * a)) & 0xff) as usize];
                                            v ^= tbl[8 + a][((w1 >> (8 * a)) & 0xff) as usize];
                                        }
                                        let mask = 1u32 << (pi * 8 + dz);
                                        for bit in 0..8 {
                                            if (v >> bit) & 1 == 1 {
                                                batch_out[base + bit] |= mask;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for pi in 0..2 {
                        let pt = 20 + pi;
                        let tbl = &st.w_byte_tbl[pt];
                        for y in 0..5 {
                            for zc in 0..4 {
                                for x in 0..5 {
                                    let lane = 5 * y + x;
                                    let base = ((y * 8 + zc) * 5 + x) * 8;
                                    for dz in 0..16 {
                                        let j = lane * 64 + zc * 16 + dz;
                                        let wp = weight_polys[j];
                                        let w0 = wp[word_off];
                                        let w1 = wp[word_off + 1];
                                        let mut v = 0u8;
                                        for a in 0..8 {
                                            v ^= tbl[a][((w0 >> (8 * a)) & 0xff) as usize];
                                            v ^= tbl[8 + a][((w1 >> (8 * a)) & 0xff) as usize];
                                        }
                                        let zh = dz >> 3;
                                        let d = dz & 7;
                                        let mask = 1u32 << (zh * 16 + pi * 8 + d);
                                        for bit in 0..8 {
                                            if (v >> bit) & 1 == 1 {
                                                batch_out[base + bit] |= mask;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
    };
    fill_half(w_lo_slice, 0);
    fill_half(w_hi_slice, 2);
    weight_bs
}

/// Build per-layer `crt_eval_s` (`2 * 24 * 256 = 12,288` E256s = `lo || (lo * tau^128)`),
/// mirroring `pt 20, 21` into `pt 22, 23` for branchless batch 5!
pub(crate) fn build_hc2_skip_crt_eval(tau: E256) -> Vec<[u32; 8]> {
    const N: usize = 8 * POINTS22;
    let st = skip_crt_static();
    let tau_pows = powers_e256(tau, N);
    let mut tau128 = tau;
    for _ in 0..7 {
        tau128 = tau128.square();
    }

    let mut out = vec![[0u32; 8]; 2 * POINTS24 * 256];
    let (lo_out, hi_out) = out.split_at_mut(POINTS24 * 256);

    lo_out[..POINTS22 * 256]
        .par_chunks_mut(256)
        .zip(hi_out[..POINTS22 * 256].par_chunks_mut(256))
        .enumerate()
        .for_each(|(pt, (pt_lo, pt_hi))| {
            for b in 0..8 {
                let col = st.crt_inv_cols[8 * pt + b];
                let mut img = E256::ZERO;
                for w_idx in 0..3 {
                    let mut m = col[w_idx];
                    while m != 0 {
                        let tz = m.trailing_zeros() as usize;
                        img += tau_pows[w_idx * 64 + tz];
                        m &= m - 1;
                    }
                }
                let wl = e256_to_u32x8(img);
                let wh = e256_to_u32x8(img * tau128);
                let step = 1usize << b;
                for m in 0..step {
                    let pl = pt_lo[m];
                    let ph = pt_hi[m];
                    pt_lo[m + step] = core::array::from_fn(|k| pl[k] ^ wl[k]);
                    pt_hi[m + step] = core::array::from_fn(|k| ph[k] ^ wh[k]);
                }
            }
        });
    for k in 0..2 {
        let src_s = (20 + k) * 256;
        let dst_s = (22 + k) * 256;
        lo_out.copy_within(src_s..src_s + 256, dst_s);
        hi_out.copy_within(src_s..src_s + 256, dst_s);
    }
    out
}

fn build_hc2_lam_m4ri4(lam: &[E256]) -> Vec<[u32; 8]> {
    let mut lut = vec![[0u32; 8]; 400 * 16];
    for c in 0..400 {
        let base = c * 16;
        for bit in 0..4 {
            let w = e256_to_u32x8(lam[c * 4 + bit]);
            let step = 1usize << bit;
            for m in 0..step {
                let p = lut[base + m];
                lut[base + m + step] = core::array::from_fn(|k| p[k] ^ w[k]);
            }
        }
    }
    lut
}

fn build_hc2_table_lut4(w_next: &[E256; 16], fold_eq: &[E256; 16]) -> Vec<[u32; 8]> {
    let mut lut = vec![[0u32; 8]; 64 * 16];
    for word_idx in 0..8 {
        for nib in 0..8 {
            let q = 2 * word_idx + (nib >> 2);
            let i0 = (nib & 3) << 2;
            let base = (word_idx * 8 + nib) * 16;
            for b in 0..4 {
                let w = e256_to_u32x8(fold_eq[q] * w_next[i0 + b]);
                let step = 1usize << b;
                for m in 0..step {
                    let p = lut[base + m];
                    lut[base + m + step] = core::array::from_fn(|k| p[k] ^ w[k]);
                }
            }
        }
    }
    lut
}

pub(crate) struct Cyclic5Data {
    pub(crate) has_alpha: bool,
    pub(crate) alpha: Vec<E256>,
    pub(crate) alpha_inv: Vec<E256>,
    /// For `hc2_round_quad`:
    /// - if `has_alpha`: `const_c[j] = w_sum * (lam[j] + lam[along2(j)]) * alpha_inv[along2(j)]`
    /// - else:           `const_c[j] = w_sum * (lam[j] + lam[along2(j)])`
    pub(crate) const_c: Vec<E256>,
}

impl Cyclic5Data {
    pub(crate) fn new(lam: &[E256], w_sum: E256) -> Self {
        let all_nonzero = lam[..BITS].iter().all(|&v| v != E256::ZERO);
        if all_nonzero {
            let mut prods = [E256::ZERO; 320];
            let mut pref = [E256::ONE; 320];
            let mut acc_p = E256::ONE;
            for r in 0..5 {
                for z in 0..64 {
                    let idx = 64 * r + z;
                    let js = row_positions(r, z);
                    let prod_all = lam[js[0]] * lam[js[1]] * lam[js[2]] * lam[js[3]] * lam[js[4]];
                    prods[idx] = prod_all;
                    pref[idx] = acc_p;
                    acc_p *= prod_all;
                }
            }
            let mut inv_acc = acc_p.inv();
            let mut alpha = vec![E256::ZERO; BITS];
            let mut alpha_inv = vec![E256::ZERO; BITS];
            for idx in (0..320).rev() {
                let r = idx / 64;
                let z = idx % 64;
                let inv_all = inv_acc * pref[idx];
                inv_acc *= prods[idx];
                let p = prods[idx].sqrt_fast();
                let p_inv = p * inv_all;
                let js = row_positions(r, z);
                let l: [E256; 5] = js.map(|j| lam[j]);
                for k in 0..5 {
                    let denom = l[k] * l[(k + 2) % 5];
                    alpha_inv[js[k]] = denom * p_inv;
                    alpha[js[k]] = p_inv * l[(k + 1) % 5] * l[(k + 3) % 5] * l[(k + 4) % 5];
                }
            }
            let const_c: Vec<E256> = (0..BITS)
                .map(|j| {
                    let j2 = along_x(j, 2);
                    w_sum * (lam[j] + lam[j2]) * alpha_inv[j2]
                })
                .collect();
            Self {
                has_alpha: true,
                alpha,
                alpha_inv,
                const_c,
            }
        } else {
            let const_c: Vec<E256> = (0..BITS)
                .map(|j| w_sum * (lam[j] + lam[along_x(j, 2)]))
                .collect();
            Self {
                has_alpha: false,
                alpha: vec![E256::ONE; BITS],
                alpha_inv: vec![E256::ONE; BITS],
                const_c,
            }
        }
    }

    fn eval_pair(&self, lam: &[E256], r0: &[E256], r1: &[E256]) -> (E256, E256) {
        let mut h0 = E256::ZERO;
        let mut h_inf = E256::ZERO;
        if self.has_alpha {
            for j in 0..BITS {
                let j1 = along_x(j, 1);
                let j2 = along_x(j, 2);
                h0 += (r0[j1] + self.const_c[j]) * r0[j2];
                h_inf += (r0[j1] + r1[j1]) * (r0[j2] + r1[j2]);
            }
        } else {
            for j in 0..BITS {
                let j1 = along_x(j, 1);
                let j2 = along_x(j, 2);
                let b0 = lam[j] * r0[j1];
                let b1 = lam[j] * r1[j1];
                h0 += (b0 + self.const_c[j]) * r0[j2];
                h_inf += (b0 + b1) * (r0[j2] + r1[j2]);
            }
        }
        (h0, h_inf)
    }

    fn eval_quad(&self, lam: &[E256], r: [&[E256]; 4]) -> [E256; 8] {
        let mut s = [E256::ZERO; 8];
        if self.has_alpha {
            for j in 0..BITS {
                let j1 = along_x(j, 1);
                let j2 = along_x(j, 2);
                let cj = self.const_c[j];
                let (b0, b1, b2, b3) = (r[0][j1], r[1][j1], r[2][j1], r[3][j1]);
                let (y0, y1, y2, y3) = (r[0][j2], r[1][j2], r[2][j2], r[3][j2]);
                let (b02, b13) = (b0 + b2, b1 + b3);
                let (y02, y13) = (y0 + y2, y1 + y3);
                s[0] += (b0 + cj) * y0;
                s[1] += (b0 + b1) * (y0 + y1);
                s[2] += (b2 + cj) * y2;
                s[3] += (b2 + b3) * (y2 + y3);
                s[4] += (b1 + cj) * y1;
                s[5] += b02 * y02;
                s[6] += b13 * y13;
                s[7] += (b02 + b13) * (y02 + y13);
            }
        } else {
            for j in 0..BITS {
                let j1 = along_x(j, 1);
                let j2 = along_x(j, 2);
                let wj = lam[j];
                let cj = self.const_c[j];
                let (b0, b1, b2, b3) = (wj * r[0][j1], wj * r[1][j1], wj * r[2][j1], wj * r[3][j1]);
                let (y0, y1, y2, y3) = (r[0][j2], r[1][j2], r[2][j2], r[3][j2]);
                let (b02, b13) = (b0 + b2, b1 + b3);
                let (y02, y13) = (y0 + y2, y1 + y3);
                s[0] += (b0 + cj) * y0;
                s[1] += (b0 + b1) * (y0 + y1);
                s[2] += (b2 + cj) * y2;
                s[3] += (b2 + b3) * (y2 + y3);
                s[4] += (b1 + cj) * y1;
                s[5] += b02 * y02;
                s[6] += b13 * y13;
                s[7] += (b02 + b13) * (y02 + y13);
            }
        }
        s
    }

    fn unscale(&self, row: &[E256]) -> Vec<E256> {
        if self.has_alpha {
            (0..BITS).map(|j| row[j] * self.alpha_inv[j]).collect()
        } else {
            row.to_vec()
        }
    }
}

#[derive(Clone, Copy)]
struct QuadState([E256; 6]);

impl QuadState {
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

// =============================================================================
// 2. Fast CPU Bit-Fold Helpers (Initial `mid+out` & Terminal `end_sc`)
// =============================================================================

#[allow(dead_code)]
#[inline(always)]
fn build_m4ri8_eq_lut(eq_slice: &[E256], lut: &mut [[[u64; 4]; 256]; 8]) {
    let take = eq_slice.len().min(64);
    for g in 0..8 {
        let tbl = &mut lut[g];
        tbl[0] = [0; 4];
        for bit in 0..8 {
            let idx = g * 8 + bit;
            let w = if idx < take {
                e256_to_limbs(eq_slice[idx])
            } else {
                [0; 4]
            };
            let step = 1usize << bit;
            for m in 0..step {
                let p = tbl[m];
                tbl[m + step] = [p[0] ^ w[0], p[1] ^ w[1], p[2] ^ w[2], p[3] ^ w[3]];
            }
        }
    }
}

#[allow(dead_code)]
#[inline(always)]
fn accum_transposed_m4ri8(acc: &mut [[u64; 4]; 64], col: &mut [u64; 64], lut: &[[[u64; 4]; 256]; 8]) {
    transpose64(col);
    for z in 0..64 {
        let m = col[z];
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

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni"
))]
#[inline(always)]
fn build_gfni_eq64_mats(eq: &[E256], mats: &mut [[u64; 32]; 8]) {
    let take = eq.len().min(64);
    for bg in 0..8 {
        let base = bg * 8;
        if base >= take {
            mats[bg] = [0u64; 32];
            continue;
        }
        let mut raw = [[0u8; 32]; 8];
        for i in 0..8 {
            if base + i < take {
                raw[i] = eq[base + i].to_le_bytes();
            }
        }
        for ob in 0..32 {
            let mut m = 0u64;
            for t in 0..8 {
                let mut row = 0u8;
                for i in 0..8 {
                    row |= ((raw[i][ob] >> t) & 1) << i;
                }
                m |= (row as u64) << (8 * (7 - t));
            }
            mats[bg][ob] = m;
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
fn accum_transposed_gfni(
    acc_planes: &mut [core::arch::x86_64::__m512i; 32],
    col: &mut [u64; 64],
    mats: &[[u64; 32]; 8],
) {
    use core::arch::x86_64::*;
    transpose64(col);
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

pub(crate) fn fold_perm_bits_mid_and_out_flat(
    witness_k: &[K],
    eq_perm: &[E256],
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
                || (vec![[z0; 32]; 32], vec![[z0; 32]; 2], [[0u64; 32]; 8], vec![[0u64; 64]; 27]),
                |(mut m_acc, mut o_acc, mut mats, mut cols64), (cid, eq_c)| {
                    let p0 = cid * chunk;
                    let mut off = 0usize;
                    while off < eq_c.len() {
                        let take = (eq_c.len() - off).min(64);
                        build_gfni_eq64_mats(&eq_c[off..off + take], &mut mats);
                        if take < 64 {
                            for l in 0..27 {
                                cols64[l][take..64].fill(0);
                            }
                        }
                        for t in 0..take {
                            let row = &witness_k[(p0 + off + t) * 64..(p0 + off + t + 1) * 64];
                            cols64[0][t] = row[SLOT_OUT0].0;
                            cols64[1][t] = row[SLOT_OUT0 + 1].0;
                            for lane in 0..25 {
                                cols64[2 + lane][t] = row[SLOT_MID_BASE + lane].0;
                            }
                        }
                        accum_transposed_gfni(&mut o_acc[0], &mut cols64[0], &mats);
                        accum_transposed_gfni(&mut o_acc[1], &mut cols64[1], &mats);
                        for lane in 0..25 {
                            accum_transposed_gfni(&mut m_acc[lane], &mut cols64[2 + lane], &mats);
                        }
                        off += take;
                    }
                    (m_acc, o_acc, mats, cols64)
                },
            )
            .map(|(m, o, _, _)| (m, o))
            .reduce(
                || (vec![[z0; 32]; 32], vec![[z0; 32]; 2]),
                |(mut ma, mut oa), (mb, ob)| {
                    unsafe {
                        for l in 0..25 {
                            for k in 0..32 {
                                ma[l][k] = _mm512_xor_si512(ma[l][k], mb[l][k]);
                            }
                        }
                        for l in 0..2 {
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
                        vec![[[0u64; 4]; 64]; 2],
                        Box::new([[[0u64; 4]; 256]; 8]),
                        vec![[0u64; 64]; 27],
                    )
                },
                |(mut m_acc, mut o_acc, mut lut, mut cols64), (cid, eq_c)| {
                    let p0 = cid * chunk;
                    let mut off = 0usize;
                    while off < eq_c.len() {
                        let take = (eq_c.len() - off).min(64);
                        build_m4ri8_eq_lut(&eq_c[off..off + take], &mut lut);
                        for l in 0..27 {
                            cols64[l].fill(0);
                        }
                        for t in 0..take {
                            let row = &witness_k[(p0 + off + t) * 64..(p0 + off + t + 1) * 64];
                            cols64[0][t] = row[SLOT_OUT0].0;
                            cols64[1][t] = row[SLOT_OUT0 + 1].0;
                            for lane in 0..25 {
                                cols64[2 + lane][t] = row[SLOT_MID_BASE + lane].0;
                            }
                        }
                        accum_transposed_m4ri8(&mut o_acc[0], &mut cols64[0], &lut);
                        accum_transposed_m4ri8(&mut o_acc[1], &mut cols64[1], &lut);
                        for lane in 0..25 {
                            accum_transposed_m4ri8(&mut m_acc[lane], &mut cols64[2 + lane], &lut);
                        }
                        off += take;
                    }
                    (m_acc, o_acc, lut, cols64)
                },
            )
            .map(|(m, o, _, _)| (m, o))
            .reduce(
                || (vec![[[0u64; 4]; 64]; 32], vec![[[0u64; 4]; 64]; 2]),
                |(mut ma, mut oa), (mb, ob)| {
                    for l in 0..25 {
                        for z in 0..64 {
                            for k in 0..4 {
                                ma[l][z][k] ^= mb[l][z][k];
                            }
                        }
                    }
                    for l in 0..2 {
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
            .map(|lane| core::array::from_fn(|z| e256_from_limbs(lane[z])))
            .collect();
        let out = out_raw
            .into_iter()
            .map(|lane| core::array::from_fn(|z| e256_from_limbs(lane[z])))
            .collect();
        (mid, out)
    }
}

pub(crate) fn fold_pack_bits_1024_flat(witness_k: &[K], eq_pack: &[E256]) -> Vec<[E256; 64]> {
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
                                let row =
                                    &witness_k[(perm_base | i) * 64..((perm_base | i) + 1) * 64];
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
                                accum_transposed_gfni(&mut acc[idx], &mut tile_cols[idx], &mats);
                            }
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
                                let row =
                                    &witness_k[(perm_base | i) * 64..((perm_base | i) + 1) * 64];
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
            .map(|lane| core::array::from_fn(|z| e256_from_limbs(lane[z])))
            .collect()
    }
}

// =============================================================================
// 3. GPU Uniform Structs & Persistent Workspace
// =============================================================================

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Hc2WitnessParams {
    n_blocks: u32,
    mode: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PackProdParams {
    n_tasks: u32,
    n_wg: u32,
    n_blocks: u32,
    local_layer: u32,
    n_lanes: u32,
    force_seg1: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SkipBsParams {
    n_tasks: u32,
    n_wg_t: u32,
    n_blocks: u32,
    local_layer: u32,
    y_limit: u32,
    force_seg1: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TableParams {
    rows_per_seg: u32,
    n_blocks: u32,
    local_layer: u32,
    has_alpha_seg0: u32,
    has_alpha_seg1: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct QuadParams {
    n_quads_seg: u32,
    j_splits: u32,
    has_alpha_seg0: u32,
    has_alpha_seg1: u32,
    seg1_x_limit: u32,
    seg1_y_limit: u32,
    total_wgs: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FoldParams {
    dst_rows_total: u32,
    factor: u32,
    _pad0: u32,
    _pad1: u32,
}

fn build_e256_scalar_m4ri4(c: E256) -> Vec<[u32; 8]> {
    let mut lut = vec![[0u32; 8]; 64 * 16];
    let mut basis = [E256::ZERO; 256];
    let k_x = E256::from(K::X);
    let y_el = E256::new(E128::new(0, 1), E128::ZERO);
    let z_el = E256::new(E128::ZERO, E128::ONE);
    let yz_el = E256::new(E128::ZERO, E128::new(0, 1));
    let starts = [c, c * y_el, c * z_el, c * yz_el];
    for limb in 0..4 {
        let mut cur = starts[limb];
        for bit in 0..64 {
            basis[limb * 64 + bit] = cur;
            cur *= k_x;
        }
    }
    for nib in 0..64 {
        let base = nib * 16;
        for b in 0..4 {
            let w = e256_to_u32x8(basis[nib * 4 + b]);
            let step = 1usize << b;
            for m in 0..step {
                let p = lut[base + m];
                lut[base + m + step] = core::array::from_fn(|k| p[k] ^ w[k]);
            }
        }
    }
    lut
}

#[derive(Default, Clone, Debug)]
pub struct Hc2GpuTimings {
    pub init_fold_ms: f64,
    pub witness_ms: f64,
    pub pack_prod_ms: f64,
    pub skip_sums_ms: f64,
    pub table_maps_ms: f64,
    pub round_quad_ms: f64,
    pub round_fold_ms: f64,
    pub cpu_tables_ms: f64,
    pub tail_pos_ms: f64,
    pub end_sc_ms: f64,
    pub total_ms: f64,
}

fn make_pipe(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    label: &str,
    entry: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn dispatch_2d(total_wg: u32) -> (u32, u32) {
    if total_wg <= 65535 {
        (total_wg.max(1), 1)
    } else {
        let wx = 32768u32;
        let wy = total_wg.div_ceil(wx);
        (wx, wy)
    }
}

pub struct Hc2GpuEngine {
    pipe_witness: wgpu::ComputePipeline,
    pipe_pack_prod: wgpu::ComputePipeline,
    pipe_pack_reduce: wgpu::ComputePipeline,
    pipe_skip_bs: wgpu::ComputePipeline,
    pipe_skip_p64: wgpu::ComputePipeline,
    pipe_skip_reduce: wgpu::ComputePipeline,
    pipe_table_maps: wgpu::ComputePipeline,
    pipe_round_quad: wgpu::ComputePipeline,
    pipe_quad_reduce: wgpu::ComputePipeline,
    pipe_round_fold: wgpu::ComputePipeline,

    rmfe_buf: wgpu::Buffer,
    eval24_buf: wgpu::Buffer,
}

pub struct Hc2GpuWorkspace {
    pub b: usize,
    pub n_blocks: usize,
    pub max_pack_wg: u32,
    pub max_skip_wg_t: u32,

    // Witness slabs (3-window checkpointing: 4-layer slabs + 1 ckpt4)
    pub ckpt4_buf: wgpu::Buffer,
    pub slab0_buf: wgpu::Buffer,
    pub slab1_buf: wgpu::Buffer,

    // Phase 3 ping-pong row-major E256 tables (`table_a`: `4 * n_blocks` rows, `table_b`: `n_blocks` rows)
    pub table_a_buf: wgpu::Buffer,
    pub table_b_buf: wgpu::Buffer,

    // Small persistent uniform / LUT / weight / partial / readback buffers
    u_witness: wgpu::Buffer,
    u_pack: wgpu::Buffer,
    u_skip: wgpu::Buffer,
    u_table: wgpu::Buffer,
    u_quad: wgpu::Buffer,
    u_fold: wgpu::Buffer,

    lam_m4ri4_buf: wgpu::Buffer,
    task_weights_buf: wgpu::Buffer,
    pack_partials_buf: wgpu::Buffer,
    pack_final_buf: wgpu::Buffer,
    pack_readback_buf: wgpu::Buffer,

    weight_bs_buf: wgpu::Buffer,
    crt_eval_s_buf: wgpu::Buffer,
    eq_group_buf: wgpu::Buffer,
    skip_partials_buf: wgpu::Buffer,
    skip_final_buf: wgpu::Buffer,
    skip_readback_buf: wgpu::Buffer,

    table_lut4_buf: wgpu::Buffer,
    alpha_seg0_buf: wgpu::Buffer,
    alpha_seg1_buf: wgpu::Buffer,

    const_seg0_buf: wgpu::Buffer,
    const_seg1_buf: wgpu::Buffer,
    w_seg1_buf: wgpu::Buffer,
    eq_quad_buf: wgpu::Buffer,
    quad_partials_buf: wgpu::Buffer,
    quad_final_buf: wgpu::Buffer,
    quad_readback_buf: wgpu::Buffer,

    fold_lut4_buf: wgpu::Buffer,
    tail_readback_buf: wgpu::Buffer,
}

impl Hc2GpuWorkspace {
    pub fn new(device: &wgpu::Device, b: usize) -> Self {
        assert!(b >= 9, "HC2 GPU requires b >= 9 (n_perms >= 512)");
        let n_perms = 1usize << b;
        let n_blocks = 1usize << (b - 9);
        let rows_per_seg = 2 * n_blocks;
        let max_pack_wg = (2 * n_blocks).min(256) as u32;
        let max_skip_wg_t = (2 * n_blocks).min(512) as u32;
        let max_quad_wgs = ((rows_per_seg / 4).max(1) * 2 * 5) as u64;

        let mk_storage = |label: &str, bytes: u64, copy_src: bool, copy_dst: bool| {
            let mut usage = wgpu::BufferUsages::STORAGE;
            if copy_src {
                usage |= wgpu::BufferUsages::COPY_SRC;
            }
            if copy_dst {
                usage |= wgpu::BufferUsages::COPY_DST;
            }
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(32),
                usage,
                mapped_at_creation: false,
            })
        };
        let mk_uniform = |label: &str, bytes: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(16),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let mk_readback = |label: &str, bytes: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(32),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let ckpt4_bytes = (2 * n_perms * 25 * 8) as u64;
        let slab_bytes = (4 * n_blocks * 25600 * 4) as u64;
        let table_a_bytes = (2 * rows_per_seg * BITS * 32) as u64;
        let table_b_rows = (rows_per_seg / 2).max(2);
        let table_b_bytes = (2 * table_b_rows * BITS * 32) as u64;

        Self {
            b,
            n_blocks,
            max_pack_wg,
            max_skip_wg_t,

            ckpt4_buf: mk_storage("hc2_ckpt4", ckpt4_bytes, false, false),
            slab0_buf: mk_storage("hc2_slab0", slab_bytes, true, true),
            slab1_buf: mk_storage("hc2_slab1", slab_bytes, false, false),

            table_a_buf: mk_storage("hc2_table_a", table_a_bytes, true, false),
            table_b_buf: mk_storage("hc2_table_b", table_b_bytes, true, false),

            u_witness: mk_uniform("u_hc2_witness", size_of::<Hc2WitnessParams>() as u64),
            u_pack: mk_uniform("u_hc2_pack", size_of::<PackProdParams>() as u64),
            u_skip: mk_uniform("u_hc2_skip", size_of::<SkipBsParams>() as u64),
            u_table: mk_uniform("u_hc2_table", size_of::<TableParams>() as u64),
            u_quad: mk_uniform("u_hc2_quad", size_of::<QuadParams>() as u64),
            u_fold: mk_uniform("u_hc2_fold", size_of::<FoldParams>() as u64),

            lam_m4ri4_buf: mk_storage("hc2_lam_m4ri4", (400 * 16 * 32) as u64, false, true),
            task_weights_buf: mk_storage(
                "hc2_task_weights",
                (2 * n_blocks * 32) as u64,
                false,
                true,
            ),
            pack_partials_buf: mk_storage(
                "hc2_pack_partials",
                (max_pack_wg as u64) * 1536 * 32,
                false,
                false,
            ),
            pack_final_buf: mk_storage("hc2_pack_final", 1536 * 32, true, false),
            pack_readback_buf: mk_readback("hc2_pack_readback", 1536 * 32),

            weight_bs_buf: mk_storage("hc2_weight_bs", (2 * 9600 * 4) as u64, false, true),
            crt_eval_s_buf: mk_storage("hc2_crt_eval_s", (2 * 24 * 256 * 32) as u64, false, true),
            eq_group_buf: mk_storage("hc2_eq_group", (4 * n_blocks * 32) as u64, false, true),
            skip_partials_buf: mk_storage(
                "hc2_skip_partials",
                (max_skip_wg_t as u64) * 6 * 65 * 32,
                false,
                false,
            ),
            skip_final_buf: mk_storage("hc2_skip_final", 65 * 32, true, false),
            skip_readback_buf: mk_readback("hc2_skip_readback", 65 * 32),

            table_lut4_buf: mk_storage("hc2_table_lut4", (64 * 16 * 32) as u64, false, true),
            alpha_seg0_buf: mk_storage("hc2_alpha_seg0", (BITS * 32) as u64, false, true),
            alpha_seg1_buf: mk_storage("hc2_alpha_seg1", (BITS * 32) as u64, false, true),

            const_seg0_buf: mk_storage("hc2_const_seg0", (BITS * 32) as u64, false, true),
            const_seg1_buf: mk_storage("hc2_const_seg1", (BITS * 32) as u64, false, true),
            w_seg1_buf: mk_storage("hc2_w_seg1", (BITS * 32) as u64, false, true),
            eq_quad_buf: mk_storage(
                "hc2_eq_quad",
                ((rows_per_seg / 4).max(1) * 2 * 32) as u64,
                false,
                true,
            ),
            quad_partials_buf: mk_storage("hc2_quad_partials", max_quad_wgs * 8 * 32, false, false),
            quad_final_buf: mk_storage("hc2_quad_final", 8 * 32, true, false),
            quad_readback_buf: mk_readback("hc2_quad_readback", 8 * 32),

            fold_lut4_buf: mk_storage("hc2_fold_lut4", (3 * 64 * 16 * 32) as u64, false, true),
            // Readback buffer for up to `2 * 8` tail rows (`800 KiB`)
            tail_readback_buf: mk_readback("hc2_tail_readback", (2 * 8 * BITS * 32) as u64),
        }
    }
}

impl Hc2GpuEngine {
    pub fn new(device: &wgpu::Device) -> Self {
        let mk_mod = |label: &str, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };
        let m_wit = mk_mod("hc2_witness", include_str!("shaders/hc2_witness.wgsl"));
        let m_pack = mk_mod(
            "hc2_pack_products",
            include_str!("shaders/hc2_pack_products.wgsl"),
        );
        let m_skip = mk_mod(
            "hc2_skip_sums_bs",
            include_str!("shaders/hc2_skip_sums_bs.wgsl"),
        );
        let m_tab = mk_mod("hc2_table_maps", include_str!("shaders/hc2_table_maps.wgsl"));
        let m_quad = mk_mod("hc2_round_quad", include_str!("shaders/hc2_round_quad.wgsl"));
        let m_fold = mk_mod("hc2_round_fold", include_str!("shaders/hc2_round_fold.wgsl"));

        let rmfe_data = build_hc2_rmfe_table();
        let eval24_data = build_hc2_skip_static_eval();

        let rmfe_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hc2_rmfe_buf"),
            contents: bytemuck::cast_slice(&rmfe_data),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let eval24_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hc2_eval24_buf"),
            contents: bytemuck::cast_slice(&eval24_data),
            usage: wgpu::BufferUsages::STORAGE,
        });

        Self {
            pipe_witness: make_pipe(device, &m_wit, "hc2_witness", "main"),
            pipe_pack_prod: make_pipe(device, &m_pack, "hc2_pack_prod", "main"),
            pipe_pack_reduce: make_pipe(device, &m_pack, "hc2_pack_reduce", "reduce_pack_products"),
            pipe_skip_bs: make_pipe(device, &m_skip, "hc2_skip_bs", "main"),
            pipe_skip_p64: make_pipe(device, &m_skip, "hc2_skip_p64", "skip_bs_p64"),
            pipe_skip_reduce: make_pipe(device, &m_skip, "hc2_skip_reduce", "reduce_skip_bs"),
            pipe_table_maps: make_pipe(device, &m_tab, "hc2_table_maps", "main"),
            pipe_round_quad: make_pipe(device, &m_quad, "hc2_round_quad", "hc2_round_quad"),
            pipe_quad_reduce: make_pipe(device, &m_quad, "hc2_quad_reduce", "reduce_quad_e256"),
            pipe_round_fold: make_pipe(device, &m_fold, "hc2_round_fold", "hc2_round_fold"),
            rmfe_buf,
            eval24_buf,
        }
    }

    fn readback_e256(
        device: &wgpu::Device,
        buf: &wgpu::Buffer,
        n_elems: usize,
    ) -> Vec<E256> {
        let byte_len = (n_elems * 32) as u64;
        let slice = buf.slice(..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let mapped = slice.get_mapped_range().unwrap();
        let raw: &[[u32; 8]] = bytemuck::cast_slice(&mapped);
        let out: Vec<E256> = raw.iter().map(|&w| e256_from_u32x8(w)).collect();
        drop(mapped);
        buf.unmap();
        out
    }

    pub(crate) fn dispatch_witness_window(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ws: &Hc2GpuWorkspace,
        witness_k_buf: &wgpu::Buffer,
        mode: u32,
    ) {
        let p = Hc2WitnessParams {
            n_blocks: ws.n_blocks as u32,
            mode,
            _pad0: 0,
            _pad1: 0,
        };
        queue.write_buffer(&ws.u_witness, 0, bytemuck::bytes_of(&p));
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hc2_witness"),
            layout: &self.pipe_witness.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ws.u_witness.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: witness_k_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ws.ckpt4_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ws.slab0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ws.slab1_buf.as_entire_binding() },
            ],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("enc_hc2_witness"),
        });
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_witness);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(ws.n_blocks as u32, 2, 2);
        }
        queue.submit(Some(enc.finish()));
    }

    fn run_pack_products_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ws: &Hc2GpuWorkspace,
        local_layer: u32,
        n_tasks: u32,
        n_lanes: u32,
        force_seg1: u32,
        lam: &[E256],
        task_weights: &[E256],
    ) -> [[E256; PRODUCT_BITS]; PACKS] {
        self.run_pack_products_gpu_split(
            device,
            queue,
            ws,
            local_layer,
            n_tasks,
            n_lanes,
            force_seg1,
            0,
            lam,
            task_weights,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn submit_pack_products_gpu_split(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ws: &Hc2GpuWorkspace,
        local_layer: u32,
        n_tasks: u32,
        n_lanes: u32,
        force_seg1: u32,
        seg_tasks: u32,
        lam: &[E256],
        task_weights: &[E256],
    ) -> std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>> {
        let lam_m4ri4 = build_hc2_lam_m4ri4(lam);
        let tw_u32: Vec<[u32; 8]> = task_weights.iter().map(|&x| e256_to_u32x8(x)).collect();
        let n_wg = n_tasks.min(ws.max_pack_wg).max(1);
        let p = PackProdParams {
            n_tasks,
            n_wg,
            n_blocks: ws.n_blocks as u32,
            local_layer,
            n_lanes,
            force_seg1,
            _pad0: seg_tasks,
            _pad1: 0,
        };
        queue.write_buffer(&ws.u_pack, 0, bytemuck::bytes_of(&p));
        queue.write_buffer(&ws.lam_m4ri4_buf, 0, bytemuck::cast_slice(&lam_m4ri4));
        queue.write_buffer(&ws.task_weights_buf, 0, bytemuck::cast_slice(&tw_u32));

        let bg_main = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hc2_pack_main"),
            layout: &self.pipe_pack_prod.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ws.u_pack.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ws.slab0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ws.slab1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ws.lam_m4ri4_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ws.task_weights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.rmfe_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: ws.pack_partials_buf.as_entire_binding() },
            ],
        });
        let bg_red = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hc2_pack_red"),
            layout: &self.pipe_pack_reduce.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ws.u_pack.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: ws.pack_partials_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: ws.pack_final_buf.as_entire_binding() },
            ],
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("enc_hc2_pack"),
        });
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_pack_prod);
            pass.set_bind_group(0, &bg_main, &[]);
            pass.dispatch_workgroups(n_wg, 1, 1);

            pass.set_pipeline(&self.pipe_pack_reduce);
            pass.set_bind_group(0, &bg_red, &[]);
            pass.dispatch_workgroups(24, 1, 1); // 24 * 64 = 1536
        }
        enc.copy_buffer_to_buffer(&ws.pack_final_buf, 0, &ws.pack_readback_buf, 0, 1536 * 32);
        queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        ws.pack_readback_buf
            .slice(..(1536 * 32) as u64)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        rx
    }

    pub(crate) fn finish_pack_products_gpu(
        &self,
        device: &wgpu::Device,
        ws: &Hc2GpuWorkspace,
        rx: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    ) -> [[E256; PRODUCT_BITS]; PACKS] {
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let slice = ws.pack_readback_buf.slice(..(1536 * 32) as u64);
        let data = slice.get_mapped_range().unwrap();
        let words: &[[u32; 8]] = bytemuck::cast_slice(&data);
        let flat: Vec<E256> = words.iter().map(|&w| e256_from_u32x8(w)).collect();
        drop(data);
        ws.pack_readback_buf.unmap();
        core::array::from_fn(|q| core::array::from_fn(|deg| flat[q * 48 + deg]))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_pack_products_gpu_split(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ws: &Hc2GpuWorkspace,
        local_layer: u32,
        n_tasks: u32,
        n_lanes: u32,
        force_seg1: u32,
        seg_tasks: u32,
        lam: &[E256],
        task_weights: &[E256],
    ) -> [[E256; PRODUCT_BITS]; PACKS] {
        let rx = self.submit_pack_products_gpu_split(
            device,
            queue,
            ws,
            local_layer,
            n_tasks,
            n_lanes,
            force_seg1,
            seg_tasks,
            lam,
            task_weights,
        );
        self.finish_pack_products_gpu(device, ws, rx)
    }

    fn run_skip_sums_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ws: &Hc2GpuWorkspace,
        local_layer: u32,
        n_tasks: u32,
        y_limit: u32,
        force_seg1: u32,
        weight_bs: &[u32],
        crt_eval_s: &[[u32; 8]],
        eq_groups: &[E256],
    ) -> [E256; MIXED] {
        self.run_skip_sums_gpu_split(
            device,
            queue,
            ws,
            local_layer,
            n_tasks,
            y_limit,
            force_seg1,
            0,
            weight_bs,
            crt_eval_s,
            eq_groups,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn submit_skip_sums_gpu_split(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ws: &Hc2GpuWorkspace,
        local_layer: u32,
        n_tasks: u32,
        y_limit: u32,
        force_seg1: u32,
        seg_tasks: u32,
        weight_bs: &[u32],
        crt_eval_s: &[[u32; 8]],
        eq_groups: &[E256],
    ) -> std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>> {
        let eq_u32: Vec<[u32; 8]> = eq_groups.iter().map(|&x| e256_to_u32x8(x)).collect();
        let n_wg_t = n_tasks.min(ws.max_skip_wg_t).max(1);
        let p = SkipBsParams {
            n_tasks,
            n_wg_t,
            n_blocks: ws.n_blocks as u32,
            local_layer,
            y_limit,
            force_seg1,
            _pad0: seg_tasks,
            _pad1: 0,
        };
        queue.write_buffer(&ws.u_skip, 0, bytemuck::bytes_of(&p));
        queue.write_buffer(&ws.weight_bs_buf, 0, bytemuck::cast_slice(weight_bs));
        queue.write_buffer(&ws.crt_eval_s_buf, 0, bytemuck::cast_slice(crt_eval_s));
        queue.write_buffer(&ws.eq_group_buf, 0, bytemuck::cast_slice(&eq_u32));

        let bg_main = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hc2_skip_main"),
            layout: &self.pipe_skip_bs.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ws.u_skip.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ws.slab0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ws.slab1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.eval24_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ws.weight_bs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: ws.crt_eval_s_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: ws.eq_group_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: ws.skip_partials_buf.as_entire_binding() },
            ],
        });
        let bg_p64 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hc2_skip_p64"),
            layout: &self.pipe_skip_p64.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ws.u_skip.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ws.slab0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ws.slab1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.eval24_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ws.weight_bs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: ws.crt_eval_s_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: ws.eq_group_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: ws.skip_partials_buf.as_entire_binding() },
            ],
        });
        let bg_red = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hc2_skip_red"),
            layout: &self.pipe_skip_reduce.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ws.u_skip.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: ws.skip_partials_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: ws.skip_final_buf.as_entire_binding() },
            ],
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("enc_hc2_skip"),
        });
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_skip_bs);
            pass.set_bind_group(0, &bg_main, &[]);
            pass.dispatch_workgroups(6, n_wg_t, 1);

            pass.set_pipeline(&self.pipe_skip_p64);
            pass.set_bind_group(0, &bg_p64, &[]);
            pass.dispatch_workgroups(n_wg_t, 1, 1);

            pass.set_pipeline(&self.pipe_skip_reduce);
            pass.set_bind_group(0, &bg_red, &[]);
            pass.dispatch_workgroups(65, 1, 1);
        }
        enc.copy_buffer_to_buffer(&ws.skip_final_buf, 0, &ws.skip_readback_buf, 0, 65 * 32);
        queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        ws.skip_readback_buf
            .slice(..(65 * 32) as u64)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        rx
    }

    pub(crate) fn finish_skip_sums_gpu(
        &self,
        device: &wgpu::Device,
        ws: &Hc2GpuWorkspace,
        rx: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    ) -> [E256; MIXED] {
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let slice = ws.skip_readback_buf.slice(..(65 * 32) as u64);
        let data = slice.get_mapped_range().unwrap();
        let words: &[[u32; 8]] = bytemuck::cast_slice(&data);
        let out: [E256; MIXED] = core::array::from_fn(|i| e256_from_u32x8(words[i]));
        drop(data);
        ws.skip_readback_buf.unmap();
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_skip_sums_gpu_split(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ws: &Hc2GpuWorkspace,
        local_layer: u32,
        n_tasks: u32,
        y_limit: u32,
        force_seg1: u32,
        seg_tasks: u32,
        weight_bs: &[u32],
        crt_eval_s: &[[u32; 8]],
        eq_groups: &[E256],
    ) -> [E256; MIXED] {
        let rx = self.submit_skip_sums_gpu_split(
            device,
            queue,
            ws,
            local_layer,
            n_tasks,
            y_limit,
            force_seg1,
            seg_tasks,
            weight_bs,
            crt_eval_s,
            eq_groups,
        );
        self.finish_skip_sums_gpu(device, ws, rx)
    }

    fn run_table_maps_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ws: &Hc2GpuWorkspace,
        local_layer: u32,
        w_next: &[E256; 16],
        fold_eq: &[E256; 16],
        c0: &Cyclic5Data,
        c1: &Cyclic5Data,
    ) {
        let rows_per_seg = (2 * ws.n_blocks) as u32;
        let lut4 = build_hc2_table_lut4(w_next, fold_eq);
        let a0: Vec<[u32; 8]> = c0.alpha.iter().map(|&x| e256_to_u32x8(x)).collect();
        let a1: Vec<[u32; 8]> = c1.alpha.iter().map(|&x| e256_to_u32x8(x)).collect();

        let p = TableParams {
            rows_per_seg,
            n_blocks: ws.n_blocks as u32,
            local_layer,
            has_alpha_seg0: u32::from(c0.has_alpha),
            has_alpha_seg1: u32::from(c1.has_alpha),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        queue.write_buffer(&ws.u_table, 0, bytemuck::bytes_of(&p));
        queue.write_buffer(&ws.table_lut4_buf, 0, bytemuck::cast_slice(&lut4));
        queue.write_buffer(&ws.alpha_seg0_buf, 0, bytemuck::cast_slice(&a0));
        queue.write_buffer(&ws.alpha_seg1_buf, 0, bytemuck::cast_slice(&a1));

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hc2_table_maps"),
            layout: &self.pipe_table_maps.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ws.u_table.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ws.slab0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ws.slab1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ws.table_lut4_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ws.alpha_seg0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: ws.alpha_seg1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: ws.table_a_buf.as_entire_binding() },
            ],
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("enc_hc2_table_maps"),
        });
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_table_maps);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(25, ws.n_blocks as u32, 2);
        }
        queue.submit(Some(enc.finish()));
    }

    fn run_round_quad_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ws: &Hc2GpuWorkspace,
        table_buf: &wgpu::Buffer,
        n_quads_seg: u32,
        has_alpha_seg0: bool,
        has_alpha_seg1: bool,
        seg1_y_limit: u32,
        eq_quads: &[E256],
    ) -> [E256; 8] {
        let j_splits: u32 = if 2 * n_quads_seg < 256 { 5 } else { 1 };
        let total_wgs = 2 * n_quads_seg * j_splits;
        let p = QuadParams {
            n_quads_seg,
            j_splits,
            has_alpha_seg0: u32::from(has_alpha_seg0),
            has_alpha_seg1: u32::from(has_alpha_seg1),
            seg1_x_limit: 5,
            seg1_y_limit,
            total_wgs,
            _pad0: 0,
        };
        let eq_u32: Vec<[u32; 8]> = eq_quads.iter().map(|&x| e256_to_u32x8(x)).collect();
        queue.write_buffer(&ws.u_quad, 0, bytemuck::bytes_of(&p));
        queue.write_buffer(&ws.eq_quad_buf, 0, bytemuck::cast_slice(&eq_u32));

        let bg_main = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hc2_quad_main"),
            layout: &self.pipe_round_quad.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ws.u_quad.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: table_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ws.const_seg0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ws.const_seg1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ws.w_seg1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: ws.eq_quad_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: ws.quad_partials_buf.as_entire_binding() },
            ],
        });
        let bg_red = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hc2_quad_red"),
            layout: &self.pipe_quad_reduce.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ws.u_quad.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: ws.quad_partials_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: ws.quad_final_buf.as_entire_binding() },
            ],
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("enc_hc2_quad"),
        });
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_round_quad);
            pass.set_bind_group(0, &bg_main, &[]);
            pass.dispatch_workgroups(2 * n_quads_seg, j_splits, 1);

            pass.set_pipeline(&self.pipe_quad_reduce);
            pass.set_bind_group(0, &bg_red, &[]);
            pass.dispatch_workgroups(8, 1, 1);
        }
        enc.copy_buffer_to_buffer(&ws.quad_final_buf, 0, &ws.quad_readback_buf, 0, 8 * 32);
        queue.submit(Some(enc.finish()));

        Self::readback_e256(device, &ws.quad_readback_buf, 8)
            .try_into()
            .unwrap()
    }

    fn run_round_fold_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ws: &Hc2GpuWorkspace,
        src_buf: &wgpu::Buffer,
        dst_buf: &wgpu::Buffer,
        dst_rows_total: u32,
        bound: &[E256],
    ) {
        let factor = 1u32 << bound.len();
        let mut lut_all = vec![[0u32; 8]; 3 * 64 * 16];
        if factor == 2 {
            lut_all[0..1024].copy_from_slice(&build_e256_scalar_m4ri4(bound[0]));
        } else {
            let eq = eq_table_lsb(bound);
            lut_all[0..1024].copy_from_slice(&build_e256_scalar_m4ri4(eq[1]));
            lut_all[1024..2048].copy_from_slice(&build_e256_scalar_m4ri4(eq[2]));
            lut_all[2048..3072].copy_from_slice(&build_e256_scalar_m4ri4(eq[3]));
        }
        let p = FoldParams {
            dst_rows_total,
            factor,
            _pad0: 0,
            _pad1: 0,
        };
        queue.write_buffer(&ws.u_fold, 0, bytemuck::bytes_of(&p));
        queue.write_buffer(&ws.fold_lut4_buf, 0, bytemuck::cast_slice(&lut_all));
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hc2_fold"),
            layout: &self.pipe_round_fold.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ws.u_fold.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dst_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ws.fold_lut4_buf.as_entire_binding() },
            ],
        });
        let total_elems = dst_rows_total * (BITS as u32);
        let (wx, wy) = dispatch_2d(total_elems.div_ceil(128));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("enc_hc2_fold"),
        });
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_round_fold);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        queue.submit(Some(enc.finish()));
    }

    pub(crate) fn readback_tail_rows(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ws: &Hc2GpuWorkspace,
        src_buf: &wgpu::Buffer,
        n_rows_total: usize,
    ) -> Vec<E256> {
        let bytes = (n_rows_total * BITS * 32) as u64;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("enc_hc2_tail_readback"),
        });
        enc.copy_buffer_to_buffer(src_buf, 0, &ws.tail_readback_buf, 0, bytes);
        queue.submit(Some(enc.finish()));
        Self::readback_e256(device, &ws.tail_readback_buf, n_rows_total * BITS)
    }

    /// Fused single-submit GPU Phase 3 Pass 0 for `seg = 0` (all `n_blocks`) + `seg = 1` prefix (`s1_gpu_blks` blocks)!
    /// Returns immediately after async submit + `map_async` so CPU Rayon runs with ZERO thread starvation!
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn submit_table_and_quad_gpu_split(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ws: &Hc2GpuWorkspace,
        local_layer: u32,
        s1_gpu_blks: u32,
        w_next: &[E256; 16],
        fold_eq: &[E256; 16],
        c0: &Cyclic5Data,
        eq_quads_gpu: &[E256],
    ) -> std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>> {
        let rows_per_seg = (2 * ws.n_blocks) as u32;
        let n_quads_seg = rows_per_seg / 4;
        let s1_quads = (2 * s1_gpu_blks) / 4;
        let n_tasks_x = n_quads_seg + s1_quads;
        let lut4 = build_hc2_table_lut4(w_next, fold_eq);
        let a0: Vec<[u32; 8]> = c0.alpha.iter().map(|&x| e256_to_u32x8(x)).collect();
        let c0_u32: Vec<[u32; 8]> = c0.const_c.iter().map(|&x| e256_to_u32x8(x)).collect();
        let eq_u32: Vec<[u32; 8]> = eq_quads_gpu.iter().map(|&x| e256_to_u32x8(x)).collect();

        let tp = TableParams {
            rows_per_seg,
            n_blocks: ws.n_blocks as u32,
            local_layer,
            has_alpha_seg0: u32::from(c0.has_alpha),
            has_alpha_seg1: u32::from(c0.has_alpha),
            _pad0: s1_gpu_blks,
            _pad1: 0,
            _pad2: 0,
        };
        let j_splits: u32 = if n_tasks_x < 256 { 5 } else { 1 };
        let total_wgs = n_tasks_x * j_splits;
        let qp = QuadParams {
            n_quads_seg,
            j_splits,
            has_alpha_seg0: u32::from(c0.has_alpha),
            has_alpha_seg1: u32::from(c0.has_alpha),
            seg1_x_limit: 5,
            seg1_y_limit: 5,
            total_wgs,
            _pad0: n_tasks_x,
        };
        queue.write_buffer(&ws.u_table, 0, bytemuck::bytes_of(&tp));
        queue.write_buffer(&ws.table_lut4_buf, 0, bytemuck::cast_slice(&lut4));
        queue.write_buffer(&ws.alpha_seg0_buf, 0, bytemuck::cast_slice(&a0));
        queue.write_buffer(&ws.const_seg0_buf, 0, bytemuck::cast_slice(&c0_u32));
        queue.write_buffer(&ws.u_quad, 0, bytemuck::bytes_of(&qp));
        queue.write_buffer(&ws.eq_quad_buf, 0, bytemuck::cast_slice(&eq_u32));

        let bg_tbl = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hc2_tbl_s0"),
            layout: &self.pipe_table_maps.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ws.u_table.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ws.slab0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ws.slab1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ws.table_lut4_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ws.alpha_seg0_buf.as_entire_binding() },
                // For `d >= 1` (`s1_gpu_blks > 0`), `lam1 == lam0` so `alpha_seg1 == alpha_seg0`!
                wgpu::BindGroupEntry { binding: 5, resource: ws.alpha_seg0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: ws.table_a_buf.as_entire_binding() },
            ],
        });
        let bg_quad = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hc2_quad_s0"),
            layout: &self.pipe_round_quad.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ws.u_quad.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ws.table_a_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ws.const_seg0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ws.const_seg0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ws.w_seg1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: ws.eq_quad_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: ws.quad_partials_buf.as_entire_binding() },
            ],
        });
        let bg_red = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hc2_red_s0"),
            layout: &self.pipe_quad_reduce.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ws.u_quad.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: ws.quad_partials_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: ws.quad_final_buf.as_entire_binding() },
            ],
        });

        let z_segs = if s1_gpu_blks > 0 { 2u32 } else { 1u32 };
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("enc_hc2_tbl_quad_s0"),
        });
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_table_maps);
            pass.set_bind_group(0, &bg_tbl, &[]);
            pass.dispatch_workgroups(25, ws.n_blocks as u32, z_segs);

            pass.set_pipeline(&self.pipe_round_quad);
            pass.set_bind_group(0, &bg_quad, &[]);
            pass.dispatch_workgroups(n_tasks_x, j_splits, 1);

            pass.set_pipeline(&self.pipe_quad_reduce);
            pass.set_bind_group(0, &bg_red, &[]);
            pass.dispatch_workgroups(8, 1, 1);
        }
        enc.copy_buffer_to_buffer(&ws.quad_final_buf, 0, &ws.quad_readback_buf, 0, 8 * 32);
        queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        ws.quad_readback_buf
            .slice(..(8 * 32) as u64)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        rx
    }

    pub(crate) fn finish_quad_gpu(
        &self,
        device: &wgpu::Device,
        ws: &Hc2GpuWorkspace,
        rx: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    ) -> [E256; 8] {
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let slice = ws.quad_readback_buf.slice(..(8 * 32) as u64);
        let data = slice.get_mapped_range().unwrap();
        let words: &[[u32; 8]] = bytemuck::cast_slice(&data);
        let out: [E256; 8] = core::array::from_fn(|i| e256_from_u32x8(words[i]));
        drop(data);
        ws.quad_readback_buf.unmap();
        out
    }

    /// Fused single-submit GPU Phase 3 step for `seg = 0` + `seg = 1` prefix (`next_s1_gpu_rows` rows)!
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn submit_fold_and_quad_gpu_split(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ws: &Hc2GpuWorkspace,
        src_is_a: bool,
        next_rows_per_seg: u32,
        next_s1_gpu_rows: u32,
        has_alpha_seg0: bool,
        bound: &[E256],
        eq_quads_gpu: &[E256],
    ) -> std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>> {
        let (src_buf, dst_buf) = if src_is_a {
            (&ws.table_a_buf, &ws.table_b_buf)
        } else {
            (&ws.table_b_buf, &ws.table_a_buf)
        };
        let factor = 1u32 << bound.len();
        let mut lut_all = vec![[0u32; 8]; 3 * 64 * 16];
        if factor == 2 {
            lut_all[0..1024].copy_from_slice(&build_e256_scalar_m4ri4(bound[0]));
        } else {
            let eq = eq_table_lsb(bound);
            lut_all[0..1024].copy_from_slice(&build_e256_scalar_m4ri4(eq[1]));
            lut_all[1024..2048].copy_from_slice(&build_e256_scalar_m4ri4(eq[2]));
            lut_all[2048..3072].copy_from_slice(&build_e256_scalar_m4ri4(eq[3]));
        }
        let dst_rows_total = next_rows_per_seg + next_s1_gpu_rows;
        let fp = FoldParams {
            dst_rows_total,
            factor,
            _pad0: 0,
            _pad1: 0,
        };
        let n_quads_seg = next_rows_per_seg / 4;
        let s1_quads = next_s1_gpu_rows / 4;
        let n_tasks_x = n_quads_seg + s1_quads;
        let j_splits: u32 = if n_tasks_x < 256 { 5 } else { 1 };
        let total_wgs = n_tasks_x * j_splits;
        let qp = QuadParams {
            n_quads_seg,
            j_splits,
            has_alpha_seg0: u32::from(has_alpha_seg0),
            has_alpha_seg1: u32::from(has_alpha_seg0),
            seg1_x_limit: 5,
            seg1_y_limit: 5,
            total_wgs,
            _pad0: n_tasks_x,
        };
        let eq_u32: Vec<[u32; 8]> = eq_quads_gpu.iter().map(|&x| e256_to_u32x8(x)).collect();
        queue.write_buffer(&ws.u_fold, 0, bytemuck::bytes_of(&fp));
        queue.write_buffer(&ws.fold_lut4_buf, 0, bytemuck::cast_slice(&lut_all));
        queue.write_buffer(&ws.u_quad, 0, bytemuck::bytes_of(&qp));
        queue.write_buffer(&ws.eq_quad_buf, 0, bytemuck::cast_slice(&eq_u32));

        let bg_fold = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hc2_fold_s0"),
            layout: &self.pipe_round_fold.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ws.u_fold.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dst_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ws.fold_lut4_buf.as_entire_binding() },
            ],
        });
        let bg_quad = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hc2_fq_quad_s0"),
            layout: &self.pipe_round_quad.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ws.u_quad.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: dst_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ws.const_seg0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ws.const_seg0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ws.w_seg1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: ws.eq_quad_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: ws.quad_partials_buf.as_entire_binding() },
            ],
        });
        let bg_red = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hc2_fq_red_s0"),
            layout: &self.pipe_quad_reduce.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ws.u_quad.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: ws.quad_partials_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: ws.quad_final_buf.as_entire_binding() },
            ],
        });

        let total_elems = dst_rows_total * (BITS as u32);
        let (wx, wy) = dispatch_2d(total_elems.div_ceil(128));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("enc_hc2_fold_quad_s0"),
        });
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_round_fold);
            pass.set_bind_group(0, &bg_fold, &[]);
            pass.dispatch_workgroups(wx, wy, 1);

            pass.set_pipeline(&self.pipe_round_quad);
            pass.set_bind_group(0, &bg_quad, &[]);
            pass.dispatch_workgroups(n_tasks_x, j_splits, 1);

            pass.set_pipeline(&self.pipe_quad_reduce);
            pass.set_bind_group(0, &bg_red, &[]);
            pass.dispatch_workgroups(8, 1, 1);
        }
        enc.copy_buffer_to_buffer(&ws.quad_final_buf, 0, &ws.quad_readback_buf, 0, 8 * 32);
        queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        ws.quad_readback_buf
            .slice(..(8 * 32) as u64)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        rx
    }

    /// Fused single-submit GPU Phase 3 final fold + tail readback (`<= 16` rows)!
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn submit_fold_and_readback_tail_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ws: &Hc2GpuWorkspace,
        src_is_a: bool,
        dst_rows_total: u32,
        bound: &[E256],
    ) -> std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>> {
        let (src_buf, dst_buf) = if src_is_a {
            (&ws.table_a_buf, &ws.table_b_buf)
        } else {
            (&ws.table_b_buf, &ws.table_a_buf)
        };
        let factor = 1u32 << bound.len();
        let mut lut_all = vec![[0u32; 8]; 3 * 64 * 16];
        if factor == 2 {
            lut_all[0..1024].copy_from_slice(&build_e256_scalar_m4ri4(bound[0]));
        } else {
            let eq = eq_table_lsb(bound);
            lut_all[0..1024].copy_from_slice(&build_e256_scalar_m4ri4(eq[1]));
            lut_all[1024..2048].copy_from_slice(&build_e256_scalar_m4ri4(eq[2]));
            lut_all[2048..3072].copy_from_slice(&build_e256_scalar_m4ri4(eq[3]));
        }
        let fp = FoldParams {
            dst_rows_total,
            factor,
            _pad0: 0,
            _pad1: 0,
        };
        queue.write_buffer(&ws.u_fold, 0, bytemuck::bytes_of(&fp));
        queue.write_buffer(&ws.fold_lut4_buf, 0, bytemuck::cast_slice(&lut_all));
        let bg_fold = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hc2_fold_tail_s0"),
            layout: &self.pipe_round_fold.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ws.u_fold.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dst_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ws.fold_lut4_buf.as_entire_binding() },
            ],
        });
        let total_elems = dst_rows_total * (BITS as u32);
        let (wx, wy) = dispatch_2d(total_elems.div_ceil(128));
        let bytes = (dst_rows_total as usize * BITS * 32) as u64;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("enc_hc2_fold_tail_s0"),
        });
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_round_fold);
            pass.set_bind_group(0, &bg_fold, &[]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        enc.copy_buffer_to_buffer(dst_buf, 0, &ws.tail_readback_buf, 0, bytes);
        queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        ws.tail_readback_buf
            .slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        rx
    }

    pub(crate) fn finish_tail_readback_gpu(
        &self,
        device: &wgpu::Device,
        ws: &Hc2GpuWorkspace,
        n_rows: usize,
        rx: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    ) -> Vec<E256> {
        let bytes = (n_rows * BITS * 32) as u64;
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let slice = ws.tail_readback_buf.slice(..bytes);
        let data = slice.get_mapped_range().unwrap();
        let words: &[[u32; 8]] = bytemuck::cast_slice(&data);
        let out: Vec<E256> = words.iter().map(|&w| e256_from_u32x8(w)).collect();
        drop(data);
        ws.tail_readback_buf.unmap();
        out
    }

    /// Run `hc2_table_maps(seg=0)` only + readback `rows_per_seg` rows (for tiny `b <= 11` where `rows_per_seg <= 8`).
    pub(crate) fn run_table_and_readback_tail_gpu_seg0(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ws: &Hc2GpuWorkspace,
        local_layer: u32,
        w_next: &[E256; 16],
        fold_eq: &[E256; 16],
        c0: &Cyclic5Data,
    ) -> Vec<E256> {
        let rows_per_seg = (2 * ws.n_blocks) as u32;
        let lut4 = build_hc2_table_lut4(w_next, fold_eq);
        let a0: Vec<[u32; 8]> = c0.alpha.iter().map(|&x| e256_to_u32x8(x)).collect();
        let tp = TableParams {
            rows_per_seg,
            n_blocks: ws.n_blocks as u32,
            local_layer,
            has_alpha_seg0: u32::from(c0.has_alpha),
            has_alpha_seg1: 0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        queue.write_buffer(&ws.u_table, 0, bytemuck::bytes_of(&tp));
        queue.write_buffer(&ws.table_lut4_buf, 0, bytemuck::cast_slice(&lut4));
        queue.write_buffer(&ws.alpha_seg0_buf, 0, bytemuck::cast_slice(&a0));
        let bg_tbl = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hc2_tbl_tail_s0"),
            layout: &self.pipe_table_maps.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ws.u_table.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ws.slab0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ws.slab1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ws.table_lut4_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ws.alpha_seg0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: ws.alpha_seg1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: ws.table_a_buf.as_entire_binding() },
            ],
        });
        let bytes = (rows_per_seg as usize * BITS * 32) as u64;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("enc_hc2_tbl_tail_s0"),
        });
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe_table_maps);
            pass.set_bind_group(0, &bg_tbl, &[]);
            pass.dispatch_workgroups(25, ws.n_blocks as u32, 1);
        }
        enc.copy_buffer_to_buffer(&ws.table_a_buf, 0, &ws.tail_readback_buf, 0, bytes);
        queue.submit(Some(enc.finish()));
        Self::readback_e256(device, &ws.tail_readback_buf, rows_per_seg as usize * BITS)
    }

    /// Execute the FULL 12-layer Depth-12 Standard 24-Round Keccak-f[1600] GKR Prover (`Xmss2Lanes`)
    /// on GPU, producing a 100% bit-exact `KeccakGkrProof` + `GkrBitSliceClaims` verified by
    /// unmodified `keccak_warp_v1::keccak_gkr::verify_keccak_gkr`!
    pub fn prove_keccak_gkr_xmss_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ws: &Hc2GpuWorkspace,
        witness_k_buf: &wgpu::Buffer,
        witness_k_host: &[K],
        tr: &mut Transcript,
    ) -> (KeccakGkrProof, GkrBitSliceClaims, Hc2GpuTimings) {
        let t_all = Instant::now();
        let mut tm = Hc2GpuTimings::default();
        let b = ws.b;
        let n_blocks = ws.n_blocks;
        let pack_vars = b - 4;

        // 0. Kick off GPU witness window 0 (`mode = 0`: writes ckpt4 + d = 0..3) ASYNCHRONOUSLY
        //    while CPU computes initial `mid_bits_32` + `out_bits_init` (`overlap!`)!
        let t_wit0 = Instant::now();
        self.dispatch_witness_window(device, queue, ws, witness_k_buf, 0);

        // 1. Sample initial query point (EXACT transcript order of `prove_keccak_gkr_mode_view`!)
        let t_init = Instant::now();
        let r_pack: Vec<E256> = (0..pack_vars).map(|_| tr.challenge_e256()).collect();
        let r_inpack: Vec<E256> = (0..4).map(|_| tr.challenge_e256()).collect();
        let r_mid_lane: Vec<E256> = (0..5).map(|_| tr.challenge_e256()).collect();
        let r_mid_bit: Vec<E256> = (0..6).map(|_| tr.challenge_e256()).collect();
        let r_out_lane: Vec<E256> = vec![tr.challenge_e256()];
        let r_out_bit: Vec<E256> = (0..6).map(|_| tr.challenge_e256()).collect();
        let alpha_seg = tr.challenge_e256();

        let eq_mid_lane = eq_table_e256(&r_mid_lane);
        let eq_mid_bit = eq_table_e256(&r_mid_bit);
        let eq_out_lane = eq_table_e256(&r_out_lane);
        let eq_out_bit = eq_table_e256(&r_out_bit);

        let mut lambda_mid = vec![E256::ZERO; BITS];
        for lane in 0..25 {
            let el = eq_mid_lane[lane];
            for z in 0..64 {
                lambda_mid[(lane << 6) | z] = el * eq_mid_bit[z];
            }
        }
        let mut lambda_out = vec![E256::ZERO; BITS];
        for lane in 0..2 {
            let el = eq_out_lane[lane];
            for z in 0..64 {
                lambda_out[(lane << 6) | z] = el * eq_out_bit[z];
            }
        }

        let mut r_perm_init = r_pack.clone();
        r_perm_init.extend_from_slice(&r_inpack);
        let eq_perm_init = eq_table_e256(&r_perm_init);
        let (mid_bits_32, out_bits_init) =
            fold_perm_bits_mid_and_out_flat(witness_k_host, &eq_perm_init);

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
        let mut mid_bits_cur = mid_bits_32;
        let c_mid = (0..25).fold(E256::ZERO, |acc, l| acc + a_lane[l] * b_lane[l]);

        // Output 2-lane direct claim
        let mut p_out = r_perm_init.clone();
        p_out.extend_from_slice(&[
            E256::ZERO,
            E256::ONE,
            E256::ONE,
            E256::ZERO,
            E256::ONE,
            r_out_lane[0],
        ]);
        let r_ol = r_out_lane[0];
        let s_out: [E256; 64] = core::array::from_fn(|z| {
            out_bits_init[0][z] + (out_bits_init[0][z] + out_bits_init[1][z]) * r_ol
        });
        let c_out = (0..64).fold(E256::ZERO, |acc, z| acc + eq_out_bit[z] * s_out[z]);
        for &v in &s_out {
            tr.absorb_e256(v);
        }
        tr.absorb_e256(c_mid);

        let pt2 = E256::from(K::X);
        let mut mid_mask_sc = Vec::with_capacity(5);
        let mut r_mid_lane_prime = Vec::with_capacity(5);
        let mut half = 16usize;
        for _ in 0..5 {
            let (mut g0, mut gx) = (E256::ZERO, E256::ZERO);
            for i in 0..half {
                let (a0, a1) = (a_lane[i], a_lane[i + half]);
                let (b0, b1) = (b_lane[i], b_lane[i + half]);
                g0 += a0 * b0;
                gx += (a0 + (a0 + a1) * pt2) * (b0 + (b0 + b1) * pt2);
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
                    mid_bits_cur[i][z] = mid_bits_cur[i][z]
                        + (mid_bits_cur[i][z] + mid_bits_cur[i + half][z]) * chal;
                }
            }
            half /= 2;
        }
        let s_mid = mid_bits_cur[0];
        for &v in &s_mid {
            tr.absorb_e256(v);
        }
        let mut p_mid = r_perm_init;
        p_mid.push(E256::ONE);
        p_mid.extend_from_slice(&r_mid_lane_prime);
        tm.init_fold_ms = t_init.elapsed().as_secs_f64() * 1e3;
        let _ = t_wit0;

        // 2. 12 Depth-12 Keccak-f[1600] GKR Layers on GPU!
        let mut w_cur: [E256; 16] = eq_table_e256(&r_inpack).try_into().unwrap();
        let mut r_cur_lsb: Vec<E256> = r_pack.iter().rev().copied().collect();
        let mut lam_cur = lambda_mid.clone();
        let mut claim_cur = c_mid + alpha_seg * c_out;
        let mut layers = Vec::with_capacity(12);

        for d in 0..12usize {
            if d == 4 {
                let tw = Instant::now();
                self.dispatch_witness_window(device, queue, ws, witness_k_buf, 1);
                tm.witness_ms += tw.elapsed().as_secs_f64() * 1e3;
            } else if d == 8 {
                let tw = Instant::now();
                self.dispatch_witness_window(device, queue, ws, witness_k_buf, 2);
                tm.witness_ms += tw.elapsed().as_secs_f64() * 1e3;
            }
            let local_layer = (d % 4) as u32;
            let lam0: &[E256] = if d == 0 { &lambda_mid } else { &lam_cur };
            let lam1: &[E256] = if d == 0 { &lambda_out } else { &lam_cur };

            let (seg0_w, seg1_w) = if d == 0 {
                (E256::ONE, alpha_seg)
            } else {
                let rs = r_cur_lsb[pack_vars];
                (E256::ONE + rs, rs)
            };

            // Phase 1: `hc2_pack_products` on GPU
            let tp = Instant::now();
            let eq_blocks_base = eq_table_lsb(&r_cur_lsb[SKIP + 1..pack_vars]);
            let per_pack: [[E256; PRODUCT_BITS]; PACKS] = if d == 0 {
                let eq_b0: Vec<E256> = eq_blocks_base.iter().map(|&e| seg0_w * e).collect();
                let eq_b1: Vec<E256> = eq_blocks_base.iter().map(|&e| seg1_w * e).collect();
                let pp0 = self.run_pack_products_gpu(
                    device,
                    queue,
                    ws,
                    local_layer,
                    n_blocks as u32,
                    25,
                    0,
                    lam0,
                    &eq_b0,
                );
                let pp1 = self.run_pack_products_gpu(
                    device,
                    queue,
                    ws,
                    local_layer,
                    n_blocks as u32,
                    2,
                    1,
                    lam1,
                    &eq_b1,
                );
                core::array::from_fn(|q| core::array::from_fn(|deg| pp0[q][deg] + pp1[q][deg]))
            } else {
                let mut tw = Vec::with_capacity(2 * n_blocks);
                for &e in &eq_blocks_base {
                    tw.push(seg0_w * e);
                }
                for &e in &eq_blocks_base {
                    tw.push(seg1_w * e);
                }
                self.run_pack_products_gpu(
                    device,
                    queue,
                    ws,
                    local_layer,
                    (2 * n_blocks) as u32,
                    25,
                    0,
                    lam0,
                    &tw,
                )
            };
            tm.pack_prod_ms += tp.elapsed().as_secs_f64() * 1e3;

            let eq_in_block = eq_table_lsb(&r_cur_lsb[..SKIP + 1]);
            let g_poly: [E256; PRODUCT_BITS] = core::array::from_fn(|deg| {
                (0..PACKS).fold(E256::ZERO, |acc, q| acc + eq_in_block[q] * per_pack[q][deg])
            });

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

            // Phase 2: `hc2_skip_sums_bs` on GPU
            let tc = Instant::now();
            let pb = PowerBasis256::new(tau).expect("tau in proper subfield (prob <= 2^-128)");
            let crt_eval_s = build_hc2_skip_crt_eval(tau);
            let eq_groups_base = eq_table_lsb(&r_cur_lsb[SKIP..pack_vars]); // len 2 * n_blocks
            tm.cpu_tables_ms += tc.elapsed().as_secs_f64() * 1e3;

            let mixed_tot: [E256; MIXED] = if d == 0 {
                let tc0 = Instant::now();
                let wp0: [[u64; 4]; BITS] = core::array::from_fn(|j| pb.to_poly(lam0[j]));
                let wb0 = build_hc2_skip_weight_bs(&wp0);
                let eq_g0: Vec<E256> = eq_groups_base.iter().map(|&e| seg0_w * e).collect();
                let wp1: [[u64; 4]; BITS] = core::array::from_fn(|j| pb.to_poly(lam1[j]));
                let wb1 = build_hc2_skip_weight_bs(&wp1);
                let eq_g1: Vec<E256> = eq_groups_base.iter().map(|&e| seg1_w * e).collect();
                tm.cpu_tables_ms += tc0.elapsed().as_secs_f64() * 1e3;

                let ts = Instant::now();
                let m0 = self.run_skip_sums_gpu(
                    device,
                    queue,
                    ws,
                    local_layer,
                    n_blocks as u32,
                    5,
                    0,
                    &wb0,
                    &crt_eval_s,
                    &eq_g0,
                );
                let m1 = self.run_skip_sums_gpu(
                    device,
                    queue,
                    ws,
                    local_layer,
                    n_blocks as u32,
                    1,
                    1,
                    &wb1,
                    &crt_eval_s,
                    &eq_g1,
                );
                tm.skip_sums_ms += ts.elapsed().as_secs_f64() * 1e3;
                core::array::from_fn(|i| m0[i] + m1[i])
            } else {
                let tc1 = Instant::now();
                let wp: [[u64; 4]; BITS] = core::array::from_fn(|j| pb.to_poly(lam0[j]));
                let wb = build_hc2_skip_weight_bs(&wp);
                let mut eq_all = Vec::with_capacity(4 * n_blocks);
                for &e in &eq_groups_base {
                    eq_all.push(seg0_w * e);
                }
                for &e in &eq_groups_base {
                    eq_all.push(seg1_w * e);
                }
                tm.cpu_tables_ms += tc1.elapsed().as_secs_f64() * 1e3;

                let ts = Instant::now();
                let m = self.run_skip_sums_gpu(
                    device,
                    queue,
                    ws,
                    local_layer,
                    (2 * n_blocks) as u32,
                    5,
                    0,
                    &wb,
                    &crt_eval_s,
                    &eq_all,
                );
                tm.skip_sums_ms += ts.elapsed().as_secs_f64() * 1e3;
                m
            };

            let half_bit = r_cur_lsb[SKIP];
            let one_p_hb = E256::ONE + half_bit;
            let binary: [E256; GROUP] = core::array::from_fn(|q| {
                one_p_hb * eval_poly47(&per_pack[q]) + half_bit * eval_poly47(&per_pack[GROUP + q])
            });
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
                let (mut h0, mut h2) = (E256::ZERO, E256::ZERO);
                for (b_idx, &eq) in later.iter().enumerate() {
                    let base = 3 * ternary_idx(b_idx);
                    h0 += eq * sums[base];
                    h2 += eq * sums[base + 2];
                }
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

            // Phase 3: Build Cyclic-5 `table_a` on GPU + GPU `round_quad`/`round_fold` until `rows_per_seg <= 8`!
            let fold_eq: [E256; 16] = eq_table_lsb(&f_pack_lsb[..SKIP]).try_into().unwrap();
            let c0 = Cyclic5Data::new(lam0, w_sum);
            let c1 = if d == 0 {
                Cyclic5Data::new(lam1, w_sum)
            } else {
                Cyclic5Data {
                    has_alpha: c0.has_alpha,
                    alpha: c0.alpha.clone(),
                    alpha_inv: c0.alpha_inv.clone(),
                    const_c: c0.const_c.clone(),
                }
            };
            let seg1_y_limit: u32 = if d == 0 { 1 } else { 5 };

            // Upload `const_seg0`, `const_seg1`, `w_seg1` once per layer
            let c0_u32: Vec<[u32; 8]> = c0.const_c.iter().map(|&x| e256_to_u32x8(x)).collect();
            let c1_u32: Vec<[u32; 8]> = c1.const_c.iter().map(|&x| e256_to_u32x8(x)).collect();
            let w1_u32: Vec<[u32; 8]> = lam1.iter().map(|&x| e256_to_u32x8(x)).collect();
            queue.write_buffer(&ws.const_seg0_buf, 0, bytemuck::cast_slice(&c0_u32));
            queue.write_buffer(&ws.const_seg1_buf, 0, bytemuck::cast_slice(&c1_u32));
            queue.write_buffer(&ws.w_seg1_buf, 0, bytemuck::cast_slice(&w1_u32));

            let prof_sync = std::env::var_os("KWARP_GPU_SYNC").is_some();
            let tt = Instant::now();
            self.run_table_maps_gpu(device, queue, ws, local_layer, &w_next, &fold_eq, &c0, &c1);
            if prof_sync {
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                tm.table_maps_ms += tt.elapsed().as_secs_f64() * 1e3;
            }

            let mut rows_per_seg = 2 * n_blocks;
            let mut src_is_a = true;
            let mut round_i = SKIP;

            // Stay on GPU while `rows_per_seg > 8` (`>= 16`, so `n_quads_seg >= 4`)
            while rows_per_seg > 8 {
                let n_quads_seg = rows_per_seg / 4;
                let eq_base = eq_table_lsb(&r_cur_lsb[round_i + 2..pack_vars]);
                let p_bit1 = r_cur_lsb[round_i + 1];
                let mut eq_all = Vec::with_capacity(2 * n_quads_seg);
                for &e in &eq_base {
                    eq_all.push(seg0_w * e);
                }
                for &e in &eq_base {
                    eq_all.push(seg1_w * e);
                }
                let src_buf = if src_is_a {
                    &ws.table_a_buf
                } else {
                    &ws.table_b_buf
                };
                let tq = Instant::now();
                let sums8 = self.run_round_quad_gpu(
                    device,
                    queue,
                    ws,
                    src_buf,
                    n_quads_seg as u32,
                    c0.has_alpha,
                    c1.has_alpha,
                    seg1_y_limit,
                    &eq_all,
                );
                if round_i == SKIP && !prof_sync {
                    tm.table_maps_ms += (tq - tt).as_secs_f64() * 1e3;
                }
                tm.round_quad_ms += tq.elapsed().as_secs_f64() * 1e3;

                let [f0, q01, f2, q23, f1, q02, q13, q0123] = sums8;
                let msg0 = NormQuadMsg {
                    h0: f0 + (f0 + f2) * p_bit1,
                    h_inf: q01 + (q01 + q23) * p_bit1,
                };
                tr.absorb_e256(msg0.h0);
                tr.absorb_e256(msg0.h_inf);
                pack_msgs.push(msg0);
                let chal0 = tr.challenge_e256();
                sc_claim = msg0.eval(sc_claim, r_cur_lsb[round_i], chal0);
                f_pack_lsb.push(chal0);

                let qs = QuadState([f0, f1, q01, q02, q13, q0123]);
                let (h0_1, hinf_1) = qs.at(chal0);
                let msg1 = NormQuadMsg {
                    h0: h0_1,
                    h_inf: hinf_1,
                };
                tr.absorb_e256(msg1.h0);
                tr.absorb_e256(msg1.h_inf);
                pack_msgs.push(msg1);
                let chal1 = tr.challenge_e256();
                sc_claim = msg1.eval(sc_claim, r_cur_lsb[round_i + 1], chal1);
                f_pack_lsb.push(chal1);

                // Fold 4-to-1 on GPU!
                let next_rows_per_seg = rows_per_seg / 4;
                let dst_buf = if src_is_a {
                    &ws.table_b_buf
                } else {
                    &ws.table_a_buf
                };
                let tf = Instant::now();
                self.run_round_fold_gpu(
                    device,
                    queue,
                    ws,
                    src_buf,
                    dst_buf,
                    (2 * next_rows_per_seg) as u32,
                    &[chal0, chal1],
                );
                if prof_sync {
                    let _ = device.poll(wgpu::PollType::wait_indefinitely());
                }
                tm.round_fold_ms += tf.elapsed().as_secs_f64() * 1e3;
                rows_per_seg = next_rows_per_seg;
                src_is_a = !src_is_a;
                round_i += 2;
            }

            // Read back `<= 2 * 8` tail rows ONCE and finish remaining pack + seg + 11 pos rounds on CPU!
            let t_tail = Instant::now();
            let src_buf = if src_is_a {
                &ws.table_a_buf
            } else {
                &ws.table_b_buf
            };
            let mut host_rows = self.readback_tail_rows(device, queue, ws, src_buf, 2 * rows_per_seg);
            if round_i == SKIP {
                tm.table_maps_ms += t_tail.elapsed().as_secs_f64() * 1e3;
            }

            while rows_per_seg > 1 {
                if rows_per_seg >= 4 {
                    let n_quads_seg = rows_per_seg / 4;
                    let eq_base = eq_table_lsb(&r_cur_lsb[round_i + 2..pack_vars]);
                    let p_bit1 = r_cur_lsb[round_i + 1];
                    let mut sums8 = [E256::ZERO; 8];
                    for seg in 0..2 {
                        let c_obj = if seg == 0 { &c0 } else { &c1 };
                        let lam_s = if seg == 0 { lam0 } else { lam1 };
                        let sw = if seg == 0 { seg0_w } else { seg1_w };
                        for q in 0..n_quads_seg {
                            let r0 = (seg * rows_per_seg + 4 * q) * BITS;
                            let qs = c_obj.eval_quad(
                                lam_s,
                                [
                                    &host_rows[r0..r0 + BITS],
                                    &host_rows[r0 + BITS..r0 + 2 * BITS],
                                    &host_rows[r0 + 2 * BITS..r0 + 3 * BITS],
                                    &host_rows[r0 + 3 * BITS..r0 + 4 * BITS],
                                ],
                            );
                            let w = sw * eq_base[q];
                            for k in 0..8 {
                                sums8[k] += w * qs[k];
                            }
                        }
                    }
                    let [f0, q01, f2, q23, f1, q02, q13, q0123] = sums8;
                    let msg0 = NormQuadMsg {
                        h0: f0 + (f0 + f2) * p_bit1,
                        h_inf: q01 + (q01 + q23) * p_bit1,
                    };
                    tr.absorb_e256(msg0.h0);
                    tr.absorb_e256(msg0.h_inf);
                    pack_msgs.push(msg0);
                    let chal0 = tr.challenge_e256();
                    sc_claim = msg0.eval(sc_claim, r_cur_lsb[round_i], chal0);
                    f_pack_lsb.push(chal0);

                    let qs = QuadState([f0, f1, q01, q02, q13, q0123]);
                    let (h0_1, hinf_1) = qs.at(chal0);
                    let msg1 = NormQuadMsg {
                        h0: h0_1,
                        h_inf: hinf_1,
                    };
                    tr.absorb_e256(msg1.h0);
                    tr.absorb_e256(msg1.h_inf);
                    pack_msgs.push(msg1);
                    let chal1 = tr.challenge_e256();
                    sc_claim = msg1.eval(sc_claim, r_cur_lsb[round_i + 1], chal1);
                    f_pack_lsb.push(chal1);

                    let eq_f = eq_table_lsb(&[chal0, chal1]);
                    let next_r = rows_per_seg / 4;
                    let mut next_rows = vec![E256::ZERO; 2 * next_r * BITS];
                    for seg in 0..2 {
                        for k in 0..next_r {
                            let dst = (seg * next_r + k) * BITS;
                            let src0 = (seg * rows_per_seg + 4 * k) * BITS;
                            for j in 0..BITS {
                                let a0 = host_rows[src0 + j];
                                next_rows[dst + j] = a0
                                    + (a0 + host_rows[src0 + BITS + j]) * eq_f[1]
                                    + (a0 + host_rows[src0 + 2 * BITS + j]) * eq_f[2]
                                    + (a0 + host_rows[src0 + 3 * BITS + j]) * eq_f[3];
                            }
                        }
                    }
                    host_rows = next_rows;
                    rows_per_seg = next_r;
                    round_i += 2;
                } else {
                    // `rows_per_seg == 2` -> final pack round
                    let (p0, pi0) = c0.eval_pair(lam0, &host_rows[0..BITS], &host_rows[BITS..2 * BITS]);
                    let (p1, pi1) = c1.eval_pair(
                        lam1,
                        &host_rows[2 * BITS..3 * BITS],
                        &host_rows[3 * BITS..4 * BITS],
                    );
                    let msg = NormQuadMsg {
                        h0: seg0_w * p0 + seg1_w * p1,
                        h_inf: seg0_w * pi0 + seg1_w * pi1,
                    };
                    tr.absorb_e256(msg.h0);
                    tr.absorb_e256(msg.h_inf);
                    pack_msgs.push(msg);
                    let chal = tr.challenge_e256();
                    sc_claim = msg.eval(sc_claim, r_cur_lsb[round_i], chal);
                    f_pack_lsb.push(chal);

                    let mut next_rows = vec![E256::ZERO; 2 * BITS];
                    for seg in 0..2 {
                        let dst = seg * BITS;
                        let s0 = (seg * 2) * BITS;
                        let s1 = s0 + BITS;
                        for j in 0..BITS {
                            let a0 = host_rows[s0 + j];
                            next_rows[dst + j] = a0 + (a0 + host_rows[s1 + j]) * chal;
                        }
                    }
                    host_rows = next_rows;
                    rows_per_seg = 1;
                    round_i += 1;
                }
            }

            // Final segment round (`seg` bit)
            let row0 = &host_rows[0..BITS];
            let row1 = &host_rows[BITS..2 * BITS];
            let (d0_seg_msg, seg_chal, s_final) = if d == 0 {
                let r0_un = c0.unscale(row0);
                let r1_un = c1.unscale(row1);
                let (mut g0, mut gx, mut gx1) = (E256::ZERO, E256::ZERO, E256::ZERO);
                for j in 0..BITS {
                    let j1 = along_x(j, 1);
                    let j2 = along_x(j, 2);
                    let (l0, dl) = (lam0[j], lam0[j] + alpha_seg * lam1[j]);
                    let lx = l0 + dl.times_x();
                    let lx1 = lx + dl;

                    let (a0, da) = (r0_un[j], r0_un[j] + r1_un[j]);
                    let ax = a0 + da.times_x();
                    let ax1 = ax + da;

                    let (b0, db) = (r0_un[j1], r0_un[j1] + r1_un[j1]);
                    let bx = b0 + db.times_x();
                    let bx1 = bx + db;

                    let (vc0, dc) = (r0_un[j2], r0_un[j2] + r1_un[j2]);
                    let cx = vc0 + dc.times_x();
                    let cx1 = cx + dc;

                    g0 += l0 * (w_sum * a0 + (w_sum + b0) * vc0);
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
                let sf: Vec<E256> = (0..BITS)
                    .map(|j| r0_un[j] + (r0_un[j] + r1_un[j]) * chal)
                    .collect();
                (Some(msg), chal, sf)
            } else {
                let (h0, h_inf) = c0.eval_pair(lam0, row0, row1);
                let msg = NormQuadMsg { h0, h_inf };
                tr.absorb_e256(msg.h0);
                tr.absorb_e256(msg.h_inf);
                pack_msgs.push(msg);
                let chal = tr.challenge_e256();
                sc_claim = msg.eval(sc_claim, r_cur_lsb[pack_vars], chal);
                f_pack_lsb.push(chal);
                let sf: Vec<E256> = if c0.has_alpha {
                    (0..BITS)
                        .map(|j| (row0[j] + (row0[j] + row1[j]) * chal) * c0.alpha_inv[j])
                        .collect()
                } else {
                    (0..BITS)
                        .map(|j| row0[j] + (row0[j] + row1[j]) * chal)
                        .collect()
                };
                (None, chal, sf)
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

            // 11 local position sumcheck rounds (`2048 -> 1`)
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
            let mut pos_half = 1024usize;
            for r_idx in 0..11 {
                let (mut g0, mut gx, mut gx1) = (E256::ZERO, E256::ZERO, E256::ZERO);
                for i in 0..pos_half {
                    let (l0, dl) = (lp[i], lp[i] + lp[i + pos_half]);
                    let lx = l0 + dl.times_x();
                    let lx1 = lx + dl;

                    let (a0, da) = (v0[i], v0[i] + v0[i + pos_half]);
                    let ax = a0 + da.times_x();
                    let ax1 = ax + da;

                    let (b0, db) = (v1[i], v1[i] + v1[i + pos_half]);
                    let bx = b0 + db.times_x();
                    let bx1 = bx + db;

                    let (vc0, dc) = (v2[i], v2[i] + v2[i + pos_half]);
                    let cx = vc0 + dc.times_x();
                    let cx1 = cx + dc;

                    g0 += l0 * (w_sum * a0 + (w_sum + b0) * vc0);
                    gx += lx * (w_sum * ax + (w_sum + bx) * cx);
                    gx1 += lx1 * (w_sum * ax1 + (w_sum + bx1) * cx1);
                }
                let msg = Deg3Msg { g0, gx, gx1 };
                tr.absorb_e256(msg.g0);
                tr.absorb_e256(msg.gx);
                tr.absorb_e256(msg.gx1);
                pos_msgs[r_idx] = msg;
                let chal = tr.challenge_e256();
                sc_claim = msg.eval(sc_claim, chal);
                f_pos.push(chal);

                for i in 0..pos_half {
                    lp[i] = lp[i] + (lp[i] + lp[i + pos_half]) * chal;
                    v0[i] = v0[i] + (v0[i] + v0[i + pos_half]) * chal;
                    v1[i] = v1[i] + (v1[i] + v1[i + pos_half]) * chal;
                    v2[i] = v2[i] + (v2[i] + v2[i + pos_half]) * chal;
                }
                pos_half /= 2;
            }
            let evals = [v0[0], v1[0], v2[0]];
            debug_assert_eq!(
                lp[0] * (w_sum * evals[0] + (w_sum + evals[1]) * evals[2]),
                sc_claim,
                "GPU HC2 GKR layer {d} terminal mismatch!"
            );
            for &e in &evals {
                tr.absorb_e256(e);
            }
            let beta = tr.challenge_e256();
            let beta2 = beta.square();
            claim_cur = evals[0] + beta * evals[1] + beta2 * evals[2];

            let eq_fpos = eq_table_e256(&f_pos);
            let mut lam_flat = vec![E256::ZERO; BITS];
            for j in 0..BITS {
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
            tm.tail_pos_ms += t_tail.elapsed().as_secs_f64() * 1e3;
        }

        // 3. Terminal 10-round degree-2 `end_sc`
        let t_end = Instant::now();
        let r_end_seg = r_cur_lsb[pack_vars];
        let r_end_pack: Vec<E256> = r_cur_lsb[..pack_vars].iter().rev().copied().collect();
        let eq_end_pack = eq_table_e256(&r_end_pack);
        let mut t_bits = fold_pack_bits_1024_flat(witness_k_host, &eq_end_pack);

        let eq_seg = [E256::ONE + r_end_seg, r_end_seg];
        let mut w_iseg = vec![E256::ZERO; 32];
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
        let mut end_sc = Vec::with_capacity(10);
        let mut r_iseg = Vec::with_capacity(5);
        let mut h_is = 16usize;
        for _ in 0..5 {
            let (mut g0, mut gx) = (E256::ZERO, E256::ZERO);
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
                        let bv = t_bits[src][z];
                        t_bits[dst][z] = a + (a + bv) * chal;
                    }
                }
            }
            h_is /= 2;
        }
        let w_iseg_final = w_iseg[0];
        let mut r_lane = Vec::with_capacity(5);
        let mut h_l = 16usize;
        for _ in 0..5 {
            let (mut g0, mut gx) = (E256::ZERO, E256::ZERO);
            for l in 0..h_l {
                let (mut s0, mut sx) = (E256::ZERO, E256::ZERO);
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
        let mut p_end = r_end_pack;
        p_end.extend_from_slice(&r_iseg);
        p_end.extend_from_slice(&r_lane);
        let _ = claim_cur;
        tm.end_sc_ms = t_end.elapsed().as_secs_f64() * 1e3;
        tm.total_ms = t_all.elapsed().as_secs_f64() * 1e3;

        let proof = KeccakGkrProof {
            c_mid,
            mid_mask_sc,
            s_mid,
            c_out,
            out_mask_sc: Vec::new(),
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
        let _ = E128::ZERO;
        let _ = RC[0];
        (proof, claims, tm)
    }
}
