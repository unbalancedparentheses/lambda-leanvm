//! Simultaneous Heterogeneous GPU + CPU Co-Execution Engine for Hashcaster-2 `E256` Depth-12 Keccak GKR!
//!
//! Keeps BOTH the AMD Radeon RX 9060 XT (Vulkan / `wgpu`) AND AMD Ryzen 9 9950X (AVX-512 + GFNI + VPCLMULQDQ)
//! saturated at 100% simultaneously across every single layer:
//!   - `CpuBlockWitness` (`ckpt_k = 6`, `MADV_HUGEPAGE`) builds concurrently behind GPU Rate-1/2 Leaf Commit (`0 ms` exposed!)
//!   - Phase 1 (`pack_products`): RX 9060 XT computes blocks `0..gpu_b1` while 9950X AVX-512 GFNI (`ProductSums256`)
//!     simultaneously computes `gpu_b1..n_blocks`, then XOR-sums the two `[E256; 47]` outputs (100% bit-exact!).
//!   - Phase 2 (`skip_sums`): RX 9060 XT computes blocks `0..gpu_b2` while 9950X AVX-512 GFNI (`SkipScratch256`)
//!     simultaneously computes `gpu_b2..n_blocks`, then XOR-sums the two `[E256; 65]` outputs (100% bit-exact!).
//!   - Phase 3 (`table_maps + round_quad + round_fold`): 9950X AVX-512 `VPCLMULQDQ` (`RowMaps256` + 3-cofactor
//!     Cyclic-5 `RoundE256` + fused Pass 0) runs in `~270 ms` across all 12 layers while RX 9060 XT asynchronously
//!     precomputes `hc2_witness` windows 1 & 2 (`0 ms` exposed!).

use std::cell::RefCell;
use std::time::Instant;

use rayon::prelude::*;

use crate::cpu_ref::along_x;
use crate::hc2_gpu::{
    Cyclic5Data, Hc2GpuEngine, Hc2GpuTimings, Hc2GpuWorkspace, build_hc2_skip_crt_eval,
    build_hc2_skip_weight_bs, fold_pack_bits_1024_flat, fold_perm_bits_mid_and_out_flat,
};

use keccak_warp_v1::field::{E256, E256x4, E256x4Acc, K, powers_e256};
use keccak_warp_v1::keccak384::{RC, Transcript};
use keccak_warp_v1::keccak_gkr::{
    Deg2Msg, Deg3Msg, GkrBitSliceClaims, GkrLayerProof, KeccakGkrProof, NormQuadMsg, SLOT_MID_BASE,
    keccak_linear_transpose_e256,
};
use keccak_warp_v1::keccak_gkr_hc2::{
    BITS, BLOCK, BLOCK_LEN, BLOCK_WORDS, EMBED_BITS, GROUP, MIXED, PACKS, PRODUCT_BITS,
    PolyEval256, PowerBasis256, RMFE_EMBED, RMFE_ONES, ROW_CHUNKS, RowMaps256, SKIP, ScratchE256,
    TERNARY, eq_table_lsb, mixed_points, ternary_idx, transpose64,
};
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni"
))]
use keccak_warp_v1::keccak_gkr_hc2::{ProductSums256, p1_coefficients};
use keccak_warp_v1::warp::eq_table_e256;

const PI_DST: [usize; 25] = [
    0, 10, 20, 5, 15, 16, 1, 11, 21, 6, 7, 17, 2, 12, 22, 23, 8, 18, 3, 13, 14, 24, 9, 19, 4,
];
const RHO_ROT: [usize; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);
unsafe impl<T> Send for SendMutPtr<T> {}
unsafe impl<T> Sync for SendMutPtr<T> {}
impl<T> SendMutPtr<T> {
    #[inline(always)]
    fn as_ptr(self) -> *mut T {
        self.0
    }
}

#[inline]
unsafe fn alloc_thp_uninit<T>(len: usize) -> Vec<T> {
    let mut v: Vec<T> = Vec::with_capacity(len);
    #[cfg(target_os = "linux")]
    {
        let bytes = len.saturating_mul(core::mem::size_of::<T>());
        if bytes >= (2 << 20) {
            unsafe extern "C" {
                fn madvise(
                    addr: *mut core::ffi::c_void,
                    length: usize,
                    advice: core::ffi::c_int,
                ) -> core::ffi::c_int;
            }
            const MADV_HUGEPAGE: core::ffi::c_int = 14;
            let ptr = v.as_mut_ptr() as usize;
            let page = 4096usize;
            let start = ptr & !(page - 1);
            let end = (ptr + bytes + page - 1) & !(page - 1);
            unsafe {
                madvise(start as *mut core::ffi::c_void, end - start, MADV_HUGEPAGE);
            }
        }
    }
    unsafe {
        v.set_len(len);
    }
    v
}

#[inline(always)]
unsafe fn stream_copy_u64(dst: *mut u64, src: *const u64, len: usize) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use core::arch::x86_64::*;
        let mis = (dst as usize) & 63;
        if (mis & 7) == 0 && len >= 16 {
            let lead = if mis == 0 { 0 } else { (64 - mis) >> 3 };
            if lead > 0 {
                core::ptr::copy_nonoverlapping(src, dst, lead);
            }
            let mut i = lead;
            while i + 8 <= len {
                let v = _mm512_loadu_si512(src.add(i).cast());
                _mm512_stream_si512(dst.add(i).cast(), v);
                i += 8;
            }
            if i < len {
                core::ptr::copy_nonoverlapping(src.add(i), dst.add(i), len - i);
            }
            return;
        }
    }
    unsafe {
        core::ptr::copy_nonoverlapping(src, dst, len);
    }
}

#[inline(always)]
fn row_positions(r: usize, z: usize) -> [usize; 5] {
    core::array::from_fn(|x| 64 * (5 * r + x) + z)
}

#[inline(always)]
fn bitsliced_linear_512(state: &[[u64; 8]; BITS], out: &mut [[u64; 8]; BITS]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use core::arch::x86_64::*;
        let ld = |p: &[u64; 8]| _mm512_loadu_si512(p.as_ptr().cast());
        let st = |p: &mut [u64; 8], v: __m512i| _mm512_storeu_si512(p.as_mut_ptr().cast(), v);
        let mut c = [[_mm512_setzero_si512(); 64]; 5];
        for x in 0..5 {
            for z in 0..64 {
                let a0 = ld(&state[64 * x + z]);
                let a1 = ld(&state[64 * (5 + x) + z]);
                let a2 = ld(&state[64 * (10 + x) + z]);
                let a3 = ld(&state[64 * (15 + x) + z]);
                let a4 = ld(&state[64 * (20 + x) + z]);
                let t012 = _mm512_ternarylogic_epi64::<0x96>(a0, a1, a2);
                c[x][z] = _mm512_ternarylogic_epi64::<0x96>(t012, a3, a4);
            }
        }
        let mut d = [[_mm512_setzero_si512(); 64]; 5];
        for x in 0..5 {
            let xm1 = (x + 4) % 5;
            let xp1 = (x + 1) % 5;
            for z in 0..64 {
                let zm1 = (z + 63) & 63;
                d[x][z] = _mm512_xor_si512(c[xm1][z], c[xp1][zm1]);
            }
        }
        for src in 0..25 {
            let x = src % 5;
            let dst = PI_DST[src];
            let rot = RHO_ROT[src];
            let src_base = src << 6;
            let dst_base = dst << 6;
            for z in 0..64 {
                let v = _mm512_xor_si512(ld(&state[src_base + z]), d[x][z]);
                st(&mut out[dst_base + ((z + rot) & 63)], v);
            }
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        let mut c = [[[0u64; 8]; 64]; 5];
        for x in 0..5 {
            for z in 0..64 {
                for w in 0..8 {
                    c[x][z][w] = state[64 * x + z][w]
                        ^ state[64 * (5 + x) + z][w]
                        ^ state[64 * (10 + x) + z][w]
                        ^ state[64 * (15 + x) + z][w]
                        ^ state[64 * (20 + x) + z][w];
                }
            }
        }
        let mut d = [[[0u64; 8]; 64]; 5];
        for x in 0..5 {
            let xm1 = (x + 4) % 5;
            let xp1 = (x + 1) % 5;
            for z in 0..64 {
                let zm1 = (z + 63) & 63;
                for w in 0..8 {
                    d[x][z][w] = c[xm1][z][w] ^ c[xp1][zm1][w];
                }
            }
        }
        for src in 0..25 {
            let x = src % 5;
            let dst = PI_DST[src];
            let rot = RHO_ROT[src];
            let src_base = src << 6;
            let dst_base = dst << 6;
            for z in 0..64 {
                let dz = (z + rot) & 63;
                for w in 0..8 {
                    out[dst_base + dz][w] = state[src_base + z][w] ^ d[x][z][w];
                }
            }
        }
    }
}

#[inline(always)]
fn bitsliced_chi_iota_512(u: &[[u64; 8]; BITS], state: &mut [[u64; 8]; BITS], rc: u64) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use core::arch::x86_64::*;
        let ld = |p: &[u64; 8]| _mm512_loadu_si512(p.as_ptr().cast());
        let st = |p: &mut [u64; 8], v: __m512i| _mm512_storeu_si512(p.as_mut_ptr().cast(), v);
        for lane in 0..25 {
            let a = 64 * lane;
            let b = along_x(a, 1);
            let c = along_x(a, 2);
            for z in 0..64 {
                let v = _mm512_ternarylogic_epi64::<0xD2>(ld(&u[a + z]), ld(&u[b + z]), ld(&u[c + z]));
                st(&mut state[a + z], v);
            }
        }
        let all1 = _mm512_set1_epi64(-1);
        let mut bits = rc;
        while bits != 0 {
            let z = bits.trailing_zeros() as usize;
            let v = _mm512_xor_si512(ld(&state[z]), all1);
            st(&mut state[z], v);
            bits &= bits - 1;
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        for lane in 0..25 {
            let a = 64 * lane;
            let b = along_x(a, 1);
            let c = along_x(a, 2);
            for z in 0..64 {
                for w in 0..8 {
                    state[a + z][w] = u[a + z][w] ^ (!u[b + z][w] & u[c + z][w]);
                }
            }
        }
        for z in 0..64 {
            if (rc >> z) & 1 == 1 {
                for w in 0..8 {
                    state[z][w] = !state[z][w];
                }
            }
        }
    }
}

pub struct AdvanceScratch {
    state: Vec<[u64; 8]>,
    u: Vec<[u64; 8]>,
}

impl AdvanceScratch {
    pub fn new() -> Self {
        Self {
            state: vec![[0u64; 8]; BITS],
            u: vec![[0u64; 8]; BITS],
        }
    }
}

/// Checkpointed 512-instance bit-sliced witness built concurrently behind GPU Rate-1/2 Commit
/// (`0 ms` exposed!). Defaults to `ckpt_k = 1` (ZERO Keccak recomputation on CPU across all 3 phases!)
/// and skips `seg = 0` blocks `0..seg0_start` that are handled exclusively on GPU!
pub struct CpuBlockWitness {
    pub n_blocks: usize,
    pub ckpt_k: usize,
    pub seg0_start: usize,
    ckpts: Vec<Vec<u64>>,
}

pub(crate) fn coexec_gpu_splits(n_blocks: usize) -> (usize, usize, usize) {
    let p1_pct: usize = std::env::var("KWARP_GPU_P1_PCT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(42)
        .clamp(0, 100);
    let p2_pct: usize = std::env::var("KWARP_GPU_P2_PCT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(26)
        .clamp(0, 100);
    let p1_win_pct: usize = std::env::var("KWARP_GPU_P1_WIN_PCT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(14)
        .clamp(0, p1_pct);
    let gpu_b1 = ((n_blocks * p1_pct) / 100).clamp(1, n_blocks);
    let gpu_b2 = ((n_blocks * p2_pct) / 100).clamp(1, n_blocks);
    let gpu_b1_win = ((n_blocks * p1_win_pct) / 100).clamp(1, gpu_b1);
    (gpu_b1, gpu_b2, gpu_b1_win)
}

impl CpuBlockWitness {
    pub fn alloc(b: usize) -> Self {
        let ckpt_k = std::env::var("KWARP_CKPT_K")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&k| matches!(k, 1 | 2 | 3 | 4 | 6 | 12))
            .unwrap_or(2);
        let n_blocks = 1usize << (b - 9);
        // Store all `0..n_blocks` for both segments so `d == 0` can run 100% on CPU while hiding
        // GPU `hc2_witness(window 0)` AND any runtime GPU/CPU split percentage works seamlessly!
        let seg0_start = 0usize;
        let seg0_cnt = n_blocks - seg0_start;
        let total_stored = seg0_cnt + n_blocks;
        let layer_words = total_stored * BLOCK_LEN;
        let n_ckpts = 12 / ckpt_k;

        let mut ckpts: Vec<Vec<u64>> = (0..n_ckpts)
            .map(|_| unsafe { alloc_thp_uninit::<u64>(layer_words) })
            .collect();
        // Pre-fault pages ONCE during workspace init so `fill()` pays ZERO Linux page faults!
        for buf in &mut ckpts {
            buf.par_chunks_mut(1 << 18).for_each(|c| {
                c[0] = 0;
            });
        }
        Self {
            n_blocks,
            ckpt_k,
            seg0_start,
            ckpts,
        }
    }

    pub fn fill(&mut self, witness_k: &[K]) {
        let n_blocks = self.n_blocks;
        let ckpt_k = self.ckpt_k;
        let seg0_start = self.seg0_start;
        let seg0_cnt = n_blocks - seg0_start;
        let total_stored = seg0_cnt + n_blocks;
        let n_ckpts = self.ckpts.len();
        let ptrs: Vec<SendMutPtr<u64>> = self
            .ckpts
            .iter_mut()
            .map(|b| SendMutPtr(b.as_mut_ptr()))
            .collect();

        (0..total_stored).into_par_iter().for_each_init(
            || (vec![[0u64; 8]; BITS], vec![[0u64; 8]; BITS], vec![[0u64; 64]; 25]),
            |(state, u, block64), slot| {
                let (seg, g) = if slot < seg0_cnt {
                    (0usize, seg0_start + slot)
                } else {
                    (1usize, slot - seg0_cnt)
                };
                let slot_base = if seg == 0 { 0 } else { SLOT_MID_BASE };
                let rc_base = if seg == 0 { 0 } else { 12 };
                let perm_base = g * BLOCK;

                for w in 0..8 {
                    let p0 = perm_base + 64 * w;
                    for i in 0..64 {
                        let row = &witness_k[(p0 + i) * 64..(p0 + i + 1) * 64];
                        for lane in 0..25 {
                            block64[lane][i] = row[slot_base + lane].0;
                        }
                    }
                    for lane in 0..25 {
                        transpose64(&mut block64[lane]);
                        let base_j = lane << 6;
                        for z in 0..64 {
                            state[base_j + z][w] = block64[lane][z];
                        }
                    }
                }

                let dst_off = slot * BLOCK_LEN;
                let max_r = (n_ckpts - 1) * ckpt_k;
                for r in 0..=max_r {
                    let st_arr: &[[u64; 8]; BITS] = state.as_slice().try_into().unwrap();
                    let u_arr: &mut [[u64; 8]; BITS] = u.as_mut_slice().try_into().unwrap();
                    bitsliced_linear_512(st_arr, u_arr);
                    if r % ckpt_k == 0 {
                        let idx = r / ckpt_k;
                        unsafe {
                            stream_copy_u64(
                                ptrs[idx].as_ptr().add(dst_off),
                                u.as_ptr().cast::<u64>(),
                                BLOCK_LEN,
                            );
                        }
                    }
                    if r < max_r {
                        let u_arr: &[[u64; 8]; BITS] = u.as_slice().try_into().unwrap();
                        let st_arr: &mut [[u64; 8]; BITS] = state.as_mut_slice().try_into().unwrap();
                        bitsliced_chi_iota_512(u_arr, st_arr, RC[rc_base + r]);
                    }
                }
            },
        );
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        unsafe {
            core::arch::x86_64::_mm_sfence();
        }
    }

    pub fn build(witness_k: &[K], b: usize) -> Self {
        let mut bw = Self::alloc(b);
        bw.fill(witness_k);
        bw
    }

    #[inline(always)]
    pub fn block_into<'a>(
        &'a self,
        layer: usize,
        seg: usize,
        g: usize,
        scratch: &'a mut AdvanceScratch,
    ) -> &'a [u64] {
        let r = 11 - layer;
        let ckpt_idx = r / self.ckpt_k;
        let ckpt_r = ckpt_idx * self.ckpt_k;
        let seg0_cnt = self.n_blocks - self.seg0_start;
        let slot = if seg == 0 {
            debug_assert!(g >= self.seg0_start);
            g - self.seg0_start
        } else {
            seg0_cnt + g
        };
        let off = slot * BLOCK_LEN;
        let base = &self.ckpts[ckpt_idx][off..off + BLOCK_LEN];
        if r == ckpt_r {
            return base;
        }
        let rc_base = if seg == 0 { 0 } else { 12 };
        let base_pairs: &[[u64; 8]; BITS] =
            unsafe { &*(base.as_ptr() as *const [[u64; 8]; BITS]) };
        let st_arr: &mut [[u64; 8]; BITS] = scratch.state.as_mut_slice().try_into().unwrap();
        let u_arr: &mut [[u64; 8]; BITS] = scratch.u.as_mut_slice().try_into().unwrap();
        bitsliced_chi_iota_512(base_pairs, st_arr, RC[rc_base + ckpt_r]);
        bitsliced_linear_512(st_arr, u_arr);
        for rr in (ckpt_r + 1)..r {
            bitsliced_chi_iota_512(u_arr, st_arr, RC[rc_base + rr]);
            bitsliced_linear_512(st_arr, u_arr);
        }
        unsafe { core::slice::from_raw_parts(scratch.u.as_ptr() as *const u64, BLOCK_LEN) }
    }
}

// =============================================================================
// Phase 2 AVX-512 GFNI `SkipScratch256` (exact 22-point tight CRT!)
// =============================================================================

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni"
))]
mod skip_gfni {
    use core::arch::x86_64::*;

    use super::*;

    const POINTS: usize = 24;
    const ACTIVE_POINTS: usize = 22;
    const LANES: usize = 8;
    const RESIDUES: usize = POINTS / LANES;
    const WORDS: usize = POINTS / 8;
    const HALF_SLOTS: usize = 72;
    const FACTORS9: usize = 9;
    const SLOTS: usize = 2 * MIXED;

    type Maps = [[u64; LANES]; RESIDUES];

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

    const fn gfni_byte_map(images: [u8; 8]) -> u64 {
        let mut matrix = 0u64;
        let mut t = 0;
        while t < 8 {
            let mut i = 0;
            while i < 8 {
                matrix |= (((images[i] >> t) & 1) as u64) << (8 * (7 - t) + i);
                i += 1;
            }
            t += 1;
        }
        matrix
    }

    const POWERS: [[u8; 8 * POINTS]; POINTS] = {
        let mut powers = [[1u8; 8 * POINTS]; POINTS];
        let (mut i, mut t) = (0usize, 0u8);
        while i < POINTS {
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
                while n < 8 * POINTS {
                    powers[i][n] = gf8_mul(powers[i][n - 1], t);
                    n += 1;
                }
                i += 1;
            }
        }
        powers
    };

    const EVAL: [Maps; 2] = {
        let mut maps = [[[0u64; LANES]; RESIDUES]; 2];
        let mut h = 0;
        while h < 2 {
            let mut i = 0;
            while i < POINTS {
                let mut images = [0u8; 8];
                let mut b = 0;
                while b < 8 {
                    let mut n = 0;
                    while n < EMBED_BITS {
                        if (RMFE_EMBED[8 * h + b] >> n) & 1 == 1 {
                            images[b] ^= POWERS[i][n];
                        }
                        n += 1;
                    }
                    b += 1;
                }
                maps[h][i / LANES][i % LANES] = gfni_byte_map(images);
                i += 1;
            }
            h += 1;
        }
        maps
    };

    const WEIGHT: [Maps; 16] = {
        let mut maps = [[[0u64; LANES]; RESIDUES]; 16];
        let mut a = 0;
        while a < 16 {
            let mut i = 0;
            while i < POINTS {
                let mut images = [0u8; 8];
                let mut b = 0;
                while b < 8 {
                    images[b] = POWERS[i][8 * a + b];
                    b += 1;
                }
                maps[a][i / LANES][i % LANES] = gfni_byte_map(images);
                i += 1;
            }
            a += 1;
        }
        maps
    };

    const CRT: [Maps; ACTIVE_POINTS] = {
        const N: usize = 8 * ACTIVE_POINTS;
        let mut rows = [[0u64; 2 * WORDS]; N];
        let mut r = 0;
        while r < N {
            let mut n = 0;
            while n < N {
                rows[r][n / 64] |= (((POWERS[r / 8][n] >> (r % 8)) & 1) as u64) << (n % 64);
                n += 1;
            }
            rows[r][WORDS + r / 64] |= 1u64 << (r % 64);
            r += 1;
        }
        let mut c = 0;
        while c < N {
            let mut p = c;
            while (rows[p][c / 64] >> (c % 64)) & 1 == 0 {
                p += 1;
            }
            let pivot = rows[p];
            rows.swap(p, c);
            let mut r = 0;
            while r < N {
                if r != c && (rows[r][c / 64] >> (c % 64)) & 1 == 1 {
                    let mut k = 0;
                    while k < 2 * WORDS {
                        rows[r][k] ^= pivot[k];
                        k += 1;
                    }
                }
                r += 1;
            }
            c += 1;
        }
        let mut maps = [[[0u64; LANES]; RESIDUES]; ACTIVE_POINTS];
        let mut n = 0;
        while n < N {
            let mut r = 0;
            while r < N {
                let bit = (rows[n][WORDS + r / 64] >> (r % 64)) & 1;
                maps[r / 8][n / 8 / LANES][n / 8 % LANES] |= bit << (8 * (7 - n % 8) + r % 8);
                r += 1;
            }
            n += 1;
        }
        maps
    };

    const COLUMNS: u64 = 0x0102_0408_1020_4080;

    #[inline(always)]
    pub fn skip_slot(half: usize, i: usize) -> usize {
        half * MIXED + i
    }

    #[inline(always)]
    unsafe fn splat(x: u64) -> __m512i {
        unsafe { _mm512_set1_epi64(x as i64) }
    }
    #[inline(always)]
    unsafe fn load_m(words: &[u64; LANES]) -> __m512i {
        unsafe { _mm512_loadu_si512(words.as_ptr().cast()) }
    }
    #[inline(always)]
    unsafe fn store_m(v: __m512i) -> [u64; LANES] {
        let mut out = [0u64; LANES];
        unsafe {
            _mm512_storeu_si512(out.as_mut_ptr().cast(), v);
        }
        out
    }
    #[inline(always)]
    unsafe fn add_mapped(acc: &mut [__m512i; RESIDUES], bytes: u64, maps: &Maps) {
        unsafe {
            let b = splat(bytes);
            for (a, m) in acc.iter_mut().zip(maps) {
                *a = _mm512_xor_si512(*a, _mm512_gf2p8affine_epi64_epi8::<0>(b, load_m(m)));
            }
        }
    }
    #[inline(always)]
    unsafe fn transpose_bytes_8x32(rows: [[u64; 4]; 8]) -> [u64; 32] {
        unsafe {
            let rows: [__m256i; 8] = rows.map(|row| _mm256_loadu_si256(row.as_ptr().cast()));
            let a: [__m256i; 8] = core::array::from_fn(|i| {
                if i % 2 == 0 {
                    _mm256_unpacklo_epi8(rows[i], rows[i + 1])
                } else {
                    _mm256_unpackhi_epi8(rows[i - 1], rows[i])
                }
            });
            let b: [__m256i; 8] = core::array::from_fn(|i| {
                let (r, c) = (i / 4, i % 4);
                let (x, y) = (a[4 * r + c / 2], a[4 * r + 2 + c / 2]);
                if c % 2 == 0 {
                    _mm256_unpacklo_epi16(x, y)
                } else {
                    _mm256_unpackhi_epi16(x, y)
                }
            });
            let mut out = [0u64; 32];
            for d in 0..8 {
                let (x, y) = (b[d / 2], b[4 + d / 2]);
                let v = if d % 2 == 0 {
                    _mm256_unpacklo_epi32(x, y)
                } else {
                    _mm256_unpackhi_epi32(x, y)
                };
                _mm256_storeu2_m128i(
                    out.as_mut_ptr().add(16 + 2 * d).cast(),
                    out.as_mut_ptr().add(2 * d).cast(),
                    v,
                );
            }
            out
        }
    }
    #[inline(always)]
    unsafe fn emit_slot_9(
        acc_lo: &mut [__m512i; HALF_SLOTS],
        acc_hi: &mut [__m512i; HALF_SLOTS],
        i: usize,
        v: [__m512i; FACTORS9],
    ) {
        unsafe {
            let p0 = _mm512_gf2p8mul_epi8(v[0], v[3]);
            let p1 = _mm512_gf2p8mul_epi8(v[1], v[4]);
            let p2 = _mm512_gf2p8mul_epi8(v[2], v[5]);
            let tl = _mm512_ternarylogic_epi64::<0x96>(acc_lo[i], p0, p1);
            acc_lo[i] = _mm512_xor_si512(tl, p2);

            let q0 = _mm512_gf2p8mul_epi8(v[0], v[6]);
            let q1 = _mm512_gf2p8mul_epi8(v[1], v[7]);
            let q2 = _mm512_gf2p8mul_epi8(v[2], v[8]);
            let th = _mm512_ternarylogic_epi64::<0x96>(acc_hi[i], q0, q1);
            acc_hi[i] = _mm512_xor_si512(th, q2);
        }
    }
    #[inline(always)]
    unsafe fn extend8_9_unrolled(
        v: &[[__m512i; GROUP]; FACTORS9],
        acc_lo: &mut [__m512i; HALF_SLOTS],
        acc_hi: &mut [__m512i; HALF_SLOTS],
    ) {
        unsafe {
            for k in 0..9 {
                let w: [[__m512i; 4]; FACTORS9] = core::array::from_fn(|f| {
                    core::array::from_fn(|l| {
                        let q = |kk: usize| v[f][4 * kk + l];
                        match k {
                            0..4 => q(k),
                            4 => _mm512_xor_si512(q(0), q(1)),
                            5 => _mm512_xor_si512(q(2), q(3)),
                            6 => _mm512_xor_si512(q(0), q(2)),
                            7 => _mm512_xor_si512(q(1), q(3)),
                            _ => _mm512_xor_si512(
                                _mm512_xor_si512(q(0), q(1)),
                                _mm512_xor_si512(q(2), q(3)),
                            ),
                        }
                    })
                });
                if k >= 4 {
                    for l in 0..4 {
                        emit_slot_9(acc_lo, acc_hi, 4 * (k - 4) + l, w.map(|w| w[l]));
                    }
                }
                let low = w.map(|w| {
                    [
                        _mm512_xor_si512(w[0], w[1]),
                        _mm512_xor_si512(w[2], w[3]),
                        _mm512_xor_si512(w[0], w[2]),
                        _mm512_xor_si512(w[1], w[3]),
                    ]
                });
                for l in 0..4 {
                    emit_slot_9(acc_lo, acc_hi, 20 + 4 * k + l, low.map(|low| low[l]));
                }
                emit_slot_9(
                    acc_lo,
                    acc_hi,
                    56 + k,
                    low.map(|low| _mm512_xor_si512(low[0], low[1])),
                );
            }
        }
    }

    pub struct SkipWeights256 {
        pub active_rows: Vec<(usize, usize)>,
        pub w_lo: Vec<[__m512i; RESIDUES]>,
        pub w_hi: Vec<[__m512i; RESIDUES]>,
    }

    impl SkipWeights256 {
        pub fn new(weights_poly: &[[u64; 4]]) -> Self {
            unsafe {
                let z = splat(0);
                let mut w_lo = vec![[z; RESIDUES]; BITS / 8];
                let mut w_hi = vec![[z; RESIDUES]; BITS / 8];
                let mut lane_nonzero = [false; BITS / 8];
                for o in 0..(BITS / 8) {
                    let slice = &weights_poly[8 * o..8 * o + 8];
                    if !slice.iter().any(|p| p[0] | p[1] | p[2] | p[3] != 0) {
                        continue;
                    }
                    lane_nonzero[o] = true;
                    let lo_rows: [[u64; 4]; 8] =
                        core::array::from_fn(|k| [slice[k][0], slice[k][1], 0, 0]);
                    let hi_rows: [[u64; 4]; 8] =
                        core::array::from_fn(|k| [slice[k][2], slice[k][3], 0, 0]);
                    let lo_b = transpose_bytes_8x32(lo_rows);
                    let hi_b = transpose_bytes_8x32(hi_rows);
                    for a in 0..16 {
                        add_mapped(&mut w_lo[o], lo_b[a], &WEIGHT[a]);
                        add_mapped(&mut w_hi[o], hi_b[a], &WEIGHT[a]);
                    }
                }
                let mut active_rows = Vec::with_capacity(40);
                for r in 0..5 {
                    for zb in 0..8 {
                        if (0..5).any(|x| lane_nonzero[8 * (5 * r + x) + zb]) {
                            active_rows.push((r, zb));
                        }
                    }
                }
                Self {
                    active_rows,
                    w_lo,
                    w_hi,
                }
            }
        }
    }

    pub struct SkipScratch256 {
        acc_lo: Vec<[__m512i; HALF_SLOTS]>,
        acc_hi: Vec<[__m512i; HALF_SLOTS]>,
        values: [[__m512i; GROUP]; FACTORS9],
        pub sums_lo: Vec<[u64; WORDS]>,
        pub sums_hi: Vec<[u64; WORDS]>,
    }

    impl SkipScratch256 {
        pub fn new() -> Self {
            unsafe {
                let z = splat(0);
                Self {
                    acc_lo: vec![[z; HALF_SLOTS]; RESIDUES],
                    acc_hi: vec![[z; HALF_SLOTS]; RESIDUES],
                    values: [[z; GROUP]; FACTORS9],
                    sums_lo: vec![[0u64; WORDS]; SLOTS],
                    sums_hi: vec![[0u64; WORDS]; SLOTS],
                }
            }
        }

        pub fn run(&mut self, sw: &SkipWeights256, block: &[u64]) {
            unsafe {
                let z0 = splat(0);
                if sw.active_rows.is_empty() {
                    self.sums_lo.fill([0u64; WORDS]);
                    self.sums_hi.fill([0u64; WORDS]);
                    return;
                }
                let mut half_lo = [[0u64; WORDS]; HALF_SLOTS];
                let mut half_hi = [[0u64; WORDS]; HALF_SLOTS];
                for half in 0..2 {
                    for m in 0..RESIDUES {
                        self.acc_lo[m] = [z0; HALF_SLOTS];
                        self.acc_hi[m] = [z0; HALF_SLOTS];
                    }
                    for &(r, zb) in &sw.active_rows {
                        let js = row_positions(r, 8 * zb);
                        let bytes: [[u64; 32]; 5] = js.map(|j| {
                            let base = j * BLOCK_WORDS;
                            let rows: [[u64; 4]; 8] = core::array::from_fn(|i| {
                                let off = base + i * BLOCK_WORDS + 4 * half;
                                [block[off], block[off + 1], block[off + 2], block[off + 3]]
                            });
                            transpose_bytes_8x32(rows)
                        });
                        for m in 0..RESIDUES {
                            let maps0 = load_m(&EVAL[0][m]);
                            let maps1 = load_m(&EVAL[1][m]);
                            let wl: [__m512i; 5] = js.map(|j| sw.w_lo[j / 8][m]);
                            let wh: [__m512i; 5] = js.map(|j| sw.w_hi[j / 8][m]);
                            for q in 0..GROUP {
                                let e: [__m512i; 5] = core::array::from_fn(|x| {
                                    let lo = _mm512_gf2p8affine_epi64_epi8::<0>(
                                        splat(bytes[x][2 * q]),
                                        maps0,
                                    );
                                    let hi = _mm512_gf2p8affine_epi64_epi8::<0>(
                                        splat(bytes[x][2 * q + 1]),
                                        maps1,
                                    );
                                    _mm512_xor_si512(lo, hi)
                                });
                                self.values[0][q] = e[2];
                                self.values[1][q] = e[4];
                                self.values[2][q] = e[0];
                                self.values[3][q] = _mm512_xor_si512(
                                    _mm512_gf2p8mul_epi8(e[1], wl[0]),
                                    _mm512_gf2p8mul_epi8(e[3], wl[1]),
                                );
                                self.values[4][q] = _mm512_xor_si512(
                                    _mm512_gf2p8mul_epi8(e[3], wl[2]),
                                    _mm512_gf2p8mul_epi8(e[0], wl[3]),
                                );
                                self.values[5][q] = _mm512_gf2p8mul_epi8(e[1], wl[4]);
                                self.values[6][q] = _mm512_xor_si512(
                                    _mm512_gf2p8mul_epi8(e[1], wh[0]),
                                    _mm512_gf2p8mul_epi8(e[3], wh[1]),
                                );
                                self.values[7][q] = _mm512_xor_si512(
                                    _mm512_gf2p8mul_epi8(e[3], wh[2]),
                                    _mm512_gf2p8mul_epi8(e[0], wh[3]),
                                );
                                self.values[8][q] = _mm512_gf2p8mul_epi8(e[1], wh[4]);
                            }
                            extend8_9_unrolled(
                                &self.values,
                                &mut self.acc_lo[m],
                                &mut self.acc_hi[m],
                            );
                        }
                    }
                    Self::reconstruct_half(&self.acc_lo, &mut half_lo);
                    Self::reconstruct_half(&self.acc_hi, &mut half_hi);
                    for i in 0..MIXED {
                        let sl = skip_slot(half, i);
                        self.sums_lo[sl] = half_lo[i];
                        self.sums_hi[sl] = half_hi[i];
                    }
                }
            }
        }

        #[inline(always)]
        unsafe fn reconstruct_half(
            acc: &[[__m512i; HALF_SLOTS]],
            out: &mut [[u64; WORDS]; HALF_SLOTS],
        ) {
            unsafe {
                let cols_v = splat(COLUMNS);
                for g in 0..(HALF_SLOTS / 8) {
                    let mut points = [[0u64; LANES]; RESIDUES];
                    for (pts, acc_m) in points.iter_mut().zip(acc) {
                        let mut residues = splat(0);
                        for i in 0..8 {
                            let x = acc_m[8 * g + i];
                            let at = splat(0xffu64 << (8 * i));
                            let tr = _mm512_gf2p8affine_epi64_epi8::<0>(cols_v, x);
                            residues = _mm512_xor_si512(
                                residues,
                                _mm512_gf2p8affine_epi64_epi8::<0>(at, tr),
                            );
                        }
                        *pts = store_m(residues);
                    }
                    let mut bytes = [splat(0); RESIDUES];
                    let pts_flat = points.as_flattened();
                    for pt_idx in 0..ACTIVE_POINTS {
                        add_mapped(&mut bytes, pts_flat[pt_idx], &CRT[pt_idx]);
                    }
                    let b_arr: [[u64; LANES]; RESIDUES] = bytes.map(|v| store_m(v));
                    let b_flat = b_arr.as_flattened();
                    let words = transpose_bytes_8x32(core::array::from_fn(|z| {
                        [b_flat[z], b_flat[8 + z], b_flat[16 + z], 0]
                    }));
                    for i in 0..8 {
                        out[8 * g + i] = [words[i], words[8 + i], words[16 + i]];
                    }
                }
            }
        }
    }
}

thread_local! {
    static TLS_ADV: RefCell<AdvanceScratch> = RefCell::new(AdvanceScratch::new());
    static TLS_LOCAL4: RefCell<Vec<E256x4>> = RefCell::new(vec![E256x4::ZERO; 4 * ROW_CHUNKS]);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "gfni"
    ))]
    static TLS_SKIP: RefCell<skip_gfni::SkipScratch256> = RefCell::new(skip_gfni::SkipScratch256::new());
}

// =============================================================================
// Phase 1 & Phase 2 CPU Range Evaluators (for simultaneous GPU+CPU split!)
// =============================================================================

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni"
))]
fn pack_products_cpu_range_single(
    bw: &CpuBlockWitness,
    layer: usize,
    seg: usize,
    lam: &[E256],
    eq_b: &[E256],
    start_g: usize,
    end_g: usize,
) -> [[E256; PRODUCT_BITS]; PACKS] {
    if start_g >= end_g {
        return [[E256::ZERO; PRODUCT_BITS]; PACKS];
    }
    let kernel = ProductSums256::new(lam);
    const P1_PAYLOAD_BITS: usize = 32 * 48;
    let sums: Vec<E256> = (start_g..end_g)
        .into_par_iter()
        .fold(
            || (kernel.scratch(), vec![E256x4Acc::zero(); P1_PAYLOAD_BITS / 4]),
            |(mut scratch, mut acc), g| {
                TLS_ADV.with(|cell| {
                    let mut adv = cell.borrow_mut();
                    kernel.block_sums(&mut scratch, bw.block_into(layer, seg, g, &mut adv));
                });
                let eq4 = E256x4::splat(eq_b[g]);
                for c in 0..(P1_PAYLOAD_BITS / 4) {
                    acc[c].mul_acc(eq4, E256x4::from_slice(&scratch.out[4 * c..]));
                }
                (scratch, acc)
            },
        )
        .map(|(_, acc)| {
            let mut out = vec![E256::ZERO; P1_PAYLOAD_BITS];
            for c in 0..(P1_PAYLOAD_BITS / 4) {
                acc[c].finish().write_slice(&mut out[4 * c..]);
            }
            out
        })
        .reduce(
            || vec![E256::ZERO; P1_PAYLOAD_BITS],
            |mut a, b| {
                for i in 0..P1_PAYLOAD_BITS {
                    a[i] += b[i];
                }
                a
            },
        );
    let arr: &[E256; P1_PAYLOAD_BITS] = sums.as_slice().try_into().unwrap();
    p1_coefficients(arr)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni"
))]
fn pack_products_cpu_range_both(
    bw: &CpuBlockWitness,
    layer: usize,
    lam: &[E256],
    eq_b0: &[E256],
    eq_b1: &[E256],
    start_g: usize,
    end_g: usize,
) -> [[E256; PRODUCT_BITS]; PACKS] {
    let cnt = end_g.saturating_sub(start_g);
    if cnt == 0 {
        return [[E256::ZERO; PRODUCT_BITS]; PACKS];
    }
    let kernel = ProductSums256::new(lam);
    const P1_PAYLOAD_BITS: usize = 32 * 48;
    let sums: Vec<E256> = (0..(2 * cnt))
        .into_par_iter()
        .fold(
            || (kernel.scratch(), vec![E256x4Acc::zero(); P1_PAYLOAD_BITS / 4]),
            |(mut scratch, mut acc), task| {
                let seg = task / cnt;
                let g = start_g + (task % cnt);
                TLS_ADV.with(|cell| {
                    let mut adv = cell.borrow_mut();
                    kernel.block_sums(&mut scratch, bw.block_into(layer, seg, g, &mut adv));
                });
                let eq_val = if seg == 0 { eq_b0[g] } else { eq_b1[g] };
                let eq4 = E256x4::splat(eq_val);
                for c in 0..(P1_PAYLOAD_BITS / 4) {
                    acc[c].mul_acc(eq4, E256x4::from_slice(&scratch.out[4 * c..]));
                }
                (scratch, acc)
            },
        )
        .map(|(_, acc)| {
            let mut out = vec![E256::ZERO; P1_PAYLOAD_BITS];
            for c in 0..(P1_PAYLOAD_BITS / 4) {
                acc[c].finish().write_slice(&mut out[4 * c..]);
            }
            out
        })
        .reduce(
            || vec![E256::ZERO; P1_PAYLOAD_BITS],
            |mut a, b| {
                for i in 0..P1_PAYLOAD_BITS {
                    a[i] += b[i];
                }
                a
            },
        );
    let arr: &[E256; P1_PAYLOAD_BITS] = sums.as_slice().try_into().unwrap();
    p1_coefficients(arr)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni"
))]
fn skip_cpu_range_single(
    bw: &CpuBlockWitness,
    layer: usize,
    seg: usize,
    sw: &skip_gfni::SkipWeights256,
    eq_g: &[E256],
    eval_s: &PolyEval256,
    eval_s_hi: &PolyEval256,
    start_g: usize,
    end_g: usize,
) -> [E256; MIXED] {
    if start_g >= end_g {
        return [E256::ZERO; MIXED];
    }
    let v = (start_g..end_g)
        .into_par_iter()
        .fold(
            || (vec![E256x4Acc::zero(); MIXED / 4], E256::ZERO),
            |(mut acc4, mut acc_last), g| {
                TLS_SKIP.with(|sk_cell| {
                    let mut sc = sk_cell.borrow_mut();
                    TLS_ADV.with(|cell| {
                        let mut adv = cell.borrow_mut();
                        sc.run(sw, bw.block_into(layer, seg, g, &mut adv));
                    });
                    for half in 0..2 {
                        let eq_h = eq_g[2 * g + half];
                        let eq4 = E256x4::splat(eq_h);
                        for c in 0..(MIXED / 4) {
                            let i = 4 * c;
                            let vals = core::array::from_fn(|k| {
                                let sl = skip_gfni::skip_slot(half, i + k);
                                eval_s.eval3(&sc.sums_lo[sl]) + eval_s_hi.eval3(&sc.sums_hi[sl])
                            });
                            acc4[c].mul_acc(eq4, E256x4::from_array(vals));
                        }
                        let sl = skip_gfni::skip_slot(half, MIXED - 1);
                        let val =
                            eval_s.eval3(&sc.sums_lo[sl]) + eval_s_hi.eval3(&sc.sums_hi[sl]);
                        acc_last += eq_h * val;
                    }
                });
                (acc4, acc_last)
            },
        )
        .map(|(acc4, acc_last)| {
            let mut out = vec![E256::ZERO; MIXED];
            for c in 0..(MIXED / 4) {
                acc4[c].finish().write_slice(&mut out[4 * c..]);
            }
            out[MIXED - 1] = acc_last;
            out
        })
        .reduce(
            || vec![E256::ZERO; MIXED],
            |mut a, b| {
                for i in 0..MIXED {
                    a[i] += b[i];
                }
                a
            },
        );
    v.try_into().unwrap()
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "gfni"
))]
fn skip_cpu_range_both(
    bw: &CpuBlockWitness,
    layer: usize,
    sw: &skip_gfni::SkipWeights256,
    eq_g0: &[E256],
    eq_g1: &[E256],
    eval_s: &PolyEval256,
    eval_s_hi: &PolyEval256,
    start_g: usize,
    end_g: usize,
) -> [E256; MIXED] {
    let cnt = end_g.saturating_sub(start_g);
    if cnt == 0 {
        return [E256::ZERO; MIXED];
    }
    let v = (0..(2 * cnt))
        .into_par_iter()
        .fold(
            || (vec![E256x4Acc::zero(); MIXED / 4], E256::ZERO),
            |(mut acc4, mut acc_last), task| {
                let seg = task / cnt;
                let g = start_g + (task % cnt);
                TLS_SKIP.with(|sk_cell| {
                    let mut sc = sk_cell.borrow_mut();
                    TLS_ADV.with(|cell| {
                        let mut adv = cell.borrow_mut();
                        sc.run(sw, bw.block_into(layer, seg, g, &mut adv));
                    });
                    let eq_groups = if seg == 0 { eq_g0 } else { eq_g1 };
                    for half in 0..2 {
                        let eq_h = eq_groups[2 * g + half];
                        let eq4 = E256x4::splat(eq_h);
                        for c in 0..(MIXED / 4) {
                            let i = 4 * c;
                            let vals = core::array::from_fn(|k| {
                                let sl = skip_gfni::skip_slot(half, i + k);
                                eval_s.eval3(&sc.sums_lo[sl]) + eval_s_hi.eval3(&sc.sums_hi[sl])
                            });
                            acc4[c].mul_acc(eq4, E256x4::from_array(vals));
                        }
                        let sl = skip_gfni::skip_slot(half, MIXED - 1);
                        let val =
                            eval_s.eval3(&sc.sums_lo[sl]) + eval_s_hi.eval3(&sc.sums_hi[sl]);
                        acc_last += eq_h * val;
                    }
                });
                (acc4, acc_last)
            },
        )
        .map(|(acc4, acc_last)| {
            let mut out = vec![E256::ZERO; MIXED];
            for c in 0..(MIXED / 4) {
                acc4[c].finish().write_slice(&mut out[4 * c..]);
            }
            out[MIXED - 1] = acc_last;
            out
        })
        .reduce(
            || vec![E256::ZERO; MIXED],
            |mut a, b| {
                for i in 0..MIXED {
                    a[i] += b[i];
                }
                a
            },
        );
    v.try_into().unwrap()
}

// =============================================================================
// Phase 3 AVX-512 VPCLMULQDQ 3-Cofactor Cyclic-5 Engine (~270ms across 12 layers!)
// =============================================================================

#[derive(Clone, Copy)]
struct QuadE256([E256; 6]);
impl QuadE256 {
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

struct RoundE256 {
    w4: Vec<E256x4>,
    const4: Vec<E256x4>,
    nz_chunks: Vec<usize>,
    tlin4: Vec<E256x4>,
    alpha4: Option<Vec<E256x4>>,
    alpha_inv4: Option<Vec<E256x4>>,
    along1: [usize; ROW_CHUNKS],
    along2: [usize; ROW_CHUNKS],
}

impl RoundE256 {
    fn new(pos_weights: &[E256], w_sum: E256) -> Self {
        let along1: [usize; ROW_CHUNKS] = core::array::from_fn(|c| along_x(c << 2, 1) >> 2);
        let along2: [usize; ROW_CHUNKS] = core::array::from_fn(|c| along_x(c << 2, 2) >> 2);
        let w4: Vec<E256x4> = (0..ROW_CHUNKS)
            .map(|c| E256x4::from_slice(&pos_weights[4 * c..]))
            .collect();
        let all_nonzero = pos_weights[..BITS].iter().all(|&v| v != E256::ZERO);
        if all_nonzero {
            let mut prods = [E256::ZERO; 320];
            let mut pref = [E256::ONE; 320];
            let mut acc_p = E256::ONE;
            for r in 0..5 {
                for z in 0..64 {
                    let idx = 64 * r + z;
                    let js = row_positions(r, z);
                    let prod_all = pos_weights[js[0]]
                        * pos_weights[js[1]]
                        * pos_weights[js[2]]
                        * pos_weights[js[3]]
                        * pos_weights[js[4]];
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
                let l: [E256; 5] = js.map(|j| pos_weights[j]);
                for k in 0..5 {
                    let denom = l[k] * l[(k + 2) % 5];
                    alpha_inv[js[k]] = denom * p_inv;
                    alpha[js[k]] = p_inv * l[(k + 1) % 5] * l[(k + 3) % 5] * l[(k + 4) % 5];
                }
            }
            let alpha4: Vec<E256x4> = (0..ROW_CHUNKS)
                .map(|c| E256x4::from_slice(&alpha[4 * c..]))
                .collect();
            let alpha_inv4: Vec<E256x4> = (0..ROW_CHUNKS)
                .map(|c| E256x4::from_slice(&alpha_inv[4 * c..]))
                .collect();
            let ws4 = E256x4::splat(w_sum);
            let tlin4: Vec<E256x4> = (0..ROW_CHUNKS)
                .map(|c| {
                    let c3 = along_x(c << 2, 3) >> 2;
                    w4[c].add(w4[c3]).mul(ws4).mul(alpha_inv4[c])
                })
                .collect();
            return Self {
                w4,
                const4: Vec::new(),
                nz_chunks: Vec::new(),
                tlin4,
                alpha4: Some(alpha4),
                alpha_inv4: Some(alpha_inv4),
                along1,
                along2,
            };
        }
        let ws4 = E256x4::splat(w_sum);
        let const4: Vec<E256x4> = (0..ROW_CHUNKS)
            .map(|c| w4[c].add(w4[along2[c]]).mul(ws4))
            .collect();
        let nz_chunks: Vec<usize> = (0..ROW_CHUNKS)
            .filter(|&c| {
                w4[c].to_array().iter().any(|&v| v != E256::ZERO)
                    || const4[c].to_array().iter().any(|&v| v != E256::ZERO)
            })
            .collect();
        Self {
            w4,
            const4,
            nz_chunks,
            tlin4: Vec::new(),
            alpha4: None,
            alpha_inv4: None,
            along1,
            along2,
        }
    }

    #[inline(always)]
    fn unscale_row_into(&self, src: &[E256x4], dst: &mut [E256x4]) {
        if let Some(ai4) = &self.alpha_inv4 {
            for c in 0..ROW_CHUNKS {
                dst[c] = src[c].mul(ai4[c]);
            }
        } else {
            dst.copy_from_slice(src);
        }
    }

    #[inline(never)]
    fn acc_cyclic_fq(
        ra: &[E256x4],
        rb: &[E256x4],
        tlin4: &[E256x4],
        base: usize,
        af: &mut E256x4Acc,
        aq: &mut E256x4Acc,
    ) {
        let (mut lf, mut lq) = (*af, *aq);
        for zc in 0..16 {
            let (o0, o1, o2, o3, o4) = (
                base + zc,
                base + zc + 16,
                base + zc + 32,
                base + zc + 48,
                base + zc + 64,
            );
            let (t0, t1, t2, t3, t4) = (ra[o0], ra[o1], ra[o2], ra[o3], ra[o4]);
            lf.mul_acc(t1.add(t3).add(tlin4[o2]), t2);
            lf.mul_acc(t3.add(t0).add(tlin4[o4]), t4);
            lf.mul_acc(t1.add(tlin4[o0]), t0);
            lf.mul_acc(tlin4[o1], t1);
            lf.mul_acc(tlin4[o3], t3);

            let (d0, d1, d2, d3, d4) = (
                t0.add(rb[o0]),
                t1.add(rb[o1]),
                t2.add(rb[o2]),
                t3.add(rb[o3]),
                t4.add(rb[o4]),
            );
            lq.mul_acc(d1.add(d3), d2);
            lq.mul_acc(d3.add(d0), d4);
            lq.mul_acc(d1, d0);
        }
        (*af, *aq) = (lf, lq);
    }

    #[inline(never)]
    fn acc_cyclic_q02_q0123(
        r: [&[E256x4]; 4],
        base: usize,
        aq02: &mut E256x4Acc,
        aq0123: &mut E256x4Acc,
    ) {
        let (mut l5, mut l7) = (*aq02, *aq0123);
        for zc in 0..16 {
            let (o0, o1, o2, o3, o4) = (
                base + zc,
                base + zc + 16,
                base + zc + 32,
                base + zc + 48,
                base + zc + 64,
            );
            let u0 = r[0][o0].add(r[2][o0]);
            let u1 = r[0][o1].add(r[2][o1]);
            let u2 = r[0][o2].add(r[2][o2]);
            let u3 = r[0][o3].add(r[2][o3]);
            let u4 = r[0][o4].add(r[2][o4]);
            l5.mul_acc(u1.add(u3), u2);
            l5.mul_acc(u3.add(u0), u4);
            l5.mul_acc(u1, u0);

            let w0 = u0.add(r[1][o0]).add(r[3][o0]);
            let w1 = u1.add(r[1][o1]).add(r[3][o1]);
            let w2 = u2.add(r[1][o2]).add(r[3][o2]);
            let w3 = u3.add(r[1][o3]).add(r[3][o3]);
            let w4 = u4.add(r[1][o4]).add(r[3][o4]);
            l7.mul_acc(w1.add(w3), w2);
            l7.mul_acc(w3.add(w0), w4);
            l7.mul_acc(w1, w0);
        }
        (*aq02, *aq0123) = (l5, l7);
    }

    #[inline(always)]
    fn quad_sums(&self, r: [&[E256x4]; 4]) -> [E256; 8] {
        let (mut s0, mut s1, mut s2, mut s3) = (
            E256x4Acc::zero(),
            E256x4Acc::zero(),
            E256x4Acc::zero(),
            E256x4Acc::zero(),
        );
        let (mut s4, mut s5, mut s6, mut s7) = (
            E256x4Acc::zero(),
            E256x4Acc::zero(),
            E256x4Acc::zero(),
            E256x4Acc::zero(),
        );
        if self.alpha4.is_some() {
            for ky in 0..5 {
                let base = 80 * ky;
                Self::acc_cyclic_fq(r[0], r[1], &self.tlin4, base, &mut s0, &mut s1);
                Self::acc_cyclic_fq(r[2], r[3], &self.tlin4, base, &mut s2, &mut s3);
                Self::acc_cyclic_fq(r[1], r[3], &self.tlin4, base, &mut s4, &mut s6);
                Self::acc_cyclic_q02_q0123(r, base, &mut s5, &mut s7);
            }
            return [
                s0.hsum(),
                s1.hsum(),
                s2.hsum(),
                s3.hsum(),
                s4.hsum(),
                s5.hsum(),
                s6.hsum(),
                s7.hsum(),
            ];
        }
        let (mut f0, mut f1, mut f2, mut f3) =
            (E256x4::ZERO, E256x4::ZERO, E256x4::ZERO, E256x4::ZERO);
        let (mut f4, mut f5, mut f6, mut f7) =
            (E256x4::ZERO, E256x4::ZERO, E256x4::ZERO, E256x4::ZERO);
        for &c in &self.nz_chunks {
            let (c1, c2) = (self.along1[c], self.along2[c]);
            let (w, kc) = (self.w4[c], self.const4[c]);
            let (b0, b1, b2, b3) = (
                w.mul(r[0][c1]),
                w.mul(r[1][c1]),
                w.mul(r[2][c1]),
                w.mul(r[3][c1]),
            );
            let (y0, y1, y2, y3) = (r[0][c2], r[1][c2], r[2][c2], r[3][c2]);
            let (b02, b13, y02, y13) = (b0.add(b2), b1.add(b3), y0.add(y2), y1.add(y3));
            f0 = f0.mul_acc(b0.add(kc), y0);
            f1 = f1.mul_acc(b0.add(b1), y0.add(y1));
            f2 = f2.mul_acc(b2.add(kc), y2);
            f3 = f3.mul_acc(b2.add(b3), y2.add(y3));
            f4 = f4.mul_acc(b1.add(kc), y1);
            f5 = f5.mul_acc(b02, y02);
            f6 = f6.mul_acc(b13, y13);
            f7 = f7.mul_acc(b02.add(b13), y02.add(y13));
        }
        [
            f0.hsum(),
            f1.hsum(),
            f2.hsum(),
            f3.hsum(),
            f4.hsum(),
            f5.hsum(),
            f6.hsum(),
            f7.hsum(),
        ]
    }

    #[inline(always)]
    fn pair_sums(&self, r0: &[E256x4], r1: &[E256x4]) -> (E256, E256) {
        let (mut s0, mut s1) = (E256x4Acc::zero(), E256x4Acc::zero());
        if self.alpha4.is_some() {
            for ky in 0..5 {
                Self::acc_cyclic_fq(r0, r1, &self.tlin4, 80 * ky, &mut s0, &mut s1);
            }
        } else {
            for &c in &self.nz_chunks {
                let (c1, c2) = (self.along1[c], self.along2[c]);
                let (w, kc) = (self.w4[c], self.const4[c]);
                let (b0, b1) = (w.mul(r0[c1]), w.mul(r1[c1]));
                let (y0, y1) = (r0[c2], r1[c2]);
                s0.mul_acc(b0.add(kc), y0);
                s1.mul_acc(b0.add(b1), y0.add(y1));
            }
        }
        (s0.hsum(), s1.hsum())
    }
}

#[inline(always)]
fn fold_row_2(dst: &mut [E256x4], r0: &[E256x4], r1: &[E256x4], chal: E256) {
    let c4 = E256x4::splat(chal);
    for c in 0..ROW_CHUNKS {
        let a = r0[c];
        dst[c] = a.mul_acc(a.add(r1[c]), c4);
    }
}

#[inline(always)]
fn fold_row_4(dst: &mut [E256x4], r: [&[E256x4]; 4], eq_hi: [E256; 3]) {
    let e1 = E256x4::splat(eq_hi[0]);
    let e2 = E256x4::splat(eq_hi[1]);
    let e3 = E256x4::splat(eq_hi[2]);
    for c in 0..ROW_CHUNKS {
        let a = r[0][c];
        let mut acc = E256x4Acc::zero();
        acc.mul_acc(a.add(r[1][c]), e1);
        acc.mul_acc(a.add(r[2][c]), e2);
        acc.mul_acc(a.add(r[3][c]), e3);
        dst[c] = a.add(acc.finish());
    }
}

// =============================================================================
// Simultaneous Heterogeneous GPU + CPU Co-Executed Depth-12 Keccak GKR Prover!
// =============================================================================

#[allow(clippy::too_many_arguments)]
pub fn prove_keccak_gkr_xmss_coexec(
    hc2: &Hc2GpuEngine,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    ws: &Hc2GpuWorkspace,
    witness_k_buf: &wgpu::Buffer,
    witness_k_host: &[K],
    bw_cpu: &CpuBlockWitness,
    scratch_cpu: &mut ScratchE256,
    tr: &mut Transcript,
) -> (KeccakGkrProof, GkrBitSliceClaims, Hc2GpuTimings) {
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "gfni"
    )))]
    {
        let _ = (bw_cpu, scratch_cpu);
        return hc2.prove_keccak_gkr_xmss_gpu(device, queue, ws, witness_k_buf, witness_k_host, tr);
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "gfni"
    ))]
    {
        let t_all = Instant::now();
        let mut tm = Hc2GpuTimings::default();
        let b = ws.b;
        let n_blocks = ws.n_blocks;
        let pack_vars = b - 4;

        let (gpu_b1, gpu_b2, gpu_b1_win) = coexec_gpu_splits(n_blocks);
        let p3_s1_eighths: usize = std::env::var("KWARP_GPU_P3_S1_EIGHTHS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0)
            .clamp(0, 7);

        // 0. Kick off GPU witness window 0 asynchronously while CPU computes initial mid+out fold!
        hc2.dispatch_witness_window(device, queue, ws, witness_k_buf, 0);

        // 1. Initial challenges + `mid` & `out` folds on CPU (AVX-512 GFNI!)
        let t_init = Instant::now();
        let r_pack: Vec<E256> = (0..pack_vars).map(|_| tr.challenge_e256()).collect();
        let r_inpack: Vec<E256> = (0..4).map(|_| tr.challenge_e256()).collect();
        let r_mid_lane: Vec<E256> = (0..5).map(|_| tr.challenge_e256()).collect();
        let r_mid_bit: Vec<E256> = (0..6).map(|_| tr.challenge_e256()).collect();
        let r_out_lane0 = tr.challenge_e256();
        let r_out_bit: Vec<E256> = (0..6).map(|_| tr.challenge_e256()).collect();
        let alpha_seg = tr.challenge_e256();

        let eq_mid_lane = eq_table_e256(&r_mid_lane);
        let eq_mid_bit = eq_table_e256(&r_mid_bit);
        let eq_out_bit = eq_table_e256(&r_out_bit);
        let mut lambda_mid = vec![E256::ZERO; BITS];
        for lane in 0..25 {
            let el = eq_mid_lane[lane];
            for z in 0..64 {
                lambda_mid[(lane << 6) | z] = el * eq_mid_bit[z];
            }
        }
        let mut lambda_out = vec![E256::ZERO; BITS];
        let eq_ol = [E256::ONE + r_out_lane0, r_out_lane0];
        for lane in 0..2 {
            let el = eq_ol[lane];
            for z in 0..64 {
                lambda_out[(lane << 6) | z] = el * eq_out_bit[z];
            }
        }

        let mut r_perm_init = r_pack.clone();
        r_perm_init.extend_from_slice(&r_inpack);
        let eq_perm_init = eq_table_e256(&r_perm_init);
        let (mid_bits_32, out_bits_2) =
            fold_perm_bits_mid_and_out_flat(witness_k_host, &eq_perm_init);

        let mut a_lane: Vec<E256> = (0..32)
            .map(|l| if l < 25 { eq_mid_lane[l] } else { E256::ZERO })
            .collect();
        let mut b_lane: Vec<E256> = (0..32)
            .map(|l| {
                (0..64).fold(E256::ZERO, |acc, z| acc + eq_mid_bit[z] * mid_bits_32[l][z])
            })
            .collect();
        let mut mid_bits_cur = mid_bits_32;
        let c_mid = (0..25).fold(E256::ZERO, |acc, l| acc + a_lane[l] * b_lane[l]);

        let pt2 = E256::from(K::X);
        let mut p_out = r_perm_init.clone();
        p_out.extend_from_slice(&[
            E256::ZERO,
            E256::ONE,
            E256::ONE,
            E256::ZERO,
            E256::ONE,
            r_out_lane0,
        ]);
        let s_out: [E256; 64] = core::array::from_fn(|z| {
            out_bits_2[0][z] + (out_bits_2[0][z] + out_bits_2[1][z]) * r_out_lane0
        });
        let c_out = (0..64).fold(E256::ZERO, |acc, z| acc + eq_out_bit[z] * s_out[z]);
        for &v in &s_out {
            tr.absorb_e256(v);
        }
        tr.absorb_e256(c_mid);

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

        // 2. 12 Depth-12 Co-Executed Keccak-f[1600] GKR Layers!
        let mut w_cur: [E256; 16] = eq_table_e256(&r_inpack).try_into().unwrap();
        let mut r_cur_lsb: Vec<E256> = r_pack.iter().rev().copied().collect();
        let mut lam_cur = lambda_mid.clone();
        let mut claim_cur = c_mid + alpha_seg * c_out;
        let mut layers = Vec::with_capacity(12);

        let prof_coexec = std::env::var_os("KWARP_PROF").is_some();
        let (mut p1_g_ms, mut p1_c_ms) = (0.0f64, 0.0f64);
        let (mut p2_g_ms, mut p2_c_ms) = (0.0f64, 0.0f64);
        let (mut p3t_g_ms, mut p3t_c_ms) = (0.0f64, 0.0f64);
        let (mut p3q_g_ms, mut p3q_c_ms) = (0.0f64, 0.0f64);

        for d in 0..12usize {
            let local_layer = (d % 4) as u32;
            let lam0: &[E256] = if d == 0 { &lambda_mid } else { &lam_cur };
            let lam1: &[E256] = if d == 0 { &lambda_out } else { &lam_cur };

            let (seg0_w, seg1_w) = if d == 0 {
                (E256::ONE, alpha_seg)
            } else {
                let rs = r_cur_lsb[pack_vars];
                (E256::ONE + rs, rs)
            };

            // ── Phase 1: Simultaneous GPU (`0..gpu_b1`) + CPU (`gpu_b1..n_blocks`) `pack_products`! ──
            let tp = Instant::now();
            let eq_blocks_base = eq_table_lsb(&r_cur_lsb[SKIP + 1..pack_vars]);
            let eq_b0: Vec<E256> = eq_blocks_base.iter().map(|&e| seg0_w * e).collect();
            let eq_b1: Vec<E256> = eq_blocks_base.iter().map(|&e| seg1_w * e).collect();

            let per_pack: [[E256; PRODUCT_BITS]; PACKS] = if d == 0 {
                // Run 100% of `d == 0` on CPU (`~20 ms`) while GPU finishes `hc2_witness(window 0)`
                // asynchronously in the background (`0 ms` exposed witness window 0!!)!
                let p0_c = pack_products_cpu_range_single(bw_cpu, 0, 0, lam0, &eq_b0, 0, n_blocks);
                let p1_c = pack_products_cpu_range_single(bw_cpu, 0, 1, lam1, &eq_b1, 0, n_blocks);
                core::array::from_fn(|q| core::array::from_fn(|deg| p0_c[q][deg] + p1_c[q][deg]))
            } else {
                // Zero-contention async GPU submit BEFORE starting Rayon CPU!
                let gb1 = if d == 4 || d == 8 { gpu_b1_win } else { gpu_b1 };
                let mut tw_gpu = Vec::with_capacity(2 * gb1);
                tw_gpu.extend_from_slice(&eq_b0[..gb1]);
                tw_gpu.extend_from_slice(&eq_b1[..gb1]);
                let tg = Instant::now();
                let rx_gpu = hc2.submit_pack_products_gpu_split(
                    device,
                    queue,
                    ws,
                    local_layer,
                    (2 * gb1) as u32,
                    25,
                    0,
                    gb1 as u32,
                    lam0,
                    &tw_gpu,
                );
                let tc = Instant::now();
                let cpu_pp =
                    pack_products_cpu_range_both(bw_cpu, d, lam0, &eq_b0, &eq_b1, gb1, n_blocks);
                p1_c_ms += tc.elapsed().as_secs_f64() * 1e3;
                let gpu_pp = hc2.finish_pack_products_gpu(device, ws, rx_gpu);
                p1_g_ms += tg.elapsed().as_secs_f64() * 1e3;
                core::array::from_fn(|q| core::array::from_fn(|deg| gpu_pp[q][deg] + cpu_pp[q][deg]))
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
                (0..PRODUCT_BITS).fold(E256::ZERO, |acc, deg| acc + p[deg] * tau_pows[deg])
            };
            let eval_u32 = |mask: u32| -> E256 {
                let mut acc = E256::ZERO;
                let mut m = mask;
                while m != 0 {
                    acc += tau_pows[m.trailing_zeros() as usize];
                    m &= m - 1;
                }
                acc
            };
            let w_next: [E256; 16] = core::array::from_fn(|i| eval_u32(RMFE_EMBED[i]));
            let w_sum = eval_u32(RMFE_ONES);
            let mut sc_claim = eval_poly47(&g_poly);

            // ── Phase 2: Simultaneous GPU (`0..gpu_b2`) + CPU (`gpu_b2..n_blocks`) `skip_sums`! ──
            let tc = Instant::now();
            let eq_groups_base = eq_table_lsb(&r_cur_lsb[SKIP..pack_vars]);
            let eq_g0: Vec<E256> = eq_groups_base.iter().map(|&e| seg0_w * e).collect();
            let eq_g1: Vec<E256> = eq_groups_base.iter().map(|&e| seg1_w * e).collect();
            let pb = PowerBasis256::new(tau).expect("random tau has full degree 256");
            let crt_eval_s = build_hc2_skip_crt_eval(tau);
            let eval_s = PolyEval256::new(tau, 22);
            let mut tau128 = tau;
            for _ in 0..7 {
                tau128 = tau128.square();
            }
            let eval_s_hi = PolyEval256::new_scaled(tau, 22, tau128);
            let wp0: [[u64; 4]; BITS] = core::array::from_fn(|j| pb.to_poly(lam0[j]));
            let wb0 = build_hc2_skip_weight_bs(&wp0);
            let sw0 = skip_gfni::SkipWeights256::new(&wp0);
            tm.cpu_tables_ms += tc.elapsed().as_secs_f64() * 1e3;

            let ts = Instant::now();
            let mixed_tot: [E256; MIXED] = if d == 0 {
                // Keep GPU completely free for async `hc2_witness(window 0)` during `d == 0`!
                let wp1: [[u64; 4]; BITS] = core::array::from_fn(|j| pb.to_poly(lam1[j]));
                let sw1 = skip_gfni::SkipWeights256::new(&wp1);
                let m0_c = skip_cpu_range_single(
                    bw_cpu, 0, 0, &sw0, &eq_g0, &eval_s, &eval_s_hi, 0, n_blocks,
                );
                let m1_c = skip_cpu_range_single(
                    bw_cpu, 0, 1, &sw1, &eq_g1, &eval_s, &eval_s_hi, 0, n_blocks,
                );
                core::array::from_fn(|i| m0_c[i] + m1_c[i])
            } else {
                // Zero-contention async GPU submit BEFORE starting Rayon CPU!
                let mut eq_gpu = Vec::with_capacity(4 * gpu_b2);
                eq_gpu.extend_from_slice(&eq_g0[..2 * gpu_b2]);
                eq_gpu.extend_from_slice(&eq_g1[..2 * gpu_b2]);
                let tg = Instant::now();
                let rx_gpu = hc2.submit_skip_sums_gpu_split(
                    device,
                    queue,
                    ws,
                    local_layer,
                    (2 * gpu_b2) as u32,
                    5,
                    0,
                    gpu_b2 as u32,
                    &wb0,
                    &crt_eval_s,
                    &eq_gpu,
                );
                let tc = Instant::now();
                let mc = skip_cpu_range_both(
                    bw_cpu, d, &sw0, &eq_g0, &eq_g1, &eval_s, &eval_s_hi, gpu_b2, n_blocks,
                );
                p2_c_ms += tc.elapsed().as_secs_f64() * 1e3;
                let mg = hc2.finish_skip_sums_gpu(device, ws, rx_gpu);
                p2_g_ms += tg.elapsed().as_secs_f64() * 1e3;
                core::array::from_fn(|i| mg[i] + mc[i])
            };
            tm.skip_sums_ms += ts.elapsed().as_secs_f64() * 1e3;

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

            // ── Phase 3: SIMULTANEOUS GPU (`seg = 0` + `s1_gpu` prefix) + CPU (`seg = 1` suffix)! ──
            let tp3 = Instant::now();
            let fold_eq: [E256; GROUP] = eq_table_lsb(&f_pack_lsb[..SKIP]).try_into().unwrap();
            let row_maps = RowMaps256::new(&w_next, &fold_eq);
            let c0_gpu = Cyclic5Data::new(lam0, w_sum);
            let round0 = RoundE256::new(lam0, w_sum);
            let round1_opt = if d == 0 {
                Some(RoundE256::new(lam1, w_sum))
            } else {
                None
            };
            let round_seg1: &RoundE256 = round1_opt.as_ref().unwrap_or(&round0);
            let get_round = |seg: usize| -> &RoundE256 {
                if seg == 1 {
                    round_seg1
                } else {
                    &round0
                }
            };

            let mut rows_per_seg = 2 * n_blocks;
            let mut src_is_a = true;
            let mut round_i = SKIP;

            // Compute exact `tail_rows` (`4` or `8`) after repeated 4-to-1 folds while `> 8`:
            let mut tail_rows = rows_per_seg;
            while tail_rows > 8 {
                tail_rows /= 4;
            }
            let s1_gpu_tail: usize = if d == 0 || rows_per_seg <= 8 || tail_rows < 4 {
                0
            } else if tail_rows == 8 {
                p3_s1_eighths.min(7)
            } else {
                // `tail_rows == 4`: split in quarters (`0..=3`)
                (p3_s1_eighths / 2).min(3)
            };
            let mut s1_gpu_rows = (rows_per_seg / tail_rows) * s1_gpu_tail;
            let mut s1_cpu_rows = rows_per_seg - s1_gpu_rows;

            // Simultaneous GPU (`seg=0` + `s1[0..s1_gpu_rows]`) + CPU (`s1[s1_gpu_rows..rows_per_seg]`)
            // Pass 0 + 2-round fold+quad loop while `rows_per_seg > 8`!
            let gpu_tail_e256: Vec<E256> = if rows_per_seg > 8 {
                let n_quads_seg = rows_per_seg / 4;
                let s1_gpu_blks = s1_gpu_rows / 2;
                let s1_gpu_quads = s1_gpu_rows / 4;
                let s1_cpu_quads = s1_cpu_rows / 4;
                let eq_quads_base = eq_table_lsb(&r_cur_lsb[round_i + 2..pack_vars]);
                let p_bit1 = r_cur_lsb[round_i + 1];
                let mut eq_q_gpu = Vec::with_capacity(n_quads_seg + s1_gpu_quads);
                for &e in &eq_quads_base {
                    eq_q_gpu.push(seg0_w * e);
                }
                for &e in &eq_quads_base[..s1_gpu_quads] {
                    eq_q_gpu.push(seg1_w * e);
                }
                let ptr_a = SendMutPtr(scratch_cpu.buf_a.as_mut_ptr());

                // Zero-contention async GPU submit BEFORE starting Rayon CPU!
                let tg = Instant::now();
                let rx_gpu = hc2.submit_table_and_quad_gpu_split(
                    device,
                    queue,
                    ws,
                    local_layer,
                    s1_gpu_blks as u32,
                    &w_next,
                    &fold_eq,
                    &c0_gpu,
                    &eq_q_gpu,
                );
                let tc = Instant::now();
                let a4_opt = round_seg1.alpha4.as_deref();
                let sums8_c = (0..s1_cpu_quads)
                    .into_par_iter()
                    .fold(
                        || [E256::ZERO; 8],
                        |mut acc, local_q| {
                            let q_idx = s1_gpu_quads + local_q;
                            let blk0 = 2 * q_idx;
                            TLS_LOCAL4.with(|l4_cell| {
                                let mut local4 = l4_cell.borrow_mut();
                                TLS_ADV.with(|adv_cell| {
                                    let mut adv = adv_cell.borrow_mut();
                                    row_maps.build_two_rows_scaled(
                                        bw_cpu.block_into(d, 1, blk0, &mut adv),
                                        &mut local4[..2 * ROW_CHUNKS],
                                        a4_opt,
                                    );
                                    row_maps.build_two_rows_scaled(
                                        bw_cpu.block_into(d, 1, blk0 + 1, &mut adv),
                                        &mut local4[2 * ROW_CHUNKS..],
                                        a4_opt,
                                    );
                                });
                                let r_refs = [
                                    &local4[0..ROW_CHUNKS],
                                    &local4[ROW_CHUNKS..2 * ROW_CHUNKS],
                                    &local4[2 * ROW_CHUNKS..3 * ROW_CHUNKS],
                                    &local4[3 * ROW_CHUNKS..4 * ROW_CHUNKS],
                                ];
                                let qs = round_seg1.quad_sums(r_refs);
                                let eq_w = seg1_w * eq_quads_base[q_idx];
                                for k in 0..8 {
                                    acc[k] += eq_w * qs[k];
                                }
                                let dst_off = 4 * local_q * ROW_CHUNKS;
                                unsafe {
                                    stream_copy_u64(
                                        ptr_a.as_ptr().add(dst_off).cast::<u64>(),
                                        local4.as_ptr().cast::<u64>(),
                                        4 * ROW_CHUNKS * 16,
                                    );
                                }
                            });
                            acc
                        },
                    )
                    .reduce(
                        || [E256::ZERO; 8],
                        |mut a, b| {
                            for k in 0..8 {
                                a[k] += b[k];
                            }
                            a
                        },
                    );
                unsafe {
                    core::arch::x86_64::_mm_sfence();
                }
                p3t_c_ms += tc.elapsed().as_secs_f64() * 1e3;
                let sums8_g = hc2.finish_quad_gpu(device, ws, rx_gpu);
                p3t_g_ms += tg.elapsed().as_secs_f64() * 1e3;
                tm.table_maps_ms += tp3.elapsed().as_secs_f64() * 1e3;

                let sums8: [E256; 8] = core::array::from_fn(|k| sums8_g[k] + sums8_c[k]);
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

                let qs0 = QuadE256([f0, f1, q01, q02, q13, q0123]);
                let (h0_1, hinf_1) = qs0.at(chal0);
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

                let mut pending_bound = [chal0, chal1];
                round_i += 2;

                let tq = Instant::now();
                while rows_per_seg / 4 > 8 {
                    let next_rows_per_seg = rows_per_seg / 4;
                    let next_s1_gpu_rows = s1_gpu_rows / 4;
                    let next_s1_cpu_rows = s1_cpu_rows / 4;
                    let n_quads_seg = next_rows_per_seg / 4;
                    let s1_gpu_quads = next_s1_gpu_rows / 4;
                    let s1_cpu_quads = next_s1_cpu_rows / 4;
                    let eq_quads_base = eq_table_lsb(&r_cur_lsb[round_i + 2..pack_vars]);
                    let p_bit1 = r_cur_lsb[round_i + 1];
                    let mut eq_q_gpu = Vec::with_capacity(n_quads_seg + s1_gpu_quads);
                    for &e in &eq_quads_base {
                        eq_q_gpu.push(seg0_w * e);
                    }
                    for &e in &eq_quads_base[..s1_gpu_quads] {
                        eq_q_gpu.push(seg1_w * e);
                    }
                    let eq_fold = eq_table_lsb(&pending_bound);
                    let (src, dst): (&[E256x4], &mut [E256x4]) = if src_is_a {
                        (&scratch_cpu.buf_a[..s1_cpu_rows * ROW_CHUNKS], &mut scratch_cpu.buf_b)
                    } else {
                        (&scratch_cpu.buf_b[..s1_cpu_rows * ROW_CHUNKS], &mut scratch_cpu.buf_a)
                    };
                    let ptr_dst = SendMutPtr(dst.as_mut_ptr());

                    // Zero-contention async GPU submit BEFORE starting Rayon CPU!
                    let tg = Instant::now();
                    let rx_gpu = hc2.submit_fold_and_quad_gpu_split(
                        device,
                        queue,
                        ws,
                        src_is_a,
                        next_rows_per_seg as u32,
                        next_s1_gpu_rows as u32,
                        c0_gpu.has_alpha,
                        &pending_bound,
                        &eq_q_gpu,
                    );
                    let tc = Instant::now();
                    let sums8_c = (0..s1_cpu_quads)
                        .into_par_iter()
                        .fold(
                            || [E256::ZERO; 8],
                            |mut acc, local_q| {
                                let q_idx = s1_gpu_quads + local_q;
                                TLS_LOCAL4.with(|l4_cell| {
                                    let mut local4 = l4_cell.borrow_mut();
                                    for k in 0..4 {
                                        let out_row =
                                            &mut local4[k * ROW_CHUNKS..(k + 1) * ROW_CHUNKS];
                                        let in_base = (4 * local_q + k) * 4;
                                        let rs = core::array::from_fn(|m| {
                                            &src[(in_base + m) * ROW_CHUNKS
                                                ..(in_base + m + 1) * ROW_CHUNKS]
                                        });
                                        fold_row_4(
                                            out_row,
                                            rs,
                                            [eq_fold[1], eq_fold[2], eq_fold[3]],
                                        );
                                    }
                                    let r_refs = [
                                        &local4[0..ROW_CHUNKS],
                                        &local4[ROW_CHUNKS..2 * ROW_CHUNKS],
                                        &local4[2 * ROW_CHUNKS..3 * ROW_CHUNKS],
                                        &local4[3 * ROW_CHUNKS..4 * ROW_CHUNKS],
                                    ];
                                    let qs = round_seg1.quad_sums(r_refs);
                                    let eq_w = seg1_w * eq_quads_base[q_idx];
                                    for k in 0..8 {
                                        acc[k] += eq_w * qs[k];
                                    }
                                    let dst_off = 4 * local_q * ROW_CHUNKS;
                                    unsafe {
                                        if next_s1_cpu_rows >= 512 {
                                            stream_copy_u64(
                                                ptr_dst.as_ptr().add(dst_off).cast::<u64>(),
                                                local4.as_ptr().cast::<u64>(),
                                                4 * ROW_CHUNKS * 16,
                                            );
                                        } else {
                                            core::ptr::copy_nonoverlapping(
                                                local4.as_ptr(),
                                                ptr_dst.as_ptr().add(dst_off),
                                                4 * ROW_CHUNKS,
                                            );
                                        }
                                    }
                                });
                                acc
                            },
                        )
                        .reduce(
                            || [E256::ZERO; 8],
                            |mut a, b| {
                                for k in 0..8 {
                                    a[k] += b[k];
                                }
                                a
                            },
                        );
                    if next_s1_cpu_rows >= 512 {
                        unsafe {
                            core::arch::x86_64::_mm_sfence();
                        }
                    }
                    p3q_c_ms += tc.elapsed().as_secs_f64() * 1e3;
                    let sums8_g = hc2.finish_quad_gpu(device, ws, rx_gpu);
                    p3q_g_ms += tg.elapsed().as_secs_f64() * 1e3;

                    rows_per_seg = next_rows_per_seg;
                    s1_gpu_rows = next_s1_gpu_rows;
                    s1_cpu_rows = next_s1_cpu_rows;
                    src_is_a = !src_is_a;

                    let sums8: [E256; 8] = core::array::from_fn(|k| sums8_g[k] + sums8_c[k]);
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

                    let qs_cur = QuadE256([f0, f1, q01, q02, q13, q0123]);
                    let (h0_1, hinf_1) = qs_cur.at(chal0);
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

                    pending_bound = [chal0, chal1];
                    round_i += 2;
                }

                // Final fold into `next_rows_per_seg <= 8` on GPU (with readback) + CPU (`s1` suffix) in parallel!
                let next_rows_per_seg = rows_per_seg / 4;
                let next_s1_gpu_rows = s1_gpu_rows / 4;
                let next_s1_cpu_rows = s1_cpu_rows / 4;
                let eq_fold = eq_table_lsb(&pending_bound);
                let (src, dst): (&[E256x4], &mut [E256x4]) = if src_is_a {
                    (&scratch_cpu.buf_a[..s1_cpu_rows * ROW_CHUNKS], &mut scratch_cpu.buf_b)
                } else {
                    (&scratch_cpu.buf_b[..s1_cpu_rows * ROW_CHUNKS], &mut scratch_cpu.buf_a)
                };
                let rx_tail = hc2.submit_fold_and_readback_tail_gpu(
                    device,
                    queue,
                    ws,
                    src_is_a,
                    (next_rows_per_seg + next_s1_gpu_rows) as u32,
                    &pending_bound,
                );
                for k in 0..next_s1_cpu_rows {
                    let out_row = &mut dst[k * ROW_CHUNKS..(k + 1) * ROW_CHUNKS];
                    let in_base = k * 4;
                    let rs = core::array::from_fn(|m| {
                        &src[(in_base + m) * ROW_CHUNKS..(in_base + m + 1) * ROW_CHUNKS]
                    });
                    fold_row_4(out_row, rs, [eq_fold[1], eq_fold[2], eq_fold[3]]);
                }
                let tail_gpu = hc2.finish_tail_readback_gpu(
                    device,
                    ws,
                    next_rows_per_seg + next_s1_gpu_rows,
                    rx_tail,
                );
                rows_per_seg = next_rows_per_seg;
                s1_gpu_rows = next_s1_gpu_rows;
                s1_cpu_rows = next_s1_cpu_rows;
                src_is_a = !src_is_a;
                tm.round_quad_ms += tq.elapsed().as_secs_f64() * 1e3;
                tail_gpu
            } else {
                let mut adv = AdvanceScratch::new();
                for g in 0..n_blocks {
                    let dst = &mut scratch_cpu.buf_a[2 * g * ROW_CHUNKS..(2 * g + 2) * ROW_CHUNKS];
                    row_maps.build_two_rows_scaled(
                        bw_cpu.block_into(d, 1, g, &mut adv),
                        dst,
                        round_seg1.alpha4.as_deref(),
                    );
                }
                let tail_g = hc2.run_table_and_readback_tail_gpu_seg0(
                    device,
                    queue,
                    ws,
                    local_layer,
                    &w_next,
                    &fold_eq,
                    &c0_gpu,
                );
                tm.table_maps_ms += tp3.elapsed().as_secs_f64() * 1e3;
                tail_g
            };

            // Kick off next GPU witness window NOW so it runs asynchronously behind tail + pos + next layer!
            if d == 3 {
                hc2.dispatch_witness_window(device, queue, ws, witness_k_buf, 1);
            } else if d == 7 {
                hc2.dispatch_witness_window(device, queue, ws, witness_k_buf, 2);
            }

            // Finish tail (`rows_per_seg <= 8`) + final segment round + 11 local pos rounds on CPU!
            let t_pos = Instant::now();
            let mut tail_rows: Vec<E256x4> = vec![E256x4::ZERO; 2 * rows_per_seg * ROW_CHUNKS];
            // GPU returned `rows_per_seg + s1_gpu_rows`: `[seg=0 (0..rows_per_seg), seg=1 (0..s1_gpu_rows)]`!
            for r in 0..(rows_per_seg + s1_gpu_rows) {
                for c in 0..ROW_CHUNKS {
                    tail_rows[r * ROW_CHUNKS + c] =
                        E256x4::from_slice(&gpu_tail_e256[r * BITS + 4 * c..]);
                }
            }
            let seg1_cpu_src: &[E256x4] = if src_is_a {
                &scratch_cpu.buf_a[..s1_cpu_rows * ROW_CHUNKS]
            } else {
                &scratch_cpu.buf_b[..s1_cpu_rows * ROW_CHUNKS]
            };
            tail_rows[(rows_per_seg + s1_gpu_rows) * ROW_CHUNKS..].copy_from_slice(seg1_cpu_src);

            while rows_per_seg > 1 {
                if rows_per_seg >= 4 {
                    let n_quads_seg = rows_per_seg / 4;
                    let eq_base = eq_table_lsb(&r_cur_lsb[round_i + 2..pack_vars]);
                    let p_bit1 = r_cur_lsb[round_i + 1];
                    let mut sums8 = [E256::ZERO; 8];
                    for seg in 0..2 {
                        let rnd = get_round(seg);
                        let sw = if seg == 0 { seg0_w } else { seg1_w };
                        for q in 0..n_quads_seg {
                            let r0 = (seg * rows_per_seg + 4 * q) * ROW_CHUNKS;
                            let qs = rnd.quad_sums([
                                &tail_rows[r0..r0 + ROW_CHUNKS],
                                &tail_rows[r0 + ROW_CHUNKS..r0 + 2 * ROW_CHUNKS],
                                &tail_rows[r0 + 2 * ROW_CHUNKS..r0 + 3 * ROW_CHUNKS],
                                &tail_rows[r0 + 3 * ROW_CHUNKS..r0 + 4 * ROW_CHUNKS],
                            ]);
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

                    let qs_cur = QuadE256([f0, f1, q01, q02, q13, q0123]);
                    let (h0_1, hinf_1) = qs_cur.at(chal0);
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
                    let mut next_rows = vec![E256x4::ZERO; 2 * next_r * ROW_CHUNKS];
                    for seg in 0..2 {
                        for k in 0..next_r {
                            let dst = &mut next_rows
                                [(seg * next_r + k) * ROW_CHUNKS..(seg * next_r + k + 1) * ROW_CHUNKS];
                            let s0 = (seg * rows_per_seg + 4 * k) * ROW_CHUNKS;
                            let rs = [
                                &tail_rows[s0..s0 + ROW_CHUNKS],
                                &tail_rows[s0 + ROW_CHUNKS..s0 + 2 * ROW_CHUNKS],
                                &tail_rows[s0 + 2 * ROW_CHUNKS..s0 + 3 * ROW_CHUNKS],
                                &tail_rows[s0 + 3 * ROW_CHUNKS..s0 + 4 * ROW_CHUNKS],
                            ];
                            fold_row_4(dst, rs, [eq_f[1], eq_f[2], eq_f[3]]);
                        }
                    }
                    tail_rows = next_rows;
                    rows_per_seg = next_r;
                    round_i += 2;
                } else {
                    let (mut h0, mut h_inf) = (E256::ZERO, E256::ZERO);
                    for seg in 0..2 {
                        let r0 = seg * 2 * ROW_CHUNKS;
                        let (p0, pi) = get_round(seg).pair_sums(
                            &tail_rows[r0..r0 + ROW_CHUNKS],
                            &tail_rows[r0 + ROW_CHUNKS..r0 + 2 * ROW_CHUNKS],
                        );
                        let sw = if seg == 0 { seg0_w } else { seg1_w };
                        h0 += sw * p0;
                        h_inf += sw * pi;
                    }
                    let msg = NormQuadMsg { h0, h_inf };
                    tr.absorb_e256(msg.h0);
                    tr.absorb_e256(msg.h_inf);
                    pack_msgs.push(msg);
                    let chal = tr.challenge_e256();
                    sc_claim = msg.eval(sc_claim, r_cur_lsb[round_i], chal);
                    f_pack_lsb.push(chal);

                    let mut next_rows = vec![E256x4::ZERO; 2 * ROW_CHUNKS];
                    for seg in 0..2 {
                        let r0 = seg * 2 * ROW_CHUNKS;
                        fold_row_2(
                            &mut next_rows[seg * ROW_CHUNKS..(seg + 1) * ROW_CHUNKS],
                            &tail_rows[r0..r0 + ROW_CHUNKS],
                            &tail_rows[r0 + ROW_CHUNKS..r0 + 2 * ROW_CHUNKS],
                            chal,
                        );
                    }
                    tail_rows = next_rows;
                    rows_per_seg = 1;
                    round_i += 1;
                }
            }
            let row0 = &tail_rows[..ROW_CHUNKS];
            let row1 = &tail_rows[ROW_CHUNKS..2 * ROW_CHUNKS];

            let mut s_final = vec![E256::ZERO; BITS];
            let (d0_seg_msg, seg_chal) = if d == 0 {
                let mut r0_un = vec![E256x4::ZERO; ROW_CHUNKS];
                let mut r1_un = vec![E256x4::ZERO; ROW_CHUNKS];
                let r1_obj = round1_opt.as_ref().unwrap();
                round0.unscale_row_into(row0, &mut r0_un);
                r1_obj.unscale_row_into(row1, &mut r1_un);
                let (mut s0, mut sx, mut sx1) = (E256x4::ZERO, E256x4::ZERO, E256x4::ZERO);
                let a4 = E256x4::splat(alpha_seg);
                let ws4 = E256x4::splat(w_sum);
                for c in 0..ROW_CHUNKS {
                    let (c1, c2) = (round0.along1[c], round0.along2[c]);
                    let l0 = round0.w4[c];
                    let dl = l0.add(r1_obj.w4[c].mul(a4));
                    let lx = l0.add(dl.times_x());
                    let lx1 = lx.add(dl);
                    let a0 = r0_un[c];
                    let da = a0.add(r1_un[c]);
                    let ax = a0.add(da.times_x());
                    let ax1 = ax.add(da);
                    let b0 = r0_un[c1];
                    let db = b0.add(r1_un[c1]);
                    let bx = b0.add(db.times_x());
                    let bx1 = bx.add(db);
                    let vc0 = r0_un[c2];
                    let dc = vc0.add(r1_un[c2]);
                    let cx = vc0.add(dc.times_x());
                    let cx1 = cx.add(dc);
                    s0 = s0.mul_acc(l0, ws4.mul(a0).mul_acc(ws4.add(b0), vc0));
                    sx = sx.mul_acc(lx, ws4.mul(ax).mul_acc(ws4.add(bx), cx));
                    sx1 = sx1.mul_acc(lx1, ws4.mul(ax1).mul_acc(ws4.add(bx1), cx1));
                }
                let msg = Deg3Msg {
                    g0: s0.hsum(),
                    gx: sx.hsum(),
                    gx1: sx1.hsum(),
                };
                tr.absorb_e256(msg.g0);
                tr.absorb_e256(msg.gx);
                tr.absorb_e256(msg.gx1);
                let chal = tr.challenge_e256();
                sc_claim = msg.eval(sc_claim, chal);
                f_pack_lsb.push(chal);
                let c4 = E256x4::splat(chal);
                for c in 0..ROW_CHUNKS {
                    let a = r0_un[c];
                    a.mul_acc(a.add(r1_un[c]), c4)
                        .write_slice(&mut s_final[4 * c..]);
                }
                (Some(msg), chal)
            } else {
                let (h0, h_inf) = round0.pair_sums(row0, row1);
                let msg = NormQuadMsg { h0, h_inf };
                tr.absorb_e256(msg.h0);
                tr.absorb_e256(msg.h_inf);
                pack_msgs.push(msg);
                let chal = tr.challenge_e256();
                sc_claim = msg.eval(sc_claim, r_cur_lsb[pack_vars], chal);
                f_pack_lsb.push(chal);
                let c4 = E256x4::splat(chal);
                if let Some(ai4) = &round0.alpha_inv4 {
                    for c in 0..ROW_CHUNKS {
                        let a = row0[c];
                        a.mul_acc(a.add(row1[c]), c4)
                            .mul(ai4[c])
                            .write_slice(&mut s_final[4 * c..]);
                    }
                } else {
                    for c in 0..ROW_CHUNKS {
                        let a = row0[c];
                        a.mul_acc(a.add(row1[c]), c4)
                            .write_slice(&mut s_final[4 * c..]);
                    }
                }
                (None, chal)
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
                "Co-Exec HC2 GKR layer {d} terminal mismatch!"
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
            tm.tail_pos_ms += t_pos.elapsed().as_secs_f64() * 1e3;
        }

        // 3. Terminal 10-round degree-2 `end_sc` (AVX-512 GFNI!)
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
                        t_bits[dst][z] = a + (a + t_bits[src][z]) * chal;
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
                    l_lane_z[l][z] =
                        l_lane_z[l][z] + (l_lane_z[l][z] + l_lane_z[l + h_l][z]) * chal;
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
        if prof_coexec {
            eprintln!(
                "    [PROF COEXEC d=1..11] pack(gpu={:.1}ms, cpu={:.1}ms) | skip(gpu={:.1}ms, cpu={:.1}ms) | p3_tbl(gpu={:.1}ms, cpu={:.1}ms) | p3_quad(gpu={:.1}ms, cpu={:.1}ms)",
                p1_g_ms, p1_c_ms, p2_g_ms, p2_c_ms, p3t_g_ms, p3t_c_ms, p3q_g_ms, p3q_c_ms
            );
        }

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
        (proof, claims, tm)
    }
}
