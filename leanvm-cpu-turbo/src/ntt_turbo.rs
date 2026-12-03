//! THP-backed L2-tiled Radix-8/4 AVX-512 Additive NTT & Cut Merkle Tree.
//!
//! Improvements over EF's `pcs`:
//! 1. Transparent Huge Pages (`MADV_HUGEPAGE`) on codeword buffers (eliminates ~229k 4 KiB
//!    kernel page faults on cold L0 commit and reduces dTLB pressure during gathered/deep passes).
//! 2. Encodes ONLY the `50` active Keccak lanes (`row_words = 56` instead of `64` = -12.5% NTT
//!    compute, codeword memory, and Merkle leaf sponge absorptions), matching EF's exact
//!    zero-prefixed Merkle root bit-for-bit!

use crate::simd512::*;
use std::cell::RefCell;
use std::mem::MaybeUninit;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use fiat_shamir::merkle::{Hash, MerklePath};
use parallel::SendPtr;
use pcs::ntt::AdditiveNttF64;
use primitives::field::F64;
#[cfg(turbo_avx512)]
use primitives::hash::RC;
use primitives::hash::{OUT_LEN, RATE, STATE_LANES, hash_many_from_state_uninit, lanes, zero_prefix_state};
#[cfg(turbo_avx512)]
use primitives::stream::Stream;
use primitives::{cast_slice, log2_strict_usize};

#[cfg(turbo_avx512)]
use crate::huge::take_or_alloc_huge;
use crate::huge::{assume_init_vec, into_uninit_vec};

const L2_WORDS: usize = 1 << 16; // 512 KiB (words + scratch <= 1 MiB Zen 5 L2)
const L3_WORDS: usize = 1 << 18; // 2 MiB
const LOG_BATCH: usize = 3;
const BATCH: usize = 1 << LOG_BATCH;
const LANE_VECTORS: usize = 2;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
#[cfg(turbo_avx512)]
struct Line([F64; 8]);

#[cfg(turbo_avx512)]
unsafe impl primitives::Plain for Line {}

/// Alignment-checked 64-byte NT streaming store (zero UB / zero panic on unaligned src or dst!).
#[inline(always)]
#[cfg(turbo_avx512)]
unsafe fn stream_line_f64(stream: &Stream, dst: *mut F64, src: &[F64]) {
    debug_assert_eq!(src.len(), 8);
    if (dst as usize).is_multiple_of(64) {
        let mut line = Line([F64::ZERO; 8]);
        line.0.copy_from_slice(src);
        unsafe { stream.copy_lines(dst.cast::<Line>(), &line) };
    } else {
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, 8) };
    }
}

thread_local! {
    static SCRATCH: RefCell<Vec<F64>> = const { RefCell::new(Vec::new()) };
}

fn with_scratch<R>(len: usize, f: impl FnOnce(&mut [F64]) -> R) -> R {
    SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < len {
            buf.resize(len, F64::ZERO);
        }
        f(&mut buf[..len])
    })
}

// ============================================================================
// AVX-512 Radix-8 / Radix-4 / Radix-2 Kernels
// ============================================================================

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

#[inline(always)]
fn mul_xor_avx512(u: __m512i, v: __m512i, tw: __m512i) -> __m512i {
    unsafe {
        let even = _mm512_clmulepi64_epi128::<0x00>(v, tw);
        let odd = _mm512_clmulepi64_epi128::<0x11>(v, tw);
        let lo = _mm512_unpacklo_epi64(even, odd);
        let hi = _mm512_unpackhi_epi64(even, odd);
        let g_spill = _mm512_shuffle_epi8(G_SPILL, _mm512_srli_epi64::<60>(hi));
        let z = _mm512_xor_si512(hi, _mm512_slli_epi64::<1>(hi));
        let lo_z_g = _mm512_ternarylogic_epi64::<0x96>(lo, z, g_spill);
        _mm512_ternarylogic_epi64::<0x96>(u, lo_z_g, _mm512_slli_epi64::<3>(z))
    }
}

/// `(splat_twiddle, kind)` where `kind`: `0 = general`, `1 = ZERO`, `2 = ONE`.
type Twiddle = (__m512i, u8);
type RowVectors<const N: usize> = [[__m512i; LANE_VECTORS]; N];

#[inline(always)]
fn butterfly_regs<const N: usize>(v: &mut RowVectors<N>, top: usize, bot: usize, (tw, kind): Twiddle, vectors: usize) {
    for k in 0..vectors {
        let (u, w) = (v[top][k], v[bot][k]);
        let new_u = if kind == 1 {
            u
        } else if kind == 2 {
            xor(u, w)
        } else {
            mul_xor_avx512(u, w, tw)
        };
        v[top][k] = new_u;
        v[bot][k] = xor(w, new_u);
    }
}

#[inline(always)]
fn fused_lanes_avx512<const N: usize, const T: usize>(
    src: Option<[&[F64]; N]>,
    rows: &mut [&mut [F64]; N],
    twiddles: &[F64; T],
    kernel: impl Fn(&mut RowVectors<N>, &[Twiddle; T], usize),
) {
    const CHUNK: usize = 8 * LANE_VECTORS;
    let len = rows[0].len();
    let tw = twiddles.map(|t| {
        let kind = if t == F64::ZERO {
            1
        } else if t == F64::ONE {
            2
        } else {
            0
        };
        (unsafe { _mm512_set1_epi64(t.0 as i64) }, kind)
    });
    let mut lane = 0;
    while lane + CHUNK <= len {
        let chunks: [&mut [F64; CHUNK]; N] = rows
            .each_mut()
            .map(|row| (&mut row[lane..lane + CHUNK]).try_into().unwrap());
        let mut v: RowVectors<N> = match &src {
            Some(src) => std::array::from_fn(|i| {
                let from: &[F64; CHUNK] = src[i][lane..lane + CHUNK].try_into().unwrap();
                std::array::from_fn(|k| load(from, k))
            }),
            None => std::array::from_fn(|i| std::array::from_fn(|k| load(&*chunks[i], k))),
        };
        kernel(&mut v, &tw, LANE_VECTORS);
        for i in 0..N {
            for k in 0..LANE_VECTORS {
                store(chunks[i], k, v[i][k]);
            }
        }
        lane += CHUNK;
    }
    if lane < len {
        let rem = len - lane;
        if rem == 8 {
            let mut v: RowVectors<N> = std::array::from_fn(|i| {
                let v0 = match &src {
                    Some(src) => load(&src[i][lane..lane + 8], 0),
                    None => load(&rows[i][lane..lane + 8], 0),
                };
                [v0, unsafe { _mm512_setzero_si512() }]
            });
            kernel(&mut v, &tw, 1);
            for i in 0..N {
                store(&mut rows[i][lane..lane + 8], 0, v[i][0]);
            }
        } else {
            let reg = lane / 8;
            let n = |k: usize| (rem - 8 * k).min(8);
            let vectors = rem.div_ceil(8);
            let mut v: RowVectors<N> = std::array::from_fn(|i| {
                std::array::from_fn(|k| match &src {
                    _ if k >= vectors => unsafe { _mm512_setzero_si512() },
                    Some(src) => load_prefix(src[i], reg + k, n(k)),
                    None => load_prefix(&*rows[i], reg + k, n(k)),
                })
            });
            match vectors {
                1 => kernel(&mut v, &tw, 1),
                _ => kernel(&mut v, &tw, LANE_VECTORS),
            }
            for i in 0..N {
                for k in 0..vectors {
                    store_prefix(rows[i], reg + k, n(k), v[i][k]);
                }
            }
        }
    }
}

#[inline(always)]
fn fused_rows<const N: usize>(
    block: &mut [F64],
    src: Option<&[F64]>,
    stride_rows: usize,
    num_ntts: usize,
    mut f: impl FnMut(Option<[&[F64]; N]>, &mut [&mut [F64]; N]),
) {
    let stride = stride_rows * num_ntts;
    debug_assert_eq!(block.len(), N * stride);
    let base = block.as_mut_ptr();
    let src_base = src.map(|s| {
        debug_assert_eq!(s.len(), N * stride);
        s.as_ptr()
    });
    for r in 0..stride_rows {
        let off = r * num_ntts;
        let s = src_base.map(|sb| {
            std::array::from_fn(|i| unsafe { std::slice::from_raw_parts(sb.add(i * stride + off), num_ntts) })
        });
        let mut rows: [&mut [F64]; N] =
            std::array::from_fn(|i| unsafe { std::slice::from_raw_parts_mut(base.add(i * stride + off), num_ntts) });
        f(s, &mut rows);
    }
}

#[inline(always)]
fn fused_lanes_avx512_masked<const N: usize, const TW: usize>(
    src: Option<[&[F64]; N]>,
    rows: &mut [&mut [F64]; N],
    twiddles: &[F64; TW],
    store_mask: u8,
    mut kernel: impl FnMut(&mut RowVectors<N>, &[Twiddle; TW], usize),
) {
    const CHUNK: usize = LANE_VECTORS * 8;
    let len = rows[0].len();
    let tw = twiddles.map(|t| {
        let kind = if t == F64::ZERO {
            1
        } else if t == F64::ONE {
            2
        } else {
            0
        };
        (unsafe { _mm512_set1_epi64(t.0 as i64) }, kind)
    });
    let mut lane = 0;
    while lane + CHUNK <= len {
        let chunks: [&mut [F64; CHUNK]; N] = rows
            .each_mut()
            .map(|row| (&mut row[lane..lane + CHUNK]).try_into().unwrap());
        let mut v: RowVectors<N> = match &src {
            Some(src) => std::array::from_fn(|i| {
                let from: &[F64; CHUNK] = src[i][lane..lane + CHUNK].try_into().unwrap();
                std::array::from_fn(|k| load(from, k))
            }),
            None => std::array::from_fn(|i| std::array::from_fn(|k| load(&*chunks[i], k))),
        };
        kernel(&mut v, &tw, LANE_VECTORS);
        for i in 0..N {
            if (store_mask >> i) & 1 != 0 {
                for k in 0..LANE_VECTORS {
                    store(chunks[i], k, v[i][k]);
                }
            }
        }
        lane += CHUNK;
    }
    if lane < len {
        let rem = len - lane;
        if rem == 8 {
            let mut v: RowVectors<N> = std::array::from_fn(|i| {
                let v0 = match &src {
                    Some(src) => load(&src[i][lane..lane + 8], 0),
                    None => load(&rows[i][lane..lane + 8], 0),
                };
                [v0, unsafe { _mm512_setzero_si512() }]
            });
            kernel(&mut v, &tw, 1);
            for i in 0..N {
                if (store_mask >> i) & 1 != 0 {
                    store(&mut rows[i][lane..lane + 8], 0, v[i][0]);
                }
            }
        } else {
            let reg = lane / 8;
            let n = |k: usize| (rem - 8 * k).min(8);
            let vectors = rem.div_ceil(8);
            let mut v: RowVectors<N> = std::array::from_fn(|i| {
                std::array::from_fn(|k| match &src {
                    _ if k >= vectors => unsafe { _mm512_setzero_si512() },
                    Some(src) => load_prefix(src[i], reg + k, n(k)),
                    None => load_prefix(&*rows[i], reg + k, n(k)),
                })
            });
            match vectors {
                1 => kernel(&mut v, &tw, 1),
                _ => kernel(&mut v, &tw, LANE_VECTORS),
            }
            for i in 0..N {
                if (store_mask >> i) & 1 != 0 {
                    for k in 0..vectors {
                        store_prefix(rows[i], reg + k, n(k), v[i][k]);
                    }
                }
            }
        }
    }
}

fn butterfly_fused_3layer(block: &mut [F64], src: Option<&[F64]>, t: &[F64; 7], eighth: usize, num_ntts: usize) {
    fused_rows::<8>(block, src, eighth, num_ntts, |src, rows| {
        fused_lanes_avx512::<8, 7>(src, rows, t, |v, t, vecs| {
            butterfly_regs(v, 0, 4, t[0], vecs);
            butterfly_regs(v, 1, 5, t[0], vecs);
            butterfly_regs(v, 2, 6, t[0], vecs);
            butterfly_regs(v, 3, 7, t[0], vecs);
            butterfly_regs(v, 0, 2, t[1], vecs);
            butterfly_regs(v, 1, 3, t[1], vecs);
            butterfly_regs(v, 4, 6, t[2], vecs);
            butterfly_regs(v, 5, 7, t[2], vecs);
            butterfly_regs(v, 0, 1, t[3], vecs);
            butterfly_regs(v, 2, 3, t[4], vecs);
            butterfly_regs(v, 4, 5, t[5], vecs);
            butterfly_regs(v, 6, 7, t[6], vecs);
        });
    });
}

/// Pruned 3-layer butterfly for sparse query reconstruction: skips dead sub-blocks' Layer+1/+2
/// butterflies and dead stores (`mask` bit `i` = sub-block `i` has >= 1 live queried row).
fn butterfly_fused_3layer_masked(
    block: &mut [F64],
    src: Option<&[F64]>,
    t: &[F64; 7],
    eighth: usize,
    num_ntts: usize,
    mask: u8,
) {
    if mask == 0xFF {
        return butterfly_fused_3layer(block, src, t, eighth, num_ntts);
    }
    let need_lo = (mask & 0x0F) != 0;
    let need_hi = (mask & 0xF0) != 0;
    fused_rows::<8>(block, src, eighth, num_ntts, |src, rows| {
        fused_lanes_avx512_masked::<8, 7>(src, rows, t, mask, |v, t, vecs| {
            butterfly_regs(v, 0, 4, t[0], vecs);
            butterfly_regs(v, 1, 5, t[0], vecs);
            butterfly_regs(v, 2, 6, t[0], vecs);
            butterfly_regs(v, 3, 7, t[0], vecs);
            if need_lo {
                butterfly_regs(v, 0, 2, t[1], vecs);
                butterfly_regs(v, 1, 3, t[1], vecs);
                if (mask & 0x03) != 0 {
                    butterfly_regs(v, 0, 1, t[3], vecs);
                }
                if (mask & 0x0C) != 0 {
                    butterfly_regs(v, 2, 3, t[4], vecs);
                }
            }
            if need_hi {
                butterfly_regs(v, 4, 6, t[2], vecs);
                butterfly_regs(v, 5, 7, t[2], vecs);
                if (mask & 0x30) != 0 {
                    butterfly_regs(v, 4, 5, t[5], vecs);
                }
                if (mask & 0xC0) != 0 {
                    butterfly_regs(v, 6, 7, t[6], vecs);
                }
            }
        });
    });
}

fn butterfly_fused_2layer(block: &mut [F64], src: Option<&[F64]>, t: &[F64; 3], quarter: usize, num_ntts: usize) {
    fused_rows::<4>(block, src, quarter, num_ntts, |src, rows| {
        fused_lanes_avx512::<4, 3>(src, rows, t, |v, t, vecs| {
            butterfly_regs(v, 0, 2, t[0], vecs);
            butterfly_regs(v, 1, 3, t[0], vecs);
            butterfly_regs(v, 0, 1, t[1], vecs);
            butterfly_regs(v, 2, 3, t[2], vecs);
        });
    });
}

fn butterfly_fused_2layer_masked(
    block: &mut [F64],
    src: Option<&[F64]>,
    t: &[F64; 3],
    quarter: usize,
    num_ntts: usize,
    mask: u8,
) {
    if mask == 0x0F {
        return butterfly_fused_2layer(block, src, t, quarter, num_ntts);
    }
    fused_rows::<4>(block, src, quarter, num_ntts, |src, rows| {
        fused_lanes_avx512_masked::<4, 3>(src, rows, t, mask, |v, t, vecs| {
            butterfly_regs(v, 0, 2, t[0], vecs);
            butterfly_regs(v, 1, 3, t[0], vecs);
            if (mask & 0x03) != 0 {
                butterfly_regs(v, 0, 1, t[1], vecs);
            }
            if (mask & 0x0C) != 0 {
                butterfly_regs(v, 2, 3, t[2], vecs);
            }
        });
    });
}

fn butterfly_1layer(block: &mut [F64], twiddle: F64, half: usize, num_ntts: usize) {
    let (top, bot) = block.split_at_mut(half * num_ntts);
    if twiddle == F64::ZERO {
        for (v, &u) in bot.iter_mut().zip(top.iter()) {
            *v += u;
        }
        return;
    }
    let tw = unsafe { _mm512_set1_epi64(twiddle.0 as i64) };
    for r in 0..half {
        let off = r * num_ntts;
        let t = &mut top[off..off + num_ntts];
        let b = &mut bot[off..off + num_ntts];
        let vecs = num_ntts / 8;
        for i in 0..vecs {
            let u = load_prefix(t, i, 8);
            let v = load_prefix(b, i, 8);
            let nu = mul_xor_avx512(u, v, tw);
            store_prefix(t, i, 8, nu);
            store_prefix(b, i, 8, xor(v, nu));
        }
        let tail = num_ntts - 8 * vecs;
        if tail > 0 {
            let u = load_prefix(t, vecs, tail);
            let v = load_prefix(b, vecs, tail);
            let nu = mul_xor_avx512(u, v, tw);
            store_prefix(t, vecs, tail, nu);
            store_prefix(b, vecs, tail, xor(v, nu));
        }
    }
}

/// Transposed butterfly over `F64` lane slices: `s = u + v; u' = s; v' = s * t + v`.
pub fn transpose_butterfly_lanes(top: &mut [F64], bot: &mut [F64], twiddle: F64) {
    if twiddle == F64::ZERO {
        for (u, &v) in top.iter_mut().zip(bot.iter()) {
            *u += v;
        }
        return;
    }
    let tw = unsafe { _mm512_set1_epi64(twiddle.0 as i64) };
    let vecs = top.len() / 8;
    for i in 0..vecs {
        let u = load_prefix(top, i, 8);
        let v = load_prefix(bot, i, 8);
        let s = xor(u, v);
        store_prefix(top, i, 8, s);
        store_prefix(bot, i, 8, mul_xor_avx512(v, s, tw));
    }
    let tail = top.len() - 8 * vecs;
    if tail > 0 {
        let u = load_prefix(top, vecs, tail);
        let v = load_prefix(bot, vecs, tail);
        let s = xor(u, v);
        store_prefix(top, vecs, tail, s);
        store_prefix(bot, vecs, tail, mul_xor_avx512(v, s, tw));
    }
}

fn radix_layers(left: usize) -> usize {
    if left >= 3 && left != 4 {
        3
    } else if left >= 2 {
        2
    } else {
        1
    }
}

fn for_each_block(num_blocks: usize, log_rows: usize, live: Option<&[usize]>, mut f: impl FnMut(usize, Option<&[usize]>)) {
    match live {
        None => (0..num_blocks).for_each(|b| f(b, None)),
        Some(rows) => rows
            .chunk_by(|a, b| a >> log_rows == b >> log_rows)
            .for_each(|run| f(run[0] >> log_rows, Some(run))),
    }
}

fn run_layers(
    ntt: &AdditiveNttF64,
    buf: &mut [F64],
    mut src: Option<&[F64]>,
    log_d: usize,
    num_ntts: usize,
    first_layer: usize,
    outer_log: usize,
    sub_idx: usize,
    live: Option<&[usize]>,
) {
    if let Some(src) = src.filter(|_| first_layer >= log_d) {
        buf.copy_from_slice(src);
    }
    let mut layer = first_layer;
    while layer < log_d {
        let num_blocks_in_buf = 1usize << (layer - outer_log);
        let block_size = 1usize << (log_d - layer);
        let block_elems = block_size * num_ntts;
        let global = |b: usize| sub_idx * num_blocks_in_buf + b;
        let radix = radix_layers(log_d - layer);
        if radix == 3 {
            let eighth = block_size >> 3;
            let sub_shift = log_d - layer - 3;
            for_each_block(num_blocks_in_buf, log_d - layer, live, |b, run| {
                let g = global(b);
                let t = [
                    ntt.twiddle(layer, g),
                    ntt.twiddle(layer + 1, 2 * g),
                    ntt.twiddle(layer + 1, 2 * g + 1),
                    ntt.twiddle(layer + 2, 4 * g),
                    ntt.twiddle(layer + 2, 4 * g + 1),
                    ntt.twiddle(layer + 2, 4 * g + 2),
                    ntt.twiddle(layer + 2, 4 * g + 3),
                ];
                let start = b * block_elems;
                if let Some(run) = run {
                    let mut mask = 0u8;
                    for &r in run {
                        mask |= 1u8 << ((r >> sub_shift) & 7);
                    }
                    butterfly_fused_3layer_masked(
                        &mut buf[start..start + block_elems],
                        src.map(|s| &s[start..start + block_elems]),
                        &t,
                        eighth,
                        num_ntts,
                        mask,
                    );
                } else {
                    butterfly_fused_3layer(
                        &mut buf[start..start + block_elems],
                        src.map(|s| &s[start..start + block_elems]),
                        &t,
                        eighth,
                        num_ntts,
                    );
                }
            });
            layer += 3;
        } else if radix == 2 {
            let quarter = block_size >> 2;
            let sub_shift = log_d - layer - 2;
            for_each_block(num_blocks_in_buf, log_d - layer, live, |b, run| {
                let g = global(b);
                let t = [
                    ntt.twiddle(layer, g),
                    ntt.twiddle(layer + 1, 2 * g),
                    ntt.twiddle(layer + 1, 2 * g + 1),
                ];
                let start = b * block_elems;
                if let Some(run) = run {
                    let mut mask = 0u8;
                    for &r in run {
                        mask |= 1u8 << ((r >> sub_shift) & 3);
                    }
                    butterfly_fused_2layer_masked(
                        &mut buf[start..start + block_elems],
                        src.map(|s| &s[start..start + block_elems]),
                        &t,
                        quarter,
                        num_ntts,
                        mask,
                    );
                } else {
                    butterfly_fused_2layer(
                        &mut buf[start..start + block_elems],
                        src.map(|s| &s[start..start + block_elems]),
                        &t,
                        quarter,
                        num_ntts,
                    );
                }
            });
            layer += 2;
        } else {
            let half = block_size >> 1;
            for_each_block(num_blocks_in_buf, log_d - layer, live, |b, _| {
                let tw = ntt.twiddle(layer, global(b));
                let start = b * block_elems;
                if let Some(s) = src {
                    buf[start..start + block_elems].copy_from_slice(&s[start..start + block_elems]);
                }
                butterfly_1layer(&mut buf[start..start + block_elems], tw, half, num_ntts);
            });
            layer += 1;
        }
        src = None;
    }
}

// ============================================================================
// Plan & Encodes (THP-backed!)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub log_d: usize,
    pub num_ntts: usize,
    pub start: usize,
    pub deep_start: usize,
    pub max_g: usize,
}

fn fit(words: usize, num_ntts: usize) -> usize {
    (words / num_ntts).max(2).ilog2() as usize
}

fn par_log(log_d: usize) -> usize {
    if log_d >= 12 {
        log2_strict_usize(parallel::num_threads().next_power_of_two()).min(log_d - 8)
    } else {
        0
    }
}

impl Plan {
    pub fn new(log_d: usize, num_ntts: usize, start: usize) -> Self {
        let deep = if log_d - start <= fit(L3_WORDS, num_ntts) {
            fit(L3_WORDS, num_ntts)
        } else {
            fit(L2_WORDS, num_ntts)
        };
        let deep_start = log_d.saturating_sub(deep).max(par_log(log_d)).max(start);
        Self {
            log_d,
            num_ntts,
            start,
            deep_start,
            max_g: fit(L2_WORDS, num_ntts),
        }
    }

    #[cfg(any(turbo_avx512, turbo_avx2))]
    fn reads_lanes(&self) -> bool {
        let g = (self.deep_start - self.start).min(self.max_g);
        self.start < self.deep_start && self.num_ntts.is_multiple_of(8) && self.log_d - self.start - g >= LOG_BATCH
    }

    #[cfg(any(turbo_avx512, turbo_avx2))]
    fn rebuilds_from_lanes(&self) -> bool {
        self.reads_lanes() && self.deep_start - self.start <= self.max_g
    }

    fn log_sub(&self) -> usize {
        self.log_d - self.deep_start
    }

    fn sub_len(&self) -> usize {
        self.num_ntts << self.log_sub()
    }

    #[cfg(turbo_avx512)]
    fn log_task(&self) -> usize {
        self.log_sub().max(self.max_g.min(self.log_d - par_log(self.log_d)))
    }

    #[cfg(turbo_avx512)]
    fn fuses_rows(&self) -> bool {
        0 < self.deep_start && self.deep_start < self.log_d
    }

    #[cfg(turbo_avx512)]
    fn log_handover_rows(&self) -> usize {
        let log_tasks = (4 * parallel::num_threads()).next_power_of_two().ilog2() as usize;
        self.log_d - log_tasks.min(self.log_d)
    }
}

// `Ef` holds EF's crate-private `Codeword`, which only this crate builds and reads.
#[allow(private_interfaces)]
pub enum TurboCodeword {
    Whole(Vec<F64>, Plan),
    BeforeDeep(Vec<F64>, Plan),
    /// Half-coset streamed for `> 1 GiB` codewords (e.g. Rate 1/4 `XMSS=1400`): zero codeword kept in RAM!
    Nothing(Plan, usize),
    /// AVX2: what EF's own encode kept (its plan, its deep pass deferred as EF defers it), for EF's opening to read
    /// rows from. The domain is `2^log_d` rows.
    #[cfg(turbo_avx2)]
    Ef(crate::ntt_ef::Codeword, usize),
}

impl TurboCodeword {
    /// Reclaim the underlying THP buffer for zero-syscall reuse across proofs (if kept).
    pub fn into_uninit_buf(self) -> Option<Vec<MaybeUninit<F64>>> {
        match self {
            Self::Whole(v, _) | Self::BeforeDeep(v, _) => Some(into_uninit_vec(v)),
            Self::Nothing(..) => None,
            #[cfg(turbo_avx2)]
            Self::Ef(..) => None,
        }
    }

    /// Whether none of the codeword was kept, so an opening rebuilds its rows from the message.
    pub fn keeps_nothing(&self) -> bool {
        match self {
            Self::Nothing(..) => true,
            #[cfg(turbo_avx2)]
            Self::Ef(kept, _) => matches!(kept, crate::ntt_ef::Codeword::Nothing(..)),
            _ => false,
        }
    }
}

/// Fill stage tile for 8 lanes × 8 residues using AVX-512 `transpose8`.
#[inline(always)]
fn fill_stage_tiles(
    stage: &mut [F64],
    msg: &[F64],
    t0: usize,
    log_step: usize,
    msg_rows: usize,
    n_lanes: usize,
    row_words: usize,
    octet: usize,
) {
    let rows = stage.len() / (BATCH * 8);
    let pad = row_words - n_lanes;
    let block = |k: usize| row_words - 1 - (8 * octet + k);
    let pad_lines = (0..8).filter(|k| 8 * octet + k < pad).fold(0u8, |m, k| m | (1 << k));
    for i in 0..rows {
        let pf = i + 4;
        if pf < rows {
            let pf_off = t0 + (pf << log_step);
            for k in 0..8 {
                if (pad_lines >> k) & 1 == 0 {
                    let off = block(k) * msg_rows + pf_off;
                    unsafe {
                        _mm_prefetch::<_MM_HINT_T0>(msg.as_ptr().add(off).cast::<i8>());
                    }
                }
            }
        }
        let r: [__m512i; 8] = std::array::from_fn(|k| {
            if (pad_lines >> k) & 1 == 1 {
                unsafe { _mm512_setzero_si512() }
            } else {
                let off = block(k) * msg_rows + t0 + (i << log_step);
                load(&msg[off..], 0)
            }
        });
        let cols = transpose8(r);
        for (s, col) in cols.into_iter().enumerate() {
            store(stage, i * BATCH + s, col);
        }
    }
}

#[cfg(turbo_avx512)]
fn transpose_lane_major(out: &mut [MaybeUninit<F64>], msg: &[F64], n_lanes: usize, row_words: usize, log_rows: usize) {
    let rows = 1usize << log_rows;
    const TILE_WORDS: usize = 4096;
    let tile_rows = (1usize << (TILE_WORDS / row_words).ilog2()).min(rows);
    let pad = row_words - n_lanes;
    let stream = out.len() >= (1 << 20);
    parallel::chunks_mut(out, tile_rows * row_words, |t, out_tile| {
        with_scratch(out_tile.len(), |tile| {
            let r0 = t * tile_rows;
            for lane in 0..row_words {
                let slots = tile[lane..].iter_mut().step_by(row_words);
                if lane < pad {
                    slots.for_each(|s| *s = F64::ZERO);
                } else {
                    let src = &msg[(row_words - 1 - lane) * rows + r0..][..tile_rows];
                    for (s, &w) in slots.zip(src) {
                        *s = w;
                    }
                }
            }
            if stream {
                // SAFETY: the region is local to this task (or statement) and drops before the memory it writes is read.
                unsafe { Stream::new() }.copy(out_tile, tile);
            } else {
                out_tile.write_copy_of_slice(tile);
            }
        });
    });
}

/// Encode a lane-major message (`n_lanes <= row_words`) with THP codeword buffer and hand finished
/// rows to `on_rows` while hot in L2! Always keeps `BeforeDeep` (or `Whole` for small batches).
pub fn encode_lane_major_thp(
    ntt: &AdditiveNttF64,
    msg: &[F64],
    n_lanes: usize,
    row_words: usize,
    log_inv_rate: usize,
    on_rows: &(dyn Fn(usize, &[F64]) + Sync),
) -> TurboCodeword {
    encode_lane_major_reusing(ntt, msg, n_lanes, row_words, log_inv_rate, &mut None, on_rows)
}

/// The largest L0 codeword the commit keeps whole, EF's (#986): kept, its size adds to the peak memory and saves the
/// opening a rebuild of its rows from the message. Above it the commit streams half cosets and keeps nothing.
#[cfg(any(turbo_avx512, turbo_avx2))]
const KEEP_CODEWORD_MAX_BYTES: usize = 1 << 32;

/// A codeword buffer of `len` words: `slot`'s if it holds that many, else a zeroed one, whose pages the OS maps
/// on first write.
///
/// The codeword slots (`PcsWorkspace::codeword_buf`, `l1_codeword_buf`) only ever receive a finished codeword's
/// words ([`TurboCodeword::into_uninit_buf`]), whose length is the initialized prefix: so a buffer at least `len`
/// long holds `len` initialized words.
#[cfg(any(turbo_neon, turbo_avx2))]
fn take_or_zero(slot: &mut Option<Vec<MaybeUninit<F64>>>, len: usize) -> Vec<F64> {
    match slot.take() {
        Some(mut v) if v.len() >= len => {
            v.truncate(len);
            // SAFETY: the first `len` words are initialized, by the slots' invariant above.
            unsafe { assume_init_vec(v) }
        }
        _ => vec![F64::ZERO; len],
    }
}

#[cfg(any(turbo_neon, turbo_avx2))]
fn as_uninit(words: &mut [F64]) -> &mut [MaybeUninit<F64>] {
    // SAFETY: same layout; writes through it keep every word initialized.
    unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), words.len()) }
}

/// The twiddles of EF's NTT as compiled here ([`crate::ntt_ef`]) for a `2^log_d`-row domain, built once a size.
#[cfg(any(turbo_neon, turbo_avx2))]
fn ef_ntt(log_d: usize) -> std::sync::Arc<crate::ntt_ef::AdditiveNttF64> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};
    static CACHE: OnceLock<Mutex<HashMap<usize, Arc<crate::ntt_ef::AdditiveNttF64>>>> = OnceLock::new();
    let mut cache = CACHE.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    Arc::clone(cache.entry(log_d).or_insert_with(|| Arc::new(crate::ntt_ef::AdditiveNttF64::standard(log_d))))
}

/// Same as [`encode_lane_major_thp`], reusing a pre-faulted THP codeword buffer if provided.
/// For codewords `> 1 GiB` (e.g., Rate 1/4 `XMSS=1400`), encodes half of the cosets at a time in a
/// half-size THP buffer and drops it immediately (`TurboCodeword::Nothing`), cutting Peak RSS by ~2 GiB!
///
/// On NEON the transform is EF's own encode ([`crate::ntt_ef`]: the AVX-512-shaped fused kernels run at 0.67-0.78x
/// EF's there, the transform being compute bound on Apple silicon), which reads the lane-major message itself and
/// hands each deep sub-block's rows to `on_rows` while they are in cache, into a reused buffer kept whole.
pub fn encode_lane_major_reusing(
    ntt: &AdditiveNttF64,
    msg: &[F64],
    n_lanes: usize,
    row_words: usize,
    log_inv_rate: usize,
    buf_reuse: &mut Option<Vec<MaybeUninit<F64>>>,
    on_rows: &(dyn Fn(usize, &[F64]) + Sync),
) -> TurboCodeword {
    #[cfg(turbo_avx512)]
    return encode_lane_major_fused(ntt, msg, n_lanes, row_words, log_inv_rate, buf_reuse, on_rows);
    #[cfg(any(turbo_neon, turbo_avx2))]
    {
        assert!(n_lanes > 0 && n_lanes <= row_words, "n_lanes must lie in 1..={row_words}");
        assert!(msg.len().is_multiple_of(n_lanes), "msg must hold whole lanes");
        let msg_rows = msg.len() / n_lanes;
        assert!(msg_rows > 0 && msg_rows.is_power_of_two(), "msg_rows must be a power of two");
        let log_rows = log2_strict_usize(msg_rows);
        let plan = Plan::new(log_rows + log_inv_rate, row_words, log_inv_rate);
        let _ = ntt;
        // Above `KEEP_CODEWORD_MAX_BYTES`, as EF's commit and the AVX-512 one do: encode by half cosets, keep nothing, and let the
        // opening rebuild its rows from the message. (On Apple silicon EF keeps it whole, and so does NEON here.)
        #[cfg(turbo_avx2)]
        if (row_words << plan.log_d) * size_of::<F64>() > KEEP_CODEWORD_MAX_BYTES && plan.rebuilds_from_lanes() {
            drop(buf_reuse.take());
            let kept = ef_ntt(plan.log_d).encode_lane_major(
                msg,
                n_lanes,
                row_words,
                log_inv_rate,
                crate::ntt_ef::Keep::Nothing,
                on_rows,
            );
            return TurboCodeword::Ef(kept, plan.log_d);
        }
        let mut data = take_or_zero(buf_reuse, row_words << plan.log_d);
        crate::ntt_ef::encode_lane_major_into(
            &ef_ntt(plan.log_d),
            as_uninit(&mut data),
            msg,
            n_lanes,
            row_words,
            log_inv_rate,
            on_rows,
        );
        TurboCodeword::Whole(data, plan)
    }
}

/// [`encode_lane_major_reusing`] on the AVX-512 kernels: the Merkle hashing fused into the deep pass, and above
/// 1 GiB the codeword streamed by half cosets rather than kept.
#[cfg(turbo_avx512)]
fn encode_lane_major_fused(
    ntt: &AdditiveNttF64,
    msg: &[F64],
    n_lanes: usize,
    row_words: usize,
    log_inv_rate: usize,
    buf_reuse: &mut Option<Vec<MaybeUninit<F64>>>,
    on_rows: &(dyn Fn(usize, &[F64]) + Sync),
) -> TurboCodeword {
    assert!(n_lanes > 0 && n_lanes <= row_words, "n_lanes must lie in 1..={row_words}");
    assert!(msg.len().is_multiple_of(n_lanes), "msg must hold whole lanes");
    let msg_rows = msg.len() / n_lanes;
    assert!(msg_rows > 0 && msg_rows.is_power_of_two(), "msg_rows must be a power of two");
    let log_rows = log2_strict_usize(msg_rows);
    let log_d = log_rows + log_inv_rate;
    let plan = Plan::new(log_d, row_words, log_inv_rate);
    let total_words = (1usize << log_d) * row_words;
    let total_bytes = total_words * std::mem::size_of::<F64>();

    // Half-coset streaming path above `KEEP_CODEWORD_MAX_BYTES` (4 GiB, as EF since #986):
    // Holds only half the cosets in RAM, streams deep+Merkle, and drops buffer before `bus` runs!
    if total_bytes > KEEP_CODEWORD_MAX_BYTES && plan.fuses_rows() && plan.rebuilds_from_lanes() {
        let g = plan.deep_start - plan.start;
        let log_step = log_d - plan.start - g;
        let rows = 1usize << g;
        let step = 1usize << log_step;
        let n_cosets = 1usize << log_inv_rate;
        let half_cosets = n_cosets / 2;
        let half_words = half_cosets * msg_rows * row_words;
        let width = BATCH * 8;
        let group_len = rows * width;
        let log_task = plan.log_task();
        let outer = plan.log_d - log_task;
        let task_len = plan.num_ntts << log_task;
        let tasks_per_half = half_words / task_len;
        let mut buf = crate::huge::uninit_huge_vec::<F64>(half_words);
        let base = SendPtr(buf.as_mut_ptr().cast::<F64>());

        for first_coset in (0..n_cosets).step_by(half_cosets).rev() {
            parallel::for_each_chunk(step / BATCH, |lo, hi| {
                with_scratch(2 * group_len, |all| {
                    let (stage, scratch) = all.split_at_mut(group_len);
                    // SAFETY: the region is local to this task (or statement) and drops before the memory it writes is read.
                    let stream = unsafe { Stream::new() };
                    for t in lo..hi {
                        let r = t * BATCH;
                        for octet in 0..row_words / 8 {
                            fill_stage_tiles(stage, msg, r, log_step, msg_rows, n_lanes, row_words, octet);
                            for local_blk in (0..half_cosets).rev() {
                                let blk = first_coset + local_blk;
                                run_layers(
                                    ntt,
                                    scratch,
                                    Some(stage),
                                    plan.start + g,
                                    width,
                                    plan.start,
                                    plan.start,
                                    blk,
                                    None,
                                );
                                let dst0 = (local_blk * msg_rows + r) * row_words + 8 * octet;
                                for (i, row) in scratch.chunks_exact(width).enumerate() {
                                    for (k, piece) in row.chunks_exact(8).enumerate() {
                                        unsafe {
                                            stream_line_f64(&stream, base.add(dst0 + (i * step + k) * row_words), piece);
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
            });

            let ready = unsafe { buf.assume_init_ref() };
            let first_task = (first_coset * msg_rows) >> log_task;
            parallel::for_each_chunk(tasks_per_half, |lo, hi| {
                with_scratch(task_len, |scratch| {
                    for lt in lo..hi {
                        let task = first_task + lt;
                        let words = &ready[lt * task_len..(lt + 1) * task_len];
                        run_layers(ntt, scratch, Some(words), plan.log_d, plan.num_ntts, plan.deep_start, outer, task, None);
                        on_rows(task << log_task, scratch);
                    }
                });
            });
        }
        return TurboCodeword::Nothing(plan, n_lanes);
    }

    let mut buf = take_or_alloc_huge::<F64>(buf_reuse, total_words);
    let base = SendPtr(buf.as_mut_ptr().cast::<F64>());

    let mut cur_layer = plan.start;
    let mut from_lanes = true;

    if !plan.reads_lanes() {
        transpose_lane_major(&mut buf[..msg_rows * row_words], msg, n_lanes, row_words, log_rows);
        from_lanes = false;
    }

    // Gathered passes
    while cur_layer < plan.deep_start {
        let g = (plan.deep_start - cur_layer).min(plan.max_g);
        let log_step = log_d - cur_layer - g;
        let rows = 1usize << g;
        let step = 1usize << log_step;
        let block_rows = 1usize << (log_d - cur_layer);
        let n_blocks = (1usize << log_d) / block_rows;
        let stream_lines = row_words.is_multiple_of(8) && total_words >= (1 << 20);

        if from_lanes {
            let width = BATCH * 8;
            let group_len = rows * width;
            parallel::for_each_chunk(step / BATCH, |lo, hi| {
                with_scratch(2 * group_len, |all| {
                    let (stage, scratch) = all.split_at_mut(group_len);
                    // SAFETY: the region is local to this task (or statement) and drops before the memory it writes is read.
                    let stream = stream_lines.then(|| unsafe { Stream::new() });
                    for t in lo..hi {
                        let r = t * BATCH;
                        for octet in 0..row_words / 8 {
                            fill_stage_tiles(stage, msg, r, log_step, msg_rows, n_lanes, row_words, octet);
                            for blk in (0..n_blocks).rev() {
                                run_layers(ntt, scratch, Some(stage), cur_layer + g, width, cur_layer, cur_layer, blk, None);
                                let dst0 = (blk * block_rows + r) * row_words + 8 * octet;
                                for (i, row) in scratch.chunks_exact(width).enumerate() {
                                    for (k, piece) in row.chunks_exact(8).enumerate() {
                                        unsafe {
                                            let at = base.add(dst0 + (i * step + k) * row_words);
                                            if let Some(ref s) = stream {
                                                stream_line_f64(s, at, piece);
                                            } else {
                                                at.copy_from_nonoverlapping(piece.as_ptr(), 8);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
            });
            from_lanes = false;
        } else {
            let group_len = rows * row_words;
            let from_in_place = cur_layer == plan.start;
            let piece = if stream_lines { 8 } else { row_words };
            parallel::for_each_chunk(step, |lo, hi| {
                with_scratch(group_len + if from_in_place { group_len } else { 0 }, |all| {
                    let (stage, scratch) = if from_in_place {
                        all.split_at_mut(group_len)
                    } else {
                        all.split_at_mut(0)
                    };
                    // SAFETY: the region is local to this task (or statement) and drops before the memory it writes is read.
                    let stream = stream_lines.then(|| unsafe { Stream::new() });
                    for t in lo..hi {
                        if from_in_place {
                            let src_p = unsafe { base.0.cast_const().add(t * row_words) };
                            for (i, dst_r) in stage.chunks_exact_mut(row_words).enumerate() {
                                dst_r.copy_from_slice(unsafe {
                                    std::slice::from_raw_parts(src_p.add(i * step * row_words), row_words)
                                });
                            }
                        }
                        for blk in (0..n_blocks).rev() {
                            let dst0 = (blk * block_rows + t) * row_words;
                            if !from_in_place {
                                let src_p = unsafe { base.0.cast_const().add(dst0) };
                                for (i, dst_r) in scratch.chunks_exact_mut(row_words).enumerate() {
                                    dst_r.copy_from_slice(unsafe {
                                        std::slice::from_raw_parts(src_p.add(i * step * row_words), row_words)
                                    });
                                }
                            }
                            let src_arg = from_in_place.then_some(&*stage);
                            run_layers(ntt, scratch, src_arg, cur_layer + g, row_words, cur_layer, cur_layer, blk, None);
                            for (i, row) in scratch.chunks_exact(row_words).enumerate() {
                                for (k, p) in row.chunks_exact(piece).enumerate() {
                                    unsafe {
                                        let at = base.add(dst0 + i * step * row_words + k * piece);
                                        if let Some(ref s) = stream {
                                            stream_line_f64(s, at, p);
                                        } else {
                                            at.copy_from_nonoverlapping(p.as_ptr(), piece);
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
            });
        }
        cur_layer += g;
    }

    // Replicate if no gathered pass ran
    if plan.deep_start == plan.start {
        let block_words = msg_rows * row_words;
        let replicas = 1usize << plan.start;
        if replicas > 1 {
            let (first, rest) = buf.split_at_mut(block_words);
            let first_init = unsafe { first.assume_init_ref() };
            for rep in rest.chunks_exact_mut(block_words) {
                rep.write_copy_of_slice(first_init);
            }
        }
    }

    let mut data = unsafe { assume_init_vec(buf) };
    let fuses = plan.fuses_rows();
    let defer = fuses;

    // Deep pass
    if plan.deep_start < plan.log_d {
        let log_task = plan.log_task();
        let outer = plan.log_d - log_task;
        let task_len = plan.num_ntts << log_task;
        parallel::chunks_mut(&mut data, task_len, |task, words| {
            if defer {
                with_scratch(task_len, |scratch| {
                    run_layers(ntt, scratch, Some(&*words), plan.log_d, plan.num_ntts, plan.deep_start, outer, task, None);
                    on_rows(task << log_task, scratch);
                });
            } else {
                run_layers(ntt, words, None, plan.log_d, plan.num_ntts, plan.deep_start, outer, task, None);
                if fuses {
                    on_rows(task << log_task, words);
                }
            }
        });
    }

    if !fuses {
        let log_ho = plan.log_handover_rows();
        parallel::chunks_mut(&mut data, plan.num_ntts << log_ho, |i, rows| {
            on_rows(i << log_ho, rows);
        });
    }

    if defer {
        TurboCodeword::BeforeDeep(data, plan)
    } else {
        TurboCodeword::Whole(data, plan)
    }
}

/// Encode an interleaved row-major `F64` message (`msg` of `num_ntts` words/row), used for WHIR Levels 1..4.
pub fn encode_interleaved_thp(
    ntt: &AdditiveNttF64,
    msg: &[F64],
    num_ntts: usize,
    log_inv_rate: usize,
    on_rows: &(dyn Fn(usize, &[F64]) + Sync),
) -> TurboCodeword {
    encode_interleaved_reusing(ntt, msg, num_ntts, log_inv_rate, on_rows, &mut None)
}

/// Same as [`encode_interleaved_thp`], reusing a pre-faulted THP buffer from `reuse` when large!
///
/// On NEON the transform is EF's own in-place encode ([`crate::ntt_ef`]), which hands each deep sub-block's rows
/// to `on_rows` while they are in cache, kept whole.
pub fn encode_interleaved_reusing(
    ntt: &AdditiveNttF64,
    msg: &[F64],
    num_ntts: usize,
    log_inv_rate: usize,
    on_rows: &(dyn Fn(usize, &[F64]) + Sync),
    reuse: &mut Option<Vec<MaybeUninit<F64>>>,
) -> TurboCodeword {
    #[cfg(turbo_avx512)]
    return encode_interleaved_fused(ntt, msg, num_ntts, log_inv_rate, on_rows, reuse);
    #[cfg(any(turbo_neon, turbo_avx2))]
    {
        assert!(num_ntts > 0 && msg.len().is_multiple_of(num_ntts), "msg must hold whole interleaved rows");
        let msg_rows = msg.len() / num_ntts;
        assert!(msg_rows > 0 && msg_rows.is_power_of_two(), "msg_rows must be a power of two");
        let plan = Plan::new(log2_strict_usize(msg_rows) + log_inv_rate, num_ntts, log_inv_rate);
        // On AVX2, EF's own encode of a message held apart, as EF's WHIR commit runs it: it fills a buffer of its own
        // (no zeroing, no copy of the message in) and, off Apple silicon, defers the deep pass to the opening.
        #[cfg(turbo_avx2)]
        {
            let _ = (ntt, reuse);
            let kept = ef_ntt(plan.log_d).encode_interleaved_with(
                msg,
                num_ntts,
                log_inv_rate,
                primitives::REBUILD_OVER_STORE,
                on_rows,
            );
            return TurboCodeword::Ef(kept, plan.log_d);
        }
        #[allow(unreachable_code)]
        let mut data = take_or_zero(reuse, num_ntts << plan.log_d);
        // Tens of megabytes: copied across the pool rather than by the dispatching thread alone.
        const COPY: usize = 1 << 16;
        parallel::chunks_mut(&mut data[..msg.len()], COPY, |i, dst| dst.copy_from_slice(&msg[i * COPY..][..dst.len()]));
        let _ = ntt;
        crate::ntt_ef::encode_interleaved_in_place_with(&ef_ntt(plan.log_d), &mut data, num_ntts, log_inv_rate, on_rows);
        TurboCodeword::Whole(data, plan)
    }
}

/// [`encode_interleaved_reusing`] with the Merkle hashing fused into the deep pass: the AVX-512 kernels.
#[cfg(turbo_avx512)]
fn encode_interleaved_fused(
    ntt: &AdditiveNttF64,
    msg: &[F64],
    num_ntts: usize,
    log_inv_rate: usize,
    on_rows: &(dyn Fn(usize, &[F64]) + Sync),
    reuse: &mut Option<Vec<MaybeUninit<F64>>>,
) -> TurboCodeword {
    assert!(num_ntts > 0 && msg.len().is_multiple_of(num_ntts), "msg must hold whole interleaved rows");
    let msg_rows = msg.len() / num_ntts;
    assert!(msg_rows > 0 && msg_rows.is_power_of_two(), "msg_rows must be a power of two");
    let log_d = log2_strict_usize(msg_rows) + log_inv_rate;
    let plan = Plan::new(log_d, num_ntts, log_inv_rate);

    if plan.deep_start == plan.start && plan.fuses_rows() {
        let log_task = plan.log_task();
        let outer = plan.log_d - log_task;
        let task_len = num_ntts << log_task;
        let block_len = msg.len();
        parallel::for_each_chunk(1 << outer, |lo, hi| {
            with_scratch(task_len, |scratch| {
                for task in lo..hi {
                    let off = (task * task_len) % block_len;
                    let from = (task_len <= block_len).then(|| &msg[off..][..task_len]);
                    if from.is_none() {
                        for part in scratch.chunks_mut(block_len) {
                            part.copy_from_slice(&msg[..part.len()]);
                        }
                    }
                    run_layers(ntt, scratch, from, plan.log_d, num_ntts, plan.deep_start, outer, task, None);
                    on_rows(task << log_task, scratch);
                }
            });
        });
        return TurboCodeword::BeforeDeep(msg.to_vec(), plan);
    }

    let total_words = (1usize << log_d) * num_ntts;
    let mut buf = take_or_alloc_huge::<F64>(reuse, total_words);
    let base = SendPtr(buf.as_mut_ptr().cast::<F64>());
    let mut cur_layer = plan.start;
    let mut from_msg = true;

    while cur_layer < plan.deep_start {
        let g = (plan.deep_start - cur_layer).min(plan.max_g);
        let log_step = log_d - cur_layer - g;
        let rows = 1usize << g;
        let step = 1usize << log_step;
        let block_rows = 1usize << (log_d - cur_layer);
        let n_blocks = (1usize << log_d) / block_rows;
        let group_len = rows * num_ntts;
        let stream_lines = num_ntts.is_multiple_of(8) && total_words >= (1 << 20);
        let piece = if stream_lines { 8 } else { num_ntts };

        // Batch consecutive `t`s (`batch_t ∈ {8, 4, 2}` fitting in L2 `<= 256 KiB` stage + `256 KiB` scratch)
        // so L1_commit (`num_ntts=32, g=8, group_len=8192`) gets `batch_t = 4` (1 KiB contiguous NT bursts
        // and 4× fewer `run_layers` calls instead of 256 B strided scatters!).
        let batch_t = [8usize, 4, 2]
            .into_iter()
            .find(|&b| step >= b && step.is_multiple_of(b) && b * group_len <= (1 << 15))
            .unwrap_or(1);
        if from_msg && batch_t >= 2 {
            let batch_len = batch_t * group_len;
            parallel::for_each_chunk(step / batch_t, |lo, hi| {
                with_scratch(2 * batch_len, |all| {
                    let (stage, scratch) = all.split_at_mut(batch_len);
                    // SAFETY: the region is local to this task (or statement) and drops before the memory it writes is read.
                    let stream = stream_lines.then(|| unsafe { Stream::new() });
                    let row_stride = batch_t * num_ntts;
                    for bt in lo..hi {
                        let t0 = bt * batch_t;
                        for (i, dst_r) in stage.chunks_exact_mut(row_stride).enumerate() {
                            dst_r.copy_from_slice(&msg[(t0 + i * step) * num_ntts..][..row_stride]);
                        }
                        for blk in (0..n_blocks).rev() {
                            let dst0 = (blk * block_rows + t0) * num_ntts;
                            run_layers(
                                ntt,
                                scratch,
                                Some(&*stage),
                                cur_layer + g,
                                row_stride,
                                cur_layer,
                                cur_layer,
                                blk,
                                None,
                            );
                            for (i, row) in scratch.chunks_exact(row_stride).enumerate() {
                                let row_dst = dst0 + i * step * num_ntts;
                                if let Some(ref s) = stream {
                                    for (k, p) in row.chunks_exact(8).enumerate() {
                                        unsafe {
                                            stream_line_f64(s, base.add(row_dst + 8 * k), p);
                                        }
                                    }
                                } else {
                                    unsafe {
                                        base.add(row_dst).copy_from_nonoverlapping(row.as_ptr(), row_stride);
                                    }
                                }
                            }
                        }
                    }
                });
            });
            cur_layer += g;
            from_msg = false;
            continue;
        }

        parallel::for_each_chunk(step, |lo, hi| {
            with_scratch(group_len + if from_msg { group_len } else { 0 }, |all| {
                let (stage, scratch) = if from_msg {
                    all.split_at_mut(group_len)
                } else {
                    all.split_at_mut(0)
                };
                // SAFETY: the region is local to this task (or statement) and drops before the memory it writes is read.
                let stream = stream_lines.then(|| unsafe { Stream::new() });
                for t in lo..hi {
                    if from_msg {
                        for (i, dst_r) in stage.chunks_exact_mut(num_ntts).enumerate() {
                            dst_r.copy_from_slice(&msg[(t + i * step) * num_ntts..][..num_ntts]);
                        }
                    }
                    for blk in (0..n_blocks).rev() {
                        let dst0 = (blk * block_rows + t) * num_ntts;
                        if !from_msg {
                            let src_p = unsafe { base.0.cast_const().add(dst0) };
                            for (i, dst_r) in scratch.chunks_exact_mut(num_ntts).enumerate() {
                                dst_r.copy_from_slice(unsafe {
                                    std::slice::from_raw_parts(src_p.add(i * step * num_ntts), num_ntts)
                                });
                            }
                        }
                        let src_arg = from_msg.then_some(&*stage);
                        run_layers(ntt, scratch, src_arg, cur_layer + g, num_ntts, cur_layer, cur_layer, blk, None);
                        for (i, row) in scratch.chunks_exact(num_ntts).enumerate() {
                            for (k, p) in row.chunks_exact(piece).enumerate() {
                                unsafe {
                                    let at = base.add(dst0 + i * step * num_ntts + k * piece);
                                    if let Some(ref s) = stream {
                                        stream_line_f64(s, at, p);
                                    } else {
                                        at.copy_from_nonoverlapping(p.as_ptr(), piece);
                                    }
                                }
                            }
                        }
                    }
                }
            });
        });
        cur_layer += g;
        from_msg = false;
    }

    if plan.deep_start == plan.start {
        let block_words = msg.len();
        for rep in buf.chunks_exact_mut(block_words) {
            rep.write_copy_of_slice(msg);
        }
    }

    let mut data = unsafe { assume_init_vec(buf) };
    let fuses = plan.fuses_rows();
    let defer = fuses;

    if plan.deep_start < plan.log_d {
        let log_task = plan.log_task();
        let outer = plan.log_d - log_task;
        let task_len = num_ntts << log_task;
        parallel::chunks_mut(&mut data, task_len, |task, words| {
            if defer {
                with_scratch(task_len, |scratch| {
                    run_layers(ntt, scratch, Some(&*words), plan.log_d, num_ntts, plan.deep_start, outer, task, None);
                    on_rows(task << log_task, scratch);
                });
            } else {
                run_layers(ntt, words, None, plan.log_d, num_ntts, plan.deep_start, outer, task, None);
                if fuses {
                    on_rows(task << log_task, words);
                }
            }
        });
    }

    if !fuses {
        let log_ho = plan.log_handover_rows();
        parallel::chunks_mut(&mut data, num_ntts << log_ho, |i, rows| {
            on_rows(i << log_ho, rows);
        });
    }

    if defer {
        TurboCodeword::BeforeDeep(data, plan)
    } else {
        TurboCodeword::Whole(data, plan)
    }
}

/// Read back rows at sorted `positions` from a `TurboCodeword` (`msg` only used for `Nothing`).
pub fn codeword_rows(ntt: &AdditiveNttF64, cw: &TurboCodeword, msg: &[F64], positions: &[usize]) -> Vec<F64> {
    match cw {
        TurboCodeword::Whole(words, plan) => {
            let n = plan.num_ntts;
            let mut out = Vec::with_capacity(positions.len() * n);
            for &q in positions {
                out.extend_from_slice(&words[q * n..][..n]);
            }
            out
        }
        TurboCodeword::BeforeDeep(words, plan) => {
            let n = plan.num_ntts;
            let log_sub = plan.log_sub();
            let sub_len = plan.sub_len();
            let places: Vec<usize> = positions.iter().map(|q| q & ((1 << log_sub) - 1)).collect();
            let mut out = vec![F64::ZERO; positions.len() * n];
            let mut rest = &mut out[..];
            let mut at = 0;
            let mut parts: Vec<_> = positions
                .chunk_by(|a, b| a >> log_sub == b >> log_sub)
                .map(|run| {
                    let (head, tail) = std::mem::take(&mut rest).split_at_mut(run.len() * n);
                    rest = tail;
                    at += run.len();
                    (head, run, &places[at - run.len()..at])
                })
                .collect();
            parallel::chunks_mut(&mut parts, 1, |_, part| {
                let (dst, run, live) = &mut part[0];
                let sub_idx = run[0] >> log_sub;
                let src = &words[(sub_idx * sub_len) % words.len()..][..sub_len];
                with_scratch(sub_len, |scratch| {
                    run_layers(
                        ntt,
                        scratch,
                        Some(src),
                        plan.log_d,
                        n,
                        plan.deep_start,
                        plan.deep_start,
                        sub_idx,
                        Some(live),
                    );
                    for (dst_r, &p) in dst.chunks_exact_mut(n).zip(live.iter()) {
                        dst_r.copy_from_slice(&scratch[p * n..][..n]);
                    }
                });
            });
            out
        }
        #[cfg(turbo_avx2)]
        TurboCodeword::Ef(kept, log_d) => ef_ntt(*log_d).rows(kept, msg, positions),
        TurboCodeword::Nothing(plan, n_lanes) => {
            let n = plan.num_ntts;
            let log_sub = plan.log_sub();
            let g = plan.deep_start - plan.start;
            let rows = 1usize << g;
            let step = 1usize << log_sub;
            let msg_rows = 1usize << (plan.log_d - plan.start);
            assert!(
                step >= BATCH && n.is_multiple_of(8) && *n_lanes > 0 && *n_lanes <= n && msg.len() == *n_lanes * msg_rows,
                "invalid Nothing rebuild plan or msg length"
            );
            let width = BATCH * 8;
            let group_len = rows * width;

            // Collect distinct queried sub-blocks, grouped by coset.
            let mut subs: Vec<usize> = positions.iter().map(|q| q >> log_sub).collect();
            subs.dedup();
            let mut cosets: Vec<(usize, std::ops::Range<usize>, Vec<usize>)> = Vec::new();
            let mut next = 0usize;
            for run in subs.chunk_by(|a, b| (a >> g) == (b >> g)) {
                let coset = run[0] >> g;
                let keep_rows: Vec<usize> = run.iter().map(|s| s & (rows - 1)).collect();
                cosets.push((coset, next..next + run.len(), keep_rows));
                next += run.len();
            }

            let places: Vec<usize> = positions.iter().map(|q| q & ((1 << log_sub) - 1)).collect();
            let mut out = vec![F64::ZERO; positions.len() * n];
            let mut parts: Vec<(usize, usize, usize, &[usize])> = Vec::with_capacity(subs.len());
            let mut at = 0usize;
            for (i, run) in positions.chunk_by(|a, b| a >> log_sub == b >> log_sub).enumerate() {
                let live = &places[at..at + run.len()];
                parts.push((at, i, run[0] >> log_sub, live));
                at += run.len();
            }

            // L3-resident octet-by-octet rebuild + deep pass!
            // Each octet (`8` lanes) needs only `subs.len() * step * 8` words (~14 MiB on Rate 1/4),
            // staying 100% hot in L3 cache (ZERO 84 MiB DRAM round-trip, ZERO 856-way WC-buffer
            // scatter: every `(coset, keep_row)` is a single contiguous 512 B L3 write!), and each
            // deep sub-block is only 128 KiB (L2-hot!) instead of 786 KiB!
            let prof = std::env::var_os("PROFILE").is_some();
            let mut t_rebuild = 0.0f64;
            let mut t_deep = 0.0f64;
            let oct_sub_len = step * 8;
            let mut built_oct = crate::huge::uninit_huge_vec::<F64>(subs.len() * oct_sub_len);
            let built_ptr = SendPtr(built_oct.as_mut_ptr().cast::<F64>());
            let out_ptr = SendPtr(out.as_mut_ptr());

            for octet in 0..n / 8 {
                let t0 = std::time::Instant::now();
                parallel::for_each_chunk(step / BATCH, |lo, hi| {
                    with_scratch(2 * group_len, |all| {
                        let (stage, scratch) = all.split_at_mut(group_len);
                        for t in lo..hi {
                            let r = t * BATCH;
                            fill_stage_tiles(stage, msg, r, log_sub, msg_rows, *n_lanes, n, octet);
                            for (coset, range, keep_rows) in &cosets {
                                run_layers(
                                    ntt,
                                    scratch,
                                    Some(stage),
                                    plan.start + g,
                                    width,
                                    plan.start,
                                    plan.start,
                                    *coset,
                                    Some(keep_rows),
                                );
                                for (idx, &row_i) in keep_rows.iter().enumerate() {
                                    let row = &scratch[row_i * width..(row_i + 1) * width];
                                    let dst_off = (range.start + idx) * oct_sub_len + r * 8;
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(row.as_ptr(), built_ptr.add(dst_off), width);
                                    }
                                }
                            }
                        }
                    });
                });
                t_rebuild += t0.elapsed().as_secs_f64() * 1e3;

                let t1 = std::time::Instant::now();
                let built_slice = unsafe { built_oct.assume_init_ref() };
                parallel::for_each(parts.len(), |p_idx| {
                    let (row_base, i, sub_idx, live) = parts[p_idx];
                    let src = &built_slice[i * oct_sub_len..(i + 1) * oct_sub_len];
                    with_scratch(oct_sub_len, |scratch| {
                        run_layers(
                            ntt,
                            scratch,
                            Some(src),
                            plan.log_d,
                            8,
                            plan.deep_start,
                            plan.deep_start,
                            sub_idx,
                            Some(live),
                        );
                        for (k, &p) in live.iter().enumerate() {
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    scratch.as_ptr().add(p * 8),
                                    out_ptr.add((row_base + k) * n + 8 * octet),
                                    8,
                                );
                            }
                        }
                    });
                });
                t_deep += t1.elapsed().as_secs_f64() * 1e3;
            }
            if prof {
                println!(
                    "      [PROF nothing] subs={}/{} cosets={} step={} g={} n={} | rebuild={t_rebuild:.2} deep={t_deep:.2} ms",
                    subs.len(),
                    1usize << (plan.start + g),
                    cosets.len(),
                    step,
                    g,
                    n
                );
            }
            out
        }
    }
}

// ============================================================================
// Zero-Copy Pad-Aware AVX-512 8-Way Keccak-256 & CutTree Merkle Builder
// (100% byte-identical to EF's `pcs::merkle::CutTree` + `keccak256`!)
// ============================================================================

const UNIT: usize = 1 << 10;
const SCRATCH_LEAVES: usize = 256;
const CUT: usize = 4;
const CUT_FROM: usize = 1 << 12;
const ZERO_STATE: [u64; STATE_LANES] = [0; STATE_LANES];
#[cfg(any(turbo_avx512, turbo_neon))]
const RATE_LANES: usize = RATE / 8; // 17
#[cfg(any(turbo_avx512, turbo_neon))]
const PAD_FIRST_U64: u64 = 0x01;
#[cfg(any(turbo_avx512, turbo_neon))]
const END_BIT_U64: u64 = 0x80u64 << 56;

#[inline(always)]
#[cfg(turbo_avx512)]
unsafe fn xor5_512(a: __m512i, b: __m512i, c: __m512i, d: __m512i, e: __m512i) -> __m512i {
    unsafe {
        let t = _mm512_ternarylogic_epi64::<0x96>(a, b, c);
        _mm512_ternarylogic_epi64::<0x96>(t, d, e)
    }
}

/// Zero-spill in-place 8-way AVX-512 Keccak-f[1600] round (`<= 31` live ZMMs: `a[0..25]` stays
/// 100% register-pinned across all 24 rounds, eliminating the 25-ZMM `e` ping-pong buffer!).
#[inline(always)]
#[cfg(turbo_avx512)]
unsafe fn keccak_round_inplace_x8(a: &mut [__m512i; STATE_LANES], rc: u64) {
    unsafe {
        // Theta: c[0..5] (5 ZMMs) + d (1 ZMM) = 31 ZMMs live, then c[0..5] all die!
        let c0 = xor5_512(a[0], a[5], a[10], a[15], a[20]);
        let c1 = xor5_512(a[1], a[6], a[11], a[16], a[21]);
        let c2 = xor5_512(a[2], a[7], a[12], a[17], a[22]);
        let c3 = xor5_512(a[3], a[8], a[13], a[18], a[23]);
        let c4 = xor5_512(a[4], a[9], a[14], a[19], a[24]);

        macro_rules! xor_col {
            ($x:expr, $d:expr) => {{
                let d = $d;
                a[$x] = _mm512_xor_si512(a[$x], d);
                a[$x + 5] = _mm512_xor_si512(a[$x + 5], d);
                a[$x + 10] = _mm512_xor_si512(a[$x + 10], d);
                a[$x + 15] = _mm512_xor_si512(a[$x + 15], d);
                a[$x + 20] = _mm512_xor_si512(a[$x + 20], d);
            }};
        }
        xor_col!(0, _mm512_xor_si512(c4, _mm512_rol_epi64::<1>(c1)));
        xor_col!(1, _mm512_xor_si512(c0, _mm512_rol_epi64::<1>(c2)));
        xor_col!(2, _mm512_xor_si512(c1, _mm512_rol_epi64::<1>(c3)));
        xor_col!(3, _mm512_xor_si512(c2, _mm512_rol_epi64::<1>(c4)));
        xor_col!(4, _mm512_xor_si512(c3, _mm512_rol_epi64::<1>(c0)));

        // Rho + Pi in-place along the single 24-element cycle (only 2 scratch ZMMs!).
        let mut cur = a[1];
        macro_rules! step_pi {
            ($dst:expr, $rot:literal) => {{
                let next = a[$dst];
                a[$dst] = _mm512_rol_epi64::<$rot>(cur);
                cur = next;
            }};
        }
        step_pi!(10, 1);
        step_pi!(7, 3);
        step_pi!(11, 6);
        step_pi!(17, 10);
        step_pi!(18, 15);
        step_pi!(3, 21);
        step_pi!(5, 28);
        step_pi!(16, 36);
        step_pi!(8, 45);
        step_pi!(21, 55);
        step_pi!(24, 2);
        step_pi!(4, 14);
        step_pi!(15, 27);
        step_pi!(23, 41);
        step_pi!(19, 56);
        step_pi!(13, 8);
        step_pi!(12, 25);
        step_pi!(2, 43);
        step_pi!(20, 62);
        step_pi!(14, 18);
        step_pi!(22, 39);
        step_pi!(9, 61);
        step_pi!(6, 20);
        a[1] = _mm512_rol_epi64::<44>(cur);

        // Chi in-place row-by-row (only 2 scratch ZMMs!) + Iota on `a[0]`.
        for y in 0..5 {
            let b = 5 * y;
            let t0 = a[b];
            let t1 = a[b + 1];
            a[b] = _mm512_ternarylogic_epi64::<0xD2>(t0, t1, a[b + 2]);
            a[b + 1] = _mm512_ternarylogic_epi64::<0xD2>(t1, a[b + 2], a[b + 3]);
            a[b + 2] = _mm512_ternarylogic_epi64::<0xD2>(a[b + 2], a[b + 3], a[b + 4]);
            a[b + 3] = _mm512_ternarylogic_epi64::<0xD2>(a[b + 3], a[b + 4], t0);
            a[b + 4] = _mm512_ternarylogic_epi64::<0xD2>(a[b + 4], t0, t1);
        }
        a[0] = _mm512_xor_si512(a[0], _mm512_set1_epi64(rc as i64));
    }
}

/// Final round computing ONLY the 4 digest lanes `a[0..4]` (Keccak-256 output).
#[inline(always)]
#[cfg(turbo_avx512)]
unsafe fn keccak_final_row0_x8(a: &mut [__m512i; STATE_LANES], rc: u64) {
    unsafe {
        let c0 = xor5_512(a[0], a[5], a[10], a[15], a[20]);
        let c1 = xor5_512(a[1], a[6], a[11], a[16], a[21]);
        let c2 = xor5_512(a[2], a[7], a[12], a[17], a[22]);
        let c3 = xor5_512(a[3], a[8], a[13], a[18], a[23]);
        let c4 = xor5_512(a[4], a[9], a[14], a[19], a[24]);

        let b0 = _mm512_xor_si512(a[0], _mm512_xor_si512(c4, _mm512_rol_epi64::<1>(c1)));
        let b1 = _mm512_rol_epi64::<44>(_mm512_xor_si512(a[6], _mm512_xor_si512(c0, _mm512_rol_epi64::<1>(c2))));
        let b2 = _mm512_rol_epi64::<43>(_mm512_xor_si512(a[12], _mm512_xor_si512(c1, _mm512_rol_epi64::<1>(c3))));
        let b3 = _mm512_rol_epi64::<21>(_mm512_xor_si512(a[18], _mm512_xor_si512(c2, _mm512_rol_epi64::<1>(c4))));
        let b4 = _mm512_rol_epi64::<14>(_mm512_xor_si512(a[24], _mm512_xor_si512(c3, _mm512_rol_epi64::<1>(c0))));

        a[0] = _mm512_xor_si512(
            _mm512_ternarylogic_epi64::<0xD2>(b0, b1, b2),
            _mm512_set1_epi64(rc as i64),
        );
        a[1] = _mm512_ternarylogic_epi64::<0xD2>(b1, b2, b3);
        a[2] = _mm512_ternarylogic_epi64::<0xD2>(b2, b3, b4);
        a[3] = _mm512_ternarylogic_epi64::<0xD2>(b3, b4, b0);
    }
}

#[inline(always)]
#[cfg(turbo_avx512)]
unsafe fn keccak_permute_x8(a: &mut [__m512i; STATE_LANES]) {
    unsafe {
        for &rc in &RC {
            keccak_round_inplace_x8(a, rc);
        }
    }
}

#[inline(always)]
#[cfg(turbo_avx512)]
unsafe fn keccak_permute_first_row_x8(a: &mut [__m512i; STATE_LANES]) {
    unsafe {
        for &rc in &RC[..RC.len() - 1] {
            keccak_round_inplace_x8(a, rc);
        }
        keccak_final_row0_x8(a, RC[RC.len() - 1]);
    }
}

#[inline(always)]
#[cfg(turbo_avx512)]
unsafe fn store_digests_x8(st: &[__m512i; STATE_LANES], out: &mut [MaybeUninit<Hash>]) {
    unsafe {
        let zero = _mm512_setzero_si512();
        let rows = transpose8([st[0], st[1], st[2], st[3], zero, zero, zero, zero]);
        let dst = out.as_mut_ptr().cast::<u8>();
        for k in 0..4 {
            _mm512_storeu_si512(
                dst.add(64 * k).cast(),
                _mm512_shuffle_i64x2::<0x44>(rows[2 * k], rows[2 * k + 1]),
            );
        }
    }
}

/// Absorb `count <= 17` virtual `u64` words starting at `block_w0` across 8 leaves directly from
/// `rows` (skipping leading `pad_words` zeroes and using scalar gather for single-word `w = 16`!).
#[inline(always)]
#[cfg(turbo_avx512)]
unsafe fn absorb_words_x8(
    st: &mut [__m512i; STATE_LANES],
    base_ptr: *const u64,
    row_words: usize,
    pad_words: usize,
    block_w0: usize,
    count: usize,
) {
    unsafe {
        let mut w = 0usize;
        while w < count {
            let m = (count - w).min(8);
            let vw0 = block_w0 + w;
            if vw0 + m <= pad_words {
                // Entire chunk lies in leading zero padding: zero loads, zero transposes!
                w += m;
                continue;
            }
            if m == 1 {
                // 17th word (`w == 16`) or 1-word tail: direct 8-lane gather (skips 24-op transpose8!).
                let src_w = vw0 - pad_words;
                let v = _mm512_set_epi64(
                    *base_ptr.add(7 * row_words + src_w) as i64,
                    *base_ptr.add(6 * row_words + src_w) as i64,
                    *base_ptr.add(5 * row_words + src_w) as i64,
                    *base_ptr.add(4 * row_words + src_w) as i64,
                    *base_ptr.add(3 * row_words + src_w) as i64,
                    *base_ptr.add(2 * row_words + src_w) as i64,
                    *base_ptr.add(row_words + src_w) as i64,
                    *base_ptr.add(src_w) as i64,
                );
                st[w] = _mm512_xor_si512(st[w], v);
            } else if vw0 >= pad_words {
                let src_w = vw0 - pad_words;
                let rows8 = if m == 8 {
                    std::array::from_fn(|l| _mm512_loadu_si512(base_ptr.add(l * row_words + src_w).cast()))
                } else {
                    let mask = ((1u32 << m) - 1) as __mmask8;
                    std::array::from_fn(|l| _mm512_maskz_loadu_epi64(mask, base_ptr.add(l * row_words + src_w).cast()))
                };
                let cols = transpose8(rows8);
                for k in 0..m {
                    st[w + k] = _mm512_xor_si512(st[w + k], cols[k]);
                }
            } else {
                // Rare straddling case (`pad_words % 8 != 0`): only `valid = m - skip` words are live.
                let skip = pad_words - vw0;
                let valid = m - skip;
                let mask = ((1u32 << valid) - 1) as __mmask8;
                let rows8 = std::array::from_fn(|l| _mm512_maskz_loadu_epi64(mask, base_ptr.add(l * row_words).cast()));
                let cols = transpose8(rows8);
                for k in 0..valid {
                    st[w + skip + k] = _mm512_xor_si512(st[w + skip + k], cols[k]);
                }
            }
            w += m;
        }
    }
}

#[inline(always)]
#[cfg(turbo_avx512)]
unsafe fn gather_word_x8(base_ptr: *const u64, row_words: usize, src_w: usize) -> __m512i {
    unsafe {
        _mm512_set_epi64(
            *base_ptr.add(7 * row_words + src_w) as i64,
            *base_ptr.add(6 * row_words + src_w) as i64,
            *base_ptr.add(5 * row_words + src_w) as i64,
            *base_ptr.add(4 * row_words + src_w) as i64,
            *base_ptr.add(3 * row_words + src_w) as i64,
            *base_ptr.add(2 * row_words + src_w) as i64,
            *base_ptr.add(row_words + src_w) as i64,
            *base_ptr.add(src_w) as i64,
        )
    }
}

#[inline(always)]
#[cfg(turbo_avx512)]
unsafe fn load_transpose8(base_ptr: *const u64, row_words: usize, src_w: usize) -> [__m512i; 8] {
    unsafe {
        let rows8 = std::array::from_fn(|l| _mm512_loadu_si512(base_ptr.add(l * row_words + src_w).cast()));
        transpose8(rows8)
    }
}

#[inline(always)]
#[cfg(turbo_avx512)]
unsafe fn xor_block17_x8(st: &mut [__m512i; STATE_LANES], base_ptr: *const u64, row_words: usize, src_w: usize) {
    unsafe {
        let c0 = load_transpose8(base_ptr, row_words, src_w);
        for k in 0..8 {
            st[k] = _mm512_xor_si512(st[k], c0[k]);
        }
        let c1 = load_transpose8(base_ptr, row_words, src_w + 8);
        for k in 0..8 {
            st[8 + k] = _mm512_xor_si512(st[8 + k], c1[k]);
        }
        st[16] = _mm512_xor_si512(st[16], gather_word_x8(base_ptr, row_words, src_w + 16));
    }
}

/// Branchless specialized 8-way AVX-512 Keccak-256 leaf hasher for L0 commits (`row_words=56, pad_words=8, ZERO_STATE`).
#[inline(never)]
#[cfg(turbo_avx512)]
unsafe fn hash_leaves_x8_rw56_pad8(rows: &[u64], groups: usize, out: &mut [MaybeUninit<Hash>]) {
    const RW: usize = 56;
    unsafe {
        let zero = _mm512_setzero_si512();
        let pad_first = _mm512_set1_epi64(PAD_FIRST_U64 as i64);
        let end_bit = _mm512_set1_epi64(END_BIT_U64 as i64);
        let mask5: __mmask8 = 0x1f;
        let ptr = rows.as_ptr();
        for g in 0..groups {
            let base = ptr.add(8 * g * RW);
            // Block 0: virtual [0..8] are zero padding, [8..16] = src[0..8], [16] = src[8].
            let mut st = [zero; STATE_LANES];
            let b0 = load_transpose8(base, RW, 0);
            st[8..16].copy_from_slice(&b0);
            st[16] = gather_word_x8(base, RW, 8);
            keccak_permute_x8(&mut st);

            // Block 1: src[9..26]
            xor_block17_x8(&mut st, base, RW, 9);
            keccak_permute_x8(&mut st);

            // Block 2: src[26..43]
            xor_block17_x8(&mut st, base, RW, 26);
            keccak_permute_x8(&mut st);

            // Final block (rem = 13): src[43..56]
            let c0 = load_transpose8(base, RW, 43);
            for k in 0..8 {
                st[k] = _mm512_xor_si512(st[k], c0[k]);
            }
            let r5 = std::array::from_fn(|l| _mm512_maskz_loadu_epi64(mask5, base.add(l * RW + 51).cast()));
            let c1 = transpose8(r5);
            for k in 0..5 {
                st[8 + k] = _mm512_xor_si512(st[8 + k], c1[k]);
            }
            st[13] = _mm512_xor_si512(st[13], pad_first);
            st[16] = _mm512_xor_si512(st[16], end_bit);
            keccak_permute_first_row_x8(&mut st);
            store_digests_x8(&st, &mut out[8 * g..8 * g + 8]);
        }
    }
}

/// Branchless specialized 8-way AVX-512 Keccak-256 leaf hasher for WHIR L1..L4 commits (`row_words=32, pad_words=0, ZERO_STATE`).
#[inline(never)]
#[cfg(turbo_avx512)]
unsafe fn hash_leaves_x8_rw32_pad0(rows: &[u64], groups: usize, out: &mut [MaybeUninit<Hash>]) {
    const RW: usize = 32;
    unsafe {
        let zero = _mm512_setzero_si512();
        let pad_first = _mm512_set1_epi64(PAD_FIRST_U64 as i64);
        let end_bit = _mm512_set1_epi64(END_BIT_U64 as i64);
        let mask7: __mmask8 = 0x7f;
        let ptr = rows.as_ptr();
        for g in 0..groups {
            let base = ptr.add(8 * g * RW);
            // Block 0: src[0..17] directly into zeroed state (no XOR needed!)
            let mut st = [zero; STATE_LANES];
            let b0 = load_transpose8(base, RW, 0);
            let b1 = load_transpose8(base, RW, 8);
            st[0..8].copy_from_slice(&b0);
            st[8..16].copy_from_slice(&b1);
            st[16] = gather_word_x8(base, RW, 16);
            keccak_permute_x8(&mut st);

            // Final block (rem = 15): src[17..32]
            let c0 = load_transpose8(base, RW, 17);
            for k in 0..8 {
                st[k] = _mm512_xor_si512(st[k], c0[k]);
            }
            let r7 = std::array::from_fn(|l| _mm512_maskz_loadu_epi64(mask7, base.add(l * RW + 25).cast()));
            let c1 = transpose8(r7);
            for k in 0..7 {
                st[8 + k] = _mm512_xor_si512(st[8 + k], c1[k]);
            }
            st[15] = _mm512_xor_si512(st[15], pad_first);
            st[16] = _mm512_xor_si512(st[16], end_bit);
            keccak_permute_first_row_x8(&mut st);
            store_digests_x8(&st, &mut out[8 * g..8 * g + 8]);
        }
    }
}

/// Zero-copy pad-aware 8-way AVX-512 Keccak-256 leaf hasher (ZERO `Tile::extend` copy!).
#[inline(never)]
#[cfg(turbo_avx512)]
unsafe fn hash_leaves_x8_avx512(
    rows: &[u64],
    row_words: usize,
    pad_words: usize,
    state: &[u64; STATE_LANES],
    out: &mut [MaybeUninit<Hash>],
) {
    unsafe {
        let n = out.len();
        let groups = n / 8;
        let total_words = pad_words + row_words;
        if groups > 0 && row_words == 56 && pad_words == 8 && *state == ZERO_STATE {
            hash_leaves_x8_rw56_pad8(rows, groups, out);
        } else if groups > 0 && row_words == 32 && pad_words == 0 && *state == ZERO_STATE {
            hash_leaves_x8_rw32_pad0(rows, groups, out);
        } else {
            let blocks = total_words / RATE_LANES;
            let rem = total_words % RATE_LANES;
            let init_st: [__m512i; STATE_LANES] = std::array::from_fn(|i| _mm512_set1_epi64(state[i] as i64));
            let pad_first = _mm512_set1_epi64(PAD_FIRST_U64 as i64);
            let end_bit = _mm512_set1_epi64(END_BIT_U64 as i64);
            let ptr = rows.as_ptr();

            for g in 0..groups {
                let base_ptr = ptr.add(8 * g * row_words);
                let mut st = init_st;
                for b in 0..blocks {
                    absorb_words_x8(&mut st, base_ptr, row_words, pad_words, b * RATE_LANES, RATE_LANES);
                    keccak_permute_x8(&mut st);
                }
                absorb_words_x8(&mut st, base_ptr, row_words, pad_words, blocks * RATE_LANES, rem);
                st[rem] = _mm512_xor_si512(st[rem], pad_first);
                st[RATE_LANES - 1] = _mm512_xor_si512(st[RATE_LANES - 1], end_bit);
                keccak_permute_first_row_x8(&mut st);
                store_digests_x8(&st, &mut out[8 * g..8 * g + 8]);
            }
        }

        // Tail `< 8` leaves: exact fallback via EF's `hash_many_from_state_uninit`.
        let done = 8 * groups;
        if done < n {
            let tail = n - done;
            let image_bytes = 8 * total_words;
            let mut tmp = vec![0u8; tail * image_bytes];
            let pad_bytes = 8 * pad_words;
            let row_bytes = 8 * row_words;
            let src_bytes: &[u8] = cast_slice(&rows[done * row_words..]);
            for i in 0..tail {
                tmp[i * image_bytes + pad_bytes..][..row_bytes]
                    .copy_from_slice(&src_bytes[i * row_bytes..][..row_bytes]);
            }
            hash_many_from_state_uninit(&tmp, image_bytes, state, digest_bytes(&mut out[done..]));
        }
    }
}

/// Specialized 8-way AVX-512 Keccak-256 internal Merkle node compression (`64 B = 8 u64s` per pair):
/// single `transpose8`, zero initial-state XOR, `permute_first_row_x8`, zero runtime dispatch!
#[inline(never)]
#[cfg(turbo_avx512)]
unsafe fn hash_pairs_x8_avx512(children: &[Hash], out: &mut [MaybeUninit<Hash>]) {
    unsafe {
        let n_pairs = out.len();
        debug_assert_eq!(children.len(), 2 * n_pairs);
        let groups = n_pairs / 8;
        let zero = _mm512_setzero_si512();
        let pad_first = _mm512_set1_epi64(PAD_FIRST_U64 as i64);
        let end_bit = _mm512_set1_epi64(END_BIT_U64 as i64);
        let src = children.as_ptr().cast::<u64>();

        for g in 0..groups {
            let base = src.add(64 * g);
            let rows8 = std::array::from_fn(|l| _mm512_loadu_si512(base.add(8 * l).cast()));
            let cols = transpose8(rows8);
            let mut st = [zero; STATE_LANES];
            st[..8].copy_from_slice(&cols);
            st[8] = pad_first;
            st[RATE_LANES - 1] = end_bit;
            keccak_permute_first_row_x8(&mut st);
            store_digests_x8(&st, &mut out[8 * g..8 * g + 8]);
        }

        let done = 8 * groups;
        if done < n_pairs {
            let rem_bytes = children[2 * done..].as_flattened();
            hash_many_from_state_uninit(rem_bytes, 2 * OUT_LEN, &ZERO_STATE, digest_bytes(&mut out[done..]));
        }
    }
}

/// Leaf `i` is `zeros(pad_words) ‖ rows[i]`, absorbed from `state`, one digest per row.
#[inline]
fn hash_leaves(rows: &[u64], row_words: usize, pad_words: usize, state: &[u64; STATE_LANES], out: &mut [MaybeUninit<Hash>]) {
    #[cfg(turbo_avx512)]
    // SAFETY: the cfg enables AVX-512, and `rows` holds `out.len()` rows of `row_words`.
    unsafe {
        hash_leaves_x8_avx512(rows, row_words, pad_words, state, out)
    };
    #[cfg(turbo_neon)]
    if crate::keccak_neon::scalar_pipes_spare() {
        hash_leaves_x3_neon(rows, row_words, pad_words, state, out)
    } else {
        hash_leaves_x2_neon(rows, row_words, pad_words, state, out)
    }
    #[cfg(turbo_avx2)]
    hash_leaves_staged(rows, row_words, pad_words, state, out)
}

/// Leaf `i` is `zeros(pad_words) ‖ rows[i]`: EF's batched Keccak (four-way on AVX2) over the rows themselves when
/// there is no padding, else over images staged a tile at a time, as EF's own Merkle leaf hasher does.
#[cfg(turbo_avx2)]
fn hash_leaves_staged(
    rows: &[u64],
    row_words: usize,
    pad_words: usize,
    state: &[u64; STATE_LANES],
    out: &mut [MaybeUninit<Hash>],
) {
    let n = out.len();
    assert!(rows.len() >= n * row_words);
    if pad_words == 0 {
        hash_many_from_state_uninit(cast_slice(&rows[..n * row_words]), 8 * row_words, state, digest_bytes(out));
        return;
    }
    const TILE: usize = 64;
    let total = pad_words + row_words;
    let mut image = vec![0u64; TILE * total];
    for (t, out) in out.chunks_mut(TILE).enumerate() {
        let image = &mut image[..out.len() * total];
        for (k, img) in image.chunks_exact_mut(total).enumerate() {
            img[pad_words..].copy_from_slice(&rows[(t * TILE + k) * row_words..][..row_words]);
        }
        hash_many_from_state_uninit(cast_slice(image), 8 * total, state, digest_bytes(out));
    }
}

/// Parent `i` is the hash of children `2 i` and `2 i + 1`.
#[inline]
fn hash_pairs(children: &[Hash], out: &mut [MaybeUninit<Hash>]) {
    #[cfg(turbo_avx512)]
    // SAFETY: the cfg enables AVX-512, and `children` holds two per parent.
    unsafe {
        hash_pairs_x8_avx512(children, out)
    };
    #[cfg(turbo_neon)]
    if crate::keccak_neon::scalar_pipes_spare() {
        hash_pairs_x3_neon(children, out)
    } else {
        hash_pairs_x2_neon(children, out)
    }
    #[cfg(turbo_avx2)]
    hash_many_from_state_uninit(children.as_flattened(), 2 * OUT_LEN, &ZERO_STATE, digest_bytes(out))
}

/// Three leaves per permutation: two in the two-way `XAR` Keccak and one in general registers
/// ([`crate::keccak_neon::permute3`]); zero padding skipped, the last one or two leaves scalar.
#[cfg(turbo_neon)]
fn hash_leaves_x3_neon(
    rows: &[u64],
    row_words: usize,
    pad_words: usize,
    state: &[u64; STATE_LANES],
    out: &mut [MaybeUninit<Hash>],
) {
    use crate::keccak_neon::{V, load2, permute3};
    use core::arch::aarch64::*;

    let n = out.len();
    assert!(rows.len() >= n * row_words);
    let total = pad_words + row_words;
    let (blocks, rem) = (total / RATE_LANES, total % RATE_LANES);
    // SAFETY: NEON is baseline.
    let pair = |a: u64, b: u64| -> V { unsafe { vcombine_u64(vcreate_u64(a), vcreate_u64(b)) } };
    let xor = |a: V, b: V| -> V { unsafe { veorq_u64(a, b) } };
    let (pad_first, end_bit) = (pair(PAD_FIRST_U64, PAD_FIRST_U64), pair(END_BIT_U64, END_BIT_U64));
    let init = load2(state, state);
    let (digests, tail) = out.as_chunks_mut::<3>();
    for (i, d) in digests.iter_mut().enumerate() {
        let row = |k: usize| &rows[(3 * i + k) * row_words..][..row_words];
        let (a, b, c) = (row(0), row(1), row(2));
        let (mut st, mut sc) = (init, *state);
        // Image word `w` is row word `w - pad_words`, or zero before it.
        let absorb = |st: &mut [V; STATE_LANES], sc: &mut [u64; STATE_LANES], start: usize, lanes: usize| {
            for j in 0..lanes {
                if let Some(w) = (start + j).checked_sub(pad_words) {
                    st[j] = xor(st[j], pair(a[w], b[w]));
                    sc[j] ^= c[w];
                }
            }
        };
        for blk in 0..blocks {
            absorb(&mut st, &mut sc, blk * RATE_LANES, RATE_LANES);
            permute3(&mut st, &mut sc);
        }
        absorb(&mut st, &mut sc, blocks * RATE_LANES, rem);
        st[rem] = xor(st[rem], pad_first);
        st[RATE_LANES - 1] = xor(st[RATE_LANES - 1], end_bit);
        sc[rem] ^= PAD_FIRST_U64;
        sc[RATE_LANES - 1] ^= END_BIT_U64;
        permute3(&mut st, &mut sc);
        store_digests_x3(&st, &sc, d);
    }
    if !tail.is_empty() {
        let first = n - tail.len();
        let mut image = vec![0u64; tail.len() * total];
        for (k, img) in image.chunks_exact_mut(total).enumerate() {
            img[pad_words..].copy_from_slice(&rows[(first + k) * row_words..][..row_words]);
        }
        hash_many_from_state_uninit(cast_slice(&image), 8 * total, state, digest_bytes(tail));
    }
}

/// Three parents per permutation ([`crate::keccak_neon::permute3`]): a 64-byte image, one block.
#[cfg(turbo_neon)]
fn hash_pairs_x3_neon(children: &[Hash], out: &mut [MaybeUninit<Hash>]) {
    use crate::keccak_neon::{V, permute3};
    use core::arch::aarch64::*;

    let n = out.len();
    assert_eq!(children.len(), 2 * n);
    let words: &[u64] = cast_slice(children.as_flattened());
    // SAFETY: NEON is baseline.
    let pair = |a: u64, b: u64| -> V { unsafe { vcombine_u64(vcreate_u64(a), vcreate_u64(b)) } };
    // SAFETY: NEON is baseline.
    let zero: V = unsafe { vdupq_n_u64(0) };
    let (digests, tail) = out.as_chunks_mut::<3>();
    for (i, d) in digests.iter_mut().enumerate() {
        let image = |k: usize| &words[8 * (3 * i + k)..][..8];
        let (a, b, c) = (image(0), image(1), image(2));
        let (mut st, mut sc) = ([zero; STATE_LANES], [0u64; STATE_LANES]);
        for j in 0..8 {
            st[j] = pair(a[j], b[j]);
            sc[j] = c[j];
        }
        st[8] = pair(PAD_FIRST_U64, PAD_FIRST_U64);
        st[RATE_LANES - 1] = pair(END_BIT_U64, END_BIT_U64);
        sc[8] = PAD_FIRST_U64;
        sc[RATE_LANES - 1] = END_BIT_U64;
        permute3(&mut st, &mut sc);
        store_digests_x3(&st, &sc, d);
    }
    if !tail.is_empty() {
        let at = 2 * (n - tail.len());
        hash_many_from_state_uninit(children[at..].as_flattened(), 2 * OUT_LEN, &ZERO_STATE, digest_bytes(tail));
    }
}

/// The three digests of a two-way state and a scalar one: their first four lanes, little-endian.
#[cfg(turbo_neon)]
#[inline(always)]
fn store_digests_x3(
    st: &[crate::keccak_neon::V; STATE_LANES],
    sc: &[u64; STATE_LANES],
    out: &mut [MaybeUninit<Hash>; 3],
) {
    use core::arch::aarch64::*;
    let mut d = [[0u64; 4]; 3];
    for (k, lane) in st[..4].iter().enumerate() {
        // SAFETY: NEON is baseline.
        unsafe {
            d[0][k] = vgetq_lane_u64::<0>(*lane);
            d[1][k] = vgetq_lane_u64::<1>(*lane);
        }
    }
    d[2].copy_from_slice(&sc[..4]);
    for (o, d) in out.iter_mut().zip(d) {
        o.write(cast_slice::<u64, u8>(&d).try_into().unwrap());
    }
}

/// Two leaves per two-way `XAR` Keccak ([`crate::keccak_neon`]), zero padding skipped, an odd last leaf scalar.
#[cfg(turbo_neon)]
fn hash_leaves_x2_neon(
    rows: &[u64],
    row_words: usize,
    pad_words: usize,
    state: &[u64; STATE_LANES],
    out: &mut [MaybeUninit<Hash>],
) {
    use crate::keccak_neon::{V, load2, permute};
    use core::arch::aarch64::*;

    let n = out.len();
    assert!(rows.len() >= n * row_words);
    let total = pad_words + row_words;
    let (blocks, rem) = (total / RATE_LANES, total % RATE_LANES);
    // SAFETY: NEON is baseline.
    let pair = |a: u64, b: u64| -> V { unsafe { vcombine_u64(vcreate_u64(a), vcreate_u64(b)) } };
    let xor = |a: V, b: V| -> V { unsafe { veorq_u64(a, b) } };
    let (pad_first, end_bit) = (pair(PAD_FIRST_U64, PAD_FIRST_U64), pair(END_BIT_U64, END_BIT_U64));
    let init = load2(state, state);
    let (digests, tail) = out.as_chunks_mut::<2>();
    for (i, d) in digests.iter_mut().enumerate() {
        let (a, b) = (&rows[2 * i * row_words..][..row_words], &rows[(2 * i + 1) * row_words..][..row_words]);
        let mut st = init;
        // Image word `w` is row word `w - pad_words`, or zero before it.
        let absorb = |st: &mut [V; STATE_LANES], start: usize, lanes: usize| {
            for (j, lane) in st[..lanes].iter_mut().enumerate() {
                if let Some(w) = (start + j).checked_sub(pad_words) {
                    *lane = xor(*lane, pair(a[w], b[w]));
                }
            }
        };
        for blk in 0..blocks {
            absorb(&mut st, blk * RATE_LANES, RATE_LANES);
            permute(&mut st);
        }
        absorb(&mut st, blocks * RATE_LANES, rem);
        st[rem] = xor(st[rem], pad_first);
        st[RATE_LANES - 1] = xor(st[RATE_LANES - 1], end_bit);
        permute(&mut st);
        store_digests_x2(&st, d);
    }
    if !tail.is_empty() {
        let last = n - 1;
        let mut image = vec![0u64; total];
        image[pad_words..].copy_from_slice(&rows[last * row_words..][..row_words]);
        hash_many_from_state_uninit(cast_slice(&image), 8 * total, state, digest_bytes(tail));
    }
}

/// Two parents per two-way Keccak: a 64-byte image, one block.
#[cfg(turbo_neon)]
fn hash_pairs_x2_neon(children: &[Hash], out: &mut [MaybeUninit<Hash>]) {
    use crate::keccak_neon::{V, permute};
    use core::arch::aarch64::*;

    let n = out.len();
    assert_eq!(children.len(), 2 * n);
    let words: &[u64] = cast_slice(children.as_flattened());
    // SAFETY: NEON is baseline.
    let pair = |a: u64, b: u64| -> V { unsafe { vcombine_u64(vcreate_u64(a), vcreate_u64(b)) } };
    // SAFETY: NEON is baseline.
    let zero: V = unsafe { vdupq_n_u64(0) };
    let (digests, tail) = out.as_chunks_mut::<2>();
    for (i, d) in digests.iter_mut().enumerate() {
        let (a, b) = (&words[16 * i..][..8], &words[16 * i + 8..][..8]);
        let mut st = [zero; STATE_LANES];
        for j in 0..8 {
            st[j] = pair(a[j], b[j]);
        }
        st[8] = pair(PAD_FIRST_U64, PAD_FIRST_U64);
        st[RATE_LANES - 1] = pair(END_BIT_U64, END_BIT_U64);
        permute(&mut st);
        store_digests_x2(&st, d);
    }
    if !tail.is_empty() {
        let at = 2 * (n - 1);
        hash_many_from_state_uninit(children[at..].as_flattened(), 2 * OUT_LEN, &ZERO_STATE, digest_bytes(tail));
    }
}

/// The two digests of a two-way state: its first four lanes, little-endian.
#[cfg(turbo_neon)]
#[inline(always)]
fn store_digests_x2(st: &[crate::keccak_neon::V; STATE_LANES], out: &mut [MaybeUninit<Hash>; 2]) {
    use core::arch::aarch64::*;
    let mut d = [[0u64; 4]; 2];
    for (k, lane) in st[..4].iter().enumerate() {
        // SAFETY: NEON is baseline.
        unsafe {
            d[0][k] = vgetq_lane_u64::<0>(*lane);
            d[1][k] = vgetq_lane_u64::<1>(*lane);
        }
    }
    for (o, d) in out.iter_mut().zip(d) {
        o.write(cast_slice::<u64, u8>(&d).try_into().unwrap());
    }
}

fn digest_bytes(out: &mut [MaybeUninit<Hash>]) -> &mut [MaybeUninit<u8>] {
    unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), out.len() * OUT_LEN) }
}

struct LeafHasher {
    row_words: usize,
    pad_words: usize,
    state: [u64; STATE_LANES],
}

impl LeafHasher {
    fn new(row_bytes: usize, leaf_bytes: usize) -> Self {
        debug_assert!(row_bytes.is_multiple_of(8) && leaf_bytes.is_multiple_of(8));
        let zero_blocks = (leaf_bytes - row_bytes) / RATE;
        let state = zero_prefix_state(zero_blocks);
        let image = leaf_bytes - zero_blocks * RATE;
        Self {
            row_words: row_bytes / 8,
            pad_words: (image - row_bytes) / 8,
            state,
        }
    }

    #[inline(always)]
    fn row_words(&self) -> usize {
        self.row_words
    }

    #[inline]
    fn hash_words(&self, rows: &[u64], out: &mut [MaybeUninit<Hash>]) {
        hash_leaves(rows, self.row_words, self.pad_words, &self.state, out);
    }
}

struct Nodes {
    tree: Vec<MaybeUninit<Hash>>,
    base: SendPtr<MaybeUninit<Hash>>,
    num_leaves: usize,
    cut: usize,
}

impl Nodes {
    fn new(num_leaves: usize, cut: usize) -> Self {
        let mut tree = Box::new_uninit_slice(((2 * num_leaves) >> cut) - 1).into_vec();
        let base = SendPtr(tree.as_mut_ptr());
        Self { tree, base, num_leaves, cut }
    }

    fn width(&self, level: usize) -> usize {
        self.num_leaves >> level
    }

    fn start(&self, level: usize) -> usize {
        TurboCutTree::start(self.num_leaves, level) - TurboCutTree::start(self.num_leaves, self.cut)
    }

    #[allow(clippy::mut_from_ref)]
    unsafe fn level_mut(&self, level: usize, first: usize, n: usize) -> &mut [MaybeUninit<Hash>] {
        unsafe { self.base.slice(self.start(level) + first, n) }
    }

    unsafe fn climb(&self, level: usize, first: usize, n: usize, height: usize) {
        let (mut first, mut n) = (first, n);
        for j in level..level + height {
            let (children, parents) = unsafe { (self.level_mut(j, first, n), self.level_mut(j + 1, first / 2, n / 2)) };
            let children = unsafe { children.assume_init_ref() };
            hash_pairs(children, parents);
            (first, n) = (first / 2, n / 2);
        }
    }

    unsafe fn assume_init(self) -> Vec<Hash> {
        unsafe { self.tree.into_boxed_slice().assume_init() }.into_vec()
    }
}

struct Progress {
    block_n: OnceLock<usize>,
    blocks: OnceLock<Box<[AtomicBool]>>,
    units: Box<[Box<[AtomicUsize]>]>,
    num_leaves: usize,
}

impl Progress {
    fn new(num_leaves: usize) -> Self {
        let counters = |width: usize| (0..width.div_ceil(UNIT)).map(|_| AtomicUsize::new(0)).collect();
        Self {
            block_n: OnceLock::new(),
            blocks: OnceLock::new(),
            units: (0..=num_leaves.ilog2()).map(|j| counters(num_leaves >> j)).collect(),
            num_leaves,
        }
    }

    fn claim(&self, first: usize, n: usize) {
        assert!(
            n > 0 && n.is_power_of_two() && n <= self.num_leaves && first.is_multiple_of(n) && first + n <= self.num_leaves,
            "absorb range [{first}..{}) invalid for num_leaves={}",
            first + n,
            self.num_leaves
        );
        let expected_n = *self.block_n.get_or_init(|| n);
        assert_eq!(n, expected_n, "absorb block sizes must be uniform ({n} != {expected_n})");
        let count = self.num_leaves / n;
        let blocks = self.blocks.get_or_init(|| (0..count).map(|_| AtomicBool::new(false)).collect());
        assert!(!blocks[first / n].swap(true, Ordering::AcqRel), "block absorbed twice");
    }

    fn arrive(&self, level: usize, u: usize, n: usize, unit: usize) -> bool {
        self.units[level][u].fetch_add(n, Ordering::AcqRel) + n == unit
    }

    fn all_claimed(&self) -> bool {
        self.blocks.get().is_some_and(|b| b.iter().all(|f| f.load(Ordering::Acquire)))
    }
}

pub struct TurboMerkleBuilder {
    nodes: Nodes,
    cut: usize,
    leaves: LeafHasher,
    progress: Progress,
}

impl TurboMerkleBuilder {
    pub fn new(num_leaves: usize, row_words: usize, leaf_words: usize) -> Self {
        assert!(num_leaves > 0 && num_leaves.is_power_of_two(), "num_leaves must be a power of two");
        assert!(row_words > 0 && row_words <= leaf_words, "row_words must lie in 1..={leaf_words}");
        let cut = if num_leaves >= CUT_FROM { CUT } else { 0 };
        Self {
            nodes: Nodes::new(num_leaves, cut),
            cut,
            leaves: LeafHasher::new(8 * row_words, 8 * leaf_words),
            progress: Progress::new(num_leaves),
        }
    }

    pub fn absorb(&self, first_leaf: usize, rows: &[F64]) {
        let rows_u64: &[u64] = cast_slice(rows);
        let rw = self.leaves.row_words();
        assert!(rows_u64.len().is_multiple_of(rw), "absorb rows must be whole leaves");
        let n = rows_u64.len() / rw;
        if self.cut > 0 {
            assert!(n >= (1usize << self.cut), "absorb block {n} smaller than cut size {}", 1usize << self.cut);
        }
        let chunk = n.min(SCRATCH_LEAVES);
        self.progress.claim(first_leaf, n);
        unsafe {
            if self.cut == 0 {
                self.leaves.hash_words(rows_u64, self.nodes.level_mut(0, first_leaf, n));
                return self.complete(0, first_leaf, n);
            }
            let tops = n >> self.cut;
            let mut scratch = [MaybeUninit::<Hash>::uninit(); 2 * SCRATCH_LEAVES];
            for (k, rchunk) in rows_u64.chunks_exact(chunk * rw).enumerate() {
                let (a, b) = scratch.split_at_mut(SCRATCH_LEAVES);
                self.leaves.hash_words(rchunk, &mut a[..chunk]);
                let (mut src, mut dst, mut m) = (a, b, chunk);
                for _ in 0..self.cut {
                    let children = src[..m].assume_init_ref();
                    hash_pairs(children, &mut dst[..m / 2]);
                    (src, dst, m) = (dst, src, m / 2);
                }
                self.nodes
                    .level_mut(self.cut, (first_leaf >> self.cut) + k * m, m)
                    .copy_from_slice(&src[..m]);
            }
            self.complete(self.cut, first_leaf >> self.cut, tops);
        }
    }

    unsafe fn complete(&self, level: usize, first: usize, n: usize) {
        if n == self.nodes.width(level) {
            return unsafe { self.nodes.climb(level, 0, n, n.ilog2() as usize) };
        }
        let height = (n / lanes()).max(1).ilog2() as usize;
        unsafe { self.nodes.climb(level, first, n, height) };
        let (level, first, n) = (level + height, first >> height, n >> height);
        let unit = UNIT.min(self.nodes.width(level));
        if self.progress.arrive(level, first / unit, n, unit) {
            unsafe { self.complete(level, first - first % unit, unit) };
        }
    }

    pub fn finish(self) -> TurboCutTree {
        assert!(self.progress.all_claimed(), "every leaf absorbed");
        let (cut, num_leaves) = (self.cut, self.nodes.num_leaves);
        let nodes = unsafe { self.nodes.assume_init() };
        TurboCutTree { nodes, cut, num_leaves }
    }
}

pub struct TurboCutTree {
    nodes: Vec<Hash>,
    cut: usize,
    num_leaves: usize,
}

impl TurboCutTree {
    fn start(num_leaves: usize, level: usize) -> usize {
        2 * num_leaves - ((2 * num_leaves) >> level)
    }

    pub fn root(&self) -> Hash {
        self.nodes[self.nodes.len() - 1]
    }

    fn groups(&self, positions: &[usize]) -> Vec<usize> {
        let mut g: Vec<usize> = positions.iter().map(|&q| q >> self.cut).collect();
        g.sort_unstable();
        g.dedup();
        g
    }

    pub fn group_positions(&self, positions: &[usize]) -> Vec<usize> {
        self.groups(positions)
            .iter()
            .flat_map(|&g| (g << self.cut)..((g + 1) << self.cut))
            .collect()
    }

    pub fn open<'a>(
        &self,
        positions: &[usize],
        row_words: usize,
        leaf_words: usize,
        group_rows: &[F64],
        row: impl Fn(usize) -> &'a [F64],
    ) -> Vec<MerklePath> {
        let (groups, size) = (self.groups(positions), 1usize << self.cut);
        let n = groups.len() * size;
        assert!(
            row_words > 0 && row_words <= leaf_words && group_rows.len() >= n * row_words,
            "group_rows len {} too short for {} leaves x {} words",
            group_rows.len(),
            n,
            row_words
        );
        let local = if self.cut == 0 || n == 0 {
            Vec::new()
        } else {
            let mut nodes = Nodes::new(n, 0);
            let hasher = LeafHasher::new(8 * row_words, 8 * leaf_words);
            let rows_u64: &[u64] = cast_slice(group_rows);
            unsafe {
                if n >= 256 {
                    let n_groups = groups.len();
                    let nodes_ref = &nodes;
                    parallel::for_each(n_groups, |gi| {
                        let base = gi * size;
                        hasher.hash_words(&rows_u64[base * row_words..(base + size) * row_words], nodes_ref.level_mut(0, base, size));
                        nodes_ref.climb(0, base, size, self.cut);
                    });
                } else {
                    hasher.hash_words(rows_u64, nodes.level_mut(0, 0, n));
                    nodes.climb(0, 0, n, self.cut);
                }
                nodes.tree.truncate(Self::start(n, self.cut));
                nodes.assume_init()
            }
        };
        let node = |level: usize, i: usize| {
            if level >= self.cut {
                return self.nodes[Self::start(self.num_leaves, level) - Self::start(self.num_leaves, self.cut) + i];
            }
            let width = 1usize << (self.cut - level);
            let group = groups.binary_search(&(i / width)).expect("sibling in group");
            local[Self::start(n, level) + group * width + i % width]
        };
        let row = |q| row(q).iter().map(|w| w.0);
        fiat_shamir::merkle::open(self.num_leaves, positions, leaf_words, node, row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic]
    fn merkle_rejects_partial_non_power_of_two_absorb() {
        let b = TurboMerkleBuilder::new(4, 1, 1);
        b.absorb(0, &[F64::ONE; 3]);
    }

    #[test]
    #[should_panic]
    fn merkle_rejects_mixed_block_sizes() {
        let b = TurboMerkleBuilder::new(4, 1, 1);
        b.absorb(0, &[F64::ONE; 2]);
        b.absorb(2, &[F64::ONE; 1]);
    }
}
