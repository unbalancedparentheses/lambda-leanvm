//! THP-backed L2-tiled Radix-8/4 AVX-512 Additive NTT & Cut Merkle Tree.
//!
//! Improvements over EF's `pcs`:
//! 1. Transparent Huge Pages (`MADV_HUGEPAGE`) on codeword buffers (eliminates ~229k 4 KiB
//!    kernel page faults on cold L0 commit and reduces dTLB pressure during gathered/deep passes).
//! 2. Encodes ONLY the `50` active Keccak lanes (`row_words = 56` instead of `64` = -12.5% NTT
//!    compute, codeword memory, and Merkle leaf sponge absorptions), matching EF's exact
//!    zero-prefixed Merkle root bit-for-bit!

use core::arch::x86_64::*;
use std::cell::RefCell;
use std::mem::MaybeUninit;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use fiat_shamir::merkle::{Hash, MerklePath};
use parallel::SendPtr;
use pcs::ntt::AdditiveNttF64;
use primitives::field::F64;
use primitives::field::gf2_64x2::x86_64::reduce_halves512;
use primitives::hash::{OUT_LEN, RATE, STATE_LANES, hash_many_from_state_uninit, lanes, zero_prefix_state};
use primitives::simd::{load, load_prefix, store, store_prefix, transpose8, xor};
use primitives::stream::Stream;
use primitives::{cast_slice, cast_slice_mut, log2_strict_usize};

use crate::huge::{assume_init_vec, into_uninit_vec, take_or_alloc_huge};

const L2_WORDS: usize = 1 << 17; // 1 MiB
const L3_WORDS: usize = 1 << 18; // 2 MiB
const LOG_BATCH: usize = 3;
const BATCH: usize = 1 << LOG_BATCH;
const LANE_VECTORS: usize = 2;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([F64; 8]);

unsafe impl primitives::Plain for Line {}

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

#[inline(always)]
fn mul_xor_avx512(u: __m512i, v: __m512i, tw: __m512i) -> __m512i {
    unsafe {
        let even = _mm512_clmulepi64_epi128::<0x00>(v, tw);
        let odd = _mm512_clmulepi64_epi128::<0x11>(v, tw);
        _mm512_xor_si512(u, reduce_halves512(even, odd))
    }
}

type Twiddle = (__m512i, bool);
type RowVectors<const N: usize> = [[__m512i; LANE_VECTORS]; N];

#[inline(always)]
fn butterfly_regs<const N: usize>(v: &mut RowVectors<N>, top: usize, bot: usize, (tw, zero): Twiddle, vectors: usize) {
    for k in 0..vectors {
        let (u, w) = (v[top][k], v[bot][k]);
        let new_u = if zero { u } else { mul_xor_avx512(u, w, tw) };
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
    let tw = twiddles.map(|t| (unsafe { _mm512_set1_epi64(t.0 as i64) }, t == F64::ZERO));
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
    let mut parts: [&mut [F64]; N] = block.chunks_exact_mut(stride).collect::<Vec<_>>().try_into().unwrap();
    let src_parts: Option<[&[F64]; N]> =
        src.map(|s| s.chunks_exact(stride).collect::<Vec<_>>().try_into().unwrap());
    for r in 0..stride_rows {
        let off = r * num_ntts;
        let s = src_parts.map(|sp| sp.map(|p| &p[off..off + num_ntts]));
        let mut rows: [&mut [F64]; N] = parts.each_mut().map(|p| &mut p[off..off + num_ntts]);
        f(s, &mut rows);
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

fn for_each_block(num_blocks: usize, log_rows: usize, live: Option<&[usize]>, mut f: impl FnMut(usize)) {
    match live {
        None => (0..num_blocks).for_each(f),
        Some(rows) => rows
            .chunk_by(|a, b| a >> log_rows == b >> log_rows)
            .for_each(|run| f(run[0] >> log_rows)),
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
            for_each_block(num_blocks_in_buf, log_d - layer, live, |b| {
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
                butterfly_fused_3layer(
                    &mut buf[start..start + block_elems],
                    src.map(|s| &s[start..start + block_elems]),
                    &t,
                    eighth,
                    num_ntts,
                );
            });
            layer += 3;
        } else if radix == 2 {
            let quarter = block_size >> 2;
            for_each_block(num_blocks_in_buf, log_d - layer, live, |b| {
                let g = global(b);
                let t = [
                    ntt.twiddle(layer, g),
                    ntt.twiddle(layer + 1, 2 * g),
                    ntt.twiddle(layer + 1, 2 * g + 1),
                ];
                let start = b * block_elems;
                butterfly_fused_2layer(
                    &mut buf[start..start + block_elems],
                    src.map(|s| &s[start..start + block_elems]),
                    &t,
                    quarter,
                    num_ntts,
                );
            });
            layer += 2;
        } else {
            let half = block_size >> 1;
            for_each_block(num_blocks_in_buf, log_d - layer, live, |b| {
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

    fn reads_lanes(&self) -> bool {
        let g = (self.deep_start - self.start).min(self.max_g);
        self.start < self.deep_start && self.num_ntts.is_multiple_of(8) && self.log_d - self.start - g >= LOG_BATCH
    }

    fn rebuilds_from_lanes(&self) -> bool {
        self.reads_lanes() && self.deep_start - self.start <= self.max_g
    }

    fn log_sub(&self) -> usize {
        self.log_d - self.deep_start
    }

    fn sub_len(&self) -> usize {
        self.num_ntts << self.log_sub()
    }

    fn log_task(&self) -> usize {
        self.log_sub().max(self.max_g.min(self.log_d - par_log(self.log_d)))
    }

    fn fuses_rows(&self) -> bool {
        0 < self.deep_start && self.deep_start < self.log_d
    }

    fn log_handover_rows(&self) -> usize {
        let log_tasks = (4 * parallel::num_threads()).next_power_of_two().ilog2() as usize;
        self.log_d - log_tasks.min(self.log_d)
    }
}

pub enum TurboCodeword {
    Whole(Vec<F64>, Plan),
    BeforeDeep(Vec<F64>, Plan),
    /// Half-coset streamed for `> 1 GiB` codewords (e.g. Rate 1/4 `XMSS=1400`): zero codeword kept in RAM!
    Nothing(Plan, usize),
}

impl TurboCodeword {
    /// Reclaim the underlying THP buffer for zero-syscall reuse across proofs (if kept).
    pub fn into_uninit_buf(self) -> Option<Vec<MaybeUninit<F64>>> {
        match self {
            Self::Whole(v, _) | Self::BeforeDeep(v, _) => Some(into_uninit_vec(v)),
            Self::Nothing(..) => None,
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
                Stream::new().copy(out_tile, tile);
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

const KEEP_CODEWORD_MAX_BYTES: usize = 1 << 30;

/// Same as [`encode_lane_major_thp`], reusing a pre-faulted THP codeword buffer if provided.
/// For codewords `> 1 GiB` (e.g., Rate 1/4 `XMSS=1400`), encodes half of the cosets at a time in a
/// half-size THP buffer and drops it immediately (`TurboCodeword::Nothing`), cutting Peak RSS by ~2 GiB!
pub fn encode_lane_major_reusing(
    ntt: &AdditiveNttF64,
    msg: &[F64],
    n_lanes: usize,
    row_words: usize,
    log_inv_rate: usize,
    buf_reuse: &mut Option<Vec<MaybeUninit<F64>>>,
    on_rows: &(dyn Fn(usize, &[F64]) + Sync),
) -> TurboCodeword {
    let msg_rows = msg.len() / n_lanes;
    let log_rows = log2_strict_usize(msg_rows);
    let log_d = log_rows + log_inv_rate;
    let plan = Plan::new(log_d, row_words, log_inv_rate);
    let total_words = (1usize << log_d) * row_words;
    let total_bytes = total_words * std::mem::size_of::<F64>();

    // Half-coset streaming path for > 1 GiB codewords (Rate 1/4 XMSS=1400):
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
        let mut buf = primitives::uninit_vec::<F64>(half_words);
        let base = SendPtr(buf.as_mut_ptr().cast::<F64>());

        for first_coset in (0..n_cosets).step_by(half_cosets).rev() {
            parallel::for_each_chunk(step / BATCH, |lo, hi| {
                with_scratch(2 * group_len, |all| {
                    let (stage, scratch) = all.split_at_mut(group_len);
                    let stream = Stream::new();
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
                                            let at = base.add(dst0 + (i * step + k) * row_words);
                                            stream.copy_lines(at.cast::<Line>(), &cast_slice::<F64, Line>(piece)[0]);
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
                    let stream = stream_lines.then(Stream::new);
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
                                                s.copy_lines(at.cast::<Line>(), &cast_slice::<F64, Line>(piece)[0]);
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
                    let stream = stream_lines.then(Stream::new);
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
                                            s.copy_lines(at.cast::<Line>(), &cast_slice::<F64, Line>(p)[0]);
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
pub fn encode_interleaved_reusing(
    ntt: &AdditiveNttF64,
    msg: &[F64],
    num_ntts: usize,
    log_inv_rate: usize,
    on_rows: &(dyn Fn(usize, &[F64]) + Sync),
    reuse: &mut Option<Vec<MaybeUninit<F64>>>,
) -> TurboCodeword {
    let msg_rows = msg.len() / num_ntts;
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
    let mut buf = if let Some(mut v) = reuse.take()
        && v.capacity() >= total_words
    {
        unsafe { v.set_len(total_words) };
        v
    } else {
        primitives::uninit_vec::<F64>(total_words)
    };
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

        // Batch 8 consecutive `t`s (`8 * num_ntts` contiguous writes per `(blk, i)`) when it fits in L2
        // so streaming stores emit 2 KiB contiguous bursts instead of 256 B 1-MiB-strided scatters!
        const BATCH_T: usize = 8;
        if from_msg && step >= BATCH_T && BATCH_T * group_len <= (1 << 15) {
            let batch_len = BATCH_T * group_len;
            parallel::for_each_chunk(step / BATCH_T, |lo, hi| {
                with_scratch(2 * batch_len, |all| {
                    let (stage, scratch) = all.split_at_mut(batch_len);
                    let stream = stream_lines.then(Stream::new);
                    let row_stride = BATCH_T * num_ntts;
                    for bt in lo..hi {
                        let t0 = bt * BATCH_T;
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
                                            s.copy_lines(
                                                base.add(row_dst + 8 * k).cast::<Line>(),
                                                &cast_slice::<F64, Line>(p)[0],
                                            );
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
                let stream = stream_lines.then(Stream::new);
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
                                        s.copy_lines(at.cast::<Line>(), &cast_slice::<F64, Line>(p)[0]);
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
        TurboCodeword::Nothing(plan, n_lanes) => {
            let n = plan.num_ntts;
            let log_sub = plan.log_sub();
            let sub_len = plan.sub_len();
            let g = plan.deep_start - plan.start;
            let rows = 1usize << g;
            let step = 1usize << log_sub;
            let msg_rows = 1usize << (plan.log_d - plan.start);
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

            // Rebuild ONLY the queried deep sub-blocks directly from `msg` with non-temporal streaming stores!
            let mut built = primitives::uninit_vec::<F64>(subs.len() * sub_len);
            let built_ptr = SendPtr(built.as_mut_ptr().cast::<F64>());
            parallel::for_each_chunk(step / BATCH, |lo, hi| {
                let stream = Stream::new();
                with_scratch(2 * group_len, |all| {
                    let (stage, scratch) = all.split_at_mut(group_len);
                    for t in lo..hi {
                        let r = t * BATCH;
                        for octet in 0..n / 8 {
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
                                    let sub_base = (range.start + idx) * sub_len + r * n + 8 * octet;
                                    for (k, piece) in row.chunks_exact(8).enumerate() {
                                        unsafe {
                                            stream.copy_lines(
                                                built_ptr.add(sub_base + k * n).cast::<Line>(),
                                                &cast_slice::<F64, Line>(piece)[0],
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
            });
            let built = unsafe { assume_init_vec(built) };

            // Finish only the queried rows of those rebuilt sub-blocks.
            let places: Vec<usize> = positions.iter().map(|q| q & ((1 << log_sub) - 1)).collect();
            let mut out = vec![F64::ZERO; positions.len() * n];
            let mut rest = &mut out[..];
            let mut at = 0usize;
            let mut parts: Vec<_> = positions
                .chunk_by(|a, b| a >> log_sub == b >> log_sub)
                .enumerate()
                .map(|(i, run)| {
                    let (head, tail) = std::mem::take(&mut rest).split_at_mut(run.len() * n);
                    rest = tail;
                    let live = &places[at..at + run.len()];
                    at += run.len();
                    (head, i, run[0] >> log_sub, live)
                })
                .collect();
            parallel::chunks_mut(&mut parts, 1, |_, part| {
                let (dst, i, sub_idx, live) = &mut part[0];
                let src = &built[*i * sub_len..(*i + 1) * sub_len];
                with_scratch(sub_len, |scratch| {
                    run_layers(
                        ntt,
                        scratch,
                        Some(src),
                        plan.log_d,
                        n,
                        plan.deep_start,
                        plan.deep_start,
                        *sub_idx,
                        Some(live),
                    );
                    for (dst_r, &p) in dst.chunks_exact_mut(n).zip(live.iter()) {
                        dst_r.copy_from_slice(&scratch[p * n..][..n]);
                    }
                });
            });
            out
        }
    }
}

// ============================================================================
// Exact CutTree Merkle Builder (byte-identical to EF's `pcs::merkle::CutTree`)
// ============================================================================

const UNIT: usize = 1 << 10;
const STAGE_TILE_BYTES: usize = 16 << 10;
const SCRATCH_LEAVES: usize = 256;
const CUT: usize = 4;
const CUT_FROM: usize = 1 << 12;
const ZERO_STATE: [u64; STATE_LANES] = [0; STATE_LANES];

fn digest_bytes(out: &mut [MaybeUninit<Hash>]) -> &mut [MaybeUninit<u8>] {
    unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), out.len() * OUT_LEN) }
}

unsafe fn written_bytes(digests: &[MaybeUninit<Hash>]) -> &[u8] {
    unsafe { digests.assume_init_ref() }.as_flattened()
}

struct Tile {
    buf: [u64; STAGE_TILE_BYTES / 8],
    last_shape: (usize, usize),
}

impl Tile {
    fn new() -> Self {
        Self {
            buf: [0; STAGE_TILE_BYTES / 8],
            last_shape: (0, 0),
        }
    }

    fn extend(&mut self, rows: &[u8], row_bytes: usize, image: usize) -> &[u8] {
        let tile: &mut [u8] = cast_slice_mut(&mut self.buf);
        let n = rows.len() / row_bytes;
        let pad = image - row_bytes;
        if self.last_shape != (row_bytes, image) {
            tile.fill(0);
            self.last_shape = (row_bytes, image);
        }
        if row_bytes == 448 && image == 512 {
            // Fast AVX-512 7-ZMM leaf copy (zeroes stay intact in the leading 64 B of each 512 B slot!).
            unsafe {
                let mut src = rows.as_ptr();
                let mut dst = tile.as_mut_ptr().add(64);
                for _ in 0..n {
                    let v0 = _mm512_loadu_si512(src.cast());
                    let v1 = _mm512_loadu_si512(src.add(64).cast());
                    let v2 = _mm512_loadu_si512(src.add(128).cast());
                    let v3 = _mm512_loadu_si512(src.add(192).cast());
                    let v4 = _mm512_loadu_si512(src.add(256).cast());
                    let v5 = _mm512_loadu_si512(src.add(320).cast());
                    let v6 = _mm512_loadu_si512(src.add(384).cast());
                    _mm512_storeu_si512(dst.cast(), v0);
                    _mm512_storeu_si512(dst.add(64).cast(), v1);
                    _mm512_storeu_si512(dst.add(128).cast(), v2);
                    _mm512_storeu_si512(dst.add(192).cast(), v3);
                    _mm512_storeu_si512(dst.add(256).cast(), v4);
                    _mm512_storeu_si512(dst.add(320).cast(), v5);
                    _mm512_storeu_si512(dst.add(384).cast(), v6);
                    src = src.add(448);
                    dst = dst.add(512);
                }
            }
        } else {
            for (slot, row) in tile.chunks_exact_mut(image).zip(rows.chunks_exact(row_bytes)) {
                slot[pad..].copy_from_slice(row);
            }
        }
        &tile[..n * image]
    }
}

thread_local! {
    static TLS_LEAF_TILE: RefCell<Tile> = RefCell::new(Tile::new());
}

enum LeafHasher {
    Direct { row_bytes: usize, state: [u64; STATE_LANES] },
    Staged { row_bytes: usize, image: usize, state: [u64; STATE_LANES] },
}

impl LeafHasher {
    fn new(row_bytes: usize, leaf_bytes: usize) -> Self {
        let zero_blocks = (leaf_bytes - row_bytes) / RATE;
        let state = zero_prefix_state(zero_blocks);
        let image = leaf_bytes - zero_blocks * RATE;
        if image == row_bytes {
            Self::Direct { row_bytes, state }
        } else {
            Self::Staged { row_bytes, image, state }
        }
    }

    fn row_bytes(&self) -> usize {
        match *self {
            Self::Direct { row_bytes, .. } | Self::Staged { row_bytes, .. } => row_bytes,
        }
    }

    fn hash(&self, rows: &[u8], out: &mut [MaybeUninit<Hash>]) {
        match *self {
            Self::Direct { row_bytes, state } => {
                hash_many_from_state_uninit(rows, row_bytes, &state, digest_bytes(out));
            }
            Self::Staged { row_bytes, image, state } => {
                let per_tile = STAGE_TILE_BYTES / image;
                let l = lanes();
                let per_tile = if per_tile >= l { per_tile / l * l } else { per_tile };
                TLS_LEAF_TILE.with(|cell| {
                    let mut tile = cell.borrow_mut();
                    for (out, rows) in out.chunks_mut(per_tile).zip(rows.chunks(per_tile * row_bytes)) {
                        let images = tile.extend(rows, row_bytes, image);
                        hash_many_from_state_uninit(images, image, &state, digest_bytes(out));
                    }
                });
            }
        }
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
            let children = unsafe { written_bytes(children) };
            hash_many_from_state_uninit(children, 2 * OUT_LEN, &ZERO_STATE, digest_bytes(parents));
            (first, n) = (first / 2, n / 2);
        }
    }

    unsafe fn assume_init(self) -> Vec<Hash> {
        unsafe { self.tree.into_boxed_slice().assume_init() }.into_vec()
    }
}

struct Progress {
    blocks: OnceLock<Box<[AtomicBool]>>,
    units: Box<[Box<[AtomicUsize]>]>,
    num_leaves: usize,
}

impl Progress {
    fn new(num_leaves: usize) -> Self {
        let counters = |width: usize| (0..width.div_ceil(UNIT)).map(|_| AtomicUsize::new(0)).collect();
        Self {
            blocks: OnceLock::new(),
            units: (0..=num_leaves.ilog2()).map(|j| counters(num_leaves >> j)).collect(),
            num_leaves,
        }
    }

    fn claim(&self, first: usize, n: usize) {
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
        let cut = if num_leaves >= CUT_FROM { CUT } else { 0 };
        Self {
            nodes: Nodes::new(num_leaves, cut),
            cut,
            leaves: LeafHasher::new(8 * row_words, 8 * leaf_words),
            progress: Progress::new(num_leaves),
        }
    }

    pub fn absorb(&self, first_leaf: usize, rows: &[F64]) {
        let rows_bytes: &[u8] = cast_slice(rows);
        let n = rows_bytes.len() / self.leaves.row_bytes();
        let chunk = n.min(SCRATCH_LEAVES);
        self.progress.claim(first_leaf, n);
        unsafe {
            if self.cut == 0 {
                self.leaves.hash(rows_bytes, self.nodes.level_mut(0, first_leaf, n));
                return self.complete(0, first_leaf, n);
            }
            let tops = n >> self.cut;
            let mut scratch = [MaybeUninit::<Hash>::uninit(); 2 * SCRATCH_LEAVES];
            for (k, rchunk) in rows_bytes.chunks_exact(chunk * self.leaves.row_bytes()).enumerate() {
                let (a, b) = scratch.split_at_mut(SCRATCH_LEAVES);
                self.leaves.hash(rchunk, &mut a[..chunk]);
                let (mut src, mut dst, mut m) = (a, b, chunk);
                for _ in 0..self.cut {
                    let children = written_bytes(&src[..m]);
                    hash_many_from_state_uninit(children, 2 * OUT_LEN, &ZERO_STATE, digest_bytes(&mut dst[..m / 2]));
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
        let local = if self.cut == 0 || n == 0 {
            Vec::new()
        } else {
            let mut nodes = Nodes::new(n, 0);
            unsafe {
                LeafHasher::new(8 * row_words, 8 * leaf_words).hash(cast_slice(group_rows), nodes.level_mut(0, 0, n));
                nodes.climb(0, 0, n, self.cut);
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
