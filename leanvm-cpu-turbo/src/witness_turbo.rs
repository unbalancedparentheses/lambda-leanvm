//! Turbo AVX-512 + THP Checkpointed `Witness::generate` and L2-Resident On-the-Fly Round Advance.
//!
//! Key architectural breakthrough:
//! Instead of writing all 25 rounds (5.24 GiB!) to DDR5 DRAM during `Witness::generate`,
//! we store only 1 checkpoint every `K` rounds (`K in {1, 2, 3, 4, 6}` dividing `depth = 12`):
//!   - `K = 1`: 24 rounds stored (5.03 GiB, no round 0 needed — `open_inputs` reads `committed`!)
//!   - `K = 2`: 12 rounds stored (2.52 GiB, avg 0.5 Keccak rounds recomputed in L2)
//!   - `K = 3`:  8 rounds stored (1.68 GiB, avg 1.0 Keccak rounds recomputed in L2)
//!   - `K = 4`:  6 rounds stored (1.26 GiB, avg 1.5 Keccak rounds recomputed in L2)
//!   - `K = 6`:  4 rounds stored (0.84 GiB, avg 2.5 Keccak rounds recomputed in L2)
//!
//! Reading a checkpoint block from DRAM has the EXACT SAME bandwidth as reading the target round,
//! while advancing 1..2 Keccak rounds in AVX-512 (`vpternlogq` `0x96` Theta + `0xd2` Chi) happens
//! 100% inside each core's 1 MiB L2 cache with ZERO extra DRAM traffic!

use crate::simd512::*;
use std::cell::RefCell;
use std::mem::MaybeUninit;

use keccak_gkr::{OutputClaim, Shape};
use parallel::SendPtr;
use primitives::field::{F64, F128, F128Unreduced};
use primitives::hash::{PI, RC, RHO, ROUNDS, STATE_LANES};
use primitives::multilinear::eq_table;
use primitives::stream::Stream;
use verifier::keccak::{BITS, along};

use crate::huge::{assume_init_vec, take_or_alloc_huge};

pub const BLOCK: usize = 512;
pub const BLOCK_WORDS: usize = 8;
pub const BLOCK_LEN: usize = BITS * BLOCK_WORDS;

/// A contiguous THP-backed extent holding `n_slots` checkpoint rounds per block.
pub struct TurboExtent {
    first: usize,
    blocks: usize,
    words: Vec<MaybeUninit<u64>>,
}

#[derive(Clone, Copy)]
struct Slot {
    base: SendPtr<u64>,
    stride: usize,
}

impl TurboExtent {
    fn new(first: usize, blocks: usize, n_ckpts: usize) -> Self {
        Self::new_reusing(first, blocks, n_ckpts, &mut None)
    }

    fn new_reusing(
        first: usize,
        blocks: usize,
        n_ckpts: usize,
        reuse: &mut Option<Vec<MaybeUninit<u64>>>,
    ) -> Self {
        let len = blocks
            .checked_mul(n_ckpts * BLOCK_LEN)
            .expect("extent fits in memory");
        let words = take_or_alloc_huge(reuse, len);
        Self { first, blocks, words }
    }

    fn slot(&mut self, g: usize) -> Slot {
        assert!((self.first..self.first + self.blocks).contains(&g));
        Slot {
            base: SendPtr(unsafe { self.words.as_mut_ptr().add((g - self.first) * BLOCK_LEN).cast() }),
            stride: self.blocks * BLOCK_LEN,
        }
    }

    #[inline(always)]
    unsafe fn ckpt(&self, ckpt_idx: usize, g: usize) -> &[u64] {
        let words = &self.words[(ckpt_idx * self.blocks + g - self.first) * BLOCK_LEN..][..BLOCK_LEN];
        unsafe { words.assume_init_ref() }
    }
}

/// Reusable per-thread L2-resident scratch for advancing a checkpoint block `d` rounds in AVX-512.
pub struct AdvanceScratch {
    state: Vec<__m512i>,
    u_buf: Vec<__m512i>,
    /// Lazy second output buffer (`102.4 KiB`, allocated only on paired quad-row non-checkpoint rounds).
    u_buf2: Vec<__m512i>,
    c: Vec<__m512i>,
    d: Vec<__m512i>,
}

impl AdvanceScratch {
    pub fn new() -> Self {
        let zero = unsafe { _mm512_setzero_si512() };
        Self {
            state: vec![zero; BITS],
            u_buf: vec![zero; BITS],
            u_buf2: Vec::new(),
            c: vec![zero; 5 * 64],
            d: vec![zero; 5 * 64],
        }
    }
}

thread_local! {
    static TLS_ADVANCE: RefCell<Option<AdvanceScratch>> = const { RefCell::new(None) };
}

/// Borrow a thread-local L2-hot `AdvanceScratch` without heap allocation or zeroing.
#[inline]
pub fn with_advance_scratch<R>(f: impl FnOnce(&mut AdvanceScratch) -> R) -> R {
    TLS_ADVANCE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let scratch = guard.get_or_insert_with(AdvanceScratch::new);
        f(scratch)
    })
}

pub struct TurboWitness {
    pub shape: Shape,
    /// Checkpoint stride `K` dividing `shape.depth()` (`1, 2, 3, 4, or 6`).
    pub ckpt_k: usize,
    extent: TurboExtent,
    written: usize,
    padding: Option<TurboExtent>,
}

impl TurboWitness {
    #[inline(always)]
    pub fn written(&self) -> usize {
        self.written
    }

    /// Map a 1-based round `round in 1..=24` to `(ckpt_idx, ckpt_round)` where
    /// `ckpt_round <= round < ckpt_round + ckpt_k`.
    #[inline(always)]
    fn round_to_ckpt(&self, round: usize) -> (usize, usize) {
        debug_assert!((1..=ROUNDS).contains(&round));
        let k = self.ckpt_k;
        let idx = (round - 1) / k;
        let ckpt_round = idx * k + 1;
        (idx, ckpt_round)
    }

    /// Raw slice for checkpoint index `ckpt_idx` of block `g`.
    #[inline(always)]
    fn ckpt_slice(&self, ckpt_idx: usize, g: usize) -> &[u64] {
        if g >= self.written {
            let pad = self.padding.as_ref().expect("padding block");
            return unsafe { pad.ckpt(ckpt_idx, pad.first) };
        }
        unsafe { self.extent.ckpt(ckpt_idx, g) }
    }

    /// Materialize the pre-`chi` state `u` of `round` (`1..=24`) for block `g`.
    /// When `round` is a stored checkpoint, returns a direct zero-copy slice!
    /// Otherwise advances `round - ckpt_round` Keccak rounds 100% inside L2 cache into `scratch`.
    #[inline]
    pub fn layer_into<'a>(&'a self, round: usize, g: usize, scratch: &'a mut AdvanceScratch) -> &'a [u64] {
        assert!((1..=ROUNDS).contains(&round), "round {round} out of 1..={ROUNDS}");
        assert!(g < self.shape.n_blocks(), "block {g} out of bounds");
        let (ckpt_idx, ckpt_round) = self.round_to_ckpt(round);
        let base = self.ckpt_slice(ckpt_idx, g);
        if round == ckpt_round {
            return base;
        }
        unsafe {
            advance_u_avx512(base, ckpt_round, round, scratch);
            std::slice::from_raw_parts(scratch.u_buf.as_ptr().cast::<u64>(), BLOCK_LEN)
        }
    }

    /// Materialize a pair of pre-`chi` states `(g0, g1)` of `round` (`1..=24`) using a single
    /// `AdvanceScratch` (`state`/`c`/`d` stay L2-hot and `u_buf2` is allocated lazily only on
    /// non-checkpoint rounds).
    #[inline]
    pub fn layer_into_pair<'a>(
        &'a self,
        round: usize,
        g0: usize,
        g1: usize,
        scratch: &'a mut AdvanceScratch,
    ) -> (&'a [u64], &'a [u64]) {
        assert!((1..=ROUNDS).contains(&round), "round {round} out of 1..={ROUNDS}");
        assert!(g0 < self.shape.n_blocks() && g1 < self.shape.n_blocks(), "block out of bounds");
        let (ckpt_idx, ckpt_round) = self.round_to_ckpt(round);
        let base0 = self.ckpt_slice(ckpt_idx, g0);
        let base1 = self.ckpt_slice(ckpt_idx, g1);
        if round == ckpt_round {
            return (base0, base1);
        }
        unsafe {
            advance_u_avx512(base0, ckpt_round, round, scratch);
            if scratch.u_buf2.len() < BITS {
                scratch.u_buf2.resize(BITS, _mm512_setzero_si512());
            }
            std::mem::swap(&mut scratch.u_buf, &mut scratch.u_buf2);
            advance_u_avx512(base1, ckpt_round, round, scratch);
            let b0 = std::slice::from_raw_parts(scratch.u_buf2.as_ptr().cast::<u64>(), BLOCK_LEN);
            let b1 = std::slice::from_raw_parts(scratch.u_buf.as_ptr().cast::<u64>(), BLOCK_LEN);
            (b0, b1)
        }
    }

    /// Generate the checkpointed bit-sliced witness and committed stack (`full_stack`: `64*n` vs `50*n`).
    pub fn generate(
        shape: Shape,
        inputs: &[[u64; STATE_LANES]],
        full_stack: bool,
        ckpt_k: usize,
    ) -> (Self, Vec<F64>) {
        Self::generate_reusing(shape, inputs, full_stack, ckpt_k, &mut None, &mut None)
    }

    /// Generate the checkpointed witness reusing pre-faulted THP buffers (`extent_reuse`, `committed_reuse`).
    pub fn generate_reusing(
        shape: Shape,
        inputs: &[[u64; STATE_LANES]],
        full_stack: bool,
        ckpt_k: usize,
        extent_reuse: &mut Option<Vec<MaybeUninit<u64>>>,
        committed_reuse: &mut Option<Vec<MaybeUninit<F64>>>,
    ) -> (Self, Vec<F64>) {
        assert!(shape.depth().is_multiple_of(ckpt_k) && ckpt_k >= 1);
        assert!(inputs.len() <= shape.n(), "inputs exceed shape capacity");
        let n_ckpts = ROUNDS / ckpt_k;
        let n = shape.n();
        let active_slots = shape.slots();
        let total_words = if full_stack { 1usize << shape.stack_log() } else { active_slots * n };
        let mut committed = take_or_alloc_huge::<F64>(committed_reuse, total_words);

        // Parallel streaming zero-fill of spare slots (if full_stack).
        if full_stack && total_words > active_slots * n {
            let spare = &mut committed[active_slots * n..];
            let chunk = 1usize << 16;
            parallel::chunks_mut(spare, chunk, |_, slice| {
                let zeros = [F64(0); 1024];
                // SAFETY: the region is local to this task (or statement) and drops before the memory it writes is read.
                let stream = unsafe { Stream::new() };
                for dst in slice.chunks_mut(1024) {
                    stream.copy(dst, &zeros[..dst.len()]);
                }
            });
        }

        let col_ptr = SendPtr(committed.as_mut_ptr().cast::<u64>());
        let written = inputs.len().div_ceil(BLOCK);
        let padding = (written < shape.n_blocks()).then(|| {
            let mut pad_ext = TurboExtent::new(written, 1, n_ckpts);
            let mut scratch = AdvanceScratch::new();
            let mut pad_lanes = vec![0u64; active_slots * BLOCK];
            let slot = pad_ext.slot(written);
            unsafe {
                run_block_avx512::<true, false>(
                    shape.depth(),
                    ckpt_k,
                    &[],
                    Some(slot),
                    &mut scratch,
                    |s, w, words| {
                        pad_lanes[s * BLOCK + 64 * w..][..64].copy_from_slice(words);
                    },
                    |_, _, _| {},
                );
            }
            (pad_ext, pad_lanes)
        });

        let mut extent = TurboExtent::new_reusing(0, written, n_ckpts, extent_reuse);
        let slots: Vec<Slot> = (0..written).map(|g| extent.slot(g)).collect();

        parallel::map_reduce_with_state(
            shape.n_blocks(),
            || (),
            || (),
            |(), (), g| {
                // SAFETY: the region is local to this task (or statement) and drops before the memory it writes is read.
                let stream = unsafe { Stream::new() };
                with_advance_scratch(|scratch| unsafe {
                    if g < written {
                        let slice = &inputs[g * BLOCK..((g + 1) * BLOCK).min(inputs.len())];
                        run_block_avx512::<true, false>(
                            shape.depth(),
                            ckpt_k,
                            slice,
                            Some(slots[g]),
                            scratch,
                            |s, w, words| {
                                stream.copy_uninit(col_ptr.add(s * n + g * BLOCK + 64 * w), words);
                            },
                            |_, _, _| {},
                        );
                    } else {
                        let pad_lanes = &padding.as_ref().expect("padding").1;
                        for s in 0..active_slots {
                            stream.copy_uninit(
                                col_ptr.add(s * n + g * BLOCK),
                                &pad_lanes[s * BLOCK..][..BLOCK],
                            );
                        }
                    }
                });
            },
            |(), ()| (),
        );

        let committed = unsafe { assume_init_vec(committed) };
        let witness = Self {
            shape,
            ckpt_k,
            extent,
            written,
            padding: padding.map(|(ext, _)| ext),
        };
        (witness, committed)
    }

    /// Reclaim the underlying THP `extent` buffer for zero-syscall reuse in the next proof.
    pub fn into_extent_buf(self) -> Vec<MaybeUninit<u64>> {
        self.extent.words
    }

    /// Rebuild a checkpointed THP witness directly from `q_keccak`'s committed input lanes (`0..25*n`),
    /// matching EF's `keccak_gkr::Witness::from_committed` with `3.12×` lower RAM (`K=3`) and fused AVX-512!
    pub fn from_committed(shape: Shape, instances: usize, committed: &[F64], ckpt_k: usize) -> Self {
        Self::from_committed_reusing(shape, instances, committed, ckpt_k, &mut None)
    }

    /// Same as [`Self::from_committed`], reusing a pre-faulted THP extent buffer!
    pub fn from_committed_reusing(
        shape: Shape,
        instances: usize,
        committed: &[F64],
        ckpt_k: usize,
        extent_reuse: &mut Option<Vec<MaybeUninit<u64>>>,
    ) -> Self {
        assert!(shape.depth().is_multiple_of(ckpt_k) && ckpt_k >= 1);
        let n = shape.n();
        assert!(instances <= n && committed.len() >= STATE_LANES * n);
        let n_ckpts = ROUNDS / ckpt_k;
        let written = instances.div_ceil(BLOCK);
        let mut extent = TurboExtent::new_reusing(0, written, n_ckpts, extent_reuse);
        let slots: Vec<Slot> = (0..written).map(|g| extent.slot(g)).collect();

        parallel::map_reduce_with_state(
            written,
            || vec![[0u64; STATE_LANES]; BLOCK],
            || (),
            |inputs, (), g| {
                // Read a lane at a time (contiguous 512-word chunks) to avoid 25-stream set aliasing.
                for (lane, column) in committed[..STATE_LANES * n].chunks_exact(n).enumerate() {
                    for (input, word) in inputs.iter_mut().zip(&column[g * BLOCK..][..BLOCK]) {
                        input[lane] = word.0;
                    }
                }
                with_advance_scratch(|scratch| unsafe {
                    run_block_avx512::<false, false>(
                        shape.depth(),
                        ckpt_k,
                        inputs,
                        Some(slots[g]),
                        scratch,
                        |_, _, _| {},
                        |_, _, _| {},
                    );
                });
            },
            |(), ()| (),
        );

        let padding = (written < shape.n_blocks()).then(|| {
            let mut pad_ext = TurboExtent::new(written, 1, n_ckpts);
            let slot = pad_ext.slot(written);
            with_advance_scratch(|scratch| unsafe {
                run_block_avx512::<false, false>(
                    shape.depth(),
                    ckpt_k,
                    &[],
                    Some(slot),
                    scratch,
                    |_, _, _| {},
                    |_, _, _| {},
                );
            });
            pad_ext
        });

        Self {
            shape,
            ckpt_k,
            extent,
            written,
            padding,
        }
    }

    /// Compute the exact `OutputClaim` directly from the last checkpoint (`<= ckpt_k - 1` rounds +
    /// AVX-512 `vpternlogq(0xD2)` Chi+Iota + factored `packed_eq(&instance[..6])` `dot_base`!).
    /// Eliminates the `16 MiB` full `eq_table` allocation and `26.2M` scalar `F128×F64` multiplies!
    pub fn output_claim_from_witness(&self, instance: Vec<F128>) -> OutputClaim {
        let shape = self.shape;
        let low_eq = primitives::multilinear::packed_eq(&instance[..6]);
        let high_eq = eq_table(&instance[6..]);

        let lanes = parallel::map_reduce_with_state(
            shape.n_blocks(),
            || ([0u64; 64], [[0u64; BLOCK_WORDS]; 64]),
            || [F128Unreduced::ZERO; STATE_LANES],
            |(rows, chi_buf), acc, g| {
                with_advance_scratch(|scratch| {
                    let block = self.layer_into(ROUNDS, g, scratch);
                    let blk_zmm = block.as_ptr().cast::<__m512i>();
                    let chi_zmm = chi_buf.as_mut_ptr().cast::<__m512i>();
                    for lane in 0..STATE_LANES {
                        let a_base = 64 * lane;
                        let b_base = along(a_base, 1);
                        let c_base = along(a_base, 2);
                        unsafe {
                            if lane == 0 {
                                let rc = RC[ROUNDS - 1];
                                let all_ones = _mm512_set1_epi64(-1i64);
                                for z in 0..64 {
                                    let a = _mm512_loadu_si512(blk_zmm.add(a_base + z));
                                    let b = _mm512_loadu_si512(blk_zmm.add(b_base + z));
                                    let c = _mm512_loadu_si512(blk_zmm.add(c_base + z));
                                    let mut v = _mm512_ternarylogic_epi64::<0xD2>(a, b, c);
                                    if (rc >> z) & 1 == 1 {
                                        v = _mm512_xor_si512(v, all_ones);
                                    }
                                    _mm512_storeu_si512(chi_zmm.add(z), v);
                                }
                            } else {
                                for z in 0..64 {
                                    let a = _mm512_loadu_si512(blk_zmm.add(a_base + z));
                                    let b = _mm512_loadu_si512(blk_zmm.add(b_base + z));
                                    let c = _mm512_loadu_si512(blk_zmm.add(c_base + z));
                                    _mm512_storeu_si512(
                                        chi_zmm.add(z),
                                        _mm512_ternarylogic_epi64::<0xD2>(a, b, c),
                                    );
                                }
                            }
                        }
                        let mut sum = acc[lane];
                        for w in 0..BLOCK_WORDS {
                            for z in 0..64 {
                                rows[z] = chi_buf[z][w];
                            }
                            unsafe { transpose64_avx512(rows) };
                            let d = primitives::field::dot_base(
                                &low_eq,
                                primitives::cast_slice::<u64, F64>(&rows[..]),
                            )
                            .reduce();
                            sum ^= high_eq[8 * g + w].mul_unreduced(d);
                        }
                        acc[lane] = sum;
                    }
                });
            },
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x ^= y;
                }
                a
            },
        );
        OutputClaim {
            instance,
            lanes: lanes.map(F128Unreduced::reduce),
        }
    }
}

const ORDER: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];

const SCATTER: [u8; 64] = {
    let mut idx = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        idx[i] = (8 * ORDER[i % 8] + i / 8) as u8;
        i += 1;
    }
    idx
};

#[inline(always)]
pub unsafe fn transpose64_avx512(a: &mut [u64; 64]) {
    unsafe {
        let w: [__m512i; 8] = std::array::from_fn(|g| {
            bit_transpose_64bytes_m512(_mm512_loadu_si512(a.as_ptr().add(8 * g).cast()))
        });
        let mut r = w;
        for g in 0..4 {
            r[g] = _mm512_shuffle_i64x2::<0b01_00_01_00>(w[g], w[g + 4]);
            r[g + 4] = _mm512_shuffle_i64x2::<0b11_10_11_10>(w[g], w[g + 4]);
        }
        let mut q = r;
        for g in [0, 1, 4, 5] {
            q[g] = _mm512_shuffle_i64x2::<0b10_00_10_00>(r[g], r[g + 2]);
            q[g + 2] = _mm512_shuffle_i64x2::<0b11_01_11_01>(r[g], r[g + 2]);
        }
        let scatter = _mm512_loadu_si512(SCATTER.as_ptr().cast());
        for b in (0..8).step_by(2) {
            let lo = _mm512_unpacklo_epi64(q[b], q[b + 1]);
            let hi = _mm512_unpackhi_epi64(q[b], q[b + 1]);
            _mm512_storeu_si512(a.as_mut_ptr().add(8 * b).cast(), _mm512_permutexvar_epi8(scatter, lo));
            _mm512_storeu_si512(
                a.as_mut_ptr().add(8 * b + 8).cast(),
                _mm512_permutexvar_epi8(scatter, hi),
            );
        }
    }
}

/// Fused `chi + iota` on `u` -> `state`, computing Theta column parities `c` in the SAME pass!
/// Processes ONE `y` lane at a time (`for x { y=0 init c; for y in 1..5 { chi + c ^= s } }`) so at
/// most 5 streams at 4 KiB multiples are active simultaneously — ZERO 4K-aliasing L1d conflicts on
/// Zen 5's 12-way L1d (vs 21 simultaneous streams when processing all 5 `y` lanes together)!
#[inline(always)]
/// Fused Chi+Iota+Theta_C reading `u` via unaligned `_mm512_loadu_si512` (zero 64-byte alignment UB!).
unsafe fn chi_iota_and_theta_c_avx512(
    u: &[u64],
    state: &mut [__m512i],
    c: &mut [__m512i],
    round: usize,
) {
    debug_assert!(u.len() >= BLOCK_LEN);
    unsafe {
        let up = u.as_ptr();
        let sp = state.as_mut_ptr();
        let cp = c.as_mut_ptr();
        let all_ones = _mm512_set1_epi64(-1i64);
        let rc = RC[round - 1];
        let ld = |pos: usize| _mm512_loadu_si512(up.add(pos * BLOCK_WORDS).cast());
        for x in 0..5 {
            let cb = 64 * x;
            // y = 0: initializes `c[cb..cb+64]` (and applies Iota on `x == 0`)
            {
                let b0 = 64 * x;
                let a1 = along(b0, 1);
                let a2 = along(b0, 2);
                if x == 0 {
                    for z in 0..64 {
                        let mut s = _mm512_ternarylogic_epi64::<0xd2>(ld(b0 + z), ld(a1 + z), ld(a2 + z));
                        if (rc >> z) & 1 == 1 {
                            s = _mm512_xor_si512(s, all_ones);
                        }
                        *sp.add(b0 + z) = s;
                        *cp.add(cb + z) = s;
                    }
                } else {
                    for z in 0..64 {
                        let s = _mm512_ternarylogic_epi64::<0xd2>(ld(b0 + z), ld(a1 + z), ld(a2 + z));
                        *sp.add(b0 + z) = s;
                        *cp.add(cb + z) = s;
                    }
                }
            }
            // y = 1..5: accumulates into L1d-hot `4 KiB` `c[cb..cb+64]` (only 5 active streams -> 0 L1d conflicts!)
            for y in 1..5 {
                let by = 64 * (x + 5 * y);
                let a1 = along(by, 1);
                let a2 = along(by, 2);
                for z in 0..64 {
                    let s = _mm512_ternarylogic_epi64::<0xd2>(ld(by + z), ld(a1 + z), ld(a2 + z));
                    *sp.add(by + z) = s;
                    *cp.add(cb + z) = _mm512_xor_si512(*cp.add(cb + z), s);
                }
            }
        }
    }
}

/// Apply `theta (from precomputed c) + rho + pi` on `state` -> `u` with split contiguous
/// rotation runs and raw pointer indexing (ZERO bounds checks!).
#[inline(always)]
unsafe fn linear_from_c_avx512(state: &[__m512i], u: &mut [__m512i], c: &[__m512i], d: &mut [__m512i]) {
    unsafe {
        let sp = state.as_ptr();
        let up = u.as_mut_ptr();
        let cp = c.as_ptr();
        let dp = d.as_mut_ptr();
        for x in 0..5 {
            let cm = 64 * ((x + 4) % 5);
            let cp_b = 64 * ((x + 1) % 5);
            let db = 64 * x;
            *dp.add(db) = _mm512_xor_si512(*cp.add(cm), *cp.add(cp_b + 63));
            for z in 1..64 {
                *dp.add(db + z) = _mm512_xor_si512(*cp.add(cm + z), *cp.add(cp_b + z - 1));
            }
        }
        for lane in 0..STATE_LANES {
            let rot = RHO[lane] as usize;
            let dst_base = 64 * PI[lane];
            let src_base = 64 * lane;
            let d_base = 64 * (lane % 5);
            let split = 64 - rot;
            for z in 0..split {
                *up.add(dst_base + z + rot) = _mm512_xor_si512(*sp.add(src_base + z), *dp.add(d_base + z));
            }
            for z in split..64 {
                *up.add(dst_base + z - split) = _mm512_xor_si512(*sp.add(src_base + z), *dp.add(d_base + z));
            }
        }
    }
}

/// Compute Theta `c` + `d` + `rho + pi` on `state` -> `u` (used only for round 1).
#[inline(always)]
unsafe fn linear_avx512(state: &[__m512i], u: &mut [__m512i], c: &mut [__m512i], d: &mut [__m512i]) {
    unsafe {
        for x in 0..5 {
            let b0 = 64 * x;
            let b1 = 64 * (x + 5);
            let b2 = 64 * (x + 10);
            let b3 = 64 * (x + 15);
            let b4 = 64 * (x + 20);
            let cb = 64 * x;
            for z in 0..64 {
                let t = _mm512_ternarylogic_epi64::<0x96>(state[b0 + z], state[b1 + z], state[b2 + z]);
                c[cb + z] = _mm512_ternarylogic_epi64::<0x96>(t, state[b3 + z], state[b4 + z]);
            }
        }
        linear_from_c_avx512(state, u, c, d);
    }
}

/// Advance pre-`chi` state `u` from `from_round` to `to_round` (`to_round > from_round`) in L2 cache.
#[inline]
unsafe fn advance_u_avx512(src_u: &[u64], from_round: usize, to_round: usize, scratch: &mut AdvanceScratch) {
    unsafe {
        // First step reads directly from `src_u` via unaligned loads (0 alignment UB!).
        chi_iota_and_theta_c_avx512(src_u, &mut scratch.state, &mut scratch.c, from_round);
        linear_from_c_avx512(&scratch.state, &mut scratch.u_buf, &scratch.c, &mut scratch.d);
        for cur in (from_round + 1)..to_round {
            let u_u64 = std::slice::from_raw_parts(scratch.u_buf.as_ptr().cast::<u64>(), BLOCK_LEN);
            chi_iota_and_theta_c_avx512(u_u64, &mut scratch.state, &mut scratch.c, cur);
            linear_from_c_avx512(&scratch.state, &mut scratch.u_buf, &scratch.c, &mut scratch.d);
        }
    }
}

/// Fast fused AVX-512 `block_lanes` for `lean_vm_turbo` (ZERO per-block zero-fill, `vpternlogq` Chi+Theta!).
pub fn block_lanes_avx512(depth: usize, inputs: &[[u64; STATE_LANES]]) -> Vec<u64> {
    assert!(
        depth > 0 && depth <= ROUNDS && ROUNDS.is_multiple_of(depth),
        "depth {depth} must divide ROUNDS={ROUNDS}"
    );
    assert!(inputs.len() <= BLOCK, "block_lanes_avx512 accepts at most {BLOCK} inputs");
    let slots = STATE_LANES * (ROUNDS / depth);
    let mut out = primitives::uninit_vec::<u64>(slots * BLOCK);
    with_advance_scratch(|scratch| unsafe {
        run_block_avx512::<true, false>(
            depth,
            1,
            inputs,
            None,
            scratch,
            |s, w, words| {
                let dst = out.as_mut_ptr().add(s * BLOCK + 64 * w).cast::<u64>();
                std::ptr::copy_nonoverlapping(words.as_ptr(), dst, 64);
            },
            |_, _, _| {},
        );
    });
    unsafe { assume_init_vec(out) }
}

/// Fast fused AVX-512 `block_lanes` + round-24 output lanes (`(committed_slots, output_lanes)`).
pub fn block_lanes_and_outputs_avx512(depth: usize, inputs: &[[u64; STATE_LANES]]) -> (Vec<u64>, Vec<u64>) {
    assert!(
        depth > 0 && depth <= ROUNDS && ROUNDS.is_multiple_of(depth),
        "depth {depth} must divide ROUNDS={ROUNDS}"
    );
    assert!(
        inputs.len() <= BLOCK,
        "block_lanes_and_outputs_avx512 accepts at most {BLOCK} inputs"
    );
    let slots = STATE_LANES * (ROUNDS / depth);
    let mut ckpt_out = primitives::uninit_vec::<u64>(slots * BLOCK);
    let mut final_out = primitives::uninit_vec::<u64>(STATE_LANES * BLOCK);
    with_advance_scratch(|scratch| unsafe {
        run_block_avx512::<true, true>(
            depth,
            1,
            inputs,
            None,
            scratch,
            |s, w, words| {
                let dst = ckpt_out.as_mut_ptr().add(s * BLOCK + 64 * w).cast::<u64>();
                std::ptr::copy_nonoverlapping(words.as_ptr(), dst, 64);
            },
            |lane, w, words| {
                let dst = final_out.as_mut_ptr().add(lane * BLOCK + 64 * w).cast::<u64>();
                std::ptr::copy_nonoverlapping(words.as_ptr(), dst, 64);
            },
        );
    });
    unsafe { (assume_init_vec(ckpt_out), assume_init_vec(final_out)) }
}

/// Run `depth` rounds of AVX-512 Keccak on one `<= 512`-instance block and write all committed
/// lane chunks directly via callback `emit(slot, word_group_0..8, &[u64; 64])` (zero intermediate
/// `204.8 KiB` heap buffer per block!).
#[inline]
pub fn emit_block_lanes_avx512(
    depth: usize,
    inputs: &[[u64; STATE_LANES]],
    emit: impl FnMut(usize, usize, &[u64; 64]),
) {
    assert!(
        depth > 0 && depth <= ROUNDS && ROUNDS.is_multiple_of(depth),
        "depth {depth} must divide ROUNDS={ROUNDS}"
    );
    assert!(inputs.len() <= BLOCK, "emit_block_lanes_avx512 accepts at most {BLOCK} inputs");
    with_advance_scratch(|scratch| unsafe {
        run_block_avx512::<true, false>(depth, 1, inputs, None, scratch, emit, |_, _, _| {});
    });
}

/// Run all 24 rounds of AVX-512 Keccak on one `<= 512`-instance block in L1/L2 cache, emitting
/// BOTH committed checkpoint slots (`0, depth, ...`) AND the 25 round-24 output lanes directly
/// via callbacks (eliminates ~180k scalar `keccak_f` calls in `KeccakTable::fill`!).
#[inline]
pub fn emit_block_lanes_and_outputs_avx512(
    depth: usize,
    inputs: &[[u64; STATE_LANES]],
    emit_ckpt: impl FnMut(usize, usize, &[u64; 64]),
    emit_out: impl FnMut(usize, usize, &[u64; 64]),
) {
    assert!(
        depth > 0 && depth <= ROUNDS && ROUNDS.is_multiple_of(depth),
        "depth {depth} must divide ROUNDS={ROUNDS}"
    );
    assert!(
        inputs.len() <= BLOCK,
        "emit_block_lanes_and_outputs_avx512 accepts at most {BLOCK} inputs"
    );
    with_advance_scratch(|scratch| unsafe {
        run_block_avx512::<true, true>(depth, 1, inputs, None, scratch, emit_ckpt, emit_out);
    });
}

unsafe fn run_block_avx512<const EMIT: bool, const EMIT_OUT: bool>(
    depth: usize,
    ckpt_k: usize,
    inputs: &[[u64; STATE_LANES]],
    slot: Option<Slot>,
    scratch: &mut AdvanceScratch,
    mut commit: impl FnMut(usize, usize, &[u64; 64]),
    mut emit_out: impl FnMut(usize, usize, &[u64; 64]),
) {
    unsafe {
        let state = &mut scratch.state;
        let u = &mut scratch.u_buf;
        let c = &mut scratch.c;
        let d = &mut scratch.d;

        let state_u64 = state.as_mut_ptr().cast::<u64>();
        let mut rows = [0u64; 64];
        for lane in 0..STATE_LANES {
            for w in 0..BLOCK_WORDS {
                let base_i = 64 * w;
                for i in 0..64 {
                    rows[i] = inputs.get(base_i + i).map_or(0, |x| x[lane]);
                }
                if EMIT {
                    // Emit round-0 lanes directly BEFORE transposing (saves 200 transpose64/block!).
                    commit(lane, w, &rows);
                }
                transpose64_avx512(&mut rows);
                for z in 0..64 {
                    *state_u64.add((64 * lane + z) * BLOCK_WORDS + w) = rows[z];
                }
            }
        }

        let mut emit_lanes = |m: usize, state_ptr: *const u64| {
            let mut rows = [0u64; 64];
            for lane in 0..STATE_LANES {
                for w in 0..BLOCK_WORDS {
                    for z in 0..64 {
                        rows[z] = *state_ptr.add((64 * lane + z) * BLOCK_WORDS + w);
                    }
                    transpose64_avx512(&mut rows);
                    commit(STATE_LANES * m + lane, w, &rows);
                }
            }
        };

        // SAFETY: the region is local to this task (or statement) and drops before the memory it writes is read.
        let stream = unsafe { Stream::new() };
        let store_ckpt = |ckpt_idx: usize, buf: &[__m512i]| {
            if let Some(slot) = slot {
                let words = std::slice::from_raw_parts(buf.as_ptr().cast::<u64>(), BLOCK_LEN);
                stream.copy_uninit(slot.base.add(ckpt_idx * slot.stride), words);
            }
        };

        let last = if slot.is_some() || EMIT_OUT {
            ROUNDS
        } else {
            ROUNDS - depth
        };

        for round in 1..=last {
            if round == 1 {
                linear_avx512(state, u, c, d);
            } else {
                linear_from_c_avx512(state, u, c, d);
            }
            // Store ONLY checkpoint rounds (`(round - 1) % ckpt_k == 0`)!
            if (round - 1).is_multiple_of(ckpt_k) {
                store_ckpt((round - 1) / ckpt_k, u);
            }
            let u_u64 = std::slice::from_raw_parts(u.as_ptr().cast::<u64>(), BLOCK_LEN);
            chi_iota_and_theta_c_avx512(u_u64, state, c, round);
            if EMIT && round.is_multiple_of(depth) && round < ROUNDS {
                emit_lanes(round / depth, state.as_ptr().cast());
            }
        }

        if EMIT_OUT {
            let state_ptr: *const u64 = state.as_ptr().cast();
            let mut rows = [0u64; 64];
            for lane in 0..STATE_LANES {
                for w in 0..BLOCK_WORDS {
                    for z in 0..64 {
                        rows[z] = *state_ptr.add((64 * lane + z) * BLOCK_WORDS + w);
                    }
                    transpose64_avx512(&mut rows);
                    emit_out(lane, w, &rows);
                }
            }
        }
    }
}
