//! Turbo AVX-512 + Pure-Base `F64` Count Tree + 5-Point Toom-3 Bus GKR (`100%` byte-identical to EF!).
//!
//! Key M4 upgrades over EF's `lean_vm_core::gkr`:
//! 1. **Pure-Base `F64` Count Tree (`LevelData::Base`):** Tree 2 (`count`) has `beta = 0, w = (1, 0, ...)`,
//!    so all leaves and every product-tree layer stay in `F64` (8 B vs 16 B = 50% less RAM & DDR5 traffic):
//!    - `products_f64_into`: `3×` fewer `VPCLMULQDQ` (`2` vs `6` per 8 lanes).
//!    - `load_runs_f64`: single 8×8 `transpose8` (`2×` faster).
//!    - `add_message_base`: `46` vs `84` `VPCLMULQDQ` per group (`1.83×` fewer CLMULs!).
//!    - `fold_pairs_base`: `4` vs `6` `VPCLMULQDQ` (`1.5×` fewer CLMULs!).
//! 2. **5-Point Toom-3 `{0, 1, ∞, x, x+1}`** in `add_message` & `add_message_base`:
//!    cuts `mul_sum`s from `6 → 5` per group using branchless 3-op/5-op `times_x`/`times_x2` (0 CLMULs!),
//!    recovering `(q0+q1, c2, c3, c4)` once per `Message::flush()` (every 512 groups).
//! 3. **THP (`uninit_huge_vec`) + Reusable Layer Ping-Pong `groups`/`spare` + Single-Dispatch `message_all`
//!    and `32 MiB` L3 Streaming Cutoff:** eliminates 18× `mmap`/`munmap` TLB shootdowns per proof and keeps
//!    <= 32 MiB layers hot in Zen 5's 64 MiB L3!

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::chunks_exact_to_as_chunks,
    clippy::single_range_in_vec_init
)]

use std::mem::MaybeUninit;
use std::ops::Range;

use crate::PAR_THRESHOLD;
use crate::transcript::ProverState;
use primitives::field::{F64, F128, F128Unreduced, mul_unreduced4, mul2, mul4};
use primitives::multilinear::{eq_table, interp};
use primitives::stream::Stream;
use verifier::N_BUS_TREES;

/// Non-temporal store cutoff: keep outputs <= 32 MiB hot in one CCD's 32 MiB L3 (avoiding RFO > 32 MiB!).
const STREAM_CUTOFF_BYTES: usize = 32 << 20;

fn window_rows(total: usize) -> usize {
    let tasks = parallel::num_threads() * 16;
    total.div_ceil(tasks).clamp(64, 1 << 10)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
fn add4(a: [F128; 4], b: [F128; 4]) -> [F128; 4] {
    std::array::from_fn(|i| a[i] + b[i])
}

fn add5(a: [F128; 5], b: [F128; 5]) -> [F128; 5] {
    std::array::from_fn(|i| a[i] + b[i])
}

fn sum_tasks5(tasks: usize, parallel: bool, f: impl Fn(usize) -> [F128; 5] + Sync) -> [F128; 5] {
    if parallel {
        parallel::map_reduce(tasks, || [F128::ZERO; 5], f, add5)
    } else {
        (0..tasks).map(f).fold([F128::ZERO; 5], add5)
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
pub use vertical::{BaseGroup, Group};
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
pub(crate) use vertical::{pack_and_products_f64_into, pack_and_products_into};

/// A product-tree level: extension-field `F128` for push/pull trees, pure base-field `F64` for
/// the count tree, or pre-transposed AVX-512 `MaybeUninit<Group>`/`MaybeUninit<BaseGroup>` layout
/// where identity padding groups covered by `ones` are never written or read (zero UB, zero wasted DRAM!).
pub enum LevelData {
    Ext(Vec<F128>),
    Base(Vec<F64>),
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    ExtGroups(Vec<MaybeUninit<Group>>, usize),
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    BaseGroups(Vec<MaybeUninit<BaseGroup>>, usize),
}

impl Default for LevelData {
    fn default() -> Self {
        Self::Ext(Vec::new())
    }
}

impl LevelData {
    pub fn len(&self) -> usize {
        match self {
            Self::Ext(v) => v.len(),
            Self::Base(v) => v.len(),
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "vpclmulqdq"
            ))]
            Self::ExtGroups(_, n) | Self::BaseGroups(_, n) => *n,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn root(&self) -> F128 {
        match self {
            Self::Ext(v) => v[0],
            Self::Base(v) => F128::from(v[0]),
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "vpclmulqdq"
            ))]
            Self::ExtGroups(..) | Self::BaseGroups(..) => {
                unreachable!("root layer is never stored in pre-packed Group layout")
            }
        }
    }

    fn pair_root(&self) -> [F128; 2] {
        match self {
            Self::Ext(v) => match v.as_slice() {
                [l, r] => [*l, *r],
                [l] => [*l, F128::ONE],
                _ => unreachable!("the root's children have at most two explicit nodes"),
            },
            Self::Base(v) => match v.as_slice() {
                [l, r] => [F128::from(*l), F128::from(*r)],
                [l] => [F128::from(*l), F128::ONE],
                _ => unreachable!("the root's children have at most two explicit nodes"),
            },
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "vpclmulqdq"
            ))]
            Self::ExtGroups(..) | Self::BaseGroups(..) => {
                unreachable!("root-most layer is never stored in pre-packed Group layout")
            }
        }
    }
}

/// `out[i] = ∏ current[4i..4i+4]`, for `out.len() == current.len() / 4`. Returns `out`, written.
pub(crate) fn products_into<'o>(current: &[F128], out: &'o mut [MaybeUninit<F128>]) -> &'o mut [F128] {
    assert_eq!(out.len(), current.len() / 4, "a product per four-tuple");
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    let done = vertical::products_into(current, out);
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    )))]
    let done = 0;
    for (row, slot) in out.iter_mut().enumerate().skip(done) {
        let [left, right] = mul2(
            [current[4 * row], current[4 * row + 2]],
            [current[4 * row + 1], current[4 * row + 3]],
        );
        slot.write(left * right);
    }
    unsafe { out.assume_init_mut() }
}

/// Pure base-field `F64` four-tuple products (`3×` fewer `VPCLMULQDQ` than `F128`!).
pub(crate) fn products_f64_into<'o>(current: &[F64], out: &'o mut [MaybeUninit<F64>]) -> &'o mut [F64] {
    assert_eq!(out.len(), current.len() / 4, "a product per four-tuple");
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    let done = vertical::products_f64_into(current, out);
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    )))]
    let done = 0;
    for (row, slot) in out.iter_mut().enumerate().skip(done) {
        let l = current[4 * row] * current[4 * row + 1];
        let r = current[4 * row + 2] * current[4 * row + 3];
        slot.write(l * r);
    }
    unsafe { out.assume_init_mut() }
}

/// A level of `n` extension values, padded in capacity to a multiple of 4.
pub(crate) fn level(n: usize) -> Vec<MaybeUninit<F128>> {
    let mut values = primitives::uninit_vec(n.next_multiple_of(4));
    values.truncate(n);
    values
}

/// A level of `n` base-field `F64` values, padded in capacity to a multiple of 4.
pub(crate) fn level_f64(n: usize) -> Vec<MaybeUninit<F64>> {
    let mut values = primitives::uninit_vec(n.next_multiple_of(4));
    values.truncate(n);
    values
}

fn next_level_ext(current: &[F128]) -> Vec<F128> {
    const ROWS: usize = 1 << 9;
    let full_rows = current.len() / 4;
    let mut next = level(current.len().div_ceil(4));
    let use_stream = next.len() * std::mem::size_of::<F128>() > STREAM_CUTOFF_BYTES;
    if full_rows >= PAR_THRESHOLD {
        parallel::chunks_mut(&mut next[..full_rows], ROWS, |task, destination| {
            let start = 4 * ROWS * task;
            if use_stream {
                let mut stage = [MaybeUninit::uninit(); ROWS];
                let stage = products_into(&current[start..start + 4 * destination.len()], &mut stage[..destination.len()]);
                Stream::new().copy(destination, stage);
            } else {
                products_into(&current[start..start + 4 * destination.len()], destination);
            }
        });
    } else {
        products_into(&current[..4 * full_rows], &mut next[..full_rows]);
    }
    let tail = &current[4 * full_rows..];
    if !tail.is_empty() {
        let child = |index| tail.get(index).copied().unwrap_or(F128::ONE);
        let [left, right] = mul2([child(0), child(2)], [child(1), child(3)]);
        next[full_rows].write(left * right);
    }
    unsafe { primitives::assume_init_vec(next) }
}

fn next_level_base(current: &[F64]) -> Vec<F64> {
    const ROWS: usize = 1 << 10;
    let full_rows = current.len() / 4;
    let mut next = level_f64(current.len().div_ceil(4));
    let use_stream = next.len() * std::mem::size_of::<F64>() > STREAM_CUTOFF_BYTES;
    if full_rows >= PAR_THRESHOLD {
        parallel::chunks_mut(&mut next[..full_rows], ROWS, |task, destination| {
            let start = 4 * ROWS * task;
            if use_stream {
                let mut stage = [MaybeUninit::uninit(); ROWS];
                let stage = products_f64_into(&current[start..start + 4 * destination.len()], &mut stage[..destination.len()]);
                Stream::new().copy(destination, stage);
            } else {
                products_f64_into(&current[start..start + 4 * destination.len()], destination);
            }
        });
    } else {
        products_f64_into(&current[..4 * full_rows], &mut next[..full_rows]);
    }
    let tail = &current[4 * full_rows..];
    if !tail.is_empty() {
        let child = |index| tail.get(index).copied().unwrap_or(F64::ONE);
        next[full_rows].write((child(0) * child(1)) * (child(2) * child(3)));
    }
    unsafe { primitives::assume_init_vec(next) }
}

fn next_level(current: &LevelData) -> LevelData {
    match current {
        LevelData::Ext(v) => LevelData::Ext(next_level_ext(v)),
        LevelData::Base(v) => LevelData::Base(next_level_base(v)),
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq"
        ))]
        LevelData::ExtGroups(..) | LevelData::BaseGroups(..) => {
            unreachable!("next_level is only called on levels >= 4 (fours/sixteens)")
        }
    }
}

/// A tree's leaves, with the two levels above them, and its runs of identity leaves.
pub struct Leaves {
    pub values: LevelData,
    pub(crate) fours: LevelData,
    pub(crate) sixteens: LevelData,
    pub ones: Vec<Range<usize>>,
}

fn build_layers(leaves: Leaves, mu: usize) -> Vec<LevelData> {
    let mut layers: Vec<LevelData> = (0..=mu).map(|_| LevelData::default()).collect();
    layers[0] = leaves.values;
    let mut level = 0;
    for (given, below) in [(2, leaves.fours), (4, leaves.sixteens)] {
        if given <= mu {
            layers[given] = below;
            level = given;
        }
    }
    while level + 2 <= mu {
        let next = next_level(&layers[level]);
        level += 2;
        layers[level] = next;
    }
    if level < mu {
        layers[mu] = match &layers[level] {
            LevelData::Ext(v) => match v.as_slice() {
                [root] => LevelData::Ext(vec![*root]),
                [left, right] => LevelData::Ext(vec![*left * *right]),
                _ => unreachable!("the final binary layer has at most two explicit nodes"),
            },
            LevelData::Base(v) => match v.as_slice() {
                [root] => LevelData::Base(vec![*root]),
                [left, right] => LevelData::Base(vec![*left * *right]),
                _ => unreachable!("the final binary layer has at most two explicit nodes"),
            },
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "vpclmulqdq"
            ))]
            LevelData::ExtGroups(..) | LevelData::BaseGroups(..) => {
                unreachable!("final binary layer is never in pre-packed Group layout")
            }
        };
    }
    layers
}

struct SplitEq {
    lo: Vec<F128>,
    hi: Vec<F128>,
    lo_bits: usize,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    lo8: Vec<vertical::V128>,
}

impl SplitEq {
    fn new(vars: &[F128]) -> Self {
        let lo_bits = vars.len().div_ceil(2).max(vars.len().min(3));
        let (low, high) = vars.split_at(lo_bits);
        let lo = eq_table(low);
        Self {
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "vpclmulqdq"
            ))]
            lo8: lo.as_chunks::<8>().0.iter().map(vertical::V128::load).collect(),
            lo,
            hi: eq_table(high),
            lo_bits,
        }
    }

    #[inline]
    fn sum5(&self, range: Range<usize>, term: impl Fn(usize, F128) -> [F128Unreduced; 5]) -> [F128; 5] {
        let mask = (1usize << self.lo_bits) - 1;
        let mut total = [F128::ZERO; 5];
        let mut start = range.start;
        while start < range.end {
            let block = start >> self.lo_bits;
            let end = range.end.min((block + 1) << self.lo_bits);
            let block_sum = (start..end).fold([F128Unreduced::ZERO; 5], |mut acc, p| {
                let t = term(p, self.lo[p & mask]);
                for i in 0..5 {
                    acc[i] ^= t[i];
                }
                acc
            });
            let hi = self.hi[block];
            let r0 = mul4([hi; 4], std::array::from_fn(|i| block_sum[i].reduce()));
            let r4 = hi * block_sum[4].reduce();
            total = add5(total, [r0[0], r0[1], r0[2], r0[3], r4]);
            start = end;
        }
        total
    }

    fn sum_range(&self, range: Range<usize>) -> F128 {
        let mask = (1usize << self.lo_bits) - 1;
        let mut total = F128::ZERO;
        let mut start = range.start;
        while start < range.end {
            let block = start >> self.lo_bits;
            let blk_start = block << self.lo_bits;
            let blk_end = (block + 1) << self.lo_bits;
            if start == blk_start && blk_end <= range.end {
                total += self.hi[block];
                start = blk_end;
            } else {
                let end = range.end.min(blk_end);
                let mut acc = F128::ZERO;
                for p in start..end {
                    acc += self.lo[p & mask];
                }
                total += self.hi[block] * acc;
                start = end;
            }
        }
        total
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    fn sum_groups(&self, range: Range<usize>) -> F128 {
        let shift = self.lo_bits - 3;
        let mask = (1usize << shift) - 1;
        let mut total = F128::ZERO;
        let mut g = range.start;
        while g < range.end {
            let blk = g >> shift;
            let blk_start = blk << shift;
            let blk_end = (blk + 1) << shift;
            if g == blk_start && blk_end <= range.end {
                total += self.hi[blk];
                g = blk_end;
            } else {
                let end = range.end.min(blk_end);
                let mut acc = vertical::V128::zero();
                for i in g..end {
                    acc = acc + self.lo8[i & mask];
                }
                total += self.hi[blk] * acc.xor_sum();
                g = end;
            }
        }
        total
    }
}

#[inline(always)]
fn quartic_summand(lines: [[F128; 2]; 4], equality: F128) -> [F128Unreduced; 5] {
    let [[g0, s0], [g1, s1], [g2, s2], [g3, s3]] = lines;
    let [a0, d0, right0, right2] = mul4([equality, equality, g2, s2], [g0, s0, g3, s3]);
    let [left0, left2, left_at_one, right_at_one] = mul4([a0, d0, a0 + d0, g2 + s2], [g1, s1, g1 + s1, g3 + s3]);
    let left1 = left_at_one + left0 + left2;
    let right1 = right_at_one + right0 + right2;
    let [c0, c4, middle, at_one] = mul_unreduced4(
        [left0, left2, left1, left_at_one],
        [right0, right2, right1, right_at_one],
    );
    let cross_even = (left0 + left2).mul_unreduced(right0 + right2);
    let cross_high = (left1 + left2).mul_unreduced(right1 + right2);
    [c0 ^ at_one, cross_even ^ c0 ^ c4 ^ middle, cross_high ^ middle ^ c4, c4, c0]
}

/// The base values as extension ones, converted across the pool: a count tree's first layer is millions of
/// values, too many for the dispatching thread alone.
#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
)))]
fn base_to_ext(v: &[F64]) -> Vec<F128> {
    const CHUNK: usize = 1 << 14;
    let mut out = primitives::uninit_vec::<F128>(v.len());
    parallel::chunks_mut(&mut out, CHUNK, |i, dst| {
        for (dst, &x) in dst.iter_mut().zip(&v[i * CHUNK..]) {
            dst.write(F128::from(x));
        }
    });
    // SAFETY: the chunks tile `out`, and each wrote every one of its entries.
    unsafe { primitives::assume_init_vec(out) }
}

fn coarsen(ones: &[Range<usize>], shift: usize) -> Vec<Range<usize>> {
    ones.iter()
        .map(|r| r.start.div_ceil(1 << shift)..r.end >> shift)
        .filter(|r| !r.is_empty())
        .collect()
}

fn runs<'a>(range: Range<usize>, ones: &'a [Range<usize>]) -> impl Iterator<Item = (Range<usize>, bool)> + 'a {
    let first = ones.partition_point(|r| r.end <= range.start);
    let mut ones = ones[first..].iter().peekable();
    let mut at = range.start;
    std::iter::from_fn(move || {
        if at >= range.end {
            return None;
        }
        let run = match ones.peek() {
            Some(r) if r.start <= at => {
                let end = r.end.min(range.end);
                ones.next();
                (at..end, true)
            }
            Some(r) => (at..r.start.min(range.end), false),
            None => (at..range.end, false),
        };
        at = run.0.end;
        Some(run)
    })
}

pub(crate) const SKIP_IDENTITY: bool = cfg!(target_arch = "x86_64");

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
const VERTICAL_ROWS: usize = 1 << 10;

struct QuaternaryLayerState {
    values: Vec<F128>,
    base_values: Option<Vec<F64>>,
    logical_rows: usize,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    init_groups: Option<Vec<MaybeUninit<vertical::Group>>>,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    init_base_groups: Option<Vec<MaybeUninit<vertical::BaseGroup>>>,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    groups: Vec<MaybeUninit<vertical::Group>>,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    spare: Vec<MaybeUninit<vertical::Group>>,
    ones: Vec<Range<usize>>,
}

impl QuaternaryLayerState {
    fn new(
        data: LevelData,
        width: usize,
        ones: Vec<Range<usize>>,
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq"
        ))]
        mut groups: Vec<MaybeUninit<vertical::Group>>,
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq"
        ))]
        mut spare: Vec<MaybeUninit<vertical::Group>>,
    ) -> Self {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq"
        ))]
        {
            groups.clear();
            spare.clear();
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq"
        ))]
        let (mut init_groups, mut init_base_groups) = (None, None);
        let (values, base_values) = match data {
            LevelData::Ext(mut v) => {
                v.resize(4 * v.len().max(1).div_ceil(4), F128::ONE);
                debug_assert_eq!(v.len() % 4, 0);
                debug_assert!(v.len() <= 4 * width);
                (v, None)
            }
            LevelData::Base(mut v) => {
                v.resize(4 * v.len().max(1).div_ceil(4), F64::ONE);
                debug_assert_eq!(v.len() % 4, 0);
                debug_assert!(v.len() <= 4 * width);
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx512f",
                    target_feature = "avx512bw",
                    target_feature = "vpclmulqdq"
                ))]
                if width >= VERTICAL_ROWS {
                    (Vec::new(), Some(v))
                } else {
                    (v.into_iter().map(F128::from).collect(), None)
                }
                #[cfg(not(all(
                    target_arch = "x86_64",
                    target_feature = "avx512f",
                    target_feature = "avx512bw",
                    target_feature = "vpclmulqdq"
                )))]
                (base_to_ext(&v), None)
            }
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "vpclmulqdq"
            ))]
            LevelData::ExtGroups(g, n) => {
                if width >= VERTICAL_ROWS {
                    init_groups = Some(g);
                    (Vec::new(), None)
                } else {
                    let mut v = vertical::unpack_ext_groups(&g, &ones, n);
                    v.resize(4 * v.len().max(1).div_ceil(4), F128::ONE);
                    (v, None)
                }
            }
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "vpclmulqdq"
            ))]
            LevelData::BaseGroups(g, n) => {
                if width >= VERTICAL_ROWS {
                    init_base_groups = Some(g);
                    (Vec::new(), None)
                } else {
                    let mut v = vertical::unpack_base_groups(&g, &ones, n);
                    v.resize(4 * v.len().max(1).div_ceil(4), F128::ONE);
                    (v, None)
                }
            }
        };
        Self {
            values,
            base_values,
            logical_rows: width,
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "vpclmulqdq"
            ))]
            init_groups,
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "vpclmulqdq"
            ))]
            init_base_groups,
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "vpclmulqdq"
            ))]
            groups,
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "vpclmulqdq"
            ))]
            spare,
            ones,
        }
    }

    fn ensure_ext_values(&mut self) {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq"
        ))]
        {
            self.leave_groups();
            if let Some(g) = self.init_groups.take() {
                let n = (64 * g.len()).min(4 * self.logical_rows);
                self.values = vertical::unpack_ext_groups(&g, &self.ones, n);
            }
            if let Some(g) = self.init_base_groups.take() {
                let n = (64 * g.len()).min(4 * self.logical_rows);
                self.values = vertical::unpack_base_groups(&g, &self.ones, n);
            }
        }
        if let Some(base) = self.base_values.take() {
            self.values = base.into_iter().map(F128::from).collect();
        }
    }

    fn fold(&mut self, challenge: F128) {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq"
        ))]
        self.leave_groups();
        self.ensure_ext_values();
        self.fold_scalar(challenge);
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    fn split(&mut self) -> (vertical::Input<'_>, &mut Vec<MaybeUninit<vertical::Group>>) {
        let data = if !self.groups.is_empty() {
            vertical::Data::Groups(&self.groups)
        } else if let Some(ref g) = self.init_groups {
            vertical::Data::InitGroups(g)
        } else if let Some(ref g) = self.init_base_groups {
            vertical::Data::InitBaseGroups(g)
        } else if let Some(ref base) = self.base_values {
            vertical::Data::BaseRows(base)
        } else {
            vertical::Data::Rows(&self.values)
        };
        (vertical::Input { data, ones: &self.ones }, &mut self.spare)
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    fn input_view(&self) -> vertical::Input<'_> {
        let data = if !self.groups.is_empty() {
            vertical::Data::Groups(&self.groups)
        } else if let Some(ref g) = self.init_groups {
            vertical::Data::InitGroups(g)
        } else if let Some(ref g) = self.init_base_groups {
            vertical::Data::InitBaseGroups(g)
        } else if let Some(ref base) = self.base_values {
            vertical::Data::BaseRows(base)
        } else {
            vertical::Data::Rows(&self.values)
        };
        vertical::Input { data, ones: &self.ones }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    fn leave_groups(&mut self) {
        if !self.groups.is_empty() {
            self.values = vertical::to_rows(&self.groups, &self.ones);
            self.groups.clear();
            self.spare.clear();
        }
    }

    fn round_message_scalar(&mut self, eq: &SplitEq) -> ([F128; 4], F128) {
        self.ensure_ext_values();
        let stored_rows = self.values.len() / 4;
        let full_pairs = stored_rows / 2;
        let summand = |pair: usize, weight: F128| -> [F128Unreduced; 5] {
            let (lo, hi) = (8 * pair, 8 * pair + 4);
            let lines = [0, 1, 2, 3].map(|child| {
                let at_zero = self.values[lo + child];
                [at_zero, at_zero + self.values[hi + child]]
            });
            quartic_summand(lines, weight)
        };
        let identity = coarsen(&self.ones, 1);
        let rows = window_rows(full_pairs);
        let window = |index: usize| {
            let base = index * rows;
            let mut acc = [F128::ZERO; 5];
            for (run, ones) in runs(base..(base + rows).min(full_pairs), &identity) {
                if ones {
                    acc[4] += eq.sum_range(run);
                } else {
                    acc = add5(acc, eq.sum5(run, summand));
                }
            }
            acc
        };
        let mut message = sum_tasks5(full_pairs.div_ceil(rows), full_pairs >= PAR_THRESHOLD, window);
        let mut active_pairs = full_pairs;
        if !stored_rows.is_multiple_of(2) {
            let tail = eq.sum5(full_pairs..full_pairs + 1, |pair, weight| {
                let lo = 8 * pair;
                let lines = [0, 1, 2, 3].map(|child| {
                    let at_zero = self.values[lo + child];
                    [at_zero, at_zero + F128::ONE]
                });
                quartic_summand(lines, weight)
            });
            message = add5(message, tail);
            active_pairs += 1;
        }
        let logical_pairs = self.logical_rows / 2;
        if active_pairs < logical_pairs {
            message[4] += eq.sum_range(active_pairs..logical_pairs);
        }
        ([message[0], message[1], message[2], message[3]], message[4])
    }

    fn fold_scalar(&mut self, challenge: F128) {
        let stored_rows = self.values.len() / 4;
        let full_rows = stored_rows / 2;
        let rows = stored_rows.div_ceil(2);
        let mut next = primitives::uninit_vec::<F128>(4 * rows);
        let values = &self.values;
        let identity = coarsen(&self.ones, 1);
        let fold_row = |row: usize, one: bool| -> [F128; 4] {
            if one {
                return [F128::ONE; 4];
            }
            let v = &values[8 * row..8 * row + 8];
            let folds = mul4(std::array::from_fn(|child| v[child] + v[4 + child]), [challenge; 4]);
            std::array::from_fn(|child| v[child] + folds[child])
        };
        let folded = |base: usize, n: usize| {
            runs(base..base + n, &identity).flat_map(|(run, one)| run.map(move |row| fold_row(row, one)))
        };
        let window = |base: usize, destination: &mut [MaybeUninit<F128>]| {
            let rows = folded(base, destination.len() / 4);
            for (slot, row) in destination.chunks_mut(4).zip(rows) {
                slot.write_copy_of_slice(&row);
            }
        };
        if full_rows >= PAR_THRESHOLD {
            let rows = window_rows(full_rows);
            parallel::chunks_mut(&mut next[..4 * full_rows], 4 * rows, |index, destination| {
                window(index * rows, destination);
            });
        } else {
            window(0, &mut next[..4 * full_rows]);
        }
        if !stored_rows.is_multiple_of(2) {
            let lo = 8 * full_rows;
            let folds = mul4(
                [0, 1, 2, 3].map(|child| self.values[lo + child] + F128::ONE),
                [challenge; 4],
            );
            for child in 0..4 {
                next[4 * full_rows + child].write(self.values[lo + child] + folds[child]);
            }
        }
        self.values = unsafe { primitives::assume_init_vec(next) };
        self.logical_rows /= 2;
        self.ones = identity;
    }

    fn fold_and_message_scalar(&mut self, challenge: F128, eq: &SplitEq) -> ([F128; 4], F128) {
        self.ensure_ext_values();
        let stored_rows = self.values.len() / 4;
        let rows = stored_rows.div_ceil(2);
        let mut next = primitives::uninit_vec::<F128>(4 * rows);
        let values = &self.values;
        let identity = coarsen(&self.ones, 1);
        let identity_pairs = coarsen(&identity, 1);
        let dst = parallel::SendPtr(next.as_mut_ptr());
        const PAIRS: usize = 16;
        let pairs = rows.div_ceil(2);
        let task = |index: usize| {
            let first = index * PAIRS;
            let end = (first + PAIRS).min(pairs);
            let mut stage = [F128::ZERO; 8 * PAIRS];
            let end_row = (2 * end).min(rows);
            for (run, one) in runs(2 * first..end_row, &identity) {
                let staged = &mut stage[4 * (run.start - 2 * first)..4 * (run.end - 2 * first)];
                if one {
                    staged.fill(F128::ONE);
                    continue;
                }
                for (row, out) in run.zip(staged.as_chunks_mut::<4>().0) {
                    let lo = 8 * row;
                    let left = &values[lo..lo + 4];
                    let right = values.get(lo + 4..lo + 8).unwrap_or(&[F128::ONE; 4]);
                    let product = mul4(std::array::from_fn(|i| left[i] + right[i]), [challenge; 4]);
                    *out = std::array::from_fn(|i| left[i] + product[i]);
                }
            }
            let summand = |pair: usize, weight: F128| -> [F128Unreduced; 5] {
                let lo = 8 * (pair - first);
                let left = &stage[lo..lo + 4];
                let right = if 2 * pair + 1 < rows {
                    &stage[lo + 4..lo + 8]
                } else {
                    &[F128::ONE; 4]
                };
                let lines = std::array::from_fn(|i| [left[i], left[i] + right[i]]);
                quartic_summand(lines, weight)
            };
            let mut message = [F128::ZERO; 5];
            for (run, ones) in runs(first..end, &identity_pairs) {
                if ones {
                    message[4] += eq.sum_range(run);
                } else {
                    message = add5(message, eq.sum5(run, summand));
                }
            }
            let len = 4 * (end_row - 2 * first);
            unsafe { dst.slice(8 * first, len).write_copy_of_slice(&stage[..len]) };
            message
        };
        let mut message = sum_tasks5(pairs.div_ceil(PAIRS), rows >= PAR_THRESHOLD, task);
        let logical_pairs = self.logical_rows / 4;
        if pairs < logical_pairs {
            message[4] += eq.sum_range(pairs..logical_pairs);
        }
        self.values = unsafe { primitives::assume_init_vec(next) };
        self.logical_rows /= 2;
        self.ones = identity;
        ([message[0], message[1], message[2], message[3]], message[4])
    }

    fn children(&self) -> [F128; 4] {
        debug_assert_eq!(self.values.len(), 4);
        debug_assert_eq!(self.logical_rows, 1);
        self.values[..4].try_into().unwrap()
    }
}

fn round_messages_all(
    trees: &mut [QuaternaryLayerState; N_BUS_TREES],
    eq: &SplitEq,
    r_active: F128,
    claims: &[F128; N_BUS_TREES],
) -> ([[F128; 4]; N_BUS_TREES], [F128; N_BUS_TREES]) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    if trees[0].logical_rows >= VERTICAL_ROWS && !r_active.is_zero() {
        let inputs = trees.each_ref().map(QuaternaryLayerState::input_view);
        return vertical::message_all_4pt(inputs, eq, trees[0].logical_rows, r_active, claims);
    }
    let _ = (r_active, claims);
    let mut msgs = [[F128::ZERO; 4]; N_BUS_TREES];
    let mut q0s = [F128::ZERO; N_BUS_TREES];
    for t in 0..N_BUS_TREES {
        (msgs[t], q0s[t]) = trees[t].round_message_scalar(eq);
    }
    (msgs, q0s)
}

fn fold_and_message(
    trees: &mut [QuaternaryLayerState; N_BUS_TREES],
    challenge: F128,
    eq: &SplitEq,
    r_next: F128,
    next_claims: &[F128; N_BUS_TREES],
) -> ([[F128; 4]; N_BUS_TREES], [F128; N_BUS_TREES]) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    {
        if trees[0].logical_rows >= VERTICAL_ROWS && !r_next.is_zero() {
            let logical_rows = trees[0].logical_rows;
            let [a, b, c] = trees.each_mut().map(QuaternaryLayerState::split);
            let res = vertical::fold_4pt([a.0, b.0, c.0], challenge, eq, logical_rows, r_next, next_claims, [a.1, b.1, c.1]);
            for tree in trees.iter_mut() {
                std::mem::swap(&mut tree.groups, &mut tree.spare);
                tree.values = Vec::new();
                tree.base_values = None;
                // Recycle already-faulted THP `init_groups` (`240 MiB` × 2 on `layer=2`, `60 MiB` × 2 on `layer=4`)
                // directly into `tree.spare` instead of dropping it and re-faulting `150 MiB` on Round 1!
                if let Some(ig) = tree.init_groups.take()
                    && ig.capacity() > tree.spare.capacity()
                {
                    tree.spare = ig;
                }
                tree.init_base_groups = None;
                tree.logical_rows /= 2;
                tree.ones = coarsen(&tree.ones, 1);
            }
            return res;
        }
        for tree in trees.iter_mut() {
            tree.leave_groups();
        }
    }
    let _ = (r_next, next_claims);
    let mut msgs = [[F128::ZERO; 4]; N_BUS_TREES];
    let mut q0s = [F128::ZERO; N_BUS_TREES];
    for t in 0..N_BUS_TREES {
        (msgs[t], q0s[t]) = trees[t].fold_and_message_scalar(challenge, eq);
    }
    (msgs, q0s)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
mod vertical {
    use core::arch::x86_64::*;
    use std::mem::MaybeUninit;
    use std::ops::{Add, Mul};
    use std::ops::Range;
    use std::sync::OnceLock;

    use super::{N_BUS_TREES, STREAM_CUTOFF_BYTES, SplitEq, add4, coarsen};
    use primitives::field::{F64, F128};
    use primitives::simd::{from_words, transpose8};
    use primitives::stream::Stream;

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
    fn xor(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_xor_si512(a, b) }
    }

    #[inline(always)]
    fn vector(v: [i64; 8]) -> __m512i {
        unsafe { _mm512_loadu_si512(v.as_ptr().cast()) }
    }

    #[inline(always)]
    fn select(a: __m512i, idx: [i64; 8], b: __m512i) -> __m512i {
        unsafe { _mm512_permutex2var_epi64(a, vector(idx), b) }
    }

    const EVEN: [i64; 8] = [0, 2, 4, 6, 8, 10, 12, 14];
    const ODD: [i64; 8] = [1, 3, 5, 7, 9, 11, 13, 15];
    const LO: [i64; 8] = [0, 8, 1, 9, 2, 10, 3, 11];
    const HI: [i64; 8] = [4, 12, 5, 13, 6, 14, 7, 15];

    #[inline(always)]
    fn reduce_lanes512(lo: __m512i, hi: __m512i) -> __m512i {
        unsafe {
            let g_spill = _mm512_shuffle_epi8(G_SPILL, _mm512_srli_epi64::<60>(hi));
            let z = _mm512_xor_si512(hi, _mm512_slli_epi64::<1>(hi));
            _mm512_xor_si512(
                _mm512_ternarylogic_epi64::<0x96>(lo, z, g_spill),
                _mm512_slli_epi64::<3>(z),
            )
        }
    }

    #[inline(always)]
    fn reduce_halves512(even: __m512i, odd: __m512i) -> __m512i {
        unsafe { reduce_lanes512(_mm512_unpacklo_epi64(even, odd), _mm512_unpackhi_epi64(even, odd)) }
    }

    /// `x * p` in each 128-bit unreduced lane (for `y^2 = y + x` Karatsuba fold).
    #[inline(always)]
    fn times_x_wide(p: __m512i) -> __m512i {
        unsafe {
            _mm512_or_si512(
                _mm512_slli_epi64::<1>(p),
                _mm512_bslli_epi128::<8>(_mm512_srli_epi64::<63>(p)),
            )
        }
    }

    /// Multiply 8 reduced `F64` qwords by `x = F64(2)` in 3 AVX-512 instructions (0 CLMULs!).
    #[inline(always)]
    fn times_x_f64(v: __m512i) -> __m512i {
        unsafe {
            let m63 = _mm512_movepi64_mask(v);
            let s1 = _mm512_slli_epi64::<1>(v);
            _mm512_mask_xor_epi64(s1, m63, s1, _mm512_set1_epi64(0x1B))
        }
    }

    /// Multiply 8 reduced `F64` qwords by `x^2 = F64(4)` in 5 AVX-512 instructions (0 CLMULs!).
    #[inline(always)]
    fn times_x2_f64(v: __m512i) -> __m512i {
        unsafe {
            let s1 = _mm512_slli_epi64::<1>(v);
            let m63 = _mm512_movepi64_mask(v);
            let m62 = _mm512_movepi64_mask(s1);
            let s2 = _mm512_slli_epi64::<2>(v);
            let r1 = _mm512_mask_xor_epi64(s2, m63, s2, _mm512_set1_epi64(0x36));
            _mm512_mask_xor_epi64(r1, m62, r1, _mm512_set1_epi64(0x1B))
        }
    }

    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct V64(pub __m512i);

    // SAFETY: transparent wrapper around `__m512i`, plain data with no padding.
    unsafe impl primitives::Plain for V64 {}

    impl V64 {
        #[inline(always)]
        fn to_array(self) -> [F64; 8] {
            let mut out = [F64::ZERO; 8];
            unsafe { _mm512_storeu_si512(out.as_mut_ptr().cast(), self.0) };
            out
        }

        #[inline(always)]
        fn splat(k: F64) -> Self {
            unsafe { Self(_mm512_set1_epi64(k.0 as i64)) }
        }

        #[inline(always)]
        fn load_runs(src: &[F64; 64]) -> [Self; 8] {
            let q = src.as_ptr().cast::<u64>();
            let t = transpose8(std::array::from_fn(|p| unsafe { _mm512_loadu_si512(q.add(8 * p).cast()) }));
            t.map(Self)
        }

        #[inline(always)]
        fn times_x(self) -> Self {
            Self(times_x_f64(self.0))
        }

        #[inline(always)]
        fn times_x2(self) -> Self {
            Self(times_x2_f64(self.0))
        }

        #[inline(always)]
        fn to_v128(self) -> V128 {
            unsafe { V128([self.0, _mm512_setzero_si512()]) }
        }

        #[inline(always)]
        fn even_odd(a: Self, b: Self) -> (Self, Self) {
            (Self(select(a.0, EVEN, b.0)), Self(select(a.0, ODD, b.0)))
        }

        #[inline(always)]
        fn store_interleaved(a: Self, b: Self, dst: &mut [MaybeUninit<F64>; 16]) {
            let q = dst.as_mut_ptr().cast::<u64>();
            unsafe {
                _mm512_storeu_si512(q.cast(), select(a.0, LO, b.0));
                _mm512_storeu_si512(q.add(8).cast(), select(a.0, HI, b.0));
            }
        }
    }

    impl Add for V64 {
        type Output = Self;
        #[inline(always)]
        fn add(self, rhs: Self) -> Self {
            Self(xor(self.0, rhs.0))
        }
    }

    impl Mul for V64 {
        type Output = Self;
        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            unsafe {
                Self(reduce_halves512(
                    _mm512_clmulepi64_epi128::<0x00>(self.0, rhs.0),
                    _mm512_clmulepi64_epi128::<0x11>(self.0, rhs.0),
                ))
            }
        }
    }

    #[derive(Clone, Copy)]
    #[repr(C, align(64))]
    pub struct V128(pub [__m512i; 2]);

    // SAFETY: two `__m512i`, plain data with no padding.
    unsafe impl primitives::Plain for V128 {}

    #[inline(always)]
    fn xor_lanes_u64(v: __m512i) -> u64 {
        unsafe {
            let x256 = _mm256_xor_si256(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v));
            let x128 = _mm_xor_si128(_mm256_castsi256_si128(x256), _mm256_extracti128_si256::<1>(x256));
            let hi64 = _mm_unpackhi_epi64(x128, x128);
            _mm_cvtsi128_si64(_mm_xor_si128(x128, hi64)) as u64
        }
    }

    #[inline(always)]
    fn sum_lanes_u128(v: __m512i) -> u128 {
        unsafe {
            let lo = _mm512_castsi512_si256(v);
            let hi = _mm512_extracti64x4_epi64::<1>(v);
            let x = _mm256_xor_si256(lo, hi);
            let a = _mm256_castsi256_si128(x);
            let b = _mm256_extracti128_si256::<1>(x);
            std::mem::transmute::<__m128i, u128>(_mm_xor_si128(a, b))
        }
    }

    /// 3-ZMM unreduced Karatsuba accumulator `[p0, p1, pm]`: defers ALL `times_x_wide`, `d0` folding,
    /// and `gf2_64::reduce` until `Message::flush()` (once per 512 groups instead of 5× per group!).
    #[derive(Clone, Copy)]
    pub(super) struct VSum(pub [__m512i; 3]);

    impl VSum {
        const ZERO: Self = Self(unsafe { std::mem::zeroed() });

        #[inline(always)]
        fn mul_acc(&mut self, a: V128, b: V128) {
            let [a0, a1] = a.0;
            let [b0, b1] = b.0;
            let a01 = xor(a0, a1);
            let b01 = xor(b0, b1);
            unsafe {
                self.0[0] = _mm512_ternarylogic_epi64::<0x96>(
                    self.0[0],
                    _mm512_clmulepi64_epi128::<0x00>(a0, b0),
                    _mm512_clmulepi64_epi128::<0x11>(a0, b0),
                );
                self.0[1] = _mm512_ternarylogic_epi64::<0x96>(
                    self.0[1],
                    _mm512_clmulepi64_epi128::<0x00>(a1, b1),
                    _mm512_clmulepi64_epi128::<0x11>(a1, b1),
                );
                self.0[2] = _mm512_ternarylogic_epi64::<0x96>(
                    self.0[2],
                    _mm512_clmulepi64_epi128::<0x00>(a01, b01),
                    _mm512_clmulepi64_epi128::<0x11>(a01, b01),
                );
            }
        }

        #[inline]
        fn reduce(self) -> F128 {
            let s0 = sum_lanes_u128(self.0[0]);
            let s1 = sum_lanes_u128(self.0[1]);
            let sm = sum_lanes_u128(self.0[2]);
            let d0 = s0 ^ s1;
            let d1 = sm ^ d0 ^ (s1 << 1);
            F128::new(
                primitives::field::gf2_64::reduce(d0),
                primitives::field::gf2_64::reduce(d1),
            )
        }
    }

    /// 2-ZMM unreduced base-field product accumulator `[c0, c1]` for `add_message_base`.
    #[derive(Clone, Copy)]
    pub(super) struct VSumBase(pub [__m512i; 2]);

    impl VSumBase {
        const ZERO: Self = Self(unsafe { std::mem::zeroed() });

        #[inline(always)]
        fn mul_acc(&mut self, a: V128, k: V64) {
            unsafe {
                self.0[0] = _mm512_ternarylogic_epi64::<0x96>(
                    self.0[0],
                    _mm512_clmulepi64_epi128::<0x00>(a.0[0], k.0),
                    _mm512_clmulepi64_epi128::<0x11>(a.0[0], k.0),
                );
                self.0[1] = _mm512_ternarylogic_epi64::<0x96>(
                    self.0[1],
                    _mm512_clmulepi64_epi128::<0x00>(a.0[1], k.0),
                    _mm512_clmulepi64_epi128::<0x11>(a.0[1], k.0),
                );
            }
        }

        #[inline]
        fn reduce(self) -> F128 {
            F128::new(
                primitives::field::gf2_64::reduce(sum_lanes_u128(self.0[0])),
                primitives::field::gf2_64::reduce(sum_lanes_u128(self.0[1])),
            )
        }
    }

    impl V128 {
        #[inline(always)]
        pub(super) fn zero() -> Self {
            unsafe { Self([_mm512_setzero_si512(), _mm512_setzero_si512()]) }
        }

        #[inline(always)]
        pub(super) fn xor_sum(self) -> F128 {
            F128::new(xor_lanes_u64(self.0[0]), xor_lanes_u64(self.0[1]))
        }

        #[inline(always)]
        pub(super) fn splat(e: F128) -> Self {
            unsafe { Self([_mm512_set1_epi64(e.c0 as i64), _mm512_set1_epi64(e.c1 as i64)]) }
        }

        #[inline(always)]
        pub(super) fn load(src: &[F128; 8]) -> Self {
            let q = src.as_ptr().cast::<u64>();
            unsafe {
                let v0 = _mm512_loadu_si512(q.cast());
                let v1 = _mm512_loadu_si512(q.add(8).cast());
                Self([select(v0, EVEN, v1), select(v0, ODD, v1)])
            }
        }

        #[inline(always)]
        fn store_raw(self, q: *mut u64) {
            let [c0, c1] = self.0;
            unsafe {
                _mm512_storeu_si512(q.cast(), select(c0, LO, c1));
                _mm512_storeu_si512(q.add(8).cast(), select(c0, HI, c1));
            }
        }

        #[inline(always)]
        fn write(self, dst: &mut [MaybeUninit<F128>; 8]) {
            self.store_raw(dst.as_mut_ptr().cast());
        }

        fn to_array(self) -> [F128; 8] {
            let mut out = [F128::ZERO; 8];
            self.store_raw(out.as_mut_ptr().cast());
            out
        }

        #[inline(always)]
        fn load_runs(src: &[F128; 64]) -> [Self; 8] {
            let q = src.as_ptr().cast::<u64>();
            let blocks: [[__m512i; 8]; 2] = std::array::from_fn(|b| {
                transpose8(std::array::from_fn(|p| unsafe { _mm512_loadu_si512(q.add(16 * p + 8 * b).cast()) }))
            });
            std::array::from_fn(|j| Self([blocks[(2 * j) / 8][(2 * j) % 8], blocks[(2 * j + 1) / 8][(2 * j + 1) % 8]]))
        }

        #[inline(always)]
        fn even_odd(a: Self, b: Self) -> (Self, Self) {
            (
                Self([select(a.0[0], EVEN, b.0[0]), select(a.0[1], EVEN, b.0[1])]),
                Self([select(a.0[0], ODD, b.0[0]), select(a.0[1], ODD, b.0[1])]),
            )
        }

        #[inline(always)]
        fn store_interleaved(a: Self, b: Self, dst: &mut [MaybeUninit<F128>; 16]) {
            let (halves, _) = dst.as_chunks_mut::<8>();
            Self([select(a.0[0], LO, b.0[0]), select(a.0[1], LO, b.0[1])]).write(&mut halves[0]);
            Self([select(a.0[0], HI, b.0[0]), select(a.0[1], HI, b.0[1])]).write(&mut halves[1]);
        }

        #[inline(always)]
        fn times_x(self) -> Self {
            Self([times_x_f64(self.0[0]), times_x_f64(self.0[1])])
        }

        #[inline(always)]
        fn times_x2(self) -> Self {
            Self([times_x2_f64(self.0[0]), times_x2_f64(self.0[1])])
        }

        #[inline(always)]
        fn mul_base(self, k: V64) -> Self {
            unsafe {
                Self([
                    reduce_halves512(
                        _mm512_clmulepi64_epi128::<0x00>(self.0[0], k.0),
                        _mm512_clmulepi64_epi128::<0x11>(self.0[0], k.0),
                    ),
                    reduce_halves512(
                        _mm512_clmulepi64_epi128::<0x00>(self.0[1], k.0),
                        _mm512_clmulepi64_epi128::<0x11>(self.0[1], k.0),
                    ),
                ])
            }
        }

        #[inline(always)]
        fn mul_with_sum(self, b: Self, b01: __m512i) -> Self {
            let [a0, a1] = self.0;
            let [b0, b1] = b.0;
            let a01 = xor(a0, a1);
            unsafe {
                let p00_e = _mm512_clmulepi64_epi128::<0x00>(a0, b0);
                let p11_e = _mm512_clmulepi64_epi128::<0x00>(a1, b1);
                let p22_e = _mm512_clmulepi64_epi128::<0x00>(a01, b01);
                let d0_e = xor(p00_e, p11_e);
                let d1_e = _mm512_ternarylogic_epi64::<0x96>(p22_e, d0_e, times_x_wide(p11_e));

                let p00_o = _mm512_clmulepi64_epi128::<0x11>(a0, b0);
                let p11_o = _mm512_clmulepi64_epi128::<0x11>(a1, b1);
                let p22_o = _mm512_clmulepi64_epi128::<0x11>(a01, b01);
                let d0_o = xor(p00_o, p11_o);
                let d1_o = _mm512_ternarylogic_epi64::<0x96>(p22_o, d0_o, times_x_wide(p11_o));
                Self([reduce_halves512(d0_e, d0_o), reduce_halves512(d1_e, d1_o)])
            }
        }

        /// Unreduced 3-term linear combination `a*wa + b*wb + c*wc` with a SINGLE `reduce_halves512`
        /// pair (`-67%` reductions & `-67%` `times_x_wide` vs 3 separate reduced multiplications!).
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        fn mul_sum3(
            a: Self,
            wa: Self,
            wa01: __m512i,
            b: Self,
            wb: Self,
            wb01: __m512i,
            c: Self,
            wc: Self,
            wc01: __m512i,
        ) -> Self {
            let [a0, a1] = a.0;
            let [b0, b1] = b.0;
            let [c0, c1] = c.0;
            let a01 = xor(a0, a1);
            let b01 = xor(b0, b1);
            let c01 = xor(c0, c1);
            unsafe {
                let p0_e = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x00>(a0, wa.0[0]),
                    _mm512_clmulepi64_epi128::<0x00>(b0, wb.0[0]),
                    _mm512_clmulepi64_epi128::<0x00>(c0, wc.0[0]),
                );
                let p1_e = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x00>(a1, wa.0[1]),
                    _mm512_clmulepi64_epi128::<0x00>(b1, wb.0[1]),
                    _mm512_clmulepi64_epi128::<0x00>(c1, wc.0[1]),
                );
                let pm_e = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x00>(a01, wa01),
                    _mm512_clmulepi64_epi128::<0x00>(b01, wb01),
                    _mm512_clmulepi64_epi128::<0x00>(c01, wc01),
                );
                let d0_e = xor(p0_e, p1_e);
                let d1_e = _mm512_ternarylogic_epi64::<0x96>(pm_e, d0_e, times_x_wide(p1_e));

                let p0_o = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x11>(a0, wa.0[0]),
                    _mm512_clmulepi64_epi128::<0x11>(b0, wb.0[0]),
                    _mm512_clmulepi64_epi128::<0x11>(c0, wc.0[0]),
                );
                let p1_o = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x11>(a1, wa.0[1]),
                    _mm512_clmulepi64_epi128::<0x11>(b1, wb.0[1]),
                    _mm512_clmulepi64_epi128::<0x11>(c1, wc.0[1]),
                );
                let pm_o = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x11>(a01, wa01),
                    _mm512_clmulepi64_epi128::<0x11>(b01, wb01),
                    _mm512_clmulepi64_epi128::<0x11>(c01, wc01),
                );
                let d0_o = xor(p0_o, p1_o);
                let d1_o = _mm512_ternarylogic_epi64::<0x96>(pm_o, d0_o, times_x_wide(p1_o));
                Self([reduce_halves512(d0_e, d0_o), reduce_halves512(d1_e, d1_o)])
            }
        }

        /// Unreduced 3-term base-field linear combination `wa*a + wb*b + wc*c` with a SINGLE
        /// `reduce_halves512` pair (`12` CLMULs + `1` reduction vs `38` CLMULs + `3` reductions!).
        #[inline(always)]
        fn mul_base_sum3(a: V64, wa: Self, b: V64, wb: Self, c: V64, wc: Self) -> Self {
            unsafe {
                let c0_e = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x00>(wa.0[0], a.0),
                    _mm512_clmulepi64_epi128::<0x00>(wb.0[0], b.0),
                    _mm512_clmulepi64_epi128::<0x00>(wc.0[0], c.0),
                );
                let c0_o = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x11>(wa.0[0], a.0),
                    _mm512_clmulepi64_epi128::<0x11>(wb.0[0], b.0),
                    _mm512_clmulepi64_epi128::<0x11>(wc.0[0], c.0),
                );
                let c1_e = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x00>(wa.0[1], a.0),
                    _mm512_clmulepi64_epi128::<0x00>(wb.0[1], b.0),
                    _mm512_clmulepi64_epi128::<0x00>(wc.0[1], c.0),
                );
                let c1_o = _mm512_ternarylogic_epi64::<0x96>(
                    _mm512_clmulepi64_epi128::<0x11>(wa.0[1], a.0),
                    _mm512_clmulepi64_epi128::<0x11>(wb.0[1], b.0),
                    _mm512_clmulepi64_epi128::<0x11>(wc.0[1], c.0),
                );
                Self([reduce_halves512(c0_e, c0_o), reduce_halves512(c1_e, c1_o)])
            }
        }

        #[inline(always)]
        fn products(self, b: Self) -> ([__m512i; 2], [__m512i; 2]) {
            let [a0, a1] = self.0;
            let [b0, b1] = b.0;
            let (a01, b01) = (xor(a0, a1), xor(b0, b1));
            unsafe {
                let p00_e = _mm512_clmulepi64_epi128::<0x00>(a0, b0);
                let p11_e = _mm512_clmulepi64_epi128::<0x00>(a1, b1);
                let p22_e = _mm512_clmulepi64_epi128::<0x00>(a01, b01);
                let d0_e = xor(p00_e, p11_e);
                let even = [d0_e, _mm512_ternarylogic_epi64::<0x96>(p22_e, d0_e, times_x_wide(p11_e))];

                let p00_o = _mm512_clmulepi64_epi128::<0x11>(a0, b0);
                let p11_o = _mm512_clmulepi64_epi128::<0x11>(a1, b1);
                let p22_o = _mm512_clmulepi64_epi128::<0x11>(a01, b01);
                let d0_o = xor(p00_o, p11_o);
                let odd = [d0_o, _mm512_ternarylogic_epi64::<0x96>(p22_o, d0_o, times_x_wide(p11_o))];
                (even, odd)
            }
        }
    }

    impl Add for V128 {
        type Output = Self;
        #[inline(always)]
        fn add(self, rhs: Self) -> Self {
            Self([xor(self.0[0], rhs.0[0]), xor(self.0[1], rhs.0[1])])
        }
    }

    impl Mul for V128 {
        type Output = Self;
        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            let (even, odd) = self.products(rhs);
            Self([reduce_halves512(even[0], odd[0]), reduce_halves512(even[1], odd[1])])
        }
    }

    #[inline(always)]
    fn covered(ones: &[Range<usize>], rows: Range<usize>) -> bool {
        if ones.is_empty() {
            return false;
        }
        let i = ones.partition_point(|r| r.start <= rows.start);
        i > 0 && ones[i - 1].end >= rows.end
    }

    pub type Group = [V128; 8];
    pub type BaseGroup = [V64; 8];

    const TASK: usize = 32;

    #[inline(always)]
    fn load(values: &[F128], g: usize) -> Group {
        match values.get(64 * g..64 * g + 64) {
            Some(run) => V128::load_runs(run.try_into().unwrap()),
            None => {
                let mut padded = [F128::ONE; 64];
                let tail = &values[(64 * g).min(values.len())..];
                padded[..tail.len()].copy_from_slice(tail);
                V128::load_runs(&padded)
            }
        }
    }

    #[inline(always)]
    fn load_base(values: &[F64], g: usize) -> BaseGroup {
        match values.get(64 * g..64 * g + 64) {
            Some(run) => V64::load_runs(run.try_into().unwrap()),
            None => {
                let mut padded = [F64::ONE; 64];
                let tail = &values[(64 * g).min(values.len())..];
                padded[..tail.len()].copy_from_slice(tail);
                V64::load_runs(&padded)
            }
        }
    }

    /// 4-Point Claim-Assisted Toom-3 at `{0, ∞, x, x+1}` for extension-field `Group`:
    /// recovers `Q(1)` from `(1 + r) * Q(0) + r * Q(1) = claim`, eliminating 1 full `VSum::mul_acc`
    /// (`-6` `VPCLMULQDQ`, `-3` `vpternlogq`, `-3` ZMM accumulators per group!).
    #[inline(always)]
    fn add_message_4pt(g: Group, eq: V128, acc: &mut [VSum; 4]) {
        let eq01 = xor(eq.0[0], eq.0[1]);
        let a0 = g[0].mul_with_sum(eq, eq01);
        let d0 = (g[0] + g[4]).mul_with_sum(eq, eq01);
        let l0 = a0 * g[1];
        let l1_pt = (a0 + d0) * g[5];
        let l2 = d0 * (g[1] + g[5]);
        let l_mid = l0 + l1_pt + l2;

        let r0 = g[2] * g[3];
        let r1_pt = g[6] * g[7];
        let r2 = (g[2] + g[6]) * (g[3] + g[7]);
        let r_mid = r0 + r1_pt + r2;

        let lx = l0 + l_mid.times_x() + l2.times_x2();
        let rx = r0 + r_mid.times_x() + r2.times_x2();
        let lx1 = lx + l0 + l1_pt;
        let rx1 = rx + r0 + r1_pt;

        acc[0].mul_acc(l0, r0);
        acc[1].mul_acc(l2, r2);
        acc[2].mul_acc(lx, rx);
        acc[3].mul_acc(lx1, rx1);
    }

    /// 4-Point Claim-Assisted Toom-3 for PURE BASE-FIELD `F64` count-tree (`42` vs `84` `VPCLMULQDQ`!).
    #[inline(always)]
    fn add_message_base_4pt(g: BaseGroup, eq: V128, acc: &mut [VSumBase; 4]) {
        let a0 = eq.mul_base(g[0]);
        let d0 = eq.mul_base(g[0] + g[4]);
        let l0 = a0.mul_base(g[1]);
        let l1_pt = (a0 + d0).mul_base(g[5]);
        let l2 = d0.mul_base(g[1] + g[5]);
        let l_mid = l0 + l1_pt + l2;

        let r0 = g[2] * g[3];
        let r1_pt = g[6] * g[7];
        let r2 = (g[2] + g[6]) * (g[3] + g[7]);
        let r_mid = r0 + r1_pt + r2;

        let lx = l0 + l_mid.times_x() + l2.times_x2();
        let rx = r0 + r_mid.times_x() + r2.times_x2();
        let lx1 = lx + l0 + l1_pt;
        let rx1 = rx + r0 + r1_pt;

        acc[0].mul_acc(l0, r0);
        acc[1].mul_acc(l2, r2);
        acc[2].mul_acc(lx, rx);
        acc[3].mul_acc(lx1, rx1);
    }

    #[inline(always)]
    fn inv_x2_plus_x() -> F64 {
        static INV: OnceLock<F64> = OnceLock::new();
        *INV.get_or_init(|| F64(6).inv())
    }

    /// Reconstruct `([diff, c2, c3, c4], Q_0)` from the 4 live sums `[q0_live, c4, qx_live, qx1_live]`,
    /// skipped `eq` mass `s_ones`, active coordinate `r`, and tree `claim`!
    #[inline(always)]
    fn finish_4pt(
        [q0_live, c4, qx_live, qx1_live]: [F128; 4],
        s_ones: F128,
        r: F128,
        claim: F128,
    ) -> ([F128; 4], F128) {
        let inv = inv_x2_plus_x();
        let q0 = q0_live + s_ones;
        let q1 = (claim + (F128::ONE + r) * q0) * r.inv();
        let diff = q0 + q1;
        let c3 = (qx_live + qx1_live + diff).mul_base(inv);
        let c2 = (qx_live + q0_live + diff.mul_base(F64(2)) + c3.mul_base(F64(10)) + c4.mul_base(F64(18)))
            .mul_base(inv);
        ([diff, c2, c3, c4], q0)
    }

    fn skipped_eq_sum(eq: &SplitEq, ones: &[Range<usize>], len: usize, logical_groups: usize) -> F128 {
        let mut sum = F128::ZERO;
        let mut prev_end = 0usize;
        for r in ones {
            let g0 = r.start.div_ceil(16).max(prev_end).min(len);
            let g1 = (r.end / 16).min(len);
            if g0 < g1 {
                sum += eq.sum_groups(g0..g1);
                prev_end = g1;
            }
        }
        if len < logical_groups {
            sum += eq.sum_groups(len..logical_groups);
        }
        sum
    }

    struct Message4<'a> {
        eq: &'a SplitEq,
        block: usize,
        sums: [VSum; 4],
        total: [F128; 4],
    }

    impl<'a> Message4<'a> {
        fn new(eq: &'a SplitEq, first: usize) -> Self {
            Self {
                eq,
                block: first >> (eq.lo_bits - 3),
                sums: [VSum::ZERO; 4],
                total: [F128::ZERO; 4],
            }
        }

        #[inline(always)]
        fn eq_at(&mut self, g: usize) -> V128 {
            let shift = self.eq.lo_bits - 3;
            if g >> shift != self.block {
                self.flush();
                self.block = g >> shift;
            }
            self.eq.lo8[g & ((1 << shift) - 1)]
        }

        #[inline(always)]
        fn add(&mut self, g: usize, group: &Group) {
            let eq = self.eq_at(g);
            add_message_4pt(*group, eq, &mut self.sums);
        }

        fn flush(&mut self) {
            let pts = std::mem::replace(&mut self.sums, [VSum::ZERO; 4]).map(VSum::reduce);
            self.total = add4(self.total, primitives::field::mul4([self.eq.hi[self.block]; 4], pts));
        }

        fn finish(mut self) -> [F128; 4] {
            self.flush();
            self.total
        }
    }

    struct MessageBase4<'a> {
        eq: &'a SplitEq,
        block: usize,
        sums: [VSumBase; 4],
        total: [F128; 4],
    }

    impl<'a> MessageBase4<'a> {
        fn new(eq: &'a SplitEq, first: usize) -> Self {
            Self {
                eq,
                block: first >> (eq.lo_bits - 3),
                sums: [VSumBase::ZERO; 4],
                total: [F128::ZERO; 4],
            }
        }

        #[inline(always)]
        fn eq_at(&mut self, g: usize) -> V128 {
            let shift = self.eq.lo_bits - 3;
            if g >> shift != self.block {
                self.flush();
                self.block = g >> shift;
            }
            self.eq.lo8[g & ((1 << shift) - 1)]
        }

        #[inline(always)]
        fn add_base(&mut self, g: usize, group: &BaseGroup) {
            let eq = self.eq_at(g);
            add_message_base_4pt(*group, eq, &mut self.sums);
        }

        fn flush(&mut self) {
            let pts = std::mem::replace(&mut self.sums, [VSumBase::ZERO; 4]).map(VSumBase::reduce);
            self.total = add4(self.total, primitives::field::mul4([self.eq.hi[self.block]; 4], pts));
        }

        fn finish(mut self) -> [F128; 4] {
            self.flush();
            self.total
        }
    }

    #[inline(always)]
    fn fold_pairs(a: &Group, b: &Group, r: V128, r01: __m512i) -> Group {
        let fold = |g: &Group, c: usize| g[c] + (g[c] + g[4 + c]).mul_with_sum(r, r01);
        let mut out = [V128::splat(F128::ZERO); 8];
        for c in 0..4 {
            (out[c], out[4 + c]) = V128::even_odd(fold(a, c), fold(b, c));
        }
        out
    }

    #[inline(always)]
    fn fold_pairs_base(a: &BaseGroup, b: &BaseGroup, r: V128) -> Group {
        let fold = |g: &BaseGroup, c: usize| g[c].to_v128() + r.mul_base(g[c] + g[4 + c]);
        let mut out = [V128::splat(F128::ZERO); 8];
        for c in 0..4 {
            (out[c], out[4 + c]) = V128::even_odd(fold(a, c), fold(b, c));
        }
        out
    }

    pub(super) enum Data<'a> {
        Rows(&'a [F128]),
        BaseRows(&'a [F64]),
        InitGroups(&'a [MaybeUninit<Group>]),
        InitBaseGroups(&'a [MaybeUninit<BaseGroup>]),
        Groups(&'a [MaybeUninit<Group>]),
    }

    pub(super) struct Input<'a> {
        pub(super) data: Data<'a>,
        pub(super) ones: &'a [Range<usize>],
    }

    impl Input<'_> {
        fn len(&self) -> usize {
            match self.data {
                Data::Rows(values) => values.len().div_ceil(64),
                Data::BaseRows(values) => values.len().div_ceil(64),
                Data::InitGroups(groups) => groups.len(),
                Data::InitBaseGroups(groups) => groups.len(),
                Data::Groups(groups) => groups.len(),
            }
        }
    }

    /// O(1) amortized monotonic cursor check for `rows = (16*g..16*g+16)` against sorted `ones`.
    #[inline(always)]
    fn advance_covered(ones: &[Range<usize>], cursor: &mut usize, start: usize, end: usize) -> bool {
        while *cursor < ones.len() && ones[*cursor].end <= start {
            *cursor += 1;
        }
        *cursor < ones.len() && ones[*cursor].start <= start && ones[*cursor].end >= end
    }

    /// Single-dispatch batched Round-0 4-Point Claim-Assisted Toom-3 message across ALL 3 bus trees!
    pub(super) fn message_all_4pt(
        inputs: [Input; N_BUS_TREES],
        eq: &SplitEq,
        logical_rows: usize,
        r_active: F128,
        claims: &[F128; N_BUS_TREES],
    ) -> ([[F128; 4]; N_BUS_TREES], [F128; N_BUS_TREES]) {
        let lens = inputs.each_ref().map(Input::len);
        let total_groups: usize = lens.iter().sum();
        let task_sz = if total_groups >= 8192 { 128 } else { TASK };
        let tasks: Vec<(usize, usize)> = (0..N_BUS_TREES)
            .flat_map(|t| (0..lens[t]).step_by(task_sz).map(move |g| (t, g)))
            .collect();
        let task = |i: usize| {
            let (t, first) = tasks[i];
            let end = (first + task_sz).min(lens[t]);
            let ones = inputs[t].ones;
            let mut cursor = ones.partition_point(|r| r.end <= 16 * first);
            let mut raw = [[F128::ZERO; 4]; N_BUS_TREES];
            raw[t] = match inputs[t].data {
                Data::InitGroups(groups) => {
                    let mut message = Message4::new(eq, first);
                    for g in first..end {
                        if !advance_covered(ones, &mut cursor, 16 * g, 16 * g + 16) {
                            if g + 2 < end {
                                unsafe {
                                    let pf = groups.as_ptr().add(g + 2).cast::<i8>();
                                    _mm_prefetch(pf, _MM_HINT_T0);
                                    _mm_prefetch(pf.add(512), _MM_HINT_T0);
                                }
                            }
                            message.add(g, unsafe { groups.get_unchecked(g).assume_init_ref() });
                        }
                    }
                    message.finish()
                }
                Data::InitBaseGroups(groups) => {
                    let mut message = MessageBase4::new(eq, first);
                    for g in first..end {
                        if !advance_covered(ones, &mut cursor, 16 * g, 16 * g + 16) {
                            if g + 2 < end {
                                unsafe {
                                    _mm_prefetch(groups.as_ptr().add(g + 2).cast::<i8>(), _MM_HINT_T0);
                                }
                            }
                            message.add_base(g, unsafe { groups.get_unchecked(g).assume_init_ref() });
                        }
                    }
                    message.finish()
                }
                Data::BaseRows(values) => {
                    let mut message = MessageBase4::new(eq, first);
                    for g in first..end {
                        if !advance_covered(ones, &mut cursor, 16 * g, 16 * g + 16) {
                            message.add_base(g, &load_base(values, g));
                        }
                    }
                    message.finish()
                }
                Data::Rows(values) => {
                    let mut message = Message4::new(eq, first);
                    for g in first..end {
                        if !advance_covered(ones, &mut cursor, 16 * g, 16 * g + 16) {
                            message.add(g, &load(values, g));
                        }
                    }
                    message.finish()
                }
                Data::Groups(_) => unreachable!("message_all is only called on round 0"),
            };
            raw
        };
        let add = |a: [[F128; 4]; N_BUS_TREES], b: [[F128; 4]; N_BUS_TREES]| std::array::from_fn(|t| add4(a[t], b[t]));
        let raw = if total_groups > 4 * TASK {
            parallel::map_reduce(tasks.len(), || [[F128::ZERO; 4]; N_BUS_TREES], task, add)
        } else {
            (0..tasks.len()).map(task).fold([[F128::ZERO; 4]; N_BUS_TREES], add)
        };
        let logical_groups = logical_rows / 16;
        let mut msgs = [[F128::ZERO; 4]; N_BUS_TREES];
        let mut q0s = [F128::ZERO; N_BUS_TREES];
        for t in 0..N_BUS_TREES {
            let s_ones = skipped_eq_sum(eq, inputs[t].ones, lens[t], logical_groups);
            (msgs[t], q0s[t]) = finish_4pt(raw[t], s_ones, r_active, claims[t]);
        }
        (msgs, q0s)
    }

    pub(super) fn fold_4pt(
        inputs: [Input; N_BUS_TREES],
        challenge: F128,
        eq: &SplitEq,
        logical_rows: usize,
        r_next: F128,
        next_claims: &[F128; N_BUS_TREES],
        outs: [&mut Vec<MaybeUninit<Group>>; N_BUS_TREES],
    ) -> ([[F128; 4]; N_BUS_TREES], [F128; N_BUS_TREES]) {
        const PARALLEL: usize = 8 * TASK;
        let n_out = inputs.each_ref().map(|input| input.len().div_ceil(2));
        let total_out: usize = n_out.iter().sum();
        let total_out_bytes = total_out * std::mem::size_of::<Group>();
        let use_stream = total_out_bytes > STREAM_CUTOFF_BYTES;
        let task_sz = if total_out >= 8192 { 128 } else { TASK };
        let mut outs = outs;
        let dst: [parallel::SendPtr<MaybeUninit<Group>>; N_BUS_TREES] = std::array::from_fn(|t| {
            let out = &mut *outs[t];
            if out.capacity() < n_out[t] {
                drop(std::mem::take(out)); // free the old buffer before allocating the larger one
                *out = leanvm_cpu_turbo::huge::uninit_huge_vec(n_out[t]);
            } else {
                unsafe { out.set_len(n_out[t]) };
            }
            parallel::SendPtr(out.as_mut_ptr())
        });
        let tasks: Vec<(usize, usize)> = (0..N_BUS_TREES)
            .flat_map(|t| (0..n_out[t]).step_by(task_sz).map(move |g| (t, g)))
            .collect();
        let r = V128::splat(challenge);
        let r01 = xor(r.0[0], r.0[1]);
        let ones = inputs.each_ref().map(|input| coarsen(input.ones, 1));
        let task = |i: usize| {
            let (t, first) = tasks[i];
            let end = (first + task_sz).min(n_out[t]);
            let stream = use_stream.then(Stream::new);
            let mut message = Message4::new(eq, first);
            let ones_out = &ones[t];
            let ones_in = inputs[t].ones;
            let mut cur_out = ones_out.partition_point(|r| r.end <= 16 * first);
            let mut cur_in = ones_in.partition_point(|r| r.end <= 32 * first);
            let ones_group = [V128::splat(F128::ONE); 8];
            let ones_base = [V64::splat(F64::ONE); 8];
            match inputs[t].data {
                Data::InitGroups(groups) => {
                    let glen = groups.len();
                    for g in first..end {
                        if advance_covered(ones_out, &mut cur_out, 16 * g, 16 * g + 16) {
                            continue;
                        }
                        if 2 * g + 3 < glen {
                            unsafe {
                                let pf = groups.as_ptr().add(2 * g + 2).cast::<i8>();
                                _mm_prefetch(pf, _MM_HINT_T0);
                                _mm_prefetch(pf.add(1024), _MM_HINT_T0);
                            }
                        }
                        let a: &Group = if 2 * g >= glen
                            || advance_covered(ones_in, &mut cur_in, 32 * g, 32 * g + 16)
                        {
                            &ones_group
                        } else {
                            unsafe { groups.get_unchecked(2 * g).assume_init_ref() }
                        };
                        let b: &Group = if 2 * g + 1 >= glen
                            || advance_covered(ones_in, &mut cur_in, 32 * g + 16, 32 * g + 32)
                        {
                            &ones_group
                        } else {
                            unsafe { groups.get_unchecked(2 * g + 1).assume_init_ref() }
                        };
                        let pairs = fold_pairs(a, b, r, r01);
                        unsafe {
                            if let Some(ref st) = stream {
                                st.copy_lines(dst[t].0.add(g).cast::<Group>(), &pairs);
                            } else {
                                dst[t].0.add(g).write(MaybeUninit::new(pairs));
                            }
                        }
                        message.add(g, &pairs);
                    }
                }
                Data::InitBaseGroups(groups) => {
                    let glen = groups.len();
                    for g in first..end {
                        if advance_covered(ones_out, &mut cur_out, 16 * g, 16 * g + 16) {
                            continue;
                        }
                        let a: &BaseGroup = if 2 * g >= glen
                            || advance_covered(ones_in, &mut cur_in, 32 * g, 32 * g + 16)
                        {
                            &ones_base
                        } else {
                            unsafe { groups.get_unchecked(2 * g).assume_init_ref() }
                        };
                        let b: &BaseGroup = if 2 * g + 1 >= glen
                            || advance_covered(ones_in, &mut cur_in, 32 * g + 16, 32 * g + 32)
                        {
                            &ones_base
                        } else {
                            unsafe { groups.get_unchecked(2 * g + 1).assume_init_ref() }
                        };
                        let pairs = fold_pairs_base(a, b, r);
                        unsafe {
                            if let Some(ref st) = stream {
                                st.copy_lines(dst[t].0.add(g).cast::<Group>(), &pairs);
                            } else {
                                dst[t].0.add(g).write(MaybeUninit::new(pairs));
                            }
                        }
                        message.add(g, &pairs);
                    }
                }
                Data::BaseRows(values) => {
                    for g in first..end {
                        if advance_covered(ones_out, &mut cur_out, 16 * g, 16 * g + 16) {
                            continue;
                        }
                        let a = if advance_covered(ones_in, &mut cur_in, 32 * g, 32 * g + 16) {
                            ones_base
                        } else {
                            load_base(values, 2 * g)
                        };
                        let b = if advance_covered(ones_in, &mut cur_in, 32 * g + 16, 32 * g + 32) {
                            ones_base
                        } else {
                            load_base(values, 2 * g + 1)
                        };
                        let pairs = fold_pairs_base(&a, &b, r);
                        unsafe {
                            if let Some(ref st) = stream {
                                st.copy_lines(dst[t].0.add(g).cast::<Group>(), &pairs);
                            } else {
                                dst[t].0.add(g).write(MaybeUninit::new(pairs));
                            }
                        }
                        message.add(g, &pairs);
                    }
                }
                Data::Rows(values) => {
                    for g in first..end {
                        if advance_covered(ones_out, &mut cur_out, 16 * g, 16 * g + 16) {
                            continue;
                        }
                        let a = if advance_covered(ones_in, &mut cur_in, 32 * g, 32 * g + 16) {
                            ones_group
                        } else {
                            load(values, 2 * g)
                        };
                        let b = if advance_covered(ones_in, &mut cur_in, 32 * g + 16, 32 * g + 32) {
                            ones_group
                        } else {
                            load(values, 2 * g + 1)
                        };
                        let pairs = fold_pairs(&a, &b, r, r01);
                        unsafe {
                            if let Some(ref st) = stream {
                                st.copy_lines(dst[t].0.add(g).cast::<Group>(), &pairs);
                            } else {
                                dst[t].0.add(g).write(MaybeUninit::new(pairs));
                            }
                        }
                        message.add(g, &pairs);
                    }
                }
                Data::Groups(groups) => {
                    let glen = groups.len();
                    for g in first..end {
                        if advance_covered(ones_out, &mut cur_out, 16 * g, 16 * g + 16) {
                            continue;
                        }
                        let a: &Group = if 2 * g >= glen
                            || advance_covered(ones_in, &mut cur_in, 32 * g, 32 * g + 16)
                        {
                            &ones_group
                        } else {
                            unsafe { groups.get_unchecked(2 * g).assume_init_ref() }
                        };
                        let b: &Group = if 2 * g + 1 >= glen
                            || advance_covered(ones_in, &mut cur_in, 32 * g + 16, 32 * g + 32)
                        {
                            &ones_group
                        } else {
                            unsafe { groups.get_unchecked(2 * g + 1).assume_init_ref() }
                        };
                        let pairs = fold_pairs(a, b, r, r01);
                        unsafe {
                            if let Some(ref st) = stream {
                                st.copy_lines(dst[t].0.add(g).cast::<Group>(), &pairs);
                            } else {
                                dst[t].0.add(g).write(MaybeUninit::new(pairs));
                            }
                        }
                        message.add(g, &pairs);
                    }
                }
            }
            let mut raw = [[F128::ZERO; 4]; N_BUS_TREES];
            raw[t] = message.finish();
            raw
        };
        let add = |a: [[F128; 4]; N_BUS_TREES], b: [[F128; 4]; N_BUS_TREES]| std::array::from_fn(|t| add4(a[t], b[t]));
        let raw = if total_out > PARALLEL {
            parallel::map_reduce(tasks.len(), || [[F128::ZERO; 4]; N_BUS_TREES], task, add)
        } else {
            (0..tasks.len()).map(task).fold([[F128::ZERO; 4]; N_BUS_TREES], add)
        };
        let logical_groups_out = logical_rows / 32;
        let mut msgs = [[F128::ZERO; 4]; N_BUS_TREES];
        let mut q0s = [F128::ZERO; N_BUS_TREES];
        for t in 0..N_BUS_TREES {
            let s_ones = skipped_eq_sum(eq, &ones[t], n_out[t], logical_groups_out);
            (msgs[t], q0s[t]) = finish_4pt(raw[t], s_ones, r_next, next_claims[t]);
        }
        (msgs, q0s)
    }

    pub(super) const TWO_ROUND_ROWS: usize = 4096;

    #[derive(Clone, Copy)]
    pub(super) struct Grid(pub [[F128; 5]; 5]);

    #[inline(always)]
    fn interp_quartic_5([at0, at1, at_x, at_x1, lead]: [F128; 5]) -> [F128; 5] {
        let inv = inv_x2_plus_x();
        let diff = at0 + at1;
        let c3 = (at_x + at_x1 + diff).mul_base(inv);
        let c2 = (at_x + at0 + diff.mul_base(F64(2)) + c3.mul_base(F64(10)) + lead.mul_base(F64(18))).mul_base(inv);
        let c1 = diff + c2 + c3 + lead;
        [at0, c1, c2, c3, lead]
    }

    impl Grid {
        fn interpolate(values: [[F128; 5]; 5], s_ones: F128) -> Self {
            let in_y2 = values.map(interp_quartic_5);
            let mut coeffs: [[F128; 5]; 5] =
                std::array::from_fn(|m| interp_quartic_5(std::array::from_fn(|i| in_y2[i][m])));
            coeffs[0][0] += s_ones;
            Self(coeffs)
        }

        /// First round message (Y1, weighted by `eq(p1, Y2)`): returns `([diff, c2, c3, c4], Q(0))`.
        #[inline]
        pub(super) fn first_round(&self, p1: F128) -> ([F128; 4], F128) {
            let c: [F128; 5] = std::array::from_fn(|k| {
                self.0[0][k] + p1 * (self.0[1][k] + self.0[2][k] + self.0[3][k] + self.0[4][k])
            });
            ([c[1] + c[2] + c[3] + c[4], c[2], c[3], c[4]], c[0])
        }

        /// Second round message (Y2, once Y1 is bound to `ch0`): returns `([diff, c2, c3, c4], Q(0))`.
        #[inline]
        pub(super) fn second_round(&self, ch0: F128) -> ([F128; 4], F128) {
            let c: [F128; 5] = std::array::from_fn(|m| {
                self.0[m].iter().rev().fold(F128::ZERO, |acc, &v| acc * ch0 + v)
            });
            ([c[1] + c[2] + c[3] + c[4], c[2], c[3], c[4]], c[0])
        }
    }

    #[inline(always)]
    fn at_points5_v128([a0, a1, a2]: [V128; 3]) -> [V128; 5] {
        let a12 = a1 + a2;
        let ax = a0 + a1.times_x() + a2.times_x2();
        [a0, a0 + a12, ax, ax + a12, a2]
    }

    #[inline(always)]
    fn at_points5_v64([a0, a1, a2]: [V64; 3]) -> [V64; 5] {
        let a12 = a1 + a2;
        let ax = a0 + a1.times_x() + a2.times_x2();
        [a0, a0 + a12, ax, ax + a12, a2]
    }

    #[inline(always)]
    fn mul_lin_v128([l0, l1]: [V128; 2], [r0, r1]: [V128; 2]) -> [V128; 3] {
        let p0 = l0 * r0;
        let p2 = l1 * r1;
        [p0, (l0 + l1) * (r0 + r1) + p0 + p2, p2]
    }

    #[inline(always)]
    fn mul_lin_v128_v64([l0, l1]: [V128; 2], [r0, r1]: [V64; 2]) -> [V128; 3] {
        let p0 = l0.mul_base(r0);
        let p2 = l1.mul_base(r1);
        [p0, (l0 + l1).mul_base(r0 + r1) + p0 + p2, p2]
    }

    #[inline(always)]
    fn mul_lin_v64([l0, l1]: [V64; 2], [r0, r1]: [V64; 2]) -> [V64; 3] {
        let p0 = l0 * r0;
        let p2 = l1 * r1;
        [p0, (l0 + l1) * (r0 + r1) + p0 + p2, p2]
    }

    #[inline(always)]
    fn bilinear_rows_v128(c0: [V128; 4], c1: [V128; 4]) -> [[V128; 3]; 5] {
        let p0 = mul_lin_v128([c0[0], c0[1]], [c1[0], c1[1]]);
        let p2 = mul_lin_v128([c0[2], c0[3]], [c1[2], c1[3]]);
        let ps = mul_lin_v128([c0[0] + c0[2], c0[1] + c0[3]], [c1[0] + c1[2], c1[1] + c1[3]]);
        let p1 = [ps[0] + p0[0] + p2[0], ps[1] + p0[1] + p2[1], ps[2] + p0[2] + p2[2]];
        let e0 = at_points5_v128(p0);
        let e1 = at_points5_v128(p1);
        let e2 = at_points5_v128(p2);
        std::array::from_fn(|i| [e0[i], e1[i], e2[i]])
    }

    #[inline(always)]
    fn bilinear_rows_v128_v64(c0: [V128; 4], c1: [V64; 4]) -> [[V128; 3]; 5] {
        let p0 = mul_lin_v128_v64([c0[0], c0[1]], [c1[0], c1[1]]);
        let p2 = mul_lin_v128_v64([c0[2], c0[3]], [c1[2], c1[3]]);
        let ps = mul_lin_v128_v64([c0[0] + c0[2], c0[1] + c0[3]], [c1[0] + c1[2], c1[1] + c1[3]]);
        let p1 = [ps[0] + p0[0] + p2[0], ps[1] + p0[1] + p2[1], ps[2] + p0[2] + p2[2]];
        let e0 = at_points5_v128(p0);
        let e1 = at_points5_v128(p1);
        let e2 = at_points5_v128(p2);
        std::array::from_fn(|i| [e0[i], e1[i], e2[i]])
    }

    #[inline(always)]
    fn bilinear_rows_v64(c0: [V64; 4], c1: [V64; 4]) -> [[V64; 3]; 5] {
        let p0 = mul_lin_v64([c0[0], c0[1]], [c1[0], c1[1]]);
        let p2 = mul_lin_v64([c0[2], c0[3]], [c1[2], c1[3]]);
        let ps = mul_lin_v64([c0[0] + c0[2], c0[1] + c0[3]], [c1[0] + c1[2], c1[1] + c1[3]]);
        let p1 = [ps[0] + p0[0] + p2[0], ps[1] + p0[1] + p2[1], ps[2] + p0[2] + p2[2]];
        let e0 = at_points5_v64(p0);
        let e1 = at_points5_v64(p1);
        let e2 = at_points5_v64(p2);
        std::array::from_fn(|i| [e0[i], e1[i], e2[i]])
    }

    #[inline(always)]
    fn unpack_child_v128(ga: &Group, gb: &Group, c: usize) -> [V128; 4] {
        let (v0, v2) = V128::even_odd(ga[c], gb[c]);
        let (v1, v3) = V128::even_odd(ga[4 + c], gb[4 + c]);
        let b = v0 + v1;
        [v0, b, v0 + v2, b + v2 + v3]
    }

    #[inline(always)]
    fn unpack_child_v64(ga: &BaseGroup, gb: &BaseGroup, c: usize) -> [V64; 4] {
        let (v0, v2) = V64::even_odd(ga[c], gb[c]);
        let (v1, v3) = V64::even_odd(ga[4 + c], gb[4 + c]);
        let b = v0 + v1;
        [v0, b, v0 + v2, b + v2 + v3]
    }

    #[inline(always)]
    fn add_grid_pair(ga: &Group, gb: &Group, eq: V128, sums: &mut [[VSum; 5]; 5]) {
        let eq01 = xor(eq.0[0], eq.0[1]);
        let l_rows = {
            let c0 = unpack_child_v128(ga, gb, 0).map(|v| v.mul_with_sum(eq, eq01));
            let c1 = unpack_child_v128(ga, gb, 1);
            bilinear_rows_v128(c0, c1)
        };
        let r_rows = {
            let c2 = unpack_child_v128(ga, gb, 2);
            let c3 = unpack_child_v128(ga, gb, 3);
            bilinear_rows_v128(c2, c3)
        };
        for i in 0..5 {
            let lg = at_points5_v128(l_rows[i]);
            let rg = at_points5_v128(r_rows[i]);
            for j in 0..5 {
                sums[i][j].mul_acc(lg[j], rg[j]);
            }
        }
    }

    #[inline(always)]
    fn add_grid_pair_base(ga: &BaseGroup, gb: &BaseGroup, eq: V128, sums: &mut [[VSumBase; 5]; 5]) {
        let l_rows = {
            let c0 = unpack_child_v64(ga, gb, 0).map(|v| eq.mul_base(v));
            let c1 = unpack_child_v64(ga, gb, 1);
            bilinear_rows_v128_v64(c0, c1)
        };
        let r_rows = {
            let c2 = unpack_child_v64(ga, gb, 2);
            let c3 = unpack_child_v64(ga, gb, 3);
            bilinear_rows_v64(c2, c3)
        };
        for i in 0..5 {
            let lg = at_points5_v128(l_rows[i]);
            let rg = at_points5_v64(r_rows[i]);
            for j in 0..5 {
                sums[i][j].mul_acc(lg[j], rg[j]);
            }
        }
    }

    #[inline(always)]
    fn add5x5(a: [[F128; 5]; 5], b: [[F128; 5]; 5]) -> [[F128; 5]; 5] {
        std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + b[i][j]))
    }

    struct GridAcc<'a> {
        eq: &'a SplitEq,
        block: usize,
        sums: [[VSum; 5]; 5],
        total: [[F128; 5]; 5],
    }

    impl<'a> GridAcc<'a> {
        fn new(eq: &'a SplitEq, first_pair: usize) -> Self {
            Self {
                eq,
                block: first_pair >> (eq.lo_bits - 3),
                sums: [[VSum::ZERO; 5]; 5],
                total: [[F128::ZERO; 5]; 5],
            }
        }

        #[inline(always)]
        fn eq_at(&mut self, p: usize) -> V128 {
            let shift = self.eq.lo_bits - 3;
            if p >> shift != self.block {
                self.flush();
                self.block = p >> shift;
            }
            self.eq.lo8[p & ((1 << shift) - 1)]
        }

        #[inline(always)]
        fn add(&mut self, p: usize, ga: &Group, gb: &Group) {
            let eq = self.eq_at(p);
            add_grid_pair(ga, gb, eq, &mut self.sums);
        }

        fn flush(&mut self) {
            let hi = self.eq.hi[self.block];
            let sums = std::mem::replace(&mut self.sums, [[VSum::ZERO; 5]; 5]);
            for i in 0..5 {
                let r = [
                    sums[i][0].reduce(),
                    sums[i][1].reduce(),
                    sums[i][2].reduce(),
                    sums[i][3].reduce(),
                ];
                let m = primitives::field::mul4([hi; 4], r);
                for j in 0..4 {
                    self.total[i][j] += m[j];
                }
                self.total[i][4] += hi * sums[i][4].reduce();
            }
        }

        fn finish(mut self) -> [[F128; 5]; 5] {
            self.flush();
            self.total
        }
    }

    struct GridBaseAcc<'a> {
        eq: &'a SplitEq,
        block: usize,
        sums: [[VSumBase; 5]; 5],
        total: [[F128; 5]; 5],
    }

    impl<'a> GridBaseAcc<'a> {
        fn new(eq: &'a SplitEq, first_pair: usize) -> Self {
            Self {
                eq,
                block: first_pair >> (eq.lo_bits - 3),
                sums: [[VSumBase::ZERO; 5]; 5],
                total: [[F128::ZERO; 5]; 5],
            }
        }

        #[inline(always)]
        fn eq_at(&mut self, p: usize) -> V128 {
            let shift = self.eq.lo_bits - 3;
            if p >> shift != self.block {
                self.flush();
                self.block = p >> shift;
            }
            self.eq.lo8[p & ((1 << shift) - 1)]
        }

        #[inline(always)]
        fn add_base(&mut self, p: usize, ga: &BaseGroup, gb: &BaseGroup) {
            let eq = self.eq_at(p);
            add_grid_pair_base(ga, gb, eq, &mut self.sums);
        }

        fn flush(&mut self) {
            let hi = self.eq.hi[self.block];
            let sums = std::mem::replace(&mut self.sums, [[VSumBase::ZERO; 5]; 5]);
            for i in 0..5 {
                let r = [
                    sums[i][0].reduce(),
                    sums[i][1].reduce(),
                    sums[i][2].reduce(),
                    sums[i][3].reduce(),
                ];
                let m = primitives::field::mul4([hi; 4], r);
                for j in 0..4 {
                    self.total[i][j] += m[j];
                }
                self.total[i][4] += hi * sums[i][4].reduce();
            }
        }

        fn finish(mut self) -> [[F128; 5]; 5] {
            self.flush();
            self.total
        }
    }

    fn skipped_eq_sum_pairs(eq: &SplitEq, ones: &[Range<usize>], n_pairs: usize, logical_pairs: usize) -> F128 {
        let mut sum = F128::ZERO;
        let mut prev_end = 0usize;
        for r in ones {
            let p0 = r.start.div_ceil(32).max(prev_end).min(n_pairs);
            let p1 = (r.end / 32).min(n_pairs);
            if p0 < p1 {
                sum += eq.sum_groups(p0..p1);
                prev_end = p1;
            }
        }
        if n_pairs < logical_pairs {
            sum += eq.sum_groups(n_pairs..logical_pairs);
        }
        sum
    }

    /// Precomputed bilinear 4→1 fold weights `(r0, r1, r0*r1)` + Karatsuba limb-sums.
    #[derive(Clone, Copy)]
    struct Fold4Weights {
        r0: V128,
        r0_01: __m512i,
        r1: V128,
        r1_01: __m512i,
        r01: V128,
        r01_01: __m512i,
    }

    impl Fold4Weights {
        #[inline(always)]
        fn new(ch0: F128, ch1: F128) -> Self {
            let r0 = V128::splat(ch0);
            let r1 = V128::splat(ch1);
            let r01 = V128::splat(ch0 * ch1);
            Self {
                r0,
                r0_01: xor(r0.0[0], r0.0[1]),
                r1,
                r1_01: xor(r1.0[0], r1.0[1]),
                r01,
                r01_01: xor(r01.0[0], r01.0[1]),
            }
        }
    }

    /// Unreduced bilinear 4→1 fold: `v0 + reduce(r0*(v0+v1) ^ r1*(v0+v2) ^ (r0*r1)*(v0+v1+v2+v3))`
    /// (`-67%` `reduce_halves512` and ZERO serial dependency between `r0` and `r1`!).
    #[inline(always)]
    fn fold_4to1(g0: &Group, g1: &Group, g2: &Group, g3: &Group, w: &Fold4Weights) -> Group {
        let fold_pair = |ga: &Group, gb: &Group, c: usize| -> V128 {
            let (v0, v2) = V128::even_odd(ga[c], gb[c]);
            let (v1, v3) = V128::even_odd(ga[4 + c], gb[4 + c]);
            let d01 = v0 + v1;
            let d02 = v0 + v2;
            let d11 = d01 + v2 + v3;
            v0 + V128::mul_sum3(d01, w.r0, w.r0_01, d02, w.r1, w.r1_01, d11, w.r01, w.r01_01)
        };
        let mut out = [V128::splat(F128::ZERO); 8];
        for c in 0..4 {
            let q01 = fold_pair(g0, g1, c);
            let q23 = fold_pair(g2, g3, c);
            (out[c], out[4 + c]) = V128::even_odd(q01, q23);
        }
        out
    }

    /// Unreduced bilinear 4→1 fold for PURE BASE-FIELD `BaseGroup` (`12` CLMULs + `1` reduction
    /// per half-group vs `38` CLMULs + `3` reductions!).
    #[inline(always)]
    fn fold_4to1_base(g0: &BaseGroup, g1: &BaseGroup, g2: &BaseGroup, g3: &BaseGroup, w: &Fold4Weights) -> Group {
        let fold_pair = |ga: &BaseGroup, gb: &BaseGroup, c: usize| -> V128 {
            let (v0, v2) = V64::even_odd(ga[c], gb[c]);
            let (v1, v3) = V64::even_odd(ga[4 + c], gb[4 + c]);
            let d01 = v0 + v1;
            let d02 = v0 + v2;
            let d11 = d01 + v2 + v3;
            v0.to_v128() + V128::mul_base_sum3(d01, w.r0, d02, w.r1, d11, w.r01)
        };
        let mut out = [V128::splat(F128::ZERO); 8];
        for c in 0..4 {
            let q01 = fold_pair(g0, g1, c);
            let q23 = fold_pair(g2, g3, c);
            (out[c], out[4 + c]) = V128::even_odd(q01, q23);
        }
        out
    }

    pub(super) fn grid_all(inputs: [Input; N_BUS_TREES], eq2: &SplitEq, logical_rows: usize) -> [Grid; N_BUS_TREES] {
        let n_pairs = inputs.each_ref().map(|inp| inp.len().div_ceil(2));
        let total_pairs: usize = n_pairs.iter().sum();
        let task_sz = if total_pairs >= 4096 { 64 } else { 16 };
        let tasks: Vec<(usize, usize)> = (0..N_BUS_TREES)
            .flat_map(|t| (0..n_pairs[t]).step_by(task_sz).map(move |p| (t, p)))
            .collect();
        let task = |i: usize| {
            let (t, first) = tasks[i];
            let end = (first + task_sz).min(n_pairs[t]);
            let ones = inputs[t].ones;
            let mut cur_pair = ones.partition_point(|r| r.end <= 32 * first);
            let mut cur_grp = ones.partition_point(|r| r.end <= 32 * first);
            let ones_group = [V128::splat(F128::ONE); 8];
            let ones_base = [V64::splat(F64::ONE); 8];
            let mut raw = [[[F128::ZERO; 5]; 5]; N_BUS_TREES];
            raw[t] = match inputs[t].data {
                Data::InitGroups(groups) | Data::Groups(groups) => {
                    let glen = groups.len();
                    let mut acc = GridAcc::new(eq2, first);
                    for p in first..end {
                        if advance_covered(ones, &mut cur_pair, 32 * p, 32 * p + 32) {
                            continue;
                        }
                        if 2 * p + 3 < glen {
                            unsafe {
                                let pf = groups.as_ptr().add(2 * p + 2).cast::<i8>();
                                _mm_prefetch(pf, _MM_HINT_T0);
                                _mm_prefetch(pf.add(1024), _MM_HINT_T0);
                            }
                        }
                        let ga: &Group = if 2 * p >= glen
                            || advance_covered(ones, &mut cur_grp, 32 * p, 32 * p + 16)
                        {
                            &ones_group
                        } else {
                            unsafe { groups.get_unchecked(2 * p).assume_init_ref() }
                        };
                        let gb: &Group = if 2 * p + 1 >= glen
                            || advance_covered(ones, &mut cur_grp, 32 * p + 16, 32 * p + 32)
                        {
                            &ones_group
                        } else {
                            unsafe { groups.get_unchecked(2 * p + 1).assume_init_ref() }
                        };
                        acc.add(p, ga, gb);
                    }
                    acc.finish()
                }
                Data::InitBaseGroups(groups) => {
                    let glen = groups.len();
                    let mut acc = GridBaseAcc::new(eq2, first);
                    for p in first..end {
                        if advance_covered(ones, &mut cur_pair, 32 * p, 32 * p + 32) {
                            continue;
                        }
                        if 2 * p + 3 < glen {
                            unsafe {
                                _mm_prefetch(groups.as_ptr().add(2 * p + 2).cast::<i8>(), _MM_HINT_T0);
                            }
                        }
                        let ga: &BaseGroup = if 2 * p >= glen
                            || advance_covered(ones, &mut cur_grp, 32 * p, 32 * p + 16)
                        {
                            &ones_base
                        } else {
                            unsafe { groups.get_unchecked(2 * p).assume_init_ref() }
                        };
                        let gb: &BaseGroup = if 2 * p + 1 >= glen
                            || advance_covered(ones, &mut cur_grp, 32 * p + 16, 32 * p + 32)
                        {
                            &ones_base
                        } else {
                            unsafe { groups.get_unchecked(2 * p + 1).assume_init_ref() }
                        };
                        acc.add_base(p, ga, gb);
                    }
                    acc.finish()
                }
                Data::Rows(values) => {
                    let mut acc = GridAcc::new(eq2, first);
                    for p in first..end {
                        if advance_covered(ones, &mut cur_pair, 32 * p, 32 * p + 32) {
                            continue;
                        }
                        let ga = if advance_covered(ones, &mut cur_grp, 32 * p, 32 * p + 16) {
                            ones_group
                        } else {
                            load(values, 2 * p)
                        };
                        let gb = if advance_covered(ones, &mut cur_grp, 32 * p + 16, 32 * p + 32) {
                            ones_group
                        } else {
                            load(values, 2 * p + 1)
                        };
                        acc.add(p, &ga, &gb);
                    }
                    acc.finish()
                }
                Data::BaseRows(values) => {
                    let mut acc = GridBaseAcc::new(eq2, first);
                    for p in first..end {
                        if advance_covered(ones, &mut cur_pair, 32 * p, 32 * p + 32) {
                            continue;
                        }
                        let ga = if advance_covered(ones, &mut cur_grp, 32 * p, 32 * p + 16) {
                            ones_base
                        } else {
                            load_base(values, 2 * p)
                        };
                        let gb = if advance_covered(ones, &mut cur_grp, 32 * p + 16, 32 * p + 32) {
                            ones_base
                        } else {
                            load_base(values, 2 * p + 1)
                        };
                        acc.add_base(p, &ga, &gb);
                    }
                    acc.finish()
                }
            };
            raw
        };
        let add = |a: [[[F128; 5]; 5]; N_BUS_TREES], b: [[[F128; 5]; 5]; N_BUS_TREES]| {
            std::array::from_fn(|t| add5x5(a[t], b[t]))
        };
        let raw = if total_pairs > 2 * TASK {
            parallel::map_reduce(tasks.len(), || [[[F128::ZERO; 5]; 5]; N_BUS_TREES], task, add)
        } else {
            (0..tasks.len()).map(task).fold([[[F128::ZERO; 5]; 5]; N_BUS_TREES], add)
        };
        let logical_pairs = logical_rows / 32;
        std::array::from_fn(|t| {
            let s_ones = skipped_eq_sum_pairs(eq2, inputs[t].ones, n_pairs[t], logical_pairs);
            Grid::interpolate(raw[t], s_ones)
        })
    }

    #[inline(always)]
    fn fold_one_out_group(
        data: &Data<'_>,
        ones_in: &[Range<usize>],
        cur_in: &mut usize,
        out_g: usize,
        w: &Fold4Weights,
        ones_group: &Group,
        ones_base: &BaseGroup,
    ) -> Group {
        let base_g = 4 * out_g;
        match *data {
            Data::InitGroups(groups) | Data::Groups(groups) => {
                let glen = groups.len();
                let get = |k: usize, cur: &mut usize| -> &Group {
                    let ig = base_g + k;
                    if ig >= glen || advance_covered(ones_in, cur, 16 * ig, 16 * ig + 16) {
                        ones_group
                    } else {
                        unsafe { groups.get_unchecked(ig).assume_init_ref() }
                    }
                };
                if base_g + 7 < glen {
                    unsafe {
                        let pf = groups.as_ptr().add(base_g + 4).cast::<i8>();
                        _mm_prefetch(pf, _MM_HINT_T0);
                        _mm_prefetch(pf.add(1024), _MM_HINT_T0);
                        _mm_prefetch(pf.add(2048), _MM_HINT_T0);
                        _mm_prefetch(pf.add(3072), _MM_HINT_T0);
                    }
                }
                let g0 = get(0, cur_in);
                let g1 = get(1, cur_in);
                let g2 = get(2, cur_in);
                let g3 = get(3, cur_in);
                fold_4to1(g0, g1, g2, g3, w)
            }
            Data::InitBaseGroups(groups) => {
                let glen = groups.len();
                let get = |k: usize, cur: &mut usize| -> &BaseGroup {
                    let ig = base_g + k;
                    if ig >= glen || advance_covered(ones_in, cur, 16 * ig, 16 * ig + 16) {
                        ones_base
                    } else {
                        unsafe { groups.get_unchecked(ig).assume_init_ref() }
                    }
                };
                let g0 = get(0, cur_in);
                let g1 = get(1, cur_in);
                let g2 = get(2, cur_in);
                let g3 = get(3, cur_in);
                fold_4to1_base(g0, g1, g2, g3, w)
            }
            Data::Rows(values) => {
                let mut get = |k: usize| -> Group {
                    let ig = base_g + k;
                    if advance_covered(ones_in, cur_in, 16 * ig, 16 * ig + 16) {
                        *ones_group
                    } else {
                        load(values, ig)
                    }
                };
                let (g0, g1, g2, g3) = (get(0), get(1), get(2), get(3));
                fold_4to1(&g0, &g1, &g2, &g3, w)
            }
            Data::BaseRows(values) => {
                let mut get = |k: usize| -> BaseGroup {
                    let ig = base_g + k;
                    if advance_covered(ones_in, cur_in, 16 * ig, 16 * ig + 16) {
                        *ones_base
                    } else {
                        load_base(values, ig)
                    }
                };
                let (g0, g1, g2, g3) = (get(0), get(1), get(2), get(3));
                fold_4to1_base(&g0, &g1, &g2, &g3, w)
            }
        }
    }

    pub(super) fn fold_4to1_and_grid(
        inputs: [Input; N_BUS_TREES],
        ch0: F128,
        ch1: F128,
        eq2_next: &SplitEq,
        logical_rows_in: usize,
        outs: [&mut Vec<MaybeUninit<Group>>; N_BUS_TREES],
    ) -> [Grid; N_BUS_TREES] {
        let n_out = inputs.each_ref().map(|inp| inp.len().div_ceil(4));
        let n_pairs = n_out.map(|n| n.div_ceil(2));
        let total_out: usize = n_out.iter().sum();
        let use_stream = total_out * std::mem::size_of::<Group>() > STREAM_CUTOFF_BYTES;
        let total_pairs: usize = n_pairs.iter().sum();
        let task_sz = if total_pairs >= 4096 { 64 } else { 16 };
        let mut outs = outs;
        let dst: [parallel::SendPtr<MaybeUninit<Group>>; N_BUS_TREES] = std::array::from_fn(|t| {
            let out = &mut *outs[t];
            if out.capacity() < n_out[t] {
                drop(std::mem::take(out)); // free the old buffer before allocating the larger one
                *out = leanvm_cpu_turbo::huge::uninit_huge_vec(n_out[t]);
            } else {
                unsafe { out.set_len(n_out[t]) };
            }
            parallel::SendPtr(out.as_mut_ptr())
        });
        let tasks: Vec<(usize, usize)> = (0..N_BUS_TREES)
            .flat_map(|t| (0..n_pairs[t]).step_by(task_sz).map(move |p| (t, p)))
            .collect();
        let w = Fold4Weights::new(ch0, ch1);
        let ones_out_all = inputs.each_ref().map(|inp| coarsen(inp.ones, 2));
        let task = |i: usize| {
            let (t, first) = tasks[i];
            let end = (first + task_sz).min(n_pairs[t]);
            let stream = use_stream.then(Stream::new);
            let mut acc = GridAcc::new(eq2_next, first);
            let ones_out = &ones_out_all[t];
            let ones_in = inputs[t].ones;
            let mut cur_pair = ones_out.partition_point(|r| r.end <= 32 * first);
            let mut cur_grp = ones_out.partition_point(|r| r.end <= 32 * first);
            let mut cur_in = ones_in.partition_point(|r| r.end <= 128 * first);
            let ones_group = [V128::splat(F128::ONE); 8];
            let ones_base = [V64::splat(F64::ONE); 8];
            for p in first..end {
                if advance_covered(ones_out, &mut cur_pair, 32 * p, 32 * p + 32) {
                    continue;
                }
                let ga_idx = 2 * p;
                let ga = if advance_covered(ones_out, &mut cur_grp, 16 * ga_idx, 16 * ga_idx + 16) {
                    ones_group
                } else {
                    let g = fold_one_out_group(
                        &inputs[t].data,
                        ones_in,
                        &mut cur_in,
                        ga_idx,
                        &w,
                        &ones_group,
                        &ones_base,
                    );
                    unsafe {
                        if let Some(ref st) = stream {
                            st.copy_lines(dst[t].0.add(ga_idx).cast::<Group>(), &g);
                        } else {
                            dst[t].0.add(ga_idx).write(MaybeUninit::new(g));
                        }
                    }
                    g
                };
                let gb_idx = 2 * p + 1;
                let gb = if gb_idx >= n_out[t]
                    || advance_covered(ones_out, &mut cur_grp, 16 * gb_idx, 16 * gb_idx + 16)
                {
                    ones_group
                } else {
                    let g = fold_one_out_group(
                        &inputs[t].data,
                        ones_in,
                        &mut cur_in,
                        gb_idx,
                        &w,
                        &ones_group,
                        &ones_base,
                    );
                    unsafe {
                        if let Some(ref st) = stream {
                            st.copy_lines(dst[t].0.add(gb_idx).cast::<Group>(), &g);
                        } else {
                            dst[t].0.add(gb_idx).write(MaybeUninit::new(g));
                        }
                    }
                    g
                };
                acc.add(p, &ga, &gb);
            }
            let mut raw = [[[F128::ZERO; 5]; 5]; N_BUS_TREES];
            raw[t] = acc.finish();
            raw
        };
        let add = |a: [[[F128; 5]; 5]; N_BUS_TREES], b: [[[F128; 5]; 5]; N_BUS_TREES]| {
            std::array::from_fn(|t| add5x5(a[t], b[t]))
        };
        let raw = if total_pairs > 2 * TASK {
            parallel::map_reduce(tasks.len(), || [[[F128::ZERO; 5]; 5]; N_BUS_TREES], task, add)
        } else {
            (0..tasks.len()).map(task).fold([[[F128::ZERO; 5]; 5]; N_BUS_TREES], add)
        };
        let logical_pairs_out = (logical_rows_in / 4) / 32;
        std::array::from_fn(|t| {
            let s_ones = skipped_eq_sum_pairs(eq2_next, &ones_out_all[t], n_pairs[t], logical_pairs_out);
            Grid::interpolate(raw[t], s_ones)
        })
    }

    pub(super) fn fold_4to1_and_msg4pt(
        inputs: [Input; N_BUS_TREES],
        ch0: F128,
        ch1: F128,
        eq_next: &SplitEq,
        logical_rows_in: usize,
        r_next: F128,
        next_claims: &[F128; N_BUS_TREES],
        outs: [&mut Vec<MaybeUninit<Group>>; N_BUS_TREES],
    ) -> ([[F128; 4]; N_BUS_TREES], [F128; N_BUS_TREES]) {
        let n_out = inputs.each_ref().map(|inp| inp.len().div_ceil(4));
        let total_out: usize = n_out.iter().sum();
        let use_stream = total_out * std::mem::size_of::<Group>() > STREAM_CUTOFF_BYTES;
        let task_sz = if total_out >= 8192 { 128 } else { TASK };
        let mut outs = outs;
        let dst: [parallel::SendPtr<MaybeUninit<Group>>; N_BUS_TREES] = std::array::from_fn(|t| {
            let out = &mut *outs[t];
            if out.capacity() < n_out[t] {
                drop(std::mem::take(out)); // free the old buffer before allocating the larger one
                *out = leanvm_cpu_turbo::huge::uninit_huge_vec(n_out[t]);
            } else {
                unsafe { out.set_len(n_out[t]) };
            }
            parallel::SendPtr(out.as_mut_ptr())
        });
        let tasks: Vec<(usize, usize)> = (0..N_BUS_TREES)
            .flat_map(|t| (0..n_out[t]).step_by(task_sz).map(move |g| (t, g)))
            .collect();
        let w = Fold4Weights::new(ch0, ch1);
        let ones_out_all = inputs.each_ref().map(|inp| coarsen(inp.ones, 2));
        let task = |i: usize| {
            let (t, first) = tasks[i];
            let end = (first + task_sz).min(n_out[t]);
            let stream = use_stream.then(Stream::new);
            let mut message = Message4::new(eq_next, first);
            let ones_out = &ones_out_all[t];
            let ones_in = inputs[t].ones;
            let mut cur_out = ones_out.partition_point(|r| r.end <= 16 * first);
            let mut cur_in = ones_in.partition_point(|r| r.end <= 64 * first);
            let ones_group = [V128::splat(F128::ONE); 8];
            let ones_base = [V64::splat(F64::ONE); 8];
            for g in first..end {
                if advance_covered(ones_out, &mut cur_out, 16 * g, 16 * g + 16) {
                    continue;
                }
                let out_grp = fold_one_out_group(
                    &inputs[t].data,
                    ones_in,
                    &mut cur_in,
                    g,
                    &w,
                    &ones_group,
                    &ones_base,
                );
                unsafe {
                    if let Some(ref st) = stream {
                        st.copy_lines(dst[t].0.add(g).cast::<Group>(), &out_grp);
                    } else {
                        dst[t].0.add(g).write(MaybeUninit::new(out_grp));
                    }
                }
                message.add(g, &out_grp);
            }
            let mut raw = [[F128::ZERO; 4]; N_BUS_TREES];
            raw[t] = message.finish();
            raw
        };
        let add = |a: [[F128; 4]; N_BUS_TREES], b: [[F128; 4]; N_BUS_TREES]| std::array::from_fn(|t| add4(a[t], b[t]));
        let raw = if total_out > 4 * TASK {
            parallel::map_reduce(tasks.len(), || [[F128::ZERO; 4]; N_BUS_TREES], task, add)
        } else {
            (0..tasks.len()).map(task).fold([[F128::ZERO; 4]; N_BUS_TREES], add)
        };
        let logical_groups_out = (logical_rows_in / 4) / 16;
        let mut msgs = [[F128::ZERO; 4]; N_BUS_TREES];
        let mut q0s = [F128::ZERO; N_BUS_TREES];
        for t in 0..N_BUS_TREES {
            let s_ones = skipped_eq_sum(eq_next, &ones_out_all[t], n_out[t], logical_groups_out);
            (msgs[t], q0s[t]) = finish_4pt(raw[t], s_ones, r_next, next_claims[t]);
        }
        (msgs, q0s)
    }

    pub(super) fn fold_4to1_only(
        inputs: [Input; N_BUS_TREES],
        ch0: F128,
        ch1: F128,
        outs: [&mut Vec<MaybeUninit<Group>>; N_BUS_TREES],
    ) {
        let n_out = inputs.each_ref().map(|inp| inp.len().div_ceil(4));
        let total_out: usize = n_out.iter().sum();
        let use_stream = total_out * std::mem::size_of::<Group>() > STREAM_CUTOFF_BYTES;
        let task_sz = if total_out >= 8192 { 128 } else { TASK };
        let mut outs = outs;
        let dst: [parallel::SendPtr<MaybeUninit<Group>>; N_BUS_TREES] = std::array::from_fn(|t| {
            let out = &mut *outs[t];
            if out.capacity() < n_out[t] {
                drop(std::mem::take(out)); // free the old buffer before allocating the larger one
                *out = leanvm_cpu_turbo::huge::uninit_huge_vec(n_out[t]);
            } else {
                unsafe { out.set_len(n_out[t]) };
            }
            parallel::SendPtr(out.as_mut_ptr())
        });
        let tasks: Vec<(usize, usize)> = (0..N_BUS_TREES)
            .flat_map(|t| (0..n_out[t]).step_by(task_sz).map(move |g| (t, g)))
            .collect();
        let w = Fold4Weights::new(ch0, ch1);
        let ones_out_all = inputs.each_ref().map(|inp| coarsen(inp.ones, 2));
        let run_task = |i: usize| {
            let (t, first) = tasks[i];
            let end = (first + task_sz).min(n_out[t]);
            let stream = use_stream.then(Stream::new);
            let ones_out = &ones_out_all[t];
            let ones_in = inputs[t].ones;
            let mut cur_out = ones_out.partition_point(|r| r.end <= 16 * first);
            let mut cur_in = ones_in.partition_point(|r| r.end <= 64 * first);
            let ones_group = [V128::splat(F128::ONE); 8];
            let ones_base = [V64::splat(F64::ONE); 8];
            for g in first..end {
                if advance_covered(ones_out, &mut cur_out, 16 * g, 16 * g + 16) {
                    continue;
                }
                let out_grp = fold_one_out_group(
                    &inputs[t].data,
                    ones_in,
                    &mut cur_in,
                    g,
                    &w,
                    &ones_group,
                    &ones_base,
                );
                unsafe {
                    if let Some(ref st) = stream {
                        st.copy_lines(dst[t].0.add(g).cast::<Group>(), &out_grp);
                    } else {
                        dst[t].0.add(g).write(MaybeUninit::new(out_grp));
                    }
                }
            }
        };
        if total_out > 4 * TASK {
            parallel::for_each(tasks.len(), run_task);
        } else {
            (0..tasks.len()).for_each(run_task);
        }
    }

    pub(super) fn unpack_ext_groups(groups: &[MaybeUninit<Group>], ones: &[Range<usize>], n: usize) -> Vec<F128> {
        let mut values = vec![F128::ZERO; 64 * groups.len()];
        for (g, group) in groups.iter().enumerate() {
            if covered(ones, 16 * g..16 * g + 16) {
                values[64 * g..64 * g + 64].fill(F128::ONE);
                continue;
            }
            let group = unsafe { group.assume_init_ref() };
            for (j, lanes) in group.iter().enumerate() {
                for (p, e) in lanes.to_array().into_iter().enumerate() {
                    values[64 * g + 8 * p + j] = e;
                }
            }
        }
        values.truncate(n);
        values
    }

    pub(super) fn unpack_base_groups(groups: &[MaybeUninit<BaseGroup>], ones: &[Range<usize>], n: usize) -> Vec<F128> {
        let mut values = vec![F128::ZERO; 64 * groups.len()];
        for (g, group) in groups.iter().enumerate() {
            if covered(ones, 16 * g..16 * g + 16) {
                values[64 * g..64 * g + 64].fill(F128::ONE);
                continue;
            }
            let group = unsafe { group.assume_init_ref() };
            for (j, lanes) in group.iter().enumerate() {
                for (p, e) in lanes.to_array().into_iter().enumerate() {
                    values[64 * g + 8 * p + j] = F128::from(e);
                }
            }
        }
        values.truncate(n);
        values
    }

    pub(super) fn to_rows(groups: &[MaybeUninit<Group>], ones: &[Range<usize>]) -> Vec<F128> {
        let mut values = vec![F128::ZERO; 64 * groups.len()];
        for (g, group) in groups.iter().enumerate() {
            if covered(ones, 16 * g..16 * g + 16) {
                values[64 * g..64 * g + 64].fill(F128::ONE);
                continue;
            }
            let group = unsafe { group.assume_init_ref() };
            for (j, lanes) in group.iter().enumerate() {
                for (p, e) in lanes.to_array().into_iter().enumerate() {
                    values[64 * g + 8 * p + j] = e;
                }
            }
        }
        values
    }

    /// Single-transpose fused Group-packing + 4-tuple products for `leaf.rs` (`F128`):
    /// transposes `leaves` ONCE into `Group`s directly into `out_groups` (streaming via `vmovntdq`
    /// when `stream.is_some()` to eliminate 16 KiB `stage_g` + 568 MiB double-copy!) and computes
    /// `out_fours` in registers!
    pub(crate) fn pack_and_products_into<'o>(
        current: &[F128],
        out_groups: &mut [MaybeUninit<Group>],
        out_fours: &'o mut [MaybeUninit<F128>],
        stream: Option<&Stream>,
    ) -> &'o mut [F128] {
        debug_assert_eq!(current.len() % 64, 0);
        debug_assert_eq!(out_groups.len(), current.len() / 64);
        debug_assert_eq!(out_fours.len(), current.len() / 4);
        let product = |a: V128, b: V128, c: V128, d: V128| (a * b) * (c * d);
        let (four_chunks, _) = out_fours.as_chunks_mut::<16>();
        if let Some(st) = stream {
            for ((grp_dst, four_dst), run) in out_groups
                .iter_mut()
                .zip(four_chunks.iter_mut())
                .zip(current.as_chunks::<64>().0)
            {
                let g = V128::load_runs(run);
                unsafe { st.copy_lines(grp_dst.as_mut_ptr(), &g) };
                V128::store_interleaved(product(g[0], g[1], g[2], g[3]), product(g[4], g[5], g[6], g[7]), four_dst);
            }
        } else {
            for ((grp_dst, four_dst), run) in out_groups
                .iter_mut()
                .zip(four_chunks.iter_mut())
                .zip(current.as_chunks::<64>().0)
            {
                let g = V128::load_runs(run);
                grp_dst.write(g);
                V128::store_interleaved(product(g[0], g[1], g[2], g[3]), product(g[4], g[5], g[6], g[7]), four_dst);
            }
        }
        unsafe { out_fours.assume_init_mut() }
    }

    /// Single-transpose fused BaseGroup-packing + 4-tuple products for `leaf.rs` (`F64` count tree)!
    pub(crate) fn pack_and_products_f64_into<'o>(
        current: &[F64],
        out_groups: &mut [MaybeUninit<BaseGroup>],
        out_fours: &'o mut [MaybeUninit<F64>],
        stream: Option<&Stream>,
    ) -> &'o mut [F64] {
        debug_assert_eq!(current.len() % 64, 0);
        debug_assert_eq!(out_groups.len(), current.len() / 64);
        debug_assert_eq!(out_fours.len(), current.len() / 4);
        let product = |a: V64, b: V64, c: V64, d: V64| (a * b) * (c * d);
        let (four_chunks, _) = out_fours.as_chunks_mut::<16>();
        if let Some(st) = stream {
            for ((grp_dst, four_dst), run) in out_groups
                .iter_mut()
                .zip(four_chunks.iter_mut())
                .zip(current.as_chunks::<64>().0)
            {
                let g = V64::load_runs(run);
                unsafe { st.copy_lines(grp_dst.as_mut_ptr(), &g) };
                V64::store_interleaved(product(g[0], g[1], g[2], g[3]), product(g[4], g[5], g[6], g[7]), four_dst);
            }
        } else {
            for ((grp_dst, four_dst), run) in out_groups
                .iter_mut()
                .zip(four_chunks.iter_mut())
                .zip(current.as_chunks::<64>().0)
            {
                let g = V64::load_runs(run);
                grp_dst.write(g);
                V64::store_interleaved(product(g[0], g[1], g[2], g[3]), product(g[4], g[5], g[6], g[7]), four_dst);
            }
        }
        unsafe { out_fours.assume_init_mut() }
    }

    pub(super) fn products_into(current: &[F128], out: &mut [MaybeUninit<F128>]) -> usize {
        let product = |a: V128, b: V128, c: V128, d: V128| (a * b) * (c * d);
        let (chunks, _) = out.as_chunks_mut::<16>();
        for (slot, run) in chunks.iter_mut().zip(current.as_chunks::<64>().0) {
            let g = V128::load_runs(run);
            V128::store_interleaved(product(g[0], g[1], g[2], g[3]), product(g[4], g[5], g[6], g[7]), slot);
        }
        16 * chunks.len()
    }

    pub(super) fn products_f64_into(current: &[F64], out: &mut [MaybeUninit<F64>]) -> usize {
        let product = |a: V64, b: V64, c: V64, d: V64| (a * b) * (c * d);
        let (chunks, _) = out.as_chunks_mut::<16>();
        for (slot, run) in chunks.iter_mut().zip(current.as_chunks::<64>().0) {
            let g = V64::load_runs(run);
            V64::store_interleaved(product(g[0], g[1], g[2], g[3]), product(g[4], g[5], g[6], g[7]), slot);
        }
        16 * chunks.len()
    }
}

pub struct Products {
    pub point: Vec<F128>,
    pub values: [F128; N_BUS_TREES],
}

pub const ROUND_GRIND: u32 = fiat_shamir::grinding_bits(4 + 1);
const _: () = assert!(fiat_shamir::grinding_bits(4 + 1 + 1) == ROUND_GRIND);

pub fn y_grind(step: usize, last: bool) -> u32 {
    fiat_shamir::grinding_bits((step << usize::from(last)) as u128)
}

pub(crate) fn prove_products(leaves: [Leaves; N_BUS_TREES], ps: &mut ProverState) -> Products {
    let mu = crate::log2_ceil_usize(leaves[0].values.len());
    assert!(
        leaves
            .iter()
            .all(|lane| !lane.values.is_empty() && lane.values.len() <= 1 << mu),
        "batched trees must be nonempty prefixes of the first tree's logical tree"
    );
    let prof = crate::vm_profile_enabled();
    let t_bl = std::time::Instant::now();
    let identities = leaves.each_ref().map(|lane| lane.ones.clone());
    let mut layers = leaves.map(|lane| build_layers(lane, mu));
    if prof {
        println!(
            "      [PROF gkr] mu={mu} lens={:?} build_layers={:.1} ms",
            [layers[0][0].len(), layers[1][0].len(), layers[2][0].len()],
            t_bl.elapsed().as_secs_f64() * 1e3
        );
    }
    let roots: [F128; N_BUS_TREES] = std::array::from_fn(|tree| layers[tree][mu].root());
    assert_eq!(roots[0], roots[1], "push and pull products must agree");
    ps.add_scalar(roots[0]);
    ps.add_scalar(roots[2]);
    let mut point = Vec::new();
    let mut values = roots;

    // Reusable intra-proof ping-pong buffers across GKR layers (zero cross-proof RSS bloat!).
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    let (mut pool_groups, mut pool_spare): (
        [Vec<MaybeUninit<vertical::Group>>; N_BUS_TREES],
        [Vec<MaybeUninit<vertical::Group>>; N_BUS_TREES],
    ) = Default::default();

    let mut layer = mu;
    while layer > 0 {
        ps.grind(fiat_shamir::grinding_bits(N_BUS_TREES as u128 - 1));
        let lambda = ps.sample();
        let round_count = mu - layer;
        if layer % 2 == 1 {
            debug_assert_eq!(round_count, 0, "only the root-most layer may be binary");
            let tails: [[F128; 2]; N_BUS_TREES] = std::array::from_fn(|tree| layers[tree][layer - 1].pair_root());
            for tail in &tails {
                ps.add_scalars(tail);
            }
            ps.grind(y_grind(1, layer == 1));
            let challenge = ps.sample();
            for (value, [left, right]) in values.iter_mut().zip(tails) {
                *value = interp(left, right, challenge);
            }
            point = vec![challenge];
            layer -= 1;
            continue;
        }

        let t_ly = std::time::Instant::now();
        let width = 1usize << round_count;
        let mut trees: [QuaternaryLayerState; N_BUS_TREES] = std::array::from_fn(|tree| {
            let data = std::mem::take(&mut layers[tree][layer - 2]);
            let tree_ones = if SKIP_IDENTITY {
                coarsen(&identities[tree], layer)
            } else {
                Vec::new()
            };
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "vpclmulqdq"
            ))]
            {
                QuaternaryLayerState::new(
                    data,
                    width,
                    tree_ones,
                    std::mem::take(&mut pool_groups[tree]),
                    std::mem::take(&mut pool_spare[tree]),
                )
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "vpclmulqdq"
            )))]
            {
                QuaternaryLayerState::new(data, width, tree_ones)
            }
        });
        let mut round_point = Vec::with_capacity(round_count);
        let mut round_claims = values;
        let t_msg0 = std::time::Instant::now();
        let mut grind_ms = 0.0f64;
        let mut fold_ms = 0.0f64;
        let mut round = 0usize;

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq"
        ))]
        let use_two_rounds = {
            static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ENABLED.get_or_init(|| std::env::var("BUS_TWO_ROUNDS").ok().as_deref() != Some("0"))
        };

        #[allow(unused_mut)]
        let mut pending_single: Option<([[F128; 4]; N_BUS_TREES], [F128; N_BUS_TREES])> = None;

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq"
        ))]
        if use_two_rounds && round_count >= 2 && trees[0].logical_rows >= vertical::TWO_ROUND_ROWS {
            let eq2 = SplitEq::new(&point[2..]);
            let inputs = trees.each_ref().map(QuaternaryLayerState::input_view);
            let mut grids = vertical::grid_all(inputs, &eq2, trees[0].logical_rows);
            let mut first_msg_recorded = false;
            loop {
                if !first_msg_recorded {
                    first_msg_recorded = true;
                }
                // Round `round` (Y1)
                let (mut msgs1, mut q0s1) = ([[F128::ZERO; 4]; N_BUS_TREES], [F128::ZERO; N_BUS_TREES]);
                for t in 0..N_BUS_TREES {
                    (msgs1[t], q0s1[t]) = grids[t].first_round(point[round + 1]);
                }
                let mut coeffs = [0, 1, 2, 3].map(|coefficient| {
                    msgs1
                        .iter()
                        .rev()
                        .fold(F128::ZERO, |acc, message| message[coefficient] + lambda * acc)
                });
                coeffs[0] = coeffs[0] + coeffs[1] + coeffs[2] + coeffs[3];
                ps.add_scalars(&coeffs);
                let tg = std::time::Instant::now();
                ps.grind(ROUND_GRIND);
                grind_ms += tg.elapsed().as_secs_f64() * 1e3;
                let ch0 = ps.sample();
                round_point.push(ch0);
                for t in 0..N_BUS_TREES {
                    let [diff, c2, c3, c4] = msgs1[t];
                    let c1 = diff + c2 + c3 + c4;
                    round_claims[t] = q0s1[t] + ch0 * (c1 + ch0 * (c2 + ch0 * (c3 + ch0 * c4)));
                }

                // Round `round + 1` (Y2) — zero memory traffic!
                let (mut msgs2, mut q0s2) = ([[F128::ZERO; 4]; N_BUS_TREES], [F128::ZERO; N_BUS_TREES]);
                for t in 0..N_BUS_TREES {
                    (msgs2[t], q0s2[t]) = grids[t].second_round(ch0);
                }
                let mut coeffs = [0, 1, 2, 3].map(|coefficient| {
                    msgs2
                        .iter()
                        .rev()
                        .fold(F128::ZERO, |acc, message| message[coefficient] + lambda * acc)
                });
                coeffs[0] = coeffs[0] + coeffs[1] + coeffs[2] + coeffs[3];
                ps.add_scalars(&coeffs);
                let tg = std::time::Instant::now();
                ps.grind(ROUND_GRIND);
                grind_ms += tg.elapsed().as_secs_f64() * 1e3;
                let ch1 = ps.sample();
                round_point.push(ch1);
                for t in 0..N_BUS_TREES {
                    let [diff, c2, c3, c4] = msgs2[t];
                    let c1 = diff + c2 + c3 + c4;
                    round_claims[t] = q0s2[t] + ch1 * (c1 + ch1 * (c2 + ch1 * (c3 + ch1 * c4)));
                }

                round += 2;
                let tf = std::time::Instant::now();
                let logical_rows_in = trees[0].logical_rows;
                let logical_rows_out = logical_rows_in / 4;
                let finish_fold = |trees: &mut [QuaternaryLayerState; N_BUS_TREES]| {
                    for tree in trees.iter_mut() {
                        std::mem::swap(&mut tree.groups, &mut tree.spare);
                        tree.values = Vec::new();
                        tree.base_values = None;
                        // Recycle already-faulted THP `init_groups` directly into `tree.spare`
                        // so Round 2+3 reuses it with 0 new huge-extent allocations (`-1.47 GiB` on 2-CCD Rate 1/4!).
                        if let Some(ig) = tree.init_groups.take()
                            && ig.capacity() > tree.spare.capacity()
                        {
                            tree.spare = ig;
                        }
                        tree.init_base_groups = None;
                        tree.logical_rows /= 4;
                        tree.ones = coarsen(&tree.ones, 2);
                    }
                };
                if round + 1 < round_count && logical_rows_out >= vertical::TWO_ROUND_ROWS {
                    let eq_next2 = SplitEq::new(&point[round + 2..]);
                    let [a, b, c] = trees.each_mut().map(QuaternaryLayerState::split);
                    grids = vertical::fold_4to1_and_grid(
                        [a.0, b.0, c.0],
                        ch0,
                        ch1,
                        &eq_next2,
                        logical_rows_in,
                        [a.1, b.1, c.1],
                    );
                    finish_fold(&mut trees);
                    fold_ms += tf.elapsed().as_secs_f64() * 1e3;
                    continue;
                } else if round < round_count
                    && logical_rows_out >= VERTICAL_ROWS
                    && !point[round].is_zero()
                {
                    let eq_next1 = SplitEq::new(&point[round + 1..]);
                    let [a, b, c] = trees.each_mut().map(QuaternaryLayerState::split);
                    let res = vertical::fold_4to1_and_msg4pt(
                        [a.0, b.0, c.0],
                        ch0,
                        ch1,
                        &eq_next1,
                        logical_rows_in,
                        point[round],
                        &round_claims,
                        [a.1, b.1, c.1],
                    );
                    finish_fold(&mut trees);
                    pending_single = Some(res);
                    fold_ms += tf.elapsed().as_secs_f64() * 1e3;
                    break;
                } else {
                    let [a, b, c] = trees.each_mut().map(QuaternaryLayerState::split);
                    vertical::fold_4to1_only([a.0, b.0, c.0], ch0, ch1, [a.1, b.1, c.1]);
                    finish_fold(&mut trees);
                    if round == round_count || logical_rows_out < VERTICAL_ROWS {
                        for tree in &mut trees {
                            tree.leave_groups();
                        }
                    }
                    fold_ms += tf.elapsed().as_secs_f64() * 1e3;
                    break;
                }
            }
        }

        let (mut messages, mut msg_q0s) = if let Some(res) = pending_single {
            res
        } else if round < round_count {
            let eq = SplitEq::new(&point[round + 1..]);
            round_messages_all(&mut trees, &eq, point[round], &round_claims)
        } else {
            ([[F128::ZERO; 4]; N_BUS_TREES], [F128::ZERO; N_BUS_TREES])
        };
        let msg0_ms = t_msg0.elapsed().as_secs_f64() * 1e3;
        while round < round_count {
            let mut coeffs = [0, 1, 2, 3].map(|coefficient| {
                messages
                    .iter()
                    .rev()
                    .fold(F128::ZERO, |acc, message| message[coefficient] + lambda * acc)
            });
            coeffs[0] = coeffs[0] + coeffs[1] + coeffs[2] + coeffs[3];
            ps.add_scalars(&coeffs);
            let tg = std::time::Instant::now();
            ps.grind(ROUND_GRIND);
            grind_ms += tg.elapsed().as_secs_f64() * 1e3;
            let challenge = ps.sample();
            round_point.push(challenge);
            // Update per-tree claim `P_t(challenge)` for the next round's 4-point Toom-3 recovery!
            for t in 0..N_BUS_TREES {
                let [diff, c2, c3, c4] = messages[t];
                let c1 = diff + c2 + c3 + c4;
                round_claims[t] = msg_q0s[t] + challenge * (c1 + challenge * (c2 + challenge * (c3 + challenge * c4)));
            }
            let tf = std::time::Instant::now();
            if round + 1 < round_count {
                let eq = SplitEq::new(&point[2 + round..]);
                (messages, msg_q0s) = fold_and_message(&mut trees, challenge, &eq, point[1 + round], &round_claims);
            } else {
                for tree in &mut trees {
                    tree.fold(challenge);
                }
            }
            fold_ms += tf.elapsed().as_secs_f64() * 1e3;
            round += 1;
        }
        if prof && round_count >= 12 {
            println!(
                "      [PROF gkr] layer={layer} rc={round_count} tot={:.1} ms (msg0={msg0_ms:.1} fold={fold_ms:.1} grind={grind_ms:.1})",
                t_ly.elapsed().as_secs_f64() * 1e3
            );
        }

        for tree in &trees {
            ps.add_scalars(&tree.children());
        }
        ps.grind(y_grind(2, layer == 2));
        let low_challenge = ps.sample();
        let high_challenge = ps.sample();
        for (value, tree) in values.iter_mut().zip(&trees) {
            let tail = tree.children();
            *value = interp(
                interp(tail[0], tail[1], low_challenge),
                interp(tail[2], tail[3], low_challenge),
                high_challenge,
            );
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq"
        ))]
        for (t, tree) in trees.into_iter().enumerate() {
            pool_groups[t] = tree.groups;
            pool_spare[t] = tree.spare;
        }
        point = vec![low_challenge, high_challenge];
        point.extend_from_slice(&round_point);
        layer -= 2;
    }

    Products { point, values }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mle_eval_f128(vals: &[F128], pt: &[F128]) -> F128 {
        let eq = eq_table(pt);
        vals.iter().zip(&eq).map(|(&v, &e)| v * e).sum()
    }

    #[test]
    fn bus_gkr_zero_and_one_coordinate_scalar_fallback() {
        // Test wide layer (`logical_rows = 2048 >= VERTICAL_ROWS`) with `r = 0` and `r = 1`
        // across ALL `LevelData` variants (`Ext`, `Base`, `ExtGroups`, `BaseGroups`), verifying
        // exact `Q(0)` and `Q(1)` and subsequent 4-point re-entry!
        let width = 2048usize;
        let n_elems = 4 * width;
        let ext0: Vec<F128> = (0..n_elems)
            .map(|i| F128::new((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, (i as u64) ^ 0xA5A5))
            .collect();
        let ext1: Vec<F128> = (0..n_elems)
            .map(|i| F128::new((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) | 1, (i as u64).wrapping_add(17)))
            .collect();
        let base2: Vec<F64> = (0..n_elems)
            .map(|i| F64((i as u64).wrapping_mul(0x94D0_49BB_1331_11EB) | 1))
            .collect();

        // Expected parent layer (products of 4-tuples)
        let prod_ext = |v: &[F128]| -> Vec<F128> {
            v.as_chunks::<4>().0.iter().map(|c| c[0] * c[1] * c[2] * c[3]).collect()
        };
        let prod_base = |v: &[F64]| -> Vec<F128> {
            v.as_chunks::<4>().0.iter().map(|c| F128::from(c[0] * c[1] * c[2] * c[3])).collect()
        };
        // Point with `point[0] == 0` (triggers r == 0 fallback!) and `point[1] == 1`, `point[2] == non-zero`
        let mut pt = vec![F128::ZERO, F128::ONE];
        for k in 2..11 {
            pt.push(F128::new(k as u64 + 7, k as u64 * 13 + 3));
        }

        // Pack into `ExtGroups` and `BaseGroups` with an uninitialized `ones` tail (groups 96..128)
        // to exercise both zero-UB `MaybeUninit` `ones`-skipping AND `r == 0` / `r == 1` scalar fallback!
        let live_elems = 96 * 64;
        #[allow(clippy::single_range_in_vec_init)]
        let ones_rows = vec![(live_elems / 4)..(n_elems / 4)];
        let mut ext0 = ext0;
        let mut ext1 = ext1;
        let mut base2 = base2;
        ext0[live_elems..].fill(F128::ONE);
        ext1[live_elems..].fill(F128::ONE);
        base2[live_elems..].fill(F64::ONE);
        let p0 = prod_ext(&ext0);
        let p1 = prod_ext(&ext1);
        let p2 = prod_base(&base2);
        let claims = [mle_eval_f128(&p0, &pt), mle_eval_f128(&p1, &pt), mle_eval_f128(&p2, &pt)];

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq"
        ))]
        let mut trees = {
            let mut g0 = vec![MaybeUninit::<Group>::uninit(); n_elems / 64];
            let mut f0 = level(live_elems / 4);
            pack_and_products_into(&ext0[..live_elems], &mut g0[..live_elems / 64], &mut f0, None);

            let mut g1 = vec![MaybeUninit::<Group>::uninit(); n_elems / 64];
            let mut f1 = level(live_elems / 4);
            pack_and_products_into(&ext1[..live_elems], &mut g1[..live_elems / 64], &mut f1, None);

            let mut g2 = vec![MaybeUninit::<BaseGroup>::uninit(); n_elems / 64];
            let mut f2 = level_f64(live_elems / 4);
            pack_and_products_f64_into(&base2[..live_elems], &mut g2[..live_elems / 64], &mut f2, None);

            [
                QuaternaryLayerState::new(
                    LevelData::ExtGroups(g0, n_elems),
                    width,
                    ones_rows.clone(),
                    Vec::new(),
                    Vec::new(),
                ),
                QuaternaryLayerState::new(
                    LevelData::ExtGroups(g1, n_elems),
                    width,
                    ones_rows.clone(),
                    Vec::new(),
                    Vec::new(),
                ),
                QuaternaryLayerState::new(
                    LevelData::BaseGroups(g2, n_elems),
                    width,
                    ones_rows,
                    Vec::new(),
                    Vec::new(),
                ),
            ]
        };

        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq"
        )))]
        let mut trees = [
            QuaternaryLayerState::new(LevelData::Ext(ext0), width, ones_rows.clone()),
            QuaternaryLayerState::new(LevelData::Ext(ext1), width, ones_rows.clone()),
            QuaternaryLayerState::new(LevelData::Base(base2), width, ones_rows),
        ];

        // Round 0 with `r_active = point[0] = 0`: `Q(0)` MUST equal `claims[t]`!
        let eq0 = SplitEq::new(&pt[1..]);
        let (msgs0, q0s0) = round_messages_all(&mut trees, &eq0, pt[0], &claims);
        for t in 0..N_BUS_TREES {
            assert_eq!(q0s0[t], claims[t], "tree {t}: Q(0) must equal claim when r=0");
            assert_ne!(q0s0[t], F128::ZERO, "tree {t}: Q(0) should be nonzero");
        }

        // Fold with random challenge `ch0` and verify Round 1 (`r_next = point[1] = 1`) matches!
        let ch0 = F128::new(0x1234_5678, 0x9ABC_DEF0);
        let mut next_claims = [F128::ZERO; N_BUS_TREES];
        for t in 0..N_BUS_TREES {
            let [diff, c2, c3, c4] = msgs0[t];
            let c1 = diff + c2 + c3 + c4;
            next_claims[t] = q0s0[t] + ch0 * (c1 + ch0 * (c2 + ch0 * (c3 + ch0 * c4)));
        }
        let eq1 = SplitEq::new(&pt[2..]);
        let (msgs1, q0s1) = fold_and_message(&mut trees, ch0, &eq1, pt[1], &next_claims);
        for t in 0..N_BUS_TREES {
            // Since `r_next = 1`, `Q(1) = Q(0) + diff` MUST equal `next_claims[t]`!
            let q1 = q0s1[t] + msgs1[t][0];
            assert_eq!(q1, next_claims[t], "tree {t}: Q(1) must equal next_claim when r=1");
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    #[test]
    fn bus_gkr_two_rounds_matches_single_rounds() {
        let width = vertical::TWO_ROUND_ROWS;
        let n_elems = 4 * width;
        let live_elems = 192 * 64;
        let ones_rows = vec![(live_elems / 4)..(n_elems / 4)];
        let mut ext0: Vec<F128> = (0..n_elems)
            .map(|i| F128::new((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, (i as u64) ^ 0x55AA))
            .collect();
        let mut ext1: Vec<F128> = (0..n_elems)
            .map(|i| F128::new((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) | 1, (i as u64).wrapping_add(31)))
            .collect();
        let mut base2: Vec<F64> = (0..n_elems)
            .map(|i| F64((i as u64).wrapping_mul(0x94D0_49BB_1331_11EB) | 1))
            .collect();
        ext0[live_elems..].fill(F128::ONE);
        ext1[live_elems..].fill(F128::ONE);
        base2[live_elems..].fill(F64::ONE);

        let pt: Vec<F128> = (0..12)
            .map(|k| F128::new((k as u64 + 3) * 17, (k as u64 + 5) * 29))
            .collect();
        let prod_ext = |v: &[F128]| -> Vec<F128> { v.chunks_exact(4).map(|c| c[0] * c[1] * c[2] * c[3]).collect() };
        let prod_base = |v: &[F64]| -> Vec<F128> {
            v.chunks_exact(4).map(|c| F128::from(c[0] * c[1] * c[2] * c[3])).collect()
        };
        let claims = [
            mle_eval_f128(&prod_ext(&ext0), &pt),
            mle_eval_f128(&prod_ext(&ext1), &pt),
            mle_eval_f128(&prod_base(&base2), &pt),
        ];

        let make_trees = || -> [QuaternaryLayerState; N_BUS_TREES] {
            let mut g0 = vec![MaybeUninit::<Group>::uninit(); n_elems / 64];
            let mut f0 = level(live_elems / 4);
            pack_and_products_into(&ext0[..live_elems], &mut g0[..live_elems / 64], &mut f0, None);
            let mut g1 = vec![MaybeUninit::<Group>::uninit(); n_elems / 64];
            let mut f1 = level(live_elems / 4);
            pack_and_products_into(&ext1[..live_elems], &mut g1[..live_elems / 64], &mut f1, None);
            let mut g2 = vec![MaybeUninit::<BaseGroup>::uninit(); n_elems / 64];
            let mut f2 = level_f64(live_elems / 4);
            pack_and_products_f64_into(&base2[..live_elems], &mut g2[..live_elems / 64], &mut f2, None);
            [
                QuaternaryLayerState::new(LevelData::ExtGroups(g0, n_elems), width, ones_rows.clone(), Vec::new(), Vec::new()),
                QuaternaryLayerState::new(LevelData::ExtGroups(g1, n_elems), width, ones_rows.clone(), Vec::new(), Vec::new()),
                QuaternaryLayerState::new(LevelData::BaseGroups(g2, n_elems), width, ones_rows.clone(), Vec::new(), Vec::new()),
            ]
        };

        let ch0 = F128::new(0x1122_3344, 0x5566_7788);
        let ch1 = F128::new(0x99AA_BBCC, 0xDDEE_FF01);

        let mut t_ref = make_trees();
        let eq0 = SplitEq::new(&pt[1..]);
        let (ref_m0, ref_q0) = round_messages_all(&mut t_ref, &eq0, pt[0], &claims);
        let mut ref_claims1 = [F128::ZERO; N_BUS_TREES];
        for t in 0..N_BUS_TREES {
            let [diff, c2, c3, c4] = ref_m0[t];
            let c1 = diff + c2 + c3 + c4;
            ref_claims1[t] = ref_q0[t] + ch0 * (c1 + ch0 * (c2 + ch0 * (c3 + ch0 * c4)));
        }
        let eq1 = SplitEq::new(&pt[2..]);
        let (ref_m1, ref_q1) = fold_and_message(&mut t_ref, ch0, &eq1, pt[1], &ref_claims1);
        let mut ref_claims2 = [F128::ZERO; N_BUS_TREES];
        for t in 0..N_BUS_TREES {
            let [diff, c2, c3, c4] = ref_m1[t];
            let c1 = diff + c2 + c3 + c4;
            ref_claims2[t] = ref_q1[t] + ch1 * (c1 + ch1 * (c2 + ch1 * (c3 + ch1 * c4)));
        }
        let eq2 = SplitEq::new(&pt[3..]);
        let (ref_m2, ref_q2) = fold_and_message(&mut t_ref, ch1, &eq2, pt[2], &ref_claims2);

        let mut t_two = make_trees();
        let eq_grid = SplitEq::new(&pt[2..]);
        let inputs = t_two.each_ref().map(QuaternaryLayerState::input_view);
        let grids = vertical::grid_all(inputs, &eq_grid, width);
        for t in 0..N_BUS_TREES {
            let (m0, q0) = grids[t].first_round(pt[1]);
            assert_eq!((m0, q0), (ref_m0[t], ref_q0[t]), "tree {t}: round 0 mismatch");
            let (m1, q1) = grids[t].second_round(ch0);
            assert_eq!((m1, q1), (ref_m1[t], ref_q1[t]), "tree {t}: round 1 mismatch");
        }
        let [a, b, c] = t_two.each_mut().map(QuaternaryLayerState::split);
        let (two_m2, two_q2) = vertical::fold_4to1_and_msg4pt(
            [a.0, b.0, c.0],
            ch0,
            ch1,
            &eq2,
            width,
            pt[2],
            &ref_claims2,
            [a.1, b.1, c.1],
        );
        assert_eq!((two_m2, two_q2), (ref_m2, ref_q2), "round 2 after fold_4to1 mismatch");
    }
}
