//! Turbo Bus Leaf Builder & Balance Prover (`100%` byte-identical to EF's `lean_vm_core::leaf`).
//!
//! M4 upgrades:
//! 1. **Pure-Base `F64` Fast Path for Count Tree (`side == 2`):**
//!    - Zero `Mixed8` CLMULs (direct `F64` copy for single-column count blocks!),
//!    - `3×` fewer `VPCLMULQDQ` for `fours` & `sixteens` via `gkr::products_f64_into`,
//!    - Half memory footprint & DDR5 write traffic (`LevelData::Base(Vec<F64>)`)!
//! 2. **L3-Aware `32 MiB` Streaming Cutoff:** keeps `fours`/`sixteens` hot in Zen 5's 64 MiB L3 when `<= 32 MiB`.

use crate::gkr::{self, LevelData};
use crate::transcript::ProverState;
use primitives::cast_slice;
use primitives::field::{F64, F128, F128Unreduced, g_pow, mul_by_g};
use primitives::multilinear::{eq_eval, interp, mle_eval_par};
use std::mem::MaybeUninit;
use std::ops::Range;
use verifier::N_BUS_TREES;
use verifier::layout::BUS_BITS;

const STREAM_CUTOFF_BYTES: usize = 32 << 20;

#[derive(Clone, Debug)]
pub enum Coord {
    Const(F64),
    Col(usize),
    GCol(usize, u32),
    Prod(usize, usize, u32),
    Index,
    Public(usize),
    Sum(Vec<Coord>),
}

#[derive(Clone, Debug)]
pub struct Block {
    pub kappa: usize,
    pub rows: usize,
    pub coords: Vec<Coord>,
}

impl Block {
    pub fn full(kappa: usize, coords: Vec<Coord>) -> Self {
        Self {
            kappa,
            rows: 1 << kappa,
            coords,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Layout {
    pub mu: usize,
    pub offsets: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnClaim {
    pub col: usize,
    pub point: Vec<F128>,
    pub value: F128,
}

fn count_weights() -> Vec<F128> {
    let mut w = vec![F128::ZERO; 1 << BUS_BITS];
    w[0] = F128::ONE;
    w
}

fn check_bus_shape(push_blocks: &[Block], pull_blocks: &[Block], push: &Layout, pull: &Layout, count: &Layout) {
    assert_eq!(
        push.mu, pull.mu,
        "push/pull bus blocks are paired, so their layouts match"
    );
    assert!(count.mu <= push.mu, "count sums fewer bus messages than push");
    let widest = push_blocks
        .iter()
        .chain(pull_blocks)
        .map(|block| block.coords.len())
        .max()
        .unwrap_or(0);
    assert!(widest <= 1 << BUS_BITS, "a tuple's coordinates index its slots");
}

pub fn layout(blocks: &[Block]) -> Layout {
    let kappas: Vec<usize> = blocks.iter().map(|b| b.kappa).collect();
    let (offsets, mu) = verifier::stack_offsets(&kappas);
    Layout {
        mu,
        offsets: offsets.into_iter().map(|offset| offset as usize).collect(),
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Source {
    Col(usize),
    Prod(usize, usize),
    Index,
}

type Term = (Source, F128);

fn add_term(terms: &mut Vec<Term>, (source, coeff): Term) {
    match terms.iter().position(|t| t.0 == source) {
        Some(i) => {
            terms[i].1 += coeff;
            if terms[i].1 == F128::ZERO {
                terms.swap_remove(i);
            }
        }
        None => terms.push((source, coeff)),
    }
}

fn push_terms(c: &Coord, w: F128, public: usize, terms: &mut Vec<Term>, constant: &mut F128) {
    let g = |k: u32| w.mul_base(g_pow(k as usize));
    match *c {
        Coord::Const(v) => *constant += w.mul_base(v),
        Coord::Col(i) => add_term(terms, (Source::Col(i), w)),
        Coord::GCol(i, k) => add_term(terms, (Source::Col(i), g(k))),
        Coord::Prod(i, j, k) => add_term(terms, (Source::Prod(i, j), g(k))),
        Coord::Index => add_term(terms, (Source::Index, w)),
        Coord::Public(s) => add_term(terms, (Source::Col(public + s), w)),
        Coord::Sum(ref cs) => {
            for c in cs {
                push_terms(c, w, public, terms, constant);
            }
        }
    }
}

#[derive(Clone)]
struct LeafBlock {
    side: usize,
    offset: usize,
    kappa: usize,
    rows: usize,
    const_part: F128,
    terms: Vec<Term>,
    onto: bool,
}

impl LeafBlock {
    fn delta(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        for &t in &other.terms {
            add_term(&mut terms, t);
        }
        Self {
            const_part: self.const_part + other.const_part,
            terms,
            onto: true,
            ..*other
        }
    }

    #[inline]
    fn leaf(&self, z: usize, cols: &[&[F64]], index: F64) -> F128 {
        let mut acc = F128Unreduced::ZERO;
        for &(source, c) in &self.terms {
            acc ^= c.mul_base_unreduced(match source {
                Source::Col(i) => cols[i][z],
                Source::Prod(i, j) => cols[i][z] * cols[j][z],
                Source::Index => index,
            });
        }
        self.const_part + acc.reduce()
    }

    /// Pure base-field `F64` fill for the count tree (ZERO `Mixed8` CLMULs for single-column count blocks!).
    fn fill_base<'o>(&self, z0: usize, out: &'o mut [MaybeUninit<F64>], cols: &[&[F64]]) -> &'o mut [F64] {
        let real = self.rows.saturating_sub(z0).min(out.len());
        let (real_out, padding) = out.split_at_mut(real);
        padding.fill(MaybeUninit::new(F64::ONE));
        if self.const_part == F128::ZERO && self.terms.len() == 1 {
            if let (Source::Col(col_i), c) = self.terms[0] {
                if c == F128::ONE {
                    real_out.write_copy_of_slice(&cols[col_i][z0..z0 + real]);
                    return unsafe { out.assume_init_mut() };
                }
            }
        }
        let mut index = g_pow(z0);
        for (i, slot) in real_out.iter_mut().enumerate() {
            let z = z0 + i;
            let mut acc = F64(self.const_part.c0);
            for &(source, c) in &self.terms {
                let v = match source {
                    Source::Col(ci) => cols[ci][z],
                    Source::Prod(a, b) => cols[a][z] * cols[b][z],
                    Source::Index => index,
                };
                acc += F64(c.c0) * v;
            }
            slot.write(acc);
            index = mul_by_g(index);
        }
        unsafe { out.assume_init_mut() }
    }

    unsafe fn fill<'o>(&self, z0: usize, out: &'o mut [MaybeUninit<F128>], cols: &[&[F64]]) -> &'o mut [F128] {
        let real = self.rows.saturating_sub(z0).min(out.len());
        let (real_out, padding) = out.split_at_mut(real);
        padding.fill(MaybeUninit::new(F128::ONE));
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "vpclmulqdq"))]
        let done = unsafe { self.fill_lanes(z0, real_out, cols) };
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "vpclmulqdq")))]
        let done = 0;
        let mut index = g_pow(z0 + done);
        for (i, slot) in real_out.iter_mut().enumerate().skip(done) {
            let leaf = self.leaf(z0 + i, cols, index);
            slot.write(if self.onto {
                (unsafe { slot.assume_init() }) + leaf
            } else {
                leaf
            });
            index = mul_by_g(index);
        }
        unsafe { out.assume_init_mut() }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "vpclmulqdq"))]
    unsafe fn fill_lanes(&self, z0: usize, out: &mut [MaybeUninit<F128>], cols: &[&[F64]]) -> usize {
        use lanes::{E, K, Mixed, N};
        let load = |source: &[F64], off: usize| K::load(source[off..off + N].try_into().unwrap());
        let (chunks, _) = out.as_chunks_mut::<N>();
        let n_chunks = chunks.len();
        if n_chunks == 0 {
            return 0;
        }
        let n_rows = N * n_chunks;
        const MAX_COL: usize = 16;
        const MAX_PROD: usize = 8;
        let empty_slice: &[F64] = &[];
        let mut col_arr: [(&[F64], E); MAX_COL] = [(empty_slice, E::splat(F128::ZERO)); MAX_COL];
        let mut prod_arr: [(&[F64], &[F64], E); MAX_PROD] = [(empty_slice, empty_slice, E::splat(F128::ZERO)); MAX_PROD];
        let mut n_col = 0usize;
        let mut n_prod = 0usize;
        let mut col_overflow: Vec<(&[F64], E)> = Vec::new();
        let mut prod_overflow: Vec<(&[F64], &[F64], E)> = Vec::new();
        let mut index_coeff: Option<E> = None;
        for &(source, c) in &self.terms {
            let cv = E::splat(c);
            match source {
                Source::Col(i) => {
                    let item = (&cols[i][z0..z0 + n_rows], cv);
                    if n_col < MAX_COL {
                        col_arr[n_col] = item;
                        n_col += 1;
                    } else {
                        col_overflow.push(item);
                    }
                }
                Source::Prod(i, j) => {
                    let item = (&cols[i][z0..z0 + n_rows], &cols[j][z0..z0 + n_rows], cv);
                    if n_prod < MAX_PROD {
                        prod_arr[n_prod] = item;
                        n_prod += 1;
                    } else {
                        prod_overflow.push(item);
                    }
                }
                Source::Index => index_coeff = Some(cv),
            }
        }
        let col_terms = &col_arr[..n_col];
        let prod_terms = &prod_arr[..n_prod];
        let constant = E::splat(self.const_part);
        let onto = self.onto;
        if let Some(ic) = index_coeff {
            let mut index = K::new(std::array::from_fn(|i| g_pow(z0 + i)));
            let step = K::splat(g_pow(N));
            for (k, slot) in chunks.iter_mut().enumerate() {
                let off = N * k;
                let mut acc = Mixed::ZERO;
                for &(col, c) in col_terms {
                    acc.add(c, load(col, off));
                }
                for &(col, c) in &col_overflow {
                    acc.add(c, load(col, off));
                }
                for &(ca, cb, c) in prod_terms {
                    acc.add(c, load(ca, off) * load(cb, off));
                }
                for &(ca, cb, c) in &prod_overflow {
                    acc.add(c, load(ca, off) * load(cb, off));
                }
                acc.add(ic, index);
                index = index * step;
                let leaves = acc.reduce() + constant;
                if onto {
                    let prev = E::load(unsafe { slot.assume_init_ref() }.try_into().unwrap());
                    (leaves + prev).write(slot);
                } else {
                    leaves.write(slot);
                }
            }
        } else if onto {
            for (k, slot) in chunks.iter_mut().enumerate() {
                let off = N * k;
                let mut acc = Mixed::ZERO;
                for &(col, c) in col_terms {
                    acc.add(c, load(col, off));
                }
                for &(col, c) in &col_overflow {
                    acc.add(c, load(col, off));
                }
                for &(ca, cb, c) in prod_terms {
                    acc.add(c, load(ca, off) * load(cb, off));
                }
                for &(ca, cb, c) in &prod_overflow {
                    acc.add(c, load(ca, off) * load(cb, off));
                }
                let prev = E::load(unsafe { slot.assume_init_ref() }.try_into().unwrap());
                (acc.reduce() + constant + prev).write(slot);
            }
        } else {
            for (k, slot) in chunks.iter_mut().enumerate() {
                let off = N * k;
                let mut acc = Mixed::ZERO;
                for &(col, c) in col_terms {
                    acc.add(c, load(col, off));
                }
                for &(col, c) in &col_overflow {
                    acc.add(c, load(col, off));
                }
                for &(ca, cb, c) in prod_terms {
                    acc.add(c, load(ca, off) * load(cb, off));
                }
                for &(ca, cb, c) in &prod_overflow {
                    acc.add(c, load(ca, off) * load(cb, off));
                }
                (acc.reduce() + constant).write(slot);
            }
        }
        n_rows
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "vpclmulqdq"))]
mod lanes {
    pub(super) use primitives::field::x8::{F64x8 as K, F128x8 as E, Mixed8 as Mixed};
    pub(super) const N: usize = 8;
}
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "vpclmulqdq",
    not(target_feature = "avx512f")
))]
mod lanes {
    pub(super) use primitives::field::x4::{F64x4 as K, F128x4 as E, Mixed4 as Mixed};
    pub(super) const N: usize = 4;
}

fn padded_products<'d>(src: &[F128], dst: &'d mut [MaybeUninit<F128>]) -> &'d mut [F128] {
    let full = src.len() / 4;
    assert!((full..=full + 1).contains(&dst.len()));
    gkr::products_into(&src[..4 * full], &mut dst[..full]);
    if full < dst.len() {
        dst[full].write(src[4 * full..].iter().product());
    }
    unsafe { dst.assume_init_mut() }
}

fn padded_products_f64<'d>(src: &[F64], dst: &'d mut [MaybeUninit<F64>]) -> &'d mut [F64] {
    let full = src.len() / 4;
    assert!((full..=full + 1).contains(&dst.len()));
    gkr::products_f64_into(&src[..4 * full], &mut dst[..full]);
    if full < dst.len() {
        dst[full].write(src[4 * full..].iter().copied().product());
    }
    unsafe { dst.assume_init_mut() }
}

pub(crate) fn build_leaves(
    sides: [(&[Block], &Layout, &[F128], F128); N_BUS_TREES],
    cols: &[&[F64]],
    public: &[&[F64]],
) -> [gkr::Leaves; N_BUS_TREES] {
    const CHUNK: usize = 1 << 10;
    const TASK_LEAVES: usize = 1 << 15;
    const CHUNKED: usize = 4;

    let committed = cols.len();
    let cols = &[cols, public].concat();
    let mut blocks: Vec<LeafBlock> = Vec::new();
    let mut lens = [1usize; N_BUS_TREES];
    for (side, &(side_blocks, lay, w, beta)) in sides.iter().enumerate() {
        if !side_blocks.is_empty() {
            lens[side] = side_blocks.iter().map(|blk| 1usize << blk.kappa).sum();
        }
        for (b, blk) in side_blocks.iter().enumerate() {
            assert!(lay.offsets[b] + (1 << blk.kappa) <= lens[side]);
            let mut const_part = beta;
            let mut terms: Vec<Term> = Vec::with_capacity(blk.coords.len());
            for (i, c) in blk.coords.iter().enumerate() {
                push_terms(c, w[i], committed, &mut terms, &mut const_part);
            }
            blocks.push(LeafBlock {
                side,
                offset: lay.offsets[b],
                kappa: blk.kappa,
                rows: blk.rows,
                const_part,
                terms,
                onto: false,
            });
        }
        debug_assert!(lens[side] <= 1usize << lay.mu);
    }

    // Side 2 (`count`) is pure base-field `F64` (`c1 == 0`)!
    let count_is_base = blocks
        .iter()
        .filter(|b| b.side == 2)
        .all(|b| b.const_part.c1 == 0 && b.terms.iter().all(|&(_, c)| c.c1 == 0));

    // When AVX-512 is active and trees are large (`lens[0] >= 4096`), pack BOTH level-0 `values`
    // AND level-2 `fours` directly into pre-transposed THP `Group` / `BaseGroup` layout (single
    // transpose in `leaf.rs`, ZERO `V128::load_runs` / `transpose8` across 568 MiB in `layer=2`
    // AND 142 MiB in `layer=4`!).
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    if lens[0] >= 4096 {
        const CHUNK_G: usize = 1 << 10;
        const CHUNKED_G: usize = 8; // 256 rows = 4 leaf Groups = 1 fours Group
        let mut ext_groups: [Vec<MaybeUninit<gkr::Group>>; 2] = [
            leanvm_cpu_turbo::huge::uninit_huge_vec(lens[0].div_ceil(64)),
            leanvm_cpu_turbo::huge::uninit_huge_vec(lens[1].div_ceil(64)),
        ];
        let mut ext_fours_g: [Vec<MaybeUninit<gkr::Group>>; 2] = [
            leanvm_cpu_turbo::huge::uninit_huge_vec(lens[0].div_ceil(4).div_ceil(64)),
            leanvm_cpu_turbo::huge::uninit_huge_vec(lens[1].div_ceil(4).div_ceil(64)),
        ];
        let mut ext_sixteens: [Vec<MaybeUninit<F128>>; 2] =
            [gkr::level(lens[0].div_ceil(16)), gkr::level(lens[1].div_ceil(16))];

        let mut c_groups_b = if count_is_base {
            leanvm_cpu_turbo::huge::uninit_huge_vec::<gkr::BaseGroup>(lens[2].div_ceil(64))
        } else {
            Vec::new()
        };
        let mut c_fours_bg = if count_is_base {
            leanvm_cpu_turbo::huge::uninit_huge_vec::<gkr::BaseGroup>(lens[2].div_ceil(4).div_ceil(64))
        } else {
            Vec::new()
        };
        let mut c_sixteens_b = if count_is_base { gkr::level_f64(lens[2].div_ceil(16)) } else { Vec::new() };
        let mut c_groups_e = if !count_is_base {
            leanvm_cpu_turbo::huge::uninit_huge_vec::<gkr::Group>(lens[2].div_ceil(64))
        } else {
            Vec::new()
        };
        let mut c_fours_eg = if !count_is_base {
            leanvm_cpu_turbo::huge::uninit_huge_vec::<gkr::Group>(lens[2].div_ceil(4).div_ceil(64))
        } else {
            Vec::new()
        };
        let mut c_sixteens_e = if !count_is_base { gkr::level(lens[2].div_ceil(16)) } else { Vec::new() };

        let stream_ext_0 = [0, 1].map(|s| lens[s] * 16 > STREAM_CUTOFF_BYTES);
        let stream_ext_1 = [0, 1].map(|s| lens[s].div_ceil(4) * 16 > STREAM_CUTOFF_BYTES);
        let stream_ext_2 = [0, 1].map(|s| lens[s].div_ceil(16) * 16 > STREAM_CUTOFF_BYTES);
        let stream_c_0 = lens[2] * if count_is_base { 8 } else { 16 } > STREAM_CUTOFF_BYTES;
        let stream_c_1 = lens[2].div_ceil(4) * if count_is_base { 8 } else { 16 } > STREAM_CUTOFF_BYTES;
        let stream_c_2 = lens[2].div_ceil(16) * if count_is_base { 8 } else { 16 } > STREAM_CUTOFF_BYTES;

        let mut shapes: Vec<(usize, usize)> = blocks
            .iter()
            .filter(|b| b.kappa >= CHUNKED_G)
            .map(|b| (b.kappa, b.rows))
            .collect();
        shapes.sort_unstable();
        shapes.dedup();

        let groups: Vec<(Vec<LeafBlock>, Vec<LeafBlock>)> = shapes
            .iter()
            .map(|&shape| {
                let mut ext_group: Vec<&LeafBlock> = blocks
                    .iter()
                    .filter(|b| (b.kappa, b.rows) == shape && !(count_is_base && b.side == 2))
                    .collect();
                let base_group: Vec<LeafBlock> = blocks
                    .iter()
                    .filter(|b| (b.kappa, b.rows) == shape && count_is_base && b.side == 2)
                    .cloned()
                    .collect();
                ext_group.sort_by_key(|b| b.offset);
                let mut filled = Vec::with_capacity(ext_group.len());
                if !ext_group.is_empty() {
                    filled.push(ext_group[0].clone());
                    for pair in ext_group.windows(2) {
                        let delta = pair[0].delta(pair[1]);
                        let cheaper = delta.terms.len() < pair[1].terms.len();
                        filled.push(if cheaper { delta } else { pair[1].clone() });
                    }
                }
                (filled, base_group)
            })
            .collect();

        let tasks: Vec<(usize, Range<usize>)> = shapes
            .iter()
            .zip(&groups)
            .enumerate()
            .flat_map(|(g, (&(kappa, _), (ext_g, base_g)))| {
                let height = 1usize << kappa;
                let count = (ext_g.len() + base_g.len()).max(1);
                let rows = (TASK_LEAVES / count).next_power_of_two().clamp(256, height);
                (0..height).step_by(rows).map(move |z| (g, z..z + rows))
            })
            .collect();

        let ext_g_ptrs = [
            parallel::SendPtr(ext_groups[0].as_mut_ptr()),
            parallel::SendPtr(ext_groups[1].as_mut_ptr()),
        ];
        let ext_fg_ptrs = [
            parallel::SendPtr(ext_fours_g[0].as_mut_ptr()),
            parallel::SendPtr(ext_fours_g[1].as_mut_ptr()),
        ];
        let ext_s_ptrs = [
            parallel::SendPtr(ext_sixteens[0].as_mut_ptr()),
            parallel::SendPtr(ext_sixteens[1].as_mut_ptr()),
        ];
        let c_gb_ptr = parallel::SendPtr(c_groups_b.as_mut_ptr());
        let c_fbg_ptr = parallel::SendPtr(c_fours_bg.as_mut_ptr());
        let c_sb_ptr = parallel::SendPtr(c_sixteens_b.as_mut_ptr());
        let c_ge_ptr = parallel::SendPtr(c_groups_e.as_mut_ptr());
        let c_feg_ptr = parallel::SendPtr(c_fours_eg.as_mut_ptr());
        let c_se_ptr = parallel::SendPtr(c_sixteens_e.as_mut_ptr());

        parallel::for_each(tasks.len(), |task| {
            let (group, ref rows) = tasks[task];
            let (ref ext_g, ref base_g) = groups[group];
            let mut stage = [MaybeUninit::<F128>::uninit(); CHUNK_G];
            let mut stage4 = [MaybeUninit::<F128>::uninit(); CHUNK_G / 4];
            let mut stage16 = [MaybeUninit::<F128>::uninit(); CHUNK_G / 16];
            let mut stage_b = [MaybeUninit::<F64>::uninit(); CHUNK_G];
            let mut stage4_b = [MaybeUninit::<F64>::uninit(); CHUNK_G / 4];
            let mut stage16_b = [MaybeUninit::<F64>::uninit(); CHUNK_G / 16];
            let stream = primitives::stream::Stream::new();
            for z0 in rows.clone().step_by(CHUNK_G) {
                let len = CHUNK_G.min(rows.len());
                let (leaves, fours, sixteens) = (
                    &mut stage[..len],
                    &mut stage4[..len / 4],
                    &mut stage16[..len / 16],
                );
                for blk in ext_g {
                    let leaves = unsafe { blk.fill(z0, leaves, cols) };
                    let live = blk.rows.saturating_sub(z0).next_multiple_of(256).min(len);
                    let at = blk.offset + z0;
                    debug_assert_eq!(at % 256, 0);
                    let (p0, p1, p2, s0, s1, s2) = if blk.side < 2 {
                        (
                            ext_g_ptrs[blk.side],
                            ext_fg_ptrs[blk.side],
                            ext_s_ptrs[blk.side],
                            stream_ext_0[blk.side],
                            stream_ext_1[blk.side],
                            stream_ext_2[blk.side],
                        )
                    } else {
                        (c_ge_ptr, c_feg_ptr, c_se_ptr, stream_c_0, stream_c_1, stream_c_2)
                    };
                    // Stream BOTH `values` AND `fours` `Group`s straight from registers (0 extra transpose!).
                    let live_fours = gkr::pack_and_products_into(
                        &leaves[..live],
                        unsafe { p0.slice(at / 64, live / 64) },
                        &mut fours[..live / 4],
                        s0.then_some(&stream),
                    );
                    gkr::pack_and_products_into(
                        live_fours,
                        unsafe { p1.slice(at / 256, live / 256) },
                        &mut sixteens[..live / 16],
                        s1.then_some(&stream),
                    );
                    // Initialize any trailing padded groups to identity `1` so `assume_init_vec` has ZERO UB!
                    if live < len {
                        let ones_g = gkr::ones_group();
                        let rem_g0 = (len - live) / 64;
                        let rem_g1 = (len - live) / 256;
                        unsafe {
                            let d0 = p0.slice(at / 64 + live / 64, rem_g0);
                            if s0 {
                                for slot in d0.iter_mut() {
                                    stream.copy_lines(slot.as_mut_ptr(), &ones_g);
                                }
                            } else {
                                d0.fill(MaybeUninit::new(ones_g));
                            }
                            let d1 = p1.slice(at / 256 + live / 256, rem_g1);
                            if s1 {
                                for slot in d1.iter_mut() {
                                    stream.copy_lines(slot.as_mut_ptr(), &ones_g);
                                }
                            } else {
                                d1.fill(MaybeUninit::new(ones_g));
                            }
                        }
                    }
                    sixteens[live / 16..].fill(MaybeUninit::new(F128::ONE));
                    unsafe {
                        let f16 = sixteens.assume_init_ref();
                        if s2 {
                            stream.copy(p2.slice(at / 16, len / 16), f16);
                        } else {
                            p2.slice(at / 16, len / 16).write_copy_of_slice(f16);
                        }
                    }
                }
                if !base_g.is_empty() {
                    let (leaves_b, fours_b, sixteens_b) = (
                        &mut stage_b[..len],
                        &mut stage4_b[..len / 4],
                        &mut stage16_b[..len / 16],
                    );
                    for blk in base_g {
                        let leaves_b = blk.fill_base(z0, leaves_b, cols);
                        let live = blk.rows.saturating_sub(z0).next_multiple_of(256).min(len);
                        let at = blk.offset + z0;
                        debug_assert_eq!(at % 256, 0);
                        let live_fours = gkr::pack_and_products_f64_into(
                            &leaves_b[..live],
                            unsafe { c_gb_ptr.slice(at / 64, live / 64) },
                            &mut fours_b[..live / 4],
                            stream_c_0.then_some(&stream),
                        );
                        gkr::pack_and_products_f64_into(
                            live_fours,
                            unsafe { c_fbg_ptr.slice(at / 256, live / 256) },
                            &mut sixteens_b[..live / 16],
                            stream_c_1.then_some(&stream),
                        );
                        if live < len {
                            let ones_bg = gkr::ones_base_group();
                            let rem_g0 = (len - live) / 64;
                            let rem_g1 = (len - live) / 256;
                            unsafe {
                                let d0 = c_gb_ptr.slice(at / 64 + live / 64, rem_g0);
                                if stream_c_0 {
                                    for slot in d0.iter_mut() {
                                        stream.copy_lines(slot.as_mut_ptr(), &ones_bg);
                                    }
                                } else {
                                    d0.fill(MaybeUninit::new(ones_bg));
                                }
                                let d1 = c_fbg_ptr.slice(at / 256 + live / 256, rem_g1);
                                if stream_c_1 {
                                    for slot in d1.iter_mut() {
                                        stream.copy_lines(slot.as_mut_ptr(), &ones_bg);
                                    }
                                } else {
                                    d1.fill(MaybeUninit::new(ones_bg));
                                }
                            }
                        }
                        sixteens_b[live / 16..].fill(MaybeUninit::new(F64::ONE));
                        unsafe {
                            let f16 = sixteens_b.assume_init_ref();
                            if stream_c_2 {
                                stream.copy(c_sb_ptr.slice(at / 16, len / 16), f16);
                            } else {
                                c_sb_ptr.slice(at / 16, len / 16).write_copy_of_slice(f16);
                            }
                        }
                    }
                }
            }
        });

        // Small tail blocks (`kappa < CHUNKED_G = 8`) for sides 0 and 1.
        for side in 0..2 {
            let mut tail = lens[side];
            for blk in blocks.iter().filter(|b| b.side == side && b.kappa < CHUNKED_G) {
                tail = tail.min(blk.offset);
            }
            if tail < lens[side] || sides[side].0.is_empty() {
                let tail_aligned = (tail / 256) * 256;
                assert_eq!(tail, tail_aligned, "descending stack_offsets aligns tail to 256");
                let rem = lens[side] - tail;
                let rem_g0_len = rem.max(1).next_multiple_of(64);
                let rem_padded = rem.max(1).next_multiple_of(256);
                let mut tmp: Vec<MaybeUninit<F128>> = vec![MaybeUninit::new(F128::ONE); rem_padded];
                for blk in blocks.iter().filter(|b| b.side == side && b.kappa < CHUNKED_G) {
                    let off = blk.offset - tail;
                    unsafe { blk.fill(0, &mut tmp[off..off + (1 << blk.kappa)], cols) };
                }
                let tmp = unsafe { primitives::assume_init_vec(tmp) };
                let mut tmp_fours = gkr::level(rem_padded / 4);
                gkr::pack_and_products_into(
                    &tmp[..rem_g0_len],
                    &mut ext_groups[side][tail / 64..],
                    &mut tmp_fours[..rem_g0_len / 4],
                    None,
                );
                tmp_fours[rem_g0_len / 4..].fill(MaybeUninit::new(F128::ONE));
                let tmp_fours_init = unsafe { tmp_fours.assume_init_ref() };
                let mut tmp_sixteens = gkr::level(rem_padded / 16);
                gkr::pack_and_products_into(
                    tmp_fours_init,
                    &mut ext_fours_g[side][tail / 256..],
                    &mut tmp_sixteens,
                    None,
                );
                let rem_fours = rem.div_ceil(4);
                padded_products(&tmp_fours_init[..rem_fours], &mut ext_sixteens[side][tail / 16..]);
            }
        }

        // Small tail blocks (`kappa < CHUNKED_G = 8`) for side 2.
        {
            let mut tail = lens[2];
            for blk in blocks.iter().filter(|b| b.side == 2 && b.kappa < CHUNKED_G) {
                tail = tail.min(blk.offset);
            }
            if tail < lens[2] || sides[2].0.is_empty() {
                let tail_aligned = (tail / 256) * 256;
                assert_eq!(tail, tail_aligned, "descending stack_offsets aligns tail to 256");
                let rem = lens[2] - tail;
                let rem_g0_len = rem.max(1).next_multiple_of(64);
                let rem_padded = rem.max(1).next_multiple_of(256);
                if count_is_base {
                    let mut tmp: Vec<MaybeUninit<F64>> = vec![MaybeUninit::new(F64::ONE); rem_padded];
                    for blk in blocks.iter().filter(|b| b.side == 2 && b.kappa < CHUNKED_G) {
                        let off = blk.offset - tail;
                        blk.fill_base(0, &mut tmp[off..off + (1 << blk.kappa)], cols);
                    }
                    let tmp = unsafe { primitives::assume_init_vec(tmp) };
                    let mut tmp_fours = gkr::level_f64(rem_padded / 4);
                    gkr::pack_and_products_f64_into(
                        &tmp[..rem_g0_len],
                        &mut c_groups_b[tail / 64..],
                        &mut tmp_fours[..rem_g0_len / 4],
                        None,
                    );
                    tmp_fours[rem_g0_len / 4..].fill(MaybeUninit::new(F64::ONE));
                    let tmp_fours_init = unsafe { tmp_fours.assume_init_ref() };
                    let mut tmp_sixteens = gkr::level_f64(rem_padded / 16);
                    gkr::pack_and_products_f64_into(
                        tmp_fours_init,
                        &mut c_fours_bg[tail / 256..],
                        &mut tmp_sixteens,
                        None,
                    );
                    let rem_fours = rem.div_ceil(4);
                    padded_products_f64(&tmp_fours_init[..rem_fours], &mut c_sixteens_b[tail / 16..]);
                } else {
                    let mut tmp: Vec<MaybeUninit<F128>> = vec![MaybeUninit::new(F128::ONE); rem_padded];
                    for blk in blocks.iter().filter(|b| b.side == 2 && b.kappa < CHUNKED_G) {
                        let off = blk.offset - tail;
                        unsafe { blk.fill(0, &mut tmp[off..off + (1 << blk.kappa)], cols) };
                    }
                    let tmp = unsafe { primitives::assume_init_vec(tmp) };
                    let mut tmp_fours = gkr::level(rem_padded / 4);
                    gkr::pack_and_products_into(
                        &tmp[..rem_g0_len],
                        &mut c_groups_e[tail / 64..],
                        &mut tmp_fours[..rem_g0_len / 4],
                        None,
                    );
                    tmp_fours[rem_g0_len / 4..].fill(MaybeUninit::new(F128::ONE));
                    let tmp_fours_init = unsafe { tmp_fours.assume_init_ref() };
                    let mut tmp_sixteens = gkr::level(rem_padded / 16);
                    gkr::pack_and_products_into(
                        tmp_fours_init,
                        &mut c_fours_eg[tail / 256..],
                        &mut tmp_sixteens,
                        None,
                    );
                    let rem_fours = rem.div_ceil(4);
                    padded_products(&tmp_fours_init[..rem_fours], &mut c_sixteens_e[tail / 16..]);
                }
            }
        }

        let make_ones = |side: usize| {
            let mut ones: Vec<_> = blocks
                .iter()
                .filter(|blk| blk.side == side && blk.kappa >= CHUNKED_G && blk.rows < 1 << blk.kappa)
                .map(|blk| blk.offset + blk.rows..blk.offset + (1 << blk.kappa))
                .collect();
            ones.sort_unstable_by_key(|r| r.start);
            ones
        };

        let [g0, g1] = ext_groups;
        let [f0, f1] = ext_fours_g;
        let [s0, s1] = ext_sixteens;
        let l0 = gkr::Leaves {
            values: LevelData::ExtGroups(unsafe { primitives::assume_init_vec(g0) }, lens[0]),
            fours: LevelData::ExtGroups(unsafe { primitives::assume_init_vec(f0) }, lens[0].div_ceil(4)),
            sixteens: LevelData::Ext(unsafe { primitives::assume_init_vec(s0) }),
            ones: make_ones(0),
        };
        let l1 = gkr::Leaves {
            values: LevelData::ExtGroups(unsafe { primitives::assume_init_vec(g1) }, lens[1]),
            fours: LevelData::ExtGroups(unsafe { primitives::assume_init_vec(f1) }, lens[1].div_ceil(4)),
            sixteens: LevelData::Ext(unsafe { primitives::assume_init_vec(s1) }),
            ones: make_ones(1),
        };
        let l2 = if count_is_base {
            gkr::Leaves {
                values: LevelData::BaseGroups(unsafe { primitives::assume_init_vec(c_groups_b) }, lens[2]),
                fours: LevelData::BaseGroups(unsafe { primitives::assume_init_vec(c_fours_bg) }, lens[2].div_ceil(4)),
                sixteens: LevelData::Base(unsafe { primitives::assume_init_vec(c_sixteens_b) }),
                ones: make_ones(2),
            }
        } else {
            gkr::Leaves {
                values: LevelData::ExtGroups(unsafe { primitives::assume_init_vec(c_groups_e) }, lens[2]),
                fours: LevelData::ExtGroups(unsafe { primitives::assume_init_vec(c_fours_eg) }, lens[2].div_ceil(4)),
                sixteens: LevelData::Ext(unsafe { primitives::assume_init_vec(c_sixteens_e) }),
                ones: make_ones(2),
            }
        };
        return [l0, l1, l2];
    }

    let mut ext_values: [Vec<MaybeUninit<F128>>; 2] = [gkr::level(lens[0]), gkr::level(lens[1])];
    let mut ext_fours: [Vec<MaybeUninit<F128>>; 2] = [gkr::level(lens[0].div_ceil(4)), gkr::level(lens[1].div_ceil(4))];
    let mut ext_sixteens: [Vec<MaybeUninit<F128>>; 2] =
        [gkr::level(lens[0].div_ceil(16)), gkr::level(lens[1].div_ceil(16))];

    // Count tree (side 2): pure `F64` when `count_is_base`, else `F128`.
    let mut c_values_b = if count_is_base { gkr::level_f64(lens[2]) } else { Vec::new() };
    let mut c_fours_b = if count_is_base { gkr::level_f64(lens[2].div_ceil(4)) } else { Vec::new() };
    let mut c_sixteens_b = if count_is_base { gkr::level_f64(lens[2].div_ceil(16)) } else { Vec::new() };
    let mut c_values_e = if !count_is_base { gkr::level(lens[2]) } else { Vec::new() };
    let mut c_fours_e = if !count_is_base { gkr::level(lens[2].div_ceil(4)) } else { Vec::new() };
    let mut c_sixteens_e = if !count_is_base { gkr::level(lens[2].div_ceil(16)) } else { Vec::new() };

    let stream_ext_0 = [0, 1].map(|s| lens[s] * 16 > STREAM_CUTOFF_BYTES);
    let stream_ext_1 = [0, 1].map(|s| lens[s].div_ceil(4) * 16 > STREAM_CUTOFF_BYTES);
    let stream_ext_2 = [0, 1].map(|s| lens[s].div_ceil(16) * 16 > STREAM_CUTOFF_BYTES);
    let stream_c_0 = lens[2] * if count_is_base { 8 } else { 16 } > STREAM_CUTOFF_BYTES;
    let stream_c_1 = lens[2].div_ceil(4) * if count_is_base { 8 } else { 16 } > STREAM_CUTOFF_BYTES;
    let stream_c_2 = lens[2].div_ceil(16) * if count_is_base { 8 } else { 16 } > STREAM_CUTOFF_BYTES;

    let mut shapes: Vec<(usize, usize)> = blocks
        .iter()
        .filter(|b| b.kappa >= CHUNKED)
        .map(|b| (b.kappa, b.rows))
        .collect();
    shapes.sort_unstable();
    shapes.dedup();

    // Group push/pull (and non-base count) for delta optimization, plus base count blocks in the SAME shape
    // so they share L1-hot column reads!
    let groups: Vec<(Vec<LeafBlock>, Vec<LeafBlock>)> = shapes
        .iter()
        .map(|&shape| {
            let mut ext_group: Vec<&LeafBlock> = blocks
                .iter()
                .filter(|b| (b.kappa, b.rows) == shape && !(count_is_base && b.side == 2))
                .collect();
            let base_group: Vec<LeafBlock> = blocks
                .iter()
                .filter(|b| (b.kappa, b.rows) == shape && count_is_base && b.side == 2)
                .cloned()
                .collect();
            ext_group.sort_by_key(|b| b.offset);
            let mut filled = Vec::with_capacity(ext_group.len());
            if !ext_group.is_empty() {
                filled.push(ext_group[0].clone());
                for pair in ext_group.windows(2) {
                    let delta = pair[0].delta(pair[1]);
                    let cheaper = delta.terms.len() < pair[1].terms.len();
                    filled.push(if cheaper { delta } else { pair[1].clone() });
                }
            }
            (filled, base_group)
        })
        .collect();

    let tasks: Vec<(usize, Range<usize>)> = shapes
        .iter()
        .zip(&groups)
        .enumerate()
        .flat_map(|(g, (&(kappa, _), (ext_g, base_g)))| {
            let height = 1usize << kappa;
            let count = (ext_g.len() + base_g.len()).max(1);
            let rows = (TASK_LEAVES / count).next_power_of_two().clamp(16, height);
            (0..height).step_by(rows).map(move |z| (g, z..z + rows))
        })
        .collect();

    let ext_ptrs = [
        [parallel::SendPtr(ext_values[0].as_mut_ptr()), parallel::SendPtr(ext_values[1].as_mut_ptr())],
        [parallel::SendPtr(ext_fours[0].as_mut_ptr()), parallel::SendPtr(ext_fours[1].as_mut_ptr())],
        [parallel::SendPtr(ext_sixteens[0].as_mut_ptr()), parallel::SendPtr(ext_sixteens[1].as_mut_ptr())],
    ];
    let c_ptrs_b = [
        parallel::SendPtr(c_values_b.as_mut_ptr()),
        parallel::SendPtr(c_fours_b.as_mut_ptr()),
        parallel::SendPtr(c_sixteens_b.as_mut_ptr()),
    ];
    let c_ptrs_e = [
        parallel::SendPtr(c_values_e.as_mut_ptr()),
        parallel::SendPtr(c_fours_e.as_mut_ptr()),
        parallel::SendPtr(c_sixteens_e.as_mut_ptr()),
    ];

    parallel::for_each(tasks.len(), |task| {
        let (group, ref rows) = tasks[task];
        let (ref ext_g, ref base_g) = groups[group];
        let mut stage = [MaybeUninit::<F128>::uninit(); CHUNK];
        let mut stage4 = [MaybeUninit::<F128>::uninit(); CHUNK / 4];
        let mut stage16 = [MaybeUninit::<F128>::uninit(); CHUNK / 16];
        let mut stage_b = [MaybeUninit::<F64>::uninit(); CHUNK];
        let mut stage4_b = [MaybeUninit::<F64>::uninit(); CHUNK / 4];
        let mut stage16_b = [MaybeUninit::<F64>::uninit(); CHUNK / 16];
        let stream = primitives::stream::Stream::new();
        for z0 in rows.clone().step_by(CHUNK) {
            let len = CHUNK.min(rows.len());
            let (leaves, fours, sixteens) = (&mut stage[..len], &mut stage4[..len / 4], &mut stage16[..len / 16]);
            for blk in ext_g {
                let leaves = unsafe { blk.fill(z0, leaves, cols) };
                let live = if gkr::SKIP_IDENTITY {
                    blk.rows.saturating_sub(z0).next_multiple_of(16).min(len)
                } else {
                    len
                };
                let live_fours = gkr::products_into(&leaves[..live], &mut fours[..live / 4]);
                gkr::products_into(live_fours, &mut sixteens[..live / 16]);
                fours[live / 4..].fill(MaybeUninit::new(F128::ONE));
                sixteens[live / 16..].fill(MaybeUninit::new(F128::ONE));
                let at = blk.offset + z0;
                let (p0, p1, p2, s0, s1, s2) = if blk.side < 2 {
                    (
                        ext_ptrs[0][blk.side],
                        ext_ptrs[1][blk.side],
                        ext_ptrs[2][blk.side],
                        stream_ext_0[blk.side],
                        stream_ext_1[blk.side],
                        stream_ext_2[blk.side],
                    )
                } else {
                    (c_ptrs_e[0], c_ptrs_e[1], c_ptrs_e[2], stream_c_0, stream_c_1, stream_c_2)
                };
                unsafe {
                    if s0 {
                        stream.copy(p0.slice(at, len), leaves);
                    } else {
                        p0.slice(at, len).write_copy_of_slice(leaves);
                    }
                    let f4 = fours.assume_init_ref();
                    if s1 {
                        stream.copy(p1.slice(at / 4, len / 4), f4);
                    } else {
                        p1.slice(at / 4, len / 4).write_copy_of_slice(f4);
                    }
                    let f16 = sixteens.assume_init_ref();
                    if s2 {
                        stream.copy(p2.slice(at / 16, len / 16), f16);
                    } else {
                        p2.slice(at / 16, len / 16).write_copy_of_slice(f16);
                    }
                }
            }
            if !base_g.is_empty() {
                let (leaves_b, fours_b, sixteens_b) =
                    (&mut stage_b[..len], &mut stage4_b[..len / 4], &mut stage16_b[..len / 16]);
                for blk in base_g {
                    let leaves_b = blk.fill_base(z0, leaves_b, cols);
                    let live = if gkr::SKIP_IDENTITY {
                        blk.rows.saturating_sub(z0).next_multiple_of(16).min(len)
                    } else {
                        len
                    };
                    let live_fours = gkr::products_f64_into(&leaves_b[..live], &mut fours_b[..live / 4]);
                    gkr::products_f64_into(live_fours, &mut sixteens_b[..live / 16]);
                    fours_b[live / 4..].fill(MaybeUninit::new(F64::ONE));
                    sixteens_b[live / 16..].fill(MaybeUninit::new(F64::ONE));
                    let at = blk.offset + z0;
                    unsafe {
                        if stream_c_0 {
                            stream.copy(c_ptrs_b[0].slice(at, len), leaves_b);
                        } else {
                            c_ptrs_b[0].slice(at, len).write_copy_of_slice(leaves_b);
                        }
                        let f4 = fours_b.assume_init_ref();
                        if stream_c_1 {
                            stream.copy(c_ptrs_b[1].slice(at / 4, len / 4), f4);
                        } else {
                            c_ptrs_b[1].slice(at / 4, len / 4).write_copy_of_slice(f4);
                        }
                        let f16 = sixteens_b.assume_init_ref();
                        if stream_c_2 {
                            stream.copy(c_ptrs_b[2].slice(at / 16, len / 16), f16);
                        } else {
                            c_ptrs_b[2].slice(at / 16, len / 16).write_copy_of_slice(f16);
                        }
                    }
                }
            }
        }
    });

    // Small blocks (`kappa < CHUNKED`) for sides 0 and 1.
    for side in 0..2 {
        let mut tail = lens[side];
        for blk in blocks.iter().filter(|b| b.side == side && b.kappa < CHUNKED) {
            unsafe { blk.fill(0, &mut ext_values[side][blk.offset..blk.offset + (1 << blk.kappa)], cols) };
            tail = tail.min(blk.offset);
        }
        if sides[side].0.is_empty() {
            ext_values[side][0].write(F128::ONE);
        }
        let v = unsafe { ext_values[side].assume_init_ref() };
        let fours = padded_products(&v[tail..], &mut ext_fours[side][tail / 4..]);
        padded_products(fours, &mut ext_sixteens[side][tail / 16..]);
    }

    // Small blocks (`kappa < CHUNKED`) for side 2.
    {
        let mut tail = lens[2];
        if count_is_base {
            for blk in blocks.iter().filter(|b| b.side == 2 && b.kappa < CHUNKED) {
                blk.fill_base(0, &mut c_values_b[blk.offset..blk.offset + (1 << blk.kappa)], cols);
                tail = tail.min(blk.offset);
            }
            if sides[2].0.is_empty() {
                c_values_b[0].write(F64::ONE);
            }
            let v = unsafe { c_values_b.assume_init_ref() };
            let fours = padded_products_f64(&v[tail..], &mut c_fours_b[tail / 4..]);
            padded_products_f64(fours, &mut c_sixteens_b[tail / 16..]);
        } else {
            for blk in blocks.iter().filter(|b| b.side == 2 && b.kappa < CHUNKED) {
                unsafe { blk.fill(0, &mut c_values_e[blk.offset..blk.offset + (1 << blk.kappa)], cols) };
                tail = tail.min(blk.offset);
            }
            if sides[2].0.is_empty() {
                c_values_e[0].write(F128::ONE);
            }
            let v = unsafe { c_values_e.assume_init_ref() };
            let fours = padded_products(&v[tail..], &mut c_fours_e[tail / 4..]);
            padded_products(fours, &mut c_sixteens_e[tail / 16..]);
        }
    }

    let make_ones = |side: usize| {
        let mut ones: Vec<_> = blocks
            .iter()
            .filter(|blk| blk.side == side && blk.kappa >= CHUNKED && blk.rows < 1 << blk.kappa)
            .map(|blk| blk.offset + blk.rows..blk.offset + (1 << blk.kappa))
            .collect();
        ones.sort_unstable_by_key(|r| r.start);
        ones
    };

    let [v0, v1] = ext_values;
    let [f0, f1] = ext_fours;
    let [s0, s1] = ext_sixteens;
    let l0 = gkr::Leaves {
        values: LevelData::Ext(unsafe { primitives::assume_init_vec(v0) }),
        fours: LevelData::Ext(unsafe { primitives::assume_init_vec(f0) }),
        sixteens: LevelData::Ext(unsafe { primitives::assume_init_vec(s0) }),
        ones: make_ones(0),
    };
    let l1 = gkr::Leaves {
        values: LevelData::Ext(unsafe { primitives::assume_init_vec(v1) }),
        fours: LevelData::Ext(unsafe { primitives::assume_init_vec(f1) }),
        sixteens: LevelData::Ext(unsafe { primitives::assume_init_vec(s1) }),
        ones: make_ones(1),
    };
    let l2 = if count_is_base {
        gkr::Leaves {
            values: LevelData::Base(unsafe { primitives::assume_init_vec(c_values_b) }),
            fours: LevelData::Base(unsafe { primitives::assume_init_vec(c_fours_b) }),
            sixteens: LevelData::Base(unsafe { primitives::assume_init_vec(c_sixteens_b) }),
            ones: make_ones(2),
        }
    } else {
        gkr::Leaves {
            values: LevelData::Ext(unsafe { primitives::assume_init_vec(c_values_e) }),
            fours: LevelData::Ext(unsafe { primitives::assume_init_vec(c_fours_e) }),
            sixteens: LevelData::Ext(unsafe { primitives::assume_init_vec(c_sixteens_e) }),
            ones: make_ones(2),
        }
    };
    [l0, l1, l2]
}

#[derive(Clone, Debug)]
pub struct BusForm {
    pub coeffs: Vec<F128>,
    pub(crate) prods: Vec<(usize, usize, F128)>,
    pub constant: F128,
}

impl BusForm {
    pub(crate) fn new(n_cols: usize) -> Self {
        Self {
            coeffs: vec![F128::ZERO; n_cols],
            prods: Vec::new(),
            constant: F128::ZERO,
        }
    }

    pub fn scaled(&self, w: F128) -> Self {
        Self {
            coeffs: self.coeffs.iter().map(|&c| c * w).collect(),
            prods: self.prods.iter().map(|&(a, b, c)| (a, b, c * w)).collect(),
            constant: self.constant * w,
        }
    }

    pub fn sum(forms: impl IntoIterator<Item = Self>) -> Self {
        let mut forms = forms.into_iter();
        let mut out = forms.next().expect("a table has at least one bus form");
        for form in forms {
            assert_eq!(out.coeffs.len(), form.coeffs.len(), "forms over the same columns");
            for (slot, c) in out.coeffs.iter_mut().zip(form.coeffs) {
                *slot += c;
            }
            out.constant += form.constant;
            out.prods.extend(form.prods);
        }
        out
    }

    #[cfg(test)]
    pub(crate) fn eval(&self, evals: &[F128], quadratic: bool) -> F128 {
        let linear = if quadratic { F128::ZERO } else { self.linear(evals) };
        self.prods
            .iter()
            .fold(linear, |acc, &(a, b, c)| acc + evals[a] * evals[b] * c)
    }

    #[cfg(test)]
    fn linear(&self, evals: &[F128]) -> F128 {
        self.coeffs
            .iter()
            .zip(evals)
            .fold(self.constant, |acc, (&w, &v)| acc + w * v)
    }
}

fn accumulate_form(c: &Coord, w: F128, base: usize, form: &mut BusForm) {
    match c {
        Coord::Const(v) => form.constant += w.mul_base(*v),
        Coord::Col(i) => form.coeffs[*i - base] += w,
        Coord::GCol(i, k) => form.coeffs[*i - base] += w.mul_base(g_pow(*k as usize)),
        Coord::Prod(i, j, k) => form.prods.push((*i - base, *j - base, w.mul_base(g_pow(*k as usize)))),
        Coord::Sum(cs) => {
            for c in cs {
                accumulate_form(c, w, base, form);
            }
        }
        Coord::Index | Coord::Public(_) => {
            unreachable!("a table's bus block carries no virtual coordinate")
        }
    }
}

fn known_claim(claims: &[ColumnClaim], col: usize, point: &[F128]) -> bool {
    claims.iter().any(|c| c.col == col && c.point == point)
}

fn decompose_prove(
    blocks: &[Block],
    lay: &Layout,
    cols: &[&[F64]],
    zeta: &[F128],
    w: &[F128],
    beta: F128,
    owners: &[Option<(usize, usize)>],
    forms: &mut [BusForm],
    claims: &mut Vec<ColumnClaim>,
    ps: &mut ProverState,
) {
    assert_eq!(zeta.len(), lay.mu);
    let mut jobs: Vec<(usize, usize)> = Vec::new();
    for (b, blk) in blocks.iter().enumerate() {
        let kappa = blk.kappa;
        if let Some((t, base)) = owners[b] {
            let sel = lay.offsets[b] >> kappa;
            let sel_bits: Vec<F128> = (0..(lay.mu - kappa))
                .map(|k| F128::new(((sel >> k) & 1) as u64, 0))
                .collect();
            let eq_hi = eq_eval(&sel_bits, &zeta[kappa..]);
            let form = &mut forms[t];
            form.constant += eq_hi * beta;
            for (i, c) in blk.coords.iter().enumerate() {
                accumulate_form(c, eq_hi * w[i], base, form);
            }
            continue;
        }
        for c in &blk.coords {
            if let Coord::Col(i) | Coord::GCol(i, _) = c
                && !known_claim(claims, *i, &zeta[..kappa])
                && !jobs.contains(&(*i, kappa))
            {
                jobs.push((*i, kappa));
            }
        }
    }
    for (col, kappa) in jobs {
        let point = &zeta[..kappa];
        let value = mle_eval_par(cols[col], point);
        ps.add_scalar(value);
        claims.push(ColumnClaim {
            col,
            point: point.to_vec(),
            value,
        });
    }
}

fn sides<'a>(
    blocks: [&'a [Block]; N_BUS_TREES],
    lays: [&'a Layout; N_BUS_TREES],
    w: &'a [F128],
    count_w: &'a [F128],
    beta: F128,
) -> [(&'a [Block], &'a Layout, &'a [F128], F128); N_BUS_TREES] {
    [
        (blocks[0], lays[0], w, beta),
        (blocks[1], lays[1], w, beta),
        (blocks[2], lays[2], count_w, F128::ZERO),
    ]
}

fn prove_bytecode_share(push: &[Block], zeta: &[F128], w: &[F128], public: &[&[F64]], ps: &mut ProverState) {
    let block = push
        .iter()
        .find(|blk| blk.coords.iter().any(|c| matches!(c, Coord::Public(_))))
        .expect("the push side seeds the bytecode");
    let zeta_lo = &zeta[..block.kappa];
    let mut slots: Vec<F128> = (0..1 << BUS_BITS)
        .map(|x| match block.coords.get(x) {
            Some(Coord::Public(s)) => mle_eval_par(public[*s], zeta_lo),
            _ => F128::ZERO,
        })
        .collect();
    let mut weights = w.to_vec();
    ps.add_scalar(weights.iter().zip(&slots).map(|(&a, &p)| a * p).sum());
    for _ in 0..BUS_BITS {
        let pairs = || weights.as_chunks::<2>().0.iter().zip(slots.as_chunks::<2>().0);
        let c0: F128 = pairs().map(|(a, p)| a[0] * p[0]).sum();
        let c2: F128 = pairs().map(|(a, p)| (a[0] + a[1]) * (p[0] + p[1])).sum();
        let c1: F128 = pairs().map(|(a, p)| a[0] * (p[0] + p[1]) + (a[0] + a[1]) * p[0]).sum();
        ps.add_round_poly(&[c0, c1, c2], false);
        let r = ps.sample();
        let fold = |v: &[F128]| -> Vec<F128> { v.as_chunks::<2>().0.iter().map(|h| interp(h[0], h[1], r)).collect() };
        (weights, slots) = (fold(&weights), fold(&slots));
    }
    ps.add_scalar(slots[0]);
}

pub(crate) struct BusProof {
    pub claims: Vec<ColumnClaim>,
    pub point: Vec<F128>,
    pub forms: [Vec<BusForm>; N_BUS_TREES],
}

pub(crate) fn prove_balance(
    push: &[Block],
    pull: &[Block],
    count: &[Block],
    cols: &[&[F64]],
    stacked_bytecode: &[u64],
    owners: &[Vec<Option<(usize, usize)>>; 3],
    tables: &[(usize, usize)],
    ps: &mut ProverState,
) -> BusProof {
    let public: Vec<&[F64]> = cast_slice(stacked_bytecode)
        .chunks_exact(stacked_bytecode.len() >> BUS_BITS)
        .collect();
    let push_lay = layout(push);
    let pull_lay = layout(pull);
    let mut count_lay = layout(count);
    check_bus_shape(push, pull, &push_lay, &pull_lay, &count_lay);
    let bits = verifier::bus_grinding_bits(push_lay.mu);
    tracing::info_span!("Bus grind", mu = push_lay.mu, bits).in_scope(|| ps.grind(bits));
    let w = ps.sample_vec(1 << BUS_BITS);
    let beta = ps.sample();
    let count_w = count_weights();
    count_lay.mu = push_lay.mu;
    let blocks = [push, pull, count];
    let lays = [&push_lay, &pull_lay, &count_lay];
    let sides = sides(blocks, lays, &w, &count_w, beta);
    let leaves = crate::stage!("Bus leaves", || build_leaves(sides, cols, &public));
    let bus_gkr = crate::stage!("Bus GKR", || gkr::prove_products(leaves, ps));

    let mut claims: Vec<ColumnClaim> = Vec::new();
    let mut forms = std::array::from_fn(|_| tables.iter().map(|&(_, n)| BusForm::new(n)).collect::<Vec<_>>());
    crate::stage!("Bus decompose", || {
        for (s, &(blocks, lay, a, g)) in sides.iter().enumerate() {
            decompose_prove(
                blocks,
                lay,
                cols,
                &bus_gkr.point,
                a,
                g,
                &owners[s],
                &mut forms[s],
                &mut claims,
                ps,
            );
        }
        prove_bytecode_share(push, &bus_gkr.point, &w, &public, ps);
    });

    BusProof {
        claims,
        point: bus_gkr.point,
        forms,
    }
}
