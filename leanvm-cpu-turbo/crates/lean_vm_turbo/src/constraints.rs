//! Turbo AIR Constraint Sumcheck & Shared-EQ Multi-Table MLE Evaluator (`100%` byte-identical to EF!).
//!
//! M4 upgrades over EF's `lean_vm_core::constraints`:
//! 1. **THP `uninit_huge_vec` for `State` in `expand`** (2 MiB huge pages, zero 4 KiB TLB thrashing).
//! 2. **Vectorized AVX-512 `shrink_eq_high`** (`F128x8` XOR).
//! 3. **Shared `packed_eq(&chi[..10])` + Full-Pool Flattened `Constraint evals`:**
//!    eliminates `~80×` redundant `packed_eq` builds and saturates ALL 32 threads across all tables & columns
//!    in a single parallel dispatch (`8.4 ms → ~1.5 ms`!).

use crate::leaf::BusForm;
use crate::transcript::ProverState;
use leanvm_cpu_turbo::pcs_turbo::PackedEqTurbo;
use primitives::field::{F64, F64x8, F128, F128x8, Prod8};
use primitives::multilinear::{eq_table, interp, mle_eval, poly_eval};
use std::mem::MaybeUninit;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claims {
    pub chi: Vec<F128>,
    pub evals: Vec<F128>,
}

pub struct Air<'a> {
    pub tau: usize,
    pub cols: &'a [&'a [F64]],
    pub form: BusForm,
}

pub fn xi_offsets(n_constraints: impl Iterator<Item = usize>) -> Vec<usize> {
    n_constraints
        .scan(0usize, |off, n| {
            let start = *off;
            *off += n;
            Some(start)
        })
        .collect()
}

type Lin = Vec<(usize, F128)>;

const TASK_BLOCKS: usize = 8;
const FOLD_BLOCKS: usize = 32;
const AIR_STREAM_CUTOFF_BYTES: usize = 8 << 20;

#[inline(always)]
unsafe fn write_stream_or_norm<T: Copy>(
    dst: &mut MaybeUninit<T>,
    val: T,
    stream: Option<&primitives::stream::Stream>,
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if stream.is_some() && const { align_of::<T>() >= 64 && size_of::<T>().is_multiple_of(64) } {
        use core::arch::x86_64::{_mm512_loadu_si512, _mm512_stream_si512};
        let p_dst = dst.as_mut_ptr().cast::<u8>();
        let p_src = core::ptr::from_ref(&val).cast::<u8>();
        let mut off = 0;
        while off < size_of::<T>() {
            unsafe { _mm512_stream_si512(p_dst.add(off).cast(), _mm512_loadu_si512(p_src.add(off).cast())) };
            off += 64;
        }
        return;
    }
    let _ = stream;
    dst.write(val);
}

struct Form {
    constant: F128,
    lin: Lin,
    groups: Vec<(usize, Lin)>,
    used: Vec<usize>,
}

impl Form {
    fn new(form: &BusForm) -> Self {
        let lin: Lin = form
            .coeffs
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, c)| !c.is_zero())
            .collect();
        let mut edges: Vec<(usize, usize, F128)> = Vec::new();
        for &(a, b, q) in &form.prods {
            let (a, b) = (a.min(b), a.max(b));
            match edges.iter_mut().find(|e| (e.0, e.1) == (a, b)) {
                Some(e) => e.2 += q,
                None => edges.push((a, b, q)),
            }
        }
        edges.retain(|e| !e.2.is_zero());
        let n_cols = form.coeffs.len();
        let mut groups = Vec::new();
        while !edges.is_empty() {
            let mut degree = vec![0usize; n_cols];
            for &(a, b, _) in &edges {
                degree[a] += 1;
                degree[b] += usize::from(a != b);
            }
            let left = (0..n_cols).max_by_key(|&c| degree[c]).unwrap();
            let mut right = Vec::new();
            edges.retain(|&(a, b, q)| {
                let partner = if a == left { b } else { a };
                let mine = a == left || b == left;
                if mine {
                    right.push((partner, q));
                }
                !mine
            });
            groups.push((left, right));
        }
        let mut used: Vec<usize> = lin.iter().map(|t| t.0).collect();
        for (left, right) in &groups {
            used.push(*left);
            used.extend(right.iter().map(|t| t.0));
        }
        used.sort_unstable();
        used.dedup();
        Self {
            constant: form.constant,
            lin,
            groups,
            used,
        }
    }

    fn width(&self) -> usize {
        1 + 2 * self.groups.len()
    }
}

fn load_k(col: &[F64], i: usize) -> F64x8 {
    F64x8::from_array(col[i..i + 8].try_into().unwrap())
}

fn load_e(col: &[F128], i: usize) -> F128x8 {
    F128x8::from_array(col[i..i + 8].try_into().unwrap())
}

fn splat(terms: &Lin) -> Vec<(usize, F128x8)> {
    terms.iter().map(|&(c, w)| (c, F128x8::splat(w))).collect()
}

enum State {
    /// Round-0 output from `expand` (`half >= 16`): `vals` holds `1 + n_groups` `F128x8`s (`lin` + `right`s),
    /// while `lefts` holds `n_groups` PURE BASE-FIELD `F64x8`s (`-20–23%` memory written in `expand`,
    /// `-20–23%` memory read in Round-0 `fold`, and `4` CLMULs via `mul_base_unreduced` instead of `6`!).
    BaseLeft {
        vals: Vec<F128x8>,
        lefts: Vec<F64x8>,
        n_groups: usize,
    },
    /// Standard interleaved `F128x8` state (`width = 1 + 2 * n_groups`) for rounds `1..tau` or `half < 16`.
    Full(Vec<F128x8>),
}

impl State {
    fn as_full(&self) -> &[F128x8] {
        match self {
            Self::Full(v) => v,
            Self::BaseLeft { .. } => unreachable!("BaseLeft is converted to Full on round 0"),
        }
    }

    fn as_full_mut(&mut self) -> &mut Vec<F128x8> {
        match self {
            Self::Full(v) => v,
            Self::BaseLeft { .. } => unreachable!("BaseLeft is converted to Full on round 0"),
        }
    }
}

fn task_blocks(t: usize, n: usize, per: usize) -> std::ops::Range<usize> {
    t * per..((t + 1) * per).min(n)
}

fn xor<const N: usize>(a: [Prod8; N], b: [Prod8; N]) -> [Prod8; N] {
    std::array::from_fn(|i| a[i] ^ b[i])
}

fn finish([endpoint, slope]: [Prod8; 2], constant: F128) -> [F128; 2] {
    [endpoint.reduce() + constant, slope.reduce()]
}

fn shrink_eq_high_fast(table: &mut Vec<F128>) {
    let half = table.len() / 2;
    let (lo, hi) = table.split_at_mut(half);
    let (lo8, lo_r) = lo.as_chunks_mut::<8>();
    let (hi8, hi_r) = hi.as_chunks::<8>();
    for (l, h) in lo8.iter_mut().zip(hi8) {
        *l = (F128x8::from_array(l) + F128x8::from_array(h)).to_array();
    }
    for (l, h) in lo_r.iter_mut().zip(hi_r) {
        *l += *h;
    }
    table.truncate(half);
}

fn expand(form: &Form, cols: &[&[F64]], eqr: &[F128], half: usize) -> (State, [F128; 3]) {
    let lin = splat(&form.lin);
    let rights: Vec<_> = form.groups.iter().map(|(_, right)| splat(right)).collect();
    let dot = |terms: &[(usize, F128x8)], vals: &[F64x8]| {
        terms
            .iter()
            .fold(Prod8::ZERO, |acc, &(c, w)| acc ^ w.mul_base_unreduced(vals[c]))
            .reduce_lanes()
    };
    let entries = |vals: &[F64x8], out: &mut [MaybeUninit<F128x8>]| {
        out[0].write(dot(&lin, vals));
        for (g, ((left, _), right)) in form.groups.iter().zip(&rights).enumerate() {
            out[1 + 2 * g].write(F128x8::from(vals[*left]));
            out[2 + 2 * g].write(dot(right, vals));
        }
    };
    let width = form.width();
    if half < 8 {
        let pad = |col: &[F64]| F64x8::from_array(&std::array::from_fn(|i| col.get(i).copied().unwrap_or(F64::ZERO)));
        let vals: Vec<F64x8> = cols.iter().map(|&col| pad(col)).collect();
        let state = unsafe { primitives::filled_vec(width, |state| entries(&vals, state)) };
        let [p0, quadratic] = message_small(form, &state, eqr, half, false);
        let p1 = message_small(form, &state, eqr, half, true)[0];
        return (State::Full(state), [p0, p1, quadratic]);
    }
    let (blocks, n) = (half / 8, cols.len());
    let zero = F64x8::from_array(&[F64::ZERO; 8]);
    let n_groups = form.groups.len();
    if half >= 16 && n_groups > 0 {
        // Hot path: store `lefts` in compact `F64x8` (half the bytes + `mul_base_unreduced` in Round-0 fold!)
        // and use NT streaming stores when buffers exceed `AIR_STREAM_CUTOFF_BYTES` (zero RFO DRAM reads!).
        let v_width = 1 + n_groups;
        let mut state_v = leanvm_cpu_turbo::huge::uninit_huge_vec::<F128x8>(2 * blocks * v_width);
        let mut state_l = leanvm_cpu_turbo::huge::uninit_huge_vec::<F64x8>(2 * blocks * n_groups);
        let stream_v = state_v.len() * size_of::<F128x8>() > AIR_STREAM_CUTOFF_BYTES;
        let stream_l = state_l.len() * size_of::<F64x8>() > AIR_STREAM_CUTOFF_BYTES;
        let acc = {
            let (v_lo, v_hi) = state_v.split_at_mut(blocks * v_width);
            let (l_lo, l_hi) = state_l.split_at_mut(blocks * n_groups);
            // Taken from the unique borrows, before the parallel section: each task writes
            // its own blocks' disjoint ranges through these. A pointer made inside the
            // closure with `as_ptr()` would come from a shared reborrow, and writing
            // through it is undefined behaviour.
            let l_lo_ptr = parallel::SendPtr(l_lo.as_mut_ptr());
            let l_hi_ptr = parallel::SendPtr(l_hi.as_mut_ptr());
            parallel::map_reduce_chunks_mut(
                [v_lo, v_hi],
                [TASK_BLOCKS * v_width; 2],
                || vec![zero; 2 * n * TASK_BLOCKS],
                || [Prod8::ZERO; 3],
                |vals, acc, t, [lows_v, highs_v]| {
                    // SAFETY: the region is local to this task (or statement) and drops before the memory it writes is read.
                    let st_v = stream_v.then(|| unsafe { primitives::stream::Stream::new() });
                    // SAFETY: the region is local to this task (or statement) and drops before the memory it writes is read.
                    let st_l = stream_l.then(|| unsafe { primitives::stream::Stream::new() });
                    let b_range = task_blocks(t, blocks, TASK_BLOCKS);
                    let rows = b_range.clone().map(|b| 8 * b);
                    for &c in &form.used {
                        for (v, i) in vals.chunks_exact_mut(2 * n).zip(rows.clone()) {
                            (v[c], v[n + c]) = (load_k(cols[c], i), load_k(cols[c], i + half));
                        }
                    }
                    let outs_v = lows_v.chunks_exact_mut(v_width).zip(highs_v.chunks_exact_mut(v_width));
                    for (((b, (lo_v, hi_v)), v), i) in b_range
                        .zip(outs_v)
                        .zip(vals.chunks_exact(2 * n))
                        .zip(rows)
                    {
                        let (lo_k, hi_k) = v.split_at(n);
                        let lo0 = dot(&lin, lo_k);
                        let hi0 = dot(&lin, hi_k);
                        unsafe {
                            write_stream_or_norm(&mut lo_v[0], lo0, st_v.as_ref());
                            write_stream_or_norm(&mut hi_v[0], hi0, st_v.as_ref());
                        }
                        let lo_l = unsafe { l_lo_ptr.slice(b * n_groups, n_groups) };
                        let hi_l = unsafe { l_hi_ptr.slice(b * n_groups, n_groups) };
                        let (mut p0, mut p1, mut slope) = (Prod8::ZERO, Prod8::ZERO, Prod8::ZERO);
                        for (g, ((left, _), right)) in form.groups.iter().zip(&rights).enumerate() {
                            let lk = lo_k[*left];
                            let hk = hi_k[*left];
                            let lr = dot(right, lo_k);
                            let hr = dot(right, hi_k);
                            unsafe {
                                write_stream_or_norm(&mut lo_l[g], lk, st_l.as_ref());
                                write_stream_or_norm(&mut hi_l[g], hk, st_l.as_ref());
                                write_stream_or_norm(&mut lo_v[1 + g], lr, st_v.as_ref());
                                write_stream_or_norm(&mut hi_v[1 + g], hr, st_v.as_ref());
                            }
                            p0 ^= lr.mul_base_unreduced(lk);
                            p1 ^= hr.mul_base_unreduced(hk);
                            slope ^= (lr + hr).mul_base_unreduced(lk + hk);
                        }
                        let eq = load_e(eqr, i);
                        acc[0] ^= (p0.reduce_lanes() + lo0).mul_unreduced(eq);
                        acc[1] ^= (p1.reduce_lanes() + hi0).mul_unreduced(eq);
                        acc[2] ^= slope.reduce_lanes().mul_unreduced(eq);
                    }
                },
                xor,
            )
        };
        let state = State::BaseLeft {
            vals: unsafe { primitives::assume_init_vec(state_v) },
            lefts: unsafe { primitives::assume_init_vec(state_l) },
            n_groups,
        };
        let [p0, p1, quadratic] = acc.map(Prod8::reduce);
        return (state, [p0 + form.constant, p1 + form.constant, quadratic]);
    }
    let mut state = leanvm_cpu_turbo::huge::uninit_huge_vec::<F128x8>(2 * blocks * width);
    let acc = {
        let (lows, highs) = state.split_at_mut(blocks * width);
        parallel::map_reduce_chunks_mut(
            [lows, highs],
            [TASK_BLOCKS * width; 2],
            || vec![zero; 2 * n * TASK_BLOCKS],
            || [Prod8::ZERO; 3],
            |vals, acc, t, [lows, highs]| {
                let rows = task_blocks(t, blocks, TASK_BLOCKS).map(|b| 8 * b);
                for &c in &form.used {
                    for (v, i) in vals.chunks_exact_mut(2 * n).zip(rows.clone()) {
                        (v[c], v[n + c]) = (load_k(cols[c], i), load_k(cols[c], i + half));
                    }
                }
                let outs = lows.chunks_exact_mut(width).zip(highs.chunks_exact_mut(width));
                for ((i, (lo, hi)), v) in rows.zip(outs).zip(vals.chunks_exact(2 * n)) {
                    let (lo_k, hi_k) = v.split_at(n);
                    let lo0 = dot(&lin, lo_k);
                    let hi0 = dot(&lin, hi_k);
                    lo[0].write(lo0);
                    hi[0].write(hi0);
                    let (mut p0, mut p1, mut slope) = (Prod8::ZERO, Prod8::ZERO, Prod8::ZERO);
                    for (g, ((left, _), right)) in form.groups.iter().zip(&rights).enumerate() {
                        let lk = lo_k[*left];
                        let hk = hi_k[*left];
                        let lr = dot(right, lo_k);
                        let hr = dot(right, hi_k);
                        lo[1 + 2 * g].write(F128x8::from(lk));
                        lo[2 + 2 * g].write(lr);
                        hi[1 + 2 * g].write(F128x8::from(hk));
                        hi[2 + 2 * g].write(hr);
                        p0 ^= lr.mul_base_unreduced(lk);
                        p1 ^= hr.mul_base_unreduced(hk);
                        slope ^= (lr + hr).mul_base_unreduced(lk + hk);
                    }
                    let eq = load_e(eqr, i);
                    acc[0] ^= (p0.reduce_lanes() + lo0).mul_unreduced(eq);
                    acc[1] ^= (p1.reduce_lanes() + hi0).mul_unreduced(eq);
                    acc[2] ^= slope.reduce_lanes().mul_unreduced(eq);
                }
            },
            xor,
        )
    };
    let state = State::Full(unsafe { primitives::assume_init_vec(state) });
    let [p0, p1, quadratic] = acc.map(Prod8::reduce);
    (state, [p0 + form.constant, p1 + form.constant, quadratic])
}

fn message_small(form: &Form, state: &[F128x8], eqr: &[F128], half: usize, at_one: bool) -> [F128; 2] {
    let pad = |row: &dyn Fn(usize) -> F128| {
        F128x8::from_array(&std::array::from_fn(|i| if i < half { row(i) } else { F128::ZERO }))
    };
    let rows: Vec<[F128; 8]> = state.iter().map(|v| v.to_array()).collect();
    let lo: Vec<F128x8> = rows.iter().map(|v| pad(&|i| v[i])).collect();
    let hi: Vec<F128x8> = rows.iter().map(|v| pad(&|i| v[half + i])).collect();
    let mut acc = [Prod8::ZERO; 2];
    block_message(&lo, &hi, pad(&|i| eqr[i]), at_one, &mut acc);
    finish(acc, form.constant)
}

#[inline(always)]
fn block_message(lo: &[F128x8], hi: &[F128x8], eq: F128x8, at_one: bool, acc: &mut [Prod8; 2]) {
    let end = if at_one { hi } else { lo };
    let (mut endpoint, mut slope) = (Prod8::ZERO, Prod8::ZERO);
    for g in (1..lo.len()).step_by(2) {
        endpoint ^= end[g].mul_unreduced(end[g + 1]);
        slope ^= (lo[g] + hi[g]).mul_unreduced(lo[g + 1] + hi[g + 1]);
    }
    acc[0] ^= (endpoint.reduce_lanes() + end[0]).mul_unreduced(eq);
    acc[1] ^= slope.reduce_lanes().mul_unreduced(eq);
}

#[inline(always)]
fn fused_fold_and_block_msg<const AT_ONE: bool>(
    lo: &mut [F128x8],
    hi: &mut [F128x8],
    upper_lo: &[F128x8],
    upper_hi: &[F128x8],
    r8: F128x8,
    eq: F128x8,
    acc: &mut [Prod8; 2],
) {
    let width = lo.len();
    let l0 = lo[0] + (lo[0] + upper_lo[0]) * r8;
    lo[0] = l0;
    let h0 = hi[0] + (hi[0] + upper_hi[0]) * r8;
    hi[0] = h0;
    let (mut endpoint, mut slope) = (Prod8::ZERO, Prod8::ZERO);
    let mut g = 1;
    while g < width {
        let la = lo[g] + (lo[g] + upper_lo[g]) * r8;
        let lb = lo[g + 1] + (lo[g + 1] + upper_lo[g + 1]) * r8;
        lo[g] = la;
        lo[g + 1] = lb;
        let ha = hi[g] + (hi[g] + upper_hi[g]) * r8;
        let hb = hi[g + 1] + (hi[g + 1] + upper_hi[g + 1]) * r8;
        hi[g] = ha;
        hi[g + 1] = hb;
        if AT_ONE {
            endpoint ^= ha.mul_unreduced(hb);
        } else {
            endpoint ^= la.mul_unreduced(lb);
        }
        slope ^= (la + ha).mul_unreduced(lb + hb);
        g += 2;
    }
    let end0 = if AT_ONE { h0 } else { l0 };
    acc[0] ^= (endpoint.reduce_lanes() + end0).mul_unreduced(eq);
    acc[1] ^= slope.reduce_lanes().mul_unreduced(eq);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fused_fold_base_left_and_block_msg<const AT_ONE: bool>(
    out_lo: &mut [MaybeUninit<F128x8>],
    out_hi: &mut [MaybeUninit<F128x8>],
    lo_v: &[F128x8],
    hi_v: &[F128x8],
    upper_lo_v: &[F128x8],
    upper_hi_v: &[F128x8],
    lo_l: &[F64x8],
    hi_l: &[F64x8],
    upper_lo_l: &[F64x8],
    upper_hi_l: &[F64x8],
    r8: F128x8,
    eq: F128x8,
    acc: &mut [Prod8; 2],
    stream: Option<&primitives::stream::Stream>,
) {
    let n_groups = lo_l.len();
    let l0 = lo_v[0] + (lo_v[0] + upper_lo_v[0]) * r8;
    let h0 = hi_v[0] + (hi_v[0] + upper_hi_v[0]) * r8;
    unsafe {
        write_stream_or_norm(&mut out_lo[0], l0, stream);
        write_stream_or_norm(&mut out_hi[0], h0, stream);
    }
    let (mut endpoint, mut slope) = (Prod8::ZERO, Prod8::ZERO);
    for g in 0..n_groups {
        let la = F128x8::from(lo_l[g]) + r8.mul_base_unreduced(lo_l[g] + upper_lo_l[g]).reduce_lanes();
        let lb = lo_v[1 + g] + (lo_v[1 + g] + upper_lo_v[1 + g]) * r8;
        let ha = F128x8::from(hi_l[g]) + r8.mul_base_unreduced(hi_l[g] + upper_hi_l[g]).reduce_lanes();
        let hb = hi_v[1 + g] + (hi_v[1 + g] + upper_hi_v[1 + g]) * r8;
        unsafe {
            write_stream_or_norm(&mut out_lo[1 + 2 * g], la, stream);
            write_stream_or_norm(&mut out_lo[2 + 2 * g], lb, stream);
            write_stream_or_norm(&mut out_hi[1 + 2 * g], ha, stream);
            write_stream_or_norm(&mut out_hi[2 + 2 * g], hb, stream);
        }
        if AT_ONE {
            endpoint ^= ha.mul_unreduced(hb);
        } else {
            endpoint ^= la.mul_unreduced(lb);
        }
        slope ^= (la + ha).mul_unreduced(lb + hb);
    }
    let end0 = if AT_ONE { h0 } else { l0 };
    acc[0] ^= (endpoint.reduce_lanes() + end0).mul_unreduced(eq);
    acc[1] ^= slope.reduce_lanes().mul_unreduced(eq);
}

fn fold_base_left_and_message_inner<const AT_ONE: bool>(
    form: &Form,
    vals: &[F128x8],
    lefts: &[F64x8],
    n_groups: usize,
    r: F128,
    half: usize,
    eqr: &[F128],
) -> (Vec<F128x8>, [F128; 2]) {
    let blocks = half / 16;
    let width = form.width();
    let v_width = 1 + n_groups;
    let r8 = F128x8::splat(r);
    let (v_left, v_right) = vals.split_at(2 * blocks * v_width);
    let (vq0, vq1) = v_left.split_at(blocks * v_width);
    let (vq2, vq3) = v_right.split_at(blocks * v_width);
    let (l_left, l_right) = lefts.split_at(2 * blocks * n_groups);
    let (lq0, lq1) = l_left.split_at(blocks * n_groups);
    let (lq2, lq3) = l_right.split_at(blocks * n_groups);
    let mut out = leanvm_cpu_turbo::huge::uninit_huge_vec::<F128x8>(2 * blocks * width);
    let stream_out = out.len() * size_of::<F128x8>() > AIR_STREAM_CUTOFF_BYTES;
    let acc = {
        let (o_lo, o_hi) = out.split_at_mut(blocks * width);
        if blocks < 32 {
            let mut acc = [Prod8::ZERO; 2];
            for k in 0..blocks {
                fused_fold_base_left_and_block_msg::<AT_ONE>(
                    &mut o_lo[k * width..(k + 1) * width],
                    &mut o_hi[k * width..(k + 1) * width],
                    &vq0[k * v_width..(k + 1) * v_width],
                    &vq1[k * v_width..(k + 1) * v_width],
                    &vq2[k * v_width..(k + 1) * v_width],
                    &vq3[k * v_width..(k + 1) * v_width],
                    &lq0[k * n_groups..(k + 1) * n_groups],
                    &lq1[k * n_groups..(k + 1) * n_groups],
                    &lq2[k * n_groups..(k + 1) * n_groups],
                    &lq3[k * n_groups..(k + 1) * n_groups],
                    r8,
                    load_e(eqr, 8 * k),
                    &mut acc,
                    None,
                );
            }
            acc
        } else {
            parallel::map_reduce_chunks_mut(
                [o_lo, o_hi],
                [FOLD_BLOCKS * width; 2],
                || (),
                || [Prod8::ZERO; 2],
                |(), acc, t, [o_lo_c, o_hi_c]| {
                    // SAFETY: the region is local to this task (or statement) and drops before the memory it writes is read.
                    let st = stream_out.then(|| unsafe { primitives::stream::Stream::new() });
                    for (idx, k) in task_blocks(t, blocks, FOLD_BLOCKS).enumerate() {
                        fused_fold_base_left_and_block_msg::<AT_ONE>(
                            &mut o_lo_c[idx * width..(idx + 1) * width],
                            &mut o_hi_c[idx * width..(idx + 1) * width],
                            &vq0[k * v_width..(k + 1) * v_width],
                            &vq1[k * v_width..(k + 1) * v_width],
                            &vq2[k * v_width..(k + 1) * v_width],
                            &vq3[k * v_width..(k + 1) * v_width],
                            &lq0[k * n_groups..(k + 1) * n_groups],
                            &lq1[k * n_groups..(k + 1) * n_groups],
                            &lq2[k * n_groups..(k + 1) * n_groups],
                            &lq3[k * n_groups..(k + 1) * n_groups],
                            r8,
                            load_e(eqr, 8 * k),
                            acc,
                            st.as_ref(),
                        );
                    }
                },
                xor,
            )
        }
    };
    let out = unsafe { primitives::assume_init_vec(out) };
    (out, finish(acc, form.constant))
}

fn fold_and_message_inner<const AT_ONE: bool>(
    form: &Form,
    state: &mut Vec<F128x8>,
    r: F128,
    half: usize,
    eqr: &[F128],
) -> [F128; 2] {
    let (blocks, width) = (half / 16, form.width());
    let r8 = F128x8::splat(r);
    let (left, right) = state.split_at_mut(2 * blocks * width);
    let (q0, q1) = left.split_at_mut(blocks * width);
    let (q2, q3) = right.split_at_mut(blocks * width);
    let acc = if blocks < 32 {
        let mut acc = [Prod8::ZERO; 2];
        let halves = q0.chunks_exact_mut(width).zip(q1.chunks_exact_mut(width));
        let uppers = q2.chunks_exact(width).zip(q3.chunks_exact(width));
        for (k, ((lo, hi), (upper_lo, upper_hi))) in halves.zip(uppers).enumerate() {
            fused_fold_and_block_msg::<AT_ONE>(lo, hi, upper_lo, upper_hi, r8, load_e(eqr, 8 * k), &mut acc);
        }
        acc
    } else {
        parallel::map_reduce_chunks_mut(
            [q0, q1, q2, q3],
            [FOLD_BLOCKS * width; 4],
            || (),
            || [Prod8::ZERO; 2],
            |(), acc, t, [lo, hi, upper_lo, upper_hi]| {
                let halves = lo.chunks_exact_mut(width).zip(hi.chunks_exact_mut(width));
                let uppers = upper_lo.chunks_exact(width).zip(upper_hi.chunks_exact(width));
                for (k, ((lo, hi), (upper_lo, upper_hi))) in task_blocks(t, blocks, FOLD_BLOCKS).zip(halves.zip(uppers))
                {
                    fused_fold_and_block_msg::<AT_ONE>(lo, hi, upper_lo, upper_hi, r8, load_e(eqr, 8 * k), acc);
                }
            },
            xor,
        )
    };
    state.truncate(2 * blocks * width);
    finish(acc, form.constant)
}

fn fold_and_message(form: &Form, state: &mut State, r: F128, half: usize, eqr: &[F128], at_one: bool) -> [F128; 2] {
    if let State::BaseLeft { vals, lefts, n_groups } = state {
        debug_assert!(half >= 16);
        let (full, msg) = if at_one {
            fold_base_left_and_message_inner::<true>(form, vals, lefts, *n_groups, r, half, eqr)
        } else {
            fold_base_left_and_message_inner::<false>(form, vals, lefts, *n_groups, r, half, eqr)
        };
        *state = State::Full(full);
        return msg;
    }
    if half < 16 {
        fold_small(state.as_full_mut(), r, half);
        return message_small(form, state.as_full(), eqr, half / 2, at_one);
    }
    if at_one {
        fold_and_message_inner::<true>(form, state.as_full_mut(), r, half, eqr)
    } else {
        fold_and_message_inner::<false>(form, state.as_full_mut(), r, half, eqr)
    }
}

fn fold_small(state: &mut Vec<F128x8>, r: F128, half: usize) {
    if half == 8 {
        let width = state.len() / 2;
        let (r8, (lo, hi)) = (F128x8::splat(r), state.split_at_mut(width));
        lo.iter_mut().zip(&*hi).for_each(|(v, &u)| *v = *v + (*v + u) * r8);
        state.truncate(width);
        return;
    }
    for v in state.iter_mut() {
        let mut rows = v.to_array();
        (0..half).for_each(|i| rows[i] = interp(rows[i], rows[i + half], r));
        *v = F128x8::from_array(&rows);
    }
}

struct Table<'a> {
    tau: usize,
    weight: F128,
    form: Form,
    cols: &'a [&'a [F64]],
    state: Option<State>,
    next_message: Option<[F128; 2]>,
}

impl Table<'_> {
    fn message(&mut self, eqr: &[F128], m: usize, zeta: F128, waiting: &mut F128) -> [F128; 2] {
        if let Some(p) = self.next_message.take() {
            return p;
        }
        let (state, [p0, p1, quadratic]) = expand(&self.form, self.cols, eqr, 1 << m);
        self.state = Some(state);
        *waiting += (F128::ONE + zeta) * p0 + zeta * p1;
        [if zeta.is_zero() { p1 } else { p0 }, quadratic]
    }

    fn bind(&mut self, r: F128, m: usize, eqr: &[F128], at_one: bool) {
        let state = self.state.as_mut().expect("an active table has its state");
        self.next_message = Some(fold_and_message(&self.form, state, r, 1 << m, eqr, at_one));
    }
}

fn round_polynomial([endpoint, quadratic]: [F128; 2], zeta: F128, claim: F128, u: F128) -> [F128; 4] {
    let eq_z = F128::ONE + zeta;
    let (p0, p1) = if zeta.is_zero() {
        (claim + u, endpoint)
    } else {
        (endpoint, (claim + u + eq_z * endpoint) * zeta.inv())
    };
    let h2 = eq_z * quadratic + p0 + p1 + quadratic;
    [eq_z * p0, claim + h2 + quadratic, h2, quadratic]
}

pub fn prove(airs: &[Air<'_>], zeta: &[F128], ps: &mut ProverState) -> Vec<Claims> {
    let n = airs.iter().map(|a| a.tau).max().unwrap_or(0);
    debug_assert!(zeta.len() >= n, "the eq point must cover the tallest table");
    let mut tables: Vec<Table> = airs
        .iter()
        .map(|air| Table {
            tau: air.tau,
            weight: F128::ONE,
            form: Form::new(&air.form),
            cols: air.cols,
            state: None,
            next_message: None,
        })
        .collect();
    let mut eqr = eq_table(&zeta[..n.saturating_sub(1)]);
    let mut chi = vec![F128::ZERO; n];
    let mut k = F128::ONE;
    let mut claim = F128::ZERO;
    let mut waiting = F128::ZERO;
    for j in 0..n {
        let m = n - 1 - j;
        let mut msg = [F128::ZERO; 2];
        for t in tables.iter_mut().filter(|t| t.tau > m) {
            let p = t.message(&eqr, m, zeta[m], &mut waiting);
            msg[0] += t.weight * p[0];
            msg[1] += t.weight * p[1];
        }
        shrink_eq_high_fast(&mut eqr);
        let u = k * waiting;
        let h = round_polynomial(msg, zeta[m], claim, u);
        ps.add_round_poly(&h, false);
        let rk = ps.sample();
        claim = poly_eval(&h, rk);
        chi[m] = rk;
        k *= rk;
        let eq_k = F128::ONE + zeta[m] + rk;
        for t in &mut tables {
            if t.tau > m {
                t.weight *= eq_k;
                if m > 0 {
                    t.bind(rk, m, &eqr, zeta[m - 1].is_zero());
                }
            } else {
                t.weight *= rk;
            }
        }
    }

    // Shared `packed_eq(&chi[..10])` + single flattened parallel dispatch across ALL tables & columns!
    crate::stage!("Constraint evals", || {
        const LOW_VARS: usize = 10;
        const CHUNK_ROWS: usize = 64; // 64 * 1024 = 65,536 F64s (512 KiB) per task
        let low_10 = (n >= LOW_VARS).then(|| PackedEqTurbo::new(&chi[..LOW_VARS]));
        let eq_his: Vec<Vec<F128>> = tables
            .iter()
            .map(|t| {
                if t.tau >= LOW_VARS {
                    eq_table(&chi[LOW_VARS..t.tau])
                } else {
                    Vec::new()
                }
            })
            .collect();

        // Build flat task list: (table_idx, col_idx, row_start, row_end)
        let mut jobs: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (ti, t) in tables.iter().enumerate() {
            if t.tau >= LOW_VARS {
                let n_rows = 1usize << (t.tau - LOW_VARS);
                for ci in 0..t.cols.len() {
                    for r0 in (0..n_rows).step_by(CHUNK_ROWS) {
                        jobs.push((ti, ci, r0, (r0 + CHUNK_ROWS).min(n_rows)));
                    }
                }
            } else {
                for ci in 0..t.cols.len() {
                    jobs.push((ti, ci, usize::MAX, 0));
                }
            }
        }

        let partials: Vec<F128> = parallel::map_collect(jobs.len(), |ji| {
            let (ti, ci, r0, r1) = jobs[ji];
            let col = tables[ti].cols[ci];
            if r0 == usize::MAX {
                return mle_eval(col, &chi[..tables[ti].tau]);
            }
            let low = low_10.as_ref().unwrap();
            let high = &eq_his[ti];
            low.eval_rows(col, high, r0, r1, LOW_VARS)
        });

        let mut results: Vec<Vec<F128>> = tables.iter().map(|t| vec![F128::ZERO; t.cols.len()]).collect();
        for (&(ti, ci, _, _), &val) in jobs.iter().zip(&partials) {
            results[ti][ci] += val;
        }

        tables
            .iter()
            .zip(results)
            .map(|(t, evals)| {
                ps.add_scalars(&evals);
                Claims {
                    chi: chi[..t.tau].to_vec(),
                    evals,
                }
            })
            .collect()
    })
}
