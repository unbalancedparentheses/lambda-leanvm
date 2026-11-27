//! GPU-backed WHIR stacked opening (`open_batch_mixed_whir_stacked_gpu`).
//!
//! Uses our GPU-computed L0 Additive NTT codeword (`cw_buf` in VRAM) AND GPU-computed L0 Keccak-256
//! Merkle `CutTree` (`merkle.wgsl`) directly — ZERO CPU `pcs::whir::commit`!
//! Produces a 100% byte-for-byte identical transcript & `verifier::Proof` to `leanVM`'s native CPU prover.

use std::mem::MaybeUninit;
use std::sync::OnceLock;

use fiat_shamir::merkle::{Hash, MerklePath};
use leanvm_gpu::field::F128 as GpuF128;
use leanvm_gpu::pipeline::GpuPipeline;
use pcs::ntt::AdditiveNttF64;
use pcs::stack_open::{RingSwitchOpen, StackClaim};
use pcs::whir::{ProverConfig, eval_sk_at_vks, inner_product_base_ext};
use pcs::whir_config::MAX_STACKED_CLAIMS;
use primitives::field::{
    Acc8, F64, F128, F128Unreduced, F128x8, fold_pairs8_ext, msg_terms8_ext, powers,
};
use primitives::hash::{OUT_LEN, RATE, hash_many_from_state_uninit, zero_prefix_state};
use primitives::multilinear::{eq_table, interp};
use primitives::transcript::ProverState;
use verifier::{BATCH_GRINDING_BITS, FOLD_GRINDING_BITS, OOD_GRINDING_BITS, QUERY_GRINDING_BITS};

#[inline(always)]
fn to_gpu(x: F128) -> GpuF128 {
    let [c0, c1] = x.to_limbs();
    GpuF128::new(c0, c1)
}

#[inline(always)]
fn from_gpu(x: GpuF128) -> F128 {
    F128::new(x.c0, x.c1)
}

const PAR_THRESHOLD: usize = 4096;
const ROUND_CHUNK: usize = 2048;
const DENSE_CHUNK: usize = 1 << 12;
const ZERO_STATE: [u64; 25] = [0; 25];

// ===========================================================================
// Novel polynomial basis helpers (`xmul` + `induce` + `eval`)
// ===========================================================================

fn xmul_constants() -> &'static [F64; 64] {
    static A: OnceLock<[F64; 64]> = OnceLock::new();
    A.get_or_init(|| {
        let roots = eval_sk_at_vks(63);
        let mut a = [F64::ONE; 64];
        for t in 1..64 {
            a[t] = a[t - 1] * roots[t] * roots[t - 1].square().inv();
        }
        a
    })
}

#[inline(always)]
fn xmul_coeff(c: usize) -> F64 {
    xmul_constants()[c.trailing_zeros() as usize]
}

fn mul_x_f128(h: &[F128], stride: usize, step: usize, first: usize, out: &mut [F128]) {
    let width = stride / step;
    let get = |c: usize, m: usize| h.get(c * stride + m * step).copied().unwrap_or(F128::ZERO);
    for (i, col) in out.chunks_exact_mut(width).enumerate() {
        let c = first + i;
        if c == 0 {
            col.fill(F128::ZERO);
        } else if c & 1 == 1 {
            for (m, o) in col.iter_mut().enumerate() {
                *o = get(c - 1, m) + get(c, m);
            }
        } else {
            let (a, far) = (xmul_coeff(c), c + (1 << c.trailing_zeros()) - 1);
            for (m, o) in col.iter_mut().enumerate() {
                *o = (get(c - 1, m) + get(far, m)).mul_base(a);
            }
        }
    }
}

#[inline(always)]
fn next_s(s: F64, s_at_root: F64) -> F64 {
    s * s + s_at_root * s
}

fn novel_basis_at(x: F64, mu: usize) -> Vec<F64> {
    let sks_vks = eval_sk_at_vks(mu);
    let mut out = vec![F64::ZERO; mu + 1];
    out[0] = x;
    for i in 1..=mu {
        out[i] = next_s(out[i - 1], sks_vks[i - 1]);
    }
    for (v, &sk) in out.iter_mut().zip(&sks_vks) {
        if !sk.is_zero() {
            *v *= sk.inv();
        } else {
            *v = F64::ZERO;
        }
    }
    out
}

#[inline]
fn novel_x_c(c: usize, what: &[F64]) -> F64 {
    (0..usize::BITS as usize)
        .filter(|&i| (c >> i) & 1 == 1)
        .map(|i| what[i])
        .product()
}

fn novel_sum_at(p: &[F128], first: usize, what: &[F64]) -> F128 {
    p.iter()
        .enumerate()
        .map(|(j, &v)| v.mul_base(novel_x_c(first + j, what)))
        .sum()
}

/// Exact transposed-NTT basis induction `basis_poly[j] = sum_i weights[i] * X_j(queries[i])`.
/// Forward additive NTT replicates `msg` `2^log_inv_rate` times, then applies layers `log_inv_rate..log_block`
/// with butterfly `(u, v) -> (u + t*v, u + (1+t)*v)`. Its transpose applies layers `(log_block-1)..=log_inv_rate`
/// with `(a, b) -> (a + b, b + t*(a + b))`, then XORs the `2^log_inv_rate` cosets!
fn induce_basis_via_ntt(
    log_msg_cols: usize,
    log_inv_rate: usize,
    queries: &[usize],
    weights: &[F128],
) -> Vec<F128> {
    let log_block = log_msg_cols + log_inv_rate;
    let block_len = 1usize << log_block;
    let msg_cols = 1usize << log_msg_cols;
    let ntt = AdditiveNttF64::standard(log_block);

    let mut data = vec![F128::ZERO; block_len];
    for (&q, &w) in queries.iter().zip(weights) {
        data[q] += w;
    }

    for layer in (log_inv_rate..log_block).rev() {
        let half = 1usize << (log_block - 1 - layer);
        let n_blocks = 1usize << layer;
        if n_blocks >= 16 && block_len >= PAR_THRESHOLD {
            parallel::chunks_mut(&mut data, 2 * half, |block, slice| {
                let tw = ntt.twiddle(layer, block);
                let (top, bot) = slice.split_at_mut(half);
                for (a, b) in top.iter_mut().zip(bot.iter_mut()) {
                    let na = *a + *b;
                    let nb = *b + na.mul_base(tw);
                    *a = na;
                    *b = nb;
                }
            });
        } else {
            for block in 0..n_blocks {
                let tw = ntt.twiddle(layer, block);
                let base = block * 2 * half;
                let (top, bot) = data[base..base + 2 * half].split_at_mut(half);
                if half >= PAR_THRESHOLD {
                    let chunk = parallel::recommended_chunk_size(half);
                    let top_addr = top.as_mut_ptr() as usize;
                    let bot_addr = bot.as_mut_ptr() as usize;
                    parallel::for_each(half.div_ceil(chunk), |ci| {
                        let start = ci * chunk;
                        let end = (start + chunk).min(half);
                        let top_ptr = top_addr as *mut F128;
                        let bot_ptr = bot_addr as *mut F128;
                        // SAFETY: disjoint `[start..end)` ranges per chunk
                        unsafe {
                            for i in start..end {
                                let a = *top_ptr.add(i);
                                let b = *bot_ptr.add(i);
                                let na = a + b;
                                let nb = b + na.mul_base(tw);
                                *top_ptr.add(i) = na;
                                *bot_ptr.add(i) = nb;
                            }
                        }
                    });
                } else {
                    for (a, b) in top.iter_mut().zip(bot.iter_mut()) {
                        let na = *a + *b;
                        let nb = *b + na.mul_base(tw);
                        *a = na;
                        *b = nb;
                    }
                }
            }
        }
    }

    let cosets = 1usize << log_inv_rate;
    let mut out = data[..msg_cols].to_vec();
    for c in 1..cosets {
        let src = &data[c * msg_cols..(c + 1) * msg_cols];
        for (dst, &s) in out.iter_mut().zip(src) {
            *dst += s;
        }
    }
    out
}

// ===========================================================================
// Affine fold rounds & tail sumcheck
// ===========================================================================

#[derive(Clone, Copy, Debug)]
struct FoldChallenges {
    alpha: F128,
    beta: F128,
}

type FoldTable = [F128; 4];

impl FoldChallenges {
    #[inline]
    fn next_claim(&self, claim: F128, table: &FoldTable) -> F128 {
        let [u0, w, c0, c1] = *table;
        let (alpha, beta) = (self.alpha, self.beta);
        u0 + beta * c0 + alpha * (u0 + claim + alpha * w + beta * (c0 + c1))
    }

    #[inline]
    fn fold_at(&self, f: F128, g: F128, x: F64) -> F128 {
        g + (self.alpha + self.beta.mul_base(x)) * f
    }
}

fn fold_round(ps: &mut ProverState, table: &FoldTable) -> FoldChallenges {
    ps.add_scalars(table);
    ps.grind(FOLD_GRINDING_BITS);
    FoldChallenges {
        alpha: ps.sample(),
        beta: ps.sample(),
    }
}

fn fold_row(row: impl IntoIterator<Item = F128>, rounds: &[FoldChallenges], x: F64) -> F128 {
    let mut vals: Vec<F128> = row.into_iter().collect();
    assert_eq!(vals.len(), 1 << rounds.len());
    for ch in rounds {
        let half = vals.len() / 2;
        for i in 0..half {
            vals[i] = ch.fold_at(vals[2 * i], vals[2 * i + 1], x);
        }
        vals.truncate(half);
    }
    vals[0]
}

struct Dense {
    f: Vec<F128>,
    w: Vec<F128>,
    stride: usize,
}

impl Dense {
    fn cols_per_task(&self) -> usize {
        (DENSE_CHUNK / self.stride).max(1)
    }

    fn table(&self) -> FoldTable {
        let (s, pairs) = (self.stride, self.stride / 2);
        let (f, w) = (&self.f, &self.w);
        let low = w.len() / s;
        let per = self.cols_per_task();
        let sums = parallel::map_reduce(
            low.div_ceil(per),
            || [F128Unreduced::ZERO; 4],
            |t| {
                let cols = t * per..((t + 1) * per).min(low);
                let mut xf = vec![F128::ZERO; cols.len() * pairs];
                mul_x_f128(f, s, 2, cols.start, &mut xf);
                let mut acc = [F128Unreduced::ZERO; 4];
                for (i, xf) in xf.chunks_exact(pairs).enumerate() {
                    let c = cols.start + i;
                    let (lanes, w) = (&f[c * s..][..s], &w[c * s..][..s]);
                    for m in 0..pairs {
                        let (w0, w1, f_v, g_v, xf_v) =
                            (w[2 * m], w[2 * m + 1], lanes[2 * m], lanes[2 * m + 1], xf[m]);
                        acc[0] ^= w0.mul_unreduced(g_v);
                        acc[1] ^= (w0 + w1).mul_unreduced(f_v);
                        acc[2] ^= w0.mul_unreduced(xf_v);
                        acc[3] ^= w1.mul_unreduced(xf_v);
                    }
                }
                acc
            },
            |mut a, b| {
                a.iter_mut().zip(b).for_each(|(a, b)| *a ^= b);
                a
            },
        );
        sums.map(F128Unreduced::reduce)
    }

    fn fold(&mut self, ch: &FoldChallenges) {
        let (s, pairs) = (self.stride, self.stride / 2);
        let n_cols = self.f.len() / s;
        let per = self.cols_per_task();
        let FoldChallenges { alpha, beta } = *ch;
        let f = &self.f;
        let mut next = primitives::uninit_vec::<F128>((n_cols + 1) * pairs);
        parallel::chunks_mut(&mut next, per * pairs, |t, out| {
            let first = t * per;
            let mut xf = vec![F128::ZERO; out.len()];
            mul_x_f128(f, s, 2, first, &mut xf);
            for (i, (out, xfc)) in out.chunks_exact_mut(pairs).zip(xf.chunks_exact(pairs)).enumerate() {
                let c = first + i;
                if c == n_cols {
                    for (o, &xv) in out.iter_mut().zip(xfc) {
                        o.write(beta * xv);
                    }
                    continue;
                }
                let lanes = &f[c * s..][..s];
                for m in 0..pairs {
                    out[m].write(lanes[2 * m + 1] + alpha * lanes[2 * m] + beta * xfc[m]);
                }
            }
        });
        let next = unsafe { primitives::assume_init_vec(next) };
        let w = &self.w;
        let mut next_w = primitives::uninit_vec::<F128>(w.len() / 2);
        parallel::chunks_mut(&mut next_w, ROUND_CHUNK, |i, out| {
            let base = 2 * i * ROUND_CHUNK;
            for (k, o) in out.iter_mut().enumerate() {
                o.write(interp(w[base + 2 * k], w[base + 2 * k + 1], alpha));
            }
        });
        let next_w = unsafe { primitives::assume_init_vec(next_w) };
        (self.f, self.w, self.stride) = (next, next_w, pairs);
    }
}

// ===========================================================================
// 100% VRAM-Resident GPU Factored L0 Affine Fold (`whir_l0.wgsl`)!
// ===========================================================================

#[inline]
fn apply_linear_map(weights: &[F128; 128], v: F128) -> F128 {
    let [lo, hi] = v.to_limbs();
    let mut acc = F128::ZERO;
    let mut b = lo;
    while b != 0 {
        acc += weights[b.trailing_zeros() as usize];
        b &= b - 1;
    }
    let mut b = hi;
    while b != 0 {
        acc += weights[64 + b.trailing_zeros() as usize];
        b &= b - 1;
    }
    acc
}

#[inline]
fn dot_terms(a: &[F128], p: &[F128]) -> F128 {
    a.iter().zip(p).map(|(&x, &y)| x * y).sum()
}

/// 100% VRAM-resident GPU factored L0 affine fold (`initial_k` rounds) directly from `committed_buf`!
/// Drops `committed_buf` after Round 0 and keeps BOTH `p` and `w` resident in VRAM (`GpuWhirDenseState`)
/// returning only `p_high` (`96 B`) so L1 Commit, L0 OOD, Glue, and L1 Dense Fold ALL stay in VRAM!
fn level0_factored_fold_gpu(
    pipe: &GpuPipeline,
    committed_buf: &wgpu::Buffer,
    n_live_lanes: usize,
    log_n: usize,
    initial_k: usize,
    point_claims: &[StackClaim],
    precomputed_live_pts: Option<&[&[GpuF128]]>,
    lambdas_pd: &[F128],
    rs_weights: &[([F128; 128], &[F128])],
    ps: &mut ProverState,
    claim: &mut F128,
) -> (leanvm_gpu::pipeline::GpuWhirDenseState, Vec<F128>, Vec<FoldChallenges>) {
    let log_msg_cols_0 = log_n - initial_k;
    let lane_block = 1usize << log_msg_cols_0;
    let stride = 1usize << initial_k;
    let n_pts = point_claims.len();
    let n_rs = rs_weights.len();
    assert_eq!(n_rs, 1, "expected 1 ring-switch claim");
    let n_terms = n_pts + 128 * n_rs;

    let mut a_rows: Vec<Vec<F128>> = vec![vec![F128::ZERO; n_terms]; stride];
    let mut pt_low_gpu: Vec<Vec<GpuF128>> = Vec::with_capacity(n_pts);
    for (pi, (pc, &lambda)) in point_claims.iter().zip(lambdas_pd).enumerate() {
        let StackClaim::Point { offset, low_point, .. } = pc;
        assert_eq!(*offset, 0);
        assert_eq!(low_point.len(), log_n);
        pt_low_gpu.push(low_point[..log_msg_cols_0].iter().map(|&x| to_gpu(x)).collect());
        let eq_hi = eq_table(&low_point[log_msg_cols_0..]);
        for l in 0..stride {
            a_rows[l][pi] = lambda * eq_hi[l];
        }
    }
    let (scaled_phi, rs_pt) = &rs_weights[0];
    assert_eq!(rs_pt.len(), log_n);
    let rs_low_gpu: Vec<GpuF128> = rs_pt[..log_msg_cols_0].iter().map(|&x| to_gpu(x)).collect();
    let rs_eq_hi = eq_table(&rs_pt[log_msg_cols_0..]);
    for l in 0..stride {
        let eh = rs_eq_hi[l];
        for b in 0..128 {
            a_rows[l][n_pts + b] = apply_linear_map(scaled_phi, eh * F128::from(1u128 << b));
        }
    }

    let t_l0_init = std::time::Instant::now();
    let xmul_u64: [u64; 64] = std::array::from_fn(|i| xmul_constants()[i].0);
    let pt_refs: Vec<&[GpuF128]> = pt_low_gpu.iter().map(|v| v.as_slice()).collect();
    let mut gpu_st = pipe.whir_l0_init(lane_block, n_live_lanes, initial_k, &xmul_u64, &pt_refs, &rs_low_gpu);
    let ms_init = t_l0_init.elapsed().as_secs_f64() * 1e3;

    // Round 0: GPU projection of `n_live_lanes` F64 lanes + `live_pairs` `X F` lanes!
    let t_p0 = std::time::Instant::now();
    let live_pairs = n_live_lanes.div_ceil(2);
    let proj0 = pipe.whir_l0_project_r0(&gpu_st, committed_buf, precomputed_live_pts);
    let ms_p0 = t_p0.elapsed().as_secs_f64() * 1e3;
    let mut p_cur: Vec<Vec<F128>> = proj0[..n_live_lanes]
        .iter()
        .map(|row| row.iter().map(|&v| from_gpu(v)).collect())
        .collect();
    let p_xf0: Vec<Vec<F128>> = proj0[n_live_lanes..]
        .iter()
        .map(|row| row.iter().map(|&v| from_gpu(v)).collect())
        .collect();

    let mut table0 = [F128::ZERO; 4];
    for m in 0..live_pairs {
        let l0 = 2 * m;
        let l1 = l0 + 1;
        if l1 < n_live_lanes {
            table0[0] += dot_terms(&a_rows[l0], &p_cur[l1]);
        }
        let a_sum: Vec<F128> = a_rows[l0].iter().zip(&a_rows[l1]).map(|(&x, &y)| x + y).collect();
        table0[1] += dot_terms(&a_sum, &p_cur[l0]);
        table0[2] += dot_terms(&a_rows[l0], &p_xf0[m]);
        table0[3] += dot_terms(&a_rows[l1], &p_xf0[m]);
    }
    let ch0 = fold_round(ps, &table0);
    *claim = ch0.next_claim(*claim, &table0);
    let mut rounds = Vec::with_capacity(initial_k);
    rounds.push(ch0);

    // Fold `a_rows` and `p_cur`, then fused GPU Round 0 fold + Round 1 `X F` projection!
    let FoldChallenges { alpha, beta } = ch0;
    a_rows = (0..stride / 2)
        .map(|m| {
            a_rows[2 * m]
                .iter()
                .zip(&a_rows[2 * m + 1])
                .map(|(&x, &y)| interp(x, y, alpha))
                .collect()
        })
        .collect();
    p_cur = (0..live_pairs)
        .map(|m| {
            let l0 = 2 * m;
            let l1 = l0 + 1;
            (0..n_terms)
                .map(|t| {
                    let g = if l1 < n_live_lanes { p_cur[l1][t] } else { F128::ZERO };
                    g + alpha * p_cur[l0][t] + beta * p_xf0[m][t]
                })
                .collect()
        })
        .collect();

    let t_f0 = std::time::Instant::now();
    let mut next_proj_opt =
        pipe.whir_l0_fold_r0_and_project_next(&mut gpu_st, committed_buf, to_gpu(alpha), to_gpu(beta), initial_k > 1);
    let ms_f0 = t_f0.elapsed().as_secs_f64() * 1e3;

    // Rounds `1..initial_k`: fused GPU `fold_f128` + next `project_xf_f128`!
    let t_rk = std::time::Instant::now();
    let mut cur_live = live_pairs;
    let mut cur_len = lane_block + 1;
    for r_idx in 1..initial_k {
        let pairs_live = cur_live.div_ceil(2);
        let p_xf_gpu = next_proj_opt.take().expect("projected next X F");
        let p_xf: Vec<Vec<F128>> = p_xf_gpu
            .iter()
            .map(|row| row.iter().map(|&v| from_gpu(v)).collect())
            .collect();

        let mut table = [F128::ZERO; 4];
        for m in 0..pairs_live {
            let l0 = 2 * m;
            let l1 = l0 + 1;
            if l1 < cur_live {
                table[0] += dot_terms(&a_rows[l0], &p_cur[l1]);
            }
            let a_sum: Vec<F128> = a_rows[l0].iter().zip(&a_rows[l1]).map(|(&x, &y)| x + y).collect();
            table[1] += dot_terms(&a_sum, &p_cur[l0]);
            table[2] += dot_terms(&a_rows[l0], &p_xf[m]);
            table[3] += dot_terms(&a_rows[l1], &p_xf[m]);
        }
        let ch = fold_round(ps, &table);
        *claim = ch.next_claim(*claim, &table);
        rounds.push(ch);

        let FoldChallenges { alpha, beta } = ch;
        let next_stride = a_rows.len() / 2;
        a_rows = (0..next_stride)
            .map(|m| {
                a_rows[2 * m]
                    .iter()
                    .zip(&a_rows[2 * m + 1])
                    .map(|(&x, &y)| interp(x, y, alpha))
                    .collect()
            })
            .collect();
        p_cur = (0..pairs_live)
            .map(|m| {
                let l0 = 2 * m;
                let l1 = l0 + 1;
                (0..n_terms)
                    .map(|t| {
                        let g = if l1 < cur_live { p_cur[l1][t] } else { F128::ZERO };
                        g + alpha * p_cur[l0][t] + beta * p_xf[m][t]
                    })
                    .collect()
            })
            .collect();

        let has_next = r_idx + 1 < initial_k;
        next_proj_opt = pipe.whir_l0_fold_f128_and_project_next(
            &mut gpu_st,
            cur_live,
            cur_len,
            to_gpu(alpha),
            to_gpu(beta),
            has_next,
        );
        cur_live = pairs_live;
        cur_len += 1;
    }

    let ms_rk = t_rk.elapsed().as_secs_f64() * 1e3;
    assert_eq!(cur_live, 1);
    assert_eq!(a_rows.len(), 1);
    let t_lf = std::time::Instant::now();
    let a0_gpu: Vec<GpuF128> = a_rows[0].iter().map(|&x| to_gpu(x)).collect();
    let (dense_st, p_high_gpu) = pipe.whir_l0_lift_resident(gpu_st, cur_len, &a0_gpu);
    let ms_lf = t_lf.elapsed().as_secs_f64() * 1e3;
    if log_n >= 26 && std::env::var("PROFILE_DETAIL").is_ok() {
        println!("       [L0 detail] init={ms_init:.1}ms, proj0={ms_p0:.1}ms, f0+p1={ms_f0:.1}ms, r1..5={ms_rk:.1}ms, lift={ms_lf:.1}ms");
    }
    let p_high: Vec<F128> = p_high_gpu.into_iter().map(from_gpu).collect();
    (dense_st, p_high, rounds)
}

#[inline]
fn deinterleave(x: &[F128; 16]) -> ([F128; 8], [F128; 8]) {
    let [lo, hi] = x.as_chunks::<8>().0 else { unreachable!() };
    let (even, odd) = F128x8::even_odd(F128x8::from_array(lo), F128x8::from_array(hi));
    (even.to_array(), odd.to_array())
}

#[inline]
fn adjacent_dots(f: &[F128], b: &[F128]) -> (Acc8, Acc8) {
    let (f16, f_r) = f.as_chunks::<16>();
    let (b16, b_r) = b.as_chunks::<16>();
    let (mut u_0, mut u_2) = (Acc8::ZERO, Acc8::ZERO);
    for (x, y) in f16.iter().zip(b16) {
        let ((f0, f1), (b0, b1)) = (deinterleave(x), deinterleave(y));
        let (t_0, t_2) = msg_terms8_ext(&f0, &f1, &b0, &b1);
        u_0 ^= t_0;
        u_2 ^= t_2;
    }
    let (mut r_0, mut r_2) = (F128Unreduced::ZERO, F128Unreduced::ZERO);
    for (p, q) in f_r.as_chunks::<2>().0.iter().zip(b_r.as_chunks::<2>().0.iter()) {
        r_0 ^= p[0].mul_unreduced(q[0]);
        r_2 ^= (p[0] + p[1]).mul_unreduced(q[0] + q[1]);
    }
    u_0 ^= Acc8::from(r_0);
    u_2 ^= Acc8::from(r_2);
    (u_0, u_2)
}

fn round_msg_lsb(f: &[F128], b: &[F128]) -> (F128, F128) {
    let n = f.len();
    let dots = |c: usize| {
        let at = c * ROUND_CHUNK..(c * ROUND_CHUNK + ROUND_CHUNK).min(n);
        adjacent_dots(&f[at.clone()], &b[at])
    };
    let add = |(mut a0, mut a2): (Acc8, Acc8), (c0, c2): (Acc8, Acc8)| {
        a0 ^= c0;
        a2 ^= c2;
        (a0, a2)
    };
    let n_tasks = n.div_ceil(ROUND_CHUNK);
    let (u_0, u_2) = if n / 2 < PAR_THRESHOLD {
        (0..n_tasks).map(dots).fold((Acc8::ZERO, Acc8::ZERO), add)
    } else {
        parallel::map_reduce(n_tasks, || (Acc8::ZERO, Acc8::ZERO), dots, add)
    };
    (u_0.reduce(), u_2.reduce())
}

fn fold_pairs_lsb(x: &[F128], r: F128) -> Vec<F128> {
    let half = x.len() / 2;
    let mut out = vec![F128::ZERO; half];
    let (o8, o_r) = out.as_chunks_mut::<8>();
    let (x16, x_r) = x.as_chunks::<16>();
    for (d, c) in o8.iter_mut().zip(x16) {
        let (even, odd) = deinterleave(c);
        *d = fold_pairs8_ext(&even, &odd, r);
    }
    for (d, p) in o_r.iter_mut().zip(x_r.as_chunks::<2>().0.iter()) {
        *d = interp(p[0], p[1], r);
    }
    out
}

fn tail_sumcheck(ps: &mut ProverState, mut f: Vec<F128>, mut w: Vec<F128>, mut claim: F128) {
    let rounds = f.len().ilog2();
    for _ in 0..rounds {
        let (u_0, u_2) = round_msg_lsb(&f, &w);
        ps.add_round_poly(&[u_0, F128::ZERO, u_2], false);
        let r = ps.sample();
        let b = claim + u_2;
        claim = (u_2 * r + b) * r + u_0;
        f = fold_pairs_lsb(&f, r);
        w = fold_pairs_lsb(&w, r);
    }
}

fn sample_queries_ordered(ch: &mut ProverState, block_len: usize, count: usize) -> Vec<usize> {
    let d = block_len.trailing_zeros() as usize;
    let per = 128 / d;
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let [c0, c1] = ch.sample().to_limbs();
        let word = c0 as u128 | (c1 as u128) << 64;
        for j in 0..per.min(count - out.len()) {
            out.push((word >> (j * d)) as usize & (block_len - 1));
        }
    }
    out
}

fn glue<const N: usize>(w: &mut [F128], claim: &mut F128, pending: [(Vec<F128>, F128); N], lambda: F128) {
    let scalars = &powers(lambda, N + 1)[1..];
    for ((b_new, value), &scalar) in pending.iter().zip(scalars) {
        assert_eq!(b_new.len(), w.len());
        *claim += scalar * *value;
    }
    let chunk = parallel::recommended_chunk_size(w.len());
    parallel::chunks_mut(w, chunk, |i, acc| {
        let at = i * chunk..i * chunk + acc.len();
        for ((b_new, _), &scalar) in pending.iter().zip(scalars) {
            for (a, &v) in acc.iter_mut().zip(&b_new[at.clone()]) {
                *a += scalar * v;
            }
        }
    });
}

// ===========================================================================
// Merkle helpers (L0 GPU CutTree opening + small deeper-level Ligero commits)
// ===========================================================================

#[inline]
fn tree_start(num_leaves: usize, level: usize) -> usize {
    2 * num_leaves - ((2 * num_leaves) >> level)
}

fn hash_padded_leaves(rows: &[F64], row_words: usize, leaf_words: usize) -> Vec<Hash> {
    let n = rows.len() / row_words;
    let row_bytes = row_words * 8;
    let leaf_bytes = leaf_words * 8;
    let zero_blocks = (leaf_bytes - row_bytes) / RATE;
    let state = zero_prefix_state(zero_blocks);
    let image = leaf_bytes - zero_blocks * RATE;

    let mut out = primitives::uninit_vec::<Hash>(n);
    let chunk = if n >= 1024 { 256 } else { n.max(1) };
    parallel::chunks_mut(&mut out, chunk, |ci, out_c| {
        let start = ci * chunk;
        let cnt = out_c.len();
        let out_bytes: &mut [MaybeUninit<u8>] =
            unsafe { std::slice::from_raw_parts_mut(out_c.as_mut_ptr().cast(), cnt * OUT_LEN) };
        let src_rows = &rows[start * row_words..(start + cnt) * row_words];
        if image == row_bytes {
            let src: &[u8] = primitives::cast_slice(src_rows);
            hash_many_from_state_uninit(src, row_bytes, &state, out_bytes);
        } else {
            let mut staged = vec![0u8; cnt * image];
            let pad = image - row_bytes;
            let src: &[u8] = primitives::cast_slice(src_rows);
            for i in 0..cnt {
                staged[i * image + pad..i * image + image].copy_from_slice(&src[i * row_bytes..(i + 1) * row_bytes]);
            }
            hash_many_from_state_uninit(&staged, image, &state, out_bytes);
        }
    });
    unsafe { primitives::assume_init_vec(out) }
}

fn hash_internal_level(children: &[Hash]) -> Vec<Hash> {
    let n_parents = children.len() / 2;
    let mut out = primitives::uninit_vec::<Hash>(n_parents);
    let chunk = if n_parents >= 1024 { 256 } else { n_parents.max(1) };
    parallel::chunks_mut(&mut out, chunk, |ci, out_c| {
        let start = ci * chunk;
        let cnt = out_c.len();
        let out_bytes: &mut [MaybeUninit<u8>] =
            unsafe { std::slice::from_raw_parts_mut(out_c.as_mut_ptr().cast(), cnt * OUT_LEN) };
        let src_ch = &children[2 * start..2 * (start + cnt)];
        let src: &[u8] = unsafe { std::slice::from_raw_parts(src_ch.as_ptr().cast(), src_ch.len() * OUT_LEN) };
        hash_many_from_state_uninit(src, 2 * OUT_LEN, &ZERO_STATE, out_bytes);
    });
    unsafe { primitives::assume_init_vec(out) }
}

/// Open L0 queries directly from GPU `cw_buf` + GPU-computed `cut_nodes`!
fn open_l0_from_gpu(
    pipe: &GpuPipeline,
    cw_buf: &wgpu::Buffer,
    cut_nodes: &[Hash],
    cut: usize,
    num_leaves: usize,
    row_words: usize,
    n_lanes: usize,
    leaf_words: usize,
    queries: &[usize],
) -> (Vec<F128>, Vec<MerklePath>) {
    let mut groups: Vec<usize> = queries.iter().map(|&q| q >> cut).collect();
    groups.sort_unstable();
    groups.dedup();
    let group_size = 1usize << cut;
    let group_positions: Vec<usize> = groups
        .iter()
        .flat_map(|&g| (g << cut)..((g + 1) << cut))
        .collect();

    // Read ONLY the queried leaf-group rows from VRAM `cw_buf`!
    let group_rows_u64 = pipe.readback_cw_rows(cw_buf, &group_positions, row_words);
    let group_rows: Vec<F64> = group_rows_u64.into_iter().map(F64).collect();

    // Rehash levels `0..cut` locally for just the opened leaf groups (tiny: ~0.5 ms!)
    let n_local = group_positions.len();
    let mut local_levels: Vec<Vec<Hash>> = Vec::with_capacity(cut);
    if cut > 0 && n_local > 0 {
        let mut cur = hash_padded_leaves(&group_rows, row_words, leaf_words);
        for _ in 0..cut {
            let next = hash_internal_level(&cur);
            local_levels.push(cur);
            cur = next;
        }
    }

    let fetched_row = |q: usize| -> &[F64] {
        let k = group_positions.binary_search(&q).expect("queried row");
        &group_rows[k * row_words..(k + 1) * row_words]
    };
    let live_image = |q: usize| -> &[F64] { &fetched_row(q)[row_words - n_lanes..] };
    let leading_zeros = leaf_words - n_lanes;

    let mut rows = Vec::with_capacity(queries.len() * leaf_words);
    for &q in queries {
        let zeros = std::iter::repeat_n(F128::ZERO, leading_zeros);
        rows.extend(live_image(q).iter().rev().map(|&k| F128::from(k)).chain(zeros));
    }

    let cut_base = tree_start(num_leaves, cut);
    let node = |level: usize, i: usize| -> Hash {
        if level >= cut {
            cut_nodes[tree_start(num_leaves, level) - cut_base + i]
        } else {
            let width = group_size >> level;
            let grp = groups.binary_search(&(i / width)).expect("opened group");
            local_levels[level][grp * width + (i % width)]
        }
    };
    // Emit full `leaf_words` image (`leading_zeros` zeros followed by `n_lanes` reversed live lanes)
    // matching `commit(&committed_full_64_lanes, ...)` byte-for-byte!
    let paths = fiat_shamir::merkle::open(num_leaves, queries, leaf_words, node, |q| {
        std::iter::repeat_n(0u64, leading_zeros).chain(live_image(q).iter().map(|w| w.0))
    });
    (rows, paths)
}

/// Deeper-level small Ligero commitment (`level >= 1`, `block_len <= 2^15`) on CPU.
struct SmallLigero {
    codeword: Vec<F128>,
    tree: Vec<Hash>,
    block_len: usize,
    num_interleaved: usize,
}

impl SmallLigero {
    fn commit(poly: &[F128], log_msg_cols: usize, log_num_interleaved: usize, log_inv_rate: usize) -> Self {
        let msg_cols = 1usize << log_msg_cols;
        let num_interleaved = 1usize << log_num_interleaved;
        let log_block = log_msg_cols + log_inv_rate;
        let block_len = 1usize << log_block;
        assert_eq!(poly.len(), msg_cols * num_interleaved);

        let ntt = AdditiveNttF64::standard(log_block);
        let mut cw: Vec<F128> = poly.iter().copied().cycle().take(block_len * num_interleaved).collect();
        let row_stride = num_interleaved;
        for layer in log_inv_rate..log_block {
            let half = 1usize << (log_block - 1 - layer);
            let n_blocks = 1usize << layer;
            let block_elems = 2 * half * row_stride;
            if n_blocks >= 8 && cw.len() >= PAR_THRESHOLD {
                parallel::chunks_mut(&mut cw, block_elems, |block, slice| {
                    let tw = ntt.twiddle(layer, block);
                    let (top, bot) = slice.split_at_mut(half * row_stride);
                    for (u, v) in top.iter_mut().zip(bot.iter_mut()) {
                        let nu = *u + v.mul_base(tw);
                        *v += nu;
                        *u = nu;
                    }
                });
            } else {
                for block in 0..n_blocks {
                    let tw = ntt.twiddle(layer, block);
                    let base = block * block_elems;
                    let (top, bot) = cw[base..base + block_elems].split_at_mut(half * row_stride);
                    let len = half * row_stride;
                    if len >= PAR_THRESHOLD {
                        let chunk = parallel::recommended_chunk_size(len);
                        let top_addr = top.as_mut_ptr() as usize;
                        let bot_addr = bot.as_mut_ptr() as usize;
                        parallel::for_each(len.div_ceil(chunk), |ci| {
                            let start = ci * chunk;
                            let end = (start + chunk).min(len);
                            let tp = top_addr as *mut F128;
                            let bp = bot_addr as *mut F128;
                            unsafe {
                                for i in start..end {
                                    let u = *tp.add(i);
                                    let v = *bp.add(i);
                                    let nu = u + v.mul_base(tw);
                                    *bp.add(i) = v + nu;
                                    *tp.add(i) = nu;
                                }
                            }
                        });
                    } else {
                        for (u, v) in top.iter_mut().zip(bot.iter_mut()) {
                            let nu = *u + v.mul_base(tw);
                            *v += nu;
                            *u = nu;
                        }
                    }
                }
            }
        }

        let row_words = 2 * num_interleaved;
        let cw_f64: &[F64] = primitives::cast_slice(&cw);
        let mut tree = Vec::with_capacity(2 * block_len - 1);
        let mut level = hash_padded_leaves(cw_f64, row_words, row_words);
        tree.extend_from_slice(&level);
        while level.len() > 1 {
            level = hash_internal_level(&level);
            tree.extend_from_slice(&level);
        }

        Self {
            codeword: cw,
            tree,
            block_len,
            num_interleaved,
        }
    }

    fn root(&self) -> Hash {
        *self.tree.last().unwrap()
    }

    fn open(&self, queries: &[usize]) -> (Vec<F128>, Vec<MerklePath>) {
        let mut rows = Vec::with_capacity(queries.len() * self.num_interleaved);
        for &q in queries {
            rows.extend_from_slice(&self.codeword[q * self.num_interleaved..(q + 1) * self.num_interleaved]);
        }
        let cw_f64: &[F64] = primitives::cast_slice(&self.codeword);
        let row_words = 2 * self.num_interleaved;
        let node = |level: usize, i: usize| -> Hash { self.tree[tree_start(self.block_len, level) + i] };
        let paths = fiat_shamir::merkle::open(self.block_len, queries, row_words, node, |q| {
            cw_f64[q * row_words..(q + 1) * row_words].iter().map(|w| w.0)
        });
        (rows, paths)
    }
}

// ===========================================================================
// Ring-switch map + parallel weight fill (matches `pcs::ring_switch` bit-for-bit)
// ===========================================================================

fn apply_rs_map(value: F128, challenges: &[F128; 16]) -> F128 {
    let (f, g) = challenges.split_at(8);
    let mut frobenius = value;
    let mut psi = F128::ZERO;
    for &g_b in g {
        psi += g_b * frobenius;
        frobenius = frobenius.square();
    }
    let mut phi = F128::ZERO;
    for &f_p in f {
        phi += f_p * psi;
        for _ in 0..8 {
            psi = psi.square();
        }
    }
    phi
}

fn build_rs_coordinate_weights(challenges: &[F128; 16]) -> [F128; 128] {
    std::array::from_fn(|w| apply_rs_map(F128::from(1u128 << w), challenges))
}

fn transpose_s_hat(s_hat_v: &[F128; 64]) -> [F64; 128] {
    let mut s_hat_u = [F64::ZERO; 128];
    for (i, elem) in s_hat_v.iter().enumerate() {
        let mut bits = u128::from(*elem);
        while bits != 0 {
            s_hat_u[bits.trailing_zeros() as usize].0 |= 1u64 << i;
            bits &= bits - 1;
        }
    }
    s_hat_u
}

/// GPU-backed Ligero commitment for WHIR levels `>= 1` (NTT + CutTree Merkle in VRAM, opens ONLY queried leaf groups!)
struct GpuLigero {
    cw_buf: wgpu::Buffer,
    cut_nodes: Vec<Hash>,
    cut: usize,
    block_len: usize,
    num_interleaved: usize,
}

impl Drop for GpuLigero {
    fn drop(&mut self) {
        self.cw_buf.destroy();
    }
}

impl GpuLigero {
    fn commit_from_vram(
        pipe: &GpuPipeline,
        p_buf: &wgpu::Buffer,
        log_msg_cols: usize,
        log_num_interleaved: usize,
        log_inv_rate: usize,
    ) -> Self {
        let num_interleaved = 1usize << log_num_interleaved;
        let log_block = log_msg_cols + log_inv_rate;
        let block_len = 1usize << log_block;
        let row_words = 2 * num_interleaved;
        let cut = if block_len >= 4096 { 4 } else { 0 };
        let cw_buf = pipe.ntt_encode_interleaved_gpu_k(p_buf, log_msg_cols, num_interleaved, log_inv_rate);
        let (_root, cut_nodes, _ms) = pipe.merkle_commit_gpu_with_tree(&cw_buf, block_len, row_words, row_words, cut);
        Self {
            cw_buf,
            cut_nodes,
            cut,
            block_len,
            num_interleaved,
        }
    }

    fn commit_from_slice(
        pipe: &GpuPipeline,
        poly: &[F128],
        log_msg_cols: usize,
        log_num_interleaved: usize,
        log_inv_rate: usize,
    ) -> Self {
        let poly_gpu: Vec<GpuF128> = poly.iter().map(|&x| to_gpu(x)).collect();
        let p_buf = pipe.upload_f128_buffer("whir_lx_poly", &poly_gpu);
        Self::commit_from_vram(pipe, &p_buf, log_msg_cols, log_num_interleaved, log_inv_rate)
    }

    fn root(&self) -> Hash {
        *self.cut_nodes.last().unwrap()
    }

    fn open(&self, pipe: &GpuPipeline, queries: &[usize]) -> (Vec<F128>, Vec<MerklePath>) {
        let row_words = 2 * self.num_interleaved;
        let cut = self.cut;
        let group_size = 1usize << cut;

        let mut groups: Vec<usize> = queries.iter().map(|&q| q >> cut).collect();
        groups.sort_unstable();
        groups.dedup();
        let group_positions: Vec<usize> = groups
            .iter()
            .flat_map(|&g| (g << cut)..((g + 1) << cut))
            .collect();

        let group_rows_u64 = pipe.readback_cw_rows(&self.cw_buf, &group_positions, row_words);
        let group_rows: Vec<F64> = group_rows_u64.iter().map(|&w| F64(w)).collect();

        let mut local_levels: Vec<Vec<Hash>> = Vec::with_capacity(cut);
        if cut > 0 && !group_positions.is_empty() {
            let mut cur = hash_padded_leaves(&group_rows, row_words, row_words);
            for _ in 0..cut {
                let next = hash_internal_level(&cur);
                local_levels.push(cur);
                cur = next;
            }
        }

        let fetched_row = |q: usize| -> &[u64] {
            let k = group_positions.binary_search(&q).expect("queried row");
            &group_rows_u64[k * row_words..(k + 1) * row_words]
        };
        let mut rows = Vec::with_capacity(queries.len() * self.num_interleaved);
        for &q in queries {
            let r = fetched_row(q);
            for j in 0..self.num_interleaved {
                rows.push(F128::new(r[2 * j], r[2 * j + 1]));
            }
        }

        let cut_base = tree_start(self.block_len, cut);
        let node = |level: usize, i: usize| -> Hash {
            if level >= cut {
                self.cut_nodes[tree_start(self.block_len, level) - cut_base + i]
            } else {
                let width = group_size >> level;
                let grp = groups.binary_search(&(i / width)).expect("opened group");
                local_levels[level][grp * width + (i % width)]
            }
        };
        let paths = fiat_shamir::merkle::open(self.block_len, queries, row_words, node, |q| {
            fetched_row(q).iter().copied()
        });
        (rows, paths)
    }
}

enum LevelWitness {
    Gpu(GpuLigero),
    Cpu(SmallLigero),
}

impl LevelWitness {
    fn block_len(&self) -> usize {
        match self {
            Self::Gpu(g) => g.block_len,
            Self::Cpu(c) => c.block_len,
        }
    }

    fn root(&self) -> Hash {
        match self {
            Self::Gpu(g) => g.root(),
            Self::Cpu(c) => c.root(),
        }
    }

    fn open(&self, pipe: &GpuPipeline, queries: &[usize]) -> (Vec<F128>, Vec<MerklePath>) {
        match self {
            Self::Gpu(g) => g.open(pipe, queries),
            Self::Cpu(c) => c.open(queries),
        }
    }
}

// ===========================================================================
// Public GPU-backed stacked WHIR opener
// ===========================================================================

pub fn open_batch_mixed_whir_stacked_gpu(
    pipe: &GpuPipeline,
    cw_buf: &wgpu::Buffer,
    l0_cut_nodes: &[Hash],
    l0_cut: usize,
    l0_row_words: usize,
    n_live_lanes: usize,
    ps: &mut ProverState,
    log_n: usize,
    committed_buf: &wgpu::Buffer,
    config: &ProverConfig,
    point_claims: &[StackClaim],
    precomputed_live_pts: Option<&[&[GpuF128]]>,
    ring: &RingSwitchOpen,
) {
    assert!(ring.claims.len() + point_claims.len() <= MAX_STACKED_CLAIMS);

    // 1. Ring-switch reduction (slices already provided by GPU `open_inputs`!)
    let mut s_hat_vs: Vec<[F128; 64]> = Vec::with_capacity(ring.claims.len());
    for claim in &ring.claims {
        let slices: [F128; 64] = claim
            .s_hat_v
            .as_ref()
            .expect("ring-switch slices precomputed")
            .as_slice()
            .try_into()
            .expect("64 slices");
        s_hat_vs.push(slices);
    }
    ps.grind(BATCH_GRINDING_BITS);
    let map_challenges: [F128; 16] = std::array::from_fn(|_| ps.sample());
    let coordinate_weights = build_rs_coordinate_weights(&map_challenges);

    let lambdas = powers(ps.sample(), ring.claims.len() + point_claims.len());
    let (lambdas_rs, lambdas_pd) = lambdas.split_at(ring.claims.len());

    let mut claim = F128::ZERO;
    let mut rs_weights: Vec<([F128; 128], &[F128])> = Vec::with_capacity(ring.claims.len());
    for ((slices, rc), &lambda) in s_hat_vs.iter().zip(&ring.claims).zip(lambdas_rs) {
        let s_hat_u = transpose_s_hat(slices);
        let sumcheck_claim = inner_product_base_ext(&s_hat_u, &coordinate_weights);
        claim += lambda * sumcheck_claim;
        let scaled = coordinate_weights.map(|x| lambda * x);
        rs_weights.push((scaled, &rc.suffix_point));
    }
    for (pc, &lambda) in point_claims.iter().zip(lambdas_pd) {
        claim += lambda * pc.value();
    }

    // 2. 100% VRAM-Resident GPU Factored 130-Term L0 Affine Fold (`whir_l0.wgsl`)!
    let shapes = config.level_shapes(log_n);
    let initial_k = config.initial_k;
    let log_msg_cols_0 = log_n - initial_k;
    let num_interleaved_0 = 1usize << initial_k;
    let block_len_0 = 1usize << (log_msg_cols_0 + config.log_inv_rates[0]);

    let t_whir_all = std::time::Instant::now();
    let (dense_st, p_high_0, mut rounds) = level0_factored_fold_gpu(
        pipe,
        committed_buf,
        n_live_lanes,
        log_n,
        initial_k,
        point_claims,
        precomputed_live_pts,
        lambdas_pd,
        &rs_weights,
        ps,
        &mut claim,
    );
    let l0_fold_ms = t_whir_all.elapsed().as_secs_f64() * 1e3;

    // 3. Level 0 Commit (L1 in VRAM!) + Level 0 OOD (VRAM!) + L0 Open + Induce + GPU Glue + GPU Level 1 Dense Fold!
    let r = config.level_steps;
    assert!(r >= 1, "WHIR config must have at least 1 folding level");
    let mu0 = log_msg_cols_0;
    let k1 = shapes.ks[1];

    let t_cm = std::time::Instant::now();
    let wtns_l1 = LevelWitness::Gpu(GpuLigero::commit_from_vram(
        pipe,
        &dense_st.f_a,
        mu0 - k1,
        k1,
        config.log_inv_rates[1],
    ));
    let l1_commit_ms = t_cm.elapsed().as_secs_f64() * 1e3;
    ps.add_root(&wtns_l1.root());
    ps.add_scalars(&p_high_0);

    let t_o = std::time::Instant::now();
    ps.grind(OOD_GRINDING_BITS);
    let ood_pt0 = ps.sample_vec(mu0);
    let ood_pt0_gpu: Vec<GpuF128> = ood_pt0.iter().map(|&x| to_gpu(x)).collect();
    let (eq0_buf, y0_gpu) = pipe.whir_ood_dot_gpu(&dense_st, &ood_pt0_gpu);
    let y0 = from_gpu(y0_gpu);
    ps.add_scalar(y0);
    let l0_ood_ms = t_o.elapsed().as_secs_f64() * 1e3;

    let t_q = std::time::Instant::now();
    ps.grind(QUERY_GRINDING_BITS);
    let queries0 = sample_queries_ordered(ps, block_len_0, config.queries[0]);
    let lambda0 = ps.sample();
    let weights0 = powers(lambda0, queries0.len());
    let (rows0, paths0) = open_l0_from_gpu(
        pipe,
        cw_buf,
        l0_cut_nodes,
        l0_cut,
        block_len_0,
        l0_row_words,
        n_live_lanes,
        num_interleaved_0,
        &queries0,
    );
    ps.hint_merkle(paths0);
    let values0: Vec<F128> = rows0
        .chunks_exact(1 << rounds.len())
        .zip(&queries0)
        .map(|(row, &q)| {
            let x = F64(q as u64);
            let what = novel_basis_at(x, mu0);
            fold_row(row.iter().copied(), &rounds, x) + novel_sum_at(&p_high_0, 1 << mu0, &what)
        })
        .collect();
    let enforced0 = values0.iter().zip(&weights0).map(|(&v, &wt)| v * wt).sum();
    let log_rate0 = block_len_0.ilog2() as usize - mu0;
    let weights0_gpu: Vec<GpuF128> = weights0.iter().map(|&w| to_gpu(w)).collect();
    let basis0_buf = pipe.induce_basis_gpu_buf_k(mu0, log_rate0, &queries0, &weights0_gpu);
    claim += lambda0 * y0 + lambda0.square() * enforced0;
    let l0_open_induce_ms = t_q.elapsed().as_secs_f64() * 1e3;

    // 4. GPU Level 1 Dense Affine Fold (`k1` rounds entirely in VRAM, reading back ONLY `2^(mu0-k1)` elems = 256 KiB!)
    let t_l1d = std::time::Instant::now();
    let mut dense_st = dense_st;
    let mut stride_d = 1usize << k1;
    let low_d = (1usize << mu0) / stride_d;
    let mut n_cols_d = low_d;
    let mut tbl_gpu =
        pipe.whir_glue_buf_and_dense_table0_gpu(&dense_st, &eq0_buf, &basis0_buf, to_gpu(lambda0), stride_d);
    basis0_buf.destroy();
    eq0_buf.destroy();
    rounds.clear();
    let mut p_opt: Option<Vec<F128>> = None;
    let mut w_opt: Option<Vec<F128>> = None;
    for r_i in 0..k1 {
        let table = tbl_gpu.map(from_gpu);
        let ch = fold_round(ps, &table);
        claim = ch.next_claim(claim, &table);
        rounds.push(ch);
        let has_next = r_i + 1 < k1;
        let (next_tbl, fin_pw) = pipe.whir_dense_fold_step_gpu(
            &mut dense_st,
            n_cols_d,
            low_d,
            stride_d,
            to_gpu(ch.alpha),
            to_gpu(ch.beta),
            has_next,
        );
        if let Some(nt) = next_tbl {
            tbl_gpu = nt;
        }
        if let Some((fg, wg)) = fin_pw {
            p_opt = Some(fg.into_iter().map(from_gpu).collect());
            w_opt = Some(wg.into_iter().map(from_gpu).collect());
        }
        n_cols_d += 1;
        stride_d /= 2;
    }
    drop(dense_st);
    let mut p = p_opt.expect("L1 GPU dense output p");
    let mut w = w_opt.expect("L1 GPU dense output w");
    let l1_dense_gpu_ms = t_l1d.elapsed().as_secs_f64() * 1e3;

    let mut rest_levels_ms = 0.0;
    let mut wtns_prev: Option<LevelWitness> = Some(wtns_l1);

    // 5. Remaining small WHIR levels `1..=r` (`p.len() <= 16K`, `< 5 ms` total on CPU!)
    for level in 1..=r {
        if level > 1 {
            let t_lv = std::time::Instant::now();
            let level_k = shapes.ks[level];
            let mut d = Dense {
                f: p,
                w,
                stride: 1 << level_k,
            };
            rounds.clear();
            for _ in 0..level_k {
                let table = d.table();
                let ch = fold_round(ps, &table);
                claim = ch.next_claim(claim, &table);
                d.fold(&ch);
                rounds.push(ch);
            }
            (p, w) = (d.f, d.w);
            rest_levels_ms += t_lv.elapsed().as_secs_f64() * 1e3;
        }
        let mu = w.len().ilog2() as usize;
        assert_eq!(p.len(), (1 << mu) + rounds.len());
        let block_len = wtns_prev.as_ref().unwrap().block_len();

        if level == r {
            let t_fin = std::time::Instant::now();
            ps.add_scalars(&p);
            ps.grind(QUERY_GRINDING_BITS);
            let queries = sample_queries_ordered(ps, block_len, config.queries[level]);
            let wtns = wtns_prev.as_ref().expect("final level > 0");
            let (_rows, paths) = wtns.open(pipe, &queries);
            ps.hint_merkle(paths);
            p.truncate(1 << mu);
            tail_sumcheck(ps, p, w, claim);
            rest_levels_ms += t_fin.elapsed().as_secs_f64() * 1e3;
            if log_n >= 26 && std::env::var("PROFILE_DETAIL").is_ok() {
                println!(
                    "       [whir profile] L0_gpu={l0_fold_ms:.1}ms, L1_commit_gpu={l1_commit_ms:.1}ms (k1={k1}, rate1={}), L0_ood={l0_ood_ms:.1}ms, L0_open+induce={l0_open_induce_ms:.1}ms, L1_dense_gpu={l1_dense_gpu_ms:.1}ms, L2..r={rest_levels_ms:.1}ms",
                    config.log_inv_rates[1]
                );
            }
            return;
        }

        let p_high = p.split_off(1 << mu);
        let k_next = shapes.ks[level + 1];
        let rate_next = config.log_inv_rates[level + 1];
        let t_cm = std::time::Instant::now();
        let t_lv_cm = std::time::Instant::now();
        let wtns_next = if (mu - k_next + rate_next) >= 12 {
            LevelWitness::Gpu(GpuLigero::commit_from_slice(pipe, &p, mu - k_next, k_next, rate_next))
        } else {
            LevelWitness::Cpu(SmallLigero::commit(&p, mu - k_next, k_next, rate_next))
        };
        let lv_cm_ms = t_lv_cm.elapsed().as_secs_f64() * 1e3;
        ps.add_root(&wtns_next.root());
        ps.add_scalars(&p_high);

        ps.grind(OOD_GRINDING_BITS);
        let eq = eq_table(&ps.sample_vec(mu));
        let y = parallel::map_reduce(
            p.len().div_ceil(ROUND_CHUNK),
            || F128::ZERO,
            |t| {
                let at = t * ROUND_CHUNK..((t + 1) * ROUND_CHUNK).min(p.len());
                p[at.clone()].iter().zip(&eq[at]).map(|(&a, &b)| a * b).sum()
            },
            |a, b| a + b,
        );
        ps.add_scalar(y);

        ps.grind(QUERY_GRINDING_BITS);
        let queries = sample_queries_ordered(ps, block_len, config.queries[level]);
        let lambda = ps.sample();
        let weights = powers(lambda, queries.len());

        let t_lv_op = std::time::Instant::now();
        let (rows, paths) = wtns_prev.as_ref().unwrap().open(pipe, &queries);
        ps.hint_merkle(paths);

        let values: Vec<F128> = rows
            .chunks_exact(1 << rounds.len())
            .zip(&queries)
            .map(|(row, &q)| {
                let x = F64(q as u64);
                let what = novel_basis_at(x, mu);
                fold_row(row.iter().copied(), &rounds, x) + novel_sum_at(&p_high, 1 << mu, &what)
            })
            .collect();
        let enforced = values.iter().zip(&weights).map(|(&v, &wt)| v * wt).sum();
        let log_rate = block_len.ilog2() as usize - mu;
        let basis = if block_len >= 16384 {
            let w_gpu: Vec<GpuF128> = weights.iter().map(|&w| to_gpu(w)).collect();
            let b_buf = pipe.induce_basis_gpu_buf_k(mu, log_rate, &queries, &w_gpu);
            let out: Vec<F128> = pipe
                .readback_f128_slice(&b_buf, 1usize << mu)
                .into_iter()
                .map(from_gpu)
                .collect();
            b_buf.destroy();
            out
        } else {
            induce_basis_via_ntt(mu, log_rate, &queries, &weights)
        };
        let lv_op_ms = t_lv_op.elapsed().as_secs_f64() * 1e3;
        glue(&mut w, &mut claim, [(eq, y), (basis, enforced)], lambda);
        let lv_tot_ms = t_cm.elapsed().as_secs_f64() * 1e3;
        rest_levels_ms += lv_tot_ms;
        if log_n >= 26 && std::env::var("PROFILE_DETAIL").is_ok() {
            println!("       [L{level} detail] mu={mu}, k_next={k_next}, rate_next={rate_next}, commit={lv_cm_ms:.1}ms, open+ind={lv_op_ms:.1}ms, tot={lv_tot_ms:.1}ms");
        }

        wtns_prev = Some(wtns_next);
    }
}
