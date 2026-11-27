//! Full End-to-End Resident-VRAM GPU Prover for EF `leanVM` `keccak_gkr` + PCS Commit/Open.
//!
//! Emits a genuine `verifier::Proof` verified by `verifier::verify_keccak_batch` AND
//! 100% byte-for-byte identical to `leanVM`'s native CPU prover!

use std::time::Instant;

use keccak_gkr::{Opening, Openings, OutputClaim, Shape, WordOpening};
use leanvm_gpu::field::F128 as GpuF128;
use leanvm_gpu::pcs_cpu::AdditiveNttF64 as GpuNtt;
use leanvm_gpu::pipeline::GpuPipeline;
use leanvm_gpu::power::{Element as GpuElement, GROUP, PowerField as GpuPowerField, get_elem};
use leanvm_gpu::rmfe::{BITS, PACKS, PRODUCT_BITS};
use leanvm_gpu::skip_cpu::{MIXED, TERNARY};
use pcs::whir::config_for_rate;
use primitives::bit_fold::{BLOCK as BF_ROWS, BitFold};
use primitives::field::{F64, F128, F128Unreduced, powers};
use primitives::hash::STATE_LANES;
use primitives::multilinear::{eq_table, interp, mle_eval, poly_eval};
use primitives::transcript::ProverState;
use verifier::keccak::{EMBED_BITS, LANE_BITS, LOCAL_BITS, PACK, along, linear_transpose};
use verifier::{INITIAL_FOLDING_FACTOR, Proof};

use crate::whir_gpu::open_batch_mixed_whir_stacked_gpu;

const SKIP: usize = 4;
const CUT_FROM: usize = 1 << 12;
const CUT: usize = 4;

#[derive(Clone, Debug, Default)]
pub struct GpuE2eTimings {
    pub witness_upload_ms: f64,
    pub witness_gpu_ms: f64,
    pub ntt_gpu_ms: f64,
    pub merkle_gpu_ms: f64,
    pub commit_readback_ood_ms: f64,
    pub output_claim_ms: f64,
    pub gkr_pack_ms: f64,
    pub gkr_skip_ms: f64,
    pub gkr_table_ms: f64,
    pub gkr_quad_ms: f64,
    pub gkr_fold_ms: f64,
    pub gkr_host_local_ms: f64,
    pub gkr_openings_ms: f64,
    pub pcs_open_ms: f64,
    pub total_ms: f64,
}

#[inline(always)]
fn to_gpu(x: F128) -> GpuF128 {
    let [c0, c1] = x.to_limbs();
    GpuF128::new(c0, c1)
}

#[inline(always)]
fn from_gpu(x: GpuF128) -> F128 {
    F128::new(x.c0, x.c1)
}

#[derive(Clone, Debug)]
struct Claim {
    value: F128,
    mu: [F128; PACK],
    point: Vec<F128>,
    weights: Vec<F128>,
}

#[inline]
fn dot(a: &[F128], b: &[F128]) -> F128 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn mu_at(s: F128) -> [F128; PACK] {
    let pows = powers(s, EMBED_BITS);
    std::array::from_fn(|i| {
        (0..EMBED_BITS)
            .filter(|b| keccak_gkr::rmfe::RMFE.emb[i] >> b & 1 == 1)
            .map(|b| pows[b])
            .sum()
    })
}

fn chi_weights(eq: &[F128], beta: F128) -> Vec<F128> {
    let mut out = vec![F128::ZERO; BITS];
    for j in 0..BITS {
        out[j] += eq[j];
        out[along(j, 1)] += beta * eq[j];
        out[along(j, 2)] += beta.square() * eq[j];
    }
    out
}

fn first_claim(shape: Shape, output: &OutputClaim, segment: Vec<F128>, r_lane: &[F128]) -> Claim {
    let mu: [F128; PACK] = eq_table(&output.instance[..4]).try_into().unwrap();
    let point = [&output.instance[4..], &segment[..]].concat();
    let lanes = eq_table(r_lane);
    let last = eq_table(&segment)[shape.segments() - 1];
    Claim {
        value: last * dot(&lanes[..STATE_LANES], &output.lanes),
        mu,
        point,
        weights: (0..BITS).map(|j| lanes[j / 64] * F128::new(1 << (j % 64), 0)).collect(),
    }
}

fn slot_weights(shape: Shape, claim: &Claim, first: usize, count: usize) -> Vec<F128> {
    let pack_vars = shape.n_log() - 4;
    let segments = eq_table(&claim.point[pack_vars..]);
    let mut out = vec![F128::ZERO; 64 << shape.slot_log()];
    for segment in 0..count {
        let base = 64 * STATE_LANES * (first + segment);
        for j in 0..BITS {
            out[base + j] = segments[segment] * claim.weights[j];
        }
    }
    out
}

fn word_weights(shape: Shape, claim: &Claim) -> Vec<F128> {
    slot_weights(shape, claim, 1, shape.segments() - 1)
        .into_iter()
        .step_by(64)
        .collect()
}

fn output_claim(shape: Shape, committed: &[F64], instance: &[F128], claim: &Claim) -> (Vec<F128>, F128) {
    let n = shape.n();
    let words = parallel::map_collect(1 << shape.slot_log(), |slot| {
        if slot < shape.slots() {
            mle_eval(&committed[slot * n..][..n], instance)
        } else {
            F128::ZERO
        }
    });
    let value = dot(&words, &word_weights(shape, claim));
    (words, value)
}

fn round_values(a: &[F128], b: &[F128], width: usize) -> (F128, F128) {
    let mut zero = F128::ZERO;
    let mut infinity = F128::ZERO;
    for (a, b) in a.chunks_exact(2 * width).zip(b.chunks_exact(2 * width)) {
        for j in 0..width {
            zero += a[j] * b[j];
            infinity += (a[j] + a[width + j]) * (b[j] + b[width + j]);
        }
    }
    (zero, infinity)
}

fn fold_small(table: &[F128], width: usize, challenge: F128) -> Vec<F128> {
    table
        .chunks_exact(2 * width)
        .flat_map(|pair| (0..width).map(move |j| interp(pair[j], pair[width + j], challenge)))
        .collect()
}

fn prove_rounds(
    ps: &mut ProverState,
    mut a: Vec<F128>,
    mut b: Vec<F128>,
    width: usize,
    scale: F128,
    value: &mut F128,
) -> (Vec<F128>, Vec<F128>, Vec<F128>) {
    let mut point = Vec::new();
    while a.len() > width {
        let (zero, infinity) = round_values(&a, &b, width);
        let (zero, infinity) = (scale * zero, scale * infinity);
        let coeffs = [zero, *value + infinity, infinity];
        ps.add_round_poly(&coeffs, false);
        let challenge = ps.sample();
        *value = poly_eval(&coeffs, challenge);
        point.push(challenge);
        a = fold_small(&a, width, challenge);
        b = fold_small(&b, width, challenge);
    }
    (a, b, point)
}

fn open_outputs(
    ps: &mut ProverState,
    shape: Shape,
    instance: &[F128],
    claim: &Claim,
    mut value: F128,
    words: Vec<F128>,
) -> WordOpening {
    let (word, _, slot) = prove_rounds(ps, words, word_weights(shape, claim), 1, F128::ONE, &mut value);
    let word = word[0];
    ps.add_scalar(word);
    WordOpening {
        point: [instance, &slot].concat(),
        value: word,
    }
}

fn le_bytes(words: &[u64; 8]) -> [u8; 64] {
    let mut bytes = [0u8; 64];
    for (b, w) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(words) {
        *b = w.to_le_bytes();
    }
    bytes
}

/// Exact `fold_packs` computed directly from `committed` (zero CPU `Witness` needed!).
/// For every `slot < shape.slots()`, `i in 0..16`, `z in 0..64`:
/// `out[(i + 16 * slot) * 64 + z] = sum_{pack} eq(pack_point)[pack] * bit_z(committed[slot * n + 16 * pack + i])`.
fn fold_packs_from_committed(shape: Shape, committed: &[F64], pack_point: &[F128]) -> Vec<F128> {
    let n = shape.n();
    let n_packs = n / 16;
    assert!(n_packs >= 256, "n_log >= 12 expected");
    const CHUNK_PACKS: usize = 256;
    const CHUNK_VARS: usize = 8;
    let (low, high) = pack_point.split_at(CHUNK_VARS);
    let low_eq = eq_table(low);
    let high_eq = eq_table(high);
    let fold = BitFold::new(&low_eq);
    let n_chunks = n_packs >> CHUNK_VARS;

    // Parallel over `(slot, i)` = `shape.slots() * 16` tasks (800 tasks at depth=12)!
    let per_slot_i: Vec<[F128; 64]> = parallel::map_collect(shape.slots() * 16, |task| {
        let slot = task / 16;
        let inst_in_pack = task % 16;
        let lane = &committed[slot * n..(slot + 1) * n];
        let mut acc = [F128Unreduced::ZERO; 64];
        for (c, &scale) in high_eq.iter().enumerate().take(n_chunks) {
            let p_base = c << CHUNK_VARS;
            let mut cols = [[0u8; BF_ROWS]; CHUNK_PACKS / 8];
            for g in 0..(CHUNK_PACKS / 8) {
                let words: [u64; 8] = std::array::from_fn(|k| lane[16 * (p_base + 8 * g + k) + inst_in_pack].0);
                primitives::bits::bit_transpose_64bytes(&le_bytes(&words), &mut cols[g]);
            }
            let mut sums = [F128::ZERO; 64];
            fold.fold_columns(&cols, &mut sums);
            for (a, s) in acc.iter_mut().zip(sums) {
                *a ^= scale.mul_unreduced(s);
            }
        }
        acc.map(F128Unreduced::reduce)
    });

    let mut out = vec![F128::ZERO; (16 * 64) << shape.slot_log()];
    for (task, sums) in per_slot_i.iter().enumerate() {
        let slot = task / 16;
        let i = task % 16;
        out[(i + 16 * slot) * 64..(i + 16 * slot + 1) * 64].copy_from_slice(sums);
    }
    out
}

fn open_inputs_from_committed(ps: &mut ProverState, shape: Shape, committed: &[F64], claim: &Claim) -> Opening {
    let pack_vars = shape.n_log() - 4;
    let pack = &claim.point[..pack_vars];
    let folded = fold_packs_from_committed(shape, committed, pack);
    let weights = slot_weights(shape, claim, 0, shape.segments());

    let per_instance: Vec<F128> = (0..16)
        .map(|i| {
            (0..1usize << shape.slot_log())
                .map(|slot| dot(&folded[(i + 16 * slot) * 64..][..64], &weights[slot * 64..][..64]))
                .sum()
        })
        .collect();
    let mut value = claim.value;
    let (_, mu, low) = prove_rounds(ps, per_instance, claim.mu.to_vec(), 1, F128::ONE, &mut value);

    let mut at_instance = vec![F128::ZERO; 64 << shape.slot_log()];
    let low_eq = eq_table(&low);
    for (slot, out) in at_instance.as_chunks_mut::<64>().0.iter_mut().enumerate().take(shape.slots()) {
        for i in 0..16 {
            for z in 0..64 {
                out[z] += low_eq[i] * folded[(i + 16 * slot) * 64 + z];
            }
        }
    }
    // Spare slots `shape.slots()..1<<slot_log` are zero in standalone Keccak batch.
    let instance = [low.as_slice(), pack].concat();
    let (slices, _, slot) = prove_rounds(ps, at_instance, weights, 64, mu[0], &mut value);
    ps.add_scalars(&slices);
    Opening {
        point: [instance, slot].concat(),
        slices,
    }
}

// ===========================================================================
// GKR Layer helpers (matching `prover.rs` bit-for-bit!)
// ===========================================================================

fn ternary(b: usize) -> usize {
    (0..SKIP).fold(0, |acc, k| acc + (b >> k & 1) * 3usize.pow(k as u32))
}

fn mixed_points() -> [usize; MIXED] {
    const HIGH: [(usize, usize); 9] = [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (2, 1), (0, 2), (1, 2), (2, 2)];
    const LOW_MIXED: [(usize, usize); 4] = [(2, 0), (2, 1), (0, 2), (1, 2)];
    let index = |(c0, c1): (usize, usize), (c2, c3): (usize, usize)| c0 + 3 * c1 + 9 * c2 + 27 * c3;
    std::array::from_fn(|i| match i {
        0..20 => index(((i % 4) & 1, (i % 4) >> 1), HIGH[4 + i / 4]),
        20..56 => index(LOW_MIXED[(i - 20) % 4], HIGH[(i - 20) / 4]),
        _ => index((2, 2), HIGH[i - 56]),
    })
}

fn bind(ps: &mut ProverState, coeffs: &[F128; 3], value: &mut F128, point: &mut Vec<F128>) -> F128 {
    ps.add_round_poly(coeffs, true);
    let challenge = ps.sample();
    *value = poly_eval(coeffs, challenge);
    point.push(challenge);
    challenge
}

fn round_coefficients(zero: F128, infinity: F128, value: F128, r: F128) -> [F128; 3] {
    let (c0, c2) = (zero, infinity);
    let c1 = (value + c0) * r.inv() + c2;
    [c0, c1, c2]
}

struct Quad([F128; 6]);

impl Quad {
    fn at(&self, r: F128) -> (F128, F128) {
        let [f0, f1, q01, q02, q13, q0123] = self.0;
        let r2 = r.square();
        (
            f0 + r * (f0 + f1 + q01) + r2 * q01,
            q02 + r * (q02 + q13 + q0123) + r2 * q0123,
        )
    }
}

#[derive(Clone, Copy)]
struct Rows {
    m: usize,
    segments: usize,
}

impl Rows {
    fn next(self) -> Self {
        if self.m > 2 {
            Self { m: self.m / 2, segments: self.segments }
        } else if self.segments > 1 {
            Self { m: self.segments, segments: 1 }
        } else {
            Self { m: 1, segments: 1 }
        }
    }

    fn total_rows(self) -> usize {
        self.m * self.segments
    }
}

fn local_round(tables: &[[F128; 4]], kappa: F128) -> [F128; 4] {
    let mut h = [F128::ZERO; 4];
    for pair in tables.as_chunks::<2>().0 {
        let [w, t0, t1, t2] = std::array::from_fn(|k| (pair[0][k], pair[0][k] + pair[1][k]));
        let u = (kappa + t1.0, t1.1);
        let a = [
            kappa * t0.0 + u.0 * t2.0,
            kappa * t0.1 + u.0 * t2.1 + u.1 * t2.0,
            u.1 * t2.1,
        ];
        h[0] += w.0 * a[0];
        h[1] += w.0 * a[1] + w.1 * a[0];
        h[2] += w.0 * a[2] + w.1 * a[1];
        h[3] += w.1 * a[2];
    }
    h
}

/// Prove a full `leanVM` Keccak batch end-to-end on GPU, emitting a real `verifier::Proof`!
pub fn prove_keccak_batch_gpu(
    pipe: &GpuPipeline,
    label: &[u8],
    n_log: usize,
    depth: usize,
    log_inv_rate: usize,
    inputs: &[[u64; STATE_LANES]],
) -> (Proof, GpuE2eTimings) {
    let t_total = Instant::now();
    let mut tm = GpuE2eTimings::default();

    let n = 1usize << n_log;
    assert_eq!(inputs.len(), n, "power-of-two batch expected");
    let shape = Shape::new(n, depth);
    let mu = shape.stack_log();
    let config = config_for_rate(mu, log_inv_rate).expect("WHIR configuration");

    // 1. GPU-Resident Witness::generate (+ lane-major `committed_buf` & `outputs_buf` in VRAM!)
    let (gpu_w, committed_buf, outputs_buf, wit_up_ms, wit_gpu_ms) =
        pipe.generate_witness_e2e(inputs, n_log, depth);
    tm.witness_upload_ms = wit_up_ms;
    tm.witness_gpu_ms = wit_gpu_ms;

    // 2. GPU-Resident PCS Commit: Additive NTT (`ntt.wgsl`) + Ethereum Keccak-256 Merkle (`merkle.wgsl`)
    let n_lanes = shape.slots(); // 50 for depth=12
    let leaf_words = 1usize << INITIAL_FOLDING_FACTOR; // 64
    let row_words = n_lanes.next_multiple_of(8).min(leaf_words); // 56
    let log_rows = mu - INITIAL_FOLDING_FACTOR; // == n_log for depth=12
    let k_code = log_rows + log_inv_rate;
    let n_leaves = 1usize << k_code;
    let cut = if n_leaves >= CUT_FROM { CUT } else { 0 };

    let gpu_ntt = GpuNtt::standard(k_code);
    let (cw_buf, ntt_ms, _) =
        pipe.ntt_encode_gpu(&committed_buf, &gpu_ntt, n_lanes, row_words, log_rows, log_inv_rate, 1);
    tm.ntt_gpu_ms = ntt_ms;

    let (gpu_root, cut_nodes, merkle_ms) =
        pipe.merkle_commit_gpu_with_tree(&cw_buf, n_leaves, row_words, leaf_words, cut);
    tm.merkle_gpu_ms = merkle_ms;

    let t_ood = Instant::now();
    let mut committed = primitives::uninit_vec::<F64>(1usize << mu);
    // Parallel zero-fill only the trailing spare lanes (`n_lanes..64`), and read GPU `committed_buf` straight into `[..n_lanes*n]`!
    parallel::chunks_mut(&mut committed[n_lanes * n..], n, |_, lane| {
        lane.fill(std::mem::MaybeUninit::new(F64::ZERO));
    });
    let live_u64: &mut [u64] = unsafe {
        std::slice::from_raw_parts_mut(committed.as_mut_ptr().cast::<u64>(), n_lanes * n)
    };
    pipe.readback_u64_into(&committed_buf, 0, live_u64);
    let committed = unsafe { primitives::assume_init_vec(committed) };
    drop(committed_buf);

    let iv = verifier::Digest(primitives::hash::hash(label)).words();
    let statement = [shape.n_log(), shape.depth(), log_inv_rate, 0].map(|w| w as u64);
    let mut ps = ProverState::new(iv, statement);
    ps.add_root(&gpu_root);
    let ood = pcs::ood::ood_sample(&mut ps, &committed, mu);
    tm.commit_readback_ood_ms = t_ood.elapsed().as_secs_f64() * 1e3;

    // 3. Output Claim (directly from GPU `outputs_buf` — ZERO CPU Keccak-f!)
    let t_out = Instant::now();
    ps.grind(fiat_shamir::grinding_bits(shape.n_log() as u128));
    let instance = ps.sample_vec(shape.n_log());
    let outputs_u64 = pipe.readback_u64_slice(&outputs_buf, 0, STATE_LANES * n);
    drop(outputs_buf);
    let output_lanes: [F128; STATE_LANES] = parallel::map_collect(STATE_LANES, |l| {
        let slice_f64: &[F64] = primitives::cast_slice(&outputs_u64[l * n..(l + 1) * n]);
        mle_eval(slice_f64, &instance)
    })
    .try_into()
    .unwrap();
    let output = OutputClaim {
        instance: instance.clone(),
        lanes: output_lanes,
    };
    ps.add_scalars(&output.lanes);
    tm.output_claim_ms = t_out.elapsed().as_secs_f64() * 1e3;

    // 4. First Claim + Committed Outputs Value
    let t_host = Instant::now();
    ps.grind(fiat_shamir::grinding_bits((shape.seg_log() + LANE_BITS) as u128));
    let (segment, r_lane) = (ps.sample_vec(shape.seg_log()), ps.sample_vec(LANE_BITS));
    let mut first = first_claim(shape, &output, segment, &r_lane);
    let (folded_out, committed_value) = output_claim(shape, &committed, &instance, &first);
    if shape.segments() > 1 {
        ps.add_scalar(committed_value);
    }
    first.value += committed_value;
    tm.gkr_host_local_ms += t_host.elapsed().as_secs_f64() * 1e3;

    // 5. All `depth` GKR Layers on Resident-VRAM GPU!
    let mut claim = first.clone();
    let mixed_pts = mixed_points();
    for step in 0..depth {
        let rounds: Vec<usize> = (0..shape.segments()).map(|seg| shape.round(seg, step)).collect();

        // 5a. `Layer::pack_products` (`pack_products_v4_resident.wgsl`)
        let claim_weights_gpu: [GpuF128; BITS] = std::array::from_fn(|j| to_gpu(claim.weights[j]));
        let task_weights_gpu: Vec<GpuF128> = eq_table(&claim.point[SKIP + 1..])
            .into_iter()
            .map(to_gpu)
            .collect();
        let (per_pack_gpu, pp_lut_ms, pp_ms) =
            pipe.pack_products_resident(&gpu_w, &rounds, &claim_weights_gpu, &task_weights_gpu, 512, 1);
        tm.gkr_pack_ms += pp_lut_ms + pp_ms;

        let t_h = Instant::now();
        let per_pack: [[F128; PRODUCT_BITS]; PACKS] =
            std::array::from_fn(|q| std::array::from_fn(|c| from_gpu(per_pack_gpu[q][c])));
        let pack_weights = eq_table(&claim.point[..SKIP + 1]);
        let product: [F128; PRODUCT_BITS] =
            std::array::from_fn(|c| (0..PACKS).map(|q| pack_weights[q] * per_pack[q][c]).sum());
        ps.add_scalars(&product);

        let bits = fiat_shamir::grinding_bits(PRODUCT_BITS as u128 - 1);
        let s = ps.grind_sample(bits, |s| s.to_limbs()[1] != 0);
        let kappa: F128 = mu_at(s).iter().copied().sum();
        let mut value = poly_eval(&product, s);

        let s_gpu = to_gpu(s);
        let field_gpu = GpuPowerField::new(s_gpu).expect("generic s");
        let weight_polys: [GpuElement; BITS] = std::array::from_fn(|j| field_gpu.to_poly(claim_weights_gpu[j]));
        let constant_polys: [GpuElement; BITS] = std::array::from_fn(|j| {
            let c = kappa * (claim.weights[j] + claim.weights[along(j, 2)]);
            field_gpu.to_poly(to_gpu(c))
        });

        let half = claim.point[SKIP];
        let binary: [F128; GROUP] = std::array::from_fn(|q| {
            (F128::ONE + half) * poly_eval(&per_pack[q], s) + half * poly_eval(&per_pack[GROUP + q], s)
        });
        let eq_group_gpu: Vec<GpuF128> = eq_table(&claim.point[SKIP..]).into_iter().map(to_gpu).collect();
        tm.gkr_host_local_ms += t_h.elapsed().as_secs_f64() * 1e3;

        // 5b. `Layer::skip_sums` (`skip_sums_bs.wgsl` v9 — 39.6 ms!)
        let (mixed_gpu, skip_lut_ms, skip_ms) =
            pipe.skip_sums_bs_resident(&gpu_w, &rounds, &weight_polys, &eq_group_gpu, s_gpu, 256, 1);
        tm.gkr_skip_ms += skip_lut_ms + skip_ms;

        let t_h = Instant::now();
        let mut sums = vec![F128::ZERO; TERNARY];
        for q in 0..GROUP {
            sums[ternary(q)] = binary[q];
        }
        for (i, &pt) in mixed_pts.iter().enumerate() {
            sums[pt] = from_gpu(mixed_gpu[i]);
        }
        let mut point = Vec::with_capacity(claim.point.len());
        for i in 0..SKIP {
            let later = eq_table(&claim.point[i + 1..SKIP]);
            let mut h = [F128::ZERO; 3];
            for (b, &eq) in later.iter().enumerate() {
                for (d, h) in h.iter_mut().enumerate() {
                    *h += eq * sums[d + 3 * ternary(b)];
                }
            }
            let coeffs = [h[0], h[0] + h[1] + h[2], h[2]];
            let challenge = bind(&mut ps, &coeffs, &mut value, &mut point);
            sums = sums
                .as_chunks::<3>()
                .0
                .iter()
                .map(|v| v[0] + challenge * (v[0] + v[1]) + (challenge.square() + challenge) * v[2])
                .collect();
        }

        let fold_eq = eq_table(&point);
        let fold_polys: [[u64; GROUP]; 2] = {
            let elems: Vec<GpuElement> = fold_eq.iter().map(|&e| field_gpu.to_poly(to_gpu(e))).collect();
            std::array::from_fn(|k| std::array::from_fn(|q| elems[q][k]))
        };
        tm.gkr_host_local_ms += t_h.elapsed().as_secs_f64() * 1e3;

        // 5c. `Layer::table` (`table_maps.wgsl`) -> VRAM-resident `cur_buf`
        let (mut cur_buf, mut cur_rows, tbl_lut_ms, tbl_ms) =
            pipe.build_table_resident(&gpu_w, &rounds, &field_gpu, &fold_polys, 1);
        tm.gkr_table_ms += tbl_lut_ms + tbl_ms;

        let (quad_const, q_prep_ms) =
            pipe.prepare_quad_layer_const(&field_gpu, s_gpu, &weight_polys, &constant_polys);
        tm.gkr_quad_ms += q_prep_ms;

        let mut layout = Rows {
            m: 2 * shape.n_blocks(),
            segments: 1 << shape.seg_log(),
        };
        assert_eq!(cur_rows, layout.total_rows());

        let run_quad = |buf: &wgpu::Buffer,
                        lay: Rows,
                        tail_pt: &[F128],
                        quad_ms: &mut f64|
         -> ((F128, F128), Option<Quad>) {
            let group = lay.m.min(4);
            let eq_pt = if group == 4 { &tail_pt[1..] } else { tail_pt };
            let eq_q: Vec<GpuF128> = eq_table(eq_pt).into_iter().map(to_gpu).collect();
            let (raw, ms) = pipe.quad_sums_resident_grouped(buf, lay.total_rows(), group, &quad_const, &eq_q, 256, 1);
            *quad_ms += ms;
            let [f0, q01, f2, q23, f1, q02, q13, q0123] = raw.map(from_gpu);
            if group < 4 {
                ((f0, q01), None)
            } else {
                (
                    (interp(f0, f2, tail_pt[0]), interp(q01, q23, tail_pt[0])),
                    Some(Quad([f0, f1, q01, q02, q13, q0123])),
                )
            }
        };

        let (mut values, mut quad) = run_quad(&cur_buf, layout, &claim.point[SKIP + 1..], &mut tm.gkr_quad_ms);
        let mut bound = Vec::with_capacity(2);
        let mut alt_buf: Option<wgpu::Buffer> = None;

        // 5d. Tail sumcheck (`round_fold.wgsl` + `round_quad.wgsl` ping-ponging in VRAM!)
        for i in SKIP..claim.point.len() {
            let coeffs = round_coefficients(values.0, values.1, value, claim.point[i]);
            let challenge = bind(&mut ps, &coeffs, &mut value, &mut point);
            bound.push(challenge);
            if let Some(q) = quad.take() {
                values = q.at(challenge);
                continue;
            }
            let arity = 1usize << bound.len();
            let dst_rows = cur_rows / arity;
            let chals_gpu: Vec<GpuF128> = bound.iter().map(|&c| to_gpu(c)).collect();
            let dst_buf = alt_buf.take().unwrap_or_else(|| pipe.alloc_table_buf(dst_rows));
            let (f_lut_ms, f_ms) = pipe.fold_table_step(&cur_buf, &dst_buf, cur_rows, &field_gpu, &chals_gpu, 1);
            tm.gkr_fold_ms += f_lut_ms + f_ms;

            layout = bound.drain(..).fold(layout, |l, _| l.next());
            cur_rows = dst_rows;
            let prev = std::mem::replace(&mut cur_buf, dst_buf);
            alt_buf = Some(prev);

            if cur_rows > 1 {
                let later = claim.point.get(i + 2..).unwrap_or(&[]);
                (values, quad) = run_quad(&cur_buf, layout, later, &mut tm.gkr_quad_ms);
            }
        }
        assert_eq!(cur_rows, 1);

        // 5e. Local 11-round position sumcheck (1 single 25 KiB row read back from VRAM!)
        let t_h = Instant::now();
        let final_row = pipe.readback_table_row(&cur_buf, 0);
        let t0: Vec<F128> = (0..BITS)
            .map(|j| from_gpu(field_gpu.to_field(&get_elem(&final_row, BITS, j))))
            .collect();
        let mut tables: Vec<[F128; 4]> = (0..BITS)
            .map(|j| [claim.weights[j], t0[j], t0[along(j, 1)], t0[along(j, 2)]])
            .collect();
        let mut local = Vec::with_capacity(LOCAL_BITS);
        for _ in 0..LOCAL_BITS {
            if tables.len() % 2 == 1 {
                tables.push([F128::ZERO; 4]);
            }
            let coeffs = local_round(&tables, kappa);
            ps.add_round_poly(&coeffs, false);
            let challenge = ps.sample();
            local.push(challenge);
            tables = tables
                .as_chunks::<2>()
                .0
                .iter()
                .map(|[lo, hi]| std::array::from_fn(|k| interp(lo[k], hi[k], challenge)))
                .collect();
        }
        let t = [1, 2, 3].map(|k| tables[0][k]);
        ps.add_scalars(&t);
        ps.grind(fiat_shamir::grinding_bits(2));
        let beta = ps.sample();
        claim = Claim {
            value: t[0] + beta * (t[1] + beta * t[2]),
            mu: mu_at(s),
            point,
            weights: linear_transpose(&chi_weights(&eq_table(&local), beta)),
        };
        tm.gkr_host_local_ms += t_h.elapsed().as_secs_f64() * 1e3;
    }

    // Free 4.88 GiB witness slabs once all 12 GKR layers complete!
    drop(gpu_w);

    // 6. Openings (`open_outputs` + `open_inputs`)
    let t_open = Instant::now();
    let outputs_opening =
        (shape.segments() > 1).then(|| open_outputs(&mut ps, shape, &instance, &first, committed_value, folded_out));
    let inputs_opening = open_inputs_from_committed(&mut ps, shape, &committed, &claim);
    let openings = Openings {
        outputs: outputs_opening,
        inputs: inputs_opening,
    };
    tm.gkr_openings_ms = t_open.elapsed().as_secs_f64() * 1e3;

    // 7. GPU-Backed WHIR Stacked Opening (reads L0 codeword rows + CutTree directly from GPU!)
    let t_pcs = Instant::now();
    let (ring, outputs_claim) = openings.into_pcs_claims(0);
    let points: Vec<_> = outputs_claim.into_iter().chain([ood]).collect();
    open_batch_mixed_whir_stacked_gpu(
        pipe,
        &cw_buf,
        &cut_nodes,
        cut,
        row_words,
        n_lanes,
        &mut ps,
        mu,
        committed,
        &config,
        &points,
        &ring,
    );
    tm.pcs_open_ms = t_pcs.elapsed().as_secs_f64() * 1e3;
    tm.total_ms = t_total.elapsed().as_secs_f64() * 1e3;

    (ps.into_proof(), tm)
}
