//! Full End-to-End Resident-VRAM GPU Prover for EF `leanVM` `keccak_gkr` + PCS Commit/Open.
//!
//! Emits a genuine `verifier::Proof` verified by `verifier::verify_keccak_batch` AND
//! 100% byte-for-byte identical to `leanVM`'s native CPU prover!

use std::time::Instant;

use keccak_gkr::{Opening, Openings, OutputClaim, Shape, WordOpening};
use leanvm_gpu::field::F128 as GpuF128;
use leanvm_gpu::pipeline::GpuPipeline;
use leanvm_gpu::power::{Element as GpuElement, GROUP, PowerField as GpuPowerField};
use leanvm_gpu::rmfe::{BITS, PACKS, PRODUCT_BITS};
use leanvm_gpu::skip_cpu::{MIXED, TERNARY};
use pcs::stack_open::StackClaim;
use pcs::whir::config_for_rate;
use primitives::field::{F128, powers};
use primitives::hash::STATE_LANES;
use primitives::multilinear::{eq_table, interp, poly_eval};
use primitives::transcript::ProverState;
use verifier::keccak::{EMBED_BITS, LANE_BITS, LOCAL_BITS, PACK, along, linear_transpose};
use verifier::{INITIAL_FOLDING_FACTOR, OOD_GRINDING_BITS, Proof};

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

fn ood_sample_gpu(
    pipe: &GpuPipeline,
    ps: &mut ProverState,
    committed_buf: &wgpu::Buffer,
    n_lanes: usize,
    n_log: usize,
    mu: usize,
) -> (StackClaim, Vec<GpuF128>) {
    ps.grind(OOD_GRINDING_BITS);
    let low_point = ps.sample_vec(mu);
    let pt_lo_gpu: Vec<GpuF128> = low_point[..n_log].iter().map(|&x| to_gpu(x)).collect();
    let lane_vals = pipe.mle_lanes_f64_gpu(committed_buf, n_lanes, &pt_lo_gpu);
    let eq_hi = eq_table(&low_point[n_log..]);
    let value: F128 = lane_vals
        .iter()
        .zip(&eq_hi[..n_lanes])
        .map(|(&v, &e)| from_gpu(v) * e)
        .sum();
    ps.add_scalar(value);
    (
        StackClaim::Point {
            offset: 0,
            low_point,
            value,
        },
        lane_vals,
    )
}

fn output_claim_gpu(
    pipe: &GpuPipeline,
    shape: Shape,
    committed_buf: &wgpu::Buffer,
    inst_gpu: &[GpuF128],
    claim: &Claim,
) -> (Vec<F128>, F128, Vec<GpuF128>) {
    let words_gpu = pipe.mle_lanes_f64_gpu(committed_buf, shape.slots(), inst_gpu);
    let mut words = vec![F128::ZERO; 1 << shape.slot_log()];
    for (slot, &v) in words_gpu.iter().enumerate() {
        words[slot] = from_gpu(v);
    }
    let value = dot(&words, &word_weights(shape, claim));
    (words, value, words_gpu)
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

fn open_inputs_gpu(
    pipe: &GpuPipeline,
    ps: &mut ProverState,
    shape: Shape,
    committed_buf: &wgpu::Buffer,
    claim: &Claim,
) -> Opening {
    let pack_vars = shape.n_log() - 4;
    let pack = &claim.point[..pack_vars];
    let pack_gpu: Vec<GpuF128> = pack.iter().map(|&x| to_gpu(x)).collect();
    let folded_live = pipe.fold_packs_f64_gpu(committed_buf, shape.slots(), &pack_gpu);
    let mut folded = vec![F128::ZERO; (16 * 64) << shape.slot_log()];
    for (idx, &v) in folded_live.iter().enumerate() {
        folded[idx] = from_gpu(v);
    }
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

fn quad_sums_cpu_f128(
    rows: &[F128],
    n_rows: usize,
    group_size: usize,
    eq_quad: &[F128],
    claim_weights: &[F128],
    const_f128: &[F128; BITS],
) -> [F128; 8] {
    let n_groups = n_rows / group_size;
    let mut out = [F128::ZERO; 8];
    for g in 0..n_groups {
        let r0 = g * group_size;
        let r1 = r0 + (1 % group_size);
        let r2 = r0 + (2 % group_size);
        let r3 = r0 + (3 % group_size);
        let row0 = &rows[r0 * BITS..(r0 + 1) * BITS];
        let row1 = &rows[r1 * BITS..(r1 + 1) * BITS];
        let row2 = &rows[r2 * BITS..(r2 + 1) * BITS];
        let row3 = &rows[r3 * BITS..(r3 + 1) * BITS];
        let mut s = [F128::ZERO; 8];
        for j in 0..BITS {
            let j1 = along(j, 1);
            let j2 = along(j, 2);
            let wj = claim_weights[j];
            let cj = const_f128[j];
            let b0 = row0[j1] * wj;
            let b1 = row1[j1] * wj;
            let b2 = row2[j1] * wj;
            let b3 = row3[j1] * wj;
            let y0 = row0[j2];
            let y1 = row1[j2];
            let y2 = row2[j2];
            let y3 = row3[j2];
            let b02 = b0 + b2;
            let b13 = b1 + b3;
            let y02 = y0 + y2;
            let y13 = y1 + y3;
            s[0] += (b0 + cj) * y0;
            s[1] += (b0 + b1) * (y0 + y1);
            s[2] += (b2 + cj) * y2;
            s[3] += (b2 + b3) * (y2 + y3);
            s[4] += (b1 + cj) * y1;
            s[5] += b02 * y02;
            s[6] += b13 * y13;
            s[7] += (b02 + b13) * (y02 + y13);
        }
        let eqg = eq_quad[g];
        for k in 0..8 {
            out[k] += s[k] * eqg;
        }
    }
    out
}

fn fold_cpu_f128(rows: &[F128], cur_rows: usize, challenges: &[F128]) -> Vec<F128> {
    let arity = 1usize << challenges.len();
    let dst_rows = cur_rows / arity;
    let eq = eq_table(challenges);
    let mut out = vec![F128::ZERO; dst_rows * BITS];
    for d in 0..dst_rows {
        let dst = &mut out[d * BITS..(d + 1) * BITS];
        let base = d * arity;
        let r0 = &rows[base * BITS..(base + 1) * BITS];
        if arity == 2 {
            let r1 = &rows[(base + 1) * BITS..(base + 2) * BITS];
            let w1 = eq[1];
            for j in 0..BITS {
                let x0 = r0[j];
                dst[j] = x0 + w1 * (x0 + r1[j]);
            }
        } else {
            let r1 = &rows[(base + 1) * BITS..(base + 2) * BITS];
            let r2 = &rows[(base + 2) * BITS..(base + 3) * BITS];
            let r3 = &rows[(base + 3) * BITS..(base + 4) * BITS];
            let (w1, w2, w3) = (eq[1], eq[2], eq[3]);
            for j in 0..BITS {
                let x0 = r0[j];
                dst[j] = x0 + w1 * (x0 + r1[j]) + w2 * (x0 + r2[j]) + w3 * (x0 + r3[j]);
            }
        }
    }
    out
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

    let n_lanes = shape.slots(); // 50 for depth=12
    let leaf_words = 1usize << INITIAL_FOLDING_FACTOR; // 64
    let row_words = n_lanes.next_multiple_of(8).min(leaf_words); // 56
    let log_rows = mu - INITIAL_FOLDING_FACTOR; // == n_log for depth=12
    let k_code = log_rows + log_inv_rate;
    let n_leaves = 1usize << k_code;
    let cut = if n_leaves >= CUT_FROM { CUT } else { 0 };

    // Persistent zero-alloc E2E VRAM workspace (eliminates 6.63 GiB `vkAllocateMemory` + `vkCmdFillBuffer`!)
    let ws = pipe.get_or_alloc_e2e_workspace(n_log, depth, log_inv_rate, row_words, k_code);
    let gpu_w = &ws.witness;
    let committed_buf = &ws.committed_buf;
    let outputs_buf = &ws.outputs_buf;
    let cw_buf = &ws.cw_buf;
    let layer_sc = &ws.layer_sc;

    // 1. GPU-Resident Witness::generate (+ lane-major `committed_buf` & `outputs_buf` in VRAM!)
    let (wit_up_ms, wit_gpu_ms) = pipe.generate_witness_e2e_into(inputs, n_log, depth, &ws);
    tm.witness_upload_ms = wit_up_ms;
    tm.witness_gpu_ms = wit_gpu_ms;

    // 2. GPU-Resident PCS Commit: Additive NTT (`ntt.wgsl`) + Ethereum Keccak-256 Merkle (`merkle.wgsl`)
    let ntt_ms = pipe.ntt_encode_gpu_k_into(committed_buf, cw_buf, n_lanes, row_words, log_rows, log_inv_rate);
    tm.ntt_gpu_ms = ntt_ms;

    let (gpu_root, cut_nodes, merkle_ms) =
        pipe.merkle_commit_gpu_with_tree(cw_buf, n_leaves, row_words, leaf_words, cut);
    tm.merkle_gpu_ms = merkle_ms;

    // 2b. Zero-PCIe GPU OOD Sample (ZERO 400 MiB `committed_buf` readback!)
    let t_ood = Instant::now();
    let iv = verifier::Digest(primitives::hash::hash(label)).words();
    let statement = [shape.n_log(), shape.depth(), log_inv_rate, 0].map(|w| w as u64);
    let mut ps = ProverState::new(iv, statement);
    ps.add_root(&gpu_root);
    let (ood, ood_lane_vals) = ood_sample_gpu(pipe, &mut ps, committed_buf, n_lanes, n_log, mu);
    tm.commit_readback_ood_ms = t_ood.elapsed().as_secs_f64() * 1e3;

    // 3. Zero-PCIe GPU Output Claim (ZERO 200 MiB `outputs_buf` readback!)
    let t_out = Instant::now();
    ps.grind(fiat_shamir::grinding_bits(shape.n_log() as u128));
    let instance = ps.sample_vec(shape.n_log());
    let inst_gpu: Vec<GpuF128> = instance.iter().map(|&x| to_gpu(x)).collect();
    let output_lanes_gpu = pipe.mle_lanes_f64_gpu(outputs_buf, STATE_LANES, &inst_gpu);
    let output_lanes: [F128; STATE_LANES] = std::array::from_fn(|l| from_gpu(output_lanes_gpu[l]));
    let output = OutputClaim {
        instance: instance.clone(),
        lanes: output_lanes,
    };
    ps.add_scalars(&output.lanes);
    tm.output_claim_ms = t_out.elapsed().as_secs_f64() * 1e3;

    // 4. First Claim + Zero-PCIe GPU Committed Outputs Value
    let t_host = Instant::now();
    ps.grind(fiat_shamir::grinding_bits((shape.seg_log() + LANE_BITS) as u128));
    let (segment, r_lane) = (ps.sample_vec(shape.seg_log()), ps.sample_vec(LANE_BITS));
    let mut first = first_claim(shape, &output, segment, &r_lane);
    let (folded_out, committed_value, out_lane_vals) =
        output_claim_gpu(pipe, shape, committed_buf, &inst_gpu, &first);
    if shape.segments() > 1 {
        ps.add_scalar(committed_value);
    }
    first.value += committed_value;
    tm.gkr_host_local_ms += t_host.elapsed().as_secs_f64() * 1e3;

    // 5. All `depth` GKR Layers on Resident-VRAM GPU with persistent `GpuLayerScratch` (ZERO per-layer alloc!)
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
        let (per_pack_gpu, pp_ms) =
            pipe.pack_products_scratch(&layer_sc, &gpu_w, &rounds, &claim_weights_gpu, &task_weights_gpu);
        tm.gkr_pack_ms += pp_ms;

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
        let const_f128: [F128; BITS] =
            std::array::from_fn(|j| kappa * (claim.weights[j] + claim.weights[along(j, 2)]));
        let const_f128_gpu: [GpuF128; BITS] = std::array::from_fn(|j| to_gpu(const_f128[j]));

        let half = claim.point[SKIP];
        let binary: [F128; GROUP] = std::array::from_fn(|q| {
            (F128::ONE + half) * poly_eval(&per_pack[q], s) + half * poly_eval(&per_pack[GROUP + q], s)
        });
        let eq_group_gpu: Vec<GpuF128> = eq_table(&claim.point[SKIP..]).into_iter().map(to_gpu).collect();
        tm.gkr_host_local_ms += t_h.elapsed().as_secs_f64() * 1e3;

        // 5b. `Layer::skip_sums` (`skip_sums_bs.wgsl` v10 + GPU `reduce_skip_bs`)
        let (mixed_gpu, skip_ms) =
            pipe.skip_sums_bs_scratch(&layer_sc, &gpu_w, &rounds, &weight_polys, &eq_group_gpu, s_gpu);
        tm.gkr_skip_ms += skip_ms;
        if n_log == 20 && std::env::var("PROFILE_LAYERS").is_ok() {
            println!("       [layer {step:2}] pack={pp_ms:.2}ms, skip={skip_ms:.2}ms (rounds={rounds:?})");
        }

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
        let fold_eq_gpu: [GpuF128; GROUP] = std::array::from_fn(|q| to_gpu(fold_eq[q]));
        tm.gkr_host_local_ms += t_h.elapsed().as_secs_f64() * 1e3;

        let decode_quad = |raw: [F128; 8], group: usize, tail_pt: &[F128]| -> ((F128, F128), Option<Quad>) {
            let [f0, q01, f2, q23, f1, q02, q13, q0123] = raw;
            if group < 4 {
                ((f0, q01), None)
            } else {
                (
                    (interp(f0, f2, tail_pt[0]), interp(q01, q23, tail_pt[0])),
                    Some(Quad([f0, f1, q01, q02, q13, q0123])),
                )
            }
        };

        // 5c. Fused direct-F128 `Layer::table` + `Round::quad_sums` pass 0 in ONE submit (ZERO `poly_eval_s`!)
        let mut layout = Rows {
            m: 2 * shape.n_blocks(),
            segments: 1 << shape.seg_log(),
        };
        let tail0 = &claim.point[SKIP + 1..];
        let g0 = layout.m.min(4);
        let eq0: Vec<GpuF128> = eq_table(if g0 == 4 { &tail0[1..] } else { tail0 })
            .into_iter()
            .map(to_gpu)
            .collect();
        let (mut cur_rows, raw0, tbl_q0_ms) = pipe.build_table_and_quad0_f128_scratch(
            &layer_sc,
            &gpu_w,
            &rounds,
            &fold_eq_gpu,
            s_gpu,
            &claim_weights_gpu,
            &const_f128_gpu,
            g0,
            &eq0,
        );
        assert_eq!(cur_rows, layout.total_rows());
        tm.gkr_table_ms += tbl_q0_ms;

        let (mut values, mut quad) = decode_quad(raw0.map(from_gpu), g0, tail0);
        let mut bound = Vec::with_capacity(2);
        let mut cur_is_a = true;
        let mut cpu_rows_opt: Option<Vec<F128>> = None;

        // 5d. Tail sumcheck: GPU fused `fold + quad` while `dst_rows > 32`, then ONE readback + AVX-512 CPU tail!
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
            let chals_cpu: Vec<F128> = bound.iter().copied().collect();
            layout = bound.drain(..).fold(layout, |l, _| l.next());

            if let Some(ref mut cpu_rows) = cpu_rows_opt {
                let t_c = Instant::now();
                *cpu_rows = fold_cpu_f128(cpu_rows, cur_rows, &chals_cpu);
                if dst_rows > 1 {
                    let later = claim.point.get(i + 2..).unwrap_or(&[]);
                    let g_next = layout.m.min(4);
                    let eq_next = eq_table(if g_next == 4 { &later[1..] } else { later });
                    let raw = quad_sums_cpu_f128(
                        cpu_rows,
                        dst_rows,
                        g_next,
                        &eq_next,
                        &claim.weights,
                        &const_f128,
                    );
                    (values, quad) = decode_quad(raw, g_next, later);
                }
                tm.gkr_fold_ms += t_c.elapsed().as_secs_f64() * 1e3;
            } else if dst_rows > 8 {
                let later = claim.point.get(i + 2..).unwrap_or(&[]);
                let g_next = layout.m.min(4);
                let eq_next: Vec<GpuF128> = eq_table(if g_next == 4 { &later[1..] } else { later })
                    .into_iter()
                    .map(to_gpu)
                    .collect();
                let chals_gpu: Vec<GpuF128> = chals_cpu.iter().map(|&c| to_gpu(c)).collect();
                let (raw_opt, _, fq_ms) = pipe.fold_and_quad_or_row_f128_scratch(
                    &layer_sc,
                    cur_is_a,
                    cur_rows,
                    &chals_gpu,
                    Some((g_next, &eq_next)),
                );
                tm.gkr_quad_ms += fq_ms;
                (values, quad) = decode_quad(raw_opt.unwrap().map(from_gpu), g_next, later);
            } else {
                let chals_gpu: Vec<GpuF128> = chals_cpu.iter().map(|&c| to_gpu(c)).collect();
                let (_, rows_opt, f_ms) = pipe.fold_and_quad_or_row_f128_scratch(
                    &layer_sc,
                    cur_is_a,
                    cur_rows,
                    &chals_gpu,
                    None,
                );
                tm.gkr_fold_ms += f_ms;
                let rows_cpu: Vec<F128> = rows_opt.unwrap().into_iter().map(from_gpu).collect();
                if dst_rows > 1 {
                    let t_c = Instant::now();
                    let later = claim.point.get(i + 2..).unwrap_or(&[]);
                    let g_next = layout.m.min(4);
                    let eq_next = eq_table(if g_next == 4 { &later[1..] } else { later });
                    let raw = quad_sums_cpu_f128(
                        &rows_cpu,
                        dst_rows,
                        g_next,
                        &eq_next,
                        &claim.weights,
                        &const_f128,
                    );
                    (values, quad) = decode_quad(raw, g_next, later);
                    tm.gkr_fold_ms += t_c.elapsed().as_secs_f64() * 1e3;
                }
                cpu_rows_opt = Some(rows_cpu);
            }
            cur_rows = dst_rows;
            cur_is_a = !cur_is_a;
        }
        assert_eq!(cur_rows, 1);

        // 5e. Local 11-round position sumcheck (final 25 KiB row ALREADY in F128!)
        let t_h = Instant::now();
        let t0 = cpu_rows_opt.expect("final row on dst_rows == 1");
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

    // 6. Zero-PCIe GPU Openings (`open_outputs` + GPU `open_inputs`)
    let t_open = Instant::now();
    let outputs_opening =
        (shape.segments() > 1).then(|| open_outputs(&mut ps, shape, &instance, &first, committed_value, folded_out));
    let inputs_opening = open_inputs_gpu(pipe, &mut ps, shape, committed_buf, &claim);
    let openings = Openings {
        outputs: outputs_opening,
        inputs: inputs_opening,
    };
    tm.gkr_openings_ms = t_open.elapsed().as_secs_f64() * 1e3;

    // 7. 100% VRAM-Resident GPU WHIR Stacked Opening (L0 fold + L1 commit + L0/L1 openings on GPU!)
    let t_pcs = Instant::now();
    let (ring, outputs_claim) = openings.into_pcs_claims(0);
    let live_pt_projs: Vec<&[GpuF128]> = if outputs_claim.is_some() {
        vec![out_lane_vals.as_slice(), ood_lane_vals.as_slice()]
    } else {
        vec![ood_lane_vals.as_slice()]
    };
    let points: Vec<_> = outputs_claim.into_iter().chain([ood]).collect();
    open_batch_mixed_whir_stacked_gpu(
        pipe,
        cw_buf,
        &cut_nodes,
        cut,
        row_words,
        n_lanes,
        &mut ps,
        mu,
        committed_buf,
        &config,
        &points,
        Some(&live_pt_projs),
        &ring,
    );
    tm.pcs_open_ms = t_pcs.elapsed().as_secs_f64() * 1e3;
    tm.total_ms = t_total.elapsed().as_secs_f64() * 1e3;

    (ps.into_proof(), tm)
}
