// Portable WebGPU (WGSL) `leanVM` `Round::quad_sums` v2 — Direct `F128` Path (Low VGPRs, 36 clmul64s vs 52)!
//
// Evaluates the 8 exact quadratic sumcheck accumulators `[f0, q01, f2, q23, f1, q02, q13, q0123]`
// over a VRAM-resident `PowerField` table (`n_rows` rows x 1,600 positions), weighted by `eq_quad`.
//
// Key optimizations vs v1 (12.73 ms -> ~3-4 ms):
// 1. Maps each 128-bit `PowerField` element to `F128` via `poly_eval_s` (64 KiB, L1/L2 cached),
//    eliminating ALL 4 `mul_split_pf` calls (saves 16 `clmul64`s + 4 Barrett reductions per (g,j)!).
// 2. Accumulates all 8 sums in 128-bit `F128` (halving accumulator VGPRs from 64 -> 32 and
//    eliminating VGPR spilling!).
// 3. Reduces all 8 `F128` terms in just 2 LDS reduction passes (16 KiB LDS <= 32 KiB) instead of 8!

struct QuadParams {
    n_groups: u32,
    group_size: u32, // 4 (or 2 for final pair)
    n_wg: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> params: QuadParams;
@group(0) @binding(1) var<storage, read> table_rows: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> claim_weights: array<vec4<u32>>; // 1600 F128s
@group(0) @binding(3) var<storage, read> const_f128: array<vec4<u32>>;    // 1600 F128s
@group(0) @binding(4) var<storage, read> poly_eval_s: array<vec4<u32>>;   // 16 * 256 F128s (64 KiB)
@group(0) @binding(5) var<storage, read> eq_quad: array<vec4<u32>>;       // n_groups F128s
@group(0) @binding(6) var<storage, read_write> partials: array<vec4<u32>>; // n_wg * 8 F128s

// 16 KiB LDS: reduces 4 F128 terms simultaneously (only 2 reduction passes per quad!) + 128 B tot scratch
var<workgroup> red0: array<vec4<u32>, 256>;
var<workgroup> red1: array<vec4<u32>, 256>;
var<workgroup> red2: array<vec4<u32>, 256>;
var<workgroup> red3: array<vec4<u32>, 256>;
var<workgroup> s_tot: array<vec4<u32>, 8>;

fn clmul16(x: u32, y: u32) -> u32 {
    let x0 = x & 0x9249u; let x1 = x & 0x2492u; let x2 = x & 0x4924u;
    let y0 = y & 0x9249u; let y1 = y & 0x2492u; let y2 = y & 0x4924u;
    let z0 = (x0 * y0) ^ (x1 * y2) ^ (x2 * y1);
    let z1 = (x0 * y1) ^ (x1 * y0) ^ (x2 * y2);
    let z2 = (x0 * y2) ^ (x1 * y1) ^ (x2 * y0);
    return (z0 & 0x49249249u) | (z1 & 0x92492492u) | (z2 & 0x24924924u);
}

fn clmul32(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu; let a1 = a >> 16u;
    let b0 = b & 0xffffu; let b1 = b >> 16u;
    let p0 = clmul16(a0, b0);
    let p1 = clmul16(a1, b1);
    let pm = clmul16(a0 ^ a1, b0 ^ b1) ^ p0 ^ p1;
    return vec2<u32>(p0 ^ (pm << 16u), (pm >> 16u) ^ p1);
}

fn clmul64(a: vec2<u32>, b: vec2<u32>) -> vec4<u32> {
    let p0 = clmul32(a.x, b.x);
    let p1 = clmul32(a.y, b.y);
    let pm = clmul32(a.x ^ a.y, b.x ^ b.y) ^ p0 ^ p1;
    return vec4<u32>(p0.x, p0.y ^ pm.x, pm.y ^ p1.x, p1.y);
}

fn reduce64(p: vec4<u32>) -> vec2<u32> {
    let spill = (p.w >> 31u) ^ (p.w >> 29u) ^ (p.w >> 28u);
    let vl = p.z ^ spill;
    let vh = p.w;
    let rl = p.x ^ vl ^ (vl << 1u) ^ (vl << 3u) ^ (vl << 4u);
    let rh = p.y ^ vh ^ ((vh << 1u) | (vl >> 31u)) ^ ((vh << 3u) | (vl >> 29u)) ^ ((vh << 4u) | (vl >> 28u));
    return vec2<u32>(rl, rh);
}

fn f128_mul(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    let p0 = clmul64(a.xy, b.xy);
    let p1 = clmul64(a.zw, b.zw);
    let pm = clmul64(a.xy ^ a.zw, b.xy ^ b.zw) ^ p0 ^ p1;
    let p1s = vec4<u32>(p1.x << 1u, (p1.y << 1u) | (p1.x >> 31u), (p1.z << 1u) | (p1.y >> 31u), (p1.w << 1u) | (p1.z >> 31u));
    let c0 = reduce64(p0 ^ p1);
    let c1 = reduce64(pm ^ p1s);
    return vec4<u32>(c0.x, c0.y, c1.x, c1.y);
}

fn along_pos(j: u32, k: u32) -> u32 {
    let lane = j >> 6u;
    let z = j & 63u;
    let row = lane / 5u;
    let col = lane - row * 5u;
    let ncol = select(col + k, col + k - 5u, col + k >= 5u);
    return (row * 5u + ncol) * 64u + z;
}

fn load_eval_f128(row: u32, j: u32) -> vec4<u32> {
    let base = row * 3200u + j;
    let lo = table_rows[base];
    let hi = table_rows[base + 1600u];
    var acc = poly_eval_s[0u * 256u + (lo.x & 255u)]
            ^ poly_eval_s[1u * 256u + ((lo.x >> 8u) & 255u)]
            ^ poly_eval_s[2u * 256u + ((lo.x >> 16u) & 255u)]
            ^ poly_eval_s[3u * 256u + (lo.x >> 24u)];
    acc ^= poly_eval_s[4u * 256u + (lo.y & 255u)]
         ^ poly_eval_s[5u * 256u + ((lo.y >> 8u) & 255u)]
         ^ poly_eval_s[6u * 256u + ((lo.y >> 16u) & 255u)]
         ^ poly_eval_s[7u * 256u + (lo.y >> 24u)];
    acc ^= poly_eval_s[8u * 256u + (hi.x & 255u)]
         ^ poly_eval_s[9u * 256u + ((hi.x >> 8u) & 255u)]
         ^ poly_eval_s[10u * 256u + ((hi.x >> 16u) & 255u)]
         ^ poly_eval_s[11u * 256u + (hi.x >> 24u)];
    acc ^= poly_eval_s[12u * 256u + (hi.y & 255u)]
         ^ poly_eval_s[13u * 256u + ((hi.y >> 8u) & 255u)]
         ^ poly_eval_s[14u * 256u + ((hi.y >> 16u) & 255u)]
         ^ poly_eval_s[15u * 256u + (hi.y >> 24u)];
    return acc;
}

fn reduce4_accum(tid: u32, v0: vec4<u32>, v1: vec4<u32>, v2: vec4<u32>, v3: vec4<u32>, eqg: vec4<u32>, out_off: u32) {
    red0[tid] = v0;
    red1[tid] = v1;
    red2[tid] = v2;
    red3[tid] = v3;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            red0[tid] ^= red0[tid + s];
            red1[tid] ^= red1[tid + s];
            red2[tid] ^= red2[tid + s];
            red3[tid] ^= red3[tid + s];
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        s_tot[out_off + 0u] ^= f128_mul(red0[0], eqg);
        s_tot[out_off + 1u] ^= f128_mul(red1[0], eqg);
        s_tot[out_off + 2u] ^= f128_mul(red2[0], eqg);
        s_tot[out_off + 3u] ^= f128_mul(red3[0], eqg);
    }
    workgroupBarrier();
}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let n_groups = params.n_groups;
    let group_size = params.group_size;
    let n_wg = params.n_wg;

    if (tid < 8u) {
        s_tot[tid] = vec4<u32>(0u);
    }
    workgroupBarrier();

    for (var g: u32 = wid.x; g < n_groups; g = g + n_wg) {
        let r0 = g * group_size;
        let r1 = r0 + (1u % group_size);
        let r2 = r0 + (2u % group_size);
        let r3 = r0 + (3u % group_size);

        var s0 = vec4<u32>(0u); var s1 = vec4<u32>(0u);
        var s2 = vec4<u32>(0u); var s3 = vec4<u32>(0u);
        var s4 = vec4<u32>(0u); var s5 = vec4<u32>(0u);
        var s6 = vec4<u32>(0u); var s7 = vec4<u32>(0u);

        for (var j: u32 = tid; j < 1600u; j = j + 256u) {
            let j1 = along_pos(j, 1u);
            let j2 = along_pos(j, 2u);
            let wj = claim_weights[j];
            let cj = const_f128[j];

            let b0 = f128_mul(load_eval_f128(r0, j1), wj);
            let b1 = f128_mul(load_eval_f128(r1, j1), wj);
            let b2 = f128_mul(load_eval_f128(r2, j1), wj);
            let b3 = f128_mul(load_eval_f128(r3, j1), wj);

            let y0 = load_eval_f128(r0, j2);
            let y1 = load_eval_f128(r1, j2);
            let y2 = load_eval_f128(r2, j2);
            let y3 = load_eval_f128(r3, j2);

            let b02 = b0 ^ b2; let b13 = b1 ^ b3;
            let y02 = y0 ^ y2; let y13 = y1 ^ y3;

            s0 ^= f128_mul(b0 ^ cj, y0);
            s1 ^= f128_mul(b0 ^ b1, y0 ^ y1);
            s2 ^= f128_mul(b2 ^ cj, y2);
            s3 ^= f128_mul(b2 ^ b3, y2 ^ y3);
            s4 ^= f128_mul(b1 ^ cj, y1);
            s5 ^= f128_mul(b02, y02);
            s6 ^= f128_mul(b13, y13);
            s7 ^= f128_mul(b02 ^ b13, y02 ^ y13);
        }

        let eqg = eq_quad[g];
        reduce4_accum(tid, s0, s1, s2, s3, eqg, 0u);
        reduce4_accum(tid, s4, s5, s6, s7, eqg, 4u);
    }

    if (tid < 8u) {
        partials[wid.x * 8u + tid] = s_tot[tid];
    }
}

// ===========================================================================
// Ultra-Fast Direct-F128 `Round::quad_sums` (`main_f128`):
//   ZERO `poly_eval_s` lookups (`table_rows` already stores F128 via ring isomorphism!),
//   128-thread 1-PASS 8-way LDS reduction (8 barriers instead of 18!) + 8-way parallel `eqg` mul!
// ===========================================================================

fn load_direct_f128(row: u32, j: u32) -> vec4<u32> {
    let base = row * 3200u + j;
    return vec4<u32>(table_rows[base], table_rows[base + 1600u]);
}

@compute @workgroup_size(128)
fn main_f128(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let n_groups = params.n_groups;
    let group_size = params.group_size;
    let n_wg = params.n_wg;

    if (tid < 8u) {
        s_tot[tid] = vec4<u32>(0u);
    }
    workgroupBarrier();

    for (var g: u32 = wid.x; g < n_groups; g = g + n_wg) {
        let r0 = g * group_size;
        let r1 = r0 + (1u % group_size);
        let r2 = r0 + (2u % group_size);
        let r3 = r0 + (3u % group_size);

        var s0 = vec4<u32>(0u); var s1 = vec4<u32>(0u);
        var s2 = vec4<u32>(0u); var s3 = vec4<u32>(0u);
        red0[128u + tid] = vec4<u32>(0u);
        red1[128u + tid] = vec4<u32>(0u);
        red2[128u + tid] = vec4<u32>(0u);
        red3[128u + tid] = vec4<u32>(0u);

        for (var j: u32 = tid; j < 1600u; j = j + 128u) {
            let j1 = along_pos(j, 1u);
            let j2 = along_pos(j, 2u);
            let wj = claim_weights[j];
            let cj = const_f128[j];

            let b0 = f128_mul(load_direct_f128(r0, j1), wj);
            let y0 = load_direct_f128(r0, j2);
            s0 ^= f128_mul(b0 ^ cj, y0);

            let b1 = f128_mul(load_direct_f128(r1, j1), wj);
            let y1 = load_direct_f128(r1, j2);
            red0[128u + tid] ^= f128_mul(b1 ^ cj, y1);
            s1 ^= f128_mul(b0 ^ b1, y0 ^ y1);

            let b2 = f128_mul(load_direct_f128(r2, j1), wj);
            let y2 = load_direct_f128(r2, j2);
            s2 ^= f128_mul(b2 ^ cj, y2);
            let b02 = b0 ^ b2;
            let y02 = y0 ^ y2;
            red1[128u + tid] ^= f128_mul(b02, y02);

            let b3 = f128_mul(load_direct_f128(r3, j1), wj);
            let y3 = load_direct_f128(r3, j2);
            s3 ^= f128_mul(b2 ^ b3, y2 ^ y3);
            let b13 = b1 ^ b3;
            let y13 = y1 ^ y3;
            red2[128u + tid] ^= f128_mul(b13, y13);
            red3[128u + tid] ^= f128_mul(b02 ^ b13, y02 ^ y13);
        }

        // Pack `s0..s3` into `red0..red3[0..127]` (`s4..s7` are ALREADY in `red0..red3[128..255]`!)
        red0[tid] = s0;
        red1[tid] = s1;
        red2[tid] = s2;
        red3[tid] = s3;
        workgroupBarrier();
        for (var st: u32 = 64u; st > 0u; st = st >> 1u) {
            if (tid < st) {
                red0[tid] ^= red0[tid + st]; red0[128u + tid] ^= red0[128u + tid + st];
                red1[tid] ^= red1[tid + st]; red1[128u + tid] ^= red1[128u + tid + st];
                red2[tid] ^= red2[tid + st]; red2[128u + tid] ^= red2[128u + tid + st];
                red3[tid] ^= red3[tid + st]; red3[128u + tid] ^= red3[128u + tid + st];
            }
            workgroupBarrier();
        }
        if (tid < 8u) {
            let eqg = eq_quad[g];
            var v: vec4<u32>;
            switch (tid) {
                case 0u: { v = red0[0]; }
                case 1u: { v = red1[0]; }
                case 2u: { v = red2[0]; }
                case 3u: { v = red3[0]; }
                case 4u: { v = red0[128]; }
                case 5u: { v = red1[128]; }
                case 6u: { v = red2[128]; }
                default: { v = red3[128]; }
            }
            s_tot[tid] ^= f128_mul(v, eqg);
        }
        workgroupBarrier();
    }

    if (tid < 8u) {
        partials[wid.x * 8u + tid] = s_tot[tid];
    }
}
