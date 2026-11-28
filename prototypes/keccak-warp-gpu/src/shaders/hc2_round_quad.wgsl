// Portable WebGPU (WGSL) Hashcaster-2 `E256` 5-Lane-Rotating 8-Mul Cyclic-5 `round_quad`!
//
// Optimal single-read 5-lane row rotation (1x DRAM reads!) + compact `clmul64` (low VGPRs)
// + dedicated 8.00 KiB LDS (`<= 8.00 KiB` -> FULL 8 WGs/CU on RDNA 4!).

struct E256 {
    c0: vec4<u32>,
    c1: vec4<u32>,
}

struct QuadParams {
    n_quads_seg: u32,
    j_splits: u32,
    has_alpha_seg0: u32,
    has_alpha_seg1: u32,
    seg1_x_limit: u32,
    seg1_y_limit: u32,
    total_wgs: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> q_params: QuadParams;
@group(0) @binding(1) var<storage, read> table_rows: array<E256>;
@group(0) @binding(2) var<storage, read> const_seg0: array<E256>;
@group(0) @binding(3) var<storage, read> const_seg1: array<E256>;
@group(0) @binding(4) var<storage, read> w_seg1: array<E256>;
@group(0) @binding(5) var<storage, read> eq_quad: array<E256>;
@group(0) @binding(6) var<storage, read_write> partials: array<E256>;
@group(0) @binding(7) var<storage, read_write> final_out: array<E256>;

var<workgroup> red0: array<E256, 64>;
var<workgroup> red1: array<E256, 64>;
var<workgroup> red2: array<E256, 64>;
var<workgroup> red3: array<E256, 64>;

fn clmul16_m(x0: u32, x1: u32, x2: u32, y0: u32, y1: u32, y2: u32) -> u32 {
    let z0 = (x0 * y0) ^ (x1 * y2) ^ (x2 * y1);
    let z1 = (x0 * y1) ^ (x1 * y0) ^ (x2 * y2);
    let z2 = (x0 * y2) ^ (x1 * y1) ^ (x2 * y0);
    return (z0 & 0x49249249u) | (z1 & 0x92492492u) | (z2 & 0x24924924u);
}

fn clmul32_m(
    a0_0: u32, a0_1: u32, a0_2: u32, a1_0: u32, a1_1: u32, a1_2: u32,
    b0_0: u32, b0_1: u32, b0_2: u32, b1_0: u32, b1_1: u32, b1_2: u32,
) -> vec2<u32> {
    let p0 = clmul16_m(a0_0, a0_1, a0_2, b0_0, b0_1, b0_2);
    let p1 = clmul16_m(a1_0, a1_1, a1_2, b1_0, b1_1, b1_2);
    let pm = clmul16_m(a0_0 ^ a1_0, a0_1 ^ a1_1, a0_2 ^ a1_2, b0_0 ^ b1_0, b0_1 ^ b1_1, b0_2 ^ b1_2) ^ p0 ^ p1;
    return vec2<u32>(p0 ^ (pm << 16u), (pm >> 16u) ^ p1);
}

fn clmul64(a: vec2<u32>, b: vec2<u32>) -> vec4<u32> {
    let ax0 = a.x & 0xffffu; let ax1 = a.x >> 16u;
    let ay0 = a.y & 0xffffu; let ay1 = a.y >> 16u;
    let bx0 = b.x & 0xffffu; let bx1 = b.x >> 16u;
    let by0 = b.y & 0xffffu; let by1 = b.y >> 16u;

    let ax0_0 = ax0 & 0x9249u; let ax0_1 = ax0 & 0x2492u; let ax0_2 = ax0 & 0x4924u;
    let ax1_0 = ax1 & 0x9249u; let ax1_1 = ax1 & 0x2492u; let ax1_2 = ax1 & 0x4924u;
    let ay0_0 = ay0 & 0x9249u; let ay0_1 = ay0 & 0x2492u; let ay0_2 = ay0 & 0x4924u;
    let ay1_0 = ay1 & 0x9249u; let ay1_1 = ay1 & 0x2492u; let ay1_2 = ay1 & 0x4924u;

    let bx0_0 = bx0 & 0x9249u; let bx0_1 = bx0 & 0x2492u; let bx0_2 = bx0 & 0x4924u;
    let bx1_0 = bx1 & 0x9249u; let bx1_1 = bx1 & 0x2492u; let bx1_2 = bx1 & 0x4924u;
    let by0_0 = by0 & 0x9249u; let by0_1 = by0 & 0x2492u; let by0_2 = by0 & 0x4924u;
    let by1_0 = by1 & 0x9249u; let by1_1 = by1 & 0x2492u; let by1_2 = by1 & 0x4924u;

    let p0 = clmul32_m(ax0_0, ax0_1, ax0_2, ax1_0, ax1_1, ax1_2, bx0_0, bx0_1, bx0_2, bx1_0, bx1_1, bx1_2);
    let p1 = clmul32_m(ay0_0, ay0_1, ay0_2, ay1_0, ay1_1, ay1_2, by0_0, by0_1, by0_2, by1_0, by1_1, by1_2);
    let pm = clmul32_m(
        ax0_0 ^ ay0_0, ax0_1 ^ ay0_1, ax0_2 ^ ay0_2, ax1_0 ^ ay1_0, ax1_1 ^ ay1_1, ax1_2 ^ ay1_2,
        bx0_0 ^ by0_0, bx0_1 ^ by0_1, bx0_2 ^ by0_2, bx1_0 ^ by1_0, bx1_1 ^ by1_1, bx1_2 ^ by1_2,
    ) ^ p0 ^ p1;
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

fn k_times_x(v: vec2<u32>) -> vec2<u32> {
    let mask = 0u - (v.y >> 31u);
    return vec2<u32>((v.x << 1u) ^ (mask & 0x1bu), (v.y << 1u) | (v.x >> 31u));
}

fn e128_times_x(a: vec4<u32>) -> vec4<u32> { return vec4<u32>(k_times_x(a.xy), k_times_x(a.zw)); }
fn e128_times_y(a: vec4<u32>) -> vec4<u32> { return vec4<u32>(a.zw, a.xy ^ k_times_x(a.zw)); }

fn e128_mul(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    let p0 = clmul64(a.xy, b.xy);
    let p1 = clmul64(a.zw, b.zw);
    let pm = clmul64(a.xy ^ a.zw, b.xy ^ b.zw) ^ p0 ^ p1;
    let p1s = vec4<u32>(p1.x << 1u, (p1.y << 1u) | (p1.x >> 31u), (p1.z << 1u) | (p1.y >> 31u), (p1.w << 1u) | (p1.z >> 31u));
    return vec4<u32>(reduce64(p0 ^ p1), reduce64(pm ^ p1s));
}

fn e256_zero() -> E256 { return E256(vec4<u32>(0u), vec4<u32>(0u)); }
fn e256_add(a: E256, b: E256) -> E256 { return E256(a.c0 ^ b.c0, a.c1 ^ b.c1); }

fn e256_mul(a: E256, b: E256) -> E256 {
    let p0 = e128_mul(a.c0, b.c0);
    let p1 = e128_mul(a.c1, b.c1);
    let pm = e128_mul(a.c0 ^ a.c1, b.c0 ^ b.c1) ^ p0 ^ p1;
    return E256(p0 ^ e128_times_y(p1), pm ^ e128_times_x(p1));
}

fn reduce4_store(tid: u32, v0: E256, v1: E256, v2: E256, v3: E256, eqg: E256, out_base: u32) {
    red0[tid] = v0;
    red1[tid] = v1;
    red2[tid] = v2;
    red3[tid] = v3;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            red0[tid] = e256_add(red0[tid], red0[tid + s]);
            red1[tid] = e256_add(red1[tid], red1[tid + s]);
            red2[tid] = e256_add(red2[tid], red2[tid + s]);
            red3[tid] = e256_add(red3[tid], red3[tid + s]);
        }
        workgroupBarrier();
    }
    if (tid < 4u) {
        var v: E256;
        switch (tid) {
            case 0u: { v = red0[0]; }
            case 1u: { v = red1[0]; }
            case 2u: { v = red2[0]; }
            default: { v = red3[0]; }
        }
        partials[out_base + tid] = e256_mul(v, eqg);
    }
    workgroupBarrier();
}

@compute @workgroup_size(64)
fn hc2_round_quad(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let z = lid.x;
    let task = wid.x;
    let y_split = wid.y;
    let n_qs = q_params.n_quads_seg;
    let j_splits = q_params.j_splits;
    let seg = select(0u, 1u, task >= n_qs);
    let q_idx = select(task, task - n_qs, seg == 1u);

    let r0 = (seg * n_qs + q_idx) * 4u;
    let r1 = r0 + 1u;
    let r2 = r0 + 2u;
    let r3 = r0 + 3u;

    let use_alpha = select(q_params.has_alpha_seg0 != 0u, q_params.has_alpha_seg1 != 0u, seg == 1u);
    let y_lim = select(5u, q_params.seg1_y_limit, seg == 1u);
    let y_start = select(0u, y_split, j_splits == 5u);
    let y_end = min(y_lim, select(5u, y_split + 1u, j_splits == 5u));

    var s0 = e256_zero(); var s1 = e256_zero(); var s2 = e256_zero(); var s3 = e256_zero();
    var s4 = e256_zero(); var s5 = e256_zero(); var s6 = e256_zero(); var s7 = e256_zero();

    for (var y: u32 = y_start; y < y_end; y = y + 1u) {
        let y_lane = y * 5u;
        var a0 = table_rows[r0 * 1600u + (y_lane + 1u) * 64u + z];
        var a1 = table_rows[r1 * 1600u + (y_lane + 1u) * 64u + z];
        var a2 = table_rows[r2 * 1600u + (y_lane + 1u) * 64u + z];
        var a3 = table_rows[r3 * 1600u + (y_lane + 1u) * 64u + z];

        var y0 = table_rows[r0 * 1600u + (y_lane + 2u) * 64u + z];
        var y1 = table_rows[r1 * 1600u + (y_lane + 2u) * 64u + z];
        var y2 = table_rows[r2 * 1600u + (y_lane + 2u) * 64u + z];
        var y3 = table_rows[r3 * 1600u + (y_lane + 2u) * 64u + z];

        for (var x: u32 = 0u; x < 5u; x = x + 1u) {
            if (x > 0u) {
                a0 = y0; a1 = y1; a2 = y2; a3 = y3;
                let nx2 = select(x + 2u, x - 3u, x + 2u >= 5u);
                let pos2 = (y_lane + nx2) * 64u + z;
                y0 = table_rows[r0 * 1600u + pos2];
                y1 = table_rows[r1 * 1600u + pos2];
                y2 = table_rows[r2 * 1600u + pos2];
                y3 = table_rows[r3 * 1600u + pos2];
            }

            let j = (y_lane + x) * 64u + z;
            var cj = const_seg0[j];
            if (seg == 1u) {
                cj = const_seg1[j];
            }

            var b0 = a0; var b1 = a1; var b2 = a2; var b3 = a3;
            if (!use_alpha) {
                let wj = w_seg1[j];
                b0 = e256_mul(b0, wj);
                b1 = e256_mul(b1, wj);
                b2 = e256_mul(b2, wj);
                b3 = e256_mul(b3, wj);
            }

            s0 = e256_add(s0, e256_mul(e256_add(b0, cj), y0));
            s1 = e256_add(s1, e256_mul(e256_add(b0, b1), e256_add(y0, y1)));
            s2 = e256_add(s2, e256_mul(e256_add(b2, cj), y2));
            s3 = e256_add(s3, e256_mul(e256_add(b2, b3), e256_add(y2, y3)));
            s4 = e256_add(s4, e256_mul(e256_add(b1, cj), y1));
            let b02 = e256_add(b0, b2);
            let y02 = e256_add(y0, y2);
            s5 = e256_add(s5, e256_mul(b02, y02));
            let b13 = e256_add(b1, b3);
            let y13 = e256_add(y1, y3);
            s6 = e256_add(s6, e256_mul(b13, y13));
            s7 = e256_add(s7, e256_mul(e256_add(b02, b13), e256_add(y02, y13)));
        }
    }

    let eqg = eq_quad[task];
    let n_tasks_x = select(2u * n_qs, q_params._pad0, q_params._pad0 != 0u);
    let wg_id = y_split * n_tasks_x + task;
    reduce4_store(z, s0, s1, s2, s3, eqg, wg_id * 8u + 0u);
    reduce4_store(z, s4, s5, s6, s7, eqg, wg_id * 8u + 4u);
}

@compute @workgroup_size(64)
fn reduce_quad_e256(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let slot = wid.x;
    let n_wgs = q_params.total_wgs;
    var acc = e256_zero();
    for (var w: u32 = tid; w < n_wgs; w = w + 64u) {
        acc = e256_add(acc, partials[w * 8u + slot]);
    }
    red0[tid] = acc;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            red0[tid] = e256_add(red0[tid], red0[tid + s]);
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        final_out[slot] = red0[0];
    }
}
