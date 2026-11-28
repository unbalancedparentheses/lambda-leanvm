// Portable WebGPU (WGSL) Row-Major Low-VGPR 5-Lane-Rotating Deferred-Reduce `Round::quad_sums` (`round_quad_f128.wgsl`)!
//
// Dedicated 4.00 KiB LDS module (`<= 8.00 KiB` -> FULL 8 WGs/CU = 16 Wave32s/CU = 4 Wave32s/SIMD on RDNA 4!):
// 1. `@workgroup_size(64)` maps `tid = z in 0..63` -> 100% coalesced 1024-byte contiguous VRAM bursts!
// 2. 5-lane row rotation across `x = 0..4`: loads `table_rows` 40% fewer times while keeping peak VGPRs low!
// 3. Deferred `reduce64` on all 8 accumulators `s0..s7` (reduces ONCE per WG instead of 25x!).
// 4. `j_splits = 1` on Pass 0 (`2,048` WGs) and `j_splits = 5` on Passes 1..3 (`2,560 / 640 / 160` WGs -> 100% CU saturation!).

struct QuadParams {
    n_groups: u32,
    group_size: u32, // 4 (or 2 for final pair)
    j_splits: u32,   // 1 (all 5 `y` rows per WG) or 5 (1 `y` row per WG)
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> params: QuadParams;
@group(0) @binding(1) var<storage, read> table_rows: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> claim_weights: array<vec4<u32>>; // 1600 F128s
@group(0) @binding(3) var<storage, read> const_f128: array<vec4<u32>>;    // 1600 F128s
@group(0) @binding(5) var<storage, read> eq_quad: array<vec4<u32>>;       // n_groups F128s
@group(0) @binding(6) var<storage, read_write> partials: array<vec4<u32>>; // n_groups * j_splits * 8 F128s

// Strictly 4.00 KiB LDS (`<= 8.00 KiB` -> FULL 8 WGs/CU = 4 Wave32s/SIMD on RDNA 4!)
var<workgroup> red0: array<vec4<u32>, 64>;
var<workgroup> red1: array<vec4<u32>, 64>;
var<workgroup> red2: array<vec4<u32>, 64>;
var<workgroup> red3: array<vec4<u32>, 64>;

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

struct Unred128 {
    c0: vec4<u32>,
    c1: vec4<u32>,
}

fn f128_mul_add_unred(acc: Unred128, a: vec4<u32>, b: vec4<u32>) -> Unred128 {
    let p0 = clmul64(a.xy, b.xy);
    let p1 = clmul64(a.zw, b.zw);
    let pm = clmul64(a.xy ^ a.zw, b.xy ^ b.zw) ^ p0 ^ p1;
    let p1s = vec4<u32>(p1.x << 1u, (p1.y << 1u) | (p1.x >> 31u), (p1.z << 1u) | (p1.y >> 31u), (p1.w << 1u) | (p1.z >> 31u));
    return Unred128(acc.c0 ^ p0 ^ p1, acc.c1 ^ pm ^ p1s);
}

fn finish_unred(u: Unred128) -> vec4<u32> {
    let c0 = reduce64(u.c0);
    let c1 = reduce64(u.c1);
    return vec4<u32>(c0.x, c0.y, c1.x, c1.y);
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

fn load_direct_f128(row: u32, j: u32) -> vec4<u32> {
    let base = row * 3200u + j;
    return vec4<u32>(table_rows[base], table_rows[base + 1600u]);
}

fn reduce4_store(tid: u32, v0: vec4<u32>, v1: vec4<u32>, v2: vec4<u32>, v3: vec4<u32>, eqg: vec4<u32>, out_base: u32) {
    red0[tid] = v0;
    red1[tid] = v1;
    red2[tid] = v2;
    red3[tid] = v3;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            red0[tid] ^= red0[tid + s];
            red1[tid] ^= red1[tid + s];
            red2[tid] ^= red2[tid + s];
            red3[tid] ^= red3[tid + s];
        }
        workgroupBarrier();
    }
    if (tid < 4u) {
        var v: vec4<u32>;
        switch (tid) {
            case 0u: { v = red0[0]; }
            case 1u: { v = red1[0]; }
            case 2u: { v = red2[0]; }
            default: { v = red3[0]; }
        }
        partials[out_base + tid] = f128_mul(v, eqg);
    }
    workgroupBarrier();
}

// Dispatch: `(n_groups, j_splits, 1)` with `@workgroup_size(64)` (`tid = z in 0..63`)!
@compute @workgroup_size(64)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let z = lid.x; // 0..63
    let g = wid.x;
    let y_split = wid.y;
    let group_size = params.group_size;
    let j_splits = params.j_splits;

    let r0 = g * group_size;
    let r1 = r0 + (1u % group_size);
    let r2 = r0 + (2u % group_size);
    let r3 = r0 + (3u % group_size);

    let y_start = select(0u, y_split, j_splits == 5u);
    let y_end = select(5u, y_split + 1u, j_splits == 5u);

    var s0 = Unred128(vec4<u32>(0u), vec4<u32>(0u));
    var s1 = Unred128(vec4<u32>(0u), vec4<u32>(0u));
    var s2 = Unred128(vec4<u32>(0u), vec4<u32>(0u));
    var s3 = Unred128(vec4<u32>(0u), vec4<u32>(0u));
    var s4 = Unred128(vec4<u32>(0u), vec4<u32>(0u));
    var s5 = Unred128(vec4<u32>(0u), vec4<u32>(0u));
    var s6 = Unred128(vec4<u32>(0u), vec4<u32>(0u));
    var s7 = Unred128(vec4<u32>(0u), vec4<u32>(0u));

    for (var y: u32 = y_start; y < y_end; y = y + 1u) {
        let y_lane = y * 5u;
        var a0 = load_direct_f128(r0, (y_lane + 1u) * 64u + z);
        var a1 = load_direct_f128(r1, (y_lane + 1u) * 64u + z);
        var a2 = load_direct_f128(r2, (y_lane + 1u) * 64u + z);
        var a3 = load_direct_f128(r3, (y_lane + 1u) * 64u + z);

        var y0 = load_direct_f128(r0, (y_lane + 2u) * 64u + z);
        var y1 = load_direct_f128(r1, (y_lane + 2u) * 64u + z);
        var y2 = load_direct_f128(r2, (y_lane + 2u) * 64u + z);
        var y3 = load_direct_f128(r3, (y_lane + 2u) * 64u + z);

        for (var x: u32 = 0u; x < 5u; x = x + 1u) {
            if (x > 0u) {
                a0 = y0; a1 = y1; a2 = y2; a3 = y3;
                let nx2 = select(x + 2u, x - 3u, x + 2u >= 5u);
                let pos2 = (y_lane + nx2) * 64u + z;
                y0 = load_direct_f128(r0, pos2);
                y1 = load_direct_f128(r1, pos2);
                y2 = load_direct_f128(r2, pos2);
                y3 = load_direct_f128(r3, pos2);
            }

            let j = (y_lane + x) * 64u + z;
            let wj = claim_weights[j];
            let cj = const_f128[j];

            var b0 = f128_mul(a0, wj);
            s0 = f128_mul_add_unred(s0, b0 ^ cj, y0);

            var b1 = f128_mul(a1, wj);
            s4 = f128_mul_add_unred(s4, b1 ^ cj, y1);
            s1 = f128_mul_add_unred(s1, b0 ^ b1, y0 ^ y1);

            let b2 = f128_mul(a2, wj);
            s2 = f128_mul_add_unred(s2, b2 ^ cj, y2);
            b0 ^= b2;
            s5 = f128_mul_add_unred(s5, b0, y0 ^ y2);

            let b3 = f128_mul(a3, wj);
            s3 = f128_mul_add_unred(s3, b2 ^ b3, y2 ^ y3);
            b1 ^= b3;
            s6 = f128_mul_add_unred(s6, b1, y1 ^ y3);
            s7 = f128_mul_add_unred(s7, b0 ^ b1, (y0 ^ y2) ^ (y1 ^ y3));
        }
    }

    let eqg = eq_quad[g];
    let wg_id = y_split * params.n_groups + g;
    reduce4_store(z, finish_unred(s0), finish_unred(s1), finish_unred(s2), finish_unred(s3), eqg, wg_id * 8u + 0u);
    reduce4_store(z, finish_unred(s4), finish_unred(s5), finish_unred(s6), finish_unred(s7), eqg, wg_id * 8u + 4u);
}
