// Portable WebGPU (WGSL) fused `leanVM` `Layer::pack_products` kernel — v3 (Ultra-Low-VGPR Single-Block).
//
// Same 28 KB LDS as v1, but:
// - Eliminates dynamic-indexed `var row_u: array<u32, 20>` spill completely (direct L1-cached reads).
// - Stores running `total` in `partials` (updated once per block), keeping live VGPRs minimal
//   for maximum wave occupancy on RDNA 4 / NVIDIA / Apple Metal.
// - Batches 4 `stage` LDS loads before LUT lookups for max ILP.

struct Params {
    n_tasks: u32,
    n_wg: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> blocks: array<u32>;
@group(0) @binding(2) var<storage, read> global_lut: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> task_weights: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> rmfe_tables: array<u32>;
@group(0) @binding(5) var<storage, read_write> partials: array<vec4<u32>>;

var<workgroup> lut0: array<u32, 1024>;
var<workgroup> lut1: array<u32, 1024>;
var<workgroup> lut2: array<u32, 1024>;
var<workgroup> lut3: array<u32, 1024>;
var<workgroup> stage: array<u32, 3072>;

fn clmul12(x: u32, y: u32) -> u32 {
    let x0 = x & 0x249u; let x1 = x & 0x492u; let x2 = x & 0x924u;
    let y0 = y & 0x249u; let y1 = y & 0x492u; let y2 = y & 0x924u;
    let z0 = (x0 * y0) ^ (x1 * y2) ^ (x2 * y1);
    let z1 = (x0 * y1) ^ (x1 * y0) ^ (x2 * y2);
    let z2 = (x0 * y2) ^ (x1 * y1) ^ (x2 * y0);
    return (z0 & 0x249249u) | (z1 & 0x492492u) | (z2 & 0x924924u);
}

fn clmul24(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xfffu; let a1 = a >> 12u;
    let b0 = b & 0xfffu; let b1 = b >> 12u;
    let p0 = clmul12(a0, b0);
    let p1 = clmul12(a1, b1);
    let pm = clmul12(a0 ^ a1, b0 ^ b1) ^ p0 ^ p1;
    return vec2<u32>(p0 ^ (pm << 12u) ^ (p1 << 24u), (pm >> 20u) ^ (p1 >> 8u));
}

fn clmul32_low(a: u32, b: u32) -> u32 {
    let x0 = a & 0x11111111u; let x1 = a & 0x22222222u; let x2 = a & 0x44444444u; let x3 = a & 0x88888888u;
    let y0 = b & 0x11111111u; let y1 = b & 0x22222222u; let y2 = b & 0x44444444u; let y3 = b & 0x88888888u;
    let z0 = (x0 * y0) ^ (x1 * y3) ^ (x2 * y2) ^ (x3 * y1);
    let z1 = (x0 * y1) ^ (x1 * y0) ^ (x2 * y3) ^ (x3 * y2);
    let z2 = (x0 * y2) ^ (x1 * y1) ^ (x2 * y0) ^ (x3 * y3);
    let z3 = (x0 * y3) ^ (x1 * y2) ^ (x2 * y1) ^ (x3 * y0);
    return (z0 & 0x11111111u) | (z1 & 0x22222222u) | (z2 & 0x44444444u) | (z3 & 0x88888888u);
}

fn clmul32(a: u32, b: u32) -> vec2<u32> {
    return vec2<u32>(clmul32_low(a, b), reverseBits(clmul32_low(reverseBits(a), reverseBits(b))) >> 1u);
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

fn rmfe_embed(u: u32) -> u32 {
    return rmfe_tables[u & 255u] ^ rmfe_tables[256u + (u >> 8u)];
}

fn chi_prod(ua: u32, ub: u32, uc: u32) -> vec2<u32> {
    let ac = ua ^ uc;
    let ac_lo = 512u + ((ac & 255u) << 1u);
    let ac_hi = 1024u + ((ac >> 8u) << 1u);
    let lin = vec2<u32>(
        rmfe_tables[ac_lo] ^ rmfe_tables[ac_hi],
        rmfe_tables[ac_lo + 1u] ^ rmfe_tables[ac_hi + 1u],
    );
    return lin ^ clmul24(rmfe_embed(ub), rmfe_embed(uc));
}

fn load_u16(base: u32, j: u32, q_u32: u32, q_shift: u32) -> u32 {
    return (blocks[base + j * 16u + q_u32] >> q_shift) & 0xffffu;
}

fn col_out_idx(s: u32, byte_idx: u32) -> u32 {
    let w = s >> 5u;
    let q = s & 31u;
    var c: u32;
    if (w < 8u) {
        c = byte_idx * 8u + w;
    } else {
        let hw = w - 8u;
        c = 32u + 2u * hw + (byte_idx & 1u) * 8u + (byte_idx >> 1u);
    }
    return q * 48u + c;
}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let q_write = tid & 31u;
    let zb = tid >> 5u;
    let q_u32 = q_write >> 1u;
    let q_shift = (q_write & 1u) * 16u;
    let stage_wbase = zb * 384u + q_write;

    let s_base = tid >> 2u;
    let byte_idx = tid & 3u;
    let r_shift = byte_idx * 8u;

    let out_base = wid.x * 1536u;
    let oi0 = out_base + col_out_idx(s_base + 0u,   byte_idx);
    let oi1 = out_base + col_out_idx(s_base + 64u,  byte_idx);
    let oi2 = out_base + col_out_idx(s_base + 128u, byte_idx);
    let oi3 = out_base + col_out_idx(s_base + 192u, byte_idx);
    let oi4 = out_base + col_out_idx(s_base + 256u, byte_idx);
    let oi5 = out_base + col_out_idx(s_base + 320u, byte_idx);

    partials[oi0] = vec4<u32>(0u);
    partials[oi1] = vec4<u32>(0u);
    partials[oi2] = vec4<u32>(0u);
    partials[oi3] = vec4<u32>(0u);
    partials[oi4] = vec4<u32>(0u);
    partials[oi5] = vec4<u32>(0u);

    let n_tasks = params.n_tasks;
    let n_wg = params.n_wg;

    for (var task: u32 = wid.x; task < n_tasks; task = task + n_wg) {
        let block_base = task * 25600u;

        var acc0 = vec4<u32>(0u);
        var acc1 = vec4<u32>(0u);
        var acc2 = vec4<u32>(0u);
        var acc3 = vec4<u32>(0u);
        var acc4 = vec4<u32>(0u);
        var acc5 = vec4<u32>(0u);

        for (var y: u32 = 0u; y < 5u; y = y + 1u) {
            for (var x: u32 = 0u; x < 5u; x = x + 1u) {
                let x1 = select(x + 1u, x - 4u, x + 1u >= 5u);
                let x2 = select(x + 2u, x - 3u, x + 2u >= 5u);
                let lane0 = (x  + 5u * y) * 64u + zb * 8u;
                let lane1 = (x1 + 5u * y) * 64u + zb * 8u;
                let lane2 = (x2 + 5u * y) * 64u + zb * 8u;

                let p0 = chi_prod(load_u16(block_base, lane0 + 0u, q_u32, q_shift), load_u16(block_base, lane1 + 0u, q_u32, q_shift), load_u16(block_base, lane2 + 0u, q_u32, q_shift));
                let p1 = chi_prod(load_u16(block_base, lane0 + 1u, q_u32, q_shift), load_u16(block_base, lane1 + 1u, q_u32, q_shift), load_u16(block_base, lane2 + 1u, q_u32, q_shift));
                let p2 = chi_prod(load_u16(block_base, lane0 + 2u, q_u32, q_shift), load_u16(block_base, lane1 + 2u, q_u32, q_shift), load_u16(block_base, lane2 + 2u, q_u32, q_shift));
                let p3 = chi_prod(load_u16(block_base, lane0 + 3u, q_u32, q_shift), load_u16(block_base, lane1 + 3u, q_u32, q_shift), load_u16(block_base, lane2 + 3u, q_u32, q_shift));
                let p4 = chi_prod(load_u16(block_base, lane0 + 4u, q_u32, q_shift), load_u16(block_base, lane1 + 4u, q_u32, q_shift), load_u16(block_base, lane2 + 4u, q_u32, q_shift));
                let p5 = chi_prod(load_u16(block_base, lane0 + 5u, q_u32, q_shift), load_u16(block_base, lane1 + 5u, q_u32, q_shift), load_u16(block_base, lane2 + 5u, q_u32, q_shift));
                let p6 = chi_prod(load_u16(block_base, lane0 + 6u, q_u32, q_shift), load_u16(block_base, lane1 + 6u, q_u32, q_shift), load_u16(block_base, lane2 + 6u, q_u32, q_shift));
                let p7 = chi_prod(load_u16(block_base, lane0 + 7u, q_u32, q_shift), load_u16(block_base, lane1 + 7u, q_u32, q_shift), load_u16(block_base, lane2 + 7u, q_u32, q_shift));

                var lo0 = p0.x; var lo1 = p1.x; var lo2 = p2.x; var lo3 = p3.x;
                var lo4 = p4.x; var lo5 = p5.x; var lo6 = p6.x; var lo7 = p7.x;
                var hi0 = p0.y; var hi1 = p1.y; var hi2 = p2.y; var hi3 = p3.y;
                var hi4 = p4.y; var hi5 = p5.y; var hi6 = p6.y; var hi7 = p7.y;

                var t: u32;
                t = ((lo0 >> 1u) ^ lo1) & 0x55555555u; lo1 ^= t; lo0 ^= (t << 1u);
                t = ((lo2 >> 1u) ^ lo3) & 0x55555555u; lo3 ^= t; lo2 ^= (t << 1u);
                t = ((lo4 >> 1u) ^ lo5) & 0x55555555u; lo5 ^= t; lo4 ^= (t << 1u);
                t = ((lo6 >> 1u) ^ lo7) & 0x55555555u; lo7 ^= t; lo6 ^= (t << 1u);

                t = ((lo0 >> 2u) ^ lo2) & 0x33333333u; lo2 ^= t; lo0 ^= (t << 2u);
                t = ((lo1 >> 2u) ^ lo3) & 0x33333333u; lo3 ^= t; lo1 ^= (t << 2u);
                t = ((lo4 >> 2u) ^ lo6) & 0x33333333u; lo6 ^= t; lo4 ^= (t << 2u);
                t = ((lo5 >> 2u) ^ lo7) & 0x33333333u; lo7 ^= t; lo5 ^= (t << 2u);

                t = ((lo0 >> 4u) ^ lo4) & 0x0f0f0f0fu; lo4 ^= t; lo0 ^= (t << 4u);
                t = ((lo1 >> 4u) ^ lo5) & 0x0f0f0f0fu; lo5 ^= t; lo1 ^= (t << 4u);
                t = ((lo2 >> 4u) ^ lo6) & 0x0f0f0f0fu; lo6 ^= t; lo2 ^= (t << 4u);
                t = ((lo3 >> 4u) ^ lo7) & 0x0f0f0f0fu; lo7 ^= t; lo3 ^= (t << 4u);

                t = ((hi0 >> 1u) ^ hi1) & 0x5555u; hi1 ^= t; hi0 ^= (t << 1u);
                t = ((hi2 >> 1u) ^ hi3) & 0x5555u; hi3 ^= t; hi2 ^= (t << 1u);
                t = ((hi4 >> 1u) ^ hi5) & 0x5555u; hi5 ^= t; hi4 ^= (t << 1u);
                t = ((hi6 >> 1u) ^ hi7) & 0x5555u; hi7 ^= t; hi6 ^= (t << 1u);

                t = ((hi0 >> 2u) ^ hi2) & 0x3333u; hi2 ^= t; hi0 ^= (t << 2u);
                t = ((hi1 >> 2u) ^ hi3) & 0x3333u; hi3 ^= t; hi1 ^= (t << 2u);
                t = ((hi4 >> 2u) ^ hi6) & 0x3333u; hi6 ^= t; hi4 ^= (t << 2u);
                t = ((hi5 >> 2u) ^ hi7) & 0x3333u; hi7 ^= t; hi5 ^= (t << 2u);

                t = ((hi0 >> 4u) ^ hi4) & 0x0f0fu; hi4 ^= t; hi0 ^= (t << 4u);
                t = ((hi1 >> 4u) ^ hi5) & 0x0f0fu; hi5 ^= t; hi1 ^= (t << 4u);
                t = ((hi2 >> 4u) ^ hi6) & 0x0f0fu; hi6 ^= t; hi2 ^= (t << 4u);
                t = ((hi3 >> 4u) ^ hi7) & 0x0f0fu; hi7 ^= t; hi3 ^= (t << 4u);

                stage[stage_wbase + 0u * 32u]  = lo0;
                stage[stage_wbase + 1u * 32u]  = lo1;
                stage[stage_wbase + 2u * 32u]  = lo2;
                stage[stage_wbase + 3u * 32u]  = lo3;
                stage[stage_wbase + 4u * 32u]  = lo4;
                stage[stage_wbase + 5u * 32u]  = lo5;
                stage[stage_wbase + 6u * 32u]  = lo6;
                stage[stage_wbase + 7u * 32u]  = lo7;
                stage[stage_wbase + 8u * 32u]  = hi0 | (hi1 << 16u);
                stage[stage_wbase + 9u * 32u]  = hi2 | (hi3 << 16u);
                stage[stage_wbase + 10u * 32u] = hi4 | (hi5 << 16u);
                stage[stage_wbase + 11u * 32u] = hi6 | (hi7 << 16u);

                let lane_chunk_base = (x + 5u * y) * 8u;

                for (var half: u32 = 0u; half < 2u; half = half + 1u) {
                    let c_base = lane_chunk_base + half * 4u;
                    let v0 = global_lut[(c_base + 0u) * 256u + tid];
                    let v1 = global_lut[(c_base + 1u) * 256u + tid];
                    let v2 = global_lut[(c_base + 2u) * 256u + tid];
                    let v3 = global_lut[(c_base + 3u) * 256u + tid];
                    lut0[0u   + tid] = v0.x; lut1[0u   + tid] = v0.y; lut2[0u   + tid] = v0.z; lut3[0u   + tid] = v0.w;
                    lut0[256u + tid] = v1.x; lut1[256u + tid] = v1.y; lut2[256u + tid] = v1.z; lut3[256u + tid] = v1.w;
                    lut0[512u + tid] = v2.x; lut1[512u + tid] = v2.y; lut2[512u + tid] = v2.z; lut3[512u + tid] = v2.w;
                    lut0[768u + tid] = v3.x; lut1[768u + tid] = v3.y; lut2[768u + tid] = v3.z; lut3[768u + tid] = v3.w;

                    workgroupBarrier();

                    let sb = half * 1536u + s_base;
                    var u0: u32; var u1: u32; var u2: u32; var u3: u32;
                    var b: u32;

                    u0 = stage[sb];        u1 = stage[sb + 384u];        u2 = stage[sb + 768u];        u3 = stage[sb + 1152u];
                    b = 0u   + ((u0 >> r_shift) & 255u); acc0 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 256u + ((u1 >> r_shift) & 255u); acc0 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 512u + ((u2 >> r_shift) & 255u); acc0 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 768u + ((u3 >> r_shift) & 255u); acc0 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

                    u0 = stage[sb + 64u];  u1 = stage[sb + 448u];        u2 = stage[sb + 832u];        u3 = stage[sb + 1216u];
                    b = 0u   + ((u0 >> r_shift) & 255u); acc1 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 256u + ((u1 >> r_shift) & 255u); acc1 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 512u + ((u2 >> r_shift) & 255u); acc1 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 768u + ((u3 >> r_shift) & 255u); acc1 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

                    u0 = stage[sb + 128u]; u1 = stage[sb + 512u];        u2 = stage[sb + 896u];        u3 = stage[sb + 1280u];
                    b = 0u   + ((u0 >> r_shift) & 255u); acc2 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 256u + ((u1 >> r_shift) & 255u); acc2 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 512u + ((u2 >> r_shift) & 255u); acc2 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 768u + ((u3 >> r_shift) & 255u); acc2 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

                    u0 = stage[sb + 192u]; u1 = stage[sb + 576u];        u2 = stage[sb + 960u];        u3 = stage[sb + 1344u];
                    b = 0u   + ((u0 >> r_shift) & 255u); acc3 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 256u + ((u1 >> r_shift) & 255u); acc3 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 512u + ((u2 >> r_shift) & 255u); acc3 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 768u + ((u3 >> r_shift) & 255u); acc3 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

                    u0 = stage[sb + 256u]; u1 = stage[sb + 640u];        u2 = stage[sb + 1024u];       u3 = stage[sb + 1408u];
                    b = 0u   + ((u0 >> r_shift) & 255u); acc4 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 256u + ((u1 >> r_shift) & 255u); acc4 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 512u + ((u2 >> r_shift) & 255u); acc4 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 768u + ((u3 >> r_shift) & 255u); acc4 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

                    u0 = stage[sb + 320u]; u1 = stage[sb + 704u];        u2 = stage[sb + 1088u];       u3 = stage[sb + 1472u];
                    b = 0u   + ((u0 >> r_shift) & 255u); acc5 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 256u + ((u1 >> r_shift) & 255u); acc5 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 512u + ((u2 >> r_shift) & 255u); acc5 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 768u + ((u3 >> r_shift) & 255u); acc5 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

                    workgroupBarrier();
                }
            }
        }

        let tw = task_weights[task];
        partials[oi0] ^= f128_mul(acc0, tw);
        partials[oi1] ^= f128_mul(acc1, tw);
        partials[oi2] ^= f128_mul(acc2, tw);
        partials[oi3] ^= f128_mul(acc3, tw);
        partials[oi4] ^= f128_mul(acc4, tw);
        partials[oi5] ^= f128_mul(acc5, tw);
    }
}
