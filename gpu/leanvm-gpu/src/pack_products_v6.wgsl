// Portable WebGPU (WGSL) fused `leanVM` `Layer::pack_products` kernel — v6
// (4-Byte-Per-Read Dual-Block SoA64 M4RI-8, 4x fewer `stage` LDS reads + L0-hot row traversal!).
//
// Key optimization over v4:
// - 2 blocks x 384 staged u32s = 768 u32s = EXACTLY 3 u32s per thread across 256 threads!
// - Each thread owns all 4 column bytes of 3 staged u32s (= 12 columns/thread), cutting
//   `stage` LDS reads by 4x (from 48 to 12 per half-lane) with zero bank conflicts!
// - Loop order `y -> half -> x` keeps all 5 lanes of the active 32-slice half-row (20 KiB)
//   100% resident in RDNA 4's 32 KiB L0 vector cache.
// - Writes block 0 and block 1 partials to disjoint slices `(2*wid.x + blk) * 1536` (zero races).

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

// 16 KB SoA-64 M4RI-8 LUT (4 chunks x 256 entries x 2 vec2<u32>)
var<workgroup> lut_lo: array<vec2<u32>, 1024>;
var<workgroup> lut_hi: array<vec2<u32>, 1024>;

// 12 KB transposed column-byte stage:
//   stage[zb4 * 768 + blk * 384 + w * 32 + q]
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

    // Writer assignment: 256 threads = 2 blocks (blk = 0, 1) x 4 z-chunks (zb4 = 0..3) x 32 packs (q = 0..31)
    let q_write = tid & 31u;
    let zb4 = (tid >> 5u) & 3u;
    let blk_idx = tid >> 7u;
    let q_u32 = q_write >> 1u;
    let q_shift = (q_write & 1u) * 16u;
    let stage_wbase = zb4 * 768u + blk_idx * 384u + q_write;

    // Reader assignment: 3 staged u32 slots per thread (slot0=tid, slot1=tid+256, slot2=tid+512)
    // Each slot holds 4 column bytes -> 12 columns/thread!
    let slot0 = tid;
    let slot1 = tid + 256u;
    let slot2 = tid + 512u;

    let slot1_blk = select(0u, 1u, slot1 >= 384u);
    let slot1_s = select(slot1, slot1 - 384u, slot1 >= 384u);
    let slot2_s = slot2 - 384u;

    let pbase0 = (wid.x * 2u + 0u) * 1536u;
    let pbase1 = (wid.x * 2u + 1u) * 1536u;
    let pbase_s1 = select(pbase0, pbase1, slot1_blk == 1u);

    let o00 = pbase0   + col_out_idx(slot0, 0u);
    let o01 = pbase0   + col_out_idx(slot0, 1u);
    let o02 = pbase0   + col_out_idx(slot0, 2u);
    let o03 = pbase0   + col_out_idx(slot0, 3u);

    let o10 = pbase_s1 + col_out_idx(slot1_s, 0u);
    let o11 = pbase_s1 + col_out_idx(slot1_s, 1u);
    let o12 = pbase_s1 + col_out_idx(slot1_s, 2u);
    let o13 = pbase_s1 + col_out_idx(slot1_s, 3u);

    let o20 = pbase1   + col_out_idx(slot2_s, 0u);
    let o21 = pbase1   + col_out_idx(slot2_s, 1u);
    let o22 = pbase1   + col_out_idx(slot2_s, 2u);
    let o23 = pbase1   + col_out_idx(slot2_s, 3u);

    partials[o00] = vec4<u32>(0u); partials[o01] = vec4<u32>(0u); partials[o02] = vec4<u32>(0u); partials[o03] = vec4<u32>(0u);
    partials[o10] = vec4<u32>(0u); partials[o11] = vec4<u32>(0u); partials[o12] = vec4<u32>(0u); partials[o13] = vec4<u32>(0u);
    partials[o20] = vec4<u32>(0u); partials[o21] = vec4<u32>(0u); partials[o22] = vec4<u32>(0u); partials[o23] = vec4<u32>(0u);

    let n_tasks = params.n_tasks;
    let n_wg = params.n_wg;
    let n_pairs = (n_tasks + 1u) >> 1u;

    for (var pair: u32 = wid.x; pair < n_pairs; pair = pair + n_wg) {
        let task0 = pair * 2u;
        let task1 = task0 + 1u;
        let has1 = task1 < n_tasks;
        let my_task = select(task0, min(task1, n_tasks - 1u), blk_idx == 1u);
        let my_block_base = my_task * 25600u;

        // 12 accumulators (4 bytes of slot0, 4 bytes of slot1, 4 bytes of slot2)
        var c00l = vec2<u32>(0u); var c00h = vec2<u32>(0u);
        var c01l = vec2<u32>(0u); var c01h = vec2<u32>(0u);
        var c02l = vec2<u32>(0u); var c02h = vec2<u32>(0u);
        var c03l = vec2<u32>(0u); var c03h = vec2<u32>(0u);

        var c10l = vec2<u32>(0u); var c10h = vec2<u32>(0u);
        var c11l = vec2<u32>(0u); var c11h = vec2<u32>(0u);
        var c12l = vec2<u32>(0u); var c12h = vec2<u32>(0u);
        var c13l = vec2<u32>(0u); var c13h = vec2<u32>(0u);

        var c20l = vec2<u32>(0u); var c20h = vec2<u32>(0u);
        var c21l = vec2<u32>(0u); var c21h = vec2<u32>(0u);
        var c22l = vec2<u32>(0u); var c22h = vec2<u32>(0u);
        var c23l = vec2<u32>(0u); var c23h = vec2<u32>(0u);

        for (var y: u32 = 0u; y < 5u; y = y + 1u) {
            for (var half: u32 = 0u; half < 2u; half = half + 1u) {
                let z_base = half * 32u + zb4 * 8u;
                for (var x: u32 = 0u; x < 5u; x = x + 1u) {
                    let x1 = select(x + 1u, x - 4u, x + 1u >= 5u);
                    let x2 = select(x + 2u, x - 3u, x + 2u >= 5u);
                    let lane0 = (x  + 5u * y) * 64u;
                    let lane1 = (x1 + 5u * y) * 64u;
                    let lane2 = (x2 + 5u * y) * 64u;

                    let p0 = chi_prod(load_u16(my_block_base, lane0 + z_base + 0u, q_u32, q_shift), load_u16(my_block_base, lane1 + z_base + 0u, q_u32, q_shift), load_u16(my_block_base, lane2 + z_base + 0u, q_u32, q_shift));
                    let p1 = chi_prod(load_u16(my_block_base, lane0 + z_base + 1u, q_u32, q_shift), load_u16(my_block_base, lane1 + z_base + 1u, q_u32, q_shift), load_u16(my_block_base, lane2 + z_base + 1u, q_u32, q_shift));
                    let p2 = chi_prod(load_u16(my_block_base, lane0 + z_base + 2u, q_u32, q_shift), load_u16(my_block_base, lane1 + z_base + 2u, q_u32, q_shift), load_u16(my_block_base, lane2 + z_base + 2u, q_u32, q_shift));
                    let p3 = chi_prod(load_u16(my_block_base, lane0 + z_base + 3u, q_u32, q_shift), load_u16(my_block_base, lane1 + z_base + 3u, q_u32, q_shift), load_u16(my_block_base, lane2 + z_base + 3u, q_u32, q_shift));
                    let p4 = chi_prod(load_u16(my_block_base, lane0 + z_base + 4u, q_u32, q_shift), load_u16(my_block_base, lane1 + z_base + 4u, q_u32, q_shift), load_u16(my_block_base, lane2 + z_base + 4u, q_u32, q_shift));
                    let p5 = chi_prod(load_u16(my_block_base, lane0 + z_base + 5u, q_u32, q_shift), load_u16(my_block_base, lane1 + z_base + 5u, q_u32, q_shift), load_u16(my_block_base, lane2 + z_base + 5u, q_u32, q_shift));
                    let p6 = chi_prod(load_u16(my_block_base, lane0 + z_base + 6u, q_u32, q_shift), load_u16(my_block_base, lane1 + z_base + 6u, q_u32, q_shift), load_u16(my_block_base, lane2 + z_base + 6u, q_u32, q_shift));
                    let p7 = chi_prod(load_u16(my_block_base, lane0 + z_base + 7u, q_u32, q_shift), load_u16(my_block_base, lane1 + z_base + 7u, q_u32, q_shift), load_u16(my_block_base, lane2 + z_base + 7u, q_u32, q_shift));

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

                    let c_base = (x + 5u * y) * 8u + half * 4u;
                    let v0 = global_lut[(c_base + 0u) * 256u + tid];
                    let v1 = global_lut[(c_base + 1u) * 256u + tid];
                    let v2 = global_lut[(c_base + 2u) * 256u + tid];
                    let v3 = global_lut[(c_base + 3u) * 256u + tid];
                    lut_lo[0u   + tid] = v0.xy; lut_hi[0u   + tid] = v0.zw;
                    lut_lo[256u + tid] = v1.xy; lut_hi[256u + tid] = v1.zw;
                    lut_lo[512u + tid] = v2.xy; lut_hi[512u + tid] = v2.zw;
                    lut_lo[768u + tid] = v3.xy; lut_hi[768u + tid] = v3.zw;

                    workgroupBarrier();

                    // ONLY 12 bank-free `stage` LDS reads total (down from 48 in v4!)
                    var k0: u32; var k1: u32; var k2: u32; var k3: u32;

                    // Chunk 0 (base 0 in lut, 0 in stage)
                    let a0 = stage[slot0]; let a1 = stage[slot1]; let a2 = stage[slot2];
                    k0 = a0 & 255u; k1 = (a0 >> 8u) & 255u; k2 = (a0 >> 16u) & 255u; k3 = a0 >> 24u;
                    c00l ^= lut_lo[k0]; c00h ^= lut_hi[k0]; c01l ^= lut_lo[k1]; c01h ^= lut_hi[k1];
                    c02l ^= lut_lo[k2]; c02h ^= lut_hi[k2]; c03l ^= lut_lo[k3]; c03h ^= lut_hi[k3];
                    k0 = a1 & 255u; k1 = (a1 >> 8u) & 255u; k2 = (a1 >> 16u) & 255u; k3 = a1 >> 24u;
                    c10l ^= lut_lo[k0]; c10h ^= lut_hi[k0]; c11l ^= lut_lo[k1]; c11h ^= lut_hi[k1];
                    c12l ^= lut_lo[k2]; c12h ^= lut_hi[k2]; c13l ^= lut_lo[k3]; c13h ^= lut_hi[k3];
                    k0 = a2 & 255u; k1 = (a2 >> 8u) & 255u; k2 = (a2 >> 16u) & 255u; k3 = a2 >> 24u;
                    c20l ^= lut_lo[k0]; c20h ^= lut_hi[k0]; c21l ^= lut_lo[k1]; c21h ^= lut_hi[k1];
                    c22l ^= lut_lo[k2]; c22h ^= lut_hi[k2]; c23l ^= lut_lo[k3]; c23h ^= lut_hi[k3];

                    // Chunk 1 (base 256 in lut, 768 in stage)
                    let b0 = stage[768u + slot0]; let b1 = stage[768u + slot1]; let b2 = stage[768u + slot2];
                    k0 = 256u + (b0 & 255u); k1 = 256u + ((b0 >> 8u) & 255u); k2 = 256u + ((b0 >> 16u) & 255u); k3 = 256u + (b0 >> 24u);
                    c00l ^= lut_lo[k0]; c00h ^= lut_hi[k0]; c01l ^= lut_lo[k1]; c01h ^= lut_hi[k1];
                    c02l ^= lut_lo[k2]; c02h ^= lut_hi[k2]; c03l ^= lut_lo[k3]; c03h ^= lut_hi[k3];
                    k0 = 256u + (b1 & 255u); k1 = 256u + ((b1 >> 8u) & 255u); k2 = 256u + ((b1 >> 16u) & 255u); k3 = 256u + (b1 >> 24u);
                    c10l ^= lut_lo[k0]; c10h ^= lut_hi[k0]; c11l ^= lut_lo[k1]; c11h ^= lut_hi[k1];
                    c12l ^= lut_lo[k2]; c12h ^= lut_hi[k2]; c13l ^= lut_lo[k3]; c13h ^= lut_hi[k3];
                    k0 = 256u + (b2 & 255u); k1 = 256u + ((b2 >> 8u) & 255u); k2 = 256u + ((b2 >> 16u) & 255u); k3 = 256u + (b2 >> 24u);
                    c20l ^= lut_lo[k0]; c20h ^= lut_hi[k0]; c21l ^= lut_lo[k1]; c21h ^= lut_hi[k1];
                    c22l ^= lut_lo[k2]; c22h ^= lut_hi[k2]; c23l ^= lut_lo[k3]; c23h ^= lut_hi[k3];

                    // Chunk 2 (base 512 in lut, 1536 in stage)
                    let d0 = stage[1536u + slot0]; let d1 = stage[1536u + slot1]; let d2 = stage[1536u + slot2];
                    k0 = 512u + (d0 & 255u); k1 = 512u + ((d0 >> 8u) & 255u); k2 = 512u + ((d0 >> 16u) & 255u); k3 = 512u + (d0 >> 24u);
                    c00l ^= lut_lo[k0]; c00h ^= lut_hi[k0]; c01l ^= lut_lo[k1]; c01h ^= lut_hi[k1];
                    c02l ^= lut_lo[k2]; c02h ^= lut_hi[k2]; c03l ^= lut_lo[k3]; c03h ^= lut_hi[k3];
                    k0 = 512u + (d1 & 255u); k1 = 512u + ((d1 >> 8u) & 255u); k2 = 512u + ((d1 >> 16u) & 255u); k3 = 512u + (d1 >> 24u);
                    c10l ^= lut_lo[k0]; c10h ^= lut_hi[k0]; c11l ^= lut_lo[k1]; c11h ^= lut_hi[k1];
                    c12l ^= lut_lo[k2]; c12h ^= lut_hi[k2]; c13l ^= lut_lo[k3]; c13h ^= lut_hi[k3];
                    k0 = 512u + (d2 & 255u); k1 = 512u + ((d2 >> 8u) & 255u); k2 = 512u + ((d2 >> 16u) & 255u); k3 = 512u + (d2 >> 24u);
                    c20l ^= lut_lo[k0]; c20h ^= lut_hi[k0]; c21l ^= lut_lo[k1]; c21h ^= lut_hi[k1];
                    c22l ^= lut_lo[k2]; c22h ^= lut_hi[k2]; c23l ^= lut_lo[k3]; c23h ^= lut_hi[k3];

                    // Chunk 3 (base 768 in lut, 2304 in stage)
                    let e0 = stage[2304u + slot0]; let e1 = stage[2304u + slot1]; let e2 = stage[2304u + slot2];
                    k0 = 768u + (e0 & 255u); k1 = 768u + ((e0 >> 8u) & 255u); k2 = 768u + ((e0 >> 16u) & 255u); k3 = 768u + (e0 >> 24u);
                    c00l ^= lut_lo[k0]; c00h ^= lut_hi[k0]; c01l ^= lut_lo[k1]; c01h ^= lut_hi[k1];
                    c02l ^= lut_lo[k2]; c02h ^= lut_hi[k2]; c03l ^= lut_lo[k3]; c03h ^= lut_hi[k3];
                    k0 = 768u + (e1 & 255u); k1 = 768u + ((e1 >> 8u) & 255u); k2 = 768u + ((e1 >> 16u) & 255u); k3 = 768u + (e1 >> 24u);
                    c10l ^= lut_lo[k0]; c10h ^= lut_hi[k0]; c11l ^= lut_lo[k1]; c11h ^= lut_hi[k1];
                    c12l ^= lut_lo[k2]; c12h ^= lut_hi[k2]; c13l ^= lut_lo[k3]; c13h ^= lut_hi[k3];
                    k0 = 768u + (e2 & 255u); k1 = 768u + ((e2 >> 8u) & 255u); k2 = 768u + ((e2 >> 16u) & 255u); k3 = 768u + (e2 >> 24u);
                    c20l ^= lut_lo[k0]; c20h ^= lut_hi[k0]; c21l ^= lut_lo[k1]; c21h ^= lut_hi[k1];
                    c22l ^= lut_lo[k2]; c22h ^= lut_hi[k2]; c23l ^= lut_lo[k3]; c23h ^= lut_hi[k3];

                    workgroupBarrier();
                }
            }
        }

        let tw0 = task_weights[task0];
        let tw1 = select(vec4<u32>(0u), task_weights[min(task1, n_tasks - 1u)], has1);
        let tw_s1 = select(tw0, tw1, slot1_blk == 1u);

        partials[o00] ^= f128_mul(vec4<u32>(c00l, c00h), tw0);
        partials[o01] ^= f128_mul(vec4<u32>(c01l, c01h), tw0);
        partials[o02] ^= f128_mul(vec4<u32>(c02l, c02h), tw0);
        partials[o03] ^= f128_mul(vec4<u32>(c03l, c03h), tw0);

        partials[o10] ^= f128_mul(vec4<u32>(c10l, c10h), tw_s1);
        partials[o11] ^= f128_mul(vec4<u32>(c11l, c11h), tw_s1);
        partials[o12] ^= f128_mul(vec4<u32>(c12l, c12h), tw_s1);
        partials[o13] ^= f128_mul(vec4<u32>(c13l, c13h), tw_s1);

        partials[o20] ^= f128_mul(vec4<u32>(c20l, c20h), tw1);
        partials[o21] ^= f128_mul(vec4<u32>(c21l, c21h), tw1);
        partials[o22] ^= f128_mul(vec4<u32>(c22l, c22h), tw1);
        partials[o23] ^= f128_mul(vec4<u32>(c23l, c23h), tw1);
    }
}
