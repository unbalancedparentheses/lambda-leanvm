// Portable WebGPU (WGSL) fused `leanVM` `Layer::pack_products` kernel.
//
// Computes, bit-exactly matching `repos/leanVM/crates/experimental_prover/keccak_gkr`:
//   per_pack[q][c] = sum_{t=0..n_tasks-1} task_weights[t]
//                    * sum_{j=0..1599} claim_weights[j] * bit_c(chi_prod(t, q, j))
//
// Architecture:
// - 256 threads/workgroup; each workgroup strides over blocks `t` in `0..n_tasks`.
// - Fits in <= 28 KB workgroup LDS (16 KB SoA M4RI-8 LUT + 12 KB transposed column-byte stage),
//   100% portable across AMD RDNA, NVIDIA, Apple Metal, and Intel WebGPU backends.
// - Reads `leanVM`'s native `Witness` block layout directly with zero CPU repacking and
//   zero intermediate global VRAM product buffer!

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
// rmfe_tables layout (1536 u32s = 6 KB, L1 constant-cached):
//   [0..256):     emb_lo[byte]
//   [256..512):   emb_hi[byte]
//   [512..1024):  lin_lo[byte] as pairs (lo, hi) = clmul(ones, emb_lo[byte])
//   [1024..1536): lin_hi[byte] as pairs (lo, hi) = clmul(ones, emb_hi[byte])
@group(0) @binding(4) var<storage, read> rmfe_tables: array<u32>;
@group(0) @binding(5) var<storage, read_write> partials: array<vec4<u32>>;

// 16 KB SoA M4RI-8 LUT (4 chunks x 256 entries x 4 bank-friendly u32s)
var<workgroup> lut0: array<u32, 1024>;
var<workgroup> lut1: array<u32, 1024>;
var<workgroup> lut2: array<u32, 1024>;
var<workgroup> lut3: array<u32, 1024>;

// 12 KB transposed column-byte stage: stage[zb * 384 + w * 32 + q]
// Total LDS = 28 KB <= 32 KB (WebGPU / Metal / RDNA / CUDA portable)
var<workgroup> stage: array<u32, 3072>;

// --- Exact 12x12 -> 23-bit and 24x24 -> 47-bit carry-less multiply ---

fn clmul12(x: u32, y: u32) -> u32 {
    let x0 = x & 0x249u;
    let x1 = x & 0x492u;
    let x2 = x & 0x924u;
    let y0 = y & 0x249u;
    let y1 = y & 0x492u;
    let y2 = y & 0x924u;
    let z0 = (x0 * y0) ^ (x1 * y2) ^ (x2 * y1);
    let z1 = (x0 * y1) ^ (x1 * y0) ^ (x2 * y2);
    let z2 = (x0 * y2) ^ (x1 * y1) ^ (x2 * y0);
    return (z0 & 0x249249u) | (z1 & 0x492492u) | (z2 & 0x924924u);
}

fn clmul24(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xfffu;
    let a1 = a >> 12u;
    let b0 = b & 0xfffu;
    let b1 = b >> 12u;
    let p0 = clmul12(a0, b0);
    let p1 = clmul12(a1, b1);
    let pm = clmul12(a0 ^ a1, b0 ^ b1) ^ p0 ^ p1;
    let lo = p0 ^ (pm << 12u) ^ (p1 << 24u);
    let hi = (pm >> 20u) ^ (p1 >> 8u);
    return vec2<u32>(lo, hi);
}

// --- Exact leanVM F128 = K[y]/(y^2 + x*y + 1), K = GF(2)[x]/(x^64 + x^4 + x^3 + x + 1) ---

fn clmul32_low(a: u32, b: u32) -> u32 {
    let x0 = a & 0x11111111u;
    let x1 = a & 0x22222222u;
    let x2 = a & 0x44444444u;
    let x3 = a & 0x88888888u;
    let y0 = b & 0x11111111u;
    let y1 = b & 0x22222222u;
    let y2 = b & 0x44444444u;
    let y3 = b & 0x88888888u;
    let z0 = (x0 * y0) ^ (x1 * y3) ^ (x2 * y2) ^ (x3 * y1);
    let z1 = (x0 * y1) ^ (x1 * y0) ^ (x2 * y3) ^ (x3 * y2);
    let z2 = (x0 * y2) ^ (x1 * y1) ^ (x2 * y0) ^ (x3 * y3);
    let z3 = (x0 * y3) ^ (x1 * y2) ^ (x2 * y1) ^ (x3 * y0);
    return (z0 & 0x11111111u) | (z1 & 0x22222222u) | (z2 & 0x44444444u) | (z3 & 0x88888888u);
}

fn clmul32(a: u32, b: u32) -> vec2<u32> {
    let lo = clmul32_low(a, b);
    let hi = reverseBits(clmul32_low(reverseBits(a), reverseBits(b))) >> 1u;
    return vec2<u32>(lo, hi);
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
    let rh = p.y ^ vh
        ^ ((vh << 1u) | (vl >> 31u))
        ^ ((vh << 3u) | (vl >> 29u))
        ^ ((vh << 4u) | (vl >> 28u));
    return vec2<u32>(rl, rh);
}

fn f128_mul(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    let a0 = a.xy;
    let a1 = a.zw;
    let b0 = b.xy;
    let b1 = b.zw;
    let p0 = clmul64(a0, b0);
    let p1 = clmul64(a1, b1);
    let pm = clmul64(a0 ^ a1, b0 ^ b1) ^ p0 ^ p1;
    let p1_shl1 = vec4<u32>(
        p1.x << 1u,
        (p1.y << 1u) | (p1.x >> 31u),
        (p1.z << 1u) | (p1.y >> 31u),
        (p1.w << 1u) | (p1.z >> 31u),
    );
    let c0 = reduce64(p0 ^ p1);
    let c1 = reduce64(pm ^ p1_shl1);
    return vec4<u32>(c0.x, c0.y, c1.x, c1.y);
}

// --- RMFE helper ---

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
    let eb = rmfe_embed(ub);
    let ec = rmfe_embed(uc);
    return lin ^ clmul24(eb, ec);
}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let q_write = tid & 31u;
    let zb = tid >> 5u; // 0..7
    let q_u32 = q_write >> 1u;
    let q_shift = (q_write & 1u) * 16u;
    let stage_wbase = zb * 384u + q_write;

    // Reader assignment: 6 columns per thread (256 * 6 = 1536)
    let s_base = tid >> 2u; // 0..63
    let byte_idx = tid & 3u;
    let r_shift = byte_idx * 8u;

    var total0 = vec4<u32>(0u);
    var total1 = vec4<u32>(0u);
    var total2 = vec4<u32>(0u);
    var total3 = vec4<u32>(0u);
    var total4 = vec4<u32>(0u);
    var total5 = vec4<u32>(0u);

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
            // Load all 5 lanes of row `y` for this thread's `(q_write, zb)` (8 consecutive z-slices)
            // Packed as two u16s per u32 -> 5 * 4 = 20 u32s in registers (1 global read per witness byte!)
            var row_u: array<u32, 20>;
            for (var x: u32 = 0u; x < 5u; x = x + 1u) {
                let lane = x + 5u * y;
                let j_base = lane * 64u + zb * 8u;
                for (var p: u32 = 0u; p < 4u; p = p + 1u) {
                    let j0 = j_base + p * 2u;
                    let w0 = (blocks[block_base + j0 * 16u + q_u32] >> q_shift) & 0xffffu;
                    let w1 = (blocks[block_base + (j0 + 1u) * 16u + q_u32] >> q_shift) & 0xffffu;
                    row_u[x * 4u + p] = w0 | (w1 << 16u);
                }
            }

            // Process each of the 5 lanes in row `y`
            for (var x: u32 = 0u; x < 5u; x = x + 1u) {
                let x1 = select(x + 1u, x - 4u, x + 1u >= 5u);
                let x2 = select(x + 2u, x - 3u, x + 2u >= 5u);

                var lo0: u32; var lo1: u32; var lo2: u32; var lo3: u32;
                var lo4: u32; var lo5: u32; var lo6: u32; var lo7: u32;
                var hi0: u32; var hi1: u32; var hi2: u32; var hi3: u32;
                var hi4: u32; var hi5: u32; var hi6: u32; var hi7: u32;

                let ua01 = row_u[x * 4u + 0u];  let ub01 = row_u[x1 * 4u + 0u]; let uc01 = row_u[x2 * 4u + 0u];
                let pr0 = chi_prod(ua01 & 0xffffu, ub01 & 0xffffu, uc01 & 0xffffu);
                let pr1 = chi_prod(ua01 >> 16u,    ub01 >> 16u,    uc01 >> 16u);
                lo0 = pr0.x; hi0 = pr0.y; lo1 = pr1.x; hi1 = pr1.y;

                let ua23 = row_u[x * 4u + 1u];  let ub23 = row_u[x1 * 4u + 1u]; let uc23 = row_u[x2 * 4u + 1u];
                let pr2 = chi_prod(ua23 & 0xffffu, ub23 & 0xffffu, uc23 & 0xffffu);
                let pr3 = chi_prod(ua23 >> 16u,    ub23 >> 16u,    uc23 >> 16u);
                lo2 = pr2.x; hi2 = pr2.y; lo3 = pr3.x; hi3 = pr3.y;

                let ua45 = row_u[x * 4u + 2u];  let ub45 = row_u[x1 * 4u + 2u]; let uc45 = row_u[x2 * 4u + 2u];
                let pr4 = chi_prod(ua45 & 0xffffu, ub45 & 0xffffu, uc45 & 0xffffu);
                let pr5 = chi_prod(ua45 >> 16u,    ub45 >> 16u,    uc45 >> 16u);
                lo4 = pr4.x; hi4 = pr4.y; lo5 = pr5.x; hi5 = pr5.y;

                let ua67 = row_u[x * 4u + 3u];  let ub67 = row_u[x1 * 4u + 3u]; let uc67 = row_u[x2 * 4u + 3u];
                let pr6 = chi_prod(ua67 & 0xffffu, ub67 & 0xffffu, uc67 & 0xffffu);
                let pr7 = chi_prod(ua67 >> 16u,    ub67 >> 16u,    uc67 >> 16u);
                lo6 = pr6.x; hi6 = pr6.y; lo7 = pr7.x; hi7 = pr7.y;

                // 8x32 bit transpose on lo0..lo7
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

                // 8x16 bit transpose on hi0..hi7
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

                // Write 12 bank-conflict-free u32s into LDS stage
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

                // Two halves of 4 chunks each (16 KB SoA-LDS LUT per half)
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

                    let sb0 = (half * 4u + 0u) * 384u + s_base;
                    let sb1 = (half * 4u + 1u) * 384u + s_base;
                    let sb2 = (half * 4u + 2u) * 384u + s_base;
                    let sb3 = (half * 4u + 3u) * 384u + s_base;

                    var b: u32;
                    // Col 0 (s = s_base + 0)
                    b = 0u   + ((stage[sb0]        >> r_shift) & 255u); acc0 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 256u + ((stage[sb1]        >> r_shift) & 255u); acc0 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 512u + ((stage[sb2]        >> r_shift) & 255u); acc0 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 768u + ((stage[sb3]        >> r_shift) & 255u); acc0 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

                    // Col 1 (s = s_base + 64)
                    b = 0u   + ((stage[sb0 + 64u]  >> r_shift) & 255u); acc1 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 256u + ((stage[sb1 + 64u]  >> r_shift) & 255u); acc1 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 512u + ((stage[sb2 + 64u]  >> r_shift) & 255u); acc1 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 768u + ((stage[sb3 + 64u]  >> r_shift) & 255u); acc1 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

                    // Col 2 (s = s_base + 128)
                    b = 0u   + ((stage[sb0 + 128u] >> r_shift) & 255u); acc2 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 256u + ((stage[sb1 + 128u] >> r_shift) & 255u); acc2 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 512u + ((stage[sb2 + 128u] >> r_shift) & 255u); acc2 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 768u + ((stage[sb3 + 128u] >> r_shift) & 255u); acc2 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

                    // Col 3 (s = s_base + 192)
                    b = 0u   + ((stage[sb0 + 192u] >> r_shift) & 255u); acc3 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 256u + ((stage[sb1 + 192u] >> r_shift) & 255u); acc3 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 512u + ((stage[sb2 + 192u] >> r_shift) & 255u); acc3 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 768u + ((stage[sb3 + 192u] >> r_shift) & 255u); acc3 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

                    // Col 4 (s = s_base + 256)
                    b = 0u   + ((stage[sb0 + 256u] >> r_shift) & 255u); acc4 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 256u + ((stage[sb1 + 256u] >> r_shift) & 255u); acc4 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 512u + ((stage[sb2 + 256u] >> r_shift) & 255u); acc4 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 768u + ((stage[sb3 + 256u] >> r_shift) & 255u); acc4 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

                    // Col 5 (s = s_base + 320)
                    b = 0u   + ((stage[sb0 + 320u] >> r_shift) & 255u); acc5 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 256u + ((stage[sb1 + 320u] >> r_shift) & 255u); acc5 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 512u + ((stage[sb2 + 320u] >> r_shift) & 255u); acc5 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
                    b = 768u + ((stage[sb3 + 320u] >> r_shift) & 255u); acc5 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

                    workgroupBarrier();
                }
            }
        }

        // Multiply block sums by task_weights[task] in exact leanVM F128 and accumulate
        let tw = task_weights[task];
        total0 ^= f128_mul(acc0, tw);
        total1 ^= f128_mul(acc1, tw);
        total2 ^= f128_mul(acc2, tw);
        total3 ^= f128_mul(acc3, tw);
        total4 ^= f128_mul(acc4, tw);
        total5 ^= f128_mul(acc5, tw);
    }

    // Write 6 unpermuted (q, c) outputs for this workgroup into `partials[wid.x * 1536 + q * 48 + c]`
    let out_base = wid.x * 1536u;
    var outs = array<vec4<u32>, 6>(total0, total1, total2, total3, total4, total5);
    for (var k: u32 = 0u; k < 6u; k = k + 1u) {
        let s = s_base + k * 64u;
        let w = s >> 5u;
        let q = s & 31u;
        var c: u32;
        if (w < 8u) {
            c = byte_idx * 8u + w;
        } else {
            let hw = w - 8u;
            c = 32u + 2u * hw + (byte_idx & 1u) * 8u + (byte_idx >> 1u);
        }
        partials[out_base + q * 48u + c] = outs[k];
    }
}
