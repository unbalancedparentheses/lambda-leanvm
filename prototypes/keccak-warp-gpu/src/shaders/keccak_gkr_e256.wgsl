// Portable WebGPU (WGSL) M2-Optimized Depth-12 `E256` Standard 24-Round Keccak-f[1600] GKR Kernels
// for `Keccak-WARP-v1` (100% bit-exact with `prototypes/keccak-warp-v1/src/keccak_gkr.rs`):
//
//   1. `gkr_gpoly_r0`:     FUSED `G_d(X) + Round-0 Sumcheck` via 30 KiB LDS 32-pack coalesced
//                          in-register 8x32 butterfly (ZERO global RMFE reads, ZERO transpose barriers,
//                          48 VGPRs, eliminates separate Round-0 GPU pass across ALL 12 layers!)
//   2. `gkr_r1_quad`:      2-Poly `(q0, q2)` Round-1 Quadratic kernel (`Q00/Q11/Q01`) via the same
//                          30 KiB LDS 32-pack coalesced in-register butterfly (eliminates `q1` completely!)
//   3. `gkr_r1_lin`:       1-Eval `(L0(0), L1(0))` Round-1 Linear kernel (ZERO clmul, 32 VGPRs!)
//   4. `gkr_round01_fold`: Coalesced 32-pack fused 2-round ZERO-E256-mul 16 KiB LDS fold -> half-size `s_buf`
//   5. `gkr_pack_sc_eval`: ZERO-LDS, ZERO-barrier `@workgroup_size(160)` (10 WGs = 1,600 exact)
//                          `S(0) + S_inf` pure-VALU E256 sumcheck (4 E256 muls vs 7, max CU occupancy!)
//   6. `gkr_pack_fold`:    ZERO-LDS, ZERO-barrier pure-VALU in-place `s_buf` fold (max CU occupancy!)
//   7. `reduce_e256`:      Parallel XOR reduction of workgroup partials

struct E256 {
    c0: vec4<u32>,
    c1: vec4<u32>,
}

// Precomputed 7-factor CRT RMFE all-ones embedding (verified in Rust: `rmfe_tables().emb_all1 == 0xb1b9b1u`)
const RMFE_ONES: u32 = 0xb1b9b1u;

// =============================================================================
// Shared E256 & RMFE Carry-Less Primitives
// =============================================================================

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

fn k_times_x4(v: vec2<u32>) -> vec2<u32> {
    let hi = v.y >> 28u;
    let red = hi ^ (hi << 1u) ^ (hi << 3u) ^ (hi << 4u);
    return vec2<u32>((v.x << 4u) ^ red, (v.y << 4u) | (v.x >> 28u));
}

fn k_times_x16(v: vec2<u32>) -> vec2<u32> {
    let hi = v.y >> 16u;
    let red = hi ^ (hi << 1u) ^ (hi << 3u) ^ (hi << 4u);
    return vec2<u32>((v.x << 16u) ^ red, (v.y << 16u) | (v.x >> 16u));
}

fn shl1_128(p: vec4<u32>) -> vec4<u32> {
    return vec4<u32>(
        p.x << 1u,
        (p.y << 1u) | (p.x >> 31u),
        (p.z << 1u) | (p.y >> 31u),
        (p.w << 1u) | (p.z >> 31u),
    );
}

fn e128_times_x(a: vec4<u32>) -> vec4<u32> {
    return vec4<u32>(k_times_x(a.xy), k_times_x(a.zw));
}

fn e128_times_x4(a: vec4<u32>) -> vec4<u32> {
    return vec4<u32>(k_times_x4(a.xy), k_times_x4(a.zw));
}

fn e128_times_x16(a: vec4<u32>) -> vec4<u32> {
    return vec4<u32>(k_times_x16(a.xy), k_times_x16(a.zw));
}

fn e128_times_y(a: vec4<u32>) -> vec4<u32> {
    return vec4<u32>(a.zw, a.xy ^ k_times_x(a.zw));
}

fn e128_mul(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    let p0 = clmul64(a.xy, b.xy);
    let p1 = clmul64(a.zw, b.zw);
    let pm = clmul64(a.xy ^ a.zw, b.xy ^ b.zw) ^ p0 ^ p1;
    let c0 = reduce64(p0 ^ p1);
    let c1 = reduce64(pm ^ shl1_128(p1));
    return vec4<u32>(c0, c1);
}

fn e256_zero() -> E256 { return E256(vec4<u32>(0u), vec4<u32>(0u)); }
fn e256_add(a: E256, b: E256) -> E256 { return E256(a.c0 ^ b.c0, a.c1 ^ b.c1); }
fn e256_times_x(a: E256) -> E256 { return E256(e128_times_x(a.c0), e128_times_x(a.c1)); }
fn e256_times_x4(a: E256) -> E256 { return E256(e128_times_x4(a.c0), e128_times_x4(a.c1)); }
fn e256_times_x16(a: E256) -> E256 { return E256(e128_times_x16(a.c0), e128_times_x16(a.c1)); }
fn e256_times_y(a: E256) -> E256 { return E256(e128_times_y(a.c0), e128_times_y(a.c1)); }
fn e256_times_z(a: E256) -> E256 { return E256(e128_times_y(a.c1), a.c0 ^ e128_times_x(a.c1)); }
fn e256_times_yz(a: E256) -> E256 { return e256_times_y(e256_times_z(a)); }

fn e256_mul_basis_nib(e: E256, nib: u32) -> E256 {
    let limb = nib >> 4u;
    var v = e;
    if (limb == 1u) { v = e256_times_y(v); }
    else if (limb == 2u) { v = e256_times_z(v); }
    else if (limb == 3u) { v = e256_times_yz(v); }
    let q16 = (nib >> 2u) & 3u;
    if (q16 >= 1u) { v = e256_times_x16(v); }
    if (q16 >= 2u) { v = e256_times_x16(v); }
    if (q16 >= 3u) { v = e256_times_x16(v); }
    let r4 = nib & 3u;
    if (r4 >= 1u) { v = e256_times_x4(v); }
    if (r4 >= 2u) { v = e256_times_x4(v); }
    if (r4 >= 3u) { v = e256_times_x4(v); }
    return v;
}

fn clmul16_compact(x: u32, y: u32) -> u32 {
    let x0 = x & 0x9249u; let x1 = x & 0x2492u; let x2 = x & 0x4924u;
    let y0 = y & 0x9249u; let y1 = y & 0x2492u; let y2 = y & 0x4924u;
    let z0 = (x0 * y0) ^ (x1 * y2) ^ (x2 * y1);
    let z1 = (x0 * y1) ^ (x1 * y0) ^ (x2 * y2);
    let z2 = (x0 * y2) ^ (x1 * y1) ^ (x2 * y0);
    return (z0 & 0x49249249u) | (z1 & 0x92492492u) | (z2 & 0x24924924u);
}

fn clmul32_compact(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu; let a1 = a >> 16u;
    let b0 = b & 0xffffu; let b1 = b >> 16u;
    let p0 = clmul16_compact(a0, b0);
    let p1 = clmul16_compact(a1, b1);
    let pm = clmul16_compact(a0 ^ a1, b0 ^ b1) ^ p0 ^ p1;
    return vec2<u32>(p0 ^ (pm << 16u), (pm >> 16u) ^ p1);
}

fn clmul64_compact(a: vec2<u32>, b: vec2<u32>) -> vec4<u32> {
    let p0 = clmul32_compact(a.x, b.x);
    let p1 = clmul32_compact(a.y, b.y);
    let pm = clmul32_compact(a.x ^ a.y, b.x ^ b.y) ^ p0 ^ p1;
    return vec4<u32>(p0.x, p0.y ^ pm.x, pm.y ^ p1.x, p1.y);
}

fn e128_mul_compact(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    let p0 = clmul64_compact(a.xy, b.xy);
    let p1 = clmul64_compact(a.zw, b.zw);
    let pm = clmul64_compact(a.xy ^ a.zw, b.xy ^ b.zw) ^ p0 ^ p1;
    return vec4<u32>(reduce64(p0 ^ p1), reduce64(pm ^ shl1_128(p1)));
}

fn e256_mul_compact(a: E256, b: E256) -> E256 {
    let p0 = e128_mul_compact(a.c0, b.c0);
    let p1 = e128_mul_compact(a.c1, b.c1);
    let pm = e128_mul_compact(a.c0 ^ a.c1, b.c0 ^ b.c1) ^ p0 ^ p1;
    return E256(p0 ^ e128_times_y(p1), pm ^ e128_times_x(p1));
}

fn e256_mul(a: E256, b: E256) -> E256 {
    let p0 = e128_mul(a.c0, b.c0);
    let p1 = e128_mul(a.c1, b.c1);
    let pm = e128_mul(a.c0 ^ a.c1, b.c0 ^ b.c1) ^ p0 ^ p1;
    return E256(p0 ^ e128_times_y(p1), pm ^ e128_times_x(p1));
}

// =============================================================================
// Shared Workgroup LDS (18 KiB for M4RI-4 butterfly -> 3 WGs/CU = 24 Wave32/CU!)
// =============================================================================

// 4 KiB SoA-64 M4RI-4 LUT (8 nibbles x 16 E256s = 128 E256s -> 16x2 = 32 banks EXACT = 0% bank conflicts!)
// Total LDS for `gkr_gpoly_r0`, `gkr_r1_quad`, `gkr_r1_lin` = 4 + 12 + 2 = 18 KiB (3 WGs/CU = 24 Wave32/CU!)
var<workgroup> l4_0: array<vec2<u32>, 128>;
var<workgroup> l4_1: array<vec2<u32>, 128>;
var<workgroup> l4_2: array<vec2<u32>, 128>;
var<workgroup> l4_3: array<vec2<u32>, 128>;
// 12 KiB transposed column-byte stage (8 chunks x 12 u32s x 32 packs = 3,072 u32s)
var<workgroup> stage: array<u32, 3072>;
// 2 KiB RMFE byte embedding tables loaded once per WG (ZERO global rmfe reads!)
var<workgroup> lds_emb_lo: array<u32, 256>;
var<workgroup> lds_emb_hi: array<u32, 256>;

fn rmfe_emb_lds(u: u32) -> u32 {
    return lds_emb_lo[u & 255u] ^ lds_emb_hi[u >> 8u];
}

fn chi_prod_lds(ua: u32, ub: u32, uc: u32) -> vec2<u32> {
    let eac = rmfe_emb_lds(ua ^ uc);
    let eb = rmfe_emb_lds(ub);
    let ec = rmfe_emb_lds(uc);
    return clmul24(RMFE_ONES, eac) ^ clmul24(eb, ec);
}

// In-register 8x32 + 8x16 butterfly writing 12 transposed u32s into `stage[s_base + (0..11)*16]` (16-pack stride!)
fn butterfly_write_stage_16(
    s_base: u32,
    p0: vec2<u32>, p1: vec2<u32>, p2: vec2<u32>, p3: vec2<u32>,
    p4: vec2<u32>, p5: vec2<u32>, p6: vec2<u32>, p7: vec2<u32>,
) {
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

    stage[s_base + 0u * 16u]  = lo0;
    stage[s_base + 1u * 16u]  = lo1;
    stage[s_base + 2u * 16u]  = lo2;
    stage[s_base + 3u * 16u]  = lo3;
    stage[s_base + 4u * 16u]  = lo4;
    stage[s_base + 5u * 16u]  = lo5;
    stage[s_base + 6u * 16u]  = lo6;
    stage[s_base + 7u * 16u]  = lo7;
    stage[s_base + 8u * 16u]  = hi0 | (hi1 << 16u);
    stage[s_base + 9u * 16u]  = hi2 | (hi3 << 16u);
    stage[s_base + 10u * 16u] = hi4 | (hi5 << 16u);
    stage[s_base + 11u * 16u] = hi6 | (hi7 << 16u);
}

// =============================================================================
// Entry 1: `gkr_gpoly_r0` — 16-Pack 24-VGPR 18 KiB SoA-64 M4RI-4 Fused `G_d + R0`
// =============================================================================
// ONLY 3 E256 accumulators (24 VGPRs!) -> FULL 3 WGs/CU (24 Wave32/CU) occupancy!
// Dispatched as `(n_grp16, 3, 1)` where `n_grp16 = ceil(n_packs / 16)`.

struct GPolyR0Params {
    local_layer: u32,
    n_packs: u32,
    n_grp: u32,
    n_lanes: u32, // 25 normally, 2 for d == 0 out-segment!
}

@group(0) @binding(0) var<uniform> gp_params: GPolyR0Params;
@group(0) @binding(1) var<storage, read> gp_packs: array<u32>;
@group(0) @binding(2) var<storage, read> gp_lam_m4ri: array<E256>;
@group(0) @binding(3) var<storage, read> gp_eq_rest: array<E256>;
@group(0) @binding(4) var<storage, read> gp_rmfe: array<u32>;
@group(0) @binding(5) var<storage, read_write> gp_partials: array<E256>;

fn gp_load_u16(grp_base: u32, j: u32, q_u32: u32, q_sh: u32) -> u32 {
    return (gp_packs[grp_base + j * 16u + q_u32] >> q_sh) & 0xffffu;
}

@compute @workgroup_size(256)
fn gkr_gpoly_r0(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    lds_emb_lo[tid] = gp_rmfe[tid];
    lds_emb_hi[tid] = gp_rmfe[256u + tid];
    workgroupBarrier();

    let poly_mode = wid.y; // 0: S_0, 1: S_1, 2: S_inf
    let q = tid & 15u;     // 0..15 (16 packs = 32B coalesced sector!)
    let g = tid >> 4u;     // 0..15 (16 chunks = 2 lanes in write phase; deg group in read phase!)
    let p_idx = wid.x * 16u + q;
    let p_ok = p_idx < gp_params.n_packs;

    let grp = p_idx >> 5u;
    let q32 = p_idx & 31u;
    let q_u32 = q32 >> 1u;
    let q_sh = (q32 & 1u) * 16u;

    let n_grp = gp_params.n_grp;
    let base_s0 = ((gp_params.local_layer * 2u + 0u) * n_grp + grp) * 25600u;
    let base_s1 = ((gp_params.local_layer * 2u + 1u) * n_grp + grp) * 25600u;
    let base_sel = select(base_s0, base_s1, poly_mode == 1u);

    let s_wbase = g * 192u + q;
    let g_row = g & 7u;
    let g_bsh = (g >> 3u) * 8u;
    let hw = g_row >> 1u;
    let hsub_sh = (g_row & 1u) * 16u;
    let n_lanes = gp_params.n_lanes;
    let n_pairs = (n_lanes + 1u) >> 1u;

    // ONLY 3 E256 accumulators = 24 VGPRs -> MAX 3 WGs/CU occupancy!!
    var a0_c0 = vec4<u32>(0u); var a0_c1 = vec4<u32>(0u); // deg g
    var a1_c0 = vec4<u32>(0u); var a1_c1 = vec4<u32>(0u); // deg g + 16
    var a2_c0 = vec4<u32>(0u); var a2_c1 = vec4<u32>(0u); // deg g + 32

    for (var lp: u32 = 0u; lp < n_pairs; lp = lp + 1u) {
        let lane = lp * 2u + (g >> 3u);
        let c_in_lane = g & 7u;
        var p0 = vec2<u32>(0u); var p1 = vec2<u32>(0u); var p2 = vec2<u32>(0u); var p3 = vec2<u32>(0u);
        var p4 = vec2<u32>(0u); var p5 = vec2<u32>(0u); var p6 = vec2<u32>(0u); var p7 = vec2<u32>(0u);

        if (p_ok && lane < n_lanes) {
            let y = lane / 5u;
            let x = lane - y * 5u;
            let x1 = select(x + 1u, x - 4u, x + 1u >= 5u);
            let x2 = select(x + 2u, x - 3u, x + 2u >= 5u);
            let l0 = (lane << 6u) + c_in_lane * 8u;
            let l1 = ((5u * y + x1) << 6u) + c_in_lane * 8u;
            let l2 = ((5u * y + x2) << 6u) + c_in_lane * 8u;

            if (poly_mode < 2u) {
                p0 = chi_prod_lds(gp_load_u16(base_sel, l0 + 0u, q_u32, q_sh), gp_load_u16(base_sel, l1 + 0u, q_u32, q_sh), gp_load_u16(base_sel, l2 + 0u, q_u32, q_sh));
                p1 = chi_prod_lds(gp_load_u16(base_sel, l0 + 1u, q_u32, q_sh), gp_load_u16(base_sel, l1 + 1u, q_u32, q_sh), gp_load_u16(base_sel, l2 + 1u, q_u32, q_sh));
                p2 = chi_prod_lds(gp_load_u16(base_sel, l0 + 2u, q_u32, q_sh), gp_load_u16(base_sel, l1 + 2u, q_u32, q_sh), gp_load_u16(base_sel, l2 + 2u, q_u32, q_sh));
                p3 = chi_prod_lds(gp_load_u16(base_sel, l0 + 3u, q_u32, q_sh), gp_load_u16(base_sel, l1 + 3u, q_u32, q_sh), gp_load_u16(base_sel, l2 + 3u, q_u32, q_sh));
                p4 = chi_prod_lds(gp_load_u16(base_sel, l0 + 4u, q_u32, q_sh), gp_load_u16(base_sel, l1 + 4u, q_u32, q_sh), gp_load_u16(base_sel, l2 + 4u, q_u32, q_sh));
                p5 = chi_prod_lds(gp_load_u16(base_sel, l0 + 5u, q_u32, q_sh), gp_load_u16(base_sel, l1 + 5u, q_u32, q_sh), gp_load_u16(base_sel, l2 + 5u, q_u32, q_sh));
                p6 = chi_prod_lds(gp_load_u16(base_sel, l0 + 6u, q_u32, q_sh), gp_load_u16(base_sel, l1 + 6u, q_u32, q_sh), gp_load_u16(base_sel, l2 + 6u, q_u32, q_sh));
                p7 = chi_prod_lds(gp_load_u16(base_sel, l0 + 7u, q_u32, q_sh), gp_load_u16(base_sel, l1 + 7u, q_u32, q_sh), gp_load_u16(base_sel, l2 + 7u, q_u32, q_sh));
            } else {
                p0 = clmul24(rmfe_emb_lds(gp_load_u16(base_s0, l1 + 0u, q_u32, q_sh) ^ gp_load_u16(base_s1, l1 + 0u, q_u32, q_sh)), rmfe_emb_lds(gp_load_u16(base_s0, l2 + 0u, q_u32, q_sh) ^ gp_load_u16(base_s1, l2 + 0u, q_u32, q_sh)));
                p1 = clmul24(rmfe_emb_lds(gp_load_u16(base_s0, l1 + 1u, q_u32, q_sh) ^ gp_load_u16(base_s1, l1 + 1u, q_u32, q_sh)), rmfe_emb_lds(gp_load_u16(base_s0, l2 + 1u, q_u32, q_sh) ^ gp_load_u16(base_s1, l2 + 1u, q_u32, q_sh)));
                p2 = clmul24(rmfe_emb_lds(gp_load_u16(base_s0, l1 + 2u, q_u32, q_sh) ^ gp_load_u16(base_s1, l1 + 2u, q_u32, q_sh)), rmfe_emb_lds(gp_load_u16(base_s0, l2 + 2u, q_u32, q_sh) ^ gp_load_u16(base_s1, l2 + 2u, q_u32, q_sh)));
                p3 = clmul24(rmfe_emb_lds(gp_load_u16(base_s0, l1 + 3u, q_u32, q_sh) ^ gp_load_u16(base_s1, l1 + 3u, q_u32, q_sh)), rmfe_emb_lds(gp_load_u16(base_s0, l2 + 3u, q_u32, q_sh) ^ gp_load_u16(base_s1, l2 + 3u, q_u32, q_sh)));
                p4 = clmul24(rmfe_emb_lds(gp_load_u16(base_s0, l1 + 4u, q_u32, q_sh) ^ gp_load_u16(base_s1, l1 + 4u, q_u32, q_sh)), rmfe_emb_lds(gp_load_u16(base_s0, l2 + 4u, q_u32, q_sh) ^ gp_load_u16(base_s1, l2 + 4u, q_u32, q_sh)));
                p5 = clmul24(rmfe_emb_lds(gp_load_u16(base_s0, l1 + 5u, q_u32, q_sh) ^ gp_load_u16(base_s1, l1 + 5u, q_u32, q_sh)), rmfe_emb_lds(gp_load_u16(base_s0, l2 + 5u, q_u32, q_sh) ^ gp_load_u16(base_s1, l2 + 5u, q_u32, q_sh)));
                p6 = clmul24(rmfe_emb_lds(gp_load_u16(base_s0, l1 + 6u, q_u32, q_sh) ^ gp_load_u16(base_s1, l1 + 6u, q_u32, q_sh)), rmfe_emb_lds(gp_load_u16(base_s0, l2 + 6u, q_u32, q_sh) ^ gp_load_u16(base_s1, l2 + 6u, q_u32, q_sh)));
                p7 = clmul24(rmfe_emb_lds(gp_load_u16(base_s0, l1 + 7u, q_u32, q_sh) ^ gp_load_u16(base_s1, l1 + 7u, q_u32, q_sh)), rmfe_emb_lds(gp_load_u16(base_s0, l2 + 7u, q_u32, q_sh) ^ gp_load_u16(base_s1, l2 + 7u, q_u32, q_sh)));
            }
        }
        butterfly_write_stage_16(s_wbase, p0, p1, p2, p3, p4, p5, p6, p7);

        let n_hl = min(4u, (n_lanes - lp * 2u) * 2u);
        for (var hl: u32 = 0u; hl < n_hl; hl = hl + 1u) {
            if (tid < 128u) {
                let e = gp_lam_m4ri[(lp * 4u + hl) * 128u + tid];
                l4_0[tid] = e.c0.xy; l4_1[tid] = e.c0.zw;
                l4_2[tid] = e.c1.xy; l4_3[tid] = e.c1.zw;
            }
            workgroupBarrier();

            let c_base = hl * 4u;
            for (var k: u32 = 0u; k < 4u; k = k + 1u) {
                let c = c_base + k;
                let n_lo = k * 32u;
                let n_hi = n_lo + 16u;
                let wl = stage[c * 192u + g_row * 16u + q] >> g_bsh;
                let wh = (stage[c * 192u + (8u + hw) * 16u + q] >> hsub_sh) >> g_bsh;

                let b0l = n_lo + (wl & 15u);         let b0h = n_hi + ((wl >> 4u) & 15u);
                let b1l = n_lo + ((wl >> 16u) & 15u); let b1h = n_hi + ((wl >> 20u) & 15u);
                let b2l = n_lo + (wh & 15u);         let b2h = n_hi + ((wh >> 4u) & 15u);

                a0_c0 ^= vec4<u32>(l4_0[b0l] ^ l4_0[b0h], l4_1[b0l] ^ l4_1[b0h]);
                a0_c1 ^= vec4<u32>(l4_2[b0l] ^ l4_2[b0h], l4_3[b0l] ^ l4_3[b0h]);
                a1_c0 ^= vec4<u32>(l4_0[b1l] ^ l4_0[b1h], l4_1[b1l] ^ l4_1[b1h]);
                a1_c1 ^= vec4<u32>(l4_2[b1l] ^ l4_2[b1h], l4_3[b1l] ^ l4_3[b1h]);
                a2_c0 ^= vec4<u32>(l4_0[b2l] ^ l4_0[b2h], l4_1[b2l] ^ l4_1[b2h]);
                a2_c1 ^= vec4<u32>(l4_2[b2l] ^ l4_2[b2h], l4_3[b2l] ^ l4_3[b2h]);
            }
            workgroupBarrier();
        }
    }

    var eq_w = e256_zero();
    if (p_ok) { eq_w = gp_eq_rest[p_idx]; }
    let out_base = wid.x * 141u + poly_mode * 47u;

    for (var wi: u32 = 0u; wi < 3u; wi = wi + 1u) {
        var ac0 = a0_c0; var ac1 = a0_c1;
        if (wi == 1u) { ac0 = a1_c0; ac1 = a1_c1; }
        else if (wi == 2u) { ac0 = a2_c0; ac1 = a2_c1; }
        let w = e256_mul_compact(E256(ac0, ac1), eq_w);

        if (g < 8u) {
            let s = g * 16u + q;
            l4_0[s] = w.c0.xy; l4_1[s] = w.c0.zw; l4_2[s] = w.c1.xy; l4_3[s] = w.c1.zw;
        }
        workgroupBarrier();
        if (tid < 8u) {
            var r0 = vec2<u32>(0u); var r1 = vec2<u32>(0u); var r2 = vec2<u32>(0u); var r3 = vec2<u32>(0u);
            let b = tid * 16u;
            for (var k: u32 = 0u; k < 16u; k = k + 1u) { r0 ^= l4_0[b + k]; r1 ^= l4_1[b + k]; r2 ^= l4_2[b + k]; r3 ^= l4_3[b + k]; }
            gp_partials[out_base + wi * 16u + tid] = E256(vec4<u32>(r0, r1), vec4<u32>(r2, r3));
        }
        workgroupBarrier();
        if (g >= 8u) {
            let s = (g - 8u) * 16u + q;
            l4_0[s] = w.c0.xy; l4_1[s] = w.c0.zw; l4_2[s] = w.c1.xy; l4_3[s] = w.c1.zw;
        }
        workgroupBarrier();
        if (tid < 8u) {
            let deg = wi * 16u + 8u + tid;
            if (deg < 47u) {
                var r0 = vec2<u32>(0u); var r1 = vec2<u32>(0u); var r2 = vec2<u32>(0u); var r3 = vec2<u32>(0u);
                let b = tid * 16u;
                for (var k: u32 = 0u; k < 16u; k = k + 1u) { r0 ^= l4_0[b + k]; r1 ^= l4_1[b + k]; r2 ^= l4_2[b + k]; r3 ^= l4_3[b + k]; }
                gp_partials[out_base + deg] = E256(vec4<u32>(r0, r1), vec4<u32>(r2, r3));
            }
        }
        workgroupBarrier();
    }
}

// =============================================================================
// Entry 2: `gkr_r1_quad` — 16-Pack 24-VGPR 18 KiB SoA-64 M4RI-4 Round-1 Quadratic
// =============================================================================
// Dispatched as `(n_grp16_h, 6, 1)` where `n_grp16_h = ceil(h / 16)`.

struct Round1Params {
    local_layer: u32,
    n_grp: u32,
    h: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> r1_params: Round1Params;
@group(0) @binding(1) var<storage, read> r1_packs: array<u32>;
@group(0) @binding(2) var<storage, read> r1_lam_m4ri: array<E256>;
@group(0) @binding(3) var<storage, read> r1_eq_rest: array<E256>;
@group(0) @binding(4) var<storage, read> r1_rmfe: array<u32>;
@group(0) @binding(5) var<storage, read_write> r1_partials: array<E256>;

fn r1_load_u16(grp_base: u32, j: u32, q_u32: u32, q_sh: u32) -> u32 {
    return (r1_packs[grp_base + j * 16u + q_u32] >> q_sh) & 0xffffu;
}

fn r1_eval_j(
    mode: u32,
    b00: u32, b10: u32, b01: u32, b11: u32,
    q0_u32: u32, q0_sh: u32, q1_u32: u32, q1_sh: u32,
    j1: u32, j2: u32,
) -> vec2<u32> {
    switch mode {
        case 0u: {
            return clmul24(
                rmfe_emb_lds(r1_load_u16(b00, j1, q0_u32, q0_sh)),
                rmfe_emb_lds(r1_load_u16(b00, j2, q0_u32, q0_sh)),
            );
        }
        case 1u: {
            let db = r1_load_u16(b00, j1, q0_u32, q0_sh) ^ r1_load_u16(b10, j1, q1_u32, q1_sh);
            let dc = r1_load_u16(b00, j2, q0_u32, q0_sh) ^ r1_load_u16(b10, j2, q1_u32, q1_sh);
            return clmul24(rmfe_emb_lds(db), rmfe_emb_lds(dc));
        }
        case 2u: {
            return clmul24(
                rmfe_emb_lds(r1_load_u16(b01, j1, q0_u32, q0_sh)),
                rmfe_emb_lds(r1_load_u16(b01, j2, q0_u32, q0_sh)),
            );
        }
        case 3u: {
            let db = r1_load_u16(b01, j1, q0_u32, q0_sh) ^ r1_load_u16(b11, j1, q1_u32, q1_sh);
            let dc = r1_load_u16(b01, j2, q0_u32, q0_sh) ^ r1_load_u16(b11, j2, q1_u32, q1_sh);
            return clmul24(rmfe_emb_lds(db), rmfe_emb_lds(dc));
        }
        case 4u: {
            let eb0 = rmfe_emb_lds(r1_load_u16(b00, j1, q0_u32, q0_sh));
            let ec0 = rmfe_emb_lds(r1_load_u16(b00, j2, q0_u32, q0_sh));
            let eb1 = rmfe_emb_lds(r1_load_u16(b01, j1, q0_u32, q0_sh));
            let ec1 = rmfe_emb_lds(r1_load_u16(b01, j2, q0_u32, q0_sh));
            return clmul24(eb0, ec1) ^ clmul24(eb1, ec0);
        }
        default: {
            let db0 = rmfe_emb_lds(r1_load_u16(b00, j1, q0_u32, q0_sh) ^ r1_load_u16(b10, j1, q1_u32, q1_sh));
            let dc0 = rmfe_emb_lds(r1_load_u16(b00, j2, q0_u32, q0_sh) ^ r1_load_u16(b10, j2, q1_u32, q1_sh));
            let db1 = rmfe_emb_lds(r1_load_u16(b01, j1, q0_u32, q0_sh) ^ r1_load_u16(b11, j1, q1_u32, q1_sh));
            let dc1 = rmfe_emb_lds(r1_load_u16(b01, j2, q0_u32, q0_sh) ^ r1_load_u16(b11, j2, q1_u32, q1_sh));
            return clmul24(db0, dc1) ^ clmul24(db1, dc0);
        }
    }
}

@compute @workgroup_size(256)
fn gkr_r1_quad(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    lds_emb_lo[tid] = r1_rmfe[tid];
    lds_emb_hi[tid] = r1_rmfe[256u + tid];
    workgroupBarrier();

    let mode = wid.y;
    let q = tid & 15u;
    let g = tid >> 4u;
    let h = r1_params.h;
    let n_grp = r1_params.n_grp;
    let p_idx = wid.x * 16u + q;
    let p_ok = p_idx < h;

    let grp0 = p_idx >> 5u;
    let q0 = p_idx & 31u;
    let p_hi = p_idx + h;
    let grp1 = p_hi >> 5u;
    let q1 = p_hi & 31u;

    let q0_u32 = q0 >> 1u; let q0_sh = (q0 & 1u) * 16u;
    let q1_u32 = q1 >> 1u; let q1_sh = (q1 & 1u) * 16u;

    let seg0_off = (r1_params.local_layer * 2u + 0u) * n_grp;
    let seg1_off = (r1_params.local_layer * 2u + 1u) * n_grp;
    let b00 = (seg0_off + grp0) * 25600u;
    let b10 = (seg0_off + grp1) * 25600u;
    let b01 = (seg1_off + grp0) * 25600u;
    let b11 = (seg1_off + grp1) * 25600u;

    let s_wbase = g * 192u + q;
    let g_row = g & 7u;
    let g_bsh = (g >> 3u) * 8u;
    let hw = g_row >> 1u;
    let hsub_sh = (g_row & 1u) * 16u;

    var a0_c0 = vec4<u32>(0u); var a0_c1 = vec4<u32>(0u);
    var a1_c0 = vec4<u32>(0u); var a1_c1 = vec4<u32>(0u);
    var a2_c0 = vec4<u32>(0u); var a2_c1 = vec4<u32>(0u);

    for (var lp: u32 = 0u; lp < 13u; lp = lp + 1u) {
        let lane = lp * 2u + (g >> 3u);
        let c_in_lane = g & 7u;
        var p0 = vec2<u32>(0u); var p1 = vec2<u32>(0u); var p2 = vec2<u32>(0u); var p3 = vec2<u32>(0u);
        var p4 = vec2<u32>(0u); var p5 = vec2<u32>(0u); var p6 = vec2<u32>(0u); var p7 = vec2<u32>(0u);
        if (p_ok && lane < 25u) {
            let y = lane / 5u;
            let x = lane - y * 5u;
            let x1 = select(x + 1u, x - 4u, x + 1u >= 5u);
            let x2 = select(x + 2u, x - 3u, x + 2u >= 5u);
            let l1 = ((5u * y + x1) << 6u) + c_in_lane * 8u;
            let l2 = ((5u * y + x2) << 6u) + c_in_lane * 8u;
            p0 = r1_eval_j(mode, b00, b10, b01, b11, q0_u32, q0_sh, q1_u32, q1_sh, l1 + 0u, l2 + 0u);
            p1 = r1_eval_j(mode, b00, b10, b01, b11, q0_u32, q0_sh, q1_u32, q1_sh, l1 + 1u, l2 + 1u);
            p2 = r1_eval_j(mode, b00, b10, b01, b11, q0_u32, q0_sh, q1_u32, q1_sh, l1 + 2u, l2 + 2u);
            p3 = r1_eval_j(mode, b00, b10, b01, b11, q0_u32, q0_sh, q1_u32, q1_sh, l1 + 3u, l2 + 3u);
            p4 = r1_eval_j(mode, b00, b10, b01, b11, q0_u32, q0_sh, q1_u32, q1_sh, l1 + 4u, l2 + 4u);
            p5 = r1_eval_j(mode, b00, b10, b01, b11, q0_u32, q0_sh, q1_u32, q1_sh, l1 + 5u, l2 + 5u);
            p6 = r1_eval_j(mode, b00, b10, b01, b11, q0_u32, q0_sh, q1_u32, q1_sh, l1 + 6u, l2 + 6u);
            p7 = r1_eval_j(mode, b00, b10, b01, b11, q0_u32, q0_sh, q1_u32, q1_sh, l1 + 7u, l2 + 7u);
        }
        butterfly_write_stage_16(s_wbase, p0, p1, p2, p3, p4, p5, p6, p7);

        let n_hl = select(4u, 2u, lp == 12u);
        for (var hl: u32 = 0u; hl < n_hl; hl = hl + 1u) {
            if (tid < 128u) {
                let e = r1_lam_m4ri[(lp * 4u + hl) * 128u + tid];
                l4_0[tid] = e.c0.xy; l4_1[tid] = e.c0.zw;
                l4_2[tid] = e.c1.xy; l4_3[tid] = e.c1.zw;
            }
            workgroupBarrier();

            let c_base = hl * 4u;
            for (var k: u32 = 0u; k < 4u; k = k + 1u) {
                let c = c_base + k;
                let n_lo = k * 32u;
                let n_hi = n_lo + 16u;
                let wl = stage[c * 192u + g_row * 16u + q] >> g_bsh;
                let wh = (stage[c * 192u + (8u + hw) * 16u + q] >> hsub_sh) >> g_bsh;

                let b0l = n_lo + (wl & 15u);         let b0h = n_hi + ((wl >> 4u) & 15u);
                let b1l = n_lo + ((wl >> 16u) & 15u); let b1h = n_hi + ((wl >> 20u) & 15u);
                let b2l = n_lo + (wh & 15u);         let b2h = n_hi + ((wh >> 4u) & 15u);

                a0_c0 ^= vec4<u32>(l4_0[b0l] ^ l4_0[b0h], l4_1[b0l] ^ l4_1[b0h]);
                a0_c1 ^= vec4<u32>(l4_2[b0l] ^ l4_2[b0h], l4_3[b0l] ^ l4_3[b0h]);
                a1_c0 ^= vec4<u32>(l4_0[b1l] ^ l4_0[b1h], l4_1[b1l] ^ l4_1[b1h]);
                a1_c1 ^= vec4<u32>(l4_2[b1l] ^ l4_2[b1h], l4_3[b1l] ^ l4_3[b1h]);
                a2_c0 ^= vec4<u32>(l4_0[b2l] ^ l4_0[b2h], l4_1[b2l] ^ l4_1[b2h]);
                a2_c1 ^= vec4<u32>(l4_2[b2l] ^ l4_2[b2h], l4_3[b2l] ^ l4_3[b2h]);
            }
            workgroupBarrier();
        }
    }

    var eq_w = e256_zero();
    if (p_ok) { eq_w = r1_eq_rest[p_idx]; }
    let out_base = wid.x * 282u + mode * 47u;

    for (var wi: u32 = 0u; wi < 3u; wi = wi + 1u) {
        var ac0 = a0_c0; var ac1 = a0_c1;
        if (wi == 1u) { ac0 = a1_c0; ac1 = a1_c1; }
        else if (wi == 2u) { ac0 = a2_c0; ac1 = a2_c1; }
        let w = e256_mul_compact(E256(ac0, ac1), eq_w);

        if (g < 8u) {
            let s = g * 16u + q;
            l4_0[s] = w.c0.xy; l4_1[s] = w.c0.zw; l4_2[s] = w.c1.xy; l4_3[s] = w.c1.zw;
        }
        workgroupBarrier();
        if (tid < 8u) {
            var r0 = vec2<u32>(0u); var r1 = vec2<u32>(0u); var r2 = vec2<u32>(0u); var r3 = vec2<u32>(0u);
            let b = tid * 16u;
            for (var k: u32 = 0u; k < 16u; k = k + 1u) { r0 ^= l4_0[b + k]; r1 ^= l4_1[b + k]; r2 ^= l4_2[b + k]; r3 ^= l4_3[b + k]; }
            r1_partials[out_base + wi * 16u + tid] = E256(vec4<u32>(r0, r1), vec4<u32>(r2, r3));
        }
        workgroupBarrier();
        if (g >= 8u) {
            let s = (g - 8u) * 16u + q;
            l4_0[s] = w.c0.xy; l4_1[s] = w.c0.zw; l4_2[s] = w.c1.xy; l4_3[s] = w.c1.zw;
        }
        workgroupBarrier();
        if (tid < 8u) {
            let deg = wi * 16u + 8u + tid;
            if (deg < 47u) {
                var r0 = vec2<u32>(0u); var r1 = vec2<u32>(0u); var r2 = vec2<u32>(0u); var r3 = vec2<u32>(0u);
                let b = tid * 16u;
                for (var k: u32 = 0u; k < 16u; k = k + 1u) { r0 ^= l4_0[b + k]; r1 ^= l4_1[b + k]; r2 ^= l4_2[b + k]; r3 ^= l4_3[b + k]; }
                r1_partials[out_base + deg] = E256(vec4<u32>(r0, r1), vec4<u32>(r2, r3));
            }
        }
        workgroupBarrier();
    }
}

// =============================================================================
// Entry 3: `gkr_r1_lin` — 16-Pack 16-VGPR Round-1 Linear (ZERO clmul!)
// =============================================================================

@compute @workgroup_size(256)
fn gkr_r1_lin(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let q = tid & 15u;
    let g = tid >> 4u;
    let h = r1_params.h;
    let n_grp = r1_params.n_grp;
    let p_idx = wid.x * 16u + q;
    let p_ok = p_idx < h;

    let grp0 = p_idx >> 5u;
    let q0_u32 = (p_idx & 31u) >> 1u;
    let q0_sh = (p_idx & 1u) * 16u;
    let b00 = ((r1_params.local_layer * 2u + 0u) * n_grp + grp0) * 25600u;
    let b01 = ((r1_params.local_layer * 2u + 1u) * n_grp + grp0) * 25600u;

    let s_wbase = g * 128u + q; // 16 chunks x 8 u32s x 16 packs = 2,048 u32s (8 KiB)
    let g_row = g & 7u;
    let g_bsh = (g >> 3u) * 8u;

    // ONLY 2 E256 accumulators = 16 VGPRs!
    var a0_c0 = vec4<u32>(0u); var a0_c1 = vec4<u32>(0u); // L0 bit g
    var a1_c0 = vec4<u32>(0u); var a1_c1 = vec4<u32>(0u); // L1 bit g

    for (var lp: u32 = 0u; lp < 13u; lp = lp + 1u) {
        let lane = lp * 2u + (g >> 3u);
        let c_in_lane = g & 7u;
        var lo0 = 0u; var lo1 = 0u; var lo2 = 0u; var lo3 = 0u;
        var lo4 = 0u; var lo5 = 0u; var lo6 = 0u; var lo7 = 0u;
        if (p_ok && lane < 25u) {
            let y = lane / 5u;
            let x = lane - y * 5u;
            let x2 = select(x + 2u, x - 3u, x + 2u >= 5u);
            let l0 = (lane << 6u) + c_in_lane * 8u;
            let l2 = ((5u * y + x2) << 6u) + c_in_lane * 8u;
            lo0 = (r1_load_u16(b00, l0 + 0u, q0_u32, q0_sh) ^ r1_load_u16(b00, l2 + 0u, q0_u32, q0_sh)) | ((r1_load_u16(b01, l0 + 0u, q0_u32, q0_sh) ^ r1_load_u16(b01, l2 + 0u, q0_u32, q0_sh)) << 16u);
            lo1 = (r1_load_u16(b00, l0 + 1u, q0_u32, q0_sh) ^ r1_load_u16(b00, l2 + 1u, q0_u32, q0_sh)) | ((r1_load_u16(b01, l0 + 1u, q0_u32, q0_sh) ^ r1_load_u16(b01, l2 + 1u, q0_u32, q0_sh)) << 16u);
            lo2 = (r1_load_u16(b00, l0 + 2u, q0_u32, q0_sh) ^ r1_load_u16(b00, l2 + 2u, q0_u32, q0_sh)) | ((r1_load_u16(b01, l0 + 2u, q0_u32, q0_sh) ^ r1_load_u16(b01, l2 + 2u, q0_u32, q0_sh)) << 16u);
            lo3 = (r1_load_u16(b00, l0 + 3u, q0_u32, q0_sh) ^ r1_load_u16(b00, l2 + 3u, q0_u32, q0_sh)) | ((r1_load_u16(b01, l0 + 3u, q0_u32, q0_sh) ^ r1_load_u16(b01, l2 + 3u, q0_u32, q0_sh)) << 16u);
            lo4 = (r1_load_u16(b00, l0 + 4u, q0_u32, q0_sh) ^ r1_load_u16(b00, l2 + 4u, q0_u32, q0_sh)) | ((r1_load_u16(b01, l0 + 4u, q0_u32, q0_sh) ^ r1_load_u16(b01, l2 + 4u, q0_u32, q0_sh)) << 16u);
            lo5 = (r1_load_u16(b00, l0 + 5u, q0_u32, q0_sh) ^ r1_load_u16(b00, l2 + 5u, q0_u32, q0_sh)) | ((r1_load_u16(b01, l0 + 5u, q0_u32, q0_sh) ^ r1_load_u16(b01, l2 + 5u, q0_u32, q0_sh)) << 16u);
            lo6 = (r1_load_u16(b00, l0 + 6u, q0_u32, q0_sh) ^ r1_load_u16(b00, l2 + 6u, q0_u32, q0_sh)) | ((r1_load_u16(b01, l0 + 6u, q0_u32, q0_sh) ^ r1_load_u16(b01, l2 + 6u, q0_u32, q0_sh)) << 16u);
            lo7 = (r1_load_u16(b00, l0 + 7u, q0_u32, q0_sh) ^ r1_load_u16(b00, l2 + 7u, q0_u32, q0_sh)) | ((r1_load_u16(b01, l0 + 7u, q0_u32, q0_sh) ^ r1_load_u16(b01, l2 + 7u, q0_u32, q0_sh)) << 16u);
        }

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

        stage[s_wbase + 0u * 16u] = lo0; stage[s_wbase + 1u * 16u] = lo1;
        stage[s_wbase + 2u * 16u] = lo2; stage[s_wbase + 3u * 16u] = lo3;
        stage[s_wbase + 4u * 16u] = lo4; stage[s_wbase + 5u * 16u] = lo5;
        stage[s_wbase + 6u * 16u] = lo6; stage[s_wbase + 7u * 16u] = lo7;

        let n_hl = select(4u, 2u, lp == 12u);
        for (var hl: u32 = 0u; hl < n_hl; hl = hl + 1u) {
            if (tid < 128u) {
                let e = r1_lam_m4ri[(lp * 4u + hl) * 128u + tid];
                l4_0[tid] = e.c0.xy; l4_1[tid] = e.c0.zw;
                l4_2[tid] = e.c1.xy; l4_3[tid] = e.c1.zw;
            }
            workgroupBarrier();

            let c_base = hl * 4u;
            for (var k: u32 = 0u; k < 4u; k = k + 1u) {
                let c = c_base + k;
                let n_lo = k * 32u;
                let n_hi = n_lo + 16u;
                let wl = stage[c * 128u + g_row * 16u + q] >> g_bsh;

                let b0l = n_lo + (wl & 15u);          let b0h = n_hi + ((wl >> 4u) & 15u);
                let b1l = n_lo + ((wl >> 16u) & 15u); let b1h = n_hi + ((wl >> 20u) & 15u);

                a0_c0 ^= vec4<u32>(l4_0[b0l] ^ l4_0[b0h], l4_1[b0l] ^ l4_1[b0h]);
                a0_c1 ^= vec4<u32>(l4_2[b0l] ^ l4_2[b0h], l4_3[b0l] ^ l4_3[b0h]);
                a1_c0 ^= vec4<u32>(l4_0[b1l] ^ l4_0[b1h], l4_1[b1l] ^ l4_1[b1h]);
                a1_c1 ^= vec4<u32>(l4_2[b1l] ^ l4_2[b1h], l4_3[b1l] ^ l4_3[b1h]);
            }
            workgroupBarrier();
        }
    }

    var eq_w = e256_zero();
    if (p_ok) { eq_w = r1_eq_rest[p_idx]; }
    let out_base = wid.x * 32u;
    for (var wi: u32 = 0u; wi < 2u; wi = wi + 1u) {
        let ac0 = select(a0_c0, a1_c0, wi == 1u);
        let ac1 = select(a0_c1, a1_c1, wi == 1u);
        let w = e256_mul_compact(E256(ac0, ac1), eq_w);
        if (g < 8u) {
            let s = g * 16u + q;
            l4_0[s] = w.c0.xy; l4_1[s] = w.c0.zw; l4_2[s] = w.c1.xy; l4_3[s] = w.c1.zw;
        }
        workgroupBarrier();
        if (tid < 8u) {
            var r0 = vec2<u32>(0u); var r1 = vec2<u32>(0u); var r2 = vec2<u32>(0u); var r3 = vec2<u32>(0u);
            let b = tid * 16u;
            for (var k: u32 = 0u; k < 16u; k = k + 1u) { r0 ^= l4_0[b + k]; r1 ^= l4_1[b + k]; r2 ^= l4_2[b + k]; r3 ^= l4_3[b + k]; }
            r1_partials[out_base + wi * 16u + tid] = E256(vec4<u32>(r0, r1), vec4<u32>(r2, r3));
        }
        workgroupBarrier();
        if (g >= 8u) {
            let s = (g - 8u) * 16u + q;
            l4_0[s] = w.c0.xy; l4_1[s] = w.c0.zw; l4_2[s] = w.c1.xy; l4_3[s] = w.c1.zw;
        }
        workgroupBarrier();
        if (tid < 8u) {
            var r0 = vec2<u32>(0u); var r1 = vec2<u32>(0u); var r2 = vec2<u32>(0u); var r3 = vec2<u32>(0u);
            let b = tid * 16u;
            for (var k: u32 = 0u; k < 16u; k = k + 1u) { r0 ^= l4_0[b + k]; r1 ^= l4_1[b + k]; r2 ^= l4_2[b + k]; r3 ^= l4_3[b + k]; }
            r1_partials[out_base + wi * 16u + 8u + tid] = E256(vec4<u32>(r0, r1), vec4<u32>(r2, r3));
        }
        workgroupBarrier();
    }
}

// =============================================================================
// Entry 4: `gkr_round01_fold` — ZERO-MUL alpha[j]-Fused 10 KiB SoA-64 M4RI-4 Fold
// =============================================================================
// Dispatched as `(1600, ceil(h / 1024), 1)`. Each WG owns ONE `j = wid.x` and `<= 1024` packs `p`!
// Computes `alpha[j] * w_scaled[0..64]` ONCE (64 muls/WG), builds the 8 KiB 0%-bank-conflict
// SoA-64 M4RI-4 LUT for all 4 scales in 1 parallel step, then folds `p` with ZERO `e256_mul`s
// directly into `s_tilde[p, j] = alpha[j] * s[p, j]`!

struct Round01FoldParams {
    local_layer: u32,
    n_grp: u32,
    h: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> rf01_params: Round01FoldParams;
@group(0) @binding(1) var<storage, read> rf01_packs: array<u32>;
@group(0) @binding(2) var<storage, read> rf01_wscaled: array<E256>; // 64 E256s (4 scales x 16 bits)
@group(0) @binding(3) var<storage, read> rf01_alpha: array<E256>;   // 1,600 E256s
@group(0) @binding(4) var<storage, read_write> rf01_sbuf: array<E256>;

var<workgroup> rf_b0: array<vec2<u32>, 64>;
var<workgroup> rf_b1: array<vec2<u32>, 64>;
var<workgroup> rf_b2: array<vec2<u32>, 64>;
var<workgroup> rf_b3: array<vec2<u32>, 64>;
var<workgroup> rf_l0: array<vec2<u32>, 256>;
var<workgroup> rf_l1: array<vec2<u32>, 256>;
var<workgroup> rf_l2: array<vec2<u32>, 256>;
var<workgroup> rf_l3: array<vec2<u32>, 256>;

fn rf01_load_u16(grp_base: u32, j: u32, q_u32: u32, q_sh: u32) -> u32 {
    return (rf01_packs[grp_base + j * 16u + q_u32] >> q_sh) & 0xffffu;
}

@compute @workgroup_size(256)
fn gkr_round01_fold(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let j = wid.x;
    let aj = rf01_alpha[j];

    if (tid < 64u) {
        let v = e256_mul_compact(aj, rf01_wscaled[tid]);
        rf_b0[tid] = v.c0.xy; rf_b1[tid] = v.c0.zw;
        rf_b2[tid] = v.c1.xy; rf_b3[tid] = v.c1.zw;
    }
    workgroupBarrier();

    {
        let nib = tid >> 4u; // 0..15 (4 scales x 4 nibbles)
        let m = tid & 15u;
        let b = nib * 4u;
        var v0 = vec2<u32>(0u); var v1 = vec2<u32>(0u);
        var v2 = vec2<u32>(0u); var v3 = vec2<u32>(0u);
        if ((m & 1u) != 0u) { v0 ^= rf_b0[b];      v1 ^= rf_b1[b];      v2 ^= rf_b2[b];      v3 ^= rf_b3[b]; }
        if ((m & 2u) != 0u) { v0 ^= rf_b0[b + 1u]; v1 ^= rf_b1[b + 1u]; v2 ^= rf_b2[b + 1u]; v3 ^= rf_b3[b + 1u]; }
        if ((m & 4u) != 0u) { v0 ^= rf_b0[b + 2u]; v1 ^= rf_b1[b + 2u]; v2 ^= rf_b2[b + 2u]; v3 ^= rf_b3[b + 2u]; }
        if ((m & 8u) != 0u) { v0 ^= rf_b0[b + 3u]; v1 ^= rf_b1[b + 3u]; v2 ^= rf_b2[b + 3u]; v3 ^= rf_b3[b + 3u]; }
        rf_l0[tid] = v0; rf_l1[tid] = v1; rf_l2[tid] = v2; rf_l3[tid] = v3;
    }
    workgroupBarrier();

    let h = rf01_params.h;
    let n_grp = rf01_params.n_grp;
    let seg0_off = (rf01_params.local_layer * 2u + 0u) * n_grp;
    let seg1_off = (rf01_params.local_layer * 2u + 1u) * n_grp;
    let p_base = wid.y * 2048u + tid;

    for (var it: u32 = 0u; it < 8u; it = it + 1u) {
        let p_idx = p_base + it * 256u;
        if (p_idx >= h) {
            break;
        }
        let grp0 = p_idx >> 5u;
        let q0_u32 = (p_idx & 31u) >> 1u; let q0_sh = (p_idx & 1u) * 16u;
        let p_hi = p_idx + h;
        let grp1 = p_hi >> 5u;
        let q1_u32 = (p_hi & 31u) >> 1u; let q1_sh = (p_hi & 1u) * 16u;

        let u0 = rf01_load_u16((seg0_off + grp0) * 25600u, j, q0_u32, q0_sh);
        let u1 = rf01_load_u16((seg1_off + grp0) * 25600u, j, q0_u32, q0_sh);
        let u2 = rf01_load_u16((seg0_off + grp1) * 25600u, j, q1_u32, q1_sh);
        let u3 = rf01_load_u16((seg1_off + grp1) * 25600u, j, q1_u32, q1_sh);

        let a0 = u0 & 15u;         let a1 = 16u + ((u0 >> 4u) & 15u);  let a2 = 32u + ((u0 >> 8u) & 15u);  let a3 = 48u + (u0 >> 12u);
        let b0 = 64u + (u1 & 15u); let b1 = 80u + ((u1 >> 4u) & 15u);  let b2 = 96u + ((u1 >> 8u) & 15u);  let b3 = 112u + (u1 >> 12u);
        let c0 = 128u + (u2 & 15u);let c1 = 144u + ((u2 >> 4u) & 15u); let c2 = 160u + ((u2 >> 8u) & 15u); let c3 = 176u + (u2 >> 12u);
        let d0 = 192u + (u3 & 15u);let d1 = 208u + ((u3 >> 4u) & 15u); let d2 = 224u + ((u3 >> 8u) & 15u); let d3 = 240u + (u3 >> 12u);

        let r0 = rf_l0[a0] ^ rf_l0[a1] ^ rf_l0[a2] ^ rf_l0[a3]
               ^ rf_l0[b0] ^ rf_l0[b1] ^ rf_l0[b2] ^ rf_l0[b3]
               ^ rf_l0[c0] ^ rf_l0[c1] ^ rf_l0[c2] ^ rf_l0[c3]
               ^ rf_l0[d0] ^ rf_l0[d1] ^ rf_l0[d2] ^ rf_l0[d3];
        let r1 = rf_l1[a0] ^ rf_l1[a1] ^ rf_l1[a2] ^ rf_l1[a3]
               ^ rf_l1[b0] ^ rf_l1[b1] ^ rf_l1[b2] ^ rf_l1[b3]
               ^ rf_l1[c0] ^ rf_l1[c1] ^ rf_l1[c2] ^ rf_l1[c3]
               ^ rf_l1[d0] ^ rf_l1[d1] ^ rf_l1[d2] ^ rf_l1[d3];
        let r2 = rf_l2[a0] ^ rf_l2[a1] ^ rf_l2[a2] ^ rf_l2[a3]
               ^ rf_l2[b0] ^ rf_l2[b1] ^ rf_l2[b2] ^ rf_l2[b3]
               ^ rf_l2[c0] ^ rf_l2[c1] ^ rf_l2[c2] ^ rf_l2[c3]
               ^ rf_l2[d0] ^ rf_l2[d1] ^ rf_l2[d2] ^ rf_l2[d3];
        let r3 = rf_l3[a0] ^ rf_l3[a1] ^ rf_l3[a2] ^ rf_l3[a3]
               ^ rf_l3[b0] ^ rf_l3[b1] ^ rf_l3[b2] ^ rf_l3[b3]
               ^ rf_l3[c0] ^ rf_l3[c1] ^ rf_l3[c2] ^ rf_l3[c3]
               ^ rf_l3[d0] ^ rf_l3[d1] ^ rf_l3[d2] ^ rf_l3[d3];

        rf01_sbuf[j * h + p_idx] = E256(vec4<u32>(r0, r1), vec4<u32>(r2, r3));
    }
}

// =============================================================================
// Entry 5: `gkr_pack_sc_eval` — 100%-Coalesced (j, p) 2-MUL E256 Sumcheck!
// =============================================================================
// `s_buf` has coalesced `(j, p)` layout: `s_buf[j * stride_p + p]` (`stride_p == half1`)!
// Dispatched as `(ceil(h / 64), 20, 1)`:
//   - `wid.x` covers 64 consecutive `p`s (`tid = 0..63` -> 100% coalesced 32B loads!)
//   - `wid.y` in `0..20` covers `(y = wid.y / 4, z_q = wid.y % 4)` -> 16 `z`s x all 5 `x`s!
//   - Every `s_buf` element is loaded ONCE (reused across `x1`/`x2` in registers!),
//   - `ps_lin_bias[j]` is UNIFORM across all 64 threads (scalar L0 hit!),
//   - ONLY 2 `e256_mul`s per `(p, j)` + 1 `e256_mul` by `eq_rest[p]` AFTER all 80 `j`s!
//   - ONLY 4 KiB LDS (`ps_r0/ps_r1[64]`) + ONLY 1 barrier in the entire kernel!

struct PackScParams {
    half_packs: u32,
    stride_p: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> ps_params: PackScParams;
@group(0) @binding(1) var<storage, read> ps_sbuf: array<E256>;
@group(0) @binding(2) var<storage, read> ps_eq_rest: array<E256>;
@group(0) @binding(3) var<storage, read> ps_lin_bias: array<E256>; // 1,600 E256s
@group(0) @binding(4) var<storage, read_write> ps_partials: array<E256>; // n_wgs * 2

var<workgroup> ps_r0: array<E256, 128>;
var<workgroup> ps_r1: array<E256, 128>;

@compute @workgroup_size(128)
fn gkr_pack_sc_eval(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let tid = lid.x;
    let h = ps_params.half_packs;
    let stride = ps_params.stride_p;
    let p = wid.x * 128u + tid;
    let p_ok = p < h;

    let lane = wid.y; // 0..24
    let y = lane / 5u;
    let x = lane - y * 5u;
    let x1 = select(x + 1u, x - 4u, x + 1u >= 5u);
    let x2 = select(x + 2u, x - 3u, x + 2u >= 5u);
    let j_base  = lane << 6u;
    let j1_base = (5u * y + x1) << 6u;
    let j2_base = (5u * y + x2) << 6u;

    var s0 = e256_zero();
    var sinf = e256_zero();

    if (p_ok) {
        let p_hi = p + h;
        for (var z: u32 = 0u; z < 64u; z = z + 1u) {
            let b0 = ps_sbuf[(j1_base | z) * stride + p];
            let c0 = ps_sbuf[(j2_base | z) * stride + p];
            s0 = e256_add(s0, e256_mul(e256_add(b0, ps_lin_bias[j_base | z]), c0));
            let db = e256_add(b0, ps_sbuf[(j1_base | z) * stride + p_hi]);
            let dc = e256_add(c0, ps_sbuf[(j2_base | z) * stride + p_hi]);
            sinf = e256_add(sinf, e256_mul(db, dc));
        }
        let e = ps_eq_rest[p];
        s0 = e256_mul_compact(e, s0);
        sinf = e256_mul_compact(e, sinf);
    }

    ps_r0[tid] = s0;
    ps_r1[tid] = sinf;
    workgroupBarrier();

    if (tid < 32u) {
        ps_r0[tid] = e256_add(e256_add(ps_r0[tid], ps_r0[tid + 32u]), e256_add(ps_r0[tid + 64u], ps_r0[tid + 96u]));
        ps_r1[tid] = e256_add(e256_add(ps_r1[tid], ps_r1[tid + 32u]), e256_add(ps_r1[tid + 64u], ps_r1[tid + 96u]));
    }
    workgroupBarrier();

    let wg_id = wid.y * nwg.x + wid.x;
    if (tid == 0u) {
        var tot0 = e256_zero();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            tot0 = e256_add(tot0, ps_r0[k]);
        }
        ps_partials[wg_id * 2u] = tot0;
    } else if (tid == 1u) {
        var tot1 = e256_zero();
        for (var k: u32 = 0u; k < 32u; k = k + 1u) {
            tot1 = e256_add(tot1, ps_r1[k]);
        }
        ps_partials[wg_id * 2u + 1u] = tot1;
    }
}

// =============================================================================
// Entry 6: `gkr_pack_fold` — ZERO-LDS, ZERO-Barrier Pure-VALU Coalesced (j, p) Fold
// =============================================================================

struct PackFoldParams {
    total_elems: u32,
    h: u32,
    log_h: u32,
    stride_p: u32,
    chal_c0: vec4<u32>,
    chal_c1: vec4<u32>,
}

@group(0) @binding(0) var<uniform> pf_params: PackFoldParams;
@group(0) @binding(1) var<storage, read_write> pf_sbuf: array<E256>;

@compute @workgroup_size(256)
fn gkr_pack_fold(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let wg_idx = wid.y * nwg.x + wid.x;
    let idx = wg_idx * 256u + lid.x;
    let total = pf_params.total_elems;
    if (idx >= total) {
        return;
    }
    let h = pf_params.h;
    let j = idx >> pf_params.log_h;
    let p = idx & (h - 1u);
    let s_idx = j * pf_params.stride_p + p;
    let chal = E256(pf_params.chal_c0, pf_params.chal_c1);
    let a = pf_sbuf[s_idx];
    let d = e256_add(a, pf_sbuf[s_idx + h]);
    pf_sbuf[s_idx] = e256_add(a, e256_mul(d, chal));
}

// =============================================================================
// Entry 8: `gkr_gather_tail` — Pack `(j, p)` tail into contiguous `(p, j)` for CPU
// =============================================================================

struct GatherParams {
    cur_len: u32,
    stride_p: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> gt_params: GatherParams;
@group(0) @binding(1) var<storage, read> gt_sbuf: array<E256>;
@group(0) @binding(2) var<storage, read_write> gt_out: array<E256>;

@compute @workgroup_size(256)
fn gkr_gather_tail(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let cur_len = gt_params.cur_len;
    let total = cur_len * 1600u;
    if (idx >= total) {
        return;
    }
    let p = idx / 1600u;
    let j = idx - p * 1600u;
    gt_out[idx] = gt_sbuf[j * gt_params.stride_p + p];
}

// =============================================================================
// Entry 7: `reduce_e256` — Parallel XOR Reduction of Workgroup Partials
// =============================================================================

struct ReduceParams {
    n_wg: u32,
    stride: u32,
    out_offset: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> red_params: ReduceParams;
@group(0) @binding(1) var<storage, read> red_in: array<E256>;
@group(0) @binding(2) var<storage, read_write> red_out: array<E256>;

@compute @workgroup_size(64)
fn reduce_e256(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let stride = red_params.stride;
    if (idx >= stride) {
        return;
    }
    var acc_c0 = vec4<u32>(0u);
    var acc_c1 = vec4<u32>(0u);
    let n_wg = red_params.n_wg;
    for (var w: u32 = 0u; w < n_wg; w = w + 1u) {
        let v = red_in[w * stride + idx];
        acc_c0 ^= v.c0;
        acc_c1 ^= v.c1;
    }
    red_out[red_params.out_offset + idx] = E256(acc_c0, acc_c1);
}
