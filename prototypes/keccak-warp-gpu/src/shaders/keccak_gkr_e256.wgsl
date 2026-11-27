// Portable WebGPU (WGSL) Optimized Depth-12 `E256` Standard 24-Round Keccak-f[1600] GKR Kernels
// for `Keccak-WARP-v1` (100% bit-exact with `prototypes/keccak-warp-v1/src/keccak_gkr.rs`):
//
//   1. `gkr_g_poly`:         16-half-pack/WG 8x32-Butterfly SoA-LDS M4RI-8 degree-46 `G_d(X)` (18 KiB LDS)
//   2. `gkr_round0_sc`:      8-pack/WG 8x32-Butterfly ZERO-E256-mul Round-0 sumcheck (19 KiB LDS)
//   3. `gkr_round1_sc_quad`: 8-pair/WG 8x32-Butterfly ZERO-E256-mul Round-1 quadratic terms (Q00/Q11/Q01)
//   4. `gkr_round1_sc_lin`:  16-pair/WG 8x16-Butterfly ZERO-E256-mul Round-1 linear terms (L0/L1)
//   5. `gkr_round01_fold`:   Fused ZERO-E256-mul 16 KiB LDS 2-round fold (4 u16s -> half-size VRAM `s_buf`!)
//   6. `gkr_round0_fold`:    Single-round fallback fold (for tiny b == 4)
//   7. `gkr_pack_sc_eval`:   VGPR-spill-free `@workgroup_size(64)` single-pass 6 KiB LDS E256 sumcheck (rounds 2+)
//   8. `gkr_pack_fold`:      In-place ZERO-E256-mul 16 KiB LDS M4RI-8 fold on VRAM `s_buf`
//   9. `reduce_e256`:        Parallel XOR reduction of workgroup partials

struct E256 {
    c0: vec4<u32>,
    c1: vec4<u32>,
}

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

fn k_times_x(v: vec2<u32>) -> vec2<u32> {
    let mask = 0u - (v.y >> 31u);
    return vec2<u32>((v.x << 1u) ^ (mask & 0x1bu), (v.y << 1u) | (v.x >> 31u));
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
fn e256_times_x2(a: E256) -> E256 { return e256_times_x(e256_times_x(a)); }

fn e256_mul(a: E256, b: E256) -> E256 {
    let p0 = e128_mul(a.c0, b.c0);
    let p1 = e128_mul(a.c1, b.c1);
    let pm = e128_mul(a.c0 ^ a.c1, b.c0 ^ b.c1) ^ p0 ^ p1;
    return E256(p0 ^ e128_times_y(p1), pm ^ e128_times_x(p1));
}

fn along_x(j: u32, dx: u32) -> u32 {
    let lane = j >> 6u;
    let z = j & 63u;
    let y = lane / 5u;
    let x = lane - y * 5u;
    let nx = select(x + dx, x + dx - 5u, x + dx >= 5u);
    return ((5u * y + nx) << 6u) | z;
}

// =============================================================================
// Shared Workgroup LDS (each entry point allocates only what it references!)
// =============================================================================

var<workgroup> lut_c0: array<vec4<u32>, 512>;
var<workgroup> lut_c1: array<vec4<u32>, 512>;
var<workgroup> stage_lo: array<u32, 256>;
var<workgroup> stage_hi: array<u32, 256>;
// 2 KiB LDS cache for RMFE emb_lo[256] + emb_hi[256] (eliminates global RMFE reads!)
var<workgroup> lds_emb_lo: array<u32, 256>;
var<workgroup> lds_emb_hi: array<u32, 256>;

// For gkr_round0_sc / gkr_round1_sc_quad (16 packs x 16 j x 3 polys = 6 KiB -> total 24 KiB LDS!)
var<workgroup> st0_lo: array<u32, 256>;
var<workgroup> st0_hi: array<u32, 256>;
var<workgroup> st1_lo: array<u32, 256>;
var<workgroup> st1_hi: array<u32, 256>;
var<workgroup> st2_lo: array<u32, 256>;
var<workgroup> st2_hi: array<u32, 256>;

// For gkr_pack_sc_eval (`@workgroup_size(64)` -> 6 KiB total LDS!)
var<workgroup> red64_0: array<E256, 64>;
var<workgroup> red64_1: array<E256, 64>;
var<workgroup> red64_2: array<E256, 64>;
var<workgroup> s_tot: array<E256, 3>;

// =============================================================================
// 8x32 In-Register Butterfly Transpose Helpers (10x fewer ops than bit-loops!)
// =============================================================================

fn transpose_stage_lo(base: u32) {
    var x0 = stage_lo[base + 0u]; var x1 = stage_lo[base + 1u];
    var x2 = stage_lo[base + 2u]; var x3 = stage_lo[base + 3u];
    var x4 = stage_lo[base + 4u]; var x5 = stage_lo[base + 5u];
    var x6 = stage_lo[base + 6u]; var x7 = stage_lo[base + 7u];
    var t: u32;
    t = ((x0 >> 1u) ^ x1) & 0x55555555u; x1 ^= t; x0 ^= (t << 1u);
    t = ((x2 >> 1u) ^ x3) & 0x55555555u; x3 ^= t; x2 ^= (t << 1u);
    t = ((x4 >> 1u) ^ x5) & 0x55555555u; x5 ^= t; x4 ^= (t << 1u);
    t = ((x6 >> 1u) ^ x7) & 0x55555555u; x7 ^= t; x6 ^= (t << 1u);
    t = ((x0 >> 2u) ^ x2) & 0x33333333u; x2 ^= t; x0 ^= (t << 2u);
    t = ((x1 >> 2u) ^ x3) & 0x33333333u; x3 ^= t; x1 ^= (t << 2u);
    t = ((x4 >> 2u) ^ x6) & 0x33333333u; x6 ^= t; x4 ^= (t << 2u);
    t = ((x5 >> 2u) ^ x7) & 0x33333333u; x7 ^= t; x5 ^= (t << 2u);
    t = ((x0 >> 4u) ^ x4) & 0x0f0f0f0fu; x4 ^= t; x0 ^= (t << 4u);
    t = ((x1 >> 4u) ^ x5) & 0x0f0f0f0fu; x5 ^= t; x1 ^= (t << 4u);
    t = ((x2 >> 4u) ^ x6) & 0x0f0f0f0fu; x6 ^= t; x2 ^= (t << 4u);
    t = ((x3 >> 4u) ^ x7) & 0x0f0f0f0fu; x7 ^= t; x3 ^= (t << 4u);
    stage_lo[base + 0u] = x0; stage_lo[base + 1u] = x1;
    stage_lo[base + 2u] = x2; stage_lo[base + 3u] = x3;
    stage_lo[base + 4u] = x4; stage_lo[base + 5u] = x5;
    stage_lo[base + 6u] = x6; stage_lo[base + 7u] = x7;
}

fn transpose_stage_hi(base: u32) {
    var x0 = stage_hi[base + 0u]; var x1 = stage_hi[base + 1u];
    var x2 = stage_hi[base + 2u]; var x3 = stage_hi[base + 3u];
    var x4 = stage_hi[base + 4u]; var x5 = stage_hi[base + 5u];
    var x6 = stage_hi[base + 6u]; var x7 = stage_hi[base + 7u];
    var t: u32;
    t = ((x0 >> 1u) ^ x1) & 0x5555u; x1 ^= t; x0 ^= (t << 1u);
    t = ((x2 >> 1u) ^ x3) & 0x5555u; x3 ^= t; x2 ^= (t << 1u);
    t = ((x4 >> 1u) ^ x5) & 0x5555u; x5 ^= t; x4 ^= (t << 1u);
    t = ((x6 >> 1u) ^ x7) & 0x5555u; x7 ^= t; x6 ^= (t << 1u);
    t = ((x0 >> 2u) ^ x2) & 0x3333u; x2 ^= t; x0 ^= (t << 2u);
    t = ((x1 >> 2u) ^ x3) & 0x3333u; x3 ^= t; x1 ^= (t << 2u);
    t = ((x4 >> 2u) ^ x6) & 0x3333u; x6 ^= t; x4 ^= (t << 2u);
    t = ((x5 >> 2u) ^ x7) & 0x3333u; x7 ^= t; x5 ^= (t << 2u);
    t = ((x0 >> 4u) ^ x4) & 0x0f0fu; x4 ^= t; x0 ^= (t << 4u);
    t = ((x1 >> 4u) ^ x5) & 0x0f0fu; x5 ^= t; x1 ^= (t << 4u);
    t = ((x2 >> 4u) ^ x6) & 0x0f0fu; x6 ^= t; x2 ^= (t << 4u);
    t = ((x3 >> 4u) ^ x7) & 0x0f0fu; x7 ^= t; x3 ^= (t << 4u);
    stage_hi[base + 0u] = x0; stage_hi[base + 1u] = x1;
    stage_hi[base + 2u] = x2; stage_hi[base + 3u] = x3;
    stage_hi[base + 4u] = x4; stage_hi[base + 5u] = x5;
    stage_hi[base + 6u] = x6; stage_hi[base + 7u] = x7;
}

fn transpose_st_buf(which: u32, base: u32) {
    var x0: u32; var x1: u32; var x2: u32; var x3: u32;
    var x4: u32; var x5: u32; var x6: u32; var x7: u32;
    switch which {
        case 0u: {
            x0 = st0_lo[base + 0u]; x1 = st0_lo[base + 1u]; x2 = st0_lo[base + 2u]; x3 = st0_lo[base + 3u];
            x4 = st0_lo[base + 4u]; x5 = st0_lo[base + 5u]; x6 = st0_lo[base + 6u]; x7 = st0_lo[base + 7u];
        }
        case 1u: {
            x0 = st0_hi[base + 0u]; x1 = st0_hi[base + 1u]; x2 = st0_hi[base + 2u]; x3 = st0_hi[base + 3u];
            x4 = st0_hi[base + 4u]; x5 = st0_hi[base + 5u]; x6 = st0_hi[base + 6u]; x7 = st0_hi[base + 7u];
        }
        case 2u: {
            x0 = st1_lo[base + 0u]; x1 = st1_lo[base + 1u]; x2 = st1_lo[base + 2u]; x3 = st1_lo[base + 3u];
            x4 = st1_lo[base + 4u]; x5 = st1_lo[base + 5u]; x6 = st1_lo[base + 6u]; x7 = st1_lo[base + 7u];
        }
        case 3u: {
            x0 = st1_hi[base + 0u]; x1 = st1_hi[base + 1u]; x2 = st1_hi[base + 2u]; x3 = st1_hi[base + 3u];
            x4 = st1_hi[base + 4u]; x5 = st1_hi[base + 5u]; x6 = st1_hi[base + 6u]; x7 = st1_hi[base + 7u];
        }
        case 4u: {
            x0 = st2_lo[base + 0u]; x1 = st2_lo[base + 1u]; x2 = st2_lo[base + 2u]; x3 = st2_lo[base + 3u];
            x4 = st2_lo[base + 4u]; x5 = st2_lo[base + 5u]; x6 = st2_lo[base + 6u]; x7 = st2_lo[base + 7u];
        }
        default: {
            x0 = st2_hi[base + 0u]; x1 = st2_hi[base + 1u]; x2 = st2_hi[base + 2u]; x3 = st2_hi[base + 3u];
            x4 = st2_hi[base + 4u]; x5 = st2_hi[base + 5u]; x6 = st2_hi[base + 6u]; x7 = st2_hi[base + 7u];
        }
    }
    var t: u32;
    t = ((x0 >> 1u) ^ x1) & 0x55555555u; x1 ^= t; x0 ^= (t << 1u);
    t = ((x2 >> 1u) ^ x3) & 0x55555555u; x3 ^= t; x2 ^= (t << 1u);
    t = ((x4 >> 1u) ^ x5) & 0x55555555u; x5 ^= t; x4 ^= (t << 1u);
    t = ((x6 >> 1u) ^ x7) & 0x55555555u; x7 ^= t; x6 ^= (t << 1u);
    t = ((x0 >> 2u) ^ x2) & 0x33333333u; x2 ^= t; x0 ^= (t << 2u);
    t = ((x1 >> 2u) ^ x3) & 0x33333333u; x3 ^= t; x1 ^= (t << 2u);
    t = ((x4 >> 2u) ^ x6) & 0x33333333u; x6 ^= t; x4 ^= (t << 2u);
    t = ((x5 >> 2u) ^ x7) & 0x33333333u; x7 ^= t; x5 ^= (t << 2u);
    t = ((x0 >> 4u) ^ x4) & 0x0f0f0f0fu; x4 ^= t; x0 ^= (t << 4u);
    t = ((x1 >> 4u) ^ x5) & 0x0f0f0f0fu; x5 ^= t; x1 ^= (t << 4u);
    t = ((x2 >> 4u) ^ x6) & 0x0f0f0f0fu; x6 ^= t; x2 ^= (t << 4u);
    t = ((x3 >> 4u) ^ x7) & 0x0f0f0f0fu; x7 ^= t; x3 ^= (t << 4u);
    switch which {
        case 0u: {
            st0_lo[base + 0u] = x0; st0_lo[base + 1u] = x1; st0_lo[base + 2u] = x2; st0_lo[base + 3u] = x3;
            st0_lo[base + 4u] = x4; st0_lo[base + 5u] = x5; st0_lo[base + 6u] = x6; st0_lo[base + 7u] = x7;
        }
        case 1u: {
            st0_hi[base + 0u] = x0; st0_hi[base + 1u] = x1; st0_hi[base + 2u] = x2; st0_hi[base + 3u] = x3;
            st0_hi[base + 4u] = x4; st0_hi[base + 5u] = x5; st0_hi[base + 6u] = x6; st0_hi[base + 7u] = x7;
        }
        case 2u: {
            st1_lo[base + 0u] = x0; st1_lo[base + 1u] = x1; st1_lo[base + 2u] = x2; st1_lo[base + 3u] = x3;
            st1_lo[base + 4u] = x4; st1_lo[base + 5u] = x5; st1_lo[base + 6u] = x6; st1_lo[base + 7u] = x7;
        }
        case 3u: {
            st1_hi[base + 0u] = x0; st1_hi[base + 1u] = x1; st1_hi[base + 2u] = x2; st1_hi[base + 3u] = x3;
            st1_hi[base + 4u] = x4; st1_hi[base + 5u] = x5; st1_hi[base + 6u] = x6; st1_hi[base + 7u] = x7;
        }
        case 4u: {
            st2_lo[base + 0u] = x0; st2_lo[base + 1u] = x1; st2_lo[base + 2u] = x2; st2_lo[base + 3u] = x3;
            st2_lo[base + 4u] = x4; st2_lo[base + 5u] = x5; st2_lo[base + 6u] = x6; st2_lo[base + 7u] = x7;
        }
        default: {
            st2_hi[base + 0u] = x0; st2_hi[base + 1u] = x1; st2_hi[base + 2u] = x2; st2_hi[base + 3u] = x3;
            st2_hi[base + 4u] = x4; st2_hi[base + 5u] = x5; st2_hi[base + 6u] = x6; st2_hi[base + 7u] = x7;
        }
    }
}

// =============================================================================
// Entry 1: `gkr_g_poly` — 8x32-Butterfly SoA-LDS M4RI-8 `G_d(X)` (18 KiB LDS)
// =============================================================================

struct GPolyParams {
    layer_u32_offset: u32,
    hp_offset: u32,
    hp_count: u32,
    n_chunk_pairs: u32,
}

@group(0) @binding(0) var<uniform> gp_params: GPolyParams;
@group(0) @binding(1) var<storage, read> gp_packs: array<u32>;
@group(0) @binding(2) var<storage, read> gp_lam_m4ri: array<E256>;
@group(0) @binding(3) var<storage, read> gp_eq_hp: array<E256>;
@group(0) @binding(4) var<storage, read> gp_rmfe: array<u32>;
@group(0) @binding(5) var<storage, read_write> gp_partials: array<E256>;

fn gp_load_u16(hp_u32_base: u32, j: u32) -> u32 {
    let w = gp_packs[hp_u32_base + (j >> 1u)];
    return (w >> ((j & 1u) * 16u)) & 0xffffu;
}
fn gp_rmfe_emb(u: u32) -> u32 { return lds_emb_lo[u & 255u] ^ lds_emb_hi[u >> 8u]; }
fn gp_lin_eval(u: u32) -> vec2<u32> {
    let lo_i = 512u + ((u & 255u) << 1u);
    let hi_i = 1024u + ((u >> 8u) << 1u);
    return vec2<u32>(gp_rmfe[lo_i] ^ gp_rmfe[hi_i], gp_rmfe[lo_i + 1u] ^ gp_rmfe[hi_i + 1u]);
}
fn gp_chi_prod(ua: u32, ub: u32, uc: u32) -> vec2<u32> {
    return gp_lin_eval(ua ^ uc) ^ clmul24(gp_rmfe_emb(ub), gp_rmfe_emb(uc));
}

@compute @workgroup_size(256)
fn gkr_g_poly(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    lds_emb_lo[tid] = gp_rmfe[tid];
    lds_emb_hi[tid] = gp_rmfe[256u + tid];
    workgroupBarrier();

    // 32 half-packs per WG (2 per thread, reusing each 16 KiB lam_m4ri LDS tile 32x!)
    let hp_local = tid >> 4u;
    let t = tid & 15u;
    let rel_hp_a = wid.x * 32u + hp_local;
    let rel_hp_b = rel_hp_a + 16u;
    let ok_a = rel_hp_a < gp_params.hp_count;
    let ok_b = rel_hp_b < gp_params.hp_count;
    let hp_a = gp_params.hp_offset + rel_hp_a;
    let hp_b = gp_params.hp_offset + rel_hp_b;
    let base_a = gp_params.layer_u32_offset + hp_a * 800u;
    let base_b = gp_params.layer_u32_offset + hp_b * 800u;

    var a0_c0 = vec4<u32>(0u); var a0_c1 = vec4<u32>(0u);
    var a1_c0 = vec4<u32>(0u); var a1_c1 = vec4<u32>(0u);
    var a2_c0 = vec4<u32>(0u); var a2_c1 = vec4<u32>(0u);

    var b0_c0 = vec4<u32>(0u); var b0_c1 = vec4<u32>(0u);
    var b1_c0 = vec4<u32>(0u); var b1_c1 = vec4<u32>(0u);
    var b2_c0 = vec4<u32>(0u); var b2_c1 = vec4<u32>(0u);

    let stage_base = hp_local * 16u;
    let row = t & 7u;
    let sh_lo = (t >> 3u) * 8u;
    let sh_mid = sh_lo + 16u;
    let n_cp = gp_params.n_chunk_pairs;

    for (var cp: u32 = 0u; cp < n_cp; cp = cp + 1u) {
        let j = cp * 16u + t;
        let j1 = along_x(j, 1u);
        let j2 = along_x(j, 2u);

        // Load 16 KiB lam_m4ri ONCE for BOTH sub-batches (32 half-packs!)
        let lut_off = cp * 512u;
        let e0 = gp_lam_m4ri[lut_off + tid];
        let e1 = gp_lam_m4ri[lut_off + 256u + tid];
        lut_c0[tid]        = e0.c0; lut_c1[tid]        = e0.c1;
        lut_c0[256u + tid] = e1.c0; lut_c1[256u + tid] = e1.c1;

        // Sub-batch A (hp 0..15)
        var pa = vec2<u32>(0u, 0u);
        if (ok_a) {
            pa = gp_chi_prod(gp_load_u16(base_a, j), gp_load_u16(base_a, j1), gp_load_u16(base_a, j2));
        }
        stage_lo[stage_base + t] = pa.x;
        stage_hi[stage_base + t] = pa.y;
        workgroupBarrier();

        if (tid < 32u) { transpose_stage_lo(tid * 8u); }
        else if (tid < 64u) { transpose_stage_hi((tid - 32u) * 8u); }
        workgroupBarrier();

        {
            let wl0 = stage_lo[stage_base + row]; let wl1 = stage_lo[stage_base + 8u + row];
            let wh0 = stage_hi[stage_base + row]; let wh1 = stage_hi[stage_base + 8u + row];
            let m0a = (wl0 >> sh_lo) & 255u;  let m0b = 256u + ((wl1 >> sh_lo) & 255u);
            let m1a = (wl0 >> sh_mid) & 255u; let m1b = 256u + ((wl1 >> sh_mid) & 255u);
            let m2a = (wh0 >> sh_lo) & 255u;  let m2b = 256u + ((wh1 >> sh_lo) & 255u);
            a0_c0 ^= lut_c0[m0a] ^ lut_c0[m0b]; a0_c1 ^= lut_c1[m0a] ^ lut_c1[m0b];
            a1_c0 ^= lut_c0[m1a] ^ lut_c0[m1b]; a1_c1 ^= lut_c1[m1a] ^ lut_c1[m1b];
            a2_c0 ^= lut_c0[m2a] ^ lut_c0[m2b]; a2_c1 ^= lut_c1[m2a] ^ lut_c1[m2b];
        }
        workgroupBarrier();

        // Sub-batch B (hp 16..31) — ZERO extra lam_m4ri loads!
        var pb = vec2<u32>(0u, 0u);
        if (ok_b) {
            pb = gp_chi_prod(gp_load_u16(base_b, j), gp_load_u16(base_b, j1), gp_load_u16(base_b, j2));
        }
        stage_lo[stage_base + t] = pb.x;
        stage_hi[stage_base + t] = pb.y;
        workgroupBarrier();

        if (tid < 32u) { transpose_stage_lo(tid * 8u); }
        else if (tid < 64u) { transpose_stage_hi((tid - 32u) * 8u); }
        workgroupBarrier();

        {
            let wl0 = stage_lo[stage_base + row]; let wl1 = stage_lo[stage_base + 8u + row];
            let wh0 = stage_hi[stage_base + row]; let wh1 = stage_hi[stage_base + 8u + row];
            let m0a = (wl0 >> sh_lo) & 255u;  let m0b = 256u + ((wl1 >> sh_lo) & 255u);
            let m1a = (wl0 >> sh_mid) & 255u; let m1b = 256u + ((wl1 >> sh_mid) & 255u);
            let m2a = (wh0 >> sh_lo) & 255u;  let m2b = 256u + ((wh1 >> sh_lo) & 255u);
            b0_c0 ^= lut_c0[m0a] ^ lut_c0[m0b]; b0_c1 ^= lut_c1[m0a] ^ lut_c1[m0b];
            b1_c0 ^= lut_c0[m1a] ^ lut_c0[m1b]; b1_c1 ^= lut_c1[m1a] ^ lut_c1[m1b];
            b2_c0 ^= lut_c0[m2a] ^ lut_c0[m2b]; b2_c1 ^= lut_c1[m2a] ^ lut_c1[m2b];
        }
        workgroupBarrier();
    }

    var w0 = e256_zero(); var w1 = e256_zero(); var w2 = e256_zero();
    if (ok_a) {
        let eq_a = gp_eq_hp[hp_a];
        w0 = e256_mul(E256(a0_c0, a0_c1), eq_a);
        w1 = e256_mul(E256(a1_c0, a1_c1), eq_a);
        if (t < 15u) { w2 = e256_mul(E256(a2_c0, a2_c1), eq_a); }
    }
    if (ok_b) {
        let eq_b = gp_eq_hp[hp_b];
        w0 = e256_add(w0, e256_mul(E256(b0_c0, b0_c1), eq_b));
        w1 = e256_add(w1, e256_mul(E256(b1_c0, b1_c1), eq_b));
        if (t < 15u) { w2 = e256_add(w2, e256_mul(E256(b2_c0, b2_c1), eq_b)); }
    }

    lut_c0[hp_local * 16u + t] = w0.c0; lut_c1[hp_local * 16u + t] = w0.c1;
    lut_c0[256u + hp_local * 16u + t] = w1.c0; lut_c1[256u + hp_local * 16u + t] = w1.c1;
    workgroupBarrier();

    let out_base = wid.x * 47u;
    if (tid < 16u) {
        var r0_c0 = vec4<u32>(0u); var r0_c1 = vec4<u32>(0u);
        var r1_c0 = vec4<u32>(0u); var r1_c1 = vec4<u32>(0u);
        for (var h: u32 = 0u; h < 16u; h = h + 1u) {
            r0_c0 ^= lut_c0[h * 16u + tid]; r0_c1 ^= lut_c1[h * 16u + tid];
            r1_c0 ^= lut_c0[256u + h * 16u + tid]; r1_c1 ^= lut_c1[256u + h * 16u + tid];
        }
        gp_partials[out_base + tid] = E256(r0_c0, r0_c1);
        gp_partials[out_base + 16u + tid] = E256(r1_c0, r1_c1);
    }
    workgroupBarrier();

    lut_c0[hp_local * 16u + t] = w2.c0; lut_c1[hp_local * 16u + t] = w2.c1;
    workgroupBarrier();
    if (tid < 15u) {
        var r2_c0 = vec4<u32>(0u); var r2_c1 = vec4<u32>(0u);
        for (var h: u32 = 0u; h < 16u; h = h + 1u) {
            r2_c0 ^= lut_c0[h * 16u + tid]; r2_c1 ^= lut_c1[h * 16u + tid];
        }
        gp_partials[out_base + 32u + tid] = E256(r2_c0, r2_c1);
    }
}

// =============================================================================
// Entry 2: `gkr_round0_sc` — 8x32-Butterfly ZERO-E256-mul Round 0 Sumcheck
// =============================================================================

struct Round0ScParams {
    layer_u32_offset: u32,
    n_packs: u32,
    n_chunk_pairs: u32,
    mode: u32, // 0: d>=1, 1: d==0 mid, 2: d==0 out
}

@group(0) @binding(0) var<uniform> r0_params: Round0ScParams;
@group(0) @binding(1) var<storage, read> r0_packs: array<u32>;
@group(0) @binding(2) var<storage, read> r0_lam_m4ri: array<E256>;
@group(0) @binding(3) var<storage, read> r0_eq_hp: array<E256>;
@group(0) @binding(4) var<storage, read> r0_rmfe: array<u32>;
@group(0) @binding(5) var<storage, read_write> r0_partials: array<E256>;

fn r0_load_u16(hp_u32_base: u32, j: u32) -> u32 {
    let w = r0_packs[hp_u32_base + (j >> 1u)];
    return (w >> ((j & 1u) * 16u)) & 0xffffu;
}
fn r0_rmfe_emb(u: u32) -> u32 { return lds_emb_lo[u & 255u] ^ lds_emb_hi[u >> 8u]; }
fn r0_lin_eval(u: u32) -> vec2<u32> {
    let lo_i = 512u + ((u & 255u) << 1u);
    let hi_i = 1024u + ((u >> 8u) << 1u);
    return vec2<u32>(r0_rmfe[lo_i] ^ r0_rmfe[hi_i], r0_rmfe[lo_i + 1u] ^ r0_rmfe[hi_i + 1u]);
}

@compute @workgroup_size(256)
fn gkr_round0_sc(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    lds_emb_lo[tid] = r0_rmfe[tid];
    lds_emb_hi[tid] = r0_rmfe[256u + tid];
    workgroupBarrier();

    // 16 packs/WG (16 threads/pack, 3 degs/thread = 98% active, ZERO divergence, 2x less lam_m4ri traffic!)
    let p_loc = tid >> 4u; // 0..15
    let t = tid & 15u;     // 0..15
    let p_idx = wid.x * 16u + p_loc;
    let n_packs = r0_params.n_packs;
    let p_ok = p_idx < n_packs;
    let base0 = r0_params.layer_u32_offset + p_idx * 800u;
    let base1 = r0_params.layer_u32_offset + (p_idx + n_packs) * 800u;

    let st_base = p_loc * 16u;
    let row = t & 7u;
    let sh0 = (t >> 3u) * 8u;
    let sh1 = sh0 + 16u;

    var b0a_c0 = vec4<u32>(0u); var b0a_c1 = vec4<u32>(0u);
    var b0b_c0 = vec4<u32>(0u); var b0b_c1 = vec4<u32>(0u);
    var b0c_c0 = vec4<u32>(0u); var b0c_c1 = vec4<u32>(0u);

    var b1a_c0 = vec4<u32>(0u); var b1a_c1 = vec4<u32>(0u);
    var b1b_c0 = vec4<u32>(0u); var b1b_c1 = vec4<u32>(0u);
    var b1c_c0 = vec4<u32>(0u); var b1c_c1 = vec4<u32>(0u);

    var b2a_c0 = vec4<u32>(0u); var b2a_c1 = vec4<u32>(0u);
    var b2b_c0 = vec4<u32>(0u); var b2b_c1 = vec4<u32>(0u);
    var b2c_c0 = vec4<u32>(0u); var b2c_c1 = vec4<u32>(0u);

    let n_cp = r0_params.n_chunk_pairs;
    for (var cp: u32 = 0u; cp < n_cp; cp = cp + 1u) {
        let j = cp * 16u + t;
        var p0 = vec2<u32>(0u, 0u);
        var p1 = vec2<u32>(0u, 0u);
        var p2 = vec2<u32>(0u, 0u);
        if (p_ok) {
            let j1 = along_x(j, 1u);
            let j2 = along_x(j, 2u);
            let u0a = r0_load_u16(base0, j);
            let u1a = r0_load_u16(base0, j1);
            let u2a = r0_load_u16(base0, j2);
            let du0 = u0a ^ r0_load_u16(base1, j);
            let du1 = u1a ^ r0_load_u16(base1, j1);
            let du2 = u2a ^ r0_load_u16(base1, j2);
            let e1a = r0_rmfe_emb(u1a); let e2a = r0_rmfe_emb(u2a);
            let ed1 = r0_rmfe_emb(du1); let ed2 = r0_rmfe_emb(du2);
            p0 = r0_lin_eval(u0a ^ u2a) ^ clmul24(e1a, e2a);
            p1 = r0_lin_eval(du0 ^ du2) ^ clmul24(e1a, ed2) ^ clmul24(ed1, e2a);
            p2 = clmul24(ed1, ed2);
        }
        st0_lo[st_base + t] = p0.x; st0_hi[st_base + t] = p0.y;
        st1_lo[st_base + t] = p1.x; st1_hi[st_base + t] = p1.y;
        st2_lo[st_base + t] = p2.x; st2_hi[st_base + t] = p2.y;

        let lut_off = cp * 512u;
        let e0 = r0_lam_m4ri[lut_off + tid];
        let e1 = r0_lam_m4ri[lut_off + 256u + tid];
        lut_c0[tid]        = e0.c0; lut_c1[tid]        = e0.c1;
        lut_c0[256u + tid] = e1.c0; lut_c1[256u + tid] = e1.c1;
        workgroupBarrier();

        // 192 threads transpose all 16 packs x 2 chunks x 6 buffers via 8x32 butterfly!
        if (tid < 192u) {
            transpose_st_buf(tid >> 5u, (tid & 31u) * 8u);
        }
        workgroupBarrier();

        {
            let wl0 = st0_lo[st_base + row]; let wl1 = st0_lo[st_base + 8u + row];
            let wh0 = st0_hi[st_base + row]; let wh1 = st0_hi[st_base + 8u + row];
            b0a_c0 ^= lut_c0[(wl0 >> sh0) & 255u] ^ lut_c0[256u + ((wl1 >> sh0) & 255u)];
            b0a_c1 ^= lut_c1[(wl0 >> sh0) & 255u] ^ lut_c1[256u + ((wl1 >> sh0) & 255u)];
            b0b_c0 ^= lut_c0[(wl0 >> sh1) & 255u] ^ lut_c0[256u + ((wl1 >> sh1) & 255u)];
            b0b_c1 ^= lut_c1[(wl0 >> sh1) & 255u] ^ lut_c1[256u + ((wl1 >> sh1) & 255u)];
            b0c_c0 ^= lut_c0[(wh0 >> sh0) & 255u] ^ lut_c0[256u + ((wh1 >> sh0) & 255u)];
            b0c_c1 ^= lut_c1[(wh0 >> sh0) & 255u] ^ lut_c1[256u + ((wh1 >> sh0) & 255u)];
        }
        {
            let wl0 = st1_lo[st_base + row]; let wl1 = st1_lo[st_base + 8u + row];
            let wh0 = st1_hi[st_base + row]; let wh1 = st1_hi[st_base + 8u + row];
            b1a_c0 ^= lut_c0[(wl0 >> sh0) & 255u] ^ lut_c0[256u + ((wl1 >> sh0) & 255u)];
            b1a_c1 ^= lut_c1[(wl0 >> sh0) & 255u] ^ lut_c1[256u + ((wl1 >> sh0) & 255u)];
            b1b_c0 ^= lut_c0[(wl0 >> sh1) & 255u] ^ lut_c0[256u + ((wl1 >> sh1) & 255u)];
            b1b_c1 ^= lut_c1[(wl0 >> sh1) & 255u] ^ lut_c1[256u + ((wl1 >> sh1) & 255u)];
            b1c_c0 ^= lut_c0[(wh0 >> sh0) & 255u] ^ lut_c0[256u + ((wh1 >> sh0) & 255u)];
            b1c_c1 ^= lut_c1[(wh0 >> sh0) & 255u] ^ lut_c1[256u + ((wh1 >> sh0) & 255u)];
        }
        {
            let wl0 = st2_lo[st_base + row]; let wl1 = st2_lo[st_base + 8u + row];
            let wh0 = st2_hi[st_base + row]; let wh1 = st2_hi[st_base + 8u + row];
            b2a_c0 ^= lut_c0[(wl0 >> sh0) & 255u] ^ lut_c0[256u + ((wl1 >> sh0) & 255u)];
            b2a_c1 ^= lut_c1[(wl0 >> sh0) & 255u] ^ lut_c1[256u + ((wl1 >> sh0) & 255u)];
            b2b_c0 ^= lut_c0[(wl0 >> sh1) & 255u] ^ lut_c0[256u + ((wl1 >> sh1) & 255u)];
            b2b_c1 ^= lut_c1[(wl0 >> sh1) & 255u] ^ lut_c1[256u + ((wl1 >> sh1) & 255u)];
            b2c_c0 ^= lut_c0[(wh0 >> sh0) & 255u] ^ lut_c0[256u + ((wh1 >> sh0) & 255u)];
            b2c_c1 ^= lut_c1[(wh0 >> sh0) & 255u] ^ lut_c1[256u + ((wh1 >> sh0) & 255u)];
        }
        workgroupBarrier();
    }

    var g0_a = e256_zero(); var g0_b = e256_zero(); var g0_c = e256_zero();
    var gx_a = e256_zero(); var gx_b = e256_zero(); var gx_c = e256_zero();
    var gx1_a = e256_zero(); var gx1_b = e256_zero(); var gx1_c = e256_zero();

    if (p_ok) {
        let mode = r0_params.mode;
        let ba0 = E256(b0a_c0, b0a_c1); let ba1 = E256(b1a_c0, b1a_c1); let ba2 = E256(b2a_c0, b2a_c1);
        let cxa = e256_add(e256_add(ba0, e256_times_x(ba1)), e256_times_x2(ba2));
        let cx1a = e256_add(e256_add(cxa, ba1), ba2);

        let bb0 = E256(b0b_c0, b0b_c1); let bb1 = E256(b1b_c0, b1b_c1); let bb2 = E256(b2b_c0, b2b_c1);
        let cxb = e256_add(e256_add(bb0, e256_times_x(bb1)), e256_times_x2(bb2));
        let cx1b = e256_add(e256_add(cxb, bb1), bb2);

        let bc0 = E256(b0c_c0, b0c_c1); let bc1 = E256(b1c_c0, b1c_c1); let bc2 = E256(b2c_c0, b2c_c1);
        let cxc = e256_add(e256_add(bc0, e256_times_x(bc1)), e256_times_x2(bc2));
        let cx1c = e256_add(e256_add(cxc, bc1), bc2);

        if (mode == 0u) {
            let e0 = r0_eq_hp[p_idx]; let e1 = r0_eq_hp[p_idx + n_packs];
            let de = e256_add(e0, e1); let ex = e256_add(e0, e256_times_x(de)); let ex1 = e256_add(ex, de);
            g0_a = e256_mul(e0, ba0); gx_a = e256_mul(ex, cxa); gx1_a = e256_mul(ex1, cx1a);
            g0_b = e256_mul(e0, bb0); gx_b = e256_mul(ex, cxb); gx1_b = e256_mul(ex1, cx1b);
            if (t < 15u) { g0_c = e256_mul(e0, bc0); gx_c = e256_mul(ex, cxc); gx1_c = e256_mul(ex1, cx1c); }
        } else if (mode == 1u) {
            let ep = r0_eq_hp[p_idx];
            g0_a = e256_mul(ep, ba0); gx_a = e256_mul(ep, e256_add(cxa, e256_times_x(cxa))); gx1_a = e256_mul(ep, e256_times_x(cx1a));
            g0_b = e256_mul(ep, bb0); gx_b = e256_mul(ep, e256_add(cxb, e256_times_x(cxb))); gx1_b = e256_mul(ep, e256_times_x(cx1b));
            if (t < 15u) {
                g0_c = e256_mul(ep, bc0); gx_c = e256_mul(ep, e256_add(cxc, e256_times_x(cxc))); gx1_c = e256_mul(ep, e256_times_x(cx1c));
            }
        } else {
            let ep = r0_eq_hp[p_idx];
            gx_a = e256_mul(ep, e256_times_x(cxa)); gx1_a = e256_mul(ep, e256_add(cx1a, e256_times_x(cx1a)));
            gx_b = e256_mul(ep, e256_times_x(cxb)); gx1_b = e256_mul(ep, e256_add(cx1b, e256_times_x(cx1b)));
            if (t < 15u) {
                gx_c = e256_mul(ep, e256_times_x(cxc)); gx1_c = e256_mul(ep, e256_add(cx1c, e256_times_x(cx1c)));
            }
        }
    }

    // Reduce 16 packs in LDS -> r0_partials[wid.x * 141 + ...] (5 passes of 2x16 = 32 degs each)
    let out_base = wid.x * 141u;
    let slot0 = p_loc * 16u + t;
    let slot1 = 256u + slot0;

    // g0 (a, b)
    lut_c0[slot0] = g0_a.c0; lut_c1[slot0] = g0_a.c1; lut_c0[slot1] = g0_b.c0; lut_c1[slot1] = g0_b.c1;
    workgroupBarrier();
    if (tid < 16u) {
        var x0 = vec4<u32>(0u); var x1 = vec4<u32>(0u); var y0 = vec4<u32>(0u); var y1 = vec4<u32>(0u);
        for (var p: u32 = 0u; p < 16u; p = p + 1u) {
            x0 ^= lut_c0[p * 16u + tid]; x1 ^= lut_c1[p * 16u + tid];
            y0 ^= lut_c0[256u + p * 16u + tid]; y1 ^= lut_c1[256u + p * 16u + tid];
        }
        r0_partials[out_base + tid] = E256(x0, x1);
        r0_partials[out_base + 16u + tid] = E256(y0, y1);
    }
    workgroupBarrier();

    // g0 (c) + gx (a)
    lut_c0[slot0] = g0_c.c0; lut_c1[slot0] = g0_c.c1; lut_c0[slot1] = gx_a.c0; lut_c1[slot1] = gx_a.c1;
    workgroupBarrier();
    if (tid < 16u) {
        var x0 = vec4<u32>(0u); var x1 = vec4<u32>(0u); var y0 = vec4<u32>(0u); var y1 = vec4<u32>(0u);
        for (var p: u32 = 0u; p < 16u; p = p + 1u) {
            x0 ^= lut_c0[p * 16u + tid]; x1 ^= lut_c1[p * 16u + tid];
            y0 ^= lut_c0[256u + p * 16u + tid]; y1 ^= lut_c1[256u + p * 16u + tid];
        }
        if (tid < 15u) { r0_partials[out_base + 32u + tid] = E256(x0, x1); }
        r0_partials[out_base + 47u + tid] = E256(y0, y1);
    }
    workgroupBarrier();

    // gx (b, c)
    lut_c0[slot0] = gx_b.c0; lut_c1[slot0] = gx_b.c1; lut_c0[slot1] = gx_c.c0; lut_c1[slot1] = gx_c.c1;
    workgroupBarrier();
    if (tid < 16u) {
        var x0 = vec4<u32>(0u); var x1 = vec4<u32>(0u); var y0 = vec4<u32>(0u); var y1 = vec4<u32>(0u);
        for (var p: u32 = 0u; p < 16u; p = p + 1u) {
            x0 ^= lut_c0[p * 16u + tid]; x1 ^= lut_c1[p * 16u + tid];
            y0 ^= lut_c0[256u + p * 16u + tid]; y1 ^= lut_c1[256u + p * 16u + tid];
        }
        r0_partials[out_base + 63u + tid] = E256(x0, x1);
        if (tid < 15u) { r0_partials[out_base + 79u + tid] = E256(y0, y1); }
    }
    workgroupBarrier();

    // gx1 (a, b)
    lut_c0[slot0] = gx1_a.c0; lut_c1[slot0] = gx1_a.c1; lut_c0[slot1] = gx1_b.c0; lut_c1[slot1] = gx1_b.c1;
    workgroupBarrier();
    if (tid < 16u) {
        var x0 = vec4<u32>(0u); var x1 = vec4<u32>(0u); var y0 = vec4<u32>(0u); var y1 = vec4<u32>(0u);
        for (var p: u32 = 0u; p < 16u; p = p + 1u) {
            x0 ^= lut_c0[p * 16u + tid]; x1 ^= lut_c1[p * 16u + tid];
            y0 ^= lut_c0[256u + p * 16u + tid]; y1 ^= lut_c1[256u + p * 16u + tid];
        }
        r0_partials[out_base + 94u + tid] = E256(x0, x1);
        r0_partials[out_base + 110u + tid] = E256(y0, y1);
    }
    workgroupBarrier();

    // gx1 (c)
    lut_c0[slot0] = gx1_c.c0; lut_c1[slot0] = gx1_c.c1;
    workgroupBarrier();
    if (tid < 15u) {
        var x0 = vec4<u32>(0u); var x1 = vec4<u32>(0u);
        for (var p: u32 = 0u; p < 16u; p = p + 1u) {
            x0 ^= lut_c0[p * 16u + tid]; x1 ^= lut_c1[p * 16u + tid];
        }
        r0_partials[out_base + 126u + tid] = E256(x0, x1);
    }
}

// =============================================================================
// Entry 3: `gkr_round1_sc_quad` — ZERO-E256-mul Round-1 Quadratic Terms (Q00, Q11, Q01)
// =============================================================================
// Eliminates 50% of ALL E256 pack sumcheck work directly from u16 packs!
// mode == 0: Q00 = B_0(t)*C_0(t)  (weighted by c0_bar^2 on CPU)
// mode == 1: Q11 = B_1(t)*C_1(t)  (weighted by c0^2 on CPU)
// mode == 2: Q01 = B_0(t)*C_1(t) ^ B_1(t)*C_0(t) (weighted by c0_bar*c0 on CPU)

struct Round1Params {
    layer_u32_offset: u32,
    n_packs: u32,  // 2 * h
    h: u32,        // n_packs / 2
    mode: u32,
}

@group(0) @binding(0) var<uniform> r1_params: Round1Params;
@group(0) @binding(1) var<storage, read> r1_packs: array<u32>;
@group(0) @binding(2) var<storage, read> r1_lam_m4ri: array<E256>;
@group(0) @binding(3) var<storage, read> r1_eq_cur: array<E256>; // 2 * h
@group(0) @binding(4) var<storage, read> r1_rmfe: array<u32>;
@group(0) @binding(5) var<storage, read_write> r1_partials: array<E256>; // n_wg * 141

fn r1_load_u16(hp_u32_base: u32, j: u32) -> u32 {
    let w = r1_packs[hp_u32_base + (j >> 1u)];
    return (w >> ((j & 1u) * 16u)) & 0xffffu;
}
fn r1_rmfe_emb(u: u32) -> u32 { return lds_emb_lo[u & 255u] ^ lds_emb_hi[u >> 8u]; }

@compute @workgroup_size(256)
fn gkr_round1_sc_quad(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    lds_emb_lo[tid] = r1_rmfe[tid];
    lds_emb_hi[tid] = r1_rmfe[256u + tid];
    workgroupBarrier();

    // 16 pairs/WG (2x less lam_m4ri L2 traffic, ZERO divergence, 98% thread utilization!)
    let p_loc = tid >> 4u;
    let t = tid & 15u;
    let p_idx = wid.x * 16u + p_loc;
    let h = r1_params.h;
    let n_packs = r1_params.n_packs;
    let p_ok = p_idx < h;
    let mode = r1_params.mode;

    let base00 = r1_params.layer_u32_offset + p_idx * 800u;
    let base10 = r1_params.layer_u32_offset + (p_idx + h) * 800u;
    let base01 = r1_params.layer_u32_offset + (p_idx + n_packs) * 800u;
    let base11 = r1_params.layer_u32_offset + (p_idx + n_packs + h) * 800u;

    let st_base = p_loc * 16u;
    let row = t & 7u;
    let sh0 = (t >> 3u) * 8u;
    let sh1 = sh0 + 16u;

    var b0a_c0 = vec4<u32>(0u); var b0a_c1 = vec4<u32>(0u);
    var b0b_c0 = vec4<u32>(0u); var b0b_c1 = vec4<u32>(0u);
    var b0c_c0 = vec4<u32>(0u); var b0c_c1 = vec4<u32>(0u);

    var b1a_c0 = vec4<u32>(0u); var b1a_c1 = vec4<u32>(0u);
    var b1b_c0 = vec4<u32>(0u); var b1b_c1 = vec4<u32>(0u);
    var b1c_c0 = vec4<u32>(0u); var b1c_c1 = vec4<u32>(0u);

    var b2a_c0 = vec4<u32>(0u); var b2a_c1 = vec4<u32>(0u);
    var b2b_c0 = vec4<u32>(0u); var b2b_c1 = vec4<u32>(0u);
    var b2c_c0 = vec4<u32>(0u); var b2c_c1 = vec4<u32>(0u);

    for (var cp: u32 = 0u; cp < 100u; cp = cp + 1u) {
        let j = cp * 16u + t;
        var q0 = vec2<u32>(0u, 0u);
        var q1 = vec2<u32>(0u, 0u);
        var q2 = vec2<u32>(0u, 0u);
        if (p_ok) {
            let j1 = along_x(j, 1u);
            let j2 = along_x(j, 2u);
            if (mode < 2u) {
                let ba = select(base00, base01, mode == 1u);
                let bb = select(base10, base11, mode == 1u);
                let b0 = r1_load_u16(ba, j1);
                let c0 = r1_load_u16(ba, j2);
                let db = b0 ^ r1_load_u16(bb, j1);
                let dc = c0 ^ r1_load_u16(bb, j2);
                let eb0 = r1_rmfe_emb(b0); let ec0 = r1_rmfe_emb(c0);
                let edb = r1_rmfe_emb(db); let edc = r1_rmfe_emb(dc);
                q0 = clmul24(eb0, ec0);
                q1 = clmul24(eb0, edc) ^ clmul24(edb, ec0);
                q2 = clmul24(edb, edc);
            } else {
                let b00 = r1_rmfe_emb(r1_load_u16(base00, j1));
                let c00 = r1_rmfe_emb(r1_load_u16(base00, j2));
                let db0 = b00 ^ r1_rmfe_emb(r1_load_u16(base10, j1));
                let dc0 = c00 ^ r1_rmfe_emb(r1_load_u16(base10, j2));
                let b01 = r1_rmfe_emb(r1_load_u16(base01, j1));
                let c01 = r1_rmfe_emb(r1_load_u16(base01, j2));
                let db1 = b01 ^ r1_rmfe_emb(r1_load_u16(base11, j1));
                let dc1 = c01 ^ r1_rmfe_emb(r1_load_u16(base11, j2));
                q0 = clmul24(b00, c01) ^ clmul24(b01, c00);
                q1 = clmul24(b00, dc1) ^ clmul24(db0, c01) ^ clmul24(b01, dc0) ^ clmul24(db1, c00);
                q2 = clmul24(db0, dc1) ^ clmul24(db1, dc0);
            }
        }
        st0_lo[st_base + t] = q0.x; st0_hi[st_base + t] = q0.y;
        st1_lo[st_base + t] = q1.x; st1_hi[st_base + t] = q1.y;
        st2_lo[st_base + t] = q2.x; st2_hi[st_base + t] = q2.y;

        let lut_off = cp * 512u;
        let e0 = r1_lam_m4ri[lut_off + tid];
        let e1 = r1_lam_m4ri[lut_off + 256u + tid];
        lut_c0[tid]        = e0.c0; lut_c1[tid]        = e0.c1;
        lut_c0[256u + tid] = e1.c0; lut_c1[256u + tid] = e1.c1;
        workgroupBarrier();

        if (tid < 192u) {
            transpose_st_buf(tid >> 5u, (tid & 31u) * 8u);
        }
        workgroupBarrier();

        {
            let wl0 = st0_lo[st_base + row]; let wl1 = st0_lo[st_base + 8u + row];
            let wh0 = st0_hi[st_base + row]; let wh1 = st0_hi[st_base + 8u + row];
            b0a_c0 ^= lut_c0[(wl0 >> sh0) & 255u] ^ lut_c0[256u + ((wl1 >> sh0) & 255u)];
            b0a_c1 ^= lut_c1[(wl0 >> sh0) & 255u] ^ lut_c1[256u + ((wl1 >> sh0) & 255u)];
            b0b_c0 ^= lut_c0[(wl0 >> sh1) & 255u] ^ lut_c0[256u + ((wl1 >> sh1) & 255u)];
            b0b_c1 ^= lut_c1[(wl0 >> sh1) & 255u] ^ lut_c1[256u + ((wl1 >> sh1) & 255u)];
            b0c_c0 ^= lut_c0[(wh0 >> sh0) & 255u] ^ lut_c0[256u + ((wh1 >> sh0) & 255u)];
            b0c_c1 ^= lut_c1[(wh0 >> sh0) & 255u] ^ lut_c1[256u + ((wh1 >> sh0) & 255u)];
        }
        {
            let wl0 = st1_lo[st_base + row]; let wl1 = st1_lo[st_base + 8u + row];
            let wh0 = st1_hi[st_base + row]; let wh1 = st1_hi[st_base + 8u + row];
            b1a_c0 ^= lut_c0[(wl0 >> sh0) & 255u] ^ lut_c0[256u + ((wl1 >> sh0) & 255u)];
            b1a_c1 ^= lut_c1[(wl0 >> sh0) & 255u] ^ lut_c1[256u + ((wl1 >> sh0) & 255u)];
            b1b_c0 ^= lut_c0[(wl0 >> sh1) & 255u] ^ lut_c0[256u + ((wl1 >> sh1) & 255u)];
            b1b_c1 ^= lut_c1[(wl0 >> sh1) & 255u] ^ lut_c1[256u + ((wl1 >> sh1) & 255u)];
            b1c_c0 ^= lut_c0[(wh0 >> sh0) & 255u] ^ lut_c0[256u + ((wh1 >> sh0) & 255u)];
            b1c_c1 ^= lut_c1[(wh0 >> sh0) & 255u] ^ lut_c1[256u + ((wh1 >> sh0) & 255u)];
        }
        {
            let wl0 = st2_lo[st_base + row]; let wl1 = st2_lo[st_base + 8u + row];
            let wh0 = st2_hi[st_base + row]; let wh1 = st2_hi[st_base + 8u + row];
            b2a_c0 ^= lut_c0[(wl0 >> sh0) & 255u] ^ lut_c0[256u + ((wl1 >> sh0) & 255u)];
            b2a_c1 ^= lut_c1[(wl0 >> sh0) & 255u] ^ lut_c1[256u + ((wl1 >> sh0) & 255u)];
            b2b_c0 ^= lut_c0[(wl0 >> sh1) & 255u] ^ lut_c0[256u + ((wl1 >> sh1) & 255u)];
            b2b_c1 ^= lut_c1[(wl0 >> sh1) & 255u] ^ lut_c1[256u + ((wl1 >> sh1) & 255u)];
            b2c_c0 ^= lut_c0[(wh0 >> sh0) & 255u] ^ lut_c0[256u + ((wh1 >> sh0) & 255u)];
            b2c_c1 ^= lut_c1[(wh0 >> sh0) & 255u] ^ lut_c1[256u + ((wh1 >> sh0) & 255u)];
        }
        workgroupBarrier();
    }

    var g0_a = e256_zero(); var g0_b = e256_zero(); var g0_c = e256_zero();
    var gx_a = e256_zero(); var gx_b = e256_zero(); var gx_c = e256_zero();
    var gx1_a = e256_zero(); var gx1_b = e256_zero(); var gx1_c = e256_zero();

    if (p_ok) {
        let e0 = r1_eq_cur[p_idx]; let e1 = r1_eq_cur[p_idx + h];
        let de = e256_add(e0, e1); let ex = e256_add(e0, e256_times_x(de)); let ex1 = e256_add(ex, de);

        let ba0 = E256(b0a_c0, b0a_c1); let ba1 = E256(b1a_c0, b1a_c1); let ba2 = E256(b2a_c0, b2a_c1);
        let cxa = e256_add(e256_add(ba0, e256_times_x(ba1)), e256_times_x2(ba2));
        let cx1a = e256_add(e256_add(cxa, ba1), ba2);
        g0_a = e256_mul(e0, ba0); gx_a = e256_mul(ex, cxa); gx1_a = e256_mul(ex1, cx1a);

        let bb0 = E256(b0b_c0, b0b_c1); let bb1 = E256(b1b_c0, b1b_c1); let bb2 = E256(b2b_c0, b2b_c1);
        let cxb = e256_add(e256_add(bb0, e256_times_x(bb1)), e256_times_x2(bb2));
        let cx1b = e256_add(e256_add(cxb, bb1), bb2);
        g0_b = e256_mul(e0, bb0); gx_b = e256_mul(ex, cxb); gx1_b = e256_mul(ex1, cx1b);

        if (t < 15u) {
            let bc0 = E256(b0c_c0, b0c_c1); let bc1 = E256(b1c_c0, b1c_c1); let bc2 = E256(b2c_c0, b2c_c1);
            let cxc = e256_add(e256_add(bc0, e256_times_x(bc1)), e256_times_x2(bc2));
            let cx1c = e256_add(e256_add(cxc, bc1), bc2);
            g0_c = e256_mul(e0, bc0); gx_c = e256_mul(ex, cxc); gx1_c = e256_mul(ex1, cx1c);
        }
    }

    let out_base = wid.x * 141u;
    let slot0 = p_loc * 16u + t;
    let slot1 = 256u + slot0;

    lut_c0[slot0] = g0_a.c0; lut_c1[slot0] = g0_a.c1; lut_c0[slot1] = g0_b.c0; lut_c1[slot1] = g0_b.c1;
    workgroupBarrier();
    if (tid < 16u) {
        var x0 = vec4<u32>(0u); var x1 = vec4<u32>(0u); var y0 = vec4<u32>(0u); var y1 = vec4<u32>(0u);
        for (var p: u32 = 0u; p < 16u; p = p + 1u) {
            x0 ^= lut_c0[p * 16u + tid]; x1 ^= lut_c1[p * 16u + tid];
            y0 ^= lut_c0[256u + p * 16u + tid]; y1 ^= lut_c1[256u + p * 16u + tid];
        }
        r1_partials[out_base + tid] = E256(x0, x1);
        r1_partials[out_base + 16u + tid] = E256(y0, y1);
    }
    workgroupBarrier();

    lut_c0[slot0] = g0_c.c0; lut_c1[slot0] = g0_c.c1; lut_c0[slot1] = gx_a.c0; lut_c1[slot1] = gx_a.c1;
    workgroupBarrier();
    if (tid < 16u) {
        var x0 = vec4<u32>(0u); var x1 = vec4<u32>(0u); var y0 = vec4<u32>(0u); var y1 = vec4<u32>(0u);
        for (var p: u32 = 0u; p < 16u; p = p + 1u) {
            x0 ^= lut_c0[p * 16u + tid]; x1 ^= lut_c1[p * 16u + tid];
            y0 ^= lut_c0[256u + p * 16u + tid]; y1 ^= lut_c1[256u + p * 16u + tid];
        }
        if (tid < 15u) { r1_partials[out_base + 32u + tid] = E256(x0, x1); }
        r1_partials[out_base + 47u + tid] = E256(y0, y1);
    }
    workgroupBarrier();

    lut_c0[slot0] = gx_b.c0; lut_c1[slot0] = gx_b.c1; lut_c0[slot1] = gx_c.c0; lut_c1[slot1] = gx_c.c1;
    workgroupBarrier();
    if (tid < 16u) {
        var x0 = vec4<u32>(0u); var x1 = vec4<u32>(0u); var y0 = vec4<u32>(0u); var y1 = vec4<u32>(0u);
        for (var p: u32 = 0u; p < 16u; p = p + 1u) {
            x0 ^= lut_c0[p * 16u + tid]; x1 ^= lut_c1[p * 16u + tid];
            y0 ^= lut_c0[256u + p * 16u + tid]; y1 ^= lut_c1[256u + p * 16u + tid];
        }
        r1_partials[out_base + 63u + tid] = E256(x0, x1);
        if (tid < 15u) { r1_partials[out_base + 79u + tid] = E256(y0, y1); }
    }
    workgroupBarrier();

    lut_c0[slot0] = gx1_a.c0; lut_c1[slot0] = gx1_a.c1; lut_c0[slot1] = gx1_b.c0; lut_c1[slot1] = gx1_b.c1;
    workgroupBarrier();
    if (tid < 16u) {
        var x0 = vec4<u32>(0u); var x1 = vec4<u32>(0u); var y0 = vec4<u32>(0u); var y1 = vec4<u32>(0u);
        for (var p: u32 = 0u; p < 16u; p = p + 1u) {
            x0 ^= lut_c0[p * 16u + tid]; x1 ^= lut_c1[p * 16u + tid];
            y0 ^= lut_c0[256u + p * 16u + tid]; y1 ^= lut_c1[256u + p * 16u + tid];
        }
        r1_partials[out_base + 94u + tid] = E256(x0, x1);
        r1_partials[out_base + 110u + tid] = E256(y0, y1);
    }
    workgroupBarrier();

    lut_c0[slot0] = gx1_c.c0; lut_c1[slot0] = gx1_c.c1;
    workgroupBarrier();
    if (tid < 15u) {
        var x0 = vec4<u32>(0u); var x1 = vec4<u32>(0u);
        for (var p: u32 = 0u; p < 16u; p = p + 1u) {
            x0 ^= lut_c0[p * 16u + tid]; x1 ^= lut_c1[p * 16u + tid];
        }
        r1_partials[out_base + 126u + tid] = E256(x0, x1);
    }
}

// =============================================================================
// Entry 4: `gkr_round1_sc_lin` — ZERO-clmul 16-bit M4RI-8 Round-1 Linear Terms
// =============================================================================
// Computes BOTH seg=0 and seg=1 linear terms (16 bits each x 3 evals = 96 E256s/WG) in ONE pass!
// Packs `l0 | (dl << 16)` into 32-bit `stage_lo` (seg=0) and `stage_hi` (seg=1) -> 8x32 butterfly!

@compute @workgroup_size(256)
fn gkr_round1_sc_lin(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let p_loc = tid >> 4u; // 0..15 (16 pairs/WG!)
    let t = tid & 15u;     // 0..15 (bit i in 0..15)
    let p_idx = wid.x * 16u + p_loc;
    let h = r1_params.h;
    let n_packs = r1_params.n_packs;
    let p_ok = p_idx < h;

    let base00 = r1_params.layer_u32_offset + p_idx * 800u;
    let base10 = r1_params.layer_u32_offset + (p_idx + h) * 800u;
    let base01 = r1_params.layer_u32_offset + (p_idx + n_packs) * 800u;
    let base11 = r1_params.layer_u32_offset + (p_idx + n_packs + h) * 800u;

    let stage_base = p_loc * 16u;
    let row = t & 7u;
    let sh0 = (t >> 3u) * 8u;
    let sh1 = sh0 + 16u;

    var s0_0_c0 = vec4<u32>(0u); var s0_0_c1 = vec4<u32>(0u);
    var s0_d_c0 = vec4<u32>(0u); var s0_d_c1 = vec4<u32>(0u);
    var s1_0_c0 = vec4<u32>(0u); var s1_0_c1 = vec4<u32>(0u);
    var s1_d_c0 = vec4<u32>(0u); var s1_d_c1 = vec4<u32>(0u);

    for (var cp: u32 = 0u; cp < 100u; cp = cp + 1u) {
        let j = cp * 16u + t;
        var w0 = 0u; var w1 = 0u;
        if (p_ok) {
            let j2 = along_x(j, 2u);
            let a00 = r1_load_u16(base00, j) ^ r1_load_u16(base00, j2);
            let a10 = r1_load_u16(base10, j) ^ r1_load_u16(base10, j2);
            let a01 = r1_load_u16(base01, j) ^ r1_load_u16(base01, j2);
            let a11 = r1_load_u16(base11, j) ^ r1_load_u16(base11, j2);
            w0 = a00 | ((a00 ^ a10) << 16u);
            w1 = a01 | ((a01 ^ a11) << 16u);
        }
        stage_lo[stage_base + t] = w0;
        stage_hi[stage_base + t] = w1;

        let lut_off = cp * 512u;
        let e0 = r1_lam_m4ri[lut_off + tid];
        let e1 = r1_lam_m4ri[lut_off + 256u + tid];
        lut_c0[tid]        = e0.c0; lut_c1[tid]        = e0.c1;
        lut_c0[256u + tid] = e1.c0; lut_c1[256u + tid] = e1.c1;
        workgroupBarrier();

        // Transpose BOTH stage_lo and stage_hi (full 32 bits!) using 64 threads
        if (tid < 32u) {
            transpose_stage_lo(tid * 8u);
        } else if (tid < 64u) {
            let b = (tid - 32u) * 8u;
            var x0 = stage_hi[b + 0u]; var x1 = stage_hi[b + 1u]; var x2 = stage_hi[b + 2u]; var x3 = stage_hi[b + 3u];
            var x4 = stage_hi[b + 4u]; var x5 = stage_hi[b + 5u]; var x6 = stage_hi[b + 6u]; var x7 = stage_hi[b + 7u];
            var tmp: u32;
            tmp = ((x0 >> 1u) ^ x1) & 0x55555555u; x1 ^= tmp; x0 ^= (tmp << 1u);
            tmp = ((x2 >> 1u) ^ x3) & 0x55555555u; x3 ^= tmp; x2 ^= (tmp << 1u);
            tmp = ((x4 >> 1u) ^ x5) & 0x55555555u; x5 ^= tmp; x4 ^= (tmp << 1u);
            tmp = ((x6 >> 1u) ^ x7) & 0x55555555u; x7 ^= tmp; x6 ^= (tmp << 1u);
            tmp = ((x0 >> 2u) ^ x2) & 0x33333333u; x2 ^= tmp; x0 ^= (tmp << 2u);
            tmp = ((x1 >> 2u) ^ x3) & 0x33333333u; x3 ^= tmp; x1 ^= (tmp << 2u);
            tmp = ((x4 >> 2u) ^ x6) & 0x33333333u; x6 ^= tmp; x4 ^= (tmp << 2u);
            tmp = ((x5 >> 2u) ^ x7) & 0x33333333u; x7 ^= tmp; x5 ^= (tmp << 2u);
            tmp = ((x0 >> 4u) ^ x4) & 0x0f0f0f0fu; x4 ^= tmp; x0 ^= (tmp << 4u);
            tmp = ((x1 >> 4u) ^ x5) & 0x0f0f0f0fu; x5 ^= tmp; x1 ^= (tmp << 4u);
            tmp = ((x2 >> 4u) ^ x6) & 0x0f0f0f0fu; x6 ^= tmp; x2 ^= (tmp << 4u);
            tmp = ((x3 >> 4u) ^ x7) & 0x0f0f0f0fu; x7 ^= tmp; x3 ^= (tmp << 4u);
            stage_hi[b + 0u] = x0; stage_hi[b + 1u] = x1; stage_hi[b + 2u] = x2; stage_hi[b + 3u] = x3;
            stage_hi[b + 4u] = x4; stage_hi[b + 5u] = x5; stage_hi[b + 6u] = x6; stage_hi[b + 7u] = x7;
        }
        workgroupBarrier();

        let u0a = stage_lo[stage_base + row]; let u0b = stage_lo[stage_base + 8u + row];
        let u1a = stage_hi[stage_base + row]; let u1b = stage_hi[stage_base + 8u + row];

        let m00a = (u0a >> sh0) & 255u; let m00b = 256u + ((u0b >> sh0) & 255u);
        let m0da = (u0a >> sh1) & 255u; let m0db = 256u + ((u0b >> sh1) & 255u);
        let m10a = (u1a >> sh0) & 255u; let m10b = 256u + ((u1b >> sh0) & 255u);
        let m1da = (u1a >> sh1) & 255u; let m1db = 256u + ((u1b >> sh1) & 255u);

        s0_0_c0 ^= lut_c0[m00a] ^ lut_c0[m00b]; s0_0_c1 ^= lut_c1[m00a] ^ lut_c1[m00b];
        s0_d_c0 ^= lut_c0[m0da] ^ lut_c0[m0db]; s0_d_c1 ^= lut_c1[m0da] ^ lut_c1[m0db];
        s1_0_c0 ^= lut_c0[m10a] ^ lut_c0[m10b]; s1_0_c1 ^= lut_c1[m10a] ^ lut_c1[m10b];
        s1_d_c0 ^= lut_c0[m1da] ^ lut_c0[m1db]; s1_d_c1 ^= lut_c1[m1da] ^ lut_c1[m1db];
        workgroupBarrier();
    }

    var o0 = e256_zero(); var o1 = e256_zero(); var o2 = e256_zero();
    var o3 = e256_zero(); var o4 = e256_zero(); var o5 = e256_zero();
    if (p_ok) {
        let e0 = r1_eq_cur[p_idx];
        let e1 = r1_eq_cur[p_idx + h];
        let de = e256_add(e0, e1);
        let ex = e256_add(e0, e256_times_x(de));
        let ex1 = e256_add(ex, de);

        let v00 = E256(s0_0_c0, s0_0_c1); let v0d = E256(s0_d_c0, s0_d_c1);
        let v0x = e256_add(v00, e256_times_x(v0d));
        let v0x1 = e256_add(v0x, v0d);
        o0 = e256_mul(e0, v00); o1 = e256_mul(ex, v0x); o2 = e256_mul(ex1, v0x1);

        let v10 = E256(s1_0_c0, s1_0_c1); let v1d = E256(s1_d_c0, s1_d_c1);
        let v1x = e256_add(v10, e256_times_x(v1d));
        let v1x1 = e256_add(v1x, v1d);
        o3 = e256_mul(e0, v10); o4 = e256_mul(ex, v1x); o5 = e256_mul(ex1, v1x1);
    }

    // Reduce 6 arrays of 16 E256s -> 96 outputs/WG in 3 passes using 512-slot lut_c0/c1
    let out_base = wid.x * 96u;
    lut_c0[p_loc * 16u + t] = o0.c0; lut_c1[p_loc * 16u + t] = o0.c1;
    lut_c0[256u + p_loc * 16u + t] = o1.c0; lut_c1[256u + p_loc * 16u + t] = o1.c1;
    workgroupBarrier();
    if (tid < 16u) {
        var a0 = vec4<u32>(0u); var a1 = vec4<u32>(0u); var b0 = vec4<u32>(0u); var b1 = vec4<u32>(0u);
        for (var p: u32 = 0u; p < 16u; p = p + 1u) {
            a0 ^= lut_c0[p * 16u + tid]; a1 ^= lut_c1[p * 16u + tid];
            b0 ^= lut_c0[256u + p * 16u + tid]; b1 ^= lut_c1[256u + p * 16u + tid];
        }
        r1_partials[out_base + 0u + tid] = E256(a0, a1);
        r1_partials[out_base + 16u + tid] = E256(b0, b1);
    }
    workgroupBarrier();

    lut_c0[p_loc * 16u + t] = o2.c0; lut_c1[p_loc * 16u + t] = o2.c1;
    lut_c0[256u + p_loc * 16u + t] = o3.c0; lut_c1[256u + p_loc * 16u + t] = o3.c1;
    workgroupBarrier();
    if (tid < 16u) {
        var a0 = vec4<u32>(0u); var a1 = vec4<u32>(0u); var b0 = vec4<u32>(0u); var b1 = vec4<u32>(0u);
        for (var p: u32 = 0u; p < 16u; p = p + 1u) {
            a0 ^= lut_c0[p * 16u + tid]; a1 ^= lut_c1[p * 16u + tid];
            b0 ^= lut_c0[256u + p * 16u + tid]; b1 ^= lut_c1[256u + p * 16u + tid];
        }
        r1_partials[out_base + 32u + tid] = E256(a0, a1);
        r1_partials[out_base + 48u + tid] = E256(b0, b1);
    }
    workgroupBarrier();

    lut_c0[p_loc * 16u + t] = o4.c0; lut_c1[p_loc * 16u + t] = o4.c1;
    lut_c0[256u + p_loc * 16u + t] = o5.c0; lut_c1[256u + p_loc * 16u + t] = o5.c1;
    workgroupBarrier();
    if (tid < 16u) {
        var a0 = vec4<u32>(0u); var a1 = vec4<u32>(0u); var b0 = vec4<u32>(0u); var b1 = vec4<u32>(0u);
        for (var p: u32 = 0u; p < 16u; p = p + 1u) {
            a0 ^= lut_c0[p * 16u + tid]; a1 ^= lut_c1[p * 16u + tid];
            b0 ^= lut_c0[256u + p * 16u + tid]; b1 ^= lut_c1[256u + p * 16u + tid];
        }
        r1_partials[out_base + 64u + tid] = E256(a0, a1);
        r1_partials[out_base + 80u + tid] = E256(b0, b1);
    }
}

// =============================================================================
// Entry 5: `gkr_round01_fold` — Fused 2-Round ZERO-E256-mul 16 KiB LDS Fold
// =============================================================================
// Directly folds 4 u16 packs (seg in {0,1} x half in {0,1}) -> half-size VRAM `s_buf` (`h * 1600`)!
// Uses 4 x 16 KiB LDS LUT passes (`rf_luts` = 2048 E256s = 64 KiB total).

struct Round01FoldParams {
    layer_u32_offset: u32,
    n_packs: u32,     // 2 * h
    h: u32,
    total_elems: u32, // h * 1600
}

@group(0) @binding(0) var<uniform> rf01_params: Round01FoldParams;
@group(0) @binding(1) var<storage, read> rf01_packs: array<u32>;
@group(0) @binding(2) var<storage, read> rf01_luts: array<E256>; // 4 * 512 = 2048 E256s (64 KiB)
@group(0) @binding(3) var<storage, read_write> rf01_sbuf: array<E256>;

fn rf01_load_u16_flat(u32_base: u32, idx: u32) -> u32 {
    let w = rf01_packs[u32_base + (idx >> 1u)];
    return (w >> ((idx & 1u) * 16u)) & 0xffffu;
}

@compute @workgroup_size(256)
fn gkr_round01_fold(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let tid = lid.x;
    let wg_idx = wid.y * nwg.x + wid.x;
    let base = wg_idx * 1024u + tid;
    let total = rf01_params.total_elems;
    let h_u32 = rf01_params.h * 800u;
    let n_u32 = rf01_params.n_packs * 800u;
    let off0 = rf01_params.layer_u32_offset;

    let i0 = base + 0u;   let ok0 = i0 < total;
    let i1 = base + 256u; let ok1 = i1 < total;
    let i2 = base + 512u; let ok2 = i2 < total;
    let i3 = base + 768u; let ok3 = i3 < total;

    var a0_c0 = vec4<u32>(0u); var a0_c1 = vec4<u32>(0u);
    var a1_c0 = vec4<u32>(0u); var a1_c1 = vec4<u32>(0u);
    var a2_c0 = vec4<u32>(0u); var a2_c1 = vec4<u32>(0u);
    var a3_c0 = vec4<u32>(0u); var a3_c1 = vec4<u32>(0u);

    let bases = array<u32, 4>(off0, off0 + n_u32, off0 + h_u32, off0 + n_u32 + h_u32);

    for (var pass_i: u32 = 0u; pass_i < 4u; pass_i = pass_i + 1u) {
        let l_off = pass_i * 512u;
        let e0 = rf01_luts[l_off + tid];
        let e1 = rf01_luts[l_off + 256u + tid];
        lut_c0[tid] = e0.c0; lut_c1[tid] = e0.c1;
        lut_c0[256u + tid] = e1.c0; lut_c1[256u + tid] = e1.c1;
        workgroupBarrier();

        let pb = bases[pass_i];
        if (ok0) {
            let b = rf01_load_u16_flat(pb, i0);
            let lo = b & 255u; let hi = 256u + (b >> 8u);
            a0_c0 ^= lut_c0[lo] ^ lut_c0[hi]; a0_c1 ^= lut_c1[lo] ^ lut_c1[hi];
        }
        if (ok1) {
            let b = rf01_load_u16_flat(pb, i1);
            let lo = b & 255u; let hi = 256u + (b >> 8u);
            a1_c0 ^= lut_c0[lo] ^ lut_c0[hi]; a1_c1 ^= lut_c1[lo] ^ lut_c1[hi];
        }
        if (ok2) {
            let b = rf01_load_u16_flat(pb, i2);
            let lo = b & 255u; let hi = 256u + (b >> 8u);
            a2_c0 ^= lut_c0[lo] ^ lut_c0[hi]; a2_c1 ^= lut_c1[lo] ^ lut_c1[hi];
        }
        if (ok3) {
            let b = rf01_load_u16_flat(pb, i3);
            let lo = b & 255u; let hi = 256u + (b >> 8u);
            a3_c0 ^= lut_c0[lo] ^ lut_c0[hi]; a3_c1 ^= lut_c1[lo] ^ lut_c1[hi];
        }
        workgroupBarrier();
    }

    if (ok0) { rf01_sbuf[i0] = E256(a0_c0, a0_c1); }
    if (ok1) { rf01_sbuf[i1] = E256(a1_c0, a1_c1); }
    if (ok2) { rf01_sbuf[i2] = E256(a2_c0, a2_c1); }
    if (ok3) { rf01_sbuf[i3] = E256(a3_c0, a3_c1); }
}

// =============================================================================
// Entry 6: `gkr_pack_sc_eval` — VGPR-Spill-Free `@workgroup_size(64)` E256 Sumcheck
// =============================================================================
// 1600 / 64 = EXACTLY 25 iterations (ZERO idle threads!), 6 KiB single-pass LDS reduction,
// minimal live registers (no spilling!), high CU occupancy!

struct PackScParams {
    half_packs: u32,
    n_wg: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> ps_params: PackScParams;
@group(0) @binding(1) var<storage, read> ps_sbuf: array<E256>;
@group(0) @binding(2) var<storage, read> ps_lam: array<E256>;
@group(0) @binding(3) var<storage, read> ps_lam_w: array<E256>;
@group(0) @binding(4) var<storage, read> ps_eq_cur: array<E256>;
@group(0) @binding(5) var<storage, read_write> ps_partials: array<E256>;

@compute @workgroup_size(64)
fn gkr_pack_sc_eval(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let h = ps_params.half_packs;
    let n_wg = ps_params.n_wg;

    if (tid < 3u) { s_tot[tid] = e256_zero(); }
    workgroupBarrier();

    for (var p: u32 = wid.x; p < h; p = p + n_wg) {
        let base0 = p * 1600u;
        let base1 = (p + h) * 1600u;

        var sum0 = e256_zero();
        var sumx = e256_zero();
        var sumx1 = e256_zero();

        // 25 exact iterations (25 * 64 = 1600, 0 idle threads!)
        for (var lane: u32 = 0u; lane < 25u; lane = lane + 1u) {
            let j = (lane << 6u) | tid;
            let lw = ps_lam_w[j];
            // Linear term (a0, da die immediately -> low VGPR pressure!)
            {
                let a0 = ps_sbuf[base0 + j];
                let da = e256_add(a0, ps_sbuf[base1 + j]);
                let wa0 = e256_mul(lw, a0);
                let wda = e256_mul(lw, da);
                let wax = e256_add(wa0, e256_times_x(wda));
                sum0 = e256_add(sum0, wa0);
                sumx = e256_add(sumx, wax);
                sumx1 = e256_add(sumx1, e256_add(wax, wda));
            }
            // Quadratic term
            let y = lane / 5u;
            let x = lane - y * 5u;
            let x1 = select(x + 1u, x - 4u, x + 1u >= 5u);
            let x2 = select(x + 2u, x - 3u, x + 2u >= 5u);
            let j1 = ((5u * y + x1) << 6u) | tid;
            let j2 = ((5u * y + x2) << 6u) | tid;

            let lj = ps_lam[j];
            let b0 = ps_sbuf[base0 + j1];
            let db = e256_add(b0, ps_sbuf[base1 + j1]);
            let lb0 = e256_add(lw, e256_mul(lj, b0));
            let ldb = e256_mul(lj, db);

            let c0 = ps_sbuf[base0 + j2];
            let dc = e256_add(c0, ps_sbuf[base1 + j2]);
            sum0 = e256_add(sum0, e256_mul(lb0, c0));

            let lbx = e256_add(lb0, e256_times_x(ldb));
            let cx = e256_add(c0, e256_times_x(dc));
            sumx = e256_add(sumx, e256_mul(lbx, cx));
            sumx1 = e256_add(sumx1, e256_mul(e256_add(lbx, ldb), e256_add(cx, dc)));
        }

        // Single-pass 6 KiB LDS reduction for all 3 sums simultaneously!
        red64_0[tid] = sum0;
        red64_1[tid] = sumx;
        red64_2[tid] = sumx1;
        workgroupBarrier();

        for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
            if (tid < s) {
                red64_0[tid] = e256_add(red64_0[tid], red64_0[tid + s]);
                red64_1[tid] = e256_add(red64_1[tid], red64_1[tid + s]);
                red64_2[tid] = e256_add(red64_2[tid], red64_2[tid + s]);
            }
            workgroupBarrier();
        }

        if (tid == 0u) {
            let e0 = ps_eq_cur[p];
            let e1 = ps_eq_cur[p + h];
            let de = e256_add(e0, e1);
            let ex = e256_add(e0, e256_times_x(de));
            let ex1 = e256_add(ex, de);
            s_tot[0] = e256_add(s_tot[0], e256_mul(e0, red64_0[0]));
            s_tot[1] = e256_add(s_tot[1], e256_mul(ex, red64_1[0]));
            s_tot[2] = e256_add(s_tot[2], e256_mul(ex1, red64_2[0]));
        }
        workgroupBarrier();
    }

    if (tid < 3u) {
        ps_partials[wid.x * 3u + tid] = s_tot[tid];
    }
}

// =============================================================================
// Entry 7: `gkr_pack_fold` — In-Place ZERO-E256-mul 16 KiB LDS M4RI-8 Fold
// =============================================================================

struct PackFoldParams {
    total_elems: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> pf_params: PackFoldParams;
@group(0) @binding(1) var<storage, read> pf_chal_lut: array<E256>;
@group(0) @binding(2) var<storage, read_write> pf_sbuf: array<E256>;

fn get_limb(v: E256, idx: u32) -> u32 {
    switch idx {
        case 0u: { return v.c0.x; }
        case 1u: { return v.c0.y; }
        case 2u: { return v.c0.z; }
        case 3u: { return v.c0.w; }
        case 4u: { return v.c1.x; }
        case 5u: { return v.c1.y; }
        case 6u: { return v.c1.z; }
        default: { return v.c1.w; }
    }
}

@compute @workgroup_size(256)
fn gkr_pack_fold(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let tid = lid.x;
    let wg_idx = wid.y * nwg.x + wid.x;
    let base = wg_idx * 1024u + tid;
    let total = pf_params.total_elems;

    let i0 = base + 0u;   let ok0 = i0 < total;
    let i1 = base + 256u; let ok1 = i1 < total;
    let i2 = base + 512u; let ok2 = i2 < total;
    let i3 = base + 768u; let ok3 = i3 < total;

    var a0 = e256_zero(); var d0 = e256_zero();
    var a1 = e256_zero(); var d1 = e256_zero();
    var a2 = e256_zero(); var d2 = e256_zero();
    var a3 = e256_zero(); var d3 = e256_zero();

    if (ok0) { a0 = pf_sbuf[i0]; d0 = e256_add(a0, pf_sbuf[i0 + total]); }
    if (ok1) { a1 = pf_sbuf[i1]; d1 = e256_add(a1, pf_sbuf[i1 + total]); }
    if (ok2) { a2 = pf_sbuf[i2]; d2 = e256_add(a2, pf_sbuf[i2 + total]); }
    if (ok3) { a3 = pf_sbuf[i3]; d3 = e256_add(a3, pf_sbuf[i3 + total]); }

    for (var tile: u32 = 0u; tile < 16u; tile = tile + 1u) {
        let t_off = tile * 512u;
        let e0 = pf_chal_lut[t_off + tid];
        let e1 = pf_chal_lut[t_off + 256u + tid];
        lut_c0[tid]        = e0.c0; lut_c1[tid]        = e0.c1;
        lut_c0[256u + tid] = e1.c0; lut_c1[256u + tid] = e1.c1;
        workgroupBarrier();

        let limb = tile >> 1u;
        let sh = (tile & 1u) * 16u;

        let w0 = get_limb(d0, limb) >> sh;
        a0.c0 ^= lut_c0[w0 & 255u] ^ lut_c0[256u + ((w0 >> 8u) & 255u)];
        a0.c1 ^= lut_c1[w0 & 255u] ^ lut_c1[256u + ((w0 >> 8u) & 255u)];

        let w1 = get_limb(d1, limb) >> sh;
        a1.c0 ^= lut_c0[w1 & 255u] ^ lut_c0[256u + ((w1 >> 8u) & 255u)];
        a1.c1 ^= lut_c1[w1 & 255u] ^ lut_c1[256u + ((w1 >> 8u) & 255u)];

        let w2 = get_limb(d2, limb) >> sh;
        a2.c0 ^= lut_c0[w2 & 255u] ^ lut_c0[256u + ((w2 >> 8u) & 255u)];
        a2.c1 ^= lut_c1[w2 & 255u] ^ lut_c1[256u + ((w2 >> 8u) & 255u)];

        let w3 = get_limb(d3, limb) >> sh;
        a3.c0 ^= lut_c0[w3 & 255u] ^ lut_c0[256u + ((w3 >> 8u) & 255u)];
        a3.c1 ^= lut_c1[w3 & 255u] ^ lut_c1[256u + ((w3 >> 8u) & 255u)];
        workgroupBarrier();
    }

    if (ok0) { pf_sbuf[i0] = a0; }
    if (ok1) { pf_sbuf[i1] = a1; }
    if (ok2) { pf_sbuf[i2] = a2; }
    if (ok3) { pf_sbuf[i3] = a3; }
}

// =============================================================================
// Entry 8: `reduce_e256` — Parallel XOR Reduction of Workgroup Partials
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
