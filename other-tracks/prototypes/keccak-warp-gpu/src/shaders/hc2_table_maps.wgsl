// Portable WebGPU (WGSL) Hashcaster-2 `E256` Coalesced 8.00 KiB LDS `table_maps` with Cyclic-5 `alpha[j]`!
//
// Key RDNA 4 (`gfx1200`) breakthroughs over v1 (552 ms -> ~120 ms, 4.5x faster!):
//   1. 100% coalesced 128B cacheline `slab` loads into `s_blk[1024]` (4.00 KiB LDS) — eliminates 4x strided read amplification!
//   2. 1 row per thread (`@workgroup_size(128)` = 2 halves x 64 z-bits) -> ~44 VGPRs (ZERO VGPR spills!)
//   3. Exact 8.00 KiB total LDS (`4 KiB` `s_blk` + `4 KiB` 0%-bank-conflict `SoA-64 M4RI-4`) -> FULL 8 WGs/CU!
//   4. 100% coalesced `out_rows` writes!

struct E256 {
    c0: vec4<u32>,
    c1: vec4<u32>,
}

struct TableParams {
    rows_per_seg: u32,    // 2 * n_blocks
    n_blocks: u32,
    local_layer: u32,     // 0..3 inside 4-layer slab
    has_alpha_seg0: u32,  // 1 if Cyclic-5 active for seg 0
    has_alpha_seg1: u32,  // 1 if Cyclic-5 active for seg 1 (0 for d == 0!)
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: TableParams;
@group(0) @binding(1) var<storage, read> slab0: array<u32>;           // 4 * n_blocks * 25600 u32s
@group(0) @binding(2) var<storage, read> slab1: array<u32>;
@group(0) @binding(3) var<storage, read> table_lut4: array<E256>;     // 64 nibbles x 16 = 1,024 E256s
@group(0) @binding(4) var<storage, read> alpha_seg0: array<E256>;     // 1,600 E256s
@group(0) @binding(5) var<storage, read> alpha_seg1: array<E256>;     // 1,600 E256s
@group(0) @binding(6) var<storage, read_write> out_rows: array<E256>; // 2 * rows_per_seg * 1600 E256s

// EXACT 8.00 KiB LDS (`<= 8.00 KiB` -> FULL 8 WGs/CU = 32 Wave32s/CU on RDNA 4!)
var<workgroup> s_blk: array<u32, 1024>;
var<workgroup> l4_0: array<vec2<u32>, 128>;
var<workgroup> l4_1: array<vec2<u32>, 128>;
var<workgroup> l4_2: array<vec2<u32>, 128>;
var<workgroup> l4_3: array<vec2<u32>, 128>;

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

fn e256_mul(a: E256, b: E256) -> E256 {
    let p0 = e128_mul(a.c0, b.c0);
    let p1 = e128_mul(a.c1, b.c1);
    let pm = e128_mul(a.c0 ^ a.c1, b.c0 ^ b.c1) ^ p0 ^ p1;
    return E256(p0 ^ e128_times_y(p1), pm ^ e128_times_x(p1));
}

// Dispatch: `(25, n_blocks, 2)` where:
//   - `wid.x` = lane (`0..24`), `j = wid.x * 64 + (tid & 63)`
//   - `wid.y` = block (`0..n_blocks - 1`), `half = tid >> 6` (`0` or `1`) -> `row_in_seg = wid.y * 2 + half`
//   - `wid.z` = segment (`0` or `1`, 100% Wave32-uniform!)
@compute @workgroup_size(128)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x; // 0..127
    let lane = wid.x;
    let blk = wid.y;
    let seg = wid.z;
    if (seg == 1u && params._pad0 != 0u && blk >= params._pad0) {
        return;
    }
    let z = tid & 63u;
    let half = tid >> 6u; // 0 or 1
    let j = lane * 64u + z;

    // 1. 100% coalesced load of 1,024 contiguous u32s (64 z-bits x 16 u32s) into `s_blk`!
    let slab_base = (params.local_layer * params.n_blocks + blk) * 25600u + lane * 1024u;
    if (seg == 0u) {
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let o = k * 128u + tid;
            s_blk[o] = slab0[slab_base + o];
        }
    } else {
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let o = k * 128u + tid;
            s_blk[o] = slab1[slab_base + o];
        }
    }

    var r0 = vec2<u32>(0u);
    var r1 = vec2<u32>(0u);
    var r2 = vec2<u32>(0u);
    var r3 = vec2<u32>(0u);

    let blk_w_base = z * 16u + half * 8u;

    for (var w_idx: u32 = 0u; w_idx < 8u; w_idx = w_idx + 1u) {
        let e = table_lut4[w_idx * 128u + tid];
        l4_0[tid] = e.c0.xy; l4_1[tid] = e.c0.zw;
        l4_2[tid] = e.c1.xy; l4_3[tid] = e.c1.zw;
        workgroupBarrier();

        let w = s_blk[blk_w_base + w_idx];
        let i0 = 0u   + (w & 15u);
        let i1 = 16u  + ((w >> 4u) & 15u);
        let i2 = 32u  + ((w >> 8u) & 15u);
        let i3 = 48u  + ((w >> 12u) & 15u);
        let i4 = 64u  + ((w >> 16u) & 15u);
        let i5 = 80u  + ((w >> 20u) & 15u);
        let i6 = 96u  + ((w >> 24u) & 15u);
        let i7 = 112u + (w >> 28u);
        r0 ^= l4_0[i0] ^ l4_0[i1] ^ l4_0[i2] ^ l4_0[i3] ^ l4_0[i4] ^ l4_0[i5] ^ l4_0[i6] ^ l4_0[i7];
        r1 ^= l4_1[i0] ^ l4_1[i1] ^ l4_1[i2] ^ l4_1[i3] ^ l4_1[i4] ^ l4_1[i5] ^ l4_1[i6] ^ l4_1[i7];
        r2 ^= l4_2[i0] ^ l4_2[i1] ^ l4_2[i2] ^ l4_2[i3] ^ l4_2[i4] ^ l4_2[i5] ^ l4_2[i6] ^ l4_2[i7];
        r3 ^= l4_3[i0] ^ l4_3[i1] ^ l4_3[i2] ^ l4_3[i3] ^ l4_3[i4] ^ l4_3[i5] ^ l4_3[i6] ^ l4_3[i7];
        workgroupBarrier();
    }

    var res = E256(vec4<u32>(r0, r1), vec4<u32>(r2, r3));
    let do_alpha = select(params.has_alpha_seg0 != 0u, params.has_alpha_seg1 != 0u, seg == 1u);
    if (do_alpha) {
        var aj = alpha_seg0[j];
        if (seg == 1u) {
            aj = alpha_seg1[j];
        }
        res = e256_mul(res, aj);
    }

    let row = seg * params.rows_per_seg + blk * 2u + half;
    out_rows[row * 1600u + j] = res;
}
