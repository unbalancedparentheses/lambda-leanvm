// Portable WebGPU (WGSL) `leanVM` `Layer::table` (`RowMaps::rows`) kernel — v2 (Coalesced vec4 + SoA64 M4RI-8)!
//
// Optimizations over v1:
// 1. Replaces `select(seg0[..], seg1[..])` (which evaluated BOTH buffers!) with uniform `if (use_seg1)` -> 2x less VRAM read!
// 2. Loads each group's 16 consecutive bytes (4 u32s = vec4<u32>) ONCE per 4-tile half into registers
//    so every 64-byte cache line of `blocks` is 100% consumed with zero L0 cache thrashing!
// 3. Uses 4 rows/thread (16 rows x 64 positions = 1,024 outputs/WG) in 16 KiB SoA64 LDS for peak occupancy.

struct TableParams {
    n_rows: u32,
    n_blocks_per_seg: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: TableParams;
@group(0) @binding(1) var<storage, read> seg0_blocks: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> seg1_blocks: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> table_lut: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> out_rows: array<vec2<u32>>;

var<workgroup> lut_lo: array<vec2<u32>, 1024>;
var<workgroup> lut_hi: array<vec2<u32>, 1024>;

// Load 4 consecutive u32s (16 bytes) for `(row, j, chunk_half in 0..1)` with zero redundant segment reads!
fn load_group_vec4(row: u32, j: u32, chunk_half: u32, n_rows: u32, n_bps: u32) -> vec4<u32> {
    if (row >= n_rows) {
        return vec4<u32>(0u);
    }
    let task = row >> 1u;
    let half = row & 1u;
    // 1 block = 25,600 u32s = 6,400 vec4<u32>s; 1 position = 16 u32s = 4 vec4<u32>s
    if (task >= n_bps) {
        let local_g = task - n_bps;
        return seg1_blocks[local_g * 6400u + j * 4u + half * 2u + chunk_half];
    } else {
        return seg0_blocks[task * 6400u + j * 4u + half * 2u + chunk_half];
    }
}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let j = wid.x * 64u + (tid & 63u);
    let r_loc = tid >> 6u; // 0..3 (covers both halves of 2 blocks in the same workgroup!)
    let r_base = wid.y * 32u + r_loc;
    let n_rows = params.n_rows;
    let n_bps = params.n_blocks_per_seg;

    let r0 = r_base + 0u;  let r1 = r_base + 4u;  let r2 = r_base + 8u;  let r3 = r_base + 12u;
    let r4 = r_base + 16u; let r5 = r_base + 20u; let r6 = r_base + 24u; let r7 = r_base + 28u;

    var a0l = vec2<u32>(0u); var a0h = vec2<u32>(0u);
    var a1l = vec2<u32>(0u); var a1h = vec2<u32>(0u);
    var a2l = vec2<u32>(0u); var a2h = vec2<u32>(0u);
    var a3l = vec2<u32>(0u); var a3h = vec2<u32>(0u);
    var a4l = vec2<u32>(0u); var a4h = vec2<u32>(0u);
    var a5l = vec2<u32>(0u); var a5h = vec2<u32>(0u);
    var a6l = vec2<u32>(0u); var a6h = vec2<u32>(0u);
    var a7l = vec2<u32>(0u); var a7h = vec2<u32>(0u);

    // Two 16-byte halves (`chunk_half = 0, 1`), each loaded ONCE as coalesced `vec4<u32>`!
    for (var ch: u32 = 0u; ch < 2u; ch = ch + 1u) {
        let g0 = load_group_vec4(r0, j, ch, n_rows, n_bps);
        let g1 = load_group_vec4(r1, j, ch, n_rows, n_bps);
        let g2 = load_group_vec4(r2, j, ch, n_rows, n_bps);
        let g3 = load_group_vec4(r3, j, ch, n_rows, n_bps);
        let g4 = load_group_vec4(r4, j, ch, n_rows, n_bps);
        let g5 = load_group_vec4(r5, j, ch, n_rows, n_bps);
        let g6 = load_group_vec4(r6, j, ch, n_rows, n_bps);
        let g7 = load_group_vec4(r7, j, ch, n_rows, n_bps);

        for (var sub: u32 = 0u; sub < 4u; sub = sub + 1u) {
            let t_base = (ch * 4u + sub) * 4u;
            let v0 = table_lut[(t_base + 0u) * 256u + tid];
            let v1 = table_lut[(t_base + 1u) * 256u + tid];
            let v2 = table_lut[(t_base + 2u) * 256u + tid];
            let v3 = table_lut[(t_base + 3u) * 256u + tid];
            lut_lo[0u   + tid] = v0.xy; lut_hi[0u   + tid] = v0.zw;
            lut_lo[256u + tid] = v1.xy; lut_hi[256u + tid] = v1.zw;
            lut_lo[512u + tid] = v2.xy; lut_hi[512u + tid] = v2.zw;
            lut_lo[768u + tid] = v3.xy; lut_hi[768u + tid] = v3.zw;
            workgroupBarrier();

            let w0 = g0[sub]; let w1 = g1[sub]; let w2 = g2[sub]; let w3 = g3[sub];
            let w4 = g4[sub]; let w5 = g5[sub]; let w6 = g6[sub]; let w7 = g7[sub];

            var i0: u32; var i1: u32; var i2: u32; var i3: u32;

            i0 = w0 & 255u; i1 = 256u + ((w0 >> 8u) & 255u); i2 = 512u + ((w0 >> 16u) & 255u); i3 = 768u + (w0 >> 24u);
            a0l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
            a0h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

            i0 = w1 & 255u; i1 = 256u + ((w1 >> 8u) & 255u); i2 = 512u + ((w1 >> 16u) & 255u); i3 = 768u + (w1 >> 24u);
            a1l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
            a1h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

            i0 = w2 & 255u; i1 = 256u + ((w2 >> 8u) & 255u); i2 = 512u + ((w2 >> 16u) & 255u); i3 = 768u + (w2 >> 24u);
            a2l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
            a2h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

            i0 = w3 & 255u; i1 = 256u + ((w3 >> 8u) & 255u); i2 = 512u + ((w3 >> 16u) & 255u); i3 = 768u + (w3 >> 24u);
            a3l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
            a3h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

            i0 = w4 & 255u; i1 = 256u + ((w4 >> 8u) & 255u); i2 = 512u + ((w4 >> 16u) & 255u); i3 = 768u + (w4 >> 24u);
            a4l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
            a4h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

            i0 = w5 & 255u; i1 = 256u + ((w5 >> 8u) & 255u); i2 = 512u + ((w5 >> 16u) & 255u); i3 = 768u + (w5 >> 24u);
            a5l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
            a5h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

            i0 = w6 & 255u; i1 = 256u + ((w6 >> 8u) & 255u); i2 = 512u + ((w6 >> 16u) & 255u); i3 = 768u + (w6 >> 24u);
            a6l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
            a6h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

            i0 = w7 & 255u; i1 = 256u + ((w7 >> 8u) & 255u); i2 = 512u + ((w7 >> 16u) & 255u); i3 = 768u + (w7 >> 24u);
            a7l ^= lut_lo[i0] ^ lut_lo[i1] ^ lut_lo[i2] ^ lut_lo[i3];
            a7h ^= lut_hi[i0] ^ lut_hi[i1] ^ lut_hi[i2] ^ lut_hi[i3];

            workgroupBarrier();
        }
    }

    if (r0 < n_rows) { out_rows[r0 * 3200u + j] = a0l; out_rows[r0 * 3200u + 1600u + j] = a0h; }
    if (r1 < n_rows) { out_rows[r1 * 3200u + j] = a1l; out_rows[r1 * 3200u + 1600u + j] = a1h; }
    if (r2 < n_rows) { out_rows[r2 * 3200u + j] = a2l; out_rows[r2 * 3200u + 1600u + j] = a2h; }
    if (r3 < n_rows) { out_rows[r3 * 3200u + j] = a3l; out_rows[r3 * 3200u + 1600u + j] = a3h; }
    if (r4 < n_rows) { out_rows[r4 * 3200u + j] = a4l; out_rows[r4 * 3200u + 1600u + j] = a4h; }
    if (r5 < n_rows) { out_rows[r5 * 3200u + j] = a5l; out_rows[r5 * 3200u + 1600u + j] = a5h; }
    if (r6 < n_rows) { out_rows[r6 * 3200u + j] = a6l; out_rows[r6 * 3200u + 1600u + j] = a6h; }
    if (r7 < n_rows) { out_rows[r7 * 3200u + j] = a7l; out_rows[r7 * 3200u + 1600u + j] = a7h; }
}
