// Ultra-fast Method of Four Russians (M4RI, 8-bit LDS LUT, workgroup_size=256)
// Computes C[128 x N] = W[128 x 1600] * P[1600 x N] (mod 2)
// 256 threads/workgroup handle 1024 columns (4 cols/thread), amortizing the 32 KB LDS
// table build across 1024 columns (~0.5% overhead!). Pure portable WebGPU/WGSL!

struct Params {
    n_cols: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
// W stored as 1600 columns x vec4<u32> (each column is 128 bits)
@group(0) @binding(1) var<storage, read> w_cols: array<vec4<u32>>;
// P stored coalesced SoA: p_soa[k_word * N + col], k_word in 0..50
@group(0) @binding(2) var<storage, read> p_soa: array<u32>;
@group(0) @binding(3) var<storage, read_write> c_mat: array<vec4<u32>>;

// 8 byte-chunks x 256 entries x vec4<u32> = 2048 vec4<u32> = 32 KB LDS
var<workgroup> lut: array<vec4<u32>, 2048>;

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let n = params.n_cols;
    let base_col = wid.x * 1024u;
    let c0 = base_col + tid;
    let c1 = base_col + 256u + tid;
    let c2 = base_col + 512u + tid;
    let c3 = base_col + 768u + tid;

    var acc0 = vec4<u32>(0u);
    var acc1 = vec4<u32>(0u);
    var acc2 = vec4<u32>(0u);
    var acc3 = vec4<u32>(0u);

    // 25 tiles of 8 bytes (2 u32 words = 64 bits per tile)
    for (var tile: u32 = 0u; tile < 25u; tile = tile + 1u) {
        let k_byte_base = tile * 8u;
        // 256 threads build 8 chunks x 256 entries: each thread builds 1 entry per chunk (8 total)!
        for (var chunk: u32 = 0u; chunk < 8u; chunk = chunk + 1u) {
            let w_base = (k_byte_base + chunk) * 8u;
            var v = vec4<u32>(0u);
            if ((tid & 1u) != 0u)   { v ^= w_cols[w_base + 0u]; }
            if ((tid & 2u) != 0u)   { v ^= w_cols[w_base + 1u]; }
            if ((tid & 4u) != 0u)   { v ^= w_cols[w_base + 2u]; }
            if ((tid & 8u) != 0u)   { v ^= w_cols[w_base + 3u]; }
            if ((tid & 16u) != 0u)  { v ^= w_cols[w_base + 4u]; }
            if ((tid & 32u) != 0u)  { v ^= w_cols[w_base + 5u]; }
            if ((tid & 64u) != 0u)  { v ^= w_cols[w_base + 6u]; }
            if ((tid & 128u) != 0u) { v ^= w_cols[w_base + 7u]; }
            lut[chunk * 256u + tid] = v;
        }
        workgroupBarrier();

        let w_idx0 = (tile * 2u) * n;
        let w_idx1 = (tile * 2u + 1u) * n;

        if (c0 < n) {
            let p0 = p_soa[w_idx0 + c0];
            let p1 = p_soa[w_idx1 + c0];
            acc0 ^= lut[0u    + (p0 & 255u)];
            acc0 ^= lut[256u  + ((p0 >> 8u) & 255u)];
            acc0 ^= lut[512u  + ((p0 >> 16u) & 255u)];
            acc0 ^= lut[768u  + (p0 >> 24u)];
            acc0 ^= lut[1024u + (p1 & 255u)];
            acc0 ^= lut[1280u + ((p1 >> 8u) & 255u)];
            acc0 ^= lut[1536u + ((p1 >> 16u) & 255u)];
            acc0 ^= lut[1792u + (p1 >> 24u)];
        }
        if (c1 < n) {
            let p0 = p_soa[w_idx0 + c1];
            let p1 = p_soa[w_idx1 + c1];
            acc1 ^= lut[0u    + (p0 & 255u)];
            acc1 ^= lut[256u  + ((p0 >> 8u) & 255u)];
            acc1 ^= lut[512u  + ((p0 >> 16u) & 255u)];
            acc1 ^= lut[768u  + (p0 >> 24u)];
            acc1 ^= lut[1024u + (p1 & 255u)];
            acc1 ^= lut[1280u + ((p1 >> 8u) & 255u)];
            acc1 ^= lut[1536u + ((p1 >> 16u) & 255u)];
            acc1 ^= lut[1792u + (p1 >> 24u)];
        }
        if (c2 < n) {
            let p0 = p_soa[w_idx0 + c2];
            let p1 = p_soa[w_idx1 + c2];
            acc2 ^= lut[0u    + (p0 & 255u)];
            acc2 ^= lut[256u  + ((p0 >> 8u) & 255u)];
            acc2 ^= lut[512u  + ((p0 >> 16u) & 255u)];
            acc2 ^= lut[768u  + (p0 >> 24u)];
            acc2 ^= lut[1024u + (p1 & 255u)];
            acc2 ^= lut[1280u + ((p1 >> 8u) & 255u)];
            acc2 ^= lut[1536u + ((p1 >> 16u) & 255u)];
            acc2 ^= lut[1792u + (p1 >> 24u)];
        }
        if (c3 < n) {
            let p0 = p_soa[w_idx0 + c3];
            let p1 = p_soa[w_idx1 + c3];
            acc3 ^= lut[0u    + (p0 & 255u)];
            acc3 ^= lut[256u  + ((p0 >> 8u) & 255u)];
            acc3 ^= lut[512u  + ((p0 >> 16u) & 255u)];
            acc3 ^= lut[768u  + (p0 >> 24u)];
            acc3 ^= lut[1024u + (p1 & 255u)];
            acc3 ^= lut[1280u + ((p1 >> 8u) & 255u)];
            acc3 ^= lut[1536u + ((p1 >> 16u) & 255u)];
            acc3 ^= lut[1792u + (p1 >> 24u)];
        }
        workgroupBarrier();
    }

    if (c0 < n) { c_mat[c0] = acc0; }
    if (c1 < n) { c_mat[c1] = acc1; }
    if (c2 < n) { c_mat[c2] = acc2; }
    if (c3 < n) { c_mat[c3] = acc3; }
}
