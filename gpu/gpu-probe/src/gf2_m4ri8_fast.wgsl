// SoA-LDS M4RI-8: splits 128-bit LUT entries into 4 separate u32 arrays (4x fewer LDS bank conflicts!)
// AND processes 8 columns per thread (2048 cols/workgroup) to eliminate table-build overhead & hide LDS latency!

struct Params {
    n_cols: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_cols: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> p_soa: array<u32>;
@group(0) @binding(3) var<storage, read_write> c_mat: array<vec4<u32>>;

// 4 separate bank-friendly u32 arrays = 32 KB LDS total (8 chunks x 256 entries x 4 u32s)
var<workgroup> lut0: array<u32, 2048>;
var<workgroup> lut1: array<u32, 2048>;
var<workgroup> lut2: array<u32, 2048>;
var<workgroup> lut3: array<u32, 2048>;

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let n = params.n_cols;
    let base_col = wid.x * 2048u;

    var acc0 = vec4<u32>(0u);
    var acc1 = vec4<u32>(0u);
    var acc2 = vec4<u32>(0u);
    var acc3 = vec4<u32>(0u);
    var acc4 = vec4<u32>(0u);
    var acc5 = vec4<u32>(0u);
    var acc6 = vec4<u32>(0u);
    var acc7 = vec4<u32>(0u);

    for (var tile: u32 = 0u; tile < 25u; tile = tile + 1u) {
        let k_byte_base = tile * 8u;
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
            let idx = chunk * 256u + tid;
            lut0[idx] = v.x;
            lut1[idx] = v.y;
            lut2[idx] = v.z;
            lut3[idx] = v.w;
        }
        workgroupBarrier();

        let w0 = (tile * 2u) * n + base_col + tid;
        let w1 = (tile * 2u + 1u) * n + base_col + tid;

        // Unroll 8 columns per thread (all aligned when n is multiple of 2048!)
        let p0a = p_soa[w0];        let p0b = p_soa[w1];
        let p1a = p_soa[w0 + 256u]; let p1b = p_soa[w1 + 256u];
        let p2a = p_soa[w0 + 512u]; let p2b = p_soa[w1 + 512u];
        let p3a = p_soa[w0 + 768u]; let p3b = p_soa[w1 + 768u];
        let p4a = p_soa[w0 + 1024u]; let p4b = p_soa[w1 + 1024u];
        let p5a = p_soa[w0 + 1280u]; let p5b = p_soa[w1 + 1280u];
        let p6a = p_soa[w0 + 1536u]; let p6b = p_soa[w1 + 1536u];
        let p7a = p_soa[w0 + 1792u]; let p7b = p_soa[w1 + 1792u];

        // Macro-like helper expanded inline for maximum ILP
        var b: u32;
        b = 0u    + (p0a & 255u);        acc0 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 256u  + ((p0a >> 8u) & 255u);  acc0 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 512u  + ((p0a >> 16u) & 255u); acc0 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 768u  + (p0a >> 24u);          acc0 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1024u + (p0b & 255u);        acc0 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1280u + ((p0b >> 8u) & 255u);  acc0 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1536u + ((p0b >> 16u) & 255u); acc0 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1792u + (p0b >> 24u);          acc0 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

        b = 0u    + (p1a & 255u);        acc1 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 256u  + ((p1a >> 8u) & 255u);  acc1 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 512u  + ((p1a >> 16u) & 255u); acc1 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 768u  + (p1a >> 24u);          acc1 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1024u + (p1b & 255u);        acc1 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1280u + ((p1b >> 8u) & 255u);  acc1 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1536u + ((p1b >> 16u) & 255u); acc1 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1792u + (p1b >> 24u);          acc1 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

        b = 0u    + (p2a & 255u);        acc2 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 256u  + ((p2a >> 8u) & 255u);  acc2 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 512u  + ((p2a >> 16u) & 255u); acc2 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 768u  + (p2a >> 24u);          acc2 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1024u + (p2b & 255u);        acc2 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1280u + ((p2b >> 8u) & 255u);  acc2 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1536u + ((p2b >> 16u) & 255u); acc2 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1792u + (p2b >> 24u);          acc2 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

        b = 0u    + (p3a & 255u);        acc3 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 256u  + ((p3a >> 8u) & 255u);  acc3 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 512u  + ((p3a >> 16u) & 255u); acc3 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 768u  + (p3a >> 24u);          acc3 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1024u + (p3b & 255u);        acc3 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1280u + ((p3b >> 8u) & 255u);  acc3 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1536u + ((p3b >> 16u) & 255u); acc3 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1792u + (p3b >> 24u);          acc3 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

        b = 0u    + (p4a & 255u);        acc4 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 256u  + ((p4a >> 8u) & 255u);  acc4 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 512u  + ((p4a >> 16u) & 255u); acc4 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 768u  + (p4a >> 24u);          acc4 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1024u + (p4b & 255u);        acc4 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1280u + ((p4b >> 8u) & 255u);  acc4 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1536u + ((p4b >> 16u) & 255u); acc4 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1792u + (p4b >> 24u);          acc4 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

        b = 0u    + (p5a & 255u);        acc5 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 256u  + ((p5a >> 8u) & 255u);  acc5 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 512u  + ((p5a >> 16u) & 255u); acc5 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 768u  + (p5a >> 24u);          acc5 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1024u + (p5b & 255u);        acc5 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1280u + ((p5b >> 8u) & 255u);  acc5 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1536u + ((p5b >> 16u) & 255u); acc5 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1792u + (p5b >> 24u);          acc5 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

        b = 0u    + (p6a & 255u);        acc6 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 256u  + ((p6a >> 8u) & 255u);  acc6 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 512u  + ((p6a >> 16u) & 255u); acc6 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 768u  + (p6a >> 24u);          acc6 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1024u + (p6b & 255u);        acc6 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1280u + ((p6b >> 8u) & 255u);  acc6 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1536u + ((p6b >> 16u) & 255u); acc6 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1792u + (p6b >> 24u);          acc6 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

        b = 0u    + (p7a & 255u);        acc7 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 256u  + ((p7a >> 8u) & 255u);  acc7 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 512u  + ((p7a >> 16u) & 255u); acc7 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 768u  + (p7a >> 24u);          acc7 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1024u + (p7b & 255u);        acc7 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1280u + ((p7b >> 8u) & 255u);  acc7 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1536u + ((p7b >> 16u) & 255u); acc7 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);
        b = 1792u + (p7b >> 24u);          acc7 ^= vec4<u32>(lut0[b], lut1[b], lut2[b], lut3[b]);

        workgroupBarrier();
    }

    let cbase = base_col + tid;
    c_mat[cbase] = acc0;
    c_mat[cbase + 256u] = acc1;
    c_mat[cbase + 512u] = acc2;
    c_mat[cbase + 768u] = acc3;
    c_mat[cbase + 1024u] = acc4;
    c_mat[cbase + 1280u] = acc5;
    c_mat[cbase + 1536u] = acc6;
    c_mat[cbase + 1792u] = acc7;
}
