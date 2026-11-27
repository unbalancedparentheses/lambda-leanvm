// Precomputed Global L3/L2 LUT M4RI-8: zero table building, zero workgroup barriers!
// Entire 200-byte x 256-entry LUT is only 819 KB (fits 40x inside RX 9060 XT's 32 MB Infinity Cache!).
// We test whether direct L1/L2/L3 cache lookups beat LDS!

struct Params {
    n_cols: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
// Precomputed LUT: 200 chunks x 256 entries x vec4<u32> = 51,200 vec4<u32> = 819.2 KB
@group(0) @binding(1) var<storage, read> global_lut: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> p_soa: array<u32>;
@group(0) @binding(3) var<storage, read_write> c_mat: array<vec4<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let n = params.n_cols;
    if (col >= n) { return; }

    var acc = vec4<u32>(0u);
    for (var kw: u32 = 0u; kw < 50u; kw = kw + 1u) {
        let p = p_soa[kw * n + col];
        let base = kw * 1024u;
        acc ^= global_lut[base        + (p & 255u)];
        acc ^= global_lut[base + 256u + ((p >> 8u) & 255u)];
        acc ^= global_lut[base + 512u + ((p >> 16u) & 255u)];
        acc ^= global_lut[base + 768u + (p >> 24u)];
    }
    c_mat[col] = acc;
}
