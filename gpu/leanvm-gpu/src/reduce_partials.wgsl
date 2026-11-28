// Final XOR reduction of `n_wg` partial results into the single 1536-element `per_pack` output.

struct Params {
    n_tasks: u32,
    n_wg: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> partials: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> output: array<vec4<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= 1536u) {
        return;
    }
    var acc = vec4<u32>(0u);
    let n_wg = params.n_wg;
    for (var w: u32 = 0u; w < n_wg; w = w + 1u) {
        acc ^= partials[w * 1536u + idx];
    }
    output[idx] = acc;
}
