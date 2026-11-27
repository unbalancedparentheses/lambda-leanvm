// Fully unrolled constant-rotation Keccak-f[1600] in portable WGSL (zero branches in rotl64!)
@group(0) @binding(0) var<storage, read> input_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> output_buf: array<u32>;

struct U64 { lo: u32, hi: u32 }

fn ux(a: U64, b: U64) -> U64 { return U64(a.lo ^ b.lo, a.hi ^ b.hi); }
fn uc(a: U64, b: U64, c: U64) -> U64 { return U64(a.lo ^ ((~b.lo) & c.lo), a.hi ^ ((~b.hi) & c.hi)); }

// Compile-time constant rotation helpers (r in 1..31 vs 33..63)
fn rlo(x: U64, r: u32) -> U64 {
    let nr = 32u - r;
    return U64((x.lo << r) | (x.hi >> nr), (x.hi << r) | (x.lo >> nr));
}
fn rhi(x: U64, r: u32) -> U64 {
    let s = r - 32u;
    let ns = 32u - s;
    return U64((x.hi << s) | (x.lo >> ns), (x.lo << s) | (x.hi >> ns));
}

const RC_LO: array<u32, 24> = array<u32, 24>(
    0x00000001u, 0x00008082u, 0x0000808au, 0x80008000u,
    0x0000808bu, 0x80000001u, 0x80008081u, 0x00008009u,
    0x0000008au, 0x00000088u, 0x80008009u, 0x8000000au,
    0x8000808bu, 0x0000008bu, 0x00008089u, 0x00008003u,
    0x00008002u, 0x00000080u, 0x0000800au, 0x8000000au,
    0x80008081u, 0x00008080u, 0x80000001u, 0x80008008u
);
const RC_HI: array<u32, 24> = array<u32, 24>(
    0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u,
    0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u
);

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = arrayLength(&output_buf) / 8u;
    if (idx >= total) { return; }

    let base = idx * 8u;
    var a00 = U64(input_buf[base + 0u], input_buf[base + 1u]);
    var a01 = U64(input_buf[base + 2u], input_buf[base + 3u]);
    var a02 = U64(input_buf[base + 4u], input_buf[base + 5u]);
    var a03 = U64(input_buf[base + 6u], input_buf[base + 7u]);
    var a04 = U64(idx ^ 4u, 4u * 0x9e3779b9u);
    var a05 = U64(idx ^ 5u, 5u * 0x9e3779b9u);
    var a06 = U64(idx ^ 6u, 6u * 0x9e3779b9u);
    var a07 = U64(idx ^ 7u, 7u * 0x9e3779b9u);
    var a08 = U64(idx ^ 8u, 8u * 0x9e3779b9u);
    var a09 = U64(idx ^ 9u, 9u * 0x9e3779b9u);
    var a10 = U64(idx ^ 10u, 10u * 0x9e3779b9u);
    var a11 = U64(idx ^ 11u, 11u * 0x9e3779b9u);
    var a12 = U64(idx ^ 12u, 12u * 0x9e3779b9u);
    var a13 = U64(idx ^ 13u, 13u * 0x9e3779b9u);
    var a14 = U64(idx ^ 14u, 14u * 0x9e3779b9u);
    var a15 = U64(idx ^ 15u, 15u * 0x9e3779b9u);
    var a16 = U64(idx ^ 16u, 16u * 0x9e3779b9u);
    var a17 = U64(idx ^ 17u, 17u * 0x9e3779b9u);
    var a18 = U64(idx ^ 18u, 18u * 0x9e3779b9u);
    var a19 = U64(idx ^ 19u, 19u * 0x9e3779b9u);
    var a20 = U64(idx ^ 20u, 20u * 0x9e3779b9u);
    var a21 = U64(idx ^ 21u, 21u * 0x9e3779b9u);
    var a22 = U64(idx ^ 22u, 22u * 0x9e3779b9u);
    var a23 = U64(idx ^ 23u, 23u * 0x9e3779b9u);
    var a24 = U64(idx ^ 24u, 24u * 0x9e3779b9u);

    for (var r: u32 = 0u; r < 24u; r = r + 1u) {
        let c0 = ux(ux(ux(ux(a00, a05), a10), a15), a20);
        let c1 = ux(ux(ux(ux(a01, a06), a11), a16), a21);
        let c2 = ux(ux(ux(ux(a02, a07), a12), a17), a22);
        let c3 = ux(ux(ux(ux(a03, a08), a13), a18), a23);
        let c4 = ux(ux(ux(ux(a04, a09), a14), a19), a24);

        let d0 = ux(c4, rlo(c1, 1u));
        let d1 = ux(c0, rlo(c2, 1u));
        let d2 = ux(c1, rlo(c3, 1u));
        let d3 = ux(c2, rlo(c4, 1u));
        let d4 = ux(c3, rlo(c0, 1u));

        // Theta + Rho + Pi fused with compile-time rotations!
        let b00 = ux(a00, d0);
        let b10 = rlo(ux(a01, d1), 1u);
        let b20 = rhi(ux(a02, d2), 62u);
        let b05 = rlo(ux(a03, d3), 28u);
        let b15 = rlo(ux(a04, d4), 27u);

        let b16 = rhi(ux(a05, d0), 36u);
        let b01 = rhi(ux(a06, d1), 44u);
        let b11 = rlo(ux(a07, d2), 6u);
        let b21 = rhi(ux(a08, d3), 55u);
        let b06 = rlo(ux(a09, d4), 20u);

        let b07 = rlo(ux(a10, d0), 3u);
        let b17 = rlo(ux(a11, d1), 10u);
        let b02 = rhi(ux(a12, d2), 43u);
        let b12 = rlo(ux(a13, d3), 25u);
        let b22 = rhi(ux(a14, d4), 39u);

        let b23 = rhi(ux(a15, d0), 41u);
        let b08 = rhi(ux(a16, d1), 45u);
        let b18 = rlo(ux(a17, d2), 15u);
        let b03 = rlo(ux(a18, d3), 21u);
        let b13 = rlo(ux(a19, d4), 8u);

        let b14 = rlo(ux(a20, d0), 18u);
        let b24 = rlo(ux(a21, d1), 2u);
        let b09 = rhi(ux(a22, d2), 61u);
        let b19 = rhi(ux(a23, d3), 56u);
        let b04 = rlo(ux(a24, d4), 14u);

        // Chi + Iota
        a00 = ux(uc(b00, b01, b02), U64(RC_LO[r], RC_HI[r]));
        a01 = uc(b01, b02, b03); a02 = uc(b02, b03, b04); a03 = uc(b03, b04, b00); a04 = uc(b04, b00, b01);
        a05 = uc(b05, b06, b07); a06 = uc(b06, b07, b08); a07 = uc(b07, b08, b09); a08 = uc(b08, b09, b05); a09 = uc(b09, b05, b06);
        a10 = uc(b10, b11, b12); a11 = uc(b11, b12, b13); a12 = uc(b12, b13, b14); a13 = uc(b13, b14, b10); a14 = uc(b14, b10, b11);
        a15 = uc(b15, b16, b17); a16 = uc(b16, b17, b18); a17 = uc(b17, b18, b19); a18 = uc(b18, b19, b15); a19 = uc(b19, b15, b16);
        a20 = uc(b20, b21, b22); a21 = uc(b21, b22, b23); a22 = uc(b22, b23, b24); a23 = uc(b23, b24, b20); a24 = uc(b24, b20, b21);
    }

    output_buf[base + 0u] = a00.lo; output_buf[base + 1u] = a00.hi;
    output_buf[base + 2u] = a01.lo; output_buf[base + 3u] = a01.hi;
    output_buf[base + 4u] = a02.lo; output_buf[base + 5u] = a02.hi;
    output_buf[base + 6u] = a03.lo; output_buf[base + 7u] = a03.hi;
}
