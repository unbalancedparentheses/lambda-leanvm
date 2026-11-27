// Portable WGSL Keccak-f[1600] benchmark (bit-interleaved or lo/hi u32 lanes, runs on any WebGPU/Vulkan/Metal GPU)
// Each invocation runs 24-round Keccak-f[1600] on 25 x 64-bit lanes (50 u32s).

@group(0) @binding(0) var<storage, read> input_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> output_buf: array<u32>;

struct U64 {
    lo: u32,
    hi: u32,
}

fn uxor(a: U64, b: U64) -> U64 {
    return U64(a.lo ^ b.lo, a.hi ^ b.hi);
}

fn uchi(a: U64, b: U64, c: U64) -> U64 {
    return U64(a.lo ^ ((~b.lo) & c.lo), a.hi ^ ((~b.hi) & c.hi));
}

fn rotl64(x: U64, r: u32) -> U64 {
    if (r == 0u) {
        return x;
    } else if (r < 32u) {
        return U64((x.lo << r) | (x.hi >> (32u - r)), (x.hi << r) | (x.lo >> (32u - r)));
    } else if (r == 32u) {
        return U64(x.hi, x.lo);
    } else {
        let s = r - 32u;
        return U64((x.hi << s) | (x.lo >> (32u - s)), (x.lo << s) | (x.hi >> (32u - s)));
    }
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

const RHO: array<u32, 24> = array<u32, 24>(
    1u, 3u, 6u, 10u, 15u, 21u, 28u, 36u,
    45u, 55u, 2u, 14u, 27u, 41u, 56u, 8u,
    25u, 43u, 62u, 18u, 39u, 61u, 20u, 44u
);

const PI: array<u32, 24> = array<u32, 24>(
    10u, 7u, 11u, 17u, 18u, 3u, 5u, 16u,
    8u, 21u, 24u, 4u, 15u, 23u, 19u, 13u,
    12u, 2u, 20u, 14u, 22u, 9u, 6u, 1u
);

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = arrayLength(&output_buf) / 8u;
    if (idx >= total) {
        return;
    }

    // Initialize 25-lane Keccak state from 8 input u32s (32 bytes = 256-bit leaf/node)
    var s: array<U64, 25>;
    let base = idx * 8u;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        s[i] = U64(input_buf[base + 2u * i], input_buf[base + 2u * i + 1u]);
    }
    for (var i: u32 = 4u; i < 25u; i = i + 1u) {
        s[i] = U64(idx ^ i, i * 0x9e3779b9u);
    }

    for (var round: u32 = 0u; round < 24u; round = round + 1u) {
        // Theta
        var c: array<U64, 5>;
        for (var x: u32 = 0u; x < 5u; x = x + 1u) {
            c[x] = uxor(uxor(uxor(uxor(s[x], s[x + 5u]), s[x + 10u]), s[x + 15u]), s[x + 20u]);
        }
        for (var x: u32 = 0u; x < 5u; x = x + 1u) {
            let d = uxor(c[(x + 4u) % 5u], rotl64(c[(x + 1u) % 5u], 1u));
            for (var y: u32 = 0u; y < 25u; y = y + 5u) {
                s[x + y] = uxor(s[x + y], d);
            }
        }

        // Rho & Pi
        var current = s[1];
        for (var i: u32 = 0u; i < 24u; i = i + 1u) {
            let j = PI[i];
            let tmp = s[j];
            s[j] = rotl64(current, RHO[i]);
            current = tmp;
        }

        // Chi
        for (var y: u32 = 0u; y < 25u; y = y + 5u) {
            let t0 = s[y];
            let t1 = s[y + 1u];
            let t2 = s[y + 2u];
            let t3 = s[y + 3u];
            let t4 = s[y + 4u];
            s[y]      = uchi(t0, t1, t2);
            s[y + 1u] = uchi(t1, t2, t3);
            s[y + 2u] = uchi(t2, t3, t4);
            s[y + 3u] = uchi(t3, t4, t0);
            s[y + 4u] = uchi(t4, t0, t1);
        }

        // Iota
        s[0] = uxor(s[0], U64(RC_LO[round], RC_HI[round]));
    }

    // Write 32-byte digest (8 u32s)
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        output_buf[base + 2u * i] = s[i].lo;
        output_buf[base + 2u * i + 1u] = s[i].hi;
    }
}
