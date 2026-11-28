// Portable WebGPU (WGSL) Hashcaster-2 512-Instance Bit-Sliced Depth-12 Keccak-f[1600] Witness Generator
//
// Reads directly from flat `witness_k` (`t * 64 + slot`: `seg 0` = slots `0..25`, `seg 1` = slots `32..57`)
// or from a 4-round checkpoint buffer (`ckpt[seg * n_perms * 25 + t * 25 + lane]`), executes 4 or 12 standard
// 24-round Ethereum Keccak-f[1600] rounds, and writes coalesced 512-instance (32-pack) bit-sliced
// pre-`chi` states (`B = pi(rho(theta(A)))`) into 4-layer window slabs (`local_layer = 0..3`, reversed order
// matching GKR layer `d`):
//   `slab[((local_layer * n_blocks + blk) * 25600u) + j * 16u + (q >> 1u)]`
// where pack `q` (`0..31`) occupies the low/high 16 bits of word `q >> 1` and bit `i` (`0..15`) is instance `q*16 + i`.
//
// Strictly 2.0 KiB LDS (`s_lo[256]`, `s_hi[256]`) -> maximum CU occupancy & 100% coalesced VRAM stores!

struct Hc2WitnessParams {
    n_blocks: u32,      // n_perms / 512
    mode: u32,          // 0: full 12-rd from witness_k (writes ckpt4, ckpt8, d=0..3)
                        // 1: 4-rd from ckpt4 (writes d=4..7, r=4..8)
                        // 2: 4-rd from witness_k (writes d=8..11, r=0..4)
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Hc2WitnessParams;
@group(0) @binding(1) var<storage, read> witness_k: array<vec2<u32>>;     // n_perms * 64 K-elems
@group(0) @binding(2) var<storage, read_write> ckpt4: array<vec2<u32>>;   // 2 * n_perms * 25 K-elems
@group(0) @binding(3) var<storage, read_write> slab0: array<u32>;         // 4 * n_blocks * 25600 u32s
@group(0) @binding(4) var<storage, read_write> slab1: array<u32>;         // 4 * n_blocks * 25600 u32s

var<workgroup> s_lo: array<u32, 256>;
var<workgroup> s_hi: array<u32, 256>;

const RC_LO: array<u32, 24> = array<u32, 24>(
    0x00000001u, 0x00008082u, 0x0000808au, 0x80008000u,
    0x0000808bu, 0x80000001u, 0x80008081u, 0x00008009u,
    0x0000008au, 0x00000088u, 0x80008009u, 0x8000000au,
    0x8000808bu, 0x0000008bu, 0x00008089u, 0x00008003u,
    0x00008002u, 0x00000080u, 0x0000800au, 0x8000000au,
    0x80008081u, 0x00008080u, 0x80000001u, 0x80008008u,
);
const RC_HI: array<u32, 24> = array<u32, 24>(
    0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u,
    0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x80000000u, 0x80000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x00000000u, 0x80000000u,
);

fn rotl64(v: vec2<u32>, n: u32) -> vec2<u32> {
    if (n == 0u) {
        return v;
    } else if (n < 32u) {
        let r = 32u - n;
        return vec2<u32>((v.x << n) | (v.y >> r), (v.y << n) | (v.x >> r));
    } else if (n == 32u) {
        return vec2<u32>(v.y, v.x);
    } else {
        let s = n - 32u;
        let r = 32u - s;
        return vec2<u32>((v.y << s) | (v.x >> r), (v.x << s) | (v.y >> r));
    }
}

fn keccak_theta_rho_pi(s: array<vec2<u32>, 25>) -> array<vec2<u32>, 25> {
    let c0 = s[0] ^ s[5] ^ s[10] ^ s[15] ^ s[20];
    let c1 = s[1] ^ s[6] ^ s[11] ^ s[16] ^ s[21];
    let c2 = s[2] ^ s[7] ^ s[12] ^ s[17] ^ s[22];
    let c3 = s[3] ^ s[8] ^ s[13] ^ s[18] ^ s[23];
    let c4 = s[4] ^ s[9] ^ s[14] ^ s[19] ^ s[24];

    let d0 = c4 ^ rotl64(c1, 1u);
    let d1 = c0 ^ rotl64(c2, 1u);
    let d2 = c1 ^ rotl64(c3, 1u);
    let d3 = c2 ^ rotl64(c4, 1u);
    let d4 = c3 ^ rotl64(c0, 1u);

    var t: array<vec2<u32>, 25>;
    t[0]  = s[0]  ^ d0; t[5]  = s[5]  ^ d0; t[10] = s[10] ^ d0; t[15] = s[15] ^ d0; t[20] = s[20] ^ d0;
    t[1]  = s[1]  ^ d1; t[6]  = s[6]  ^ d1; t[11] = s[11] ^ d1; t[16] = s[16] ^ d1; t[21] = s[21] ^ d1;
    t[2]  = s[2]  ^ d2; t[7]  = s[7]  ^ d2; t[12] = s[12] ^ d2; t[17] = s[17] ^ d2; t[22] = s[22] ^ d2;
    t[3]  = s[3]  ^ d3; t[8]  = s[8]  ^ d3; t[13] = s[13] ^ d3; t[18] = s[18] ^ d3; t[23] = s[23] ^ d3;
    t[4]  = s[4]  ^ d4; t[9]  = s[9]  ^ d4; t[14] = s[14] ^ d4; t[19] = s[19] ^ d4; t[24] = s[24] ^ d4;

    var b: array<vec2<u32>, 25>;
    b[0]  = t[0];
    b[10] = rotl64(t[1], 1u);
    b[20] = rotl64(t[2], 62u);
    b[5]  = rotl64(t[3], 28u);
    b[15] = rotl64(t[4], 27u);
    b[16] = rotl64(t[5], 36u);
    b[1]  = rotl64(t[6], 44u);
    b[11] = rotl64(t[7], 6u);
    b[21] = rotl64(t[8], 55u);
    b[6]  = rotl64(t[9], 20u);
    b[7]  = rotl64(t[10], 3u);
    b[17] = rotl64(t[11], 10u);
    b[2]  = rotl64(t[12], 43u);
    b[12] = rotl64(t[13], 25u);
    b[22] = rotl64(t[14], 39u);
    b[23] = rotl64(t[15], 41u);
    b[8]  = rotl64(t[16], 45u);
    b[18] = rotl64(t[17], 15u);
    b[3]  = rotl64(t[18], 21u);
    b[13] = rotl64(t[19], 8u);
    b[14] = rotl64(t[20], 18u);
    b[24] = rotl64(t[21], 2u);
    b[9]  = rotl64(t[22], 61u);
    b[19] = rotl64(t[23], 56u);
    b[4]  = rotl64(t[24], 14u);
    return b;
}

fn keccak_chi_iota(b: array<vec2<u32>, 25>, rc_idx: u32) -> array<vec2<u32>, 25> {
    var s: array<vec2<u32>, 25>;
    for (var row: u32 = 0u; row < 5u; row = row + 1u) {
        let r = row * 5u;
        s[r + 0u] = b[r + 0u] ^ ((~b[r + 1u]) & b[r + 2u]);
        s[r + 1u] = b[r + 1u] ^ ((~b[r + 2u]) & b[r + 3u]);
        s[r + 2u] = b[r + 2u] ^ ((~b[r + 3u]) & b[r + 4u]);
        s[r + 3u] = b[r + 3u] ^ ((~b[r + 4u]) & b[r + 0u]);
        s[r + 4u] = b[r + 4u] ^ ((~b[r + 0u]) & b[r + 1u]);
    }
    s[0] ^= vec2<u32>(RC_LO[rc_idx], RC_HI[rc_idx]);
    return s;
}

// Transpose 256 instances (16 packs x 16 instances) of one 64-bit lane into 64 bit positions x 8 u32 words!
fn write_lane_bit_sliced(tid: u32, seg: u32, layer_base: u32, half_w_off: u32, lane: u32, val: vec2<u32>) {
    s_lo[tid] = val.x;
    s_hi[tid] = val.y;
    workgroupBarrier();

    // 256 threads = 64 z-bits (`z = tid >> 2`) x 4 word-pairs (`w = tid & 3`, each does `w` and `w + 4`)!
    let z = tid >> 2u;
    let w0 = tid & 3u;
    let is_hi = z >= 32u;
    let sh = z & 31u;
    let j = (lane << 6u) | z;
    let dst_base = layer_base + j * 16u + half_w_off;

    for (var pass_w: u32 = 0u; pass_w < 2u; pass_w = pass_w + 1u) {
        let w = w0 + pass_w * 4u; // 0..7 -> packs `2*w` and `2*w + 1`
        let p0_base = (w * 2u) * 16u;
        let p1_base = p0_base + 16u;
        var u0 = 0u;
        var u1 = 0u;
        if (is_hi) {
            for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                u0 |= ((s_hi[p0_base + i] >> sh) & 1u) << i;
                u1 |= ((s_hi[p1_base + i] >> sh) & 1u) << i;
            }
        } else {
            for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                u0 |= ((s_lo[p0_base + i] >> sh) & 1u) << i;
                u1 |= ((s_lo[p1_base + i] >> sh) & 1u) << i;
            }
        }
        let packed = u0 | (u1 << 16u);
        if (seg == 0u) {
            slab0[dst_base + w] = packed;
        } else {
            slab1[dst_base + w] = packed;
        }
    }
    workgroupBarrier();
}

// Dispatch: `(n_blocks, 2, 2)` where:
//   - `wid.x` = block index `g in 0..n_blocks`
//   - `wid.y` = segment `seg in 0..2` (`0` = input->mid, `1` = mid->out)
//   - `wid.z` = half-block `hb in 0..2` (`0` = packs 0..15, `1` = packs 16..31)
//   - `lid.x` = `0..255` = `pack_in_half * 16 + inst_in_pack`
@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let g = wid.x;
    let seg = wid.y;
    let hb = wid.z;
    let n_blocks = params.n_blocks;
    let mode = params.mode;

    let t = g * 512u + hb * 256u + tid;
    let n_perms = n_blocks * 512u;
    let half_w_off = hb * 8u;

    var s: array<vec2<u32>, 25>;
    if (mode == 1u) {
        let base = (seg * n_perms + t) * 25u;
        for (var l: u32 = 0u; l < 25u; l = l + 1u) {
            s[l] = ckpt4[base + l];
        }
    } else {
        let base = t * 64u + seg * 32u;
        for (var l: u32 = 0u; l < 25u; l = l + 1u) {
            s[l] = witness_k[base + l];
        }
    }

    let rc_base = seg * 12u;

    if (mode == 0u) {
        // Rounds 0..4 -> save ckpt4
        for (var r: u32 = 0u; r < 4u; r = r + 1u) {
            let b = keccak_theta_rho_pi(s);
            s = keccak_chi_iota(b, rc_base + r);
        }
        let ck_base = (seg * n_perms + t) * 25u;
        for (var l: u32 = 0u; l < 25u; l = l + 1u) {
            ckpt4[ck_base + l] = s[l];
        }
        // Rounds 4..8 (advance in registers — no ckpt8 needed!)
        for (var r: u32 = 4u; r < 8u; r = r + 1u) {
            let b = keccak_theta_rho_pi(s);
            s = keccak_chi_iota(b, rc_base + r);
        }
        // Rounds 8..12 -> write d = 3, 2, 1, 0 (`local_layer = 11 - r`)
        for (var r: u32 = 8u; r < 12u; r = r + 1u) {
            let b = keccak_theta_rho_pi(s);
            let local_layer = 11u - r; // r=8 -> 3, r=9 -> 2, r=10 -> 1, r=11 -> 0
            let layer_base = (local_layer * n_blocks + g) * 25600u;
            for (var l: u32 = 0u; l < 25u; l = l + 1u) {
                write_lane_bit_sliced(tid, seg, layer_base, half_w_off, l, b[l]);
            }
            if (r < 11u) {
                s = keccak_chi_iota(b, rc_base + r);
            }
        }
    } else {
        // mode == 1: r = 4..8 (`local_layer = 7 - r` -> d=4..7); mode == 2: r = 0..4 (`local_layer = 3 - r` -> d=8..11)
        let r_start = select(0u, 4u, mode == 1u);
        for (var ri: u32 = 0u; ri < 4u; ri = ri + 1u) {
            let r = r_start + ri;
            let b = keccak_theta_rho_pi(s);
            let local_layer = 3u - ri; // ri=0 -> 3, ri=1 -> 2, ri=2 -> 1, ri=3 -> 0
            let layer_base = (local_layer * n_blocks + g) * 25600u;
            for (var l: u32 = 0u; l < 25u; l = l + 1u) {
                write_lane_bit_sliced(tid, seg, layer_base, half_w_off, l, b[l]);
            }
            if (ri < 3u) {
                s = keccak_chi_iota(b, rc_base + r);
            }
        }
    }
}
