// Portable WebGPU (WGSL) Standard 24-Round Keccak-f[1600], Keccak-384 / SHA3-384 Merkle Tree,
// & Direct Depth-12 Bit-Transposed Keccak Witness Generator for `Keccak-WARP-v1`.
//
// Strictly standard 24-round Ethereum Keccak-f[1600] throughout!
// Bit-exact with `prototypes/keccak-warp-v1/src/keccak384.rs` and `merkle.rs`:
//   - Rate = 104 bytes (13 u64 lanes), Capacity = 96 bytes (768 bits), Digest = 48 bytes (12 u32s = 6 u64 lanes)
//   - Domain-separated Merkle leaves:   `0x00 || payload`, pad `pad_byte` (0x01 Keccak-384 / 0x06 SHA3-384) ... `0x80`
//   - Domain-separated Merkle internal: `0x01 || left(48B) || right(48B)`, pad `pad_byte` at byte 97, `0x80` at byte 103
//   - Depth-12 witness gen: produces all 12 bit-transposed pre-Chi layer states `[u16; 1600]` per half-pack
//     in two VRAM slabs (`slab0`: layers 0..6, `slab1`: layers 6..12) + `witness_k` (`[u64; 64]` per perm).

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

fn rlo(x: vec2<u32>, r: u32) -> vec2<u32> {
    let nr = 32u - r;
    return vec2<u32>((x.x << r) | (x.y >> nr), (x.y << r) | (x.x >> nr));
}

fn rhi(x: vec2<u32>, r: u32) -> vec2<u32> {
    let s = r - 32u;
    let ns = 32u - s;
    return vec2<u32>((x.y << s) | (x.x >> ns), (x.x << s) | (x.y >> ns));
}

fn chi(a: vec2<u32>, b: vec2<u32>, c: vec2<u32>) -> vec2<u32> {
    return a ^ ((~b) & c);
}

fn keccak_f1600(s: ptr<function, array<vec2<u32>, 25>>) {
    var a00 = (*s)[0];  var a01 = (*s)[1];  var a02 = (*s)[2];  var a03 = (*s)[3];  var a04 = (*s)[4];
    var a05 = (*s)[5];  var a06 = (*s)[6];  var a07 = (*s)[7];  var a08 = (*s)[8];  var a09 = (*s)[9];
    var a10 = (*s)[10]; var a11 = (*s)[11]; var a12 = (*s)[12]; var a13 = (*s)[13]; var a14 = (*s)[14];
    var a15 = (*s)[15]; var a16 = (*s)[16]; var a17 = (*s)[17]; var a18 = (*s)[18]; var a19 = (*s)[19];
    var a20 = (*s)[20]; var a21 = (*s)[21]; var a22 = (*s)[22]; var a23 = (*s)[23]; var a24 = (*s)[24];

    for (var r: u32 = 0u; r < 24u; r = r + 1u) {
        let c0 = a00 ^ a05 ^ a10 ^ a15 ^ a20;
        let c1 = a01 ^ a06 ^ a11 ^ a16 ^ a21;
        let c2 = a02 ^ a07 ^ a12 ^ a17 ^ a22;
        let c3 = a03 ^ a08 ^ a13 ^ a18 ^ a23;
        let c4 = a04 ^ a09 ^ a14 ^ a19 ^ a24;

        let d0 = c4 ^ rlo(c1, 1u);
        let d1 = c0 ^ rlo(c2, 1u);
        let d2 = c1 ^ rlo(c3, 1u);
        let d3 = c2 ^ rlo(c4, 1u);
        let d4 = c3 ^ rlo(c0, 1u);

        let b00 = a00 ^ d0;
        let b10 = rlo(a01 ^ d1, 1u);
        let b20 = rhi(a02 ^ d2, 62u);
        let b05 = rlo(a03 ^ d3, 28u);
        let b15 = rlo(a04 ^ d4, 27u);

        let b16 = rhi(a05 ^ d0, 36u);
        let b01 = rhi(a06 ^ d1, 44u);
        let b11 = rlo(a07 ^ d2, 6u);
        let b21 = rhi(a08 ^ d3, 55u);
        let b06 = rlo(a09 ^ d4, 20u);

        let b07 = rlo(a10 ^ d0, 3u);
        let b17 = rlo(a11 ^ d1, 10u);
        let b02 = rhi(a12 ^ d2, 43u);
        let b12 = rlo(a13 ^ d3, 25u);
        let b22 = rhi(a14 ^ d4, 39u);

        let b23 = rhi(a15 ^ d0, 41u);
        let b08 = rhi(a16 ^ d1, 45u);
        let b18 = rlo(a17 ^ d2, 15u);
        let b03 = rlo(a18 ^ d3, 21u);
        let b13 = rlo(a19 ^ d4, 8u);

        let b14 = rlo(a20 ^ d0, 18u);
        let b24 = rlo(a21 ^ d1, 2u);
        let b09 = rhi(a22 ^ d2, 61u);
        let b19 = rhi(a23 ^ d3, 56u);
        let b04 = rlo(a24 ^ d4, 14u);

        a00 = chi(b00, b01, b02) ^ vec2<u32>(RC_LO[r], RC_HI[r]);
        a01 = chi(b01, b02, b03); a02 = chi(b02, b03, b04); a03 = chi(b03, b04, b00); a04 = chi(b04, b00, b01);
        a05 = chi(b05, b06, b07); a06 = chi(b06, b07, b08); a07 = chi(b07, b08, b09); a08 = chi(b08, b09, b05); a09 = chi(b09, b05, b06);
        a10 = chi(b10, b11, b12); a11 = chi(b11, b12, b13); a12 = chi(b12, b13, b14); a13 = chi(b13, b14, b10); a14 = chi(b14, b10, b11);
        a15 = chi(b15, b16, b17); a16 = chi(b16, b17, b18); a17 = chi(b17, b18, b19); a18 = chi(b18, b19, b15); a19 = chi(b19, b15, b16);
        a20 = chi(b20, b21, b22); a21 = chi(b21, b22, b23); a22 = chi(b22, b23, b24); a23 = chi(b23, b24, b20); a24 = chi(b24, b20, b21);
    }

    (*s)[0]  = a00; (*s)[1]  = a01; (*s)[2]  = a02; (*s)[3]  = a03; (*s)[4]  = a04;
    (*s)[5]  = a05; (*s)[6]  = a06; (*s)[7]  = a07; (*s)[8]  = a08; (*s)[9]  = a09;
    (*s)[10] = a10; (*s)[11] = a11; (*s)[12] = a12; (*s)[13] = a13; (*s)[14] = a14;
    (*s)[15] = a15; (*s)[16] = a16; (*s)[17] = a17; (*s)[18] = a18; (*s)[19] = a19;
    (*s)[20] = a20; (*s)[21] = a21; (*s)[22] = a22; (*s)[23] = a23; (*s)[24] = a24;
}

// =============================================================================
// Entry 1: Keccak-384 / SHA3-384 Merkle Leaf Hashing (`0x00 || payload`, 104B rate)
// =============================================================================

struct LeafParams {
    n_leaves: u32,
    stride_u32: u32,    // payload size in u32 words (e.g. 128 for 512B K leaf, 512 for 2048B E256 leaf)
    pad_byte: u32,      // 0x01 for Keccak-384 Merkle, 0x06 for FIPS-202 SHA3-384
    leaf_offset: u32,   // output offset in leaves (supports split >1GiB buffers!)
}

@group(0) @binding(0) var<uniform> l_params: LeafParams;
@group(0) @binding(1) var<storage, read> leaf_payloads: array<u32>;
@group(0) @binding(2) var<storage, read_write> leaf_digests: array<u32>; // 12 u32s (48B) per leaf

fn read_stream_word(base: u32, stride_u32: u32, w_idx: u32, pad_byte: u32) -> u32 {
    if (w_idx == 0u) {
        return leaf_payloads[base] << 8u;
    } else if (w_idx < stride_u32) {
        return (leaf_payloads[base + w_idx - 1u] >> 24u) | (leaf_payloads[base + w_idx] << 8u);
    } else if (w_idx == stride_u32) {
        return (leaf_payloads[base + stride_u32 - 1u] >> 24u) | (pad_byte << 8u);
    } else {
        return 0u;
    }
}

@compute @workgroup_size(128)
fn hash_leaves_384(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= l_params.n_leaves) {
        return;
    }
    let stride_u32 = l_params.stride_u32;
    let pad_byte = l_params.pad_byte;
    let base = idx * stride_u32;

    var st: array<vec2<u32>, 25>;
    for (var i: u32 = 0u; i < 25u; i = i + 1u) {
        st[i] = vec2<u32>(0u, 0u);
    }

    let full_blocks = stride_u32 / 26u;
    let tail_u32 = stride_u32 - full_blocks * 26u;

    for (var blk: u32 = 0u; blk < full_blocks; blk = blk + 1u) {
        let bw = blk * 26u;
        for (var lane: u32 = 0u; lane < 13u; lane = lane + 1u) {
            let lo = read_stream_word(base, stride_u32, bw + lane * 2u, pad_byte);
            let hi = read_stream_word(base, stride_u32, bw + lane * 2u + 1u, pad_byte);
            st[lane] ^= vec2<u32>(lo, hi);
        }
        keccak_f1600(&st);
    }

    // Final padded block
    let bw = full_blocks * 26u;
    for (var lane: u32 = 0u; lane < 13u; lane = lane + 1u) {
        let w0 = lane * 2u;
        let w1 = w0 + 1u;
        var lo = 0u;
        var hi = 0u;
        if (w0 <= tail_u32) {
            lo = read_stream_word(base, stride_u32, bw + w0, pad_byte);
        }
        if (w1 <= tail_u32) {
            hi = read_stream_word(base, stride_u32, bw + w1, pad_byte);
        }
        st[lane] ^= vec2<u32>(lo, hi);
    }
    st[12].y ^= 0x80000000u;
    keccak_f1600(&st);

    let obase = (l_params.leaf_offset + idx) * 12u;
    for (var lane: u32 = 0u; lane < 6u; lane = lane + 1u) {
        leaf_digests[obase + lane * 2u] = st[lane].x;
        leaf_digests[obase + lane * 2u + 1u] = st[lane].y;
    }
}

// =============================================================================
// Entry 2: Keccak-384 / SHA3-384 Merkle Internal Compression (`0x01 || L(48B) || R(48B)`)
// =============================================================================

struct LevelParams {
    n_parents: u32,
    pad_byte: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> lv_params: LevelParams;
@group(0) @binding(1) var<storage, read> child_digests: array<u32>;
@group(0) @binding(2) var<storage, read_write> parent_digests: array<u32>;

@compute @workgroup_size(128)
fn hash_level_384(@builtin(global_invocation_id) gid: vec3<u32>) {
    let node = gid.x;
    if (node >= lv_params.n_parents) {
        return;
    }
    let lbase = node * 24u;
    let rbase = lbase + 12u;
    let l0  = child_digests[lbase + 0u];  let l1  = child_digests[lbase + 1u];
    let l2  = child_digests[lbase + 2u];  let l3  = child_digests[lbase + 3u];
    let l4  = child_digests[lbase + 4u];  let l5  = child_digests[lbase + 5u];
    let l6  = child_digests[lbase + 6u];  let l7  = child_digests[lbase + 7u];
    let l8  = child_digests[lbase + 8u];  let l9  = child_digests[lbase + 9u];
    let l10 = child_digests[lbase + 10u]; let l11 = child_digests[lbase + 11u];

    let r0  = child_digests[rbase + 0u];  let r1  = child_digests[rbase + 1u];
    let r2  = child_digests[rbase + 2u];  let r3  = child_digests[rbase + 3u];
    let r4  = child_digests[rbase + 4u];  let r5  = child_digests[rbase + 5u];
    let r6  = child_digests[rbase + 6u];  let r7  = child_digests[rbase + 7u];
    let r8  = child_digests[rbase + 8u];  let r9  = child_digests[rbase + 9u];
    let r10 = child_digests[rbase + 10u]; let r11 = child_digests[rbase + 11u];

    var st: array<vec2<u32>, 25>;
    st[0]  = vec2<u32>(0x01u | (l0 << 8u),          (l0 >> 24u) | (l1 << 8u));
    st[1]  = vec2<u32>((l1 >> 24u) | (l2 << 8u),    (l2 >> 24u) | (l3 << 8u));
    st[2]  = vec2<u32>((l3 >> 24u) | (l4 << 8u),    (l4 >> 24u) | (l5 << 8u));
    st[3]  = vec2<u32>((l5 >> 24u) | (l6 << 8u),    (l6 >> 24u) | (l7 << 8u));
    st[4]  = vec2<u32>((l7 >> 24u) | (l8 << 8u),    (l8 >> 24u) | (l9 << 8u));
    st[5]  = vec2<u32>((l9 >> 24u) | (l10 << 8u),   (l10 >> 24u) | (l11 << 8u));
    st[6]  = vec2<u32>((l11 >> 24u) | (r0 << 8u),   (r0 >> 24u) | (r1 << 8u));
    st[7]  = vec2<u32>((r1 >> 24u) | (r2 << 8u),    (r2 >> 24u) | (r3 << 8u));
    st[8]  = vec2<u32>((r3 >> 24u) | (r4 << 8u),    (r4 >> 24u) | (r5 << 8u));
    st[9]  = vec2<u32>((r5 >> 24u) | (r6 << 8u),    (r6 >> 24u) | (r7 << 8u));
    st[10] = vec2<u32>((r7 >> 24u) | (r8 << 8u),    (r8 >> 24u) | (r9 << 8u));
    st[11] = vec2<u32>((r9 >> 24u) | (r10 << 8u),   (r10 >> 24u) | (r11 << 8u));
    st[12] = vec2<u32>((r11 >> 24u) | (lv_params.pad_byte << 8u), 0x80000000u);
    for (var i: u32 = 13u; i < 25u; i = i + 1u) {
        st[i] = vec2<u32>(0u, 0u);
    }
    keccak_f1600(&st);

    let obase = node * 12u;
    for (var lane: u32 = 0u; lane < 6u; lane = lane + 1u) {
        parent_digests[obase + lane * 2u] = st[lane].x;
        parent_digests[obase + lane * 2u + 1u] = st[lane].y;
    }
}

// =============================================================================
// Entry 3: NIST FIPS-202 SHA3-384 Single-Block Test Vector Check (`0x06` / `0x80`)
// =============================================================================

struct Sha3TestParams {
    msg_len: u32,
    pad_byte: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> s3_params: Sha3TestParams;
@group(0) @binding(1) var<storage, read> s3_in: array<u32>;
@group(0) @binding(2) var<storage, read_write> s3_out: array<u32>;

@compute @workgroup_size(1)
fn sha3_384_single_block() {
    var st: array<vec2<u32>, 25>;
    for (var i: u32 = 0u; i < 25u; i = i + 1u) { st[i] = vec2<u32>(0u, 0u); }
    var blk: array<u32, 26>;
    for (var i: u32 = 0u; i < 26u; i = i + 1u) { blk[i] = 0u; }
    let len = s3_params.msg_len;
    for (var b: u32 = 0u; b < len; b = b + 1u) {
        let w = s3_in[b >> 2u];
        let byte_val = (w >> ((b & 3u) * 8u)) & 0xffu;
        blk[b >> 2u] |= byte_val << ((b & 3u) * 8u);
    }
    blk[len >> 2u] ^= s3_params.pad_byte << ((len & 3u) * 8u);
    blk[25] ^= 0x80000000u;
    for (var lane: u32 = 0u; lane < 13u; lane = lane + 1u) {
        st[lane] = vec2<u32>(blk[lane * 2u], blk[lane * 2u + 1u]);
    }
    keccak_f1600(&st);
    for (var lane: u32 = 0u; lane < 6u; lane = lane + 1u) {
        s3_out[lane * 2u] = st[lane].x;
        s3_out[lane * 2u + 1u] = st[lane].y;
    }
}

// =============================================================================
// Entry 4: Direct Depth-12 Bit-Transposed Keccak-f[1600] Witness Generator
// =============================================================================
// Processes 16 packs (256 permutations) per workgroup (`pack_in_wg = tid >> 4`, `i = tid & 15`).
// Batches 4 lanes at a time in 8 KiB LDS (0 bank conflicts via uniform broadcast) -> 100% coalesced writes!

struct WitnessGenParams {
    n_packs: u32,      // 2^(b - 4)
    n_half_packs: u32, // 2^(b - 3) = 2 * n_packs
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> wg_params: WitnessGenParams;
@group(0) @binding(1) var<storage, read> in_states: array<vec2<u32>>;        // n_perms * 25 u64s
@group(0) @binding(2) var<storage, read_write> slab0: array<u32>;            // layers 0..6
@group(0) @binding(3) var<storage, read_write> slab1: array<u32>;            // layers 6..12
@group(0) @binding(4) var<storage, read_write> witness_k: array<vec2<u32>>;  // n_perms * 64 u64s

// 8 KiB LDS: 4 lanes x 16 packs x 16 perms x 2 (lo/hi) = 2,048 u32s
var<workgroup> tr_lo: array<u32, 1024>;
var<workgroup> tr_hi: array<u32, 1024>;

fn store_4_lanes(
    layer: u32,
    hp: u32,
    n_half_packs: u32,
    lane_base: u32,
    count: u32,
    pack_in_wg: u32,
    t: u32,
    in_bounds: bool,
    v0: vec2<u32>, v1: vec2<u32>, v2: vec2<u32>, v3: vec2<u32>,
) {
    let pbase = pack_in_wg * 16u + t;
    tr_lo[0u * 256u + pbase] = v0.x; tr_hi[0u * 256u + pbase] = v0.y;
    tr_lo[1u * 256u + pbase] = v1.x; tr_hi[1u * 256u + pbase] = v1.y;
    tr_lo[2u * 256u + pbase] = v2.x; tr_hi[2u * 256u + pbase] = v2.y;
    tr_lo[3u * 256u + pbase] = v3.x; tr_hi[3u * 256u + pbase] = v3.y;
    workgroupBarrier();

    if (in_bounds) {
        let z0 = t * 2u;
        let z1 = z0 + 1u;
        let is_slab1 = layer >= 6u;
        let local_layer = select(layer, layer - 6u, is_slab1);
        let hp_base = (local_layer * n_half_packs + hp) * 800u;

        for (var lx: u32 = 0u; lx < count; lx = lx + 1u) {
            let lds_base = lx * 256u + pack_in_wg * 16u;
            var lo_out = 0u;
            var hi_out = 0u;
            for (var k: u32 = 0u; k < 16u; k = k + 1u) {
                let wl = tr_lo[lds_base + k];
                let wh = tr_hi[lds_base + k];
                lo_out |= (((wl >> z0) & 1u) << k) | (((wl >> z1) & 1u) << (16u + k));
                hi_out |= (((wh >> z0) & 1u) << k) | (((wh >> z1) & 1u) << (16u + k));
            }
            let lane = lane_base + lx;
            let dst = hp_base + lane * 32u + t;
            if (is_slab1) {
                slab1[dst] = lo_out;
                slab1[dst + 16u] = hi_out;
            } else {
                slab0[dst] = lo_out;
                slab0[dst + 16u] = hi_out;
            }
        }
    }
    workgroupBarrier();
}

@compute @workgroup_size(256)
fn keccak_witness_gen_depth12(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let pack_in_wg = tid >> 4u;
    let i_in_pack = tid & 15u;
    let pack = wid.x * 16u + pack_in_wg;
    let in_bounds = pack < wg_params.n_packs;
    let perm = (pack << 4u) | i_in_pack;
    let n_packs = wg_params.n_packs;
    let n_half_packs = wg_params.n_half_packs;

    var a00 = vec2<u32>(0u); var a01 = vec2<u32>(0u); var a02 = vec2<u32>(0u); var a03 = vec2<u32>(0u); var a04 = vec2<u32>(0u);
    var a05 = vec2<u32>(0u); var a06 = vec2<u32>(0u); var a07 = vec2<u32>(0u); var a08 = vec2<u32>(0u); var a09 = vec2<u32>(0u);
    var a10 = vec2<u32>(0u); var a11 = vec2<u32>(0u); var a12 = vec2<u32>(0u); var a13 = vec2<u32>(0u); var a14 = vec2<u32>(0u);
    var a15 = vec2<u32>(0u); var a16 = vec2<u32>(0u); var a17 = vec2<u32>(0u); var a18 = vec2<u32>(0u); var a19 = vec2<u32>(0u);
    var a20 = vec2<u32>(0u); var a21 = vec2<u32>(0u); var a22 = vec2<u32>(0u); var a23 = vec2<u32>(0u); var a24 = vec2<u32>(0u);

    if (in_bounds) {
        let ib = perm * 25u;
        a00 = in_states[ib + 0u];  a01 = in_states[ib + 1u];  a02 = in_states[ib + 2u];  a03 = in_states[ib + 3u];  a04 = in_states[ib + 4u];
        a05 = in_states[ib + 5u];  a06 = in_states[ib + 6u];  a07 = in_states[ib + 7u];  a08 = in_states[ib + 8u];  a09 = in_states[ib + 9u];
        a10 = in_states[ib + 10u]; a11 = in_states[ib + 11u]; a12 = in_states[ib + 12u]; a13 = in_states[ib + 13u]; a14 = in_states[ib + 14u];
        a15 = in_states[ib + 15u]; a16 = in_states[ib + 16u]; a17 = in_states[ib + 17u]; a18 = in_states[ib + 18u]; a19 = in_states[ib + 19u];
        a20 = in_states[ib + 20u]; a21 = in_states[ib + 21u]; a22 = in_states[ib + 22u]; a23 = in_states[ib + 23u]; a24 = in_states[ib + 24u];

        let wb = perm * 64u;
        witness_k[wb + 0u]  = a00; witness_k[wb + 1u]  = a01; witness_k[wb + 2u]  = a02; witness_k[wb + 3u]  = a03; witness_k[wb + 4u]  = a04;
        witness_k[wb + 5u]  = a05; witness_k[wb + 6u]  = a06; witness_k[wb + 7u]  = a07; witness_k[wb + 8u]  = a08; witness_k[wb + 9u]  = a09;
        witness_k[wb + 10u] = a10; witness_k[wb + 11u] = a11; witness_k[wb + 12u] = a12; witness_k[wb + 13u] = a13; witness_k[wb + 14u] = a14;
        witness_k[wb + 15u] = a15; witness_k[wb + 16u] = a16; witness_k[wb + 17u] = a17; witness_k[wb + 18u] = a18; witness_k[wb + 19u] = a19;
        witness_k[wb + 20u] = a20; witness_k[wb + 21u] = a21; witness_k[wb + 22u] = a22; witness_k[wb + 23u] = a23; witness_k[wb + 24u] = a24;
    }

    let zero = vec2<u32>(0u, 0u);
    for (var r: u32 = 0u; r < 24u; r = r + 1u) {
        let c0 = a00 ^ a05 ^ a10 ^ a15 ^ a20;
        let c1 = a01 ^ a06 ^ a11 ^ a16 ^ a21;
        let c2 = a02 ^ a07 ^ a12 ^ a17 ^ a22;
        let c3 = a03 ^ a08 ^ a13 ^ a18 ^ a23;
        let c4 = a04 ^ a09 ^ a14 ^ a19 ^ a24;

        let d0 = c4 ^ rlo(c1, 1u);
        let d1 = c0 ^ rlo(c2, 1u);
        let d2 = c1 ^ rlo(c3, 1u);
        let d3 = c2 ^ rlo(c4, 1u);
        let d4 = c3 ^ rlo(c0, 1u);

        let b00 = a00 ^ d0;
        let b10 = rlo(a01 ^ d1, 1u);
        let b20 = rhi(a02 ^ d2, 62u);
        let b05 = rlo(a03 ^ d3, 28u);
        let b15 = rlo(a04 ^ d4, 27u);

        let b16 = rhi(a05 ^ d0, 36u);
        let b01 = rhi(a06 ^ d1, 44u);
        let b11 = rlo(a07 ^ d2, 6u);
        let b21 = rhi(a08 ^ d3, 55u);
        let b06 = rlo(a09 ^ d4, 20u);

        let b07 = rlo(a10 ^ d0, 3u);
        let b17 = rlo(a11 ^ d1, 10u);
        let b02 = rhi(a12 ^ d2, 43u);
        let b12 = rlo(a13 ^ d3, 25u);
        let b22 = rhi(a14 ^ d4, 39u);

        let b23 = rhi(a15 ^ d0, 41u);
        let b08 = rhi(a16 ^ d1, 45u);
        let b18 = rlo(a17 ^ d2, 15u);
        let b03 = rlo(a18 ^ d3, 21u);
        let b13 = rlo(a19 ^ d4, 8u);

        let b14 = rlo(a20 ^ d0, 18u);
        let b24 = rlo(a21 ^ d1, 2u);
        let b09 = rhi(a22 ^ d2, 61u);
        let b19 = rhi(a23 ^ d3, 56u);
        let b04 = rlo(a24 ^ d4, 14u);

        let is_seg1 = r >= 12u;
        let layer = select(11u - r, 23u - r, is_seg1);
        let hp = select(pack, n_packs + pack, is_seg1);

        store_4_lanes(layer, hp, n_half_packs, 0u,  4u, pack_in_wg, i_in_pack, in_bounds, b00, b01, b02, b03);
        store_4_lanes(layer, hp, n_half_packs, 4u,  4u, pack_in_wg, i_in_pack, in_bounds, b04, b05, b06, b07);
        store_4_lanes(layer, hp, n_half_packs, 8u,  4u, pack_in_wg, i_in_pack, in_bounds, b08, b09, b10, b11);
        store_4_lanes(layer, hp, n_half_packs, 12u, 4u, pack_in_wg, i_in_pack, in_bounds, b12, b13, b14, b15);
        store_4_lanes(layer, hp, n_half_packs, 16u, 4u, pack_in_wg, i_in_pack, in_bounds, b16, b17, b18, b19);
        store_4_lanes(layer, hp, n_half_packs, 20u, 4u, pack_in_wg, i_in_pack, in_bounds, b20, b21, b22, b23);
        store_4_lanes(layer, hp, n_half_packs, 24u, 1u, pack_in_wg, i_in_pack, in_bounds, b24, zero, zero, zero);

        a00 = chi(b00, b01, b02) ^ vec2<u32>(RC_LO[r], RC_HI[r]);
        a01 = chi(b01, b02, b03); a02 = chi(b02, b03, b04); a03 = chi(b03, b04, b00); a04 = chi(b04, b00, b01);
        a05 = chi(b05, b06, b07); a06 = chi(b06, b07, b08); a07 = chi(b07, b08, b09); a08 = chi(b08, b09, b05); a09 = chi(b09, b05, b06);
        a10 = chi(b10, b11, b12); a11 = chi(b11, b12, b13); a12 = chi(b12, b13, b14); a13 = chi(b13, b14, b10); a14 = chi(b14, b10, b11);
        a15 = chi(b15, b16, b17); a16 = chi(b16, b17, b18); a17 = chi(b17, b18, b19); a18 = chi(b18, b19, b15); a19 = chi(b19, b15, b16);
        a20 = chi(b20, b21, b22); a21 = chi(b21, b22, b23); a22 = chi(b22, b23, b24); a23 = chi(b23, b24, b20); a24 = chi(b24, b20, b21);

        if (r == 11u && in_bounds) {
            let wb = perm * 64u + 32u;
            witness_k[wb + 0u]  = a00; witness_k[wb + 1u]  = a01; witness_k[wb + 2u]  = a02; witness_k[wb + 3u]  = a03; witness_k[wb + 4u]  = a04;
            witness_k[wb + 5u]  = a05; witness_k[wb + 6u]  = a06; witness_k[wb + 7u]  = a07; witness_k[wb + 8u]  = a08; witness_k[wb + 9u]  = a09;
            witness_k[wb + 10u] = a10; witness_k[wb + 11u] = a11; witness_k[wb + 12u] = a12; witness_k[wb + 13u] = a13; witness_k[wb + 14u] = a14;
            witness_k[wb + 15u] = a15; witness_k[wb + 16u] = a16; witness_k[wb + 17u] = a17; witness_k[wb + 18u] = a18; witness_k[wb + 19u] = a19;
            witness_k[wb + 20u] = a20; witness_k[wb + 21u] = a21; witness_k[wb + 22u] = a22; witness_k[wb + 23u] = a23; witness_k[wb + 24u] = a24;
        }
    }

    if (in_bounds) {
        let wb = perm * 64u;
        witness_k[wb + 26u] = a00;
        witness_k[wb + 27u] = a01;
    }
}
