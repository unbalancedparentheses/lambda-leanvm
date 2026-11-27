// Bit-packed GF(2) Matrix Multiply: C[128 x N] = W[128 x 1600] * P[1600 x N] (mod 2)
// Exact shape of leanVM's Keccak GKR layer outer-product bottleneck!
// W is stored as 128 rows x 50 u32s (1600 bits per row).
// P is stored column-major as N columns x 50 u32s (1600 bits per column).
// C is stored as N columns x 4 u32s (128 bits per column).
// Uses workgroup shared-memory tiling of W so W is loaded once per workgroup.

struct Params {
    n_cols: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_mat: array<u32>; // 128 * 50 u32s = 25.6 KB
@group(0) @binding(2) var<storage, read> p_mat: array<u32>; // N * 50 u32s
@group(0) @binding(3) var<storage, read_write> c_mat: array<u32>; // N * 4 u32s

// Tile 32 rows of W x 50 u32s = 1600 u32s = 6.4 KB in LDS (shared memory)
var<workgroup> w_tile: array<u32, 1600>;

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let col = wid.x * 64u + lid.x;
    let valid = col < params.n_cols;

    // Load P column (50 u32s = 1600 bits) into registers
    var p_col: array<u32, 50>;
    if (valid) {
        let p_base = col * 50u;
        for (var k: u32 = 0u; k < 50u; k = k + 1u) {
            p_col[k] = p_mat[p_base + k];
        }
    }

    var out_words: array<u32, 4>;

    // Process 128 rows in 4 chunks of 32 rows (each chunk produces 1 u32 of output)
    for (var chunk: u32 = 0u; chunk < 4u; chunk = chunk + 1u) {
        let w_chunk_base = chunk * 1600u;
        // Cooperative load of 1600 u32s by 64 threads (25 u32s per thread)
        for (var i: u32 = lid.x; i < 1600u; i = i + 64u) {
            w_tile[i] = w_mat[w_chunk_base + i];
        }
        workgroupBarrier();

        var acc_word: u32 = 0u;
        if (valid) {
            for (var r: u32 = 0u; r < 32u; r = r + 1u) {
                let row_off = r * 50u;
                var parity_acc: u32 = 0u;
                for (var k: u32 = 0u; k < 50u; k = k + 1u) {
                    parity_acc ^= (w_tile[row_off + k] & p_col[k]);
                }
                let bit = countOneBits(parity_acc) & 1u;
                acc_word |= (bit << r);
            }
        }
        out_words[chunk] = acc_word;
        workgroupBarrier();
    }

    if (valid) {
        let c_base = col * 4u;
        c_mat[c_base] = out_words[0];
        c_mat[c_base + 1u] = out_words[1];
        c_mat[c_base + 2u] = out_words[2];
        c_mat[c_base + 3u] = out_words[3];
    }
}
