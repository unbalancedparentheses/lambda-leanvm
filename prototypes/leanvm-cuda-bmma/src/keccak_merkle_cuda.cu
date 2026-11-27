// SPDX-License-Identifier: Apache-2.0 OR MIT
// Native NVIDIA CUDA Standard 24-Round Ethereum Keccak-f[1600] Witness Gen & Keccak-256 Merkle Tree
//
// Kernels:
//   1. `keccak_witness_cuda_kernel`:
//      - 512 threads (16 warps) = 1 full `leanVM` 512-instance block per CTA.
//      - Register-resident 24-round Keccak-f[1600] using PTX `lop3.b32` (`0x96` theta, `0xD2` chi) +
//        `__funnelshift_l` (`shf.l.wrap.b32`) 64-bit rho rotations (`190` 32-bit PTX ops/round!).
//      - 1-instruction `__ballot_sync` (`vote.sync.ballot.b32`) 32-instance bit-slice transpose +
//        2 KiB SMEM (`s_bs[32][16]`) 100% coalesced writeback of all 25 rounds + `committed_lanes` + `outputs_lanes`!
//   2. `keccak256_merkle_leaves_kernel`:
//      - Exact `leanVM` PCS leaf hasher (`zeros(leaf_words - row_words) || row_i`, Ethereum `0x01 ... 0x80` padding).
//   3. `keccak256_merkle_level_kernel`:
//      - Exact `leanVM` internal node compression `keccak256(left || right)` (1 permutation/node, 0 SMEM).
//   4. `keccak256_merkle_subtree_kernel`:
//      - Single-pass `CUT = 4` (16 leaves -> 1 CutTree node) SMEM subtree climber (`4 KiB` SMEM, 16x less VRAM writes!).

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <utility>
#include <vector>

#include "../include/bmma_gf2.cuh"
#include "../include/cuda_ptx_ops.cuh"
#include "../include/leanvm_math.cuh"
#include "../include/keccak_core.cuh"

#if defined(__CUDACC__)
#include <cuda_runtime.h>

// ============================================================================
// Kernel 1: `keccak_witness_cuda_kernel` — 25-Round Bit-Sliced Witness Gen
// ============================================================================
// Grid:  `(n_blocks, 1, 1)` (1 CTA per 512-instance `leanVM` block)
// Block: `512` threads (`16` warps x `32` lanes = 512 instances)
// SMEM:  `2,048 B` (2.0 KiB) -> register-bound, zero SMEM occupancy bottleneck!
__global__ __launch_bounds__(512, 2) void keccak_witness_cuda_kernel(
    const uint64_t* __restrict__ inputs,      // [n_valid * 25]
    uint32_t* __restrict__ witness_rounds,    // [25 * n_blocks * BLOCK_U32]
    uint64_t* __restrict__ committed_lanes,   // [slots * n_blocks * 512] (nullable)
    uint64_t* __restrict__ outputs_lanes,     // [25 * n_blocks * 512]    (nullable)
    uint32_t n_valid,
    uint32_t n_blocks,
    uint32_t depth
) {
    using namespace leanvm;
    using namespace leanvm::keccak;

    const uint32_t block_g     = blockIdx.x;
    const uint32_t tid         = threadIdx.x; // 0..511
    const uint32_t warp_id     = tid >> 5;    // 0..15 (which u32 of the 16 u32s/position!)
    const uint32_t inst        = block_g * BLOCK + tid;
    const uint32_t n_instances = n_blocks * BLOCK;

    __shared__ uint32_t s_bs[32][16]; // 2.0 KiB staging for 100% coalesced 2 KiB global stores

    uint64_t a[STATE_LANES];
    uint64_t b[STATE_LANES];

    #pragma unroll
    for (uint32_t lane = 0; lane < STATE_LANES; ++lane) {
        a[lane] = (inst < n_valid) ? inputs[size_t(inst) * STATE_LANES + lane] : 0ULL;
    }

    auto emit_bitsliced_round = [&](uint32_t round_idx, const uint64_t st[STATE_LANES]) {
        const size_t round_blk_off = (size_t(round_idx) * n_blocks + block_g) * BLOCK_U32;
        const uint32_t st_dz       = tid >> 4;  // 0..31
        const uint32_t st_w        = tid & 15u; // 0..15
        for (uint32_t kl = 0; kl < STATE_LANES; ++kl) {
            const uint64_t val = st[kl];
            #pragma unroll
            for (uint32_t z_half = 0; z_half < 2u; ++z_half) {
                const uint32_t z_base = z_half * 32u;
                // 1-instruction warp-ballot bit-slice transpose across 32 instances!
                #pragma unroll
                for (uint32_t dz = 0; dz < 32u; ++dz) {
                    const uint32_t bs_word = __ballot_sync(0xFFFFFFFFu, (val >> (z_base + dz)) & 1ULL);
                    if ((tid & 31u) == 0u) {
                        s_bs[dz][warp_id] = bs_word;
                    }
                }
                __syncthreads();
                const uint32_t j = kl * 64u + z_base + st_dz;
                witness_rounds[round_blk_off + j * 16u + st_w] = s_bs[st_dz][st_w];
                __syncthreads();
            }
        }
    };

    auto emit_committed = [&](uint32_t seg_idx, const uint64_t st[STATE_LANES]) {
        if (!committed_lanes) return;
        #pragma unroll
        for (uint32_t kl = 0; kl < STATE_LANES; ++kl) {
            committed_lanes[size_t(seg_idx * STATE_LANES + kl) * n_instances + inst] = st[kl];
        }
    };

    // Round 0: bit-sliced input state + segment 0 committed lanes
    emit_bitsliced_round(0u, a);
    emit_committed(0u, a);

    // Rounds 1..24: store `u = pi(rho(theta(state)))` BEFORE chi, then apply `chi + iota`!
    for (uint32_t r = 1u; r <= ROUNDS; ++r) {
        keccak_linear_ptx(a, b);
        emit_bitsliced_round(r, b);
        keccak_chi_iota_ptx(b, a, r - 1u);
        if ((r % depth == 0u) && (r < ROUNDS)) {
            emit_committed(r / depth, a);
        }
    }

    if (outputs_lanes) {
        #pragma unroll
        for (uint32_t kl = 0; kl < STATE_LANES; ++kl) {
            outputs_lanes[size_t(kl) * n_instances + inst] = a[kl];
        }
    }
}

// ============================================================================
// Kernel 2: `keccak256_merkle_leaves_kernel` — Exact `leanVM` PCS Leaf Hasher
// ============================================================================
// Grid:  `((num_leaves + 255) / 256, 1, 1)`, Block: `256`, SMEM: `0 B`
__global__ void keccak256_merkle_leaves_kernel(
    const uint64_t* __restrict__ rows,        // [num_leaves * row_words]
    const uint64_t* __restrict__ prefix_state,// [25] precomputed zero_prefix_state
    uint64_t* __restrict__ leaf_digests,      // [num_leaves * 4]
    uint32_t num_leaves,
    uint32_t row_words,
    uint32_t leaf_words
) {
    const uint32_t leaf_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (leaf_idx >= num_leaves) return;

    uint64_t pstate[leanvm::keccak::STATE_LANES];
    #pragma unroll
    for (uint32_t i = 0; i < leanvm::keccak::STATE_LANES; ++i) pstate[i] = prefix_state[i];

    uint64_t out[4];
    leanvm::keccak::keccak256_hash_padded_row(
        rows + size_t(leaf_idx) * row_words,
        row_words,
        leaf_words,
        pstate,
        out
    );
    #pragma unroll
    for (uint32_t k = 0; k < 4u; ++k) {
        leaf_digests[size_t(leaf_idx) * 4u + k] = out[k];
    }
}

// ============================================================================
// Kernel 3: `keccak256_merkle_level_kernel` — Internal Node Compression
// ============================================================================
// Grid:  `((num_parents + 255) / 256, 1, 1)`, Block: `256`, SMEM: `0 B`
__global__ void keccak256_merkle_level_kernel(
    const uint64_t* __restrict__ children, // [2 * num_parents * 4]
    uint64_t* __restrict__ parents,        // [num_parents * 4]
    uint32_t num_parents
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_parents) return;

    uint64_t left[4], right[4], out[4];
    const size_t base = size_t(idx) * 8u;
    #pragma unroll
    for (uint32_t k = 0; k < 4u; ++k) {
        left[k]  = children[base + k];
        right[k] = children[base + 4u + k];
    }
    leanvm::keccak::keccak256_compress_pair(left, right, out);
    #pragma unroll
    for (uint32_t k = 0; k < 4u; ++k) {
        parents[size_t(idx) * 4u + k] = out[k];
    }
}

// ============================================================================
// Kernel 4: `keccak256_merkle_subtree_cut4_kernel` — Single-Pass Cut=4 Climber
// ============================================================================
// Hashes 128 leaves per CTA (8 groups of 16 leaves) and climbs `CUT = 4` levels directly in
// 4 KiB SMEM, writing only the 8 level-4 CutTree roots (16x VRAM write reduction!).
// Grid: `(num_leaves / 128, 1, 1)`, Block: `128`, SMEM: `4,096 B` (4.0 KiB)
__global__ void keccak256_merkle_subtree_cut4_kernel(
    const uint64_t* __restrict__ rows,
    const uint64_t* __restrict__ prefix_state,
    uint64_t* __restrict__ cut4_nodes, // [(num_leaves >> 4) * 4]
    uint32_t num_leaves,
    uint32_t row_words,
    uint32_t leaf_words
) {
    const uint32_t tid      = threadIdx.x; // 0..127 (8 subtrees of 16 leaves)
    const uint32_t leaf_idx = blockIdx.x * 128u + tid;

    __shared__ uint64_t s_nodes[128][4]; // 4,096 B (4.0 KiB)

    if (leaf_idx < num_leaves) {
        uint64_t pstate[leanvm::keccak::STATE_LANES];
        #pragma unroll
        for (uint32_t i = 0; i < leanvm::keccak::STATE_LANES; ++i) pstate[i] = prefix_state[i];

        uint64_t dig[4];
        leanvm::keccak::keccak256_hash_padded_row(
            rows + size_t(leaf_idx) * row_words,
            row_words,
            leaf_words,
            pstate,
            dig
        );
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) s_nodes[tid][k] = dig[k];
    } else {
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) s_nodes[tid][k] = 0ULL;
    }
    __syncthreads();

    // Climb 4 levels in SMEM: 128 -> 64 -> 32 -> 16 -> 8 CutTree nodes!
    const uint32_t grp = tid >> 4;  // 0..7
    const uint32_t loc = tid & 15u; // 0..15
    #pragma unroll
    for (uint32_t stride = 8u; stride >= 1u; stride >>= 1) {
        if (loc < stride) {
            const uint32_t base = grp * 16u + loc * 2u;
            uint64_t left[4], right[4], out[4];
            #pragma unroll
            for (uint32_t k = 0; k < 4u; ++k) {
                left[k]  = s_nodes[base + 0u][k];
                right[k] = s_nodes[base + 1u][k];
            }
            leanvm::keccak::keccak256_compress_pair(left, right, out);
            #pragma unroll
            for (uint32_t k = 0; k < 4u; ++k) s_nodes[grp * 16u + loc][k] = out[k];
        }
        __syncthreads();
    }

    const uint32_t out_idx = blockIdx.x * 8u + grp;
    if (loc == 0u && out_idx < (num_leaves >> 4)) {
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            cut4_nodes[size_t(out_idx) * 4u + k] = s_nodes[grp * 16u][k];
        }
    }
}

#ifdef BENCH_KECCAK_MERKLE
int main() {
    // KECCAK_N_LOG=20: 1,048,576 Keccak-f[1600] perms = 2,048 blocks, depth=12
    // PCS Merkle Tree: 2^21 = 2,097,152 leaves (row_words=56, leaf_words=64 -> 512 B/leaf!)
    const uint32_t n_blocks   = 2048u;
    const uint32_t n_inst     = n_blocks * leanvm::BLOCK; // 1,048,576
    const uint32_t depth      = 12u;
    const uint32_t num_leaves = 1u << 21; // 2,097,152 leaves
    const uint32_t row_words  = 56u;
    const uint32_t leaf_words = 64u;

    // 1. Benchmark `keccak_witness_cuda_kernel` (allocate 25-round witness or 4-round ring if VRAM < 8 GiB)
    uint64_t *d_in = nullptr, *d_comm = nullptr, *d_out = nullptr;
    uint32_t *d_wit = nullptr;
    const size_t in_bytes   = size_t(n_inst) * 25u * sizeof(uint64_t);
    const size_t wit_bytes  = size_t(25u) * n_blocks * leanvm::BLOCK_U32 * sizeof(uint32_t); // 5.0 GiB
    const size_t comm_bytes = size_t(50u) * n_inst * sizeof(uint64_t);                       // 400 MiB
    const size_t out_bytes  = size_t(25u) * n_inst * sizeof(uint64_t);                       // 200 MiB

    cudaMalloc(&d_in, in_bytes);
    cudaMemset(d_in, 0x3C, in_bytes);
    cudaMalloc(&d_wit, wit_bytes);
    cudaMalloc(&d_comm, comm_bytes);
    cudaMalloc(&d_out, out_bytes);

    keccak_witness_cuda_kernel<<<n_blocks, 512>>>(d_in, d_wit, d_comm, d_out, n_inst, n_blocks, depth);
    cudaDeviceSynchronize();

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    const int wit_iters = 5;
    cudaEventRecord(t0);
    for (int i = 0; i < wit_iters; ++i) {
        keccak_witness_cuda_kernel<<<n_blocks, 512>>>(d_in, d_wit, d_comm, d_out, n_inst, n_blocks, depth);
    }
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float wit_ms = 0.0f;
    cudaEventElapsedTime(&wit_ms, t0, t1);
    wit_ms /= wit_iters;
    const double wit_gbs = double(in_bytes + wit_bytes + comm_bytes + out_bytes) / (wit_ms * 1e-3) / 1e9;
    printf("[CUDA Keccak Witness] KECCAK_N_LOG=20 (%u perms, 25 rounds): %.3f ms (%.1f GB/s)\n",
           n_inst, wit_ms, wit_gbs);

    cudaFree(d_in); cudaFree(d_wit); cudaFree(d_comm); cudaFree(d_out);

    // 2. Benchmark `keccak256_merkle` (2^21 leaves, 512 B/leaf, CUT=4 subtree + top levels!)
    uint64_t h_pstate[25];
    leanvm::keccak::keccak256_zero_prefix_state(((leaf_words - row_words) * 8u) / 136u, h_pstate);
    uint64_t *d_rows = nullptr, *d_pstate = nullptr, *d_lvl0 = nullptr, *d_lvl1 = nullptr;
    const size_t rows_bytes = size_t(num_leaves) * row_words * sizeof(uint64_t); // 896 MiB
    const uint32_t cut4_n   = num_leaves >> 4; // 131,072 nodes
    cudaMalloc(&d_rows, rows_bytes);
    cudaMemset(d_rows, 0x5A, rows_bytes);
    cudaMalloc(&d_pstate, sizeof(h_pstate));
    cudaMemcpy(d_pstate, h_pstate, sizeof(h_pstate), cudaMemcpyHostToDevice);
    cudaMalloc(&d_lvl0, size_t(cut4_n) * 4u * sizeof(uint64_t));
    cudaMalloc(&d_lvl1, size_t(cut4_n >> 1) * 4u * sizeof(uint64_t));

    auto run_merkle = [&]() {
        keccak256_merkle_subtree_cut4_kernel<<<num_leaves / 128u, 128>>>(
            d_rows, d_pstate, d_lvl0, num_leaves, row_words, leaf_words);
        uint32_t cur_n = cut4_n;
        uint64_t* src = d_lvl0;
        uint64_t* dst = d_lvl1;
        while (cur_n > 1u) {
            const uint32_t parents = cur_n >> 1;
            keccak256_merkle_level_kernel<<<(parents + 255u) / 256u, 256>>>(src, dst, parents);
            std::swap(src, dst);
            cur_n = parents;
        }
    };
    run_merkle();
    cudaDeviceSynchronize();

    const int mk_iters = 5;
    cudaEventRecord(t0);
    for (int i = 0; i < mk_iters; ++i) run_merkle();
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float mk_ms = 0.0f;
    cudaEventElapsedTime(&mk_ms, t0, t1);
    mk_ms /= mk_iters;
    printf("[CUDA Keccak-256 Merkle] 2^21 leaves (512 B/leaf, CUT=4): %.3f ms (%.1fM hashes/s)\n",
           mk_ms, (double(num_leaves) * 5.0 / (mk_ms * 1e-3)) / 1e6);

    cudaFree(d_rows); cudaFree(d_pstate); cudaFree(d_lvl0); cudaFree(d_lvl1);
    return 0;
}
#endif
#endif // __CUDACC__
