// SPDX-License-Identifier: Apache-2.0 OR MIT
// Unified 5-Kernel EF `leanVM` Full-Pipeline NVIDIA CUDA Benchmark (`KECCAK_N_LOG=20, depth=12`)
//
// Wires ALL 5 native NVIDIA CUDA kernels into a single end-to-end benchmark target for
// `make bench ARCH=sm_89` (RTX 4090), `ARCH=sm_90` (H100), and `ARCH=sm_120` (RTX 5090):
//   [1] `keccak_witness_cuda_kernel`    — 25-round bit-sliced Ethereum Keccak-f[1600] witness (`lop3` + `fshl` + `__ballot_sync`)
//   [2] `keccak256_merkle_subtree_cut4` — Exact `leanVM` Keccak-256 `0x01` Merkle tree (`2^21` leaves, 512 B/leaf)
//   [3] `pack_products_bmma_kernel`     — 1-bit Tensor Core `m16n8k256` `Layer::pack_products` (`14.5 KiB` SMEM)
//   [4] `skip_sums_4pt_bs_cuda_kernel`  — 4-pt packed bit-sliced GF(2^8) CRT `Layer::skip_sums` (`15.75 KiB` SMEM, 6 WGs/SM)
//   [5] `table_maps_bmma_kernel`        — Single-K-step `m16n8k256` `Layer::table` (`1.0 KiB` SMEM, 0 transpose)

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <memory>
#include <vector>

#if defined(__CUDACC__)
#include <cuda_runtime.h>

// Include all 4 kernel translation units (with BENCH_* macros disabled)
#include "keccak_merkle_cuda.cu"
#include "pack_products_bmma.cu"
#include "skip_sums_cuda.cu"
#include "table_maps_bmma.cu"

static void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "[CUDA ERROR] %s: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

int main() {
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    printf("===========================================================================\n");
    printf("EF leanVM Track 1 — Native NVIDIA CUDA 5-Kernel Full-Pipeline Benchmark\n");
    printf("Device: %s (sm_%d%d, %d SMs, %.1f GiB VRAM, %zu KiB SMEM/SM)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           double(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
           prop.sharedMemPerMultiprocessor / 1024u);
    printf("Workload: KECCAK_N_LOG=20 (1,048,576 Keccak-f[1600] perms, depth=12, 2^21 leaves)\n");
    printf("===========================================================================\n\n");

    const uint32_t n_blocks   = 2048u;                     // 2,048 blocks x 512 = 1,048,576 perms
    const uint32_t n_inst     = n_blocks * leanvm::BLOCK;  // 1,048,576
    const uint32_t depth      = 12u;
    const uint32_t n_tasks    = 2u * n_blocks;             // 4,096 tasks (2 segments x 2,048 blocks)
    const uint32_t n_rows     = 2u * n_tasks;              // 8,192 table rows
    const uint32_t n_wg_t     = 256u;
    const uint32_t num_leaves = 1u << 21;                  // 2,097,152 PCS leaves
    const uint32_t row_words  = 56u;
    const uint32_t leaf_words = 64u;

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);

    // ------------------------------------------------------------------------
    // [1] `keccak_witness_cuda_kernel` (25-round bit-sliced witness generation)
    // ------------------------------------------------------------------------
    float ms_witness = 0.0f;
    {
        uint64_t *d_in = nullptr, *d_comm = nullptr, *d_out = nullptr;
        uint32_t *d_wit = nullptr;
        const size_t in_bytes   = size_t(n_inst) * 25u * sizeof(uint64_t);
        const size_t wit_bytes  = size_t(25u) * n_blocks * leanvm::BLOCK_U32 * sizeof(uint32_t);
        const size_t comm_bytes = size_t(50u) * n_inst * sizeof(uint64_t);
        const size_t out_bytes  = size_t(25u) * n_inst * sizeof(uint64_t);

        check_cuda(cudaMalloc(&d_in, in_bytes), "malloc d_in");
        check_cuda(cudaMemset(d_in, 0x3C, in_bytes), "memset d_in");
        check_cuda(cudaMalloc(&d_wit, wit_bytes), "malloc d_wit");
        check_cuda(cudaMalloc(&d_comm, comm_bytes), "malloc d_comm");
        check_cuda(cudaMalloc(&d_out, out_bytes), "malloc d_out");

        keccak_witness_cuda_kernel<<<n_blocks, 512>>>(d_in, d_wit, d_comm, d_out, n_inst, n_blocks, depth);
        check_cuda(cudaDeviceSynchronize(), "sync witness warmup");

        const int iters = 5;
        cudaEventRecord(t0);
        for (int i = 0; i < iters; ++i) {
            keccak_witness_cuda_kernel<<<n_blocks, 512>>>(d_in, d_wit, d_comm, d_out, n_inst, n_blocks, depth);
        }
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms_witness, t0, t1);
        ms_witness /= iters;

        const double gbs = double(in_bytes + wit_bytes + comm_bytes + out_bytes) / (ms_witness * 1e-3) / 1e9;
        printf("[1] keccak_witness_cuda      : %7.3f ms  (%6.1f GB/s, 5.79 GiB total traffic)\n", ms_witness, gbs);

        cudaFree(d_in); cudaFree(d_wit); cudaFree(d_comm); cudaFree(d_out);
    }

    // ------------------------------------------------------------------------
    // [2] `keccak256_merkle_cuda` (2^21 leaves, 512 B/leaf, CUT=4 + top tree)
    // ------------------------------------------------------------------------
    float ms_merkle = 0.0f;
    {
        uint64_t h_pstate[25];
        leanvm::keccak::keccak256_zero_prefix_state(((leaf_words - row_words) * 8u) / 136u, h_pstate);
        uint64_t *d_rows = nullptr, *d_pstate = nullptr, *d_lvl0 = nullptr, *d_lvl1 = nullptr;
        const size_t rows_bytes = size_t(num_leaves) * row_words * sizeof(uint64_t);
        const uint32_t cut4_n   = num_leaves >> 4;

        check_cuda(cudaMalloc(&d_rows, rows_bytes), "malloc d_rows");
        check_cuda(cudaMemset(d_rows, 0x5A, rows_bytes), "memset d_rows");
        check_cuda(cudaMalloc(&d_pstate, sizeof(h_pstate)), "malloc d_pstate");
        check_cuda(cudaMemcpy(d_pstate, h_pstate, sizeof(h_pstate), cudaMemcpyHostToDevice), "cpy pstate");
        check_cuda(cudaMalloc(&d_lvl0, size_t(cut4_n) * 4u * sizeof(uint64_t)), "malloc d_lvl0");
        check_cuda(cudaMalloc(&d_lvl1, size_t(cut4_n >> 1) * 4u * sizeof(uint64_t)), "malloc d_lvl1");

        auto run_merkle = [&]() {
            keccak256_merkle_subtree_cut4_kernel<<<num_leaves / 128u, 128>>>(
                d_rows, d_pstate, d_lvl0, num_leaves, row_words, leaf_words);
            uint32_t cur_n = cut4_n;
            uint64_t *src = d_lvl0, *dst = d_lvl1;
            while (cur_n > 1u) {
                const uint32_t parents = cur_n >> 1;
                keccak256_merkle_level_kernel<<<(parents + 255u) / 256u, 256>>>(src, dst, parents);
                std::swap(src, dst);
                cur_n = parents;
            }
        };
        run_merkle();
        check_cuda(cudaDeviceSynchronize(), "sync merkle warmup");

        const int iters = 5;
        cudaEventRecord(t0);
        for (int i = 0; i < iters; ++i) run_merkle();
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms_merkle, t0, t1);
        ms_merkle /= iters;

        printf("[2] keccak256_merkle_cuda    : %7.3f ms  (2^21 leaves x 512 B, CUT=4)\n", ms_merkle);
        cudaFree(d_rows); cudaFree(d_pstate); cudaFree(d_lvl0); cudaFree(d_lvl1);
    }

    // Shared witness segment slabs for GKR Layer kernels [3], [4], [5]
    uint32_t *d_seg0 = nullptr, *d_seg1 = nullptr;
    const size_t seg_bytes = size_t(n_blocks) * leanvm::BLOCK_U32 * sizeof(uint32_t); // 200 MiB/seg
    check_cuda(cudaMalloc(&d_seg0, seg_bytes), "malloc d_seg0");
    check_cuda(cudaMalloc(&d_seg1, seg_bytes), "malloc d_seg1");
    check_cuda(cudaMemset(d_seg0, 0x5A, seg_bytes), "memset d_seg0");
    check_cuda(cudaMemset(d_seg1, 0xA5, seg_bytes), "memset d_seg1");

    // ------------------------------------------------------------------------
    // [3] `pack_products_bmma_kernel` (1-bit Tensor Core BMMA)
    // ------------------------------------------------------------------------
    float ms_pack = 0.0f;
    {
        leanvm::RmfeTables h_rmfe = leanvm::build_rmfe_tables();
        std::vector<leanvm::F128> h_weights(leanvm::BITS);
        for (uint32_t j = 0; j < leanvm::BITS; ++j) {
            h_weights[j] = {0x9E3779B97F4A7C15ULL * (j + 1), 0xBF58476D1CE4E5B9ULL * (j + 3)};
        }
        std::vector<uint32_t> h_W(128 * PP_K_U32);
        leanvm::pack_weights_bmma(h_weights.data(), h_W.data());
        std::vector<leanvm::F128> h_eq(n_tasks, {0x123456789ABCDEF0ULL, 0xFEDCBA9876543210ULL});

        uint32_t* d_W = nullptr;
        leanvm::F128 *d_eq = nullptr, *d_part = nullptr;
        leanvm::RmfeTables* d_rmfe = nullptr;
        check_cuda(cudaMalloc(&d_W, h_W.size() * sizeof(uint32_t)), "malloc d_W");
        check_cuda(cudaMalloc(&d_eq, h_eq.size() * sizeof(leanvm::F128)), "malloc d_eq");
        check_cuda(cudaMalloc(&d_rmfe, sizeof(leanvm::RmfeTables)), "malloc d_rmfe");
        check_cuda(cudaMalloc(&d_part, size_t(n_wg_t) * leanvm::PACKS * 48u * sizeof(leanvm::F128)), "malloc d_part");
        cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_eq, h_eq.data(), h_eq.size() * sizeof(leanvm::F128), cudaMemcpyHostToDevice);
        cudaMemcpy(d_rmfe, &h_rmfe, sizeof(leanvm::RmfeTables), cudaMemcpyHostToDevice);

        dim3 grid(16, n_wg_t, 1);
        pack_products_bmma_kernel<<<grid, 256>>>(d_seg0, d_seg1, d_W, d_eq, d_rmfe, d_part, n_tasks, n_blocks);
        check_cuda(cudaDeviceSynchronize(), "sync pack warmup");

        const int iters = 10;
        cudaEventRecord(t0);
        for (int i = 0; i < iters; ++i) {
            pack_products_bmma_kernel<<<grid, 256>>>(d_seg0, d_seg1, d_W, d_eq, d_rmfe, d_part, n_tasks, n_blocks);
        }
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms_pack, t0, t1);
        ms_pack /= iters;

        const double tops = (128.0 * 1600.0 * double(n_tasks) * 1536.0) / (ms_pack * 1e-3) / 1e12;
        printf("[3] pack_products_bmma       : %7.3f ms  (%6.1f TOPS-bit, 12L = %6.1f ms)\n",
               ms_pack, tops, ms_pack * 12.0f);

        cudaFree(d_W); cudaFree(d_eq); cudaFree(d_rmfe); cudaFree(d_part);
    }

    // ------------------------------------------------------------------------
    // [4] `skip_sums_4pt_bs_cuda_kernel` (4-Pt Bit-Sliced GF(2^8) CRT + lop3)
    // ------------------------------------------------------------------------
    float ms_skip = 0.0f;
    {
        leanvm::F128 s = {0x123456789ABCDEF1ULL, 0x0FEDCBA987654321ULL};
        leanvm::PowerField pf = leanvm::PowerField::build(s);
        std::vector<leanvm::Element> h_w(leanvm::BITS);
        for (uint32_t j = 0; j < leanvm::BITS; ++j) {
            h_w[j] = pf.to_poly({0x9E3779B97F4A7C15ULL * (j + 1), 0xBF58476D1CE4E5B9ULL * (j + 3)});
        }
        auto h_crt = std::make_unique<leanvm::skip::SkipCrtTables>(
            leanvm::skip::build_skip_crt_tables(h_w.data(), s));
        std::vector<leanvm::F128> h_eq(2u * n_tasks, {0xA5A55A5A12345678ULL, 0x5A5AA5A587654321ULL});

        leanvm::skip::SkipCrtTables* d_crt = nullptr;
        leanvm::F128 *d_eq = nullptr, *d_part = nullptr, *d_out = nullptr;
        check_cuda(cudaMalloc(&d_crt, sizeof(leanvm::skip::SkipCrtTables)), "malloc d_crt");
        check_cuda(cudaMalloc(&d_eq, h_eq.size() * sizeof(leanvm::F128)), "malloc d_eq");
        check_cuda(cudaMalloc(&d_part, size_t(6u) * n_wg_t * leanvm::skip::MIXED * sizeof(leanvm::F128)), "malloc d_part");
        check_cuda(cudaMalloc(&d_out, leanvm::skip::MIXED * sizeof(leanvm::F128)), "malloc d_out");
        cudaMemcpy(d_crt, h_crt.get(), sizeof(leanvm::skip::SkipCrtTables), cudaMemcpyHostToDevice);
        cudaMemcpy(d_eq, h_eq.data(), h_eq.size() * sizeof(leanvm::F128), cudaMemcpyHostToDevice);

        dim3 grid(leanvm::skip::CRT_BATCHES, n_wg_t, 1);
        skip_sums_4pt_bs_cuda_kernel<<<grid, 128>>>(d_seg0, d_seg1, d_crt, d_eq, d_part, n_tasks, n_blocks);
        reduce_skip_partials_kernel<<<leanvm::skip::MIXED, 128>>>(d_part, d_out, 6u * n_wg_t);
        check_cuda(cudaDeviceSynchronize(), "sync skip warmup");

        const int iters = 10;
        cudaEventRecord(t0);
        for (int i = 0; i < iters; ++i) {
            skip_sums_4pt_bs_cuda_kernel<<<grid, 128>>>(d_seg0, d_seg1, d_crt, d_eq, d_part, n_tasks, n_blocks);
            reduce_skip_partials_kernel<<<leanvm::skip::MIXED, 128>>>(d_part, d_out, 6u * n_wg_t);
        }
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms_skip, t0, t1);
        ms_skip /= iters;

        printf("[4] skip_sums_cuda (4-pt BS) : %7.3f ms  (15.75 KiB SMEM, 12L = %6.1f ms)\n",
               ms_skip, ms_skip * 12.0f);

        cudaFree(d_crt); cudaFree(d_eq); cudaFree(d_part); cudaFree(d_out);
    }

    // ------------------------------------------------------------------------
    // [5] `table_maps_bmma_kernel` (Single-K-Step 1-Bit Tensor Core BMMA)
    // ------------------------------------------------------------------------
    float ms_table = 0.0f;
    {
        leanvm::F128 s = {0x123456789ABCDEF1ULL, 0x0FEDCBA987654321ULL};
        leanvm::PowerField pf = leanvm::PowerField::build(s);
        leanvm::Element fold[leanvm::GROUP];
        for (uint32_t q = 0; q < leanvm::GROUP; ++q) {
            fold[q] = pf.to_poly({0x517cc1b727220a95ULL * (q + 1), 0x2545f4914f6cdd1dULL * (q + 2)});
        }
        uint32_t h_M[128 * 8];
        leanvm::build_table_bmma_matrix(pf, fold, h_M);

        uint32_t* d_M = nullptr;
        uint64_t* d_out = nullptr;
        const size_t out_bytes = size_t(n_rows) * leanvm::ROW_U64 * sizeof(uint64_t);
        check_cuda(cudaMalloc(&d_M, sizeof(h_M)), "malloc d_M");
        check_cuda(cudaMalloc(&d_out, out_bytes), "malloc d_out");
        cudaMemcpy(d_M, h_M, sizeof(h_M), cudaMemcpyHostToDevice);

        dim3 grid(25, n_rows, 1);
        table_maps_bmma_kernel<<<grid, 256>>>(d_seg0, d_seg1, d_M, d_out, n_rows, n_blocks);
        check_cuda(cudaDeviceSynchronize(), "sync table warmup");

        const int iters = 20;
        cudaEventRecord(t0);
        for (int i = 0; i < iters; ++i) {
            table_maps_bmma_kernel<<<grid, 256>>>(d_seg0, d_seg1, d_M, d_out, n_rows, n_blocks);
        }
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms_table, t0, t1);
        ms_table /= iters;

        const double gbs = double(2 * seg_bytes + out_bytes) / (ms_table * 1e-3) / 1e9;
        printf("[5] table_maps_bmma          : %7.3f ms  (%6.1f GB/s, 12L = %6.1f ms)\n",
               ms_table, gbs, ms_table * 12.0f);

        cudaFree(d_M); cudaFree(d_out);
    }

    const float gkr_12l = 12.0f * (ms_pack + ms_skip + ms_table);
    const float total_5k = ms_witness + ms_merkle + gkr_12l;
    printf("\n---------------------------------------------------------------------------\n");
    printf("12-Layer Core GKR (pack+skip+table) : %7.2f ms\n", gkr_12l);
    printf("5-Kernel Suite Total (wit+mk+12L)   : %7.2f ms  (%.2fM perms/s)\n",
           total_5k, double(n_inst) / (total_5k * 1e-3) / 1e6);
    printf("===========================================================================\n");

    cudaFree(d_seg0);
    cudaFree(d_seg1);
    return 0;
}
#endif // __CUDACC__
