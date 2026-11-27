# EF leanVM Track 1 CUDA Milestone 2 — Complete Native NVIDIA CUDA Kernel Suite
#
# Usage:
#   make verify-cpu                 # Runs ALL 8 bit-exact warp-32 PTX emulator suites on ANY CPU host!
#   make bench ARCH=sm_89           # Builds & benchmarks all 5 kernels + full pipeline on RTX 4090 (sm_89)
#   make bench ARCH=sm_90           # Builds & benchmarks all 5 kernels + full pipeline on H100 (sm_90)
#   make bench ARCH=sm_120          # Builds & benchmarks all 5 kernels + full pipeline on RTX 5090 (sm_120)

CXX       ?= g++
NVCC      ?= nvcc
ARCH      ?= sm_89
CXXFLAGS  := -O3 -std=c++20 -Wall -Wextra -Werror
NVCCFLAGS := -O3 -std=c++20 -arch=$(ARCH) --use_fast_math -Xptxas -v

BUILD_DIR := build
HEADERS   := include/bmma_gf2.cuh include/cuda_ptx_ops.cuh include/leanvm_math.cuh \
             include/skip_sums_core.cuh include/keccak_core.cuh

.PHONY: all verify-cpu cuda-build bench clean

all: verify-cpu

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/verify_bmma_emu: tests/verify_bmma_emu.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Iinclude $< -o $@

verify-cpu: $(BUILD_DIR)/verify_bmma_emu
	./$(BUILD_DIR)/verify_bmma_emu

$(BUILD_DIR)/gf2_gemm_bmma: src/gf2_gemm_bmma.cu include/bmma_gf2.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -DBENCH_GF2_GEMM -Iinclude $< -o $@

$(BUILD_DIR)/pack_products_bmma: src/pack_products_bmma.cu include/bmma_gf2.cuh include/leanvm_math.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -DBENCH_PACK_PRODUCTS -Iinclude $< -o $@

$(BUILD_DIR)/table_maps_bmma: src/table_maps_bmma.cu include/bmma_gf2.cuh include/leanvm_math.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -DBENCH_TABLE_MAPS -Iinclude $< -o $@

$(BUILD_DIR)/skip_sums_cuda: src/skip_sums_cuda.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -DBENCH_SKIP_SUMS -Iinclude $< -o $@

$(BUILD_DIR)/keccak_merkle_cuda: src/keccak_merkle_cuda.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -DBENCH_KECCAK_MERKLE -Iinclude $< -o $@

$(BUILD_DIR)/bench_full_pipeline: src/bench_full_pipeline.cu src/keccak_merkle_cuda.cu src/pack_products_bmma.cu src/skip_sums_cuda.cu src/table_maps_bmma.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Iinclude $< -o $@

cuda-build: $(BUILD_DIR)/gf2_gemm_bmma $(BUILD_DIR)/pack_products_bmma $(BUILD_DIR)/table_maps_bmma \
            $(BUILD_DIR)/skip_sums_cuda $(BUILD_DIR)/keccak_merkle_cuda $(BUILD_DIR)/bench_full_pipeline

bench: verify-cpu cuda-build
	./$(BUILD_DIR)/gf2_gemm_bmma
	./$(BUILD_DIR)/pack_products_bmma
	./$(BUILD_DIR)/table_maps_bmma
	./$(BUILD_DIR)/skip_sums_cuda
	./$(BUILD_DIR)/keccak_merkle_cuda
	./$(BUILD_DIR)/bench_full_pipeline

clean:
	rm -rf $(BUILD_DIR)
