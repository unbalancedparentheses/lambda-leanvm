# EF leanVM Track 1 Milestone 5 — Native CUDA 1-Bit BMMA Tensor-Core Backend
#
# Usage:
#   make verify-cpu                 # Runs bit-exact warp-32 PTX emulator verification on ANY Linux/x86/ARM host!
#   make bench ARCH=sm_89           # Builds & benchmarks all 3 CUDA BMMA kernels on RTX 4090 (sm_89)
#   make bench ARCH=sm_90           # Builds & benchmarks all 3 CUDA BMMA kernels on H100 (sm_90)
#   make bench ARCH=sm_120          # Builds & benchmarks all 3 CUDA BMMA kernels on RTX 5090 (sm_120)

CXX       ?= g++
NVCC      ?= nvcc
ARCH      ?= sm_89
CXXFLAGS  := -O3 -std=c++17 -Wall -Wextra -Werror
NVCCFLAGS := -O3 -std=c++17 -arch=$(ARCH) --use_fast_math -Xptxas -v

BUILD_DIR := build

.PHONY: all verify-cpu cuda-build bench clean

all: verify-cpu

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/verify_bmma_emu: tests/verify_bmma_emu.cpp include/bmma_gf2.cuh include/leanvm_math.cuh | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Iinclude $< -o $@

verify-cpu: $(BUILD_DIR)/verify_bmma_emu
	./$(BUILD_DIR)/verify_bmma_emu

$(BUILD_DIR)/gf2_gemm_bmma: src/gf2_gemm_bmma.cu include/bmma_gf2.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -DBENCH_GF2_GEMM -Iinclude $< -o $@

$(BUILD_DIR)/pack_products_bmma: src/pack_products_bmma.cu include/bmma_gf2.cuh include/leanvm_math.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -DBENCH_PACK_PRODUCTS -Iinclude $< -o $@

$(BUILD_DIR)/table_maps_bmma: src/table_maps_bmma.cu include/bmma_gf2.cuh include/leanvm_math.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -DBENCH_TABLE_MAPS -Iinclude $< -o $@

cuda-build: $(BUILD_DIR)/gf2_gemm_bmma $(BUILD_DIR)/pack_products_bmma $(BUILD_DIR)/table_maps_bmma

bench: verify-cpu cuda-build
	./$(BUILD_DIR)/gf2_gemm_bmma
	./$(BUILD_DIR)/pack_products_bmma
	./$(BUILD_DIR)/table_maps_bmma

clean:
	rm -rf $(BUILD_DIR)
