.PHONY: all build gen z3 firtool cppsim cosim verilator yosys pycheck clean

DESIGNS := MulKPipe MulEPipe UnreducedEAccPipe GF2P8Affine GF2P8Mul RMFEPackProduct \
           Cyclic5Quad3 KeccakRoundStage KeccakK3WitnessCore MerkleLeafAbsorber \
           FoldedStackL0 BusGridEvalX BusFold4To1 AdditiveNTTButterfly \
           LeanVMProverTile LeanVMAxiHbmShell

all: pycheck build gen z3 firtool cppsim cosim yosys

pycheck:
	python3 scripts/verify_models.py

build:
	lake build

gen: build
	mkdir -p gen
	lake exe leanvm-hdl-gen

cppsim: gen
	mkdir -p sim/obj_cppsim
	c++ -O2 -std=c++17 -Igen sim/tb_leanvm_hdl.cpp -o sim/obj_cppsim/run_cppsim
	./sim/obj_cppsim/run_cppsim

cosim: gen
	@for d in LeanVMProverTile KeccakK3WitnessCore LeanVMAxiHbmShell; do \
	  verilator --cc --build -j 0 --top-module $$d --prefix V$$d \
	    --Mdir sim/obj_verilator_$$d gen/$$d.sv -Wno-WIDTH -Wno-UNUSED; \
	done
	c++ -O2 -std=c++17 -DWITH_VERILATOR -Igen \
	  -I$$(verilator -getenv VERILATOR_ROOT)/include -I$$(verilator -getenv VERILATOR_ROOT)/include/vltstd \
	  -Isim/obj_verilator_LeanVMProverTile -Isim/obj_verilator_KeccakK3WitnessCore -Isim/obj_verilator_LeanVMAxiHbmShell \
	  sim/tb_leanvm_hdl.cpp \
	  $$(verilator -getenv VERILATOR_ROOT)/include/verilated.cpp \
	  $$(verilator -getenv VERILATOR_ROOT)/include/verilated_threads.cpp \
	  sim/obj_verilator_LeanVMProverTile/VLeanVMProverTile__ALL.a \
	  sim/obj_verilator_KeccakK3WitnessCore/VKeccakK3WitnessCore__ALL.a \
	  sim/obj_verilator_LeanVMAxiHbmShell/VLeanVMAxiHbmShell__ALL.a \
	  -pthread -o sim/obj_verilator_LeanVMProverTile/run_cosim
	./sim/obj_verilator_LeanVMProverTile/run_cosim

z3: gen
	@for f in gen/*.smt2; do \
	  res=$$(z3 "$$f"); \
	  echo "  [Z3] $$f -> $$res"; \
	  test "$$res" = "unsat"; \
	done

firtool: gen
	@for d in $(DESIGNS); do \
	  firtool --format=fir --disable-all-randomization --strip-debug-info \
	    gen/$$d.fir -o gen/$${d}_firtool.sv; \
	done
	@echo "  [FIRTOOL] All 16 designs lowered cleanly."

verilator: gen
	verilator --lint-only -Wno-WIDTH -Wno-UNUSED --top-module LeanVMProverTile gen/LeanVMProverTile.sv
	verilator --lint-only -Wno-WIDTH -Wno-UNUSED --top-module LeanVMAxiHbmShell gen/LeanVMAxiHbmShell.sv
	verilator --lint-only -Wno-WIDTH -Wno-UNUSED --top-module KeccakK3WitnessCore gen/KeccakK3WitnessCore.sv

yosys: gen
	yosys -q -p "read_verilog -sv gen/LeanVMAxiHbmShell.sv; synth_xilinx -family xc7 -top LeanVMAxiHbmShell; stat"

clean:
	rm -rf gen .lake/build
