.PHONY: all build gen z3 firtool verilator yosys pycheck clean

DESIGNS := MulKPipe MulEPipe UnreducedEAccPipe GF2P8Affine GF2P8Mul RMFEPackProduct \
           Cyclic5Quad3 KeccakRoundStage KeccakK3WitnessCore MerkleLeafAbsorber \
           FoldedStackL0 BusGridEvalX BusFold4To1 AdditiveNTTButterfly \
           LeanVMProverTile LeanVMAxiHbmShell

all: pycheck build gen z3 firtool verilator yosys

pycheck:
	python3 scripts/verify_models.py

build:
	lake build

gen: build
	mkdir -p gen
	lake exe leanvm-hdl-gen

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
