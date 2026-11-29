.PHONY: all pycheck build audit gen z3 firtool lec cppsim cosim yosys pnr live_crosscheck clean

DESIGNS := MulKPipe MulEPipe UnreducedEAccPipe GF2P8Affine GF2P8Mul RMFEPackProduct \
           Cyclic5Quad3 SkipEvalGFNI KeccakRoundStage KeccakK3WitnessCore MerkleLeafAbsorber \
           MerkleLeafHashCore FoldedStackL0 BusGridEvalX BusFold4To1 AdditiveNTTButterfly \
           LeanVMStreamCtrl LeanVMProverTile LeanVMAxiHbmShell LeanVMHbmProverTop

LEC_DESIGNS := GF2P8Affine GF2P8Mul BusGridEvalX SkipEvalGFNI MerkleLeafAbsorber LeanVMStreamCtrl
PNR_GATE_LEC := GF2P8Affine GF2P8Mul BusGridEvalX SkipEvalGFNI LeanVMStreamCtrl
PNR_ONLY := MulKPipe LeanVMAxiHbmShell

all: pycheck build audit gen z3 firtool lec cppsim cosim yosys pnr

pycheck:
	python3 scripts/verify_models.py

build:
	lake build

audit: build
	@set -e; out=$$(lake env lean LeanVMHDL/Audit.lean 2>&1); \
	printf '%s\n' "$$out"; \
	if printf '%s\n' "$$out" | grep -qE "sorryAx|bv_decide|ofReduceBool|trustCompiler"; then \
	  echo "[FAIL] Audit detected forbidden axiom!"; exit 1; \
	fi; \
	count=$$(printf '%s\n' "$$out" | grep -c "depends on axioms\|does not depend on any axioms"); \
	echo "=== AXIOM AUDIT PASS: $$count theorems verified with PURE Lean kernel axioms ONLY! ==="

gen: build
	mkdir -p gen
	lake exe leanvm-hdl-gen

z3: gen
	@set -e; for f in gen/*.smt2; do \
	  res=$$(z3 "$$f"); \
	  echo "  [Z3] $$f -> $$res"; \
	  test "$$res" = "unsat"; \
	done

firtool: gen
	@set -e; for d in $(DESIGNS); do \
	  firtool --format=fir --disable-all-randomization --strip-debug-info \
	    --verification-flavor=if-else-fatal \
	    --lowering-options=disallowLocalVariables,disallowPackedArrays \
	    gen/$$d.fir -o gen/$${d}_firtool.sv; \
	done
	@echo "  [FIRTOOL] All 20 designs lowered cleanly."

lec: firtool
	@echo "=== Non-Vacuous Backend LEC (Yosys Pure-I/O Miter SAT: Direct SV === CIRCT firtool SV) ==="
	@set -e; for d in $(LEC_DESIGNS); do \
	  yosys -q -p "read_verilog -sv -DSYNTHESIS gen/$$d.sv; prep -top $$d; memory_map; flatten; rename $$d gold; design -stash gold; read_verilog -sv -DSYNTHESIS gen/$${d}_firtool.sv; prep -top $$d; memory_map; flatten; rename $$d gate; design -copy-from gold -as gold gold; miter -equiv -flatten -make_assert -ignore_gold_x gold gate miter; hierarchy -top miter; sat -verify -prove-asserts -seq 4 -set-init-zero -set-at 1 in_reset 1 -set-at 2 in_reset 0 miter"; \
	  echo "  [LEC PASS] Direct gen/$$d.sv === CIRCT gen/$${d}_firtool.sv (4-cycle miter SAT proved!)"; \
	done
	@sed 's/assign out = /assign out = ~/' gen/GF2P8Mul.sv > gen/GF2P8Mul_mutant.sv
	@if yosys -q -p "read_verilog -sv -DSYNTHESIS gen/GF2P8Mul_mutant.sv; prep -top GF2P8Mul; memory_map; flatten; rename GF2P8Mul gold; design -stash gold; read_verilog -sv -DSYNTHESIS gen/GF2P8Mul_firtool.sv; prep -top GF2P8Mul; memory_map; flatten; rename GF2P8Mul gate; design -copy-from gold -as gold gold; miter -equiv -flatten -make_assert -ignore_gold_x gold gate miter; hierarchy -top miter; sat -verify -prove-asserts -seq 4 -set-init-zero -set-at 1 in_reset 1 -set-at 2 in_reset 0 miter" 2>/dev/null; then \
	  echo "[FAIL] Mutant LEC unexpectedly passed!"; exit 1; \
	else \
	  echo "  [LEC NEG PASS] Mutant GF2P8Mul_mutant.sv REJECTED by Yosys miter SAT!"; \
	fi

cppsim: gen
	mkdir -p sim/obj_cppsim
	c++ -O2 -std=c++17 -Igen sim/tb_leanvm_hdl.cpp -o sim/obj_cppsim/run_cppsim
	./sim/obj_cppsim/run_cppsim

cosim: gen
	@set -e; for d in LeanVMProverTile MerkleLeafHashCore LeanVMHbmProverTop; do \
	  verilator --cc --build -j 0 --top-module $$d --prefix V$$d \
	    --Mdir sim/obj_verilator_$$d gen/$$d.sv -Wno-WIDTH -Wno-UNUSED; \
	done
	c++ -O2 -std=c++17 -DWITH_VERILATOR -Igen \
	  -I$$(verilator -getenv VERILATOR_ROOT)/include -I$$(verilator -getenv VERILATOR_ROOT)/include/vltstd \
	  -Isim/obj_verilator_LeanVMProverTile -Isim/obj_verilator_MerkleLeafHashCore -Isim/obj_verilator_LeanVMHbmProverTop \
	  sim/tb_leanvm_hdl.cpp \
	  $$(verilator -getenv VERILATOR_ROOT)/include/verilated.cpp \
	  $$(verilator -getenv VERILATOR_ROOT)/include/verilated_threads.cpp \
	  sim/obj_verilator_LeanVMProverTile/VLeanVMProverTile__ALL.a \
	  sim/obj_verilator_MerkleLeafHashCore/VMerkleLeafHashCore__ALL.a \
	  sim/obj_verilator_LeanVMHbmProverTop/VLeanVMHbmProverTop__ALL.a \
	  -pthread -o sim/obj_verilator_LeanVMProverTile/run_cosim
	./sim/obj_verilator_LeanVMProverTile/run_cosim

yosys: firtool
	@for d in GF2P8Affine GF2P8Mul BusGridEvalX SkipEvalGFNI MulKPipe LeanVMStreamCtrl LeanVMAxiHbmShell; do \
	  echo "=== YOSYS XC7: $$d ==="; \
	  yosys -p "read_verilog -sv -DSYNTHESIS gen/$$d.sv; synth_xilinx -family xc7 -top $$d; stat" 2>&1 | awk "/=== $$d ===/,/End of script/"; \
	done

pnr: gen
	@echo "=== Post-Synthesis Gate-Level LEC (RTL === synth_ecp5 Netlist) & Real Lattice ECP5-85F Post-Route P&R ==="
	@set -e; for d in $(PNR_GATE_LEC); do \
	  yosys -q -p "read_verilog -sv -DSYNTHESIS gen/$$d.sv; synth_ecp5 -top $$d -json gen/$${d}_ecp5.json; write_verilog -noattr gen/$${d}_ecp5_gates.v"; \
	  yosys -q -p "read_verilog -sv -DSYNTHESIS gen/$$d.sv; prep -top $$d; memory_map; flatten; rename $$d gold; design -stash gold; read_verilog +/ecp5/cells_sim.v; read_verilog gen/$${d}_ecp5_gates.v; hierarchy -top $$d; proc; memory_map; flatten; opt; rename $$d gate; design -copy-from gold -as gold gold; miter -equiv -flatten -make_assert -ignore_gold_x gold gate miter; hierarchy -top miter; sat -verify -prove-asserts -prove-skip 1 -seq 4 -set-init-zero -set-at 1 in_reset 1 -set-at 2 in_reset 0 miter"; \
	  echo "  [GATE-LEC PASS] RTL gen/$$d.sv === Post-synth_ecp5 Gate Netlist (4-cycle SAT miter!)"; \
	  nextpnr-ecp5 --85k --package CABGA381 --json gen/$${d}_ecp5.json --out-of-context --freq 100 2>&1 | grep -E "Max frequency for clock|TRELLIS_COMB|TRELLIS_FF|DP16KD" | sed "s/^/  [$$d] /"; \
	done
	@set -e; for d in $(PNR_ONLY); do \
	  yosys -q -p "read_verilog -sv -DSYNTHESIS gen/$$d.sv; synth_ecp5 -top $$d -json gen/$${d}_ecp5.json"; \
	  nextpnr-ecp5 --85k --package CABGA381 --json gen/$${d}_ecp5.json --out-of-context --freq 100 2>&1 | grep -E "Max frequency for clock|TRELLIS_COMB|TRELLIS_FF|DP16KD" | sed "s/^/  [$$d] /"; \
	done

live_crosscheck: cosim
	@echo "=== Live Rust leanXMSS Proof -> CppSim == Verilator RTL Cross-Check (576 live EF vectors) ==="
	(cd ../leanvm-cpu-turbo && cargo run --release -p lean_vm_turbo --bin dump_hdl_vectors -- ../leanvm-hdl/gen/live_leanvm_vectors.txt)
	c++ -O2 -std=c++17 -DWITH_VERILATOR -Igen \
	  -I$$(verilator -getenv VERILATOR_ROOT)/include -I$$(verilator -getenv VERILATOR_ROOT)/include/vltstd \
	  -Isim/obj_verilator_MerkleLeafHashCore -Isim/obj_verilator_LeanVMHbmProverTop \
	  sim/tb_live_crosscheck.cpp \
	  $$(verilator -getenv VERILATOR_ROOT)/include/verilated.cpp \
	  $$(verilator -getenv VERILATOR_ROOT)/include/verilated_threads.cpp \
	  sim/obj_verilator_MerkleLeafHashCore/VMerkleLeafHashCore__ALL.a \
	  sim/obj_verilator_LeanVMHbmProverTop/VLeanVMHbmProverTop__ALL.a \
	  -pthread -o sim/obj_verilator_LeanVMHbmProverTop/run_live_crosscheck
	./sim/obj_verilator_LeanVMHbmProverTop/run_live_crosscheck gen/live_leanvm_vectors.txt

clean:
	rm -rf gen .lake/build sim/obj_*
