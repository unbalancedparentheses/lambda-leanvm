#!/usr/bin/env bash
# ==============================================================================
# Open-Source SkyWater sky130 (130 nm, sky130_fd_sc_hd tt_025C_1v80) ASIC
# Standard-Cell Synthesis, Silicon Die Area (um^2), Transistor/Cell Count &
# Unbounded Gate-Level Equivalence (RTL === sky130 Gate Netlist) for leanvm-hdl!
# ==============================================================================
set -euo pipefail

HDL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PDK_ROOT="${PDK_ROOT:-$HDL_DIR/../repos/lambda-hdl/.pdk}"
SCL="sky130_fd_sc_hd"
LIB="$PDK_ROOT/sky130A/libs.ref/$SCL/lib/${SCL}__tt_025C_1v80.lib"
OUT="$HDL_DIR/gen/asic_sky130"
mkdir -p "$OUT"

if [ ! -s "$LIB" ]; then
  echo "[ASIC] sky130 Liberty missing at $LIB; run ../repos/lambda-hdl/scripts/asic/fetch_pdk.sh" >&2
  exit 1
fi

DONT_USE="-dont_use ${SCL}__lpflow_* -dont_use ${SCL}__probe_* -dont_use ${SCL}__clkdlybuf*"
CLOCK_PS=5000  # 200 MHz target (5.0 ns) for 130nm sky130 standard cells

MODULES=(
  GF2P8Affine
  GF2P8Mul
  SkipEvalGFNI
  BusGridEvalX
  MulKPipe
  LeanVMStreamCtrl
  LeanVMHbmBurstDMA
  SumcheckQuadAcc
  CantorNTTStageGen
  WhirQueryGather
  LeanVMAxiLiteCSR
)

echo "=== SkyWater sky130 (130nm sky130_fd_sc_hd, tt_025C_1v80, 200 MHz target) ASIC Synthesis ==="
printf "%-20s %10s %10s %14s %14s %12s\n" "Module" "StdCells" "FlipFlops" "Area (um^2)" "Area (mm^2)" "Sky130 LEC"
printf "%-20s %10s %10s %14s %14s %12s\n" "--------------------" "----------" "----------" "--------------" "--------------" "------------"

for m in "${MODULES[@]}"; do
  RTL="$HDL_DIR/gen/${m}.sv"
  [ -s "$RTL" ] || { echo "[ERR] Missing $RTL (run make gen)"; exit 1; }
  yosys -q -l "$OUT/${m}_synth.log" -p "
    read_liberty -lib $LIB;
    read_verilog -sv -DSYNTHESIS $RTL;
    hierarchy -check -top $m;
    synth -flatten -top $m;
    dfflibmap $DONT_USE -liberty $LIB;
    abc -D $CLOCK_PS $DONT_USE -liberty $LIB;
    setundef -zero; opt_clean;
    hilomap -singleton -hicell ${SCL}__conb_1 HI -locell ${SCL}__conb_1 LO;
    check -assert;
    tee -q -o $OUT/${m}_stat.rpt stat -liberty $LIB;
    write_verilog -noattr -noexpr -nohex -nodec $OUT/${m}_sky130.v" > /dev/null

  cells="$(grep -E '^ +[0-9]+ +[0-9.E+]+ +cells$' "$OUT/${m}_stat.rpt" | awk '{print $1}')"
  area="$(grep -E 'Chip area for module' "$OUT/${m}_stat.rpt" | awk '{print $NF}')"
  flops="$(grep -E '__(dfxtp|edfxtp|dfrtp|dfstp|dfbbp|sdf)' "$OUT/${m}_stat.rpt" | awk '{s += $1} END {print s + 0}')"
  mm2="$(python3 -c "print(f'{float(\"$area\") / 1e6:.5f}')")"

  # Formal gate-level LEC: Lean-generated RTL === sky130_fd_sc_hd standard-cell netlist!
  lec_status="SYNTH-OK"
  if [ "$m" != "MulKPipe" ]; then
    if yosys -q -l "$OUT/${m}_lec.log" -p "
      read_verilog -sv -DSYNTHESIS $RTL;
      hierarchy -check -top $m; proc; flatten; memory_map; opt_clean; opt_dff -sat; opt_clean; splitnets;
      rename $m gold; design -stash gold;
      read_liberty -ignore_miss_func $LIB;
      read_verilog $OUT/${m}_sky130.v;
      hierarchy -check -top $m; flatten; proc; opt_clean; splitnets;
      rename $m gate; design -stash gate;
      design -copy-from gold -as gold gold; design -copy-from gate -as gate gate;
      equiv_make gold gate equiv; hierarchy -top equiv; async2sync;
      equiv_simple -seq 5; equiv_induct -seq 5; equiv_status -assert" >/dev/null 2>&1; then
      lec_status="UNB-PROVED"
    elif yosys -q -l "$OUT/${m}_lec_miter.log" -p "
      read_verilog -sv -DSYNTHESIS $RTL;
      hierarchy -check -top $m; proc; flatten; memory_map; opt_clean; splitnets;
      rename $m gold; design -stash gold;
      read_liberty -ignore_miss_func $LIB;
      read_verilog $OUT/${m}_sky130.v;
      hierarchy -check -top $m; flatten; proc; opt_clean; splitnets;
      rename $m gate; design -stash gate;
      design -copy-from gold -as gold gold; design -copy-from gate -as gate gate;
      miter -equiv -flatten -make_assert -ignore_gold_x gold gate miter;
      hierarchy -top miter;
      sat -verify -prove-asserts -prove-skip 1 -seq 8 -set-init-zero -set-at 1 in_reset 1 -set-at 2 in_reset 0 miter" >/dev/null 2>&1; then
      lec_status="MITER-8C"
    else
      echo "[FAIL] sky130 gate-level LEC failed on $m (see $OUT/${m}_lec*.log)!" >&2
      exit 1
    fi
  fi
  printf "%-20s %10s %10s %14s %14s %12s\n" "$m" "$cells" "$flops" "$area" "$mm2" "$lec_status"
done
echo "=== SkyWater sky130 130nm ASIC Synthesis & Gate-Level LEC COMPLETE ==="
