# =============================================================================
# Xilinx Alveo U280 / AWS F2 Non-Project Batch Synthesis & OOC Implementation
# Target Device : xcu280-fsvh2892-2L-e (UltraScale+ HBM2)
# Target Clock  : 350 MHz (2.857 ns period, see scripts/u280_350mhz.xdc)
#
# Usage (from prototypes/leanvm-sparkle/):
#   vivado -mode batch -source scripts/vivado_u280.tcl -tclargs leanvm_u280_shell
#   vivado -mode batch -source scripts/vivado_u280.tcl -tclargs keccak_f1600_pipe
#   vivado -mode batch -source scripts/vivado_u280.tcl -tclargs leanvm_prover_tile
#
# For AWS F2 (AMD Virtex UltraScale+ VU47P HBM, xcvu47p-fsvh2892-2-e), override
# PART on the command line:
#   vivado -mode batch -source scripts/vivado_u280.tcl -tclargs leanvm_u280_shell xcvu47p-fsvh2892-2-e
# =============================================================================

set target [expr {$argc >= 1 ? [lindex $argv 0] : "leanvm_u280_shell"}]
set part   [expr {$argc >= 2 ? [lindex $argv 1] : "xcu280-fsvh2892-2L-e"}]

array set top_map {
    leanvm_u280_shell   LeanVMSparkle_AxiHbmShell_synth_leanVMAxiShell
    leanvm_prover_tile  LeanVMSparkle_ProverTile_synth_leanVMProverTile
    keccak_f1600_pipe   LeanVMSparkle_KeccakPipe_synth_keccakF1600Pipe
    mul_e_pipe          LeanVMSparkle_FieldTower_synth_mulEPipe
    mac_e_pipe          LeanVMSparkle_AdditiveNTT_synth_macEPipe
    ntt_butterfly_pipe  LeanVMSparkle_AdditiveNTT_synth_nttButterflyPipe
}

if {![info exists top_map($target)]} {
    puts "ERROR: Unknown target '$target'. Choose one of: [array names top_map]"
    exit 1
}

set top_module $top_map($target)
set sv_file    "build/verilog/${target}.sv"
set xdc_file   "scripts/u280_350mhz.xdc"
set out_dir    "build/vivado/${target}_${part}"

file mkdir $out_dir
puts "=== Vivado OOC Flow: target=$target top=$top_module part=$part ==="

# 1. Read Sparkle-generated SystemVerilog & 350 MHz timing constraints
read_verilog -sv $sv_file
read_xdc $xdc_file

# 2. Out-of-Context (OOC) synthesis (no top-level I/O buffers; pure SLR fabric)
#    Binary-field datapath uses 0 DSP48E2 & 0 CARRY8; enable LUT combining + retiming
synth_design \
    -top $top_module \
    -part $part \
    -mode out_of_context \
    -directive PerformanceOptimized \
    -retiming \
    -no_lc false

write_checkpoint -force "${out_dir}/${target}_synth.dcp"
report_utilization -hierarchical -file "${out_dir}/${target}_util_synth.rpt"
report_timing_summary -delay_type max -max_paths 10 -file "${out_dir}/${target}_timing_synth.rpt"

# 3. Physical optimization, placement, and routing (OOC P&R for true Fmax)
opt_design   -directive Explore
place_design -directive ExtraNetDelay_high
phys_opt_design -directive AggressiveExplore
route_design -directive AggressiveExplore
phys_opt_design -directive AggressiveExplore

# 4. Final OOC checkpoint & sign-off reports
write_checkpoint -force "${out_dir}/${target}_routed.dcp"
report_utilization -hierarchical -file "${out_dir}/${target}_util_routed.rpt"
report_timing_summary -delay_type min_max -report_unconstrained -max_paths 20 \
    -file "${out_dir}/${target}_timing_routed.rpt"
report_power -file "${out_dir}/${target}_power_routed.rpt"

set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "=== COMPLETE: ${target} on ${part} | Post-Route WNS = ${wns} ns (target 350 MHz = 2.857 ns) ==="
exit 0
