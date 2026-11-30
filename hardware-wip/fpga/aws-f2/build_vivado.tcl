# ==============================================================================
# Reproducible Vivado UltraScale+ VU47P (AWS F2) Synthesis + P&R Build Script
# Usage (on AWS F2 / Vivado machine):
#   cd leanvm-hdl && make generate
#   vivado -mode batch -source fpga/aws-f2/build_vivado.tcl
# ==============================================================================

set part "xcvu47p-fsvh2892-2-e"
set out_dir "gen/vivado_vu47p"
file mkdir $out_dir

read_verilog -sv gen/LeanVMFpgaTop.sv
read_verilog -sv gen/MerkleNodeHashPipe.sv
read_verilog -sv fpga/aws-f2/cl_leanvm_top.sv
read_xdc fpga/aws-f2/leanvm_vu47p.xdc

# Out-of-context synthesis at 250 MHz with retiming & UltraScale+ BRAM inference
synth_design -top cl_leanvm_top -part $part -mode out_of_context -retiming -verilog_define SYNTHESIS
report_utilization -file $out_dir/util_synth.rpt
report_timing_summary -file $out_dir/timing_synth.rpt

# Full Place & Route + Physical Optimization
opt_design -directive Explore
place_design -directive Explore
phys_opt_design -directive AggressiveExplore
route_design -directive Explore
phys_opt_design -directive AggressiveExplore

write_checkpoint -force $out_dir/cl_leanvm_routed.dcp
report_utilization -hierarchical -file $out_dir/util_routed.rpt
report_timing_summary -max_paths 20 -file $out_dir/timing_routed.rpt
report_power -file $out_dir/power_routed.rpt

puts "=== Vivado VU47P P&R COMPLETE — reports in $out_dir/ ==="
