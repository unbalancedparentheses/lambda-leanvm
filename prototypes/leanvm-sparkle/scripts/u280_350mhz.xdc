# =============================================================================
# Timing & Physical Constraints for AMD/Xilinx Alveo U280 (xcu280-fsvh2892-2L-e)
# and AWS F2 (xcvu47p-fsvh2892-2-e) Out-of-Context Synthesis @ 350 MHz
# =============================================================================

# Primary HBM2 / AXI4-Stream Prover Kernel Clock: 350 MHz (period = 2.857 ns)
create_clock -name clk_hbm_kernel -period 2.857 [get_ports clk]

# Conservative clock uncertainty for UltraScale+ HBM2 SLR crossings (120 ps jitter + margin)
set_clock_uncertainty 0.120 [get_clocks clk_hbm_kernel]

# OOC boundary budgets (15% of period = 0.43 ns) for AXI4-Stream HBM2 SLR slice handoff
set_input_delay  -clock clk_hbm_kernel -max 0.430 [get_ports -filter {DIRECTION == IN  && NAME != "clk"}]
set_input_delay  -clock clk_hbm_kernel -min 0.050 [get_ports -filter {DIRECTION == IN  && NAME != "clk"}]
set_output_delay -clock clk_hbm_kernel -max 0.430 [get_ports -filter {DIRECTION == OUT}]
set_output_delay -clock clk_hbm_kernel -min 0.050 [get_ports -filter {DIRECTION == OUT}]

# Reset is synchronous in Sparkle-generated RTL (`always_ff @(posedge clk) if (rst)`)
# Encourage high-fanout reset replication across SLR clock regions
set_property MAX_FANOUT 64 [get_nets -quiet rst*]
