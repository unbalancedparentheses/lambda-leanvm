# ==============================================================================
# Xilinx Virtex UltraScale+ VU47P HBM2 (AWS F2) Timing & 3-SLR Floorplan XDC
# Target clock: 250 MHz (4.0 ns period) on clk_main_a0
# ==============================================================================

create_clock -name clk_main_a0 -period 4.000 [get_ports clk_main_a0]
set_clock_uncertainty 0.150 [get_clocks clk_main_a0]

# Async reset false-path (synchronized in AWS F2 Shell)
set_false_path -from [get_ports rst_main_n]

# VU47P 3-SLR physical floorplan (HBM2 stacks live on SLR0 bottom edge):
#   SLR0: Prover Clusters 0..1 (direct HBM2 AXI4 channels)
#   SLR1: Prover Clusters 2..3 + KeccakPipe24 banks 0..3
#   SLR2: KeccakPipe24 banks 4..7
create_pblock pblock_slr0
resize_pblock pblock_slr0 -add {SLR0}
add_cells_to_pblock pblock_slr0 [get_cells -quiet {gen_cluster[0].u_cluster gen_cluster[1].u_cluster}]

create_pblock pblock_slr1
resize_pblock pblock_slr1 -add {SLR1}
add_cells_to_pblock pblock_slr1 [get_cells -quiet {gen_cluster[2].u_cluster gen_cluster[3].u_cluster gen_keccak24[0].u_mk_pipe gen_keccak24[1].u_mk_pipe gen_keccak24[2].u_mk_pipe gen_keccak24[3].u_mk_pipe}]

create_pblock pblock_slr2
resize_pblock pblock_slr2 -add {SLR2}
add_cells_to_pblock pblock_slr2 [get_cells -quiet {gen_keccak24[4].u_mk_pipe gen_keccak24[5].u_mk_pipe gen_keccak24[6].u_mk_pipe gen_keccak24[7].u_mk_pipe}]
