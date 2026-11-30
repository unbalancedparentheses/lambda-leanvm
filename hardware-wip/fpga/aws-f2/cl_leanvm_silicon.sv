// =============================================================================
// AWS F2 (Xilinx VU47P) custom logic top: four `lambda-hdl` engines behind the
// F2 Shell OCL AXI4-Lite BAR0 (through a register slice):
//   1. LeanVMProverTile     (modes 0..3: AdditiveNTT, FoldedStackL0, BusFold4To1, Cyclic5Quad3)
//   2. MerkleNodeHashPipe   (24-stage KeccakPipe24, one parent hash per cycle)
//   3. FiatShamirSponge     (EF transcript::Sponge duplex challenger)
//   4. LeanVMUramPlanarBank (2 x URAM288, 4,096 x 128-bit = 64 KiB)
// Replaces `cl_axil_reg_access.sv` in the AWS F2 HDK (`small_shell`).
//
// STATUS: NOT YET ON HARDWARE. The HDK build of this top stopped during routing
// with timing failing (WNS -0.208 ns, 388 nets not routed); no AFI exists.
// Host test: test_leanvm_f2_silicon.cpp. Register map: see the CSR case
// statements below.
// =============================================================================

`include "cl_axil_reg_access_defines.vh"

module cl_axil_reg_access (
  `include "cl_ports.vh"
);

`include "cl_id_defines.vh"
`include "unused_flr_template.inc"
`include "unused_ddr_template.inc"
`include "unused_cl_sda_template.inc"
`include "unused_apppf_irq_template.inc"
`include "unused_dma_pcis_template.inc"
`include "unused_pcim_template.inc"

  assign cl_sh_id0 = `CL_SH_ID0;
  assign cl_sh_id1 = `CL_SH_ID1;

  wire rst = ~rst_main_n;

  // ---------------------------------------------------------------------------
  // AWS F2 OCL AXI4-Lite Register Slice (clean timing boundary with F2 Shell)
  // ---------------------------------------------------------------------------
  logic         sh_ocl_awvalid_q;
  logic [31:0]  sh_ocl_awaddr_q;
  logic         sh_ocl_wvalid_q;
  logic [31:0]  sh_ocl_wdata_q;
  logic [3:0]   sh_ocl_wstrb_q;
  logic         sh_ocl_bready_q;
  logic         sh_ocl_arvalid_q;
  logic [31:0]  sh_ocl_araddr_q;
  logic         sh_ocl_rready_q;
  logic         ocl_sh_awready_q;
  logic         ocl_sh_wready_q;
  logic         ocl_sh_bvalid_q;
  logic [1:0]   ocl_sh_bresp_q;
  logic         ocl_sh_arready_q;
  logic         ocl_sh_rvalid_q;
  logic [31:0]  ocl_sh_rdata_q;
  logic [1:0]   ocl_sh_rresp_q;

  axi_register_slice_light AXIL_OCL_REG_SLC (
    .aclk          (clk_main_a0),
    .aresetn       (rst_main_n),
    .s_axi_awaddr  (ocl_cl_awaddr),
    .s_axi_awprot  (3'h0),
    .s_axi_awvalid (ocl_cl_awvalid),
    .s_axi_awready (cl_ocl_awready),
    .s_axi_wdata   (ocl_cl_wdata),
    .s_axi_wstrb   (ocl_cl_wstrb),
    .s_axi_wvalid  (ocl_cl_wvalid),
    .s_axi_wready  (cl_ocl_wready),
    .s_axi_bresp   (cl_ocl_bresp),
    .s_axi_bvalid  (cl_ocl_bvalid),
    .s_axi_bready  (ocl_cl_bready),
    .s_axi_araddr  (ocl_cl_araddr),
    .s_axi_arprot  (3'h0),
    .s_axi_arvalid (ocl_cl_arvalid),
    .s_axi_arready (cl_ocl_arready),
    .s_axi_rdata   (cl_ocl_rdata),
    .s_axi_rresp   (cl_ocl_rresp),
    .s_axi_rvalid  (cl_ocl_rvalid),
    .s_axi_rready  (ocl_cl_rready),
    .m_axi_awaddr  (sh_ocl_awaddr_q),
    .m_axi_awprot  (),
    .m_axi_awvalid (sh_ocl_awvalid_q),
    .m_axi_awready (ocl_sh_awready_q),
    .m_axi_wdata   (sh_ocl_wdata_q),
    .m_axi_wstrb   (sh_ocl_wstrb_q),
    .m_axi_wvalid  (sh_ocl_wvalid_q),
    .m_axi_wready  (ocl_sh_wready_q),
    .m_axi_bresp   (ocl_sh_bresp_q),
    .m_axi_bvalid  (ocl_sh_bvalid_q),
    .m_axi_bready  (sh_ocl_bready_q),
    .m_axi_araddr  (sh_ocl_araddr_q),
    .m_axi_arvalid (sh_ocl_arvalid_q),
    .m_axi_arready (ocl_sh_arready_q),
    .m_axi_rdata   (ocl_sh_rdata_q),
    .m_axi_rresp   (ocl_sh_rresp_q),
    .m_axi_rvalid  (ocl_sh_rvalid_q),
    .m_axi_rready  (sh_ocl_rready_q)
  );

  // ---------------------------------------------------------------------------
  // Decoupled ARM AMBA AXI4-Lite Slave (same proven protocol as LeanVMAxiLiteCSR)
  // ---------------------------------------------------------------------------
  logic        aw_hold_r, w_hold_r;
  logic [11:0] aw_addr_r;
  logic [31:0] w_data_r;

  assign ocl_sh_awready_q = ~aw_hold_r && ~ocl_sh_bvalid_q;
  assign ocl_sh_wready_q  = ~w_hold_r  && ~ocl_sh_bvalid_q;
  assign ocl_sh_arready_q = ~ocl_sh_rvalid_q;
  assign ocl_sh_bresp_q   = 2'b00;
  assign ocl_sh_rresp_q   = 2'b00;

  wire aw_fire   = sh_ocl_awvalid_q && ocl_sh_awready_q;
  wire w_fire    = sh_ocl_wvalid_q  && ocl_sh_wready_q;
  wire ar_fire   = sh_ocl_arvalid_q && ocl_sh_arready_q;
  wire wr_commit = (aw_hold_r || aw_fire) && (w_hold_r || w_fire) && ~ocl_sh_bvalid_q;
  wire [11:0] wr_addr = aw_hold_r ? aw_addr_r : sh_ocl_awaddr_q[11:0];
  wire [31:0] wr_data = w_hold_r  ? w_data_r  : sh_ocl_wdata_q;

  // ---------------------------------------------------------------------------
  // Engine 1: LeanVMProverTile (Modes 0..3 + Live Silicon Burst Benchmark!)
  // ---------------------------------------------------------------------------
  logic [63:0] t_x0_lo, t_x0_hi, t_x1_lo, t_x1_hi, t_x2_lo, t_x2_hi, t_x3_lo, t_x3_hi;
  logic [63:0] t_c0_lo, t_c0_hi, t_c1_lo, t_c1_hi, t_c2_lo, t_c2_hi;
  logic [1:0]  t_mode_r;
  logic [31:0] t_burst_n_r, t_rem_r, t_ops_done_r, t_cycles_r;
  logic        t_busy_r, t_done_r, t_valid_in_r;
  logic [63:0] t_out_lo_r, t_out_hi_r, t_sum_lo_r, t_sum_hi_r;

  wire        tile_vout;
  wire [63:0] tile_olo, tile_ohi;

  LeanVMProverTile u_prover_tile (
    .clock     (clk_main_a0),
    .reset     (rst),
    .valid_in  (t_valid_in_r),
    .mode      (t_mode_r),
    .x0_lo     (t_x0_lo ^ {32'd0, t_rem_r}),
    .x0_hi     (t_x0_hi),
    .x1_lo     (t_x1_lo),
    .x1_hi     (t_x1_hi),
    .x2_lo     (t_x2_lo),
    .x2_hi     (t_x2_hi),
    .x3_lo     (t_x3_lo),
    .x3_hi     (t_x3_hi),
    .c0_lo     (t_c0_lo),
    .c0_hi     (t_c0_hi),
    .c1_lo     (t_c1_lo),
    .c1_hi     (t_c1_hi),
    .c2_lo     (t_c2_lo),
    .c2_hi     (t_c2_hi),
    .valid_out (tile_vout),
    .out_lo    (tile_olo),
    .out_hi    (tile_ohi)
  );

  // ---------------------------------------------------------------------------
  // Engine 2: MerkleNodeHashPipe (24-stage KeccakPipe24 @ 1 parent hash / cycle!)
  // ---------------------------------------------------------------------------
  logic [63:0] mk_l0, mk_l1, mk_l2, mk_l3, mk_r0, mk_r1, mk_r2, mk_r3;
  logic [31:0] mk_burst_n_r, mk_rem_r, mk_done_cnt_r, mk_cycles_r;
  logic        mk_busy_r, mk_done_r, mk_valid_in_r;
  logic [63:0] mk_p0_r, mk_p1_r, mk_p2_r, mk_p3_r;

  wire        mk_vout;
  wire [63:0] mk_p0_w, mk_p1_w, mk_p2_w, mk_p3_w;

  MerkleNodeHashPipe u_merkle_pipe24 (
    .clock     (clk_main_a0),
    .reset     (rst),
    .valid_in  (mk_valid_in_r),
    .left0     (mk_l0 ^ {32'd0, mk_rem_r}),
    .left1     (mk_l1),
    .left2     (mk_l2),
    .left3     (mk_l3),
    .right0    (mk_r0),
    .right1    (mk_r1),
    .right2    (mk_r2),
    .right3    (mk_r3),
    .valid_out (mk_vout),
    .parent0   (mk_p0_w),
    .parent1   (mk_p1_w),
    .parent2   (mk_p2_w),
    .parent3   (mk_p3_w)
  );

  // ---------------------------------------------------------------------------
  // Engine 3: FiatShamirSponge (Bit-Exact EF transcript::Sponge Duplex Hardware!)
  // ---------------------------------------------------------------------------
  logic [63:0] fs_iv0, fs_iv1, fs_iv2, fs_iv3, fs_pb0, fs_pb1, fs_pb2, fs_pb3;
  logic [63:0] fs_vlo, fs_vhi;
  logic        fs_cmd_v_r, fs_chal_sticky_r;
  logic [1:0]  fs_cmd_op_r;

  wire        fs_ready_w, fs_chal_v_w;
  wire [63:0] fs_clo_w, fs_chi_w, fs_pow_w;
  wire [2:0]  fs_npend_w;

  FiatShamirSponge u_fs_sponge (
    .clock      (clk_main_a0),
    .reset      (rst),
    .cmd_valid  (fs_cmd_v_r),
    .cmd_op     (fs_cmd_op_r),
    .val_lo     (fs_vlo),
    .val_hi     (fs_vhi),
    .val_tag    (64'd1), // DS_OBSERVE = 1
    .iv0        (fs_iv0), .iv1 (fs_iv1), .iv2 (fs_iv2), .iv3 (fs_iv3),
    .pub0       (fs_pb0), .pub1(fs_pb1), .pub2(fs_pb2), .pub3(fs_pb3),
    .cmd_ready  (fs_ready_w),
    .chal_valid (fs_chal_v_w),
    .chal_lo    (fs_clo_w),
    .chal_hi    (fs_chi_w),
    .pow_out    (fs_pow_w),
    .n_pending  (fs_npend_w)
  );

  // ---------------------------------------------------------------------------
  // Engine 4: LeanVMUramPlanarBank (2 x Hard Xilinx URAM288 = 64 KiB UltraRAM!)
  // ---------------------------------------------------------------------------
  logic [11:0] ur_addr_r;
  logic [63:0] ur_wlo_r, ur_whi_r;
  logic        ur_we_r, ur_re_r;
  wire  [63:0] ur_rlo_w, ur_rhi_w;

  LeanVMUramPlanarBank u_uram_bank (
    .clock   (clk_main_a0),
    .reset   (rst),
    .rd_en   (ur_re_r),
    .rd_addr (ur_addr_r),
    .wr_en   (ur_we_r),
    .wr_addr (ur_addr_r),
    .wr_lo   (ur_wlo_r),
    .wr_hi   (ur_whi_r),
    .rd_lo   (ur_rlo_w),
    .rd_hi   (ur_rhi_w)
  );

  // ---------------------------------------------------------------------------
  // Free-running hardware clock counter (lets host calibrate exact F2 MHz!)
  // ---------------------------------------------------------------------------
  logic [31:0] free_cyc_r;

  // ---------------------------------------------------------------------------
  // Register Write & Engine Control Sequencer
  // ---------------------------------------------------------------------------
  always_ff @(posedge clk_main_a0) begin
    if (rst) begin
      aw_hold_r       <= 1'b0;
      w_hold_r        <= 1'b0;
      aw_addr_r       <= 12'd0;
      w_data_r        <= 32'd0;
      ocl_sh_bvalid_q <= 1'b0;
      ocl_sh_rvalid_q <= 1'b0;
      ocl_sh_rdata_q  <= 32'd0;
      free_cyc_r      <= 32'd0;

      t_mode_r <= 2'd0; t_burst_n_r <= 32'd1; t_rem_r <= 32'd0;
      t_ops_done_r <= 32'd0; t_cycles_r <= 32'd0;
      t_busy_r <= 1'b0; t_done_r <= 1'b0; t_valid_in_r <= 1'b0;
      t_out_lo_r <= 64'd0; t_out_hi_r <= 64'd0; t_sum_lo_r <= 64'd0; t_sum_hi_r <= 64'd0;
      t_x0_lo <= 64'd0; t_x0_hi <= 64'd0; t_x1_lo <= 64'd0; t_x1_hi <= 64'd0;
      t_x2_lo <= 64'd0; t_x2_hi <= 64'd0; t_x3_lo <= 64'd0; t_x3_hi <= 64'd0;
      t_c0_lo <= 64'd0; t_c0_hi <= 64'd0; t_c1_lo <= 64'd0; t_c1_hi <= 64'd0;
      t_c2_lo <= 64'd0; t_c2_hi <= 64'd0;

      mk_l0 <= 64'd0; mk_l1 <= 64'd0; mk_l2 <= 64'd0; mk_l3 <= 64'd0;
      mk_r0 <= 64'd0; mk_r1 <= 64'd0; mk_r2 <= 64'd0; mk_r3 <= 64'd0;
      mk_burst_n_r <= 32'd1; mk_rem_r <= 32'd0; mk_done_cnt_r <= 32'd0; mk_cycles_r <= 32'd0;
      mk_busy_r <= 1'b0; mk_done_r <= 1'b0; mk_valid_in_r <= 1'b0;
      mk_p0_r <= 64'd0; mk_p1_r <= 64'd0; mk_p2_r <= 64'd0; mk_p3_r <= 64'd0;

      fs_iv0 <= 64'd0; fs_iv1 <= 64'd0; fs_iv2 <= 64'd0; fs_iv3 <= 64'd0;
      fs_pb0 <= 64'd0; fs_pb1 <= 64'd0; fs_pb2 <= 64'd0; fs_pb3 <= 64'd0;
      fs_vlo <= 64'd0; fs_vhi <= 64'd0;
      fs_cmd_v_r <= 1'b0; fs_cmd_op_r <= 2'd0; fs_chal_sticky_r <= 1'b0;

      ur_addr_r <= 12'd0; ur_wlo_r <= 64'd0; ur_whi_r <= 64'd0;
      ur_we_r <= 1'b0; ur_re_r <= 1'b0;
    end else begin
      free_cyc_r <= free_cyc_r + 32'd1;

      // Default 1-cycle strobes low
      t_valid_in_r  <= 1'b0;
      mk_valid_in_r <= 1'b0;
      fs_cmd_v_r    <= 1'b0;
      ur_we_r       <= 1'b0;
      ur_re_r       <= 1'b0;

      // AXI4-Lite handshakes
      if (aw_fire && ~wr_commit) begin aw_hold_r <= 1'b1; aw_addr_r <= sh_ocl_awaddr_q[11:0]; end
      if (w_fire  && ~wr_commit) begin w_hold_r  <= 1'b1; w_data_r  <= sh_ocl_wdata_q; end
      if (wr_commit) begin
        aw_hold_r       <= 1'b0;
        w_hold_r        <= 1'b0;
        ocl_sh_bvalid_q <= 1'b1;
      end else if (ocl_sh_bvalid_q && sh_ocl_bready_q) begin
        ocl_sh_bvalid_q <= 1'b0;
      end

      // Engine 1: ProverTile streaming burst controller
      if (t_busy_r) begin
        t_cycles_r <= t_cycles_r + 32'd1;
        if (t_rem_r != 32'd0) begin
          t_valid_in_r <= 1'b1;
          t_rem_r      <= t_rem_r - 32'd1;
        end
        if (tile_vout) begin
          t_out_lo_r   <= tile_olo;
          t_out_hi_r   <= tile_ohi;
          t_sum_lo_r   <= t_sum_lo_r ^ tile_olo;
          t_sum_hi_r   <= t_sum_hi_r ^ tile_ohi;
          t_ops_done_r <= t_ops_done_r + 32'd1;
          if ((t_ops_done_r + 32'd1) == t_burst_n_r) begin
            t_busy_r <= 1'b0;
            t_done_r <= 1'b1;
          end
        end
      end

      // Engine 2: MerkleNodeHashPipe (24-stage KeccakPipe24) streaming burst controller
      if (mk_busy_r) begin
        mk_cycles_r <= mk_cycles_r + 32'd1;
        if (mk_rem_r != 32'd0) begin
          mk_valid_in_r <= 1'b1;
          mk_rem_r      <= mk_rem_r - 32'd1;
        end
        if (mk_vout) begin
          mk_p0_r       <= mk_p0_w;
          mk_p1_r       <= mk_p1_w;
          mk_p2_r       <= mk_p2_w;
          mk_p3_r       <= mk_p3_w;
          mk_done_cnt_r <= mk_done_cnt_r + 32'd1;
          if ((mk_done_cnt_r + 32'd1) == mk_burst_n_r) begin
            mk_busy_r <= 1'b0;
            mk_done_r <= 1'b1;
          end
        end
      end

      // Engine 3: Sticky chal_valid capture
      if (fs_chal_v_w) fs_chal_sticky_r <= 1'b1;

      // CSR Writes
      if (wr_commit) begin
        case (wr_addr)
          // Engine 1: ProverTile operands, challenges, control
          12'h100: t_x0_lo[31:0]  <= wr_data;
          12'h104: t_x0_lo[63:32] <= wr_data;
          12'h108: t_x0_hi[31:0]  <= wr_data;
          12'h10C: t_x0_hi[63:32] <= wr_data;
          12'h110: t_x1_lo[31:0]  <= wr_data;
          12'h114: t_x1_lo[63:32] <= wr_data;
          12'h118: t_x1_hi[31:0]  <= wr_data;
          12'h11C: t_x1_hi[63:32] <= wr_data;
          12'h120: t_x2_lo[31:0]  <= wr_data;
          12'h124: t_x2_lo[63:32] <= wr_data;
          12'h128: t_x2_hi[31:0]  <= wr_data;
          12'h12C: t_x2_hi[63:32] <= wr_data;
          12'h130: t_x3_lo[31:0]  <= wr_data;
          12'h134: t_x3_lo[63:32] <= wr_data;
          12'h138: t_x3_hi[31:0]  <= wr_data;
          12'h13C: t_x3_hi[63:32] <= wr_data;
          12'h140: t_c0_lo[31:0]  <= wr_data;
          12'h144: t_c0_lo[63:32] <= wr_data;
          12'h148: t_c0_hi[31:0]  <= wr_data;
          12'h14C: t_c0_hi[63:32] <= wr_data;
          12'h150: t_c1_lo[31:0]  <= wr_data;
          12'h154: t_c1_lo[63:32] <= wr_data;
          12'h158: t_c1_hi[31:0]  <= wr_data;
          12'h15C: t_c1_hi[63:32] <= wr_data;
          12'h160: t_c2_lo[31:0]  <= wr_data;
          12'h164: t_c2_lo[63:32] <= wr_data;
          12'h168: t_c2_hi[31:0]  <= wr_data;
          12'h16C: t_c2_hi[63:32] <= wr_data;
          12'h174: t_burst_n_r    <= (wr_data == 32'd0) ? 32'd1 : wr_data;
          12'h170: begin
            t_mode_r     <= wr_data[1:0];
            t_busy_r     <= 1'b1;
            t_done_r     <= 1'b0;
            t_ops_done_r <= 32'd0;
            t_cycles_r   <= 32'd0;
            t_sum_lo_r   <= 64'd0;
            t_sum_hi_r   <= 64'd0;
            t_rem_r      <= wr_data[9] ? t_burst_n_r : 32'd1;
            if (!wr_data[9]) t_burst_n_r <= 32'd1;
          end

          // Engine 2: MerkleNodeHashPipe (KeccakPipe24)
          12'h200: mk_l0[31:0]  <= wr_data;
          12'h204: mk_l0[63:32] <= wr_data;
          12'h208: mk_l1[31:0]  <= wr_data;
          12'h20C: mk_l1[63:32] <= wr_data;
          12'h210: mk_l2[31:0]  <= wr_data;
          12'h214: mk_l2[63:32] <= wr_data;
          12'h218: mk_l3[31:0]  <= wr_data;
          12'h21C: mk_l3[63:32] <= wr_data;
          12'h220: mk_r0[31:0]  <= wr_data;
          12'h224: mk_r0[63:32] <= wr_data;
          12'h228: mk_r1[31:0]  <= wr_data;
          12'h22C: mk_r1[63:32] <= wr_data;
          12'h230: mk_r2[31:0]  <= wr_data;
          12'h234: mk_r2[63:32] <= wr_data;
          12'h238: mk_r3[31:0]  <= wr_data;
          12'h23C: mk_r3[63:32] <= wr_data;
          12'h244: mk_burst_n_r <= (wr_data == 32'd0) ? 32'd1 : wr_data;
          12'h240: begin
            mk_busy_r     <= 1'b1;
            mk_done_r     <= 1'b0;
            mk_done_cnt_r <= 32'd0;
            mk_cycles_r   <= 32'd0;
            mk_rem_r      <= wr_data[1] ? mk_burst_n_r : 32'd1;
            if (!wr_data[1]) mk_burst_n_r <= 32'd1;
          end

          // Engine 3: FiatShamirSponge
          12'h300: fs_iv0[31:0]  <= wr_data;
          12'h304: fs_iv0[63:32] <= wr_data;
          12'h308: fs_iv1[31:0]  <= wr_data;
          12'h30C: fs_iv1[63:32] <= wr_data;
          12'h310: fs_iv2[31:0]  <= wr_data;
          12'h314: fs_iv2[63:32] <= wr_data;
          12'h318: fs_iv3[31:0]  <= wr_data;
          12'h31C: fs_iv3[63:32] <= wr_data;
          12'h320: fs_pb0[31:0]  <= wr_data;
          12'h324: fs_pb0[63:32] <= wr_data;
          12'h328: fs_pb1[31:0]  <= wr_data;
          12'h32C: fs_pb1[63:32] <= wr_data;
          12'h330: fs_pb2[31:0]  <= wr_data;
          12'h334: fs_pb2[63:32] <= wr_data;
          12'h338: fs_pb3[31:0]  <= wr_data;
          12'h33C: fs_pb3[63:32] <= wr_data;
          12'h340: fs_vlo[31:0]  <= wr_data;
          12'h344: fs_vlo[63:32] <= wr_data;
          12'h348: fs_vhi[31:0]  <= wr_data;
          12'h34C: fs_vhi[63:32] <= wr_data;
          12'h350: begin
            fs_cmd_v_r       <= 1'b1;
            fs_cmd_op_r      <= wr_data[1:0];
            fs_chal_sticky_r <= 1'b0;
          end

          // Engine 4: LeanVMUramPlanarBank (2 x URAM288)
          12'h400: ur_addr_r      <= wr_data[11:0];
          12'h404: ur_wlo_r[31:0] <= wr_data;
          12'h408: ur_wlo_r[63:32]<= wr_data;
          12'h40C: ur_whi_r[31:0] <= wr_data;
          12'h410: ur_whi_r[63:32]<= wr_data;
          12'h414: begin
            ur_we_r <= wr_data[0];
            ur_re_r <= wr_data[1];
          end
          default: ;
        endcase
      end

      // AXI4-Lite Read Channel
      if (ar_fire) begin
        ocl_sh_rvalid_q <= 1'b1;
        case (sh_ocl_araddr_q[11:0])
          12'h000: ocl_sh_rdata_q <= 32'h4C564D31; // "LVM1"
          12'h004: ocl_sh_rdata_q <= free_cyc_r;
          // Engine 1 readback
          12'h180: ocl_sh_rdata_q <= t_out_lo_r[31:0];
          12'h184: ocl_sh_rdata_q <= t_out_lo_r[63:32];
          12'h188: ocl_sh_rdata_q <= t_out_hi_r[31:0];
          12'h18C: ocl_sh_rdata_q <= t_out_hi_r[63:32];
          12'h190: ocl_sh_rdata_q <= t_sum_lo_r[31:0];
          12'h194: ocl_sh_rdata_q <= t_sum_lo_r[63:32];
          12'h198: ocl_sh_rdata_q <= t_sum_hi_r[31:0];
          12'h19C: ocl_sh_rdata_q <= t_sum_hi_r[63:32];
          12'h1A0: ocl_sh_rdata_q <= {30'd0, t_done_r, t_busy_r};
          12'h1A4: ocl_sh_rdata_q <= t_cycles_r;
          12'h1A8: ocl_sh_rdata_q <= t_ops_done_r;
          // Engine 2 readback
          12'h250: ocl_sh_rdata_q <= mk_p0_r[31:0];
          12'h254: ocl_sh_rdata_q <= mk_p0_r[63:32];
          12'h258: ocl_sh_rdata_q <= mk_p1_r[31:0];
          12'h25C: ocl_sh_rdata_q <= mk_p1_r[63:32];
          12'h260: ocl_sh_rdata_q <= mk_p2_r[31:0];
          12'h264: ocl_sh_rdata_q <= mk_p2_r[63:32];
          12'h268: ocl_sh_rdata_q <= mk_p3_r[31:0];
          12'h26C: ocl_sh_rdata_q <= mk_p3_r[63:32];
          12'h270: ocl_sh_rdata_q <= {30'd0, mk_done_r, mk_busy_r};
          12'h274: ocl_sh_rdata_q <= mk_cycles_r;
          12'h278: ocl_sh_rdata_q <= mk_done_cnt_r;
          // Engine 3 readback
          12'h360: ocl_sh_rdata_q <= fs_clo_w[31:0];
          12'h364: ocl_sh_rdata_q <= fs_clo_w[63:32];
          12'h368: ocl_sh_rdata_q <= fs_chi_w[31:0];
          12'h36C: ocl_sh_rdata_q <= fs_chi_w[63:32];
          12'h370: ocl_sh_rdata_q <= fs_pow_w[31:0];
          12'h374: ocl_sh_rdata_q <= fs_pow_w[63:32];
          12'h378: ocl_sh_rdata_q <= {27'd0, fs_npend_w, fs_chal_sticky_r, fs_ready_w};
          // Engine 4 readback (2 x URAM288)
          12'h420: ocl_sh_rdata_q <= ur_rlo_w[31:0];
          12'h424: ocl_sh_rdata_q <= ur_rlo_w[63:32];
          12'h428: ocl_sh_rdata_q <= ur_rhi_w[31:0];
          12'h42C: ocl_sh_rdata_q <= ur_rhi_w[63:32];
          default: ocl_sh_rdata_q <= 32'hDEADBEEF;
        endcase
      end else if (ocl_sh_rvalid_q && sh_ocl_rready_q) begin
        ocl_sh_rvalid_q <= 1'b0;
      end
    end
  end

  // Debug Bridge (required by AWS F2 Shell)
`ifndef SIMULATION
  cl_debug_bridge CL_DEBUG_BRIDGE (
    .clk                (clk_main_a0),
    .S_BSCAN_drck       (drck),
    .S_BSCAN_shift      (shift),
    .S_BSCAN_tdi        (tdi),
    .S_BSCAN_update     (update),
    .S_BSCAN_sel        (sel),
    .S_BSCAN_tdo        (tdo),
    .S_BSCAN_tms        (tms),
    .S_BSCAN_tck        (tck),
    .S_BSCAN_runtest    (runtest),
    .S_BSCAN_reset      (reset),
    .S_BSCAN_capture    (capture),
    .S_BSCAN_bscanid_en (bscanid_en)
  );
`endif

endmodule
