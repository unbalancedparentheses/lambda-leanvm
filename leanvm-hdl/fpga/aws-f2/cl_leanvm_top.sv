// =============================================================================
// AWS F2 (Xilinx Virtex UltraScale+ VU47P HBM2) Custom Logic Top Shell
// Wraps `lambda-hdl`-generated formally verified `LeanVMFpgaTop` clusters,
// `MerkleNodeHashPipe` (24-stage unrolled 1-parent/cycle Keccak-f[1600]),
// `MerkleTreeReducer`, and `FiatShamirSponge` onto AWS F2 OCL AXI4-Lite + HBM2!
// =============================================================================

module cl_leanvm_top #(
    parameter int NUM_CLUSTERS     = 4,   // 4 clusters = 4..16 parallel HBM2 PCs (scale to 8/16 on VU47P)
    parameter int NUM_KECCAK_PIPES = 8    // 8 x 24-stage KeccakPipe24 @ 250 MHz = 2.0B perms/sec
) (
    input  logic                            clk_main_a0,
    input  logic                            rst_main_n,

    // AWS F2 OCL 32-bit AXI4-Lite Slave (PCIe BAR0 -> Cluster CSR decode [15:12] = cluster idx)
    input  logic                            s_ocl_awvalid,
    output logic                            s_ocl_awready,
    input  logic [15:0]                     s_ocl_awaddr,
    input  logic                            s_ocl_wvalid,
    output logic                            s_ocl_wready,
    input  logic [31:0]                     s_ocl_wdata,
    input  logic [3:0]                      s_ocl_wstrb,
    output logic                            s_ocl_bvalid,
    input  logic                            s_ocl_bready,
    output logic [1:0]                      s_ocl_bresp,
    input  logic                            s_ocl_arvalid,
    output logic                            s_ocl_arready,
    input  logic [15:0]                     s_ocl_araddr,
    output logic                            s_ocl_rvalid,
    input  logic                            s_ocl_rready,
    output logic [31:0]                     s_ocl_rdata,
    output logic [1:0]                      s_ocl_rresp,

    // HBM2 Read Master Channels (128-bit 4-beat INCR bursts -> 64B cachelines per cluster)
    output logic [NUM_CLUSTERS-1:0]         m_hbm_arvalid,
    input  logic [NUM_CLUSTERS-1:0]         m_hbm_arready,
    output logic [NUM_CLUSTERS-1:0][31:0]   m_hbm_araddr,
    output logic [NUM_CLUSTERS-1:0][7:0]    m_hbm_arid,
    output logic [NUM_CLUSTERS-1:0][7:0]    m_hbm_arlen,
    output logic [NUM_CLUSTERS-1:0][2:0]    m_hbm_arsize,
    output logic [NUM_CLUSTERS-1:0][1:0]    m_hbm_arburst,
    input  logic [NUM_CLUSTERS-1:0]         m_hbm_rvalid,
    output logic [NUM_CLUSTERS-1:0]         m_hbm_rready,
    input  logic [NUM_CLUSTERS-1:0][7:0]    m_hbm_rid,
    input  logic [NUM_CLUSTERS-1:0][127:0]  m_hbm_rdata,
    input  logic [NUM_CLUSTERS-1:0][1:0]    m_hbm_rresp,
    input  logic [NUM_CLUSTERS-1:0]         m_hbm_rlast,

    // Streaming 1-parent/cycle MerkleNodeHashPipe bank (256b left + 256b right -> 256b parent)
    input  logic [NUM_KECCAK_PIPES-1:0]         mk_valid_in,
    input  logic [NUM_KECCAK_PIPES-1:0][255:0]  mk_left_in,
    input  logic [NUM_KECCAK_PIPES-1:0][255:0]  mk_right_in,
    output logic [NUM_KECCAK_PIPES-1:0]         mk_valid_out,
    output logic [NUM_KECCAK_PIPES-1:0][255:0]  mk_parent_out
);

    wire rst = ~rst_main_n;

    // Simple 4-KiB per-cluster AXI4-Lite address decode (`addr[13:12]` selects cluster 0..3)
    wire [1:0] aw_sel = s_ocl_awaddr[13:12];
    wire [1:0] ar_sel = s_ocl_araddr[13:12];

    logic [NUM_CLUSTERS-1:0]       c_awready, c_wready, c_bvalid, c_arready, c_rvalid;
    logic [NUM_CLUSTERS-1:0][1:0]  c_bresp, c_rresp;
    logic [NUM_CLUSTERS-1:0][31:0] c_rdata;

    logic [1:0] wr_sel_r, rd_sel_r;
    always_ff @(posedge clk_main_a0) begin
        if (rst) begin
            wr_sel_r <= 2'd0;
            rd_sel_r <= 2'd0;
        end else begin
            if (s_ocl_awvalid && s_ocl_awready) wr_sel_r <= aw_sel;
            if (s_ocl_arvalid && s_ocl_arready) rd_sel_r <= ar_sel;
        end
    end

    assign s_ocl_awready = c_awready[aw_sel];
    assign s_ocl_wready  = c_wready[aw_sel];
    assign s_ocl_bvalid  = c_bvalid[wr_sel_r];
    assign s_ocl_bresp   = c_bresp[wr_sel_r];
    assign s_ocl_arready = c_arready[ar_sel];
    assign s_ocl_rvalid  = c_rvalid[rd_sel_r];
    assign s_ocl_rdata   = c_rdata[rd_sel_r];
    assign s_ocl_rresp   = c_rresp[rd_sel_r];

    genvar g;
    generate
        for (g = 0; g < NUM_CLUSTERS; g++) begin : gen_cluster
            LeanVMFpgaTop u_cluster (
                .clock          (clk_main_a0),
                .reset          (rst),
                .s_axil_awvalid (s_ocl_awvalid && (aw_sel == g[1:0])),
                .s_axil_awaddr  (s_ocl_awaddr[11:0]),
                .s_axil_wvalid  (s_ocl_wvalid  && (aw_sel == g[1:0])),
                .s_axil_wdata   (s_ocl_wdata),
                .s_axil_wstrb   (s_ocl_wstrb),
                .s_axil_bready  (s_ocl_bready  && (wr_sel_r == g[1:0])),
                .s_axil_arvalid (s_ocl_arvalid && (ar_sel == g[1:0])),
                .s_axil_araddr  (s_ocl_araddr[11:0]),
                .s_axil_rready  (s_ocl_rready  && (rd_sel_r == g[1:0])),
                .s_axil_awready (c_awready[g]),
                .s_axil_wready  (c_wready[g]),
                .s_axil_bvalid  (c_bvalid[g]),
                .s_axil_bresp   (c_bresp[g]),
                .s_axil_arready (c_arready[g]),
                .s_axil_rvalid  (c_rvalid[g]),
                .s_axil_rdata   (c_rdata[g]),
                .s_axil_rresp   (c_rresp[g]),
                .m_axi_arready  (m_hbm_arready[g]),
                .m_axi_rvalid   (m_hbm_rvalid[g]),
                .m_axi_rid      (m_hbm_rid[g]),
                .m_axi_rdata    (m_hbm_rdata[g]),
                .m_axi_rresp    (m_hbm_rresp[g]),
                .m_axi_rlast    (m_hbm_rlast[g]),
                .m_axi_arvalid  (m_hbm_arvalid[g]),
                .m_axi_araddr   (m_hbm_araddr[g]),
                .m_axi_arid     (m_hbm_arid[g]),
                .m_axi_arlen    (m_hbm_arlen[g]),
                .m_axi_arsize   (m_hbm_arsize[g]),
                .m_axi_arburst  (m_hbm_arburst[g]),
                .m_axi_rready   (m_hbm_rready[g]),
                .out_rd_addr    (8'd0),
                .out_rd_lo      (),
                .out_rd_hi      (),
                .ntt_valid      (),
                .ntt_idx_u      (),
                .ntt_idx_v      (),
                .ntt_tw_idx     (),
                .whir_valid     (),
                .whir_level     (),
                .whir_sib_idx   (),
                .whir_is_right  ()
            );
        end

        for (g = 0; g < NUM_KECCAK_PIPES; g++) begin : gen_keccak24
            MerkleNodeHashPipe u_mk_pipe (
                .clock     (clk_main_a0),
                .reset     (rst),
                .valid_in  (mk_valid_in[g]),
                .left0     (mk_left_in[g][63:0]),
                .left1     (mk_left_in[g][127:64]),
                .left2     (mk_left_in[g][191:128]),
                .left3     (mk_left_in[g][255:192]),
                .right0    (mk_right_in[g][63:0]),
                .right1    (mk_right_in[g][127:64]),
                .right2    (mk_right_in[g][191:128]),
                .right3    (mk_right_in[g][255:192]),
                .valid_out (mk_valid_out[g]),
                .parent0   (mk_parent_out[g][63:0]),
                .parent1   (mk_parent_out[g][127:64]),
                .parent2   (mk_parent_out[g][191:128]),
                .parent3   (mk_parent_out[g][255:192])
            );
        end
    endgenerate

endmodule
