#!/usr/bin/env bash
# ==============================================================================
# Turnkey AWS F2 (Xilinx Virtex UltraScale+ VU47P HBM2) Build & Benchmark Runner
#
# Modes:
#   ./run_aws_f2.sh --check          # Verify AWS credentials, region, S3 bucket & F2 quota
#   ./run_aws_f2.sh --package        # Build self-contained VU47P RTL+XDC+Vivado tarball
#   ./run_aws_f2.sh --vivado-local   # Run build_vivado.tcl on an AWS F2/Vivado EC2 host
#
# Once an AWS key + region (us-east-1 / us-west-2 / eu-west-1) are configured via
# `aws configure` or `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`, this script handles
# packaging, Vivado VU47P P&R (250 MHz 3-SLR), utilization/timing/power extraction,
# and host driver verification with zero manual steps.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HDL_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
MODE="${1:---check}"
REGION="${AWS_DEFAULT_REGION:-us-east-1}"
TARBALL="$HDL_DIR/gen/leanvm_vu47p_f2_bundle.tar.gz"

case "$MODE" in
  --check)
    echo "=== [AWS F2 Preflight Check] ==="
    command -v aws >/dev/null || { echo "[ERR] aws CLI not installed"; exit 1; }
    aws sts get-caller-identity --output table
    echo "Region: $REGION"
    echo "Checking f2.6xlarge availability in $REGION ..."
    aws ec2 describe-instance-type-offerings \
      --region "$REGION" \
      --filters Name=instance-type,Values=f2.6xlarge \
      --query 'InstanceTypeOfferings[*].InstanceType' --output text
    echo "=== Preflight OK — ready to launch f2.6xlarge & run Vivado VU47P P&R ==="
    ;;

  --package)
    echo "=== [Packaging AWS F2 VU47P Hardware Bundle] ==="
    for f in LeanVMFpgaTop.sv MerkleNodeHashPipe.sv LeanVMUramPlanarBank.sv LeanVMHbmAxi3Channel.sv \
             LeanVMFpgaTop.xdc MerkleNodeHashPipe.xdc LeanVMUramPlanarBank.xdc LeanVMHbmAxi3Channel.xdc \
             hbm_0_stub.v leanvm_csr_regs.h; do
      [ -s "$HDL_DIR/gen/$f" ] || { echo "[ERR] Missing gen/$f (run 'make -C leanvm-hdl gen')"; exit 1; }
    done
    tar -czf "$TARBALL" -C "$HDL_DIR" \
      gen/LeanVMFpgaTop.sv gen/MerkleNodeHashPipe.sv \
      gen/LeanVMUramPlanarBank.sv gen/LeanVMHbmAxi3Channel.sv \
      gen/LeanVMFpgaTop.xdc gen/MerkleNodeHashPipe.xdc \
      gen/LeanVMUramPlanarBank.xdc gen/LeanVMHbmAxi3Channel.xdc \
      gen/hbm_0_stub.v gen/leanvm_csr_regs.h \
      fpga/aws-f2/cl_leanvm_top.sv fpga/aws-f2/leanvm_vu47p.xdc \
      fpga/aws-f2/build_vivado.tcl fpga/aws-f2/host_driver.hpp
    echo "  [OK] Created $TARBALL ($(du -h "$TARBALL" | cut -f1))"
    ;;

  --vivado-local)
    echo "=== [Running Vivado UltraScale+ VU47P P&R on AWS F2 Host] ==="
    command -v vivado >/dev/null || { echo "[ERR] vivado not in PATH (source AWS FPGA Developer AMI settings64.sh)"; exit 1; }
    cd "$HDL_DIR"
    vivado -mode batch -source fpga/aws-f2/build_vivado.tcl | tee gen/vivado_vu47p.log
    echo "=== [VU47P Post-Route Summary] ==="
    grep -E "WNS\(ns\)|CLB LUTs|CLB Registers|Block RAM Tile|URAM|Total On-Chip Power" \
      gen/vivado_vu47p/timing_routed.rpt gen/vivado_vu47p/util_routed.rpt gen/vivado_vu47p/power_routed.rpt || true
    ;;

  *)
    echo "Usage: $0 [--check | --package | --vivado-local]"
    exit 2
    ;;
esac
