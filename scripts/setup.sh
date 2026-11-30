#!/usr/bin/env bash
# Fresh-clone bootstrap script for lambda-leanvm.
#
# Clones the read-only upstream reference repos into ./repos/ (gitignored):
#   - repos/leanVM      (pinned to EF leanEthereum/leanVM @ 0884f60)
#   - repos/lambda-hdl  (optional, with --hdl, for the hardware-wip/ Lean 4 FPGA RTL)
#
# Usage:
#   ./scripts/setup.sh          # Clone repos/leanVM (sufficient for CPU prover & benchmarks)
#   ./scripts/setup.sh --hdl    # Also clone repos/lambda-hdl (for Lean 4 FPGA/ASIC RTL)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPOS_DIR="$ROOT_DIR/repos"
LEANVM_URL="https://github.com/leanEthereum/leanVM.git"
LEANVM_SHA="0884f6060a46944e86cfb39f75171e2c98213b65"  # full SHA: GitHub only fetches by full hash
LAMBDA_HDL_URL="https://github.com/unbalancedparentheses/lambda-hdl.git"
LAMBDA_HDL_SHA="ae8051b6c4b57b4d702e0ca98d6d988d161f15cb"

WITH_HDL=0
for arg in "$@"; do
  case "$arg" in
    --hdl) WITH_HDL=1 ;;
    -h|--help)
      sed -n '2,11p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

mkdir -p "$REPOS_DIR"

if [ ! -d "$REPOS_DIR/leanVM/.git" ]; then
  echo "==> Cloning leanEthereum/leanVM into $REPOS_DIR/leanVM ..."
  git clone --depth 1 "$LEANVM_URL" "$REPOS_DIR/leanVM"
  # Fetch pinned commit if HEAD moved ahead
  if ! git -C "$REPOS_DIR/leanVM" rev-parse --verify "${LEANVM_SHA}^{commit}" >/dev/null 2>&1; then
    git -C "$REPOS_DIR/leanVM" fetch --depth 1 origin "$LEANVM_SHA"
  fi
  # Fail rather than silently build against another upstream revision.
  git -C "$REPOS_DIR/leanVM" checkout --detach "$LEANVM_SHA"
else
  echo "==> repos/leanVM already present ($(git -C "$REPOS_DIR/leanVM" rev-parse --short HEAD))."
fi

if [ "$WITH_HDL" -eq 1 ]; then
  if [ ! -d "$REPOS_DIR/lambda-hdl/.git" ]; then
    echo "==> Cloning lambda-hdl into $REPOS_DIR/lambda-hdl ..."
    git clone --depth 1 "$LAMBDA_HDL_URL" "$REPOS_DIR/lambda-hdl"
    if ! git -C "$REPOS_DIR/lambda-hdl" rev-parse --verify "${LAMBDA_HDL_SHA}^{commit}" >/dev/null 2>&1; then
      git -C "$REPOS_DIR/lambda-hdl" fetch --depth 1 origin "$LAMBDA_HDL_SHA"
    fi
    # Fail rather than silently build against another upstream revision.
    git -C "$REPOS_DIR/lambda-hdl" checkout --detach "$LAMBDA_HDL_SHA"
  else
    echo "==> repos/lambda-hdl already present ($(git -C "$REPOS_DIR/lambda-hdl" rev-parse --short HEAD))."
  fi
fi

echo "==> Setup complete! Next steps:"
echo "    ./scripts/bench.sh --quick --check-patches"
echo "    ./scripts/bench.sh --xmss"
