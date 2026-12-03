#!/usr/bin/env bash
# Fresh-clone bootstrap script for lambda-leanvm.
#
# Clones the read-only upstream reference repos into ./repos/ (gitignored):
#   - repos/leanVM      (pinned to EF leanEthereum/leanVM @ daa9592)
#   - repos/lambda-hdl  (optional, with --hdl, for the hardware-wip/ Lean 4 FPGA RTL)
#
# Usage:
#   ./scripts/setup.sh          # Clone repos/leanVM (sufficient for CPU prover & benchmarks)
#   ./scripts/setup.sh --hdl    # Also clone repos/lambda-hdl (for Lean 4 FPGA/ASIC RTL)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPOS_DIR="$ROOT_DIR/repos"
LEANVM_URL="https://github.com/leanEthereum/leanVM.git"
LEANVM_SHA="daa959283d51d0c63bb85b475db02f271df5ba84"  # full SHA: GitHub only fetches by full hash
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

# Clone `url` into `dir` at `sha`, or move an existing checkout to `sha`: a pin bump must not leave an old
# clone building against the previous upstream revision. A checkout with local changes is left alone, loudly.
checkout_pinned() {
  local name="$1" url="$2" dir="$3" sha="$4"
  if [ ! -d "$dir/.git" ]; then
    echo "==> Cloning $name into $dir ..."
    git clone --depth 1 "$url" "$dir"
  fi
  if [ "$(git -C "$dir" rev-parse HEAD)" = "$sha" ]; then
    echo "==> $dir at the pinned ${sha:0:7}."
    return
  fi
  if [ -n "$(git -C "$dir" status --porcelain --untracked-files=no)" ]; then
    echo "error: $dir has local changes and is not at the pinned ${sha:0:7}; commit or discard them first." >&2
    exit 1
  fi
  if ! git -C "$dir" rev-parse --verify --quiet "${sha}^{commit}" >/dev/null; then
    git -C "$dir" fetch --depth 1 origin "$sha"
  fi
  # Fail rather than silently build against another upstream revision.
  git -C "$dir" checkout --quiet --detach "$sha"
  echo "==> $dir moved to the pinned ${sha:0:7}."
}

checkout_pinned leanEthereum/leanVM "$LEANVM_URL" "$REPOS_DIR/leanVM" "$LEANVM_SHA"

if [ "$WITH_HDL" -eq 1 ]; then
  checkout_pinned lambda-hdl "$LAMBDA_HDL_URL" "$REPOS_DIR/lambda-hdl" "$LAMBDA_HDL_SHA"
fi

echo "==> Setup complete! Next steps:"
echo "    ./scripts/bench.sh --quick --check-patches"
echo "    ./scripts/bench.sh --xmss"
