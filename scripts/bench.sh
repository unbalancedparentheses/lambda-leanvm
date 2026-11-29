#!/usr/bin/env bash
# Thin wrapper around scripts/compare.py for one-command EF leanVM vs leanvm-cpu-turbo benchmarking.
#
# Examples:
#   ./scripts/bench.sh --quick                      # Fast ~15s verification + Markdown table
#   ./scripts/bench.sh --xmss                       # Full leanXMSS Rate 1/2 & 1/4 + RSS + 2-CCD trees
#   ./scripts/bench.sh --pipeline                   # Continuous multi-worker 8->1 pipeline (EF piped vs Turbo piped)
#   ./scripts/bench.sh --full                       # All 8 workloads + isolated RSS + 2-CCD trees
#   ./scripts/bench.sh --xmss --pgo                 # Compare PGO-optimized binaries (after ./scripts/build_pgo.sh)
#   ./scripts/bench.sh --full --md out.md --json out.json --check-patches
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 "$ROOT_DIR/scripts/compare.py" "$@"
