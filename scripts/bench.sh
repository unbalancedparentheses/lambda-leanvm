#!/usr/bin/env bash
# One-command verification and benchmark runner for leanvm-cpu-turbo (0 verifier changes, 0 byte diffs).
# Usage:
#   ./scripts/bench.sh [--quick | --full | --ccd]
#
# Modes:
#   --quick (default): Verify repos/leanVM untouched, run workspace unit tests,
#                      verify 0 byte diffs on N_LOG=14 & N_LOG=18 + XMSS Rate 1/2 leaf.
#   --full           : Full 8-workload paired + isolated suite + 2-CCD 11,200-sig trees (REPEAT=3).
#   --ccd            : Run 2-CCD concurrent 11,200-sig Rate 1/2 & Rate 1/4 trees (0 byte diffs).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TURBO_DIR="$ROOT_DIR/leanvm-cpu-turbo"
LEANVM_DIR="$ROOT_DIR/repos/leanVM"

MODE="quick"
REPEAT="${REPEAT:-3}"
for arg in "$@"; do
  case "$arg" in
    --quick) MODE="quick" ;;
    --full)  MODE="full" ;;
    --ccd)   MODE="ccd" ;;
    -h|--help)
      sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg (use --quick, --full, or --ccd)" >&2
      exit 2
      ;;
  esac
done

echo "================================================================"
echo " lambda-leanvm — Track 1 CPU Turbo Verification & Benchmark"
echo " Mode: $MODE | REPEAT: $REPEAT"
echo "================================================================"

echo ""
echo "[1/4] Checking upstream repos/leanVM is 100% untouched..."
if [ ! -d "$LEANVM_DIR/.git" ]; then
  echo "ERROR: $LEANVM_DIR not found." >&2
  exit 1
fi
LEANVM_DIRTY="$(git -C "$LEANVM_DIR" status --short)"
if [ -n "$LEANVM_DIRTY" ]; then
  echo "ERROR: repos/leanVM has uncommitted modifications:" >&2
  echo "$LEANVM_DIRTY" >&2
  exit 1
fi
echo "  [OK] repos/leanVM is 100% clean (0 verifier changes)."

echo ""
echo "[2/4] Host CPU & Load Check..."
if command -v lscpu >/dev/null 2>&1; then
  lscpu | grep -E "Model name:|CPU\(s\):|Thread\(s\) per core:|L3 cache:" || true
fi
uptime
LOAD1="$(awk '{print $1}' /proc/loadavg 2>/dev/null || echo 0)"
if awk "BEGIN {exit !($LOAD1 > 2.0)}"; then
  echo "  [WARN] 1-min load average is $LOAD1 (> 2.0) — wall-clock timings may reflect host contention!"
else
  echo "  [OK] Host is idle (1-min load average: $LOAD1)."
fi

echo ""
echo "[3/4] Running workspace tests & release build..."
cd "$TURBO_DIR"
cargo test --release --offline --workspace
cargo build --release --offline --workspace

echo ""
echo "[4/4] Running byte-identical verification & benchmarks ($MODE)..."
case "$MODE" in
  quick)
    echo "--- Standalone Keccak N_LOG=14 & N_LOG=18 (paired, 0 byte diffs cold & warm) ---"
    KECCAK_N_LOG=14 REPEAT=2 ./target/release/leanvm-cpu-turbo
    KECCAK_N_LOG=18 REPEAT=2 ./target/release/leanvm-cpu-turbo
    echo "--- leanXMSS 1,400-sig Rate 1/2 leaf (paired, 0 byte diffs cold & warm) ---"
    XMSS=1400 RATE=1 REPEAT=1 RECURSION=0 ./target/release/leanvm_xmss_turbo
    ;;
  ccd)
    echo "--- 2-CCD Concurrent 11,200-sig Rate 1/2 tree (paired 0-byte-diff + turbo isolated) ---"
    XMSS=1400 RATE=1 CONCURRENT_LEAVES=2 REPEAT=1 ./target/release/leanvm_xmss_turbo
    XMSS=1400 RATE=1 ONLY=turbo CONCURRENT_LEAVES=2 REPEAT="$REPEAT" ./target/release/leanvm_xmss_turbo
    echo "--- 2-CCD Concurrent 11,200-sig Rate 1/4 tree (paired 0-byte-diff + turbo isolated) ---"
    XMSS=1400 RATE=2 CONCURRENT_LEAVES=2 REPEAT=1 ./target/release/leanvm_xmss_turbo
    XMSS=1400 RATE=2 ONLY=turbo CONCURRENT_LEAVES=2 REPEAT="$REPEAT" ./target/release/leanvm_xmss_turbo
    ;;
  full)
    echo "--- Standalone Keccak N_LOG=14,16,18,20 (paired, 0 byte diffs cold & warm) ---"
    for n in 14 16 18 20; do
      KECCAK_N_LOG="$n" REPEAT="$REPEAT" ./target/release/leanvm-cpu-turbo
    done
    echo "--- Standalone Keccak N_LOG=18 & N_LOG=20 (isolated RSS & wall clock) ---"
    for n in 18 20; do
      KECCAK_N_LOG="$n" ONLY=ef    REPEAT="$REPEAT" ./target/release/leanvm-cpu-turbo
      KECCAK_N_LOG="$n" ONLY=turbo REPEAT="$REPEAT" ./target/release/leanvm-cpu-turbo
    done
    echo "--- leanXMSS 1,400-sig Rate 1/2 & 1/4 (paired + 8->1 rec + isolated) ---"
    for r in 1 2; do
      XMSS=1400 RATE="$r" REPEAT="$REPEAT" RECURSION=1 ./target/release/leanvm_xmss_turbo
      XMSS=1400 RATE="$r" ONLY=ef    REPEAT="$REPEAT" ./target/release/leanvm_xmss_turbo
      XMSS=1400 RATE="$r" ONLY=turbo REPEAT="$REPEAT" ./target/release/leanvm_xmss_turbo
    done
    echo "--- 2-CCD Concurrent 11,200-sig Rate 1/2 & 1/4 trees ---"
    for r in 1 2; do
      XMSS=1400 RATE="$r" CONCURRENT_LEAVES=2 REPEAT=1 ./target/release/leanvm_xmss_turbo
      XMSS=1400 RATE="$r" ONLY=turbo CONCURRENT_LEAVES=2 REPEAT="$REPEAT" ./target/release/leanvm_xmss_turbo
    done
    ;;
esac

echo ""
echo "================================================================"
echo " [PASS] All checks completed with 0 verifier changes & 0 byte diffs."
echo "================================================================"
