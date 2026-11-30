#!/usr/bin/env bash
# Reproducible Profile-Guided Optimization (PGO) build for `leanvm-cpu-turbo`.
#
# Does NOT modify Cargo.toml. Stages instrumented binaries and `.profraw` files
# in a temporary directory (`leanvm-cpu-turbo/target-pgo-gen`) and removes them
# automatically on exit.
#
# Usage:
#   ./scripts/build_pgo.sh                       # builds into leanvm-cpu-turbo/target-pgo/release/
#   OUT_TARGET_DIR=target ./scripts/build_pgo.sh # builds directly into leanvm-cpu-turbo/target/release/
#   ./scripts/build_pgo.sh --target-dir <dir>    # custom cargo --target-dir for final PGO binaries
#   CPU_FLAGS="-C target-cpu=znver3" ./scripts/build_pgo.sh --target-dir target-bench/zen3-pgo
#
# The profile runs both provers (EF's and Turbo's), so both get profile-guided code and a
# comparison between them stays fair.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CRATE_DIR="$REPO_ROOT/leanvm-cpu-turbo"

OUT_TARGET_DIR="${OUT_TARGET_DIR:-$CRATE_DIR/target-pgo}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target-dir)
            OUT_TARGET_DIR="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '2,12p' "$0" | sed 's/^# \?//'
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

# Resolve relative OUT_TARGET_DIR against CRATE_DIR.
if [[ "$OUT_TARGET_DIR" != /* ]]; then
    OUT_TARGET_DIR="$CRATE_DIR/$OUT_TARGET_DIR"
fi

# Detect rustc's LLVM major version so we pick a compatible llvm-profdata.
RUSTC_LLVM_MAJOR="$(rustc -vV | awk '/LLVM version:/ { split($3, a, "."); print a[1] }')"
RUSTC_SYSROOT="$(rustc --print sysroot)"
RUSTC_HOST="$(rustc -vV | awk '/host:/ { print $2 }')"

profdata_major() {
    "$1" --version 2>/dev/null | awk '/LLVM version/ { split($3, a, "."); print a[1]; exit }' || true
}

# Prefer an llvm-profdata from rustc's exact LLVM major. Failing that, take the
# closest newer major (newer readers accept older raw profiles), with a warning.
# Older majors are never used. LLVM_PROFDATA overrides.
find_llvm_profdata() {
    if [[ -n "${LLVM_PROFDATA:-}" && -x "$LLVM_PROFDATA" ]]; then
        echo "$LLVM_PROFDATA"
        return 0
    fi
    local cand ver best="" best_ver=0
    while IFS= read -r cand; do
        [[ -n "$cand" && -x "$cand" ]] || continue
        ver="$(profdata_major "$cand")"
        [[ "$ver" =~ ^[0-9]+$ ]] || continue
        if (( ver == RUSTC_LLVM_MAJOR )); then
            echo "$cand"
            return 0
        fi
        if (( ver > RUSTC_LLVM_MAJOR )) && { [[ -z "$best" ]] || (( ver < best_ver )); }; then
            best="$cand"
            best_ver="$ver"
        fi
    done < <(
        echo "$RUSTC_SYSROOT/lib/rustlib/$RUSTC_HOST/bin/llvm-profdata"
        command -v llvm-profdata 2>/dev/null || true
        if command -v xcrun >/dev/null 2>&1; then xcrun -f llvm-profdata 2>/dev/null || true; fi
        echo /opt/homebrew/opt/llvm/bin/llvm-profdata
        echo /usr/local/opt/llvm/bin/llvm-profdata
        if [[ -d /nix/store ]]; then find /nix/store -maxdepth 3 -name 'llvm-profdata' 2>/dev/null | sort -u; fi
    )
    if [[ -n "$best" ]]; then
        echo "WARNING: no llvm-profdata for LLVM $RUSTC_LLVM_MAJOR; using LLVM $best_ver ($best)" >&2
        echo "$best"
        return 0
    fi
    return 1
}

LLVM_PROFDATA_BIN="$(find_llvm_profdata || true)"
if [[ -z "$LLVM_PROFDATA_BIN" ]]; then
    echo "ERROR: could not find an llvm-profdata binary compatible with rustc LLVM $RUSTC_LLVM_MAJOR." >&2
    echo "Install rustup component 'llvm-tools-preview' or set LLVM_PROFDATA=/path/to/llvm-profdata." >&2
    exit 1
fi

GEN_TARGET_DIR="$CRATE_DIR/target-pgo-gen"
PROF_DIR="$GEN_TARGET_DIR/profraw"
MERGED_PROF="$GEN_TARGET_DIR/merged.profdata"

cleanup() {
    rm -rf "$GEN_TARGET_DIR"
}
trap cleanup EXIT

rm -rf "$GEN_TARGET_DIR"
mkdir -p "$PROF_DIR"

echo "[PGO] rustc LLVM major: $RUSTC_LLVM_MAJOR"
echo "[PGO] llvm-profdata:    $LLVM_PROFDATA_BIN"
echo "[PGO] output target:    $OUT_TARGET_DIR"

# Disable profraw name compression during generation so llvm-profdata binaries
# built without zlib (e.g. circt-llvm) merge cleanly alongside zlib-enabled ones.
# Keep `PANIC_ABORT` identical across both profile-generate and profile-use so CFGs match 100%!
CPU_FLAGS="${CPU_FLAGS:--C target-cpu=native}"
PANIC_ABORT="${PANIC_ABORT:-1}"
PANIC_FLAG=""
if [[ "$PANIC_ABORT" == "1" ]]; then
    PANIC_FLAG="-C panic=abort"
fi
GEN_RUSTFLAGS="$CPU_FLAGS $PANIC_FLAG -C profile-generate=$PROF_DIR -C llvm-args=-enable-name-compression=false"

echo "[PGO 1/4] Building instrumented release binaries..."
(
    cd "$CRATE_DIR"
    RUSTFLAGS="$GEN_RUSTFLAGS" cargo build --release --offline --workspace --target-dir "$GEN_TARGET_DIR"
)

echo "[PGO 2/4] Collecting profile data on representative CPU workloads..."
export LLVM_PROFILE_FILE="$PROF_DIR/leanvm_%p_%m.profraw"
KECCAK_N_LOG=18 REPEAT=1 "$GEN_TARGET_DIR/release/leanvm-cpu-turbo"
XMSS=1400 RATE=1 CONCURRENT_LEAVES=2 REPEAT=1 "$GEN_TARGET_DIR/release/leanvm_xmss_turbo"
XMSS=1400 RATE=2 REPEAT=1 RECURSION=1 "$GEN_TARGET_DIR/release/leanvm_xmss_turbo"
unset LLVM_PROFILE_FILE

echo "[PGO 3/4] Merging raw profiles..."
"$LLVM_PROFDATA_BIN" merge -o "$MERGED_PROF" "$PROF_DIR"/*.profraw
ls -lh "$MERGED_PROF"

echo "[PGO 4/4] Building PGO-optimized release binaries into $OUT_TARGET_DIR..."
USE_RUSTFLAGS="$CPU_FLAGS $PANIC_FLAG -C profile-use=$MERGED_PROF -C llvm-args=-pgo-warn-missing-function"
(
    cd "$CRATE_DIR"
    RUSTFLAGS="$USE_RUSTFLAGS" cargo build --release --offline --workspace --target-dir "$OUT_TARGET_DIR"
)

echo "[PGO] Done! Binaries ready at:"
echo "  $OUT_TARGET_DIR/release/leanvm-cpu-turbo"
echo "  $OUT_TARGET_DIR/release/leanvm_xmss_turbo"
