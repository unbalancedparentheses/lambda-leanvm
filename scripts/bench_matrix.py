#!/usr/bin/env python3
"""EF `experimental_prover` vs Turbo across CPU targets, into one results file.

For each target this builds the benchmark with that target's `-C target-cpu` flags into its own directory,
skips it if this machine cannot run its instructions (a short trial run dies with SIGILL), waits for the
machine to be quiet, runs `scripts/compare.py --xmss`, and finally writes one Markdown file: a summary table
and every target's full table.

Targets other than `native` are builds for another CPU's instruction set, run on this machine: they run the
code that CPU would run, on this machine's caches and memory.

    ./scripts/bench_matrix.py                       # every target this machine can run, 10 repeats
    ./scripts/bench_matrix.py --targets native,zen3 --repeat 5
    ./scripts/bench_matrix.py --list                # the targets and their flags
    ./scripts/bench_matrix.py --repeat 1 --max-load 99 --out /tmp/try.md   # a quick end-to-end check
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TURBO_DIR = ROOT / "leanvm-cpu-turbo"

# (name, RUSTFLAGS, label). x86 targets other than `native` only make sense on an x86 host.
TARGETS = [
    ("native", "-C target-cpu=native", None),
    ("intel12", "-C target-cpu=znver3 -C target-feature=+gfni", "Intel 12th gen and later (AVX2 + VPCLMULQDQ + GFNI)"),
    ("zen3", "-C target-cpu=znver3", "AMD Zen 3 (AVX2 + VPCLMULQDQ)"),
    ("cascadelake", "-C target-cpu=cascadelake", "Intel Skylake-SP / Cascade Lake (AVX-512 without GFNI or VPCLMULQDQ)"),
    ("haswell", "-C target-cpu=haswell", "Intel Haswell / Skylake (AVX2 + PCLMULQDQ)"),
    ("zen2", "-C target-cpu=znver2", "AMD Zen 2 (AVX2 + PCLMULQDQ)"),
]

# Summary columns: (heading, workload text to match, value).
LEAF_12 = "leaf (Rate `1/2`, warm paired)"
LEAF_14 = "leaf (Rate `1/4`, warm paired)"
REC_12 = "Rec (Rate `1/2`, warm)"
REC_14 = "Rec (Rate `1/4`, warm)"
ISO_12 = "leaf (Rate `1/2`, isolated)"
ISO_14 = "leaf (Rate `1/4`, isolated)"


def log(msg: str) -> None:
    print(f"[bench_matrix {dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def host_cpu() -> str:
    try:
        if platform.system() == "Darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def load_1m() -> float:
    try:
        return os.getloadavg()[0]
    except OSError:
        return 0.0


def code_path(rustflags: str) -> str:
    """The code path `leanvm-cpu-turbo/build.rs` selects for these flags."""
    out = subprocess.check_output(["rustc", "--print", "cfg", *rustflags.split()], text=True)
    f = {line.split('"')[1] for line in out.splitlines() if line.startswith("target_feature=")}
    has = lambda *xs: all(x in f for x in xs)  # noqa: E731
    if has("avx512f", "avx512bw", "gfni", "vpclmulqdq"):
        return "AVX-512"
    if has("aes", "sha3"):
        return "NEON"
    if has("avx512f") and has("avx2", "pclmulqdq") and not has("gfni"):
        return "AVX2 (AVX-512 without GFNI)"
    if has("avx2", "pclmulqdq", "gfni"):
        return "AVX2 + GFNI"
    if has("avx2", "pclmulqdq"):
        return "AVX2"
    return "portable (EF's code)"


def build(name: str, rustflags: str, target_dir: Path) -> None:
    env = {**os.environ, "RUSTFLAGS": rustflags, "CARGO_TARGET_DIR": str(target_dir)}
    cmd = ["cargo", "build", "--release", "-p", "lean_vm_turbo", "--bin", "leanvm_xmss_turbo",
           "-p", "leanvm-cpu-turbo", "--bin", "leanvm-cpu-turbo"]
    log(f"{name}: building ({rustflags})")
    r = subprocess.run(cmd, cwd=TURBO_DIR, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"{name}: build failed\n{r.stderr[-4000:]}")


def can_run(name: str, bin_dir: Path) -> bool:
    """A 64-signature leaf: SIGILL means this machine lacks the target's instructions."""
    env = {**os.environ, "XMSS": "64", "RATE": "1", "REPEAT": "1", "RECURSION": "0"}
    r = subprocess.run([str(bin_dir / "leanvm_xmss_turbo")], env=env, capture_output=True, text=True)
    if r.returncode == -signal.SIGILL:
        log(f"{name}: skipped, this machine cannot run its instructions (SIGILL)")
        return False
    if r.returncode != 0 or "0 byte differences" not in r.stdout:
        sys.exit(f"{name}: the trial run failed (exit {r.returncode})\n{r.stdout[-3000:]}{r.stderr[-3000:]}")
    return True


def wait_quiet(max_load: float, timeout_s: int) -> float:
    start = time.time()
    while load_1m() >= max_load and time.time() - start < timeout_s:
        time.sleep(20)
    load = load_1m()
    if load >= max_load:
        log(f"load still {load:.1f} after {timeout_s}s; running anyway")
    return load


def table_rows(md_path: Path) -> list[str]:
    """The workload table of a compare.py report, without the cold and 2-CCD rows (one-shot measurements)."""
    lines = md_path.read_text().splitlines()
    head = [line for line in lines if line.startswith("| Workload") or line.startswith("| :---")][:2]
    body = [line for line in lines if line.startswith("| `leanXMSS`") and "cold" not in line and "2-CCD" not in line]
    return head + body


def summary_row(label: str, results: list[dict]) -> str:
    def find(key: str) -> dict | None:
        return next((r for r in results if key in r["workload"]), None)

    def speed(key: str) -> str:
        r = find(key)
        return f"{r['speedup']:.2f}×" if r else "—"

    def rss(key: str) -> str:
        r = find(key)
        if not r or not r.get("ef_rss_gib") or not r.get("turbo_rss_gib"):
            return "—"
        pct = round((r["turbo_rss_gib"] / r["ef_rss_gib"] - 1) * 100)
        return "0%" if pct == 0 else f"{'+' if pct > 0 else '−'}{abs(pct)}%"

    return (f"| {label} | **{speed(LEAF_12)}** | **{speed(LEAF_14)}** | {speed(REC_12)}, {speed(REC_14)} "
            f"| {rss(ISO_12)}, {rss(ISO_14)} |")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", default=None, help="Comma-separated target names (default: all this host can run)")
    ap.add_argument("--repeat", type=int, default=10, help="Warm runs per workload (default: 10)")
    ap.add_argument("--max-load", type=float, default=3.0, help="Wait for the 1-minute load to drop below this (default: 3)")
    ap.add_argument("--wait-timeout", type=int, default=2700, help="Longest wait for a quiet machine, seconds (default: 2700)")
    ap.add_argument("--out", type=Path, default=ROOT / "notes" / "benchmarks.md", help="Markdown output (default: notes/benchmarks.md)")
    ap.add_argument("--work-dir", type=Path, default=TURBO_DIR / "target-bench", help="Build and per-target result directory")
    ap.add_argument("--skip-build", action="store_true", help="Reuse the binaries already in --work-dir")
    ap.add_argument("--list", action="store_true", help="Print the targets and exit")
    args = ap.parse_args()

    x86 = platform.machine().lower() in ("x86_64", "amd64")
    targets = [t for t in TARGETS if x86 or t[0] == "native"]
    if args.list:
        for name, flags, label in targets:
            print(f"{name:11} {flags:50} {label or 'this machine'} [{code_path(flags)}]")
        return 0
    if args.targets:
        wanted = args.targets.split(",")
        unknown = set(wanted) - {t[0] for t in targets}
        if unknown:
            sys.exit(f"unknown targets for this host: {', '.join(sorted(unknown))} (see --list)")
        targets = [t for t in targets if t[0] in wanted]

    cpu = host_cpu()
    done: list[tuple[str, str, dict, Path]] = []
    for name, flags, label in targets:
        target_dir = args.work_dir / name
        bin_dir = target_dir / "release"
        if not args.skip_build:
            build(name, flags, target_dir)
        if not can_run(name, bin_dir):
            continue
        load = wait_quiet(args.max_load, args.wait_timeout)
        log(f"{name}: benchmarking, {args.repeat} repeats, load {load:.1f}")
        md, js = target_dir / "result.md", target_dir / "result.json"
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "compare.py"), "--xmss", "--repeat", str(args.repeat),
                            "--skip-build", "--bin-dir", str(bin_dir), "--md", str(md), "--json", str(js)], cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"{name}: compare.py failed (exit {r.returncode})")
        data = json.loads(js.read_text())
        if not all(row.get("zero_diffs") for row in data["results"]):
            sys.exit(f"{name}: a proof differed from EF's")
        path = code_path(flags)
        label = label or f"{cpu} (native, {path})"
        done.append((label, f"`{flags}` → {path}; load {data['meta']['host']['load_1m']} at the start", data, md))
        log(f"{name}: done, load now {load_1m():.1f}")

    if not done:
        sys.exit("no target could run on this machine")
    sha = done[0][2]["meta"]["host"].get("leanvm_sha", "?")
    out = [
        "# Benchmarks",
        "",
        f"EF `experimental_prover` against Turbo, end to end: EF's `aggregation::aggregate` on 1,400 leanXMSS signatures, "
        f"every proof checked by EF's verifier and compared byte for byte with EF's. Measured {dt.date.today()} on "
        f"{cpu}, upstream `repos/leanVM` at `{sha}`, {args.repeat} warm run{'s' if args.repeat != 1 else ''} per workload, with "
        "`./scripts/bench_matrix.py`.",
        "",
        "Rows other than the native one are builds for another CPU's instruction set, run on this machine: the code that "
        "CPU runs, on this machine's caches and memory.",
        "",
        "| Machine / build | Rate 1/2 | Rate 1/4 | 8→1 recursion (1/2, 1/4) | Peak RAM (1/2, 1/4) |",
        "| :--- | :---: | :---: | :---: | :---: |",
        *(summary_row(label, data["results"]) for label, _, data, _ in done),
        "",
        "How to read the full tables:",
        "",
        "- **Paired rows** alternate EF and Turbo in one process. The time is the median; the range is the min–max of "
        "the per-run EF/Turbo ratio.",
        "- **Isolated rows** run each prover alone in its own process, which is what the peak RSS is taken from. Their "
        "range is min(EF)/max(Turbo) to max(EF)/min(Turbo).",
        "- **11,200 tree rows** are an estimate: 8 × the warm leaf + the warm 8→1 recursion.",
        "- Ratios come from alternating runs, so load on the machine affects both provers alike.",
    ]
    for label, how, _, md in done:
        out += ["", f"## {label}", "", how, ""]
        out += table_rows(md)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out) + "\n")
    log(f"wrote {args.out}")
    return 0



if __name__ == "__main__":
    sys.exit(main())
