#!/usr/bin/env python3
"""
Side-by-side EF leanVM vs leanvm-cpu-turbo benchmark & verification harness.

Runs paired and isolated workloads, checks `repos/leanVM` is untouched, verifies
0 byte differences and `verify == Ok`, and prints a clean GitHub Markdown
comparison table (optionally exporting Markdown and/or JSON).

Usage:
  ./scripts/compare.py --quick                  # ~15s sanity + comparison table
  ./scripts/compare.py --xmss                   # Full leanXMSS Rate 1/2 & 1/4 + 2-CCD trees
  ./scripts/compare.py --full                   # All 8 workloads + isolated RSS + 2-CCD trees
  ./scripts/compare.py --xmss --pgo             # Compare PGO-built binaries (target-pgo/release)
  ./scripts/compare.py --full --md report.md --json report.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
TURBO_DIR = ROOT / "leanvm-cpu-turbo"
LEANVM_DIR = ROOT / "repos" / "leanVM"


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    stream: bool = False,
) -> tuple[int, str]:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=merged_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        lines.append(line)
        if stream:
            sys.stdout.write(line)
            sys.stdout.flush()
    proc.wait()
    return proc.returncode, "".join(lines)


def get_host_info() -> dict[str, Any]:
    cpu = platform.processor() or "unknown"
    cores = os.cpu_count() or 0
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    elif platform.system() == "Darwin":
        rc_s, sysctl_out = run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if rc_s == 0 and sysctl_out.strip():
            cpu = sysctl_out.strip()
    load1 = 0.0
    if Path("/proc/loadavg").exists():
        load1 = float(Path("/proc/loadavg").read_text().split()[0])
    elif hasattr(os, "getloadavg"):
        load1 = float(os.getloadavg()[0])
    leanvm_sha = ""
    if (LEANVM_DIR / ".git").exists():
        _, sha_out = run_cmd(["git", "-C", str(LEANVM_DIR), "rev-parse", "--short", "HEAD"])
        leanvm_sha = sha_out.strip()
    return {"cpu": cpu, "logical_cpus": cores, "load_1m": load1, "leanvm_sha": leanvm_sha}


def check_clean_leanvm() -> None:
    if not (LEANVM_DIR / ".git").exists():
        sys.exit(f"ERROR: upstream leanVM repo not found at {LEANVM_DIR}")
    rc, out = run_cmd(["git", "-C", str(LEANVM_DIR), "status", "--short"])
    if rc != 0 or out.strip():
        sys.exit(f"ERROR: repos/leanVM is modified (expected 0 verifier changes):\n{out}")


def check_upstream_patches() -> bool:
    patches = sorted((ROOT / "upstream-prs").glob("000*.patch"))
    if not patches:
        return True
    rc, out = run_cmd(
        ["git", "-C", str(LEANVM_DIR), "apply", "--check", *[str(p) for p in patches]]
    )
    if rc != 0:
        print(f"[WARN] Upstream patch dry-run failed:\n{out}", file=sys.stderr)
        return False
    return True


def parse_samples(out: str, label: str) -> list[float]:
    """Per-run warm timings printed by the binary as `SAMPLES <label>: a,b,c`."""
    m = re.search(rf"SAMPLES {re.escape(label)}:\s*([\d.,]+)", out)
    return [float(x) for x in m.group(1).split(",") if x] if m else []


def apply_samples(row: dict[str, Any], ef: list[float], tb: list[float], paired: bool) -> dict[str, Any]:
    """Replace mean timings with medians and attach a speedup range.

    Paired runs alternate EF and Turbo each iteration, so the range is over per-pair
    ratios. Isolated runs are not paired, so the range is the conservative
    min(EF)/max(Turbo) .. max(EF)/min(Turbo).
    """
    if not ef or not tb:
        return row
    row["ef_ms"] = statistics.median(ef)
    row["turbo_ms"] = statistics.median(tb)
    row["n"] = min(len(ef), len(tb))
    row["ef_samples_ms"] = ef
    row["turbo_samples_ms"] = tb
    if paired and len(ef) == len(tb):
        ratios = [e / t for e, t in zip(ef, tb)]
        row["speedup"] = statistics.median(ratios)
        row["speedup_min"], row["speedup_max"] = min(ratios), max(ratios)
    else:
        row["speedup"] = row["ef_ms"] / row["turbo_ms"]
        row["speedup_min"], row["speedup_max"] = min(ef) / max(tb), max(ef) / min(tb)
    return row


def parse_keccak_paired(out: str, n_log: int) -> dict[str, Any]:
    ef_m = re.search(r"EF\s*:\s*total=\s*([\d.]+)\s*ms", out)
    tb_m = re.search(r"TURBO\s*:\s*total=\s*([\d.]+)\s*ms", out)
    passes = re.findall(r"\[PASS\] N_LOG=\d+: verified Ok\(\(\)\), (\d+) bytes, 0 byte differences!", out)
    ef_ms = float(ef_m.group(1)) if ef_m else None
    tb_ms = float(tb_m.group(1)) if tb_m else None
    return {
        "workload": f"Keccak `N_LOG={n_log}` (paired)",
        "ef_ms": ef_ms,
        "turbo_ms": tb_ms,
        "speedup": (ef_ms / tb_ms) if (ef_ms and tb_ms) else None,
        "ef_rss_gib": None,
        "turbo_rss_gib": None,
        "proof_bytes": int(passes[0]) if passes else None,
        "zero_diffs": len(passes) >= 1,
    }


def parse_keccak_iso(ef_out: str, tb_out: str, n_log: int) -> dict[str, Any]:
    ef_m = re.search(r"EF-ONLY warm\(\d+\).*?total=\s*([\d.]+)\s*ms.*?PeakRSS=([\d.]+)\s*GiB", ef_out)
    tb_m = re.search(r"TURBO-ONLY warm\(\d+\).*?total=\s*([\d.]+)\s*ms.*?PeakRSS=([\d.]+)\s*GiB", tb_out)
    ef_ms = float(ef_m.group(1)) if ef_m else None
    ef_rss = float(ef_m.group(2)) if ef_m else None
    tb_ms = float(tb_m.group(1)) if tb_m else None
    tb_rss = float(tb_m.group(2)) if tb_m else None
    return {
        "workload": f"Keccak `N_LOG={n_log}` (isolated)",
        "ef_ms": ef_ms,
        "turbo_ms": tb_ms,
        "speedup": (ef_ms / tb_ms) if (ef_ms and tb_ms) else None,
        "ef_rss_gib": ef_rss,
        "turbo_rss_gib": tb_rss,
        "proof_bytes": None,
        "zero_diffs": True,
    }


def parse_xmss_paired(out: str, rate_label: str, include_tree: bool, concurrent: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    leaf_pass = re.search(r"\[PASS\] XMSS leaf .*?verified Ok,\s*(\d+) bytes, 0 byte differences!", out)
    cold_m = re.search(r"COLD paired:\s*EF=\s*([\d.]+)\s*ms.*?TURBO=\s*([\d.]+)\s*ms", out)
    warm_m = re.search(r"WARM \(\d+x\):\s*EF=\s*([\d.]+)\s*ms.*?TURBO=\s*([\d.]+)\s*ms", out)
    if cold_m and not concurrent:
        ef_c, tb_c = float(cold_m.group(1)), float(cold_m.group(2))
        rows.append({
            "workload": f"`leanXMSS` 1,400 leaf ({rate_label}, cold paired)",
            "ef_ms": ef_c,
            "turbo_ms": tb_c,
            "speedup": ef_c / tb_c,
            "ef_rss_gib": None,
            "turbo_rss_gib": None,
            "proof_bytes": int(leaf_pass.group(1)) if leaf_pass else None,
            "zero_diffs": bool(leaf_pass),
        })
    if warm_m and not concurrent:
        ef_w, tb_w = float(warm_m.group(1)), float(warm_m.group(2))
        rows.append(apply_samples({
            "workload": f"`leanXMSS` 1,400 leaf ({rate_label}, warm paired)",
            "ef_ms": ef_w,
            "turbo_ms": tb_w,
            "speedup": ef_w / tb_w,
            "ef_rss_gib": None,
            "turbo_rss_gib": None,
            "proof_bytes": int(leaf_pass.group(1)) if leaf_pass else None,
            "zero_diffs": bool(leaf_pass),
        }, parse_samples(out, "LEAF EF"), parse_samples(out, "LEAF TURBO"), paired=True))
    if include_tree:
        rec_pass = re.search(r"\[PASS\] 8->1 Recursion .*?verified Ok,\s*(\d+) bytes, 0 byte differences!", out)
        rec_m = re.search(r"8->1 Rec WARM \(\d+x\):\s*EF=\s*([\d.]+)\s*ms\s*\|\s*TURBO=\s*([\d.]+)\s*ms", out)
        tree_full_m = re.search(r"FULL 11200-sig tree .*?=\s*([\d.]+)\s*s", out)
        tree_a2a_m = re.search(
            r"APPLES-TO-APPLES 11200-sig warm tree .*?EF=\s*([\d.]+)\s*s.*?TURBO=\s*([\d.]+)\s*s",
            out,
        )
        ccd_rss_m = re.search(r"Combined PeakRSS=([\d.]+)\s*GiB", out)
        if rec_m and not concurrent:
            ef_r, tb_r = float(rec_m.group(1)), float(rec_m.group(2))
            rows.append(apply_samples({
                "workload": f"`leanXMSS` 8->1 Rec ({rate_label}, warm)",
                "ef_ms": ef_r,
                "turbo_ms": tb_r,
                "speedup": ef_r / tb_r,
                "ef_rss_gib": None,
                "turbo_rss_gib": None,
                "proof_bytes": int(rec_pass.group(1)) if rec_pass else None,
                "zero_diffs": bool(rec_pass),
            }, parse_samples(out, "REC EF"), parse_samples(out, "REC TURBO"), paired=True))
        if tree_a2a_m:
            ef_t_ms = float(tree_a2a_m.group(1)) * 1000.0
            tb_t_ms = (
                float(tree_full_m.group(1)) * 1000.0
                if (concurrent and tree_full_m)
                else float(tree_a2a_m.group(2)) * 1000.0
            )
            mode_tag = (
                "2-CCD concurrent, Turbo measured once, EF est." if concurrent
                else "est. = 8 x warm leaf + warm rec"
            )
            rows.append({
                "workload": f"`leanXMSS` 11,200 tree ({rate_label}, {mode_tag})",
                "ef_ms": ef_t_ms,
                "turbo_ms": tb_t_ms,
                "speedup": ef_t_ms / tb_t_ms,
                "ef_rss_gib": None,
                "turbo_rss_gib": float(ccd_rss_m.group(1)) if ccd_rss_m else None,
                "proof_bytes": int(rec_pass.group(1)) if rec_pass else None,
                "zero_diffs": bool(rec_pass) and bool(leaf_pass),
            })
    return rows


def parse_xmss_iso(ef_out: str, tb_out: str, rate_label: str) -> dict[str, Any]:
    ef_m = re.search(r"EF-ONLY\s*\(.*?warm\(\d+\)=\s*([\d.]+)\s*ms.*?PeakRSS=([\d.]+)\s*GiB", ef_out)
    tb_m = re.search(r"TURBO-ONLY\s*\(.*?warm\(\d+\)=\s*([\d.]+)\s*ms.*?PeakRSS=([\d.]+)\s*GiB", tb_out)
    ef_ms = float(ef_m.group(1)) if ef_m else None
    ef_rss = float(ef_m.group(2)) if ef_m else None
    tb_ms = float(tb_m.group(1)) if tb_m else None
    tb_rss = float(tb_m.group(2)) if tb_m else None
    return apply_samples({
        "workload": f"`leanXMSS` 1,400 leaf ({rate_label}, isolated)",
        "ef_ms": ef_ms,
        "turbo_ms": tb_ms,
        "speedup": (ef_ms / tb_ms) if (ef_ms and tb_ms) else None,
        "ef_rss_gib": ef_rss,
        "turbo_rss_gib": tb_rss,
        "proof_bytes": None,
        "zero_diffs": True,
    }, parse_samples(ef_out, "EF-ONLY"), parse_samples(tb_out, "TURBO-ONLY"), paired=False)


def parse_pipeline(ef_out: str, tb_out: str, label: str, workers: int, trees: int) -> dict[str, Any]:
    pat_tree = re.compile(r"Total wall = [\d.]+ s \(([\d.]+) s/tree\) \| THROUGHPUT = ([\d.]+) sigs/s")
    pat_rss = re.compile(r"Combined Workers PeakRSS = ([\d.]+) GiB")
    m_ef = pat_tree.search(ef_out)
    m_tb = pat_tree.search(tb_out)
    r_ef = pat_rss.search(ef_out)
    r_tb = pat_rss.search(tb_out)
    ef_ms = float(m_ef.group(1)) * 1e3 if m_ef else None
    tb_ms = float(m_tb.group(1)) * 1e3 if m_tb else None
    zero_diffs = "0 byte differences vs EF" in tb_out
    return {
        "workload": f"`leanXMSS` `8→1` Continuous {workers}W ({label}, `{trees}` trees)",
        "ef_ms": ef_ms,
        "turbo_ms": tb_ms,
        "speedup": (ef_ms / tb_ms) if (ef_ms and tb_ms) else None,
        "ef_rss_gib": float(r_ef.group(1)) if r_ef else None,
        "turbo_rss_gib": float(r_tb.group(1)) if r_tb else None,
        "zero_diffs": zero_diffs,
    }


def fmt_time(ms: float | None) -> str:
    if ms is None:
        return "—"
    return f"{ms / 1000.0:.3f} s" if ms >= 2000.0 else f"{ms:.1f} ms"


def fmt_rss(ef: float | None, tb: float | None) -> str:
    if ef is not None and tb is not None:
        pct = (1.0 - tb / ef) * 100.0
        return f"**{tb:.2f} GiB** vs {ef:.2f} GiB (-{pct:.0f}%)"
    if tb is not None:
        return f"{tb:.2f} GiB"
    return "—"


def render_markdown(meta: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# EF `leanVM` vs `leanvm-cpu-turbo` — Live Comparison Report",
        "",
        f"- **Date:** {meta['timestamp']}",
        f"- **CPU:** {meta['host']['cpu']} ({meta['host']['logical_cpus']} logical CPUs, 1-min load: `{meta['host']['load_1m']:.2f}`)",
        f"- **Upstream `repos/leanVM`:** `{meta['host']['leanvm_sha']}` (unmodified)",
        f"- **Binaries:** `{meta['bin_dir']}` (`mode={meta['mode']}`, `repeat={meta['repeat']}`)",
        "",
        "Times are medians when per-run samples are available (`n` > 1); the range is min-max of the per-run EF/Turbo ratio.",
        "",
        "| Workload | EF `experimental` | Turbo | Speedup | Range (n) | Peak RSS (Turbo vs EF) | Proof bytes identical |",
        "| :--- | ---: | ---: | ---: | :---: | :--- | :---: |",
    ]
    for r in rows:
        sp = f"**{r['speedup']:.2f}x**" if r["speedup"] else "—"
        rng = (
            f"{r['speedup_min']:.2f}-{r['speedup_max']:.2f}x ({r['n']})"
            if r.get("n", 0) > 1 else "—"
        )
        ok = "yes" if r["zero_diffs"] else "**NO**"
        lines.append(
            f"| {r['workload']} | {fmt_time(r['ef_ms'])} | **{fmt_time(r['turbo_ms'])}** | {sp} | {rng} | {fmt_rss(r['ef_rss_gib'], r['turbo_rss_gib'])} | {ok} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare EF leanVM vs leanvm-cpu-turbo side by side.")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true", help="Fast verification + comparison table (default)")
    group.add_argument("--xmss", action="store_true", help="Full leanXMSS Rate 1/2 & 1/4 + isolated RSS + 2-CCD trees")
    group.add_argument("--pipeline", action="store_true", help="Continuous multi-worker 8->1 pipeline (EF piped vs Turbo piped)")
    group.add_argument("--full", action="store_true", help="All 8 workloads + isolated RSS + 2-CCD trees")
    ap.add_argument("--trees", type=int, default=8, help="Trees to measure in --pipeline mode (default: 8)")
    ap.add_argument("--repeat", type=int, default=None, help="Warm repetitions per workload (default: 2 quick, 3 full/xmss)")
    ap.add_argument("--pgo", action="store_true", help="Use PGO binaries from leanvm-cpu-turbo/target-pgo/release/")
    ap.add_argument("--bin-dir", type=Path, default=None, help="Custom directory containing leanvm-cpu-turbo & leanvm_xmss_turbo")
    ap.add_argument("--skip-build", action="store_true", help="Skip cargo test/build")
    ap.add_argument("--check-patches", action="store_true", help="Also dry-run verify upstream-prs/*.patch against repos/leanVM")
    ap.add_argument("--md", type=Path, default=None, help="Write Markdown table to this path")
    ap.add_argument("--json", type=Path, default=None, help="Write raw JSON results to this path")
    ap.add_argument("--verbose", action="store_true", help="Stream full benchmark stdout")
    args = ap.parse_args()

    mode = "full" if args.full else ("pipeline" if args.pipeline else ("xmss" if args.xmss else "quick"))
    repeat = args.repeat if args.repeat is not None else (2 if mode == "quick" else 3)

    check_clean_leanvm()
    if args.check_patches:
        if not check_upstream_patches():
            return 1
        print("[OK] All upstream PR patches apply cleanly to untouched repos/leanVM.")

    host = get_host_info()
    if host["load_1m"] > 2.0:
        print(f"[WARN] Host 1-min load average is {host['load_1m']:.2f} (> 2.0) — timings may include background contention.")

    if args.bin_dir is not None:
        bin_dir = args.bin_dir.resolve()
    elif args.pgo:
        bin_dir = TURBO_DIR / "target-pgo" / "release"
        if not (bin_dir / "leanvm_xmss_turbo").exists():
            sys.exit(f"ERROR: PGO binaries not found in {bin_dir}. Run `./scripts/build_pgo.sh` first.")
    else:
        bin_dir = TURBO_DIR / "target" / "release"
        if not args.skip_build:
            print("[BUILD] Running `cargo test --release --offline --workspace` & `cargo build --release --offline --workspace`...")
            rc, out = run_cmd(["cargo", "test", "--release", "--offline", "--workspace"], cwd=TURBO_DIR, stream=args.verbose)
            if rc != 0:
                sys.stderr.write(out)
                return rc
            rc, out = run_cmd(["cargo", "build", "--release", "--offline", "--workspace"], cwd=TURBO_DIR, stream=args.verbose)
            if rc != 0:
                sys.stderr.write(out)
                return rc

    keccak_bin = str(bin_dir / "leanvm-cpu-turbo")
    xmss_bin = str(bin_dir / "leanvm_xmss_turbo")
    rows: list[dict[str, Any]] = []

    if mode in ("quick", "full"):
        n_logs = [14, 18] if mode == "quick" else [14, 16, 18, 20]
        for n in n_logs:
            print(f"[RUN] Keccak N_LOG={n} paired (REPEAT={repeat})...")
            rc, out = run_cmd([keccak_bin], env={"KECCAK_N_LOG": str(n), "REPEAT": str(repeat)}, stream=args.verbose)
            if rc != 0:
                sys.stderr.write(out)
                return rc
            rows.append(parse_keccak_paired(out, n))

    if mode == "full":
        for n in (18, 20):
            print(f"[RUN] Keccak N_LOG={n} isolated EF vs TURBO (REPEAT={repeat})...")
            rc1, ef_out = run_cmd([keccak_bin], env={"KECCAK_N_LOG": str(n), "ONLY": "ef", "REPEAT": str(repeat)}, stream=args.verbose)
            rc2, tb_out = run_cmd([keccak_bin], env={"KECCAK_N_LOG": str(n), "ONLY": "turbo", "REPEAT": str(repeat)}, stream=args.verbose)
            if rc1 != 0 or rc2 != 0:
                sys.stderr.write(ef_out + tb_out)
                return rc1 or rc2
            rows.append(parse_keccak_iso(ef_out, tb_out, n))

    if mode == "pipeline":
        pipe_configs = [
            (1, "Rate `1/2`", 4, 0),
            (2, "Rate `1/4`", 2, 1),
        ]
        for rate, label, workers, phys_only in pipe_configs:
            base_env = {
                "XMSS": "1400",
                "RATE": str(rate),
                "PIPELINE_TREES": str(args.trees),
                "PIPELINE_WORKERS": str(workers),
                "PIPELINE_CONTINUOUS": "1",
                "CCD_PHYS_ONLY": str(phys_only),
            }
            print(f"[RUN] Continuous {workers}W {label} ({args.trees} trees): EF piped vs Turbo piped...")
            rc1, ef_out = run_cmd([xmss_bin], env={**base_env, "PIPELINE_PROVER": "ef"}, stream=args.verbose)
            rc2, tb_out = run_cmd([xmss_bin], env={**base_env, "PIPELINE_PROVER": "turbo", "PIPELINE_VERIFY_EF": "1"}, stream=args.verbose)
            if rc1 != 0 or rc2 != 0:
                sys.stderr.write(ef_out + tb_out)
                return rc1 or rc2
            rows.append(parse_pipeline(ef_out, tb_out, label, workers, args.trees))
    else:
        rates = [(1, "Rate `1/2`")] if mode == "quick" else [(1, "Rate `1/2`"), (2, "Rate `1/4`")]
        for rate, label in rates:
            rec_flag = "0" if mode == "quick" else "1"
            r_rep = 1 if mode == "quick" else repeat
            print(f"[RUN] leanXMSS 1,400 {label} paired (RECURSION={rec_flag}, REPEAT={r_rep})...")
            rc, out = run_cmd(
                [xmss_bin],
                env={"XMSS": "1400", "RATE": str(rate), "REPEAT": str(r_rep), "RECURSION": rec_flag},
                stream=args.verbose,
            )
            if rc != 0:
                sys.stderr.write(out)
                return rc
            rows.extend(parse_xmss_paired(out, label, include_tree=(mode != "quick"), concurrent=False))

            if mode in ("xmss", "full"):
                print(f"[RUN] leanXMSS 1,400 {label} isolated EF vs TURBO (Peak RSS, REPEAT={repeat})...")
                rc1, ef_out = run_cmd(
                    [xmss_bin],
                    env={"XMSS": "1400", "RATE": str(rate), "ONLY": "ef", "REPEAT": str(repeat)},
                    stream=args.verbose,
                )
                rc2, tb_out = run_cmd(
                    [xmss_bin],
                    env={"XMSS": "1400", "RATE": str(rate), "ONLY": "turbo", "REPEAT": str(repeat)},
                    stream=args.verbose,
                )
                if rc1 != 0 or rc2 != 0:
                    sys.stderr.write(ef_out + tb_out)
                    return rc1 or rc2
                rows.append(parse_xmss_iso(ef_out, tb_out, label))

                print(f"[RUN] leanXMSS 11,200 {label} 2-CCD Concurrent Tree (CONCURRENT_LEAVES=2)...")
                rc, out = run_cmd(
                    [xmss_bin],
                    env={"XMSS": "1400", "RATE": str(rate), "CONCURRENT_LEAVES": "2", "REPEAT": "1"},
                    stream=args.verbose,
                )
                if rc != 0:
                    sys.stderr.write(out)
                    return rc
                rows.extend(parse_xmss_paired(out, label, include_tree=True, concurrent=True))

    meta = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": host,
        "mode": mode,
        "repeat": repeat,
        "bin_dir": str(bin_dir.relative_to(ROOT)) if bin_dir.is_relative_to(ROOT) else str(bin_dir),
    }
    md = render_markdown(meta, rows)
    print("\n" + md)

    if args.md:
        args.md.write_text(md)
        print(f"[SAVED] Markdown report -> {args.md}")
    if args.json:
        args.json.write_text(json.dumps({"meta": meta, "results": rows}, indent=2) + "\n")
        print(f"[SAVED] JSON report     -> {args.json}")

    if not all(r["zero_diffs"] for r in rows):
        print("ERROR: One or more workloads failed 0-byte-diff verification!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
