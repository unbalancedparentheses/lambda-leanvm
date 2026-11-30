//! End-to-End Byte-Identical `leanVM` `leanXMSS` Aggregation & `8->1` Recursion Benchmark!
//!
//! Runs Ethereum Foundation's unmodified `aggregation::aggregate` on:
//!   - `ExperimentalProver` (EF's unmodified `experimental_lean_vm_core`)
//!   - `TurboLeanVmProver` (`lean_vm_turbo`: THP witness + Checkpointed K=3 Cyclic-5/22-pt Keccak GKR
//!      + Zero-Alloc AVX-512 `ntt_turbo` & `pcs_turbo`)
//!
//! Asserts on the exact same real `leanXMSS` signatures:
//!   1. `ef_proof.verify(&claims) == true` and `turbo_proof.verify(&claims) == true`
//!   2. `turbo_proof.to_bytes() == ef_proof.to_bytes()` (**0 byte differences!**)
//!
//! Environment knobs:
//!   - `XMSS=1400` (default `1400`)
//!   - `RATE=2` (`log_inv_rate`: `1` = rate 1/2, `2` = rate 1/4, default `2`)
//!   - `REPEAT=2` (measured warm passes after 1 warmup, default `2`)
//!   - `RECURSION=0|1` (run `8->1` recursion over 8 leaves = `11,200` sigs, default `0`)
//!   - `CONCURRENT_LEAVES=2` (or `CCD_PARALLEL=1`): run 2-CCD concurrent leaf proving for `8->1` trees
//!   - `ONLY=ef|turbo` (isolated single-prover cold/warm + exact `VmHWM` Peak RSS)

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use aggregation::{AggregateClaims, AggregateProof, OutputClaims, aggregate, signers_cache};
use experimental_lean_vm_core::ExperimentalProver;
use isa::Prover;
use lean_vm_turbo::{TurboLeanVmProver, last_vm_breakdown};

#[global_allocator]
static GLOBAL: allocator::Jemalloc = allocator::Jemalloc;

/// Parse a Linux kernel CPU list such as `"0-7,16-23"` into sorted logical CPU IDs.
fn parse_cpu_list(spec: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for part in spec.trim().split(',').filter(|s| !s.is_empty()) {
        if let Some((lo, hi)) = part.split_once('-') {
            if let (Ok(a), Ok(b)) = (lo.parse::<usize>(), hi.parse::<usize>()) {
                cpus.extend(a..=b);
            }
        } else if let Ok(c) = part.parse::<usize>() {
            cpus.push(c);
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    cpus
}

/// Dynamically detect distinct L3 cache (CCD) CPU domains on Linux, partitioned into physical
/// cores (`Vec<Vec<usize>>` where each inner vec is a core's SMT sibling CPU IDs).
#[cfg(target_os = "linux")]
fn detect_ccd_physical_cores() -> Vec<(String, Vec<Vec<usize>>)> {
    let mut domains: Vec<(String, Vec<usize>)> = Vec::new();
    let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") else {
        return Vec::new();
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_s) = name.to_str() else {
            continue;
        };
        if !name_s.starts_with("cpu") || !name_s[3..].bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let path = entry.path().join("cache/index3/shared_cpu_list");
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        let spec = raw.trim().to_owned();
        if spec.is_empty() || domains.iter().any(|(s, _)| s == &spec) {
            continue;
        }
        let cpus = parse_cpu_list(&spec);
        if !cpus.is_empty() {
            domains.push((spec, cpus));
        }
    }
    domains.sort_by_key(|(_, cpus)| cpus[0]);

    domains
        .into_iter()
        .map(|(spec, cpus)| {
            let mut cores: Vec<Vec<usize>> = Vec::new();
            let mut seen = std::collections::HashSet::new();
            for cpu in cpus {
                if !seen.insert(cpu) {
                    continue;
                }
                let sib_path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
                let mut sibs = std::fs::read_to_string(&sib_path)
                    .ok()
                    .map(|s| parse_cpu_list(&s))
                    .unwrap_or_else(|| vec![cpu]);
                if sibs.is_empty() {
                    sibs.push(cpu);
                }
                for &s in &sibs {
                    seen.insert(s);
                }
                cores.push(sibs);
            }
            cores.sort_by_key(|c| c[0]);
            (spec, cores)
        })
        .collect()
}

#[cfg(not(target_os = "linux"))]
fn detect_ccd_physical_cores() -> Vec<(String, Vec<Vec<usize>>)> {
    Vec::new()
}

fn format_cpu_list(cpus: &[usize]) -> String {
    cpus.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(",")
}

/// Partition host cores into `n_workers` (`2`, `4`, or `8`) disjoint worker assignments:
/// - **Linux multi-CCD / multi-socket (`domains.len() >= 2`)**: isolates each worker inside one L3
///   domain (supports 2-CCD Ryzen, 4/8/16-CCD EPYC, and multi-socket Intel Xeon).
/// - **Linux single-LLC Intel (`domains.len() == 1`)**: partitions physical cores evenly into
///   disjoint pinned CPU sets across the single L3 domain.
/// - **macOS / non-Linux (Apple Silicon M-series, Intel Mac, etc.)**: sizes each worker via
///   `parallel::set_num_threads(avail / n_workers)` without Linux-only `sched_setaffinity`.
///
/// Returns `(cpu_pin_spec_or_empty, optional_explicit_thread_count)` per worker.
fn partition_ccd_workers(n_workers: usize, phys_only: bool) -> Option<Vec<(String, Option<usize>)>> {
    if n_workers < 2 || !n_workers.is_power_of_two() || n_workers > 8 {
        return None;
    }
    let explicit_threads: Option<usize> = std::env::var("CCD_THREADS_PER_WORKER")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&t| t >= 1);

    let domains = detect_ccd_physical_cores();
    if !domains.is_empty() {
        // Use all available L3 domains up to `n_workers` (works for 1-LLC Intel, 2-CCD Ryzen, 4-16 CCD EPYC).
        let n_dom = domains.len().min(n_workers);
        if n_workers.is_multiple_of(n_dom) {
            let per_dom = n_workers / n_dom;
            let mut specs = Vec::with_capacity(n_workers);
            let mut ok = true;
            for (_, cores) in domains.iter().take(n_dom) {
                if cores.len() < per_dom {
                    ok = false;
                    break;
                }
                let base = cores.len() / per_dom;
                for w in 0..per_dom {
                    let slice = &cores[w * base..(w + 1) * base];
                    let mut cpus = Vec::new();
                    for sibs in slice {
                        cpus.push(sibs[0]);
                    }
                    if !phys_only {
                        for sibs in slice {
                            for &s in sibs.iter().skip(1) {
                                if explicit_threads.is_none_or(|cap| cpus.len() < cap) {
                                    cpus.push(s);
                                }
                            }
                        }
                    }
                    if let Some(cap) = explicit_threads {
                        cpus.truncate(cap);
                    }
                    cpus.sort_unstable();
                    specs.push((format_cpu_list(&cpus), explicit_threads));
                }
            }
            if ok {
                return Some(specs);
            }
        }
    }

    // Portable fallback (macOS Apple Silicon / Intel Mac / non-Linux / small core counts):
    // partition logical parallelism cleanly via `parallel::set_num_threads`.
    let avail = std::thread::available_parallelism().map_or(n_workers, usize::from);
    if avail < n_workers {
        return None;
    }
    let per_worker = explicit_threads.unwrap_or((avail / n_workers).max(1));
    Some(vec![(String::new(), Some(per_worker)); n_workers])
}

/// Apply optional CPU affinity pinning (Linux) and explicit `parallel::set_num_threads` (macOS/Intel/Linux)
/// BEFORE `ExperimentalProver::init()` / `TurboLeanVmProver::init()`.
fn configure_worker_parallelism() {
    if let Ok(cpu_spec) = std::env::var("CCD_CPUS") {
        let cpus = parse_cpu_list(&cpu_spec);
        if !cpus.is_empty() {
            pin_process_to_cpus(&cpus).expect("pin worker to CPUs");
        }
    }
    if let Some(n_threads) = std::env::var("WORKER_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 1)
    {
        parallel::set_num_threads(n_threads);
    }
}

/// Pin the current process to `cpus` via `sched_setaffinity` BEFORE `parallel::init()` so
/// `experimental_parallel` sizes and confines its worker pool strictly to this CCD's physical cores!
#[cfg(target_os = "linux")]
fn pin_process_to_cpus(cpus: &[usize]) -> Result<(), String> {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &cpu in cpus {
            if cpu < libc::CPU_SETSIZE as usize {
                libc::CPU_SET(cpu, &mut set);
            }
        }
        let rc = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        if rc != 0 {
            return Err(format!("sched_setaffinity failed: {}", std::io::Error::last_os_error()));
        }
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn pin_process_to_cpus(_cpus: &[usize]) -> Result<(), String> {
    Ok(())
}

/// Prefer RAM-backed `/dev/shm` on Linux for zero-disk-I/O leaf proof handoff between CCD workers.
fn ipc_temp_dir(name: &str) -> PathBuf {
    let shm = Path::new("/dev/shm");
    if shm.is_dir() {
        let dir = shm.join(name);
        if std::fs::create_dir_all(&dir).is_ok() {
            return dir;
        }
    }
    let dir = std::env::temp_dir().join(name);
    std::fs::create_dir_all(&dir).expect("create IPC temp dir");
    dir
}

/// Forward optional tuning env vars (`BUS_TWO_ROUNDS`, `WITNESS_K`, `STREAM_MB`) to spawned CCD workers.
fn forward_tuning_envs(cmd: &mut Command) {
    for key in ["BUS_TWO_ROUNDS", "WITNESS_K", "STREAM_MB"] {
        if let Ok(v) = std::env::var(key) {
            cmd.env(key, v);
        }
    }
}

/// Worker entry point when invoked with `CCD_WORKER=<idx>` by the multi-worker coordinator.
fn run_ccd_worker(ccd_idx: usize) {
    configure_worker_parallelism();

    let use_ef = std::env::var("CCD_PROVER").ok().as_deref() == Some("ef");
    // Initialize pool AFTER affinity/thread setup so `experimental_parallel` uses the exact worker core set!
    if use_ef {
        ExperimentalProver::init();
    } else {
        TurboLeanVmProver::init();
    }

    let n_xmss: usize = std::env::var("XMSS").ok().and_then(|s| s.parse().ok()).unwrap_or(1400);
    let log_inv_rate: usize = std::env::var("RATE").ok().and_then(|s| s.parse().ok()).unwrap_or(2);
    let out_dir = PathBuf::from(std::env::var("CCD_OUT_DIR").expect("CCD_OUT_DIR"));
    let leaves: Vec<usize> = std::env::var("CCD_LEAVES")
        .expect("CCD_LEAVES")
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().expect("leaf index"))
        .collect();

    let all_signers = signers_cache::get_signers::<ExperimentalProver>(8 * n_xmss);

    // Pre-warm CCD-local buffers once on this worker's first leaf (outside timed window).
    if let Some(&first_leaf) = leaves.first() {
        let chunk = all_signers[first_leaf * n_xmss..(first_leaf + 1) * n_xmss].to_vec();
        let (c, p, _) = if use_ef {
            aggregate::<ExperimentalProver>(&[], chunk, vec![], None, OutputClaims::All, log_inv_rate)
                .expect("CCD EF worker warmup")
        } else {
            aggregate::<TurboLeanVmProver>(&[], chunk, vec![], None, OutputClaims::All, log_inv_rate)
                .expect("CCD worker warmup")
        };
        assert!(p.verify(&c), "CCD{ccd_idx} warmup leaf verifies");
    }

    // Signal READY and wait for parent GO barrier so both CCDs launch all 8 leaves in lockstep.
    println!("READY");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    let _ = std::io::stdin().read_line(&mut line);

    let t0 = Instant::now();
    for &leaf_idx in &leaves {
        let chunk = all_signers[leaf_idx * n_xmss..(leaf_idx + 1) * n_xmss].to_vec();
        let (_, proof, _) = if use_ef {
            aggregate::<ExperimentalProver>(&[], chunk, vec![], None, OutputClaims::All, log_inv_rate)
                .expect("CCD EF worker leaf")
        } else {
            aggregate::<TurboLeanVmProver>(&[], chunk, vec![], None, OutputClaims::All, log_inv_rate)
                .expect("CCD worker leaf")
        };
        let path = out_dir.join(format!("leaf_{leaf_idx}.bin"));
        std::fs::write(&path, proof.to_bytes()).expect("write leaf proof");
    }
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!("DONE {wall_ms:.3} {:.4}", peak_rss_gib());
    let _ = std::io::stdout().flush();
}

/// Persistent worker for dynamic work-stealing pipelined `8->1` trees (`PIPELINE_WORKER=<idx>`).
/// Handles both `LEAF <tree> <leaf>` and `REC <tree>` tasks on AMD multi-CCD, Intel, and macOS!
fn run_pipeline_worker(worker_idx: usize) {
    configure_worker_parallelism();

    let use_ef = std::env::var("PIPELINE_PROVER").ok().as_deref() == Some("ef");
    if use_ef {
        ExperimentalProver::init();
    } else {
        TurboLeanVmProver::init();
    }

    let n_xmss: usize = std::env::var("XMSS").ok().and_then(|s| s.parse().ok()).unwrap_or(1400);
    let log_inv_rate: usize = std::env::var("RATE").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let out_dir = PathBuf::from(std::env::var("CCD_OUT_DIR").expect("CCD_OUT_DIR"));
    let all_signers = signers_cache::get_signers::<ExperimentalProver>(8 * n_xmss);

    // Precompute leaf claims once (pure sort+dedup of pubkeys/messages, zero proof caching!).
    let leaf_claims: Vec<AggregateClaims> = (0..8)
        .map(|i| AggregateClaims {
            lean_xmss: claims_for_xmss_chunk(&all_signers[i * n_xmss..(i + 1) * n_xmss]),
            lean_sphincs: Vec::new(),
            da_commitment: None,
        })
        .collect();

    // Warm leaf workspace once before READY so first real task has zero cold THP faults.
    {
        let chunk = all_signers[..n_xmss].to_vec();
        let (c, p, _) = if use_ef {
            aggregate::<ExperimentalProver>(&[], chunk, vec![], None, OutputClaims::All, log_inv_rate)
                .expect("pipeline EF warmup")
        } else {
            aggregate::<TurboLeanVmProver>(&[], chunk, vec![], None, OutputClaims::All, log_inv_rate)
                .expect("pipeline Turbo warmup")
        };
        assert!(p.verify(&c), "pipeline worker {worker_idx} warmup leaf verifies");
    }

    println!("READY");
    let _ = std::io::stdout().flush();

    let stdin = std::io::stdin();
    let mut line = String::new();
    loop {
        line.clear();
        let n = stdin.read_line(&mut line).expect("read command");
        if n == 0 {
            break;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["QUIT"] => break,
            ["LEAF", tree_s, leaf_s] => {
                let tree_id: usize = tree_s.parse().expect("tree_id");
                let leaf_idx: usize = leaf_s.parse().expect("leaf_idx");
                let chunk = all_signers[leaf_idx * n_xmss..(leaf_idx + 1) * n_xmss].to_vec();
                let t0 = Instant::now();
                let (c, proof, _) = if use_ef {
                    aggregate::<ExperimentalProver>(&[], chunk, vec![], None, OutputClaims::All, log_inv_rate)
                        .expect("pipeline EF leaf")
                } else {
                    aggregate::<TurboLeanVmProver>(&[], chunk, vec![], None, OutputClaims::All, log_inv_rate)
                        .expect("pipeline Turbo leaf")
                };
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                assert!(proof.verify(&c), "pipeline worker {worker_idx} tree {tree_id} leaf {leaf_idx} failed verify");
                let path = out_dir.join(format!("t{tree_id}_l{leaf_idx}.bin"));
                std::fs::write(&path, proof.to_bytes()).expect("write pipeline leaf proof");
                println!("OK_LEAF {tree_id} {leaf_idx} {ms:.3} {:.4}", peak_rss_gib());
                let _ = std::io::stdout().flush();
            }
            ["REC", tree_s] => {
                let tree_id: usize = tree_s.parse().expect("tree_id");
                let mut children = Vec::with_capacity(8);
                for (leaf_idx, claim) in leaf_claims.iter().enumerate().take(8) {
                    let path = out_dir.join(format!("t{tree_id}_l{leaf_idx}.bin"));
                    let bytes = std::fs::read(&path).expect("read pipeline leaf proof");
                    let proof = AggregateProof::from_bytes(&bytes).expect("decode pipeline leaf proof");
                    children.push((claim.clone(), proof));
                }
                let t0 = Instant::now();
                let (rc, rp, _) = if use_ef {
                    aggregate::<ExperimentalProver>(&children, vec![], vec![], None, OutputClaims::All, log_inv_rate)
                        .expect("pipeline EF rec")
                } else {
                    aggregate::<TurboLeanVmProver>(&children, vec![], vec![], None, OutputClaims::All, log_inv_rate)
                        .expect("pipeline Turbo rec")
                };
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                assert!(rp.verify(&rc), "pipeline worker {worker_idx} tree {tree_id} 8->1 rec failed verify");
                let path = out_dir.join(format!("t{tree_id}_rec.bin"));
                std::fs::write(&path, rp.to_bytes()).expect("write pipeline rec proof");
                println!("OK_REC {tree_id} {ms:.3} {:.4}", peak_rss_gib());
                let _ = std::io::stdout().flush();
            }
            _ => panic!("unknown pipeline command: {line:?}"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum PipeTask {
    Leaf { tree_id: usize, leaf_idx: usize },
    Rec { tree_id: usize },
}

struct PipeSched {
    ready_recs: VecDeque<usize>,
    ready_leaves: VecDeque<(usize, usize)>,
    leaves_done: Vec<usize>,
    recs_done: usize,
    total_trees: usize,
    busy_workers: usize,
    leaf_ms_sum: f64,
    leaf_count: usize,
    rec_ms_sum: f64,
    rec_count: usize,
    worker_rss: Vec<f64>,
    worker_tasks: Vec<usize>,
    /// If true, when only the final `REC` remains and all other workers are idle, hand it to the
    /// coordinator (all 16 cores) instead of running it single-CCD while other CCDs sit idle!
    parent_tail_rec: Option<usize>,
    /// Continuous streaming window state (`warmup_done_target .. steady_done_target`).
    warmup_target: usize,
    steady_target: usize,
    t_steady_start: Option<Instant>,
    t_steady_end: Option<Instant>,
    completed_tree_ids: Vec<usize>,
    stop_dispatch: bool,
}

/// Run a persistent `n_workers` CCD-pinned dynamic work-stealing pipeline for `n_trees` full
/// `8->1` trees (`n_trees * 8 * n_xmss` total signatures), supporting both continuous zero-drain
/// steady-state streaming (`PIPELINE_CONTINUOUS=1`, default when `n_trees >= 4`) and finite-batch
/// mode (`PIPELINE_CONTINUOUS=0`), plus optional worker phase staggering (`PIPELINE_STAGGER_MS`).
fn run_pipelined_8to1(
    n_trees: usize,
    n_workers: usize,
    phys_only: bool,
    n_xmss: usize,
    log_inv_rate: usize,
    use_ef: bool,
    verify_ef_bytes: bool,
) {
    let specs = partition_ccd_workers(n_workers, phys_only)
        .expect("sufficient CPU cores required for PIPELINE_TREES");
    let exe = std::env::current_exe().expect("current_exe");
    let pid = std::process::id();
    let prover_tag = if use_ef { "ef" } else { "turbo" };
    let out_dir = ipc_temp_dir(&format!("leanvm_pipe_{prover_tag}_{n_workers}_{pid}_{log_inv_rate}"));
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).expect("create pipeline dir");

    let mut procs = Vec::with_capacity(n_workers);
    for (w, (cpus, threads)) in specs.iter().enumerate().take(n_workers) {
        let mut cmd = Command::new(&exe);
        cmd.env("PIPELINE_WORKER", w.to_string())
            .env("PIPELINE_PROVER", prover_tag)
            .env("CCD_CPUS", cpus)
            .env("CCD_OUT_DIR", &out_dir)
            .env("XMSS", n_xmss.to_string())
            .env("RATE", log_inv_rate.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        if let Some(t) = threads {
            cmd.env("WORKER_THREADS", t.to_string());
        }
        forward_tuning_envs(&mut cmd);
        procs.push(cmd.spawn().expect("spawn pipeline worker"));
    }

    let mut handles: Vec<(std::process::ChildStdin, BufReader<std::process::ChildStdout>)> = procs
        .iter_mut()
        .map(|p| {
            (
                p.stdin.take().expect("pipe stdin"),
                BufReader::new(p.stdout.take().expect("pipe stdout")),
            )
        })
        .collect();

    for (w, (_, reader)) in handles.iter_mut().enumerate() {
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).expect("read READY");
            assert!(n > 0, "pipeline worker {w} exited before READY");
            if line.trim() == "READY" {
                break;
            }
        }
    }

    let stagger_ms: u64 = std::env::var("PIPELINE_STAGGER_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let continuous = match std::env::var("PIPELINE_CONTINUOUS").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ => false,
    };

    let run_wave = |wave_trees: usize,
                    tree_base: usize,
                    allow_parent_tail: bool,
                    warmup_target: usize,
                    steady_target: usize,
                    init_stagger_ms: u64,
                    handles: &mut [(std::process::ChildStdin, BufReader<std::process::ChildStdout>)]|
     -> (f64, f64, f64, f64, Vec<usize>, Option<usize>, Vec<usize>) {
        let mut ready_leaves = VecDeque::with_capacity(wave_trees * 8);
        for t in 0..wave_trees {
            for l in 0..8 {
                ready_leaves.push_back((tree_base + t, l));
            }
        }
        let shared = Arc::new((
            Mutex::new(PipeSched {
                ready_recs: VecDeque::new(),
                ready_leaves,
                leaves_done: vec![0; wave_trees],
                recs_done: 0,
                total_trees: wave_trees,
                busy_workers: 0,
                leaf_ms_sum: 0.0,
                leaf_count: 0,
                rec_ms_sum: 0.0,
                rec_count: 0,
                worker_rss: vec![0.0; n_workers],
                worker_tasks: vec![0; n_workers],
                parent_tail_rec: None,
                warmup_target,
                steady_target,
                t_steady_start: None,
                t_steady_end: None,
                completed_tree_ids: Vec::with_capacity(wave_trees),
                stop_dispatch: false,
            }),
            Condvar::new(),
        ));

        let t_wall = Instant::now();
        std::thread::scope(|scope| {
            for (w, (stdin, reader)) in handles.iter_mut().enumerate() {
                let shared = Arc::clone(&shared);
                scope.spawn(move || {
                    if init_stagger_ms > 0 && w > 0 {
                        std::thread::sleep(std::time::Duration::from_millis(w as u64 * init_stagger_ms));
                    }
                    let mut line = String::new();
                    loop {
                        let task = {
                            let (lock, cvar) = &*shared;
                            let mut st = lock.lock().unwrap();
                            loop {
                                if st.stop_dispatch {
                                    break None;
                                }
                                if let Some(tid) = st.ready_recs.pop_front() {
                                    // If this is the very last task of a finite wave and all other
                                    // workers are idle, optionally hand it to the full-CPU parent!
                                    if allow_parent_tail
                                        && st.ready_leaves.is_empty()
                                        && st.ready_recs.is_empty()
                                        && st.busy_workers == 0
                                        && st.recs_done + 1 == st.total_trees
                                    {
                                        st.parent_tail_rec = Some(tid);
                                        st.recs_done += 1;
                                        cvar.notify_all();
                                        break None;
                                    }
                                    st.busy_workers += 1;
                                    break Some(PipeTask::Rec { tree_id: tid });
                                }
                                if let Some((tid, lid)) = st.ready_leaves.pop_front() {
                                    st.busy_workers += 1;
                                    break Some(PipeTask::Leaf {
                                        tree_id: tid,
                                        leaf_idx: lid,
                                    });
                                }
                                if st.recs_done >= st.total_trees {
                                    break None;
                                }
                                st = cvar.wait(st).unwrap();
                            }
                        };
                        let Some(task) = task else {
                            break;
                        };
                        match task {
                            PipeTask::Leaf { tree_id, leaf_idx } => {
                                writeln!(stdin, "LEAF {tree_id} {leaf_idx}").expect("send LEAF");
                                stdin.flush().expect("flush LEAF");
                                line.clear();
                                let n = reader.read_line(&mut line).expect("read OK_LEAF");
                                assert!(n > 0, "worker {w} died on LEAF {tree_id}/{leaf_idx}");
                                let parts: Vec<&str> = line.split_whitespace().collect();
                                assert_eq!(parts.first().copied(), Some("OK_LEAF"), "unexpected: {line}");
                                let ms: f64 = parts[3].parse().unwrap_or(0.0);
                                let rss: f64 = parts[4].parse().unwrap_or(0.0);
                                let (lock, cvar) = &*shared;
                                let mut st = lock.lock().unwrap();
                                st.busy_workers -= 1;
                                if st.steady_target == 0 || (st.t_steady_start.is_some() && st.t_steady_end.is_none()) {
                                    st.leaf_ms_sum += ms;
                                    st.leaf_count += 1;
                                    st.worker_tasks[w] += 1;
                                }
                                st.worker_rss[w] = st.worker_rss[w].max(rss);
                                let local_t = tree_id - tree_base;
                                st.leaves_done[local_t] += 1;
                                if st.leaves_done[local_t] == 8 {
                                    st.ready_recs.push_back(tree_id);
                                }
                                cvar.notify_all();
                            }
                            PipeTask::Rec { tree_id } => {
                                writeln!(stdin, "REC {tree_id}").expect("send REC");
                                stdin.flush().expect("flush REC");
                                line.clear();
                                let n = reader.read_line(&mut line).expect("read OK_REC");
                                assert!(n > 0, "worker {w} died on REC {tree_id}");
                                let parts: Vec<&str> = line.split_whitespace().collect();
                                assert_eq!(parts.first().copied(), Some("OK_REC"), "unexpected: {line}");
                                let ms: f64 = parts[2].parse().unwrap_or(0.0);
                                let rss: f64 = parts[3].parse().unwrap_or(0.0);
                                let (lock, cvar) = &*shared;
                                let mut st = lock.lock().unwrap();
                                st.busy_workers -= 1;
                                st.recs_done += 1;
                                st.completed_tree_ids.push(tree_id);
                                st.worker_rss[w] = st.worker_rss[w].max(rss);
                                if st.steady_target > 0 {
                                    if st.t_steady_start.is_some() && st.t_steady_end.is_none() {
                                        st.rec_ms_sum += ms;
                                        st.rec_count += 1;
                                        st.worker_tasks[w] += 1;
                                    }
                                    if st.recs_done == st.warmup_target && st.t_steady_start.is_none() {
                                        st.t_steady_start = Some(Instant::now());
                                    } else if st.recs_done == st.steady_target && st.t_steady_end.is_none() {
                                        st.t_steady_end = Some(Instant::now());
                                        st.stop_dispatch = true;
                                    }
                                } else {
                                    st.rec_ms_sum += ms;
                                    st.rec_count += 1;
                                    st.worker_tasks[w] += 1;
                                }
                                cvar.notify_all();
                            }
                        }
                    }
                });
            }
        });

        let st = shared.0.lock().unwrap();
        let wall_ms = match (st.t_steady_start, st.t_steady_end) {
            (Some(t0), Some(t1)) => t1.duration_since(t0).as_secs_f64() * 1e3,
            _ => t_wall.elapsed().as_secs_f64() * 1e3,
        };
        let comb_rss: f64 = st.worker_rss.iter().sum();
        let avg_leaf = st.leaf_ms_sum / st.leaf_count.max(1) as f64;
        let avg_rec = if st.rec_count > 0 {
            st.rec_ms_sum / st.rec_count as f64
        } else {
            0.0
        };
        (
            wall_ms,
            comb_rss,
            avg_leaf,
            avg_rec,
            st.worker_tasks.clone(),
            st.parent_tail_rec,
            st.completed_tree_ids.clone(),
        )
    };

    let all_signers = signers_cache::get_signers::<ExperimentalProver>(8 * n_xmss);
    let leaf_claims: Vec<AggregateClaims> = (0..8)
        .map(|i| AggregateClaims {
            lean_xmss: claims_for_xmss_chunk(&all_signers[i * n_xmss..(i + 1) * n_xmss]),
            lean_sphincs: Vec::new(),
            da_commitment: None,
        })
        .collect();
    let parent_tail_enabled = std::env::var("PIPELINE_PARENT_TAIL").ok().as_deref() != Some("0");
    let warmup_trees = n_workers.max(2);

    let (total_wall_ms, wave_ms, comb_rss, avg_leaf, avg_rec, parent_rec_ms, worker_tasks, verify_tids, check_tid) =
        if continuous {
            // Single unbroken continuous stream: `warmup_trees` warmup + `n_trees` measured + `2` lookahead
            // so all workers stay 100% saturated right through completion of the `n_trees`-th root proof!
            let lookahead = 2usize;
            let total_queued = warmup_trees + n_trees + lookahead;
            let (steady_ms, comb_rss, avg_leaf, avg_rec, worker_tasks, _, done_ids) = run_wave(
                total_queued,
                0,
                false,
                warmup_trees,
                warmup_trees + n_trees,
                stagger_ms,
                &mut handles,
            );
            let measured_ids = done_ids[warmup_trees..warmup_trees + n_trees].to_vec();
            let first_id = done_ids[0];
            (steady_ms, steady_ms, comb_rss, avg_leaf, avg_rec, 0.0, worker_tasks, measured_ids, first_id)
        } else {
            // Warmup wave so EVERY worker warms both leaves AND 8->1 rec (and parent warms rec if tail enabled)!
            let _ = run_wave(warmup_trees, 0, false, 0, 0, stagger_ms, &mut handles);
            if parent_tail_enabled {
                let mut kids = Vec::with_capacity(8);
                for (l, claim) in leaf_claims.iter().enumerate().take(8) {
                    let bytes = std::fs::read(out_dir.join(format!("t0_l{l}.bin"))).expect("read warmup leaf");
                    kids.push((claim.clone(), AggregateProof::from_bytes(&bytes).expect("decode")));
                }
                let (rc, rp, _) = if use_ef {
                    aggregate::<ExperimentalProver>(&kids, vec![], vec![], None, OutputClaims::All, log_inv_rate)
                        .expect("parent EF rec warmup")
                } else {
                    aggregate::<TurboLeanVmProver>(&kids, vec![], vec![], None, OutputClaims::All, log_inv_rate)
                        .expect("parent Turbo rec warmup")
                };
                assert!(rp.verify(&rc), "parent warmup rec verifies");
            }

            // Timed finite wave of `n_trees` full 8->1 trees!
            let t_total = Instant::now();
            let (wave_ms, comb_rss, avg_leaf, avg_rec, worker_tasks, tail_tid, _) =
                run_wave(n_trees, 100, parent_tail_enabled, 0, 0, stagger_ms, &mut handles);
            let mut parent_rec_ms = 0.0;
            if let Some(tid) = tail_tid {
                let mut kids = Vec::with_capacity(8);
                for (l, claim) in leaf_claims.iter().enumerate().take(8) {
                    let bytes = std::fs::read(out_dir.join(format!("t{tid}_l{l}.bin"))).expect("read tail leaf");
                    kids.push((claim.clone(), AggregateProof::from_bytes(&bytes).expect("decode")));
                }
                let t_r = Instant::now();
                let (rc, rp, _) = if use_ef {
                    aggregate::<ExperimentalProver>(&kids, vec![], vec![], None, OutputClaims::All, log_inv_rate)
                        .expect("parent tail EF rec")
                } else {
                    aggregate::<TurboLeanVmProver>(&kids, vec![], vec![], None, OutputClaims::All, log_inv_rate)
                        .expect("parent tail Turbo rec")
                };
                parent_rec_ms = t_r.elapsed().as_secs_f64() * 1e3;
                assert!(rp.verify(&rc), "parent tail 8->1 rec verifies");
                std::fs::write(out_dir.join(format!("t{tid}_rec.bin")), rp.to_bytes()).expect("write tail rec");
            }
            let total_wall_ms = t_total.elapsed().as_secs_f64() * 1e3;
            let measured_ids: Vec<usize> = (100..100 + n_trees).collect();
            (
                total_wall_ms,
                wave_ms,
                comb_rss,
                avg_leaf,
                avg_rec,
                parent_rec_ms,
                worker_tasks,
                measured_ids,
                0usize,
            )
        };

    // Optional byte-for-byte EF equivalence check on warmup tree `check_tid` (leaf 0 + full 8->1 rec)!
    if !use_ef && verify_ef_bytes {
        let leaf0_bytes = std::fs::read(out_dir.join(format!("t{check_tid}_l0.bin"))).expect("read check leaf0");
        let rec0_bytes = std::fs::read(out_dir.join(format!("t{check_tid}_rec.bin"))).expect("read check rec0");
        let (ef_lc, ef_lp, _) = aggregate::<ExperimentalProver>(
            &[],
            all_signers[..n_xmss].to_vec(),
            vec![],
            None,
            OutputClaims::All,
            log_inv_rate,
        )
        .expect("EF check leaf 0");
        assert!(ef_lp.verify(&ef_lc));
        assert_eq!(leaf0_bytes, ef_lp.to_bytes(), "pipeline leaf 0 must have 0 byte differences vs EF!");
        let mut kids = Vec::with_capacity(8);
        for (l, claim) in leaf_claims.iter().enumerate().take(8) {
            let bytes = std::fs::read(out_dir.join(format!("t{check_tid}_l{l}.bin"))).expect("read check leaf");
            kids.push((claim.clone(), AggregateProof::from_bytes(&bytes).expect("decode")));
        }
        let (ef_rc, ef_rp, _) =
            aggregate::<ExperimentalProver>(&kids, vec![], vec![], None, OutputClaims::All, log_inv_rate)
                .expect("EF check rec 0");
        assert!(ef_rp.verify(&ef_rc));
        assert_eq!(rec0_bytes, ef_rp.to_bytes(), "pipeline 8->1 rec must have 0 byte differences vs EF!");
        println!(
            "  [PASS] Pipeline byte-exact check (tree {check_tid} leaf + 8->1 rec): verified Ok, {} B, 0 byte differences vs EF!",
            rec0_bytes.len()
        );
    }

    // Verify all `n_trees` measured root proofs exist and decode cleanly.
    let mut root_bytes_len = 0usize;
    for &tid in &verify_tids {
        let bytes = std::fs::read(out_dir.join(format!("t{tid}_rec.bin"))).expect("read rec proof");
        root_bytes_len = bytes.len();
        let proof = AggregateProof::from_bytes(&bytes).expect("decode root proof");
        assert!(!proof.to_bytes().is_empty());
    }

    // Shut down persistent workers cleanly.
    for (stdin, _) in &mut handles {
        let _ = writeln!(stdin, "QUIT");
        let _ = stdin.flush();
    }
    drop(handles);
    for mut p in procs {
        let status = p.wait().expect("wait pipeline worker");
        assert!(status.success(), "pipeline worker failed: {status}");
    }
    let _ = std::fs::remove_dir_all(&out_dir);

    let total_sigs = n_trees * 8 * n_xmss;
    let ms_per_tree = total_wall_ms / n_trees as f64;
    let sigs_per_sec = total_sigs as f64 / (total_wall_ms * 1e-3);
    let mode_tag = if continuous { "CONTINUOUS" } else { "BATCH" };
    println!(
        "=== PIPELINED[{mode_tag}] {prover_tag} {n_workers}-WORKER CCD ({n_trees} x {}-sig 8->1 trees = {total_sigs} sigs, rate=1/{}, phys_only={phys_only}, stagger={stagger_ms}ms) ===",
        8 * n_xmss,
        1usize << log_inv_rate,
    );
    println!(
        "  [PASS] All {n_trees} full 8->1 trees verified Ok ({root_bytes_len} B/proof) | tasks/worker={worker_tasks:?}",
    );
    println!(
        "  Total wall = {:.3} s ({:.3} s/tree) | THROUGHPUT = {:.1} sigs/s | avg 1-CCD leaf={avg_leaf:.1} ms, 1-CCD rec={avg_rec:.1} ms, parent_tail_rec={parent_rec_ms:.1} ms (wave={wave_ms:.1} ms)",
        total_wall_ms * 1e-3,
        ms_per_tree * 1e-3,
        sigs_per_sec,
    );
    println!(
        "  Combined Workers PeakRSS = {comb_rss:.2} GiB | Parent PeakRSS = {:.2} GiB",
        peak_rss_gib(),
    );
}

/// Build `AggregateClaims` matching `aggregation::aggregate(..., OutputClaims::All)` for a raw leanXMSS chunk.
fn claims_for_xmss_chunk<K: Ord + Copy, S>(chunk: &[(K, [u8; 32], S)]) -> Vec<(K, [u8; 32])> {
    let mut out: Vec<(K, [u8; 32])> = chunk.iter().map(|(pk, msg, _)| (*pk, *msg)).collect();
    out.sort();
    out.dedup();
    out
}

type ConcurrentLeavesResult = (
    Vec<(AggregateClaims, AggregateProof)>,
    f64,
    f64,
    Vec<f64>,
    Vec<String>,
);

/// Prove 8 leaves concurrently across `n_workers` (`2`, `4`, or `8`) CCD-local pinned processes,
/// returning `(children, wall_ms, combined_peak_rss_gib, per_worker_ms, per_worker_specs)`.
fn prove_8_leaves_concurrent<K: Ord + Copy, S>(
    all_signers: &[(K, [u8; 32], S)],
    n_xmss: usize,
    log_inv_rate: usize,
    n_workers: usize,
    phys_only: bool,
    build_claims: impl Fn(&[(K, [u8; 32], S)]) -> AggregateClaims,
) -> Option<ConcurrentLeavesResult> {
    let specs = partition_ccd_workers(n_workers, phys_only)?;
    let exe = std::env::current_exe().expect("current_exe");
    let pid = std::process::id();
    let out_dir = ipc_temp_dir(&format!("leanvm_ccd_{n_workers}_{pid}_{log_inv_rate}"));
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).expect("create CCD temp dir");

    let mut leaf_lists = vec![Vec::<usize>::new(); n_workers];
    for leaf_idx in 0..8 {
        leaf_lists[leaf_idx % n_workers].push(leaf_idx);
    }

    let mut children_procs = Vec::with_capacity(n_workers);
    for w in 0..n_workers {
        let leaf_csv = leaf_lists[w]
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let mut cmd = Command::new(&exe);
        cmd.env("CCD_WORKER", w.to_string())
            .env("CCD_CPUS", &specs[w].0)
            .env("CCD_LEAVES", &leaf_csv)
            .env("CCD_OUT_DIR", &out_dir)
            .env("XMSS", n_xmss.to_string())
            .env("RATE", log_inv_rate.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        if let Some(t) = specs[w].1 {
            cmd.env("WORKER_THREADS", t.to_string());
        }
        if let Ok(v) = std::env::var("CCD_PROVER") {
            cmd.env("CCD_PROVER", v);
        }
        forward_tuning_envs(&mut cmd);
        children_procs.push(cmd.spawn().expect("spawn CCD worker"));
    }

    let mut stdins = Vec::with_capacity(n_workers);
    let mut readers = Vec::with_capacity(n_workers);
    for proc in &mut children_procs {
        stdins.push(proc.stdin.take().expect("worker stdin"));
        readers.push(BufReader::new(proc.stdout.take().expect("worker stdout")));
    }

    // Wait for all workers to finish warmup and report READY.
    for (w, reader) in readers.iter_mut().enumerate() {
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).expect("read READY");
            assert!(n > 0, "CCD worker {w} exited before READY");
            if line.trim() == "READY" {
                break;
            }
        }
    }

    // Release all CCD workers in lockstep!
    let t_wall = Instant::now();
    for stdin in &mut stdins {
        let _ = writeln!(stdin, "GO");
        let _ = stdin.flush();
    }

    let mut worker_ms = vec![0.0f64; n_workers];
    let mut worker_rss = vec![0.0f64; n_workers];
    for (w, reader) in readers.iter_mut().enumerate() {
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).expect("read DONE");
            assert!(n > 0, "CCD worker {w} exited before DONE");
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("DONE ") {
                let mut parts = rest.split_whitespace();
                worker_ms[w] = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                worker_rss[w] = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                break;
            }
        }
    }
    let wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;

    for mut proc in children_procs {
        let status = proc.wait().expect("wait CCD worker");
        assert!(status.success(), "CCD worker failed: {status}");
    }

    let mut children = Vec::with_capacity(8);
    for i in 0..8 {
        let path = out_dir.join(format!("leaf_{i}.bin"));
        let bytes = std::fs::read(&path).expect("read leaf proof");
        let proof = AggregateProof::from_bytes(&bytes).expect("decode AggregateProof");
        let claims = build_claims(&all_signers[i * n_xmss..(i + 1) * n_xmss]);
        assert!(proof.verify(&claims), "concurrent leaf {i} failed verify!");
        children.push((claims, proof));
    }
    let _ = std::fs::remove_dir_all(&out_dir);

    let combined_rss: f64 = worker_rss.iter().sum();
    let spec_strs: Vec<String> = specs.into_iter().map(|(s, _)| s).collect();
    Some((children, wall_ms, combined_rss, worker_ms, spec_strs))
}

fn peak_rss_gib() -> f64 {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("VmHWM:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|v| v.parse::<f64>().ok())
            })
            .map_or(0.0, |kb| kb / (1024.0 * 1024.0))
    }
    #[cfg(target_os = "macos")]
    {
        unsafe {
            let mut ru: libc::rusage = std::mem::zeroed();
            if libc::getrusage(libc::RUSAGE_SELF, &mut ru) == 0 {
                // On macOS, `ru_maxrss` is in bytes.
                ru.ru_maxrss as f64 / (1024.0 * 1024.0 * 1024.0)
            } else {
                0.0
            }
        }
    }
    #[cfg(all(unix, not(target_os = "linux"), not(target_os = "macos")))]
    {
        unsafe {
            let mut ru: libc::rusage = std::mem::zeroed();
            if libc::getrusage(libc::RUSAGE_SELF, &mut ru) == 0 {
                ru.ru_maxrss as f64 / (1024.0 * 1024.0)
            } else {
                0.0
            }
        }
    }
    #[cfg(not(unix))]
    {
        0.0
    }
}

/// One machine-readable line of per-run warm timings, so harnesses can report a median and spread.
fn print_samples(label: &str, ms: &[f64]) {
    let s: Vec<String> = ms.iter().map(|v| format!("{v:.1}")).collect();
    println!("  SAMPLES {label}: {}", s.join(","));
}

fn print_bd() {
    let b = last_vm_breakdown();
    let k = b.keccak_bd;
    println!(
        "    [TURBO VM] total={:.1} ms | exec={:.1} build_w={:.1} commit={:.1} bus={:.1} air={:.1} keccak_wit={:.1} keccak_gkr={:.1} (out={:.1} prod={:.1} skip={:.1} tbl={:.1} tail={:.1} loc={:.1} open={:.1}) pcs_open={:.1}",
        b.total_ms,
        b.execute_ms,
        b.build_witness_ms,
        b.commit_ms,
        b.bus_ms,
        b.constraints_ms,
        b.keccak_wit_ms,
        b.keccak_gkr_ms,
        k.outputs_ms,
        k.product_ms,
        k.skip_ms,
        k.tables_ms,
        k.tail_ms,
        k.local_ms,
        k.openings_ms,
        b.pcs_open_ms,
    );
}

fn print_usage() {
    println!(
        "leanvm_xmss_turbo — Byte-identical leanXMSS prover & continuous 8->1 pipeline\n\n\
         COMMON ENVIRONMENT VARIABLES:\n\
         \x20 XMSS=1400               Signatures per leaf (default: 1400)\n\
         \x20 RATE=1|2                WHIR log-inv-rate: 1 = Rate 1/2 (default), 2 = Rate 1/4\n\
         \x20 REPEAT=3                Warm repetitions (default: 3)\n\
         \x20 RECURSION=0|1           Also prove 8->1 recursion tree (default: 1)\n\
         \x20 ONLY=ef|turbo           Run only EF or Turbo in isolation (clean Peak RSS)\n\
         \x20 CONCURRENT_LEAVES=2     2-CCD concurrent single 8->1 tree\n\
         \x20 PIPELINE_TREES=8        Run persistent multi-worker 8->1 pipeline (e.g. 8 or 12 trees)\n\
         \x20 PIPELINE_WORKERS=4      Workers in pipeline (default: 4 for Rate 1/2, 2 for Rate 1/4)\n\
         \x20 PIPELINE_CONTINUOUS=1   Zero-drain steady-state streaming (default: 1 when trees >= 4)\n\
         \x20 PIPELINE_STAGGER_MS=400 Initial worker phase stagger in ms (default: 400 on W=4, 420 on W=2)\n\
         \x20 PIPELINE_PROVER=turbo|ef Prover inside pipeline (default: turbo)\n\
         \x20 CCD_PHYS_ONLY=0|1       Pin workers to physical cores only (recommended: 1 on Rate 1/4)\n\n\
         EXAMPLES:\n\
         \x20 XMSS=1400 RATE=1 RECURSION=1 REPEAT=3 leanvm_xmss_turbo\n\
         \x20 XMSS=1400 RATE=1 PIPELINE_TREES=8 PIPELINE_WORKERS=4 PIPELINE_CONTINUOUS=1 leanvm_xmss_turbo"
    );
}

#[path = "common/span_prof.rs"]
mod span_prof;

fn main() {
    leanvm_cpu_turbo::cpu_check::require_compiled_features();
    span_prof::init();
    if std::env::args().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return;
    }
    if let Ok(worker_str) = std::env::var("PIPELINE_WORKER") {
        let worker_idx: usize = worker_str.parse().expect("PIPELINE_WORKER index");
        run_pipeline_worker(worker_idx);
        return;
    }
    if let Ok(worker_str) = std::env::var("CCD_WORKER") {
        let ccd_idx: usize = worker_str.parse().expect("CCD_WORKER index");
        run_ccd_worker(ccd_idx);
        return;
    }

    configure_worker_parallelism();
    ExperimentalProver::init();
    TurboLeanVmProver::init();

    let n_xmss: usize = std::env::var("XMSS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1400);
    let log_inv_rate: usize = std::env::var("RATE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let repeat: usize = std::env::var("REPEAT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let do_rec = std::env::var("RECURSION").ok().as_deref() == Some("1");
    let phys_only = std::env::var("CCD_PHYS_ONLY").ok().as_deref() == Some("1");

    if let Some(n_trees) = std::env::var("PIPELINE_TREES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 1)
    {
        let n_workers: usize = std::env::var("PIPELINE_WORKERS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| matches!(n, 2 | 4 | 8))
            .unwrap_or(2);
        let use_ef = std::env::var("PIPELINE_PROVER").ok().as_deref() == Some("ef");
        let verify_ef_bytes = std::env::var("SKIP_EF_CHECK").ok().as_deref() != Some("1");
        run_pipelined_8to1(
            n_trees,
            n_workers,
            phys_only,
            n_xmss,
            log_inv_rate,
            use_ef,
            verify_ef_bytes,
        );
        return;
    }

    let concurrent_workers: usize = std::env::var("CONCURRENT_LEAVES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| matches!(n, 2 | 4 | 8))
        .unwrap_or_else(|| {
            if std::env::var("CCD_PARALLEL").ok().as_deref() == Some("1") {
                2
            } else {
                0
            }
        });
    let concurrent_2ccd = concurrent_workers >= 2;
    let only = std::env::var("ONLY").ok();

    let total_signers = if do_rec || concurrent_2ccd { 8 * n_xmss } else { n_xmss };
    let all_signers = signers_cache::get_signers::<ExperimentalProver>(total_signers);
    let leaf0 = all_signers[..n_xmss].to_vec();

    if concurrent_2ccd && only.as_deref() == Some("turbo") {
        println!(
            "=== {concurrent_workers}-WORKER CCD CONCURRENT {total_signers}-sig TREE (8 leaves + 8->1 rec, rate=1/{}, phys_only={phys_only}) ===",
            1usize << log_inv_rate
        );
        let (children, leaves_wall_ms, combined_rss, worker_ms, _specs) = prove_8_leaves_concurrent(
            &all_signers,
            n_xmss,
            log_inv_rate,
            concurrent_workers,
            phys_only,
            |chunk| AggregateClaims {
                lean_xmss: claims_for_xmss_chunk(chunk),
                lean_sphincs: Vec::new(),
                da_commitment: None,
            },
        )
        .expect("CCD domains required for ONLY=turbo CONCURRENT_LEAVES");
        let min_w = worker_ms.iter().copied().fold(f64::INFINITY, f64::min);
        let max_w = worker_ms.iter().copied().fold(0.0f64, f64::max);
        println!(
            "  [PASS] All 8 concurrent leaves verified Ok! workers={concurrent_workers} (min={min_w:.1} ms, max={max_w:.1} ms) | 8-leaf wall={leaves_wall_ms:.1} ms ({:.1} sigs/s) | Combined PeakRSS={combined_rss:.2} GiB",
            total_signers as f64 / (leaves_wall_ms * 1e-3),
        );
        // Warmup + measure 8->1 recursion across all physical cores in parent
        let (rc0, rp0, _) =
            aggregate::<TurboLeanVmProver>(&children, vec![], vec![], None, OutputClaims::All, log_inv_rate)
                .expect("TURBO rec warmup");
        assert!(rp0.verify(&rc0), "2-CCD 8->1 rec verifies");
        let mut rec_sum = 0.0;
        let mut last_rec = None;
        for _ in 0..repeat {
            let t = Instant::now();
            let (rc, rp, _) =
                aggregate::<TurboLeanVmProver>(&children, vec![], vec![], None, OutputClaims::All, log_inv_rate)
                    .expect("TURBO rec");
            rec_sum += t.elapsed().as_secs_f64() * 1e3;
            last_rec = Some((rc, rp));
        }
        if let Some((rc, rp)) = last_rec {
            assert!(rp.verify(&rc), "2-CCD warm 8->1 rec verifies");
        }
        let rec_ms = rec_sum / repeat as f64;
        let tree_ms = leaves_wall_ms + rec_ms;
        println!(
            "  2-CCD 8->1 Rec warm({repeat}): {rec_ms:.1} ms | proof={} B",
            rp0.to_bytes().len()
        );
        print_bd();
        println!(
            "  2-CCD FULL {total_signers}-sig TREE = {:.3} s ({:.1} sigs/s) | Combined Workers PeakRSS={combined_rss:.2} GiB | Parent Rec PeakRSS={:.2} GiB",
            tree_ms * 1e-3,
            total_signers as f64 / (tree_ms * 1e-3),
            peak_rss_gib(),
        );
        return;
    }

    if only.as_deref() == Some("ef") {
        let t = Instant::now();
        let (claims, proof, stats) =
            aggregate::<ExperimentalProver>(&[], leaf0.clone(), vec![], None, OutputClaims::All, log_inv_rate)
                .expect("EF aggregate");
        let cold_ms = t.elapsed().as_secs_f64() * 1e3;
        assert!(proof.verify(&claims), "EF leaf verifies");
        span_prof::reset();
        let mut warm = 0.0;
        let mut samples = Vec::with_capacity(repeat);
        let mut last = None;
        for _ in 0..repeat {
            let t = Instant::now();
            let (c, p, _) = aggregate::<ExperimentalProver>(&[], leaf0.clone(), vec![], None, OutputClaims::All, log_inv_rate)
                .expect("EF aggregate");
            let ms = t.elapsed().as_secs_f64() * 1e3;
            warm += ms;
            samples.push(ms);
            span_prof::total(ms);
            last = Some((c, p));
        }
        print_samples("EF-ONLY", &samples);
        span_prof::phases_report();
        if let Some((c, p)) = last {
            assert!(p.verify(&c), "EF warm leaf verifies");
        }
        let warm_ms = warm / repeat as f64;
        span_prof::report("ef", repeat as f64);
        println!(
            "EF-ONLY    (xmss={n_xmss}, rate=1/{}): cold={cold_ms:6.1} ms | warm({repeat})={warm_ms:6.1} ms ({:.1} sigs/s) | proof={} B | cycles={} | PeakRSS={:.2} GiB",
            1usize << log_inv_rate,
            n_xmss as f64 / (warm_ms * 1e-3),
            proof.to_bytes().len(),
            stats.cycles,
            peak_rss_gib(),
        );
        return;
    }

    if only.as_deref() == Some("turbo") {
        let t = Instant::now();
        let (claims, proof, stats) =
            aggregate::<TurboLeanVmProver>(&[], leaf0.clone(), vec![], None, OutputClaims::All, log_inv_rate)
                .expect("TURBO aggregate");
        let cold_ms = t.elapsed().as_secs_f64() * 1e3;
        assert!(proof.verify(&claims), "TURBO leaf verifies");
        span_prof::reset();
        let mut warm = 0.0;
        let mut samples = Vec::with_capacity(repeat);
        let mut last = None;
        for _ in 0..repeat {
            let t = Instant::now();
            let (c, p, _) = aggregate::<TurboLeanVmProver>(&[], leaf0.clone(), vec![], None, OutputClaims::All, log_inv_rate)
                .expect("TURBO aggregate");
            let ms = t.elapsed().as_secs_f64() * 1e3;
            warm += ms;
            samples.push(ms);
            span_prof::phases(ms, &last_vm_breakdown());
            last = Some((c, p));
        }
        print_samples("TURBO-ONLY", &samples);
        span_prof::phases_report();
        if let Some((c, p)) = last {
            assert!(p.verify(&c), "TURBO warm workspace-reused leaf verifies");
        }
        let warm_ms = warm / repeat as f64;
        span_prof::report("turbo", repeat as f64);
        println!(
            "TURBO-ONLY (xmss={n_xmss}, rate=1/{}): cold={cold_ms:6.1} ms | warm({repeat})={warm_ms:6.1} ms ({:.1} sigs/s) | proof={} B | cycles={} | PeakRSS={:.2} GiB",
            1usize << log_inv_rate,
            n_xmss as f64 / (warm_ms * 1e-3),
            proof.to_bytes().len(),
            stats.cycles,
            peak_rss_gib(),
        );
        print_bd();
        return;
    }

    // Paired byte-exact verification + warm comparison
    let t_ef0 = Instant::now();
    let (ef_claims, ef_proof, _ef_stats) =
        aggregate::<ExperimentalProver>(&[], leaf0.clone(), vec![], None, OutputClaims::All, log_inv_rate)
            .expect("EF aggregate");
    let ef_cold = t_ef0.elapsed().as_secs_f64() * 1e3;

    let t_tb0 = Instant::now();
    let (tb_claims, tb_proof, _tb_stats) =
        aggregate::<TurboLeanVmProver>(&[], leaf0.clone(), vec![], None, OutputClaims::All, log_inv_rate)
            .expect("TURBO aggregate");
    let tb_cold = t_tb0.elapsed().as_secs_f64() * 1e3;

    assert!(ef_proof.verify(&ef_claims), "EF leaf verifies");
    assert!(tb_proof.verify(&tb_claims), "TURBO leaf verifies");
    let ef_b = ef_proof.to_bytes();
    let tb_b = tb_proof.to_bytes();
    assert_eq!(ef_b.len(), tb_b.len(), "XMSS leaf proof length mismatch");
    let diff = ef_b.iter().zip(&tb_b).position(|(a, b)| a != b);
    assert!(diff.is_none(), "XMSS leaf byte mismatch at byte {}", diff.unwrap());
    println!(
        "  [PASS] XMSS leaf (n={n_xmss}, rate=1/{}): verified Ok, {} bytes, 0 byte differences!",
        1usize << log_inv_rate,
        tb_b.len()
    );
    println!(
        "  COLD paired: EF={ef_cold:6.1} ms ({:.1} sigs/s) | TURBO={tb_cold:6.1} ms ({:.1} sigs/s) ({:.2}x)",
        n_xmss as f64 / (ef_cold * 1e-3),
        n_xmss as f64 / (tb_cold * 1e-3),
        ef_cold / tb_cold,
    );

    let (mut ef_sum, mut tb_sum) = (0.0, 0.0);
    let (mut ef_s, mut tb_s) = (Vec::with_capacity(repeat), Vec::with_capacity(repeat));
    let (mut last_ef, mut last_tb) = (None, None);
    for _ in 0..repeat {
        let t = Instant::now();
        let (ec, ep, _) = aggregate::<ExperimentalProver>(&[], leaf0.clone(), vec![], None, OutputClaims::All, log_inv_rate)
            .expect("EF");
        let ms = t.elapsed().as_secs_f64() * 1e3;
        ef_sum += ms;
        ef_s.push(ms);
        last_ef = Some((ec, ep));

        let t = Instant::now();
        let (tc, tp, _) = aggregate::<TurboLeanVmProver>(&[], leaf0.clone(), vec![], None, OutputClaims::All, log_inv_rate)
            .expect("TURBO");
        let ms = t.elapsed().as_secs_f64() * 1e3;
        tb_sum += ms;
        tb_s.push(ms);
        last_tb = Some((tc, tp));
    }
    print_samples("LEAF EF", &ef_s);
    print_samples("LEAF TURBO", &tb_s);
    if let (Some((ec, ep)), Some((tc, tp))) = (last_ef, last_tb) {
        assert!(ep.verify(&ec) && tp.verify(&tc), "warm paired XMSS leaves verify");
        assert_eq!(ep.to_bytes(), tp.to_bytes(), "warm paired XMSS leaf 0 byte differences");
    }
    let (ef_m, tb_m) = (ef_sum / repeat as f64, tb_sum / repeat as f64);
    println!(
        "  WARM ({repeat}x): EF={ef_m:6.1} ms ({:.1} sigs/s) | TURBO={tb_m:6.1} ms ({:.1} sigs/s) ({:.2}x)",
        n_xmss as f64 / (ef_m * 1e-3),
        n_xmss as f64 / (tb_m * 1e-3),
        ef_m / tb_m,
    );
    print_bd();

    if do_rec || concurrent_2ccd {
        println!(
            "\n=== Building 8 leaves ({total_signers} sigs) for 8->1 recursion (rate=1/{}, mode={}) ===",
            1usize << log_inv_rate,
            if concurrent_2ccd { "2-CCD concurrent" } else { "sequential" },
        );
        let (children, leaf_total_ms, concurrent_rss) = if concurrent_2ccd {
            if let Some((kids, wall_ms, comb_rss, worker_ms, _specs)) = prove_8_leaves_concurrent(
                &all_signers,
                n_xmss,
                log_inv_rate,
                concurrent_workers,
                phys_only,
                |chunk| AggregateClaims {
                    lean_xmss: claims_for_xmss_chunk(chunk),
                    lean_sphincs: Vec::new(),
                    da_commitment: None,
                },
            ) {
                // Verify 0 byte differences on concurrent leaf 0 (worker 0) against paired EF leaf 0,
                // AND verify concurrent leaf 1 (worker 1) byte-for-byte against EF leaf 1!
                assert_eq!(
                    kids[0].1.to_bytes(),
                    ef_b,
                    "concurrent worker 0 leaf 0 must be 0-byte-diff vs EF!"
                );
                let (ef1_c, ef1_p, _) = aggregate::<ExperimentalProver>(
                    &[],
                    all_signers[n_xmss..2 * n_xmss].to_vec(),
                    vec![],
                    None,
                    OutputClaims::All,
                    log_inv_rate,
                )
                .expect("EF leaf 1");
                assert!(ef1_p.verify(&ef1_c));
                assert_eq!(
                    kids[1].1.to_bytes(),
                    ef1_p.to_bytes(),
                    "concurrent worker 1 leaf 1 must be 0-byte-diff vs EF!"
                );
                let min_w = worker_ms.iter().copied().fold(f64::INFINITY, f64::min);
                let max_w = worker_ms.iter().copied().fold(0.0f64, f64::max);
                println!(
                    "  [PASS] {concurrent_workers}-worker CCD concurrent leaves: all 8 verify Ok (leaf 0 & 1: 0 byte diffs vs EF), workers=[{min_w:.1}..{max_w:.1} ms] | 8-leaf wall={wall_ms:.1} ms ({:.1} sigs/s) | Combined PeakRSS={comb_rss:.2} GiB",
                    total_signers as f64 / (wall_ms * 1e-3),
                );
                (kids, wall_ms, Some(comb_rss))
            } else {
                let mut kids = Vec::with_capacity(8);
                let mut ms = 0.0;
                for i in 0..8 {
                    let chunk = all_signers[i * n_xmss..(i + 1) * n_xmss].to_vec();
                    let t = Instant::now();
                    let (c, p, _) =
                        aggregate::<TurboLeanVmProver>(&[], chunk, vec![], None, OutputClaims::All, log_inv_rate)
                            .expect("leaf");
                    ms += t.elapsed().as_secs_f64() * 1e3;
                    kids.push((c, p));
                }
                (kids, ms, None)
            }
        } else {
            let mut kids = Vec::with_capacity(8);
            let mut ms = 0.0;
            for i in 0..8 {
                let chunk = all_signers[i * n_xmss..(i + 1) * n_xmss].to_vec();
                let t = Instant::now();
                let (c, p, _) =
                    aggregate::<TurboLeanVmProver>(&[], chunk, vec![], None, OutputClaims::All, log_inv_rate)
                        .expect("leaf");
                ms += t.elapsed().as_secs_f64() * 1e3;
                kids.push((c, p));
            }
            (kids, ms, None)
        };
        let _ = concurrent_rss;

        let t = Instant::now();
        let (rc_ef, rp_ef, _) =
            aggregate::<ExperimentalProver>(&children, vec![], vec![], None, OutputClaims::All, log_inv_rate)
                .expect("EF rec");
        let rec_ef0 = t.elapsed().as_secs_f64() * 1e3;

        let t = Instant::now();
        let (rc_tb, rp_tb, _) =
            aggregate::<TurboLeanVmProver>(&children, vec![], vec![], None, OutputClaims::All, log_inv_rate)
                .expect("TURBO rec");
        let rec_tb0 = t.elapsed().as_secs_f64() * 1e3;

        assert!(rp_ef.verify(&rc_ef), "EF 8->1 recursion verifies");
        assert!(rp_tb.verify(&rc_tb), "TURBO 8->1 recursion verifies");
        assert_eq!(rp_ef.to_bytes(), rp_tb.to_bytes(), "8->1 recursion 0 byte differences");
        println!(
            "  [PASS] 8->1 Recursion ({total_signers} sigs, rate=1/{}): verified Ok, {} bytes, 0 byte differences!",
            1usize << log_inv_rate,
            rp_tb.to_bytes().len()
        );
        println!(
            "  8->1 Rec (warmup): EF={rec_ef0:.1} ms | TURBO={rec_tb0:.1} ms ({:.2}x)",
            rec_ef0 / rec_tb0
        );

        let (mut r_ef, mut r_tb) = (0.0, 0.0);
        let (mut r_ef_s, mut r_tb_s) = (Vec::with_capacity(repeat), Vec::with_capacity(repeat));
        let (mut last_rec_ef, mut last_rec_tb) = (None, None);
        for _ in 0..repeat {
            // `SPAN_PROF=1`: each prover's span totals, over every warm recursion.
            span_prof::resume("rec-ef");
            let t = Instant::now();
            let (ec, ep, _) = aggregate::<ExperimentalProver>(&children, vec![], vec![], None, OutputClaims::All, log_inv_rate)
                .expect("EF rec");
            let ms = t.elapsed().as_secs_f64() * 1e3;
            r_ef += ms;
            r_ef_s.push(ms);
            last_rec_ef = Some((ec, ep));

            span_prof::resume("rec-turbo");
            let t = Instant::now();
            let (tc, tp, _) = aggregate::<TurboLeanVmProver>(&children, vec![], vec![], None, OutputClaims::All, log_inv_rate)
                .expect("TURBO rec");
            let ms = t.elapsed().as_secs_f64() * 1e3;
            r_tb += ms;
            r_tb_s.push(ms);
            last_rec_tb = Some((tc, tp));
            span_prof::resume("");
        }
        span_prof::report_tagged(repeat as f64);
        print_samples("REC EF", &r_ef_s);
        print_samples("REC TURBO", &r_tb_s);
        if let (Some((ec, ep)), Some((tc, tp))) = (last_rec_ef, last_rec_tb) {
            assert!(ep.verify(&ec) && tp.verify(&tc), "warm paired 8->1 recursion verifies");
            assert_eq!(ep.to_bytes(), tp.to_bytes(), "warm paired 8->1 recursion 0 byte differences");
        }
        let (r_ef_m, r_tb_m) = (r_ef / repeat as f64, r_tb / repeat as f64);
        let full_11200_ms = leaf_total_ms + r_tb_m;
        let est_ef_11200_ms = 8.0 * ef_m + r_ef_m;
        let est_tb_11200_ms = 8.0 * tb_m + r_tb_m;
        println!(
            "  8->1 Rec WARM ({repeat}x): EF={r_ef_m:.1} ms | TURBO={r_tb_m:.1} ms ({:.2}x)",
            r_ef_m / r_tb_m
        );
        print_bd();
        println!(
            "  FULL {total_signers}-sig tree (8 measured Turbo leaves {:.1} ms + 1 warm Turbo rec {:.1} ms) = {:.3} s ({:.1} sigs/s)",
            leaf_total_ms,
            r_tb_m,
            full_11200_ms * 1e-3,
            total_signers as f64 / (full_11200_ms * 1e-3),
        );
        println!(
            "  APPLES-TO-APPLES {total_signers}-sig warm tree (8x warm leaf + 1x warm rec): EF={:.3} s ({:.1} sigs/s) | TURBO={:.3} s ({:.1} sigs/s) ({:.2}x)",
            est_ef_11200_ms * 1e-3,
            total_signers as f64 / (est_ef_11200_ms * 1e-3),
            est_tb_11200_ms * 1e-3,
            total_signers as f64 / (est_tb_11200_ms * 1e-3),
            est_ef_11200_ms / est_tb_11200_ms,
        );
    }
}
