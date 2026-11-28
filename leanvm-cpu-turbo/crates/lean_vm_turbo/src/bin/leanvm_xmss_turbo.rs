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

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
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

/// Dynamically detect distinct L3 cache (CCD) CPU domains on Linux from
/// `/sys/devices/system/cpu/cpu*/cache/index3/shared_cpu_list`.
#[cfg(target_os = "linux")]
fn detect_ccd_cpu_lists() -> Vec<(String, Vec<usize>)> {
    let mut domains: Vec<(String, Vec<usize>)> = Vec::new();
    let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") else {
        return domains;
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
}

#[cfg(not(target_os = "linux"))]
fn detect_ccd_cpu_lists() -> Vec<(String, Vec<usize>)> {
    Vec::new()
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

/// Worker entry point when invoked with `CCD_WORKER=<idx>` by the 2-CCD coordinator.
fn run_ccd_worker(ccd_idx: usize) {
    let cpu_spec = std::env::var("CCD_CPUS").expect("CCD_CPUS");
    let cpus = parse_cpu_list(&cpu_spec);
    pin_process_to_cpus(&cpus).expect("pin CCD worker");

    // Initialize pool AFTER sched_setaffinity so `experimental_parallel` confines workers to this CCD!
    TurboLeanVmProver::init();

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

    // Pre-warm CCD-local VmWorkspace THP buffers once on this worker's first leaf (outside timed window).
    if let Some(&first_leaf) = leaves.first() {
        let chunk = all_signers[first_leaf * n_xmss..(first_leaf + 1) * n_xmss].to_vec();
        let (c, p, _) = aggregate::<TurboLeanVmProver>(&[], chunk, vec![], None, OutputClaims::All, log_inv_rate)
            .expect("CCD worker warmup");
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
        let (_, proof, _) = aggregate::<TurboLeanVmProver>(&[], chunk, vec![], None, OutputClaims::All, log_inv_rate)
            .expect("CCD worker leaf");
        let path = out_dir.join(format!("leaf_{leaf_idx}.bin"));
        std::fs::write(&path, proof.to_bytes()).expect("write leaf proof");
    }
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!("DONE {wall_ms:.3} {:.4}", peak_rss_gib());
    let _ = std::io::stdout().flush();
}

/// Build `AggregateClaims` matching `aggregation::aggregate(..., OutputClaims::All)` for a raw leanXMSS chunk.
fn claims_for_xmss_chunk<K: Ord + Copy, S>(chunk: &[(K, [u8; 32], S)]) -> Vec<(K, [u8; 32])> {
    let mut out: Vec<(K, [u8; 32])> = chunk.iter().map(|(pk, msg, _)| (*pk, *msg)).collect();
    out.sort();
    out.dedup();
    out
}

/// Prove 8 leaves concurrently across 2 L3 CCDs (`CCD0` = leaves `0,2,4,6`, `CCD1` = leaves `1,3,5,7`),
/// returning `(children, wall_ms, combined_peak_rss_gib, ccd0_ms, ccd1_ms, ccd_specs)`.
fn prove_8_leaves_2ccd<K: Ord + Copy, S>(
    all_signers: &[(K, [u8; 32], S)],
    n_xmss: usize,
    log_inv_rate: usize,
    build_claims: impl Fn(&[(K, [u8; 32], S)]) -> AggregateClaims,
) -> Option<(Vec<(AggregateClaims, AggregateProof)>, f64, f64, f64, f64, [String; 2])> {
    let domains = detect_ccd_cpu_lists();
    if domains.len() < 2 {
        println!(
            "  [2-CCD] Only {} L3 domain(s) detected; falling back to sequential leaf proving.",
            domains.len()
        );
        return None;
    }
    let exe = std::env::current_exe().expect("current_exe");
    let pid = std::process::id();
    let out_dir = std::env::temp_dir().join(format!("leanvm_2ccd_{pid}_{log_inv_rate}"));
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).expect("create 2-CCD temp dir");

    let specs = [domains[0].0.clone(), domains[1].0.clone()];
    let leaf_lists = ["0,2,4,6", "1,3,5,7"];

    let mut children_procs = Vec::with_capacity(2);
    for ccd in 0..2 {
        let proc = Command::new(&exe)
            .env("CCD_WORKER", ccd.to_string())
            .env("CCD_CPUS", &specs[ccd])
            .env("CCD_LEAVES", leaf_lists[ccd])
            .env("CCD_OUT_DIR", &out_dir)
            .env("XMSS", n_xmss.to_string())
            .env("RATE", log_inv_rate.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn CCD worker");
        children_procs.push(proc);
    }

    let mut stdins = Vec::with_capacity(2);
    let mut readers = Vec::with_capacity(2);
    for proc in &mut children_procs {
        stdins.push(proc.stdin.take().expect("worker stdin"));
        readers.push(BufReader::new(proc.stdout.take().expect("worker stdout")));
    }

    // Wait for both workers to finish warmup and report READY.
    for (ccd, reader) in readers.iter_mut().enumerate() {
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).expect("read READY");
            assert!(n > 0, "CCD{ccd} worker exited before READY");
            if line.trim() == "READY" {
                break;
            }
        }
    }

    // Release both CCD workers in lockstep!
    let t_wall = Instant::now();
    for stdin in &mut stdins {
        let _ = writeln!(stdin, "GO");
        let _ = stdin.flush();
    }

    let mut ccd_ms = [0.0f64; 2];
    let mut ccd_rss = [0.0f64; 2];
    for (ccd, reader) in readers.iter_mut().enumerate() {
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).expect("read DONE");
            assert!(n > 0, "CCD{ccd} worker exited before DONE");
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("DONE ") {
                let mut parts = rest.split_whitespace();
                ccd_ms[ccd] = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                ccd_rss[ccd] = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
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
        assert!(proof.verify(&claims), "2-CCD concurrent leaf {i} failed verify!");
        children.push((claims, proof));
    }
    let _ = std::fs::remove_dir_all(&out_dir);

    Some((children, wall_ms, ccd_rss[0] + ccd_rss[1], ccd_ms[0], ccd_ms[1], specs))
}

fn peak_rss_gib() -> f64 {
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

fn main() {
    if let Ok(worker_str) = std::env::var("CCD_WORKER") {
        let ccd_idx: usize = worker_str.parse().expect("CCD_WORKER index");
        run_ccd_worker(ccd_idx);
        return;
    }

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
    let concurrent_2ccd = std::env::var("CONCURRENT_LEAVES").ok().as_deref() == Some("2")
        || std::env::var("CCD_PARALLEL").ok().as_deref() == Some("1");
    let only = std::env::var("ONLY").ok();

    let total_signers = if do_rec || concurrent_2ccd { 8 * n_xmss } else { n_xmss };
    let all_signers = signers_cache::get_signers::<ExperimentalProver>(total_signers);
    let leaf0 = all_signers[..n_xmss].to_vec();

    if concurrent_2ccd && only.as_deref() == Some("turbo") {
        println!(
            "=== 2-CCD CONCURRENT {total_signers}-sig TREE (8 leaves + 8->1 rec, rate=1/{}) ===",
            1usize << log_inv_rate
        );
        let (children, leaves_wall_ms, combined_rss, ccd0_ms, ccd1_ms, specs) = prove_8_leaves_2ccd(
            &all_signers,
            n_xmss,
            log_inv_rate,
            |chunk| AggregateClaims {
                lean_xmss: claims_for_xmss_chunk(chunk),
                lean_sphincs: Vec::new(),
                da_commitment: None,
            },
        )
        .expect("2-CCD domains required for ONLY=turbo CONCURRENT_LEAVES=2");
        println!(
            "  [PASS] All 8 concurrent leaves verified Ok! CCD0[{}]={ccd0_ms:.1} ms | CCD1[{}]={ccd1_ms:.1} ms | 8-leaf wall={leaves_wall_ms:.1} ms ({:.1} sigs/s) | Combined PeakRSS={combined_rss:.2} GiB",
            specs[0],
            specs[1],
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
        let mut warm = 0.0;
        let mut last = None;
        for _ in 0..repeat {
            let t = Instant::now();
            let (c, p, _) = aggregate::<ExperimentalProver>(&[], leaf0.clone(), vec![], None, OutputClaims::All, log_inv_rate)
                .expect("EF aggregate");
            warm += t.elapsed().as_secs_f64() * 1e3;
            last = Some((c, p));
        }
        if let Some((c, p)) = last {
            assert!(p.verify(&c), "EF warm leaf verifies");
        }
        let warm_ms = warm / repeat as f64;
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
        let mut warm = 0.0;
        let mut last = None;
        for _ in 0..repeat {
            let t = Instant::now();
            let (c, p, _) = aggregate::<TurboLeanVmProver>(&[], leaf0.clone(), vec![], None, OutputClaims::All, log_inv_rate)
                .expect("TURBO aggregate");
            warm += t.elapsed().as_secs_f64() * 1e3;
            last = Some((c, p));
        }
        if let Some((c, p)) = last {
            assert!(p.verify(&c), "TURBO warm workspace-reused leaf verifies");
        }
        let warm_ms = warm / repeat as f64;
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
    let (mut last_ef, mut last_tb) = (None, None);
    for _ in 0..repeat {
        let t = Instant::now();
        let (ec, ep, _) = aggregate::<ExperimentalProver>(&[], leaf0.clone(), vec![], None, OutputClaims::All, log_inv_rate)
            .expect("EF");
        ef_sum += t.elapsed().as_secs_f64() * 1e3;
        last_ef = Some((ec, ep));

        let t = Instant::now();
        let (tc, tp, _) = aggregate::<TurboLeanVmProver>(&[], leaf0.clone(), vec![], None, OutputClaims::All, log_inv_rate)
            .expect("TURBO");
        tb_sum += t.elapsed().as_secs_f64() * 1e3;
        last_tb = Some((tc, tp));
    }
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
            if let Some((kids, wall_ms, comb_rss, c0, c1, specs)) = prove_8_leaves_2ccd(
                &all_signers,
                n_xmss,
                log_inv_rate,
                |chunk| AggregateClaims {
                    lean_xmss: claims_for_xmss_chunk(chunk),
                    lean_sphincs: Vec::new(),
                    da_commitment: None,
                },
            ) {
                // Verify 0 byte differences on concurrent leaf 0 (CCD0) against paired EF leaf 0,
                // AND verify concurrent leaf 1 (CCD1) byte-for-byte against EF leaf 1!
                assert_eq!(
                    kids[0].1.to_bytes(),
                    ef_b,
                    "2-CCD CCD0 leaf 0 must be 0-byte-diff vs EF!"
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
                    "2-CCD CCD1 leaf 1 must be 0-byte-diff vs EF!"
                );
                println!(
                    "  [PASS] 2-CCD concurrent leaves: all 8 verify Ok, CCD0[{}]={c0:.1} ms (leaf 0: 0 byte diffs vs EF) | CCD1[{}]={c1:.1} ms (leaf 1: 0 byte diffs vs EF) | 8-leaf wall={wall_ms:.1} ms ({:.1} sigs/s) | Combined PeakRSS={comb_rss:.2} GiB",
                    specs[0],
                    specs[1],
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
        let (mut last_rec_ef, mut last_rec_tb) = (None, None);
        for _ in 0..repeat {
            let t = Instant::now();
            let (ec, ep, _) = aggregate::<ExperimentalProver>(&children, vec![], vec![], None, OutputClaims::All, log_inv_rate)
                .expect("EF rec");
            r_ef += t.elapsed().as_secs_f64() * 1e3;
            last_rec_ef = Some((ec, ep));

            let t = Instant::now();
            let (tc, tp, _) = aggregate::<TurboLeanVmProver>(&children, vec![], vec![], None, OutputClaims::All, log_inv_rate)
                .expect("TURBO rec");
            r_tb += t.elapsed().as_secs_f64() * 1e3;
            last_rec_tb = Some((tc, tp));
        }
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
