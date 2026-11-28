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
//!   - `ONLY=ef|turbo` (isolated single-prover cold/warm + exact `VmHWM` Peak RSS)

use std::time::Instant;

use aggregation::{OutputClaims, aggregate, signers_cache};
use experimental_lean_vm_core::ExperimentalProver;
use isa::Prover;
use lean_vm_turbo::{TurboLeanVmProver, last_vm_breakdown};

#[global_allocator]
static GLOBAL: allocator::Jemalloc = allocator::Jemalloc;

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
    let only = std::env::var("ONLY").ok();

    let total_signers = if do_rec { 8 * n_xmss } else { n_xmss };
    let all_signers = signers_cache::get_signers::<ExperimentalProver>(total_signers);
    let leaf0 = all_signers[..n_xmss].to_vec();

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

    if do_rec {
        println!("\n=== Building 8 leaves ({total_signers} sigs) for 8->1 recursion (rate=1/{}) ===", 1usize << log_inv_rate);
        let mut children = Vec::with_capacity(8);
        let mut leaf_total_ms = 0.0;
        for i in 0..8 {
            let chunk = all_signers[i * n_xmss..(i + 1) * n_xmss].to_vec();
            let t = Instant::now();
            let (c, p, _) =
                aggregate::<TurboLeanVmProver>(&[], chunk, vec![], None, OutputClaims::All, log_inv_rate)
                    .expect("leaf");
            leaf_total_ms += t.elapsed().as_secs_f64() * 1e3;
            children.push((c, p));
        }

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
