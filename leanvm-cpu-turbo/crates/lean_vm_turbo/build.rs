//! Emit `#[cfg(turbo_bus_vertical)]` where Turbo's vectorized Bus GKR (`gkr::vertical`) compiles: AArch64 with AES and
//! SHA3 (over NEON, `turbo_bus_emulated`), or x86-64 with
//! either AVX-512F/BW + VPCLMULQDQ (the real intrinsics) or otherwise AVX2 + PCLMULQDQ, where it runs on the AVX-512 surface
//! over two YMM registers (`leanvm_cpu_turbo::simd512`), marked `#[cfg(turbo_bus_emulated)]`.
fn main() {
    println!("cargo::rustc-check-cfg=cfg(turbo_bus_vertical)");
    println!("cargo::rustc-check-cfg=cfg(turbo_bus_emulated)");

    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let features = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has = |f: &str| features.split(',').any(|x| x == f);

    // Apple Silicon and other AArch64 with AES (`PMULL`) and SHA3 (`EOR3`): the AVX-512 surface over four NEON
    // registers, as `leanvm-cpu-turbo`'s NEON path (`turbo_neon`) builds it.
    if arch == "aarch64" && has("aes") && has("sha3") {
        println!("cargo::rustc-cfg=turbo_bus_vertical");
        println!("cargo::rustc-cfg=turbo_bus_emulated");
        return;
    }
    if arch != "x86_64" {
        return;
    }
    if has("avx512f") && has("avx512bw") && has("vpclmulqdq") {
        println!("cargo::rustc-cfg=turbo_bus_vertical");
    } else if has("avx2") && has("pclmulqdq") {
        // Including AVX-512 without VPCLMULQDQ (Skylake-SP, Cascade Lake), where `leanvm-cpu-turbo` takes its
        // AVX2 path too.
        println!("cargo::rustc-cfg=turbo_bus_vertical");
        println!("cargo::rustc-cfg=turbo_bus_emulated");
    }
}
