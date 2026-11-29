//! Emit `#[cfg(turbo_avx512)]` when targeting x86-64 with AVX-512F + AVX-512BW + GFNI + VPCLMULQDQ, and
//! `#[cfg(turbo_neon)]` when targeting AArch64 with AES (`PMULL`) + SHA3 (`EOR3`/`BCAX`/`XAR`).
fn main() {
    println!("cargo::rustc-check-cfg=cfg(turbo_avx512)");
    println!("cargo::rustc-check-cfg=cfg(turbo_neon)");

    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let features = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has = |f: &str| features.split(',').any(|x| x == f);

    if arch == "x86_64"
        && has("avx512f")
        && has("avx512bw")
        && has("gfni")
        && has("vpclmulqdq")
    {
        println!("cargo::rustc-cfg=turbo_avx512");
    }

    if arch == "aarch64" && has("aes") && has("sha3") {
        println!("cargo::rustc-cfg=turbo_neon");
    }
}
