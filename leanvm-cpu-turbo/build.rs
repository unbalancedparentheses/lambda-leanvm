//! Emit `#[cfg(turbo_avx512)]` when targeting x86-64 with AVX-512F + AVX-512BW + GFNI + VPCLMULQDQ.
fn main() {
    println!("cargo::rustc-check-cfg=cfg(turbo_avx512)");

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
}
