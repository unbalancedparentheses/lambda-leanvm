//! Emit `#[cfg(turbo_avx512)]` when targeting x86-64 with AVX-512F + AVX-512BW + GFNI + VPCLMULQDQ, and
//! `#[cfg(turbo_neon)]` when targeting AArch64 with AES (`PMULL`) + SHA3 (`EOR3`/`BCAX`/`XAR`), and
//! `#[cfg(turbo_avx2)]` on x86-64 with AVX2 + PCLMULQDQ but not the AVX-512 set (Haswell and later, Zen 1 and later;
//! the 256-bit VPCLMULQDQ of Zen 3 and Alder Lake is used where present), plus `#[cfg(turbo_avx2_gfni)]` where it
//! also has GFNI (Alder Lake and later Intel cores).
fn main() {
    println!("cargo::rustc-check-cfg=cfg(turbo_avx512)");
    println!("cargo::rustc-check-cfg=cfg(turbo_neon)");
    println!("cargo::rustc-check-cfg=cfg(turbo_avx2)");
    println!("cargo::rustc-check-cfg=cfg(turbo_avx2_gfni)");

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
    } else if arch == "x86_64" && has("avx2") && has("pclmulqdq") {
        println!("cargo::rustc-cfg=turbo_avx2");
        // With GFNI as well (Intel Alder Lake and later), the Keccak GKR kernels and the K=3 witness compile too.
        if has("gfni") {
            println!("cargo::rustc-cfg=turbo_avx2_gfni");
        }
    }

    if arch == "aarch64" && has("aes") && has("sha3") {
        println!("cargo::rustc-cfg=turbo_neon");
    }
}
