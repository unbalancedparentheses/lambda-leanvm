//! The instruction sets this build was compiled for, checked against the running CPU.
//!
//! Turbo, like EF's experimental prover, picks its code path when it is compiled (`build.rs`, `-C target-cpu`), so
//! a binary built for one CPU dies with `SIGILL` on a CPU without those instructions. [`require_compiled_features`]
//! says which instruction is missing instead. Call it before any optimized code runs.

/// The compile-time features of this build that the running CPU lacks.
pub fn missing_features() -> Vec<&'static str> {
    #[allow(unused_mut)]
    let mut missing = Vec::new();
    #[cfg(target_arch = "x86_64")]
    macro_rules! check {
        ($($f:tt),* $(,)?) => {
            $(
                if cfg!(target_feature = $f) && !std::arch::is_x86_feature_detected!($f) {
                    missing.push($f);
                }
            )*
        };
    }
    #[cfg(target_arch = "x86_64")]
    check!(
        "sse4.2", "popcnt", "avx", "avx2", "fma", "bmi1", "bmi2", "lzcnt", "movbe", "adx", "aes", "pclmulqdq", "sha",
        "vpclmulqdq", "gfni", "vaes", "avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512cd", "avx512vbmi",
        "avx512vbmi2", "avx512ifma", "avx512vpopcntdq", "avx512bitalg", "avx512vnni",
    );
    #[cfg(target_arch = "aarch64")]
    macro_rules! check {
        ($($f:tt),* $(,)?) => {
            $(
                if cfg!(target_feature = $f) && !std::arch::is_aarch64_feature_detected!($f) {
                    missing.push($f);
                }
            )*
        };
    }
    #[cfg(target_arch = "aarch64")]
    check!("neon", "aes", "sha2", "sha3");
    missing
}

/// Panics with the missing instruction sets when this build cannot run on this CPU.
pub fn require_compiled_features() {
    let missing = missing_features();
    assert!(
        missing.is_empty(),
        "this Turbo build needs CPU instructions this CPU lacks: {}. Rebuild for this CPU (e.g. RUSTFLAGS=\"-C target-cpu=native\").",
        missing.join(", ")
    );
}
