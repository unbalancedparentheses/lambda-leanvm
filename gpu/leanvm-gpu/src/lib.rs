//! Standalone portable `wgpu` GPU prover kernels for EF `leanVM` `keccak_gkr` + PCS Commit.
//!
//! Zero dependencies on `repos/leanVM` — compiles and benchmarks standalone on any Vulkan / CUDA / Metal / DX12 GPU.

pub mod cpu_ref;
pub mod field;
pub mod gpu;
pub mod pcs_cpu;
pub mod pipeline;
pub mod power;
pub mod rmfe;
pub mod skip_cpu;
pub mod witness_cpu;
