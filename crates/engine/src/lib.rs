//! GPU decode engine for Qwen4-35B-A3B (`qwen4exp`, UD-IQ4_XS) on the RX 7900 XTX.
//!
//! Kernel contract (TODO 4.4, details in `kernels/README.md`): every GPU kernel family has
//! - a `#[repr(C)]` argument struct that mirrors the shader's push-constant block byte for byte
//!   (device addresses + scalars, ≤ 256 B, no descriptors),
//! - a `record` function that appends its dispatch(es) to a [`gpu::Recorder`] (no host sync),
//! - a CPU reference function in plain f64/f32 built on the bit-exact `quant` dequantisers,
//! - an `#[ignore]`d GPU test that compares both on real model weights with a stated tolerance.

pub mod attn;
pub mod decode;
pub mod gdn;
pub mod gemm;
pub mod hc;
pub mod lora;
pub mod matvec;
pub mod minicpm;
pub mod minicpm_dspark;
pub mod minicpm_spec;
pub mod minicpmv_img;
pub mod moe;
pub mod ple;
pub mod sample;
pub mod spec;
pub mod vit;
pub mod vit47;
pub mod weights;
