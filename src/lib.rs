//! protostar: a small CPU inference engine for GGUF Llama-family models.
#![deny(clippy::unwrap_used, clippy::expect_used)]

pub mod gguf;
pub mod kernels;
pub mod mmap;
pub mod quant;
pub mod tokenizer;
