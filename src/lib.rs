//! protostar: a small CPU inference engine for GGUF Llama-family models.
#![deny(clippy::unwrap_used, clippy::expect_used)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing))]

pub mod chat;
pub mod generate;
pub mod gguf;
pub mod kernels;
pub mod look;
pub mod mmap;
pub mod model;
pub mod pool;
pub mod quant;
pub mod sampler;
pub mod tiny;
pub mod tokenizer;
