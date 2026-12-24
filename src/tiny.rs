//! A generator for tiny random Llama models in GGUF form.
//!
//! The weights are random, so the text is noise, but the file exercises every code path of the
//! loader, the tokenizer and the forward pass in a fraction of a second and a few hundred
//! kilobytes. Tests use it so that CI needs no download, and `protostar tiny-model` writes one
//! to disk.

use crate::gguf::{Array, DType, Gguf, Value, writer};
use crate::quant::encode;
use crate::sampler::Rng;
use crate::tokenizer::{Tokenizer, TokenizerError};

/// Which tokenizer the file carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vocab {
    /// Byte-level BPE with the GPT-2 pre-tokeniser.
    Bpe,
    /// SentencePiece-style, with byte fallback.
    Spm,
}

/// What to generate.
#[derive(Debug, Clone)]
pub struct Options {
    /// Element type of the weight matrices.
    pub dtype: DType,
    /// Tokenizer flavour.
    pub vocab: Vocab,
    /// Seed of the weights.
    pub seed: u64,
    /// Keep the output projection in its own tensor (otherwise it is tied to the embedding).
    pub separate_output: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { dtype: DType::F32, vocab: Vocab::Bpe, seed: 1, separate_output: true }
    }
}

const N_EMBD: usize = 64;
const N_LAYER: usize = 2;
const N_HEAD: usize = 4;
const N_HEAD_KV: usize = 2;
const N_FF: usize = 128;
const N_CTX: usize = 256;

fn byte_chars() -> Vec<char> {
    let mut out = Vec::with_capacity(256);
    let mut next = 256u32;
    for b in 0..=255u8 {
        if matches!(b, 33..=126 | 161..=172 | 174..=255) {
            out.push(char::from(b));
        } else {
            out.push(char::from_u32(next).unwrap_or('?'));
            next += 1;
        }
    }
    out
}

const WORDS: &[&str] = &[
    "the", "and", "ing", "ion", "er", "in", "on", "at", "en", "es", "or", "an", "re", "he", "it", "is", "to", "of",
    "was", "once", "upon", "time", "little", "girl", "dog", "sun", "day", "happy",
];

/// The tokens, scores, token types and merges for `vocab`.
fn vocab_tables(vocab: Vocab) -> (Vec<String>, Vec<f32>, Vec<i32>, Vec<String>) {
    let (mut tokens, mut scores, mut types, mut merges) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    match vocab {
        Vocab::Bpe => {
            let chars = byte_chars();
            for c in &chars {
                tokens.push(c.to_string());
            }
            let space = chars.get(32).copied().unwrap_or(' ');
            // Merge each word character by character, with and without a leading space.
            let mut seen = std::collections::HashSet::new();
            for w in WORDS {
                for lead in [false, true] {
                    let mut parts: Vec<String> = Vec::new();
                    if lead {
                        parts.push(space.to_string());
                    }
                    parts.extend(w.chars().map(|c| c.to_string()));
                    while parts.len() > 1 {
                        let joined = format!("{}{}", parts[0], parts[1]);
                        let m = format!("{} {}", parts[0], parts[1]);
                        if seen.insert(m.clone()) {
                            merges.push(m);
                            tokens.push(joined.clone());
                        }
                        parts.splice(0..2, [joined]);
                    }
                }
            }
            scores.resize(tokens.len(), 0.0);
            types.resize(tokens.len(), 1);
            for s in ["<|im_start|>", "<|im_end|>"] {
                tokens.push(s.to_owned());
                scores.push(0.0);
                types.push(3);
            }
        }
        Vocab::Spm => {
            for s in ["<unk>", "<s>", "</s>"] {
                tokens.push(s.to_owned());
                types.push(if s == "<unk>" { 2 } else { 3 });
            }
            for b in 0..=255u32 {
                tokens.push(format!("<0x{b:02X}>"));
                types.push(6);
            }
            for c in ('a'..='z').chain(['\u{2581}', '.', ',', '!', '\'']) {
                tokens.push(c.to_string());
                types.push(1);
            }
            for w in WORDS {
                let mut s = String::from('\u{2581}');
                s.push_str(w);
                for k in 2..=s.chars().count() {
                    tokens.push(s.chars().take(k).collect());
                    types.push(1);
                }
            }
            // Longer pieces score higher, so they are merged first.
            let mut seen = std::collections::HashSet::new();
            let (t2, ty2): (Vec<_>, Vec<_>) =
                tokens.into_iter().zip(types).filter(|(t, _)| seen.insert(t.clone())).unzip();
            tokens = t2;
            types = ty2;
            scores = tokens
                .iter()
                .map(|t| if t.starts_with('<') && t.len() > 1 { 0.0 } else { t.chars().count() as f32 })
                .collect();
        }
    }
    (tokens, scores, types, merges)
}

fn tensor(name: &str, dims: &[usize], dtype: DType, rng: &mut Rng, std: f32, offset: f32) -> writer::Tensor {
    let n: usize = dims.iter().product();
    // Sum of four uniforms: close enough to a bell curve for random weights.
    let values: Vec<f32> = (0..n)
        .map(|_| ((rng.uniform() + rng.uniform() + rng.uniform() + rng.uniform() - 2.0) * 1.7 * std) + offset)
        .collect();
    writer::Tensor {
        name: name.to_owned(),
        dims: dims.iter().map(|&d| d as u64).collect(),
        dtype,
        data: encode(dtype, &values).unwrap_or_default(),
    }
}

/// Builds the bytes of a tiny model file.
pub fn build(o: &Options) -> Vec<u8> {
    let (tokens, scores, types, merges) = vocab_tables(o.vocab);
    let n_vocab = tokens.len();
    let s = |k: &str, v: &str| (k.to_owned(), Value::Str(v.to_owned()));
    let u = |k: &str, v: usize| (k.to_owned(), Value::U32(v as u32));
    let mut meta = vec![
        s("general.architecture", "llama"),
        s("general.name", "protostar-tiny"),
        ("general.quantization_version".to_owned(), Value::U32(2)),
        u("llama.context_length", N_CTX),
        u("llama.embedding_length", N_EMBD),
        u("llama.block_count", N_LAYER),
        u("llama.feed_forward_length", N_FF),
        u("llama.attention.head_count", N_HEAD),
        u("llama.attention.head_count_kv", N_HEAD_KV),
        u("llama.rope.dimension_count", N_EMBD / N_HEAD),
        ("llama.attention.layer_norm_rms_epsilon".to_owned(), Value::F32(1e-5)),
        ("llama.rope.freq_base".to_owned(), Value::F32(10_000.0)),
    ];
    let bos_eos = match o.vocab {
        Vocab::Bpe => {
            meta.push(s("tokenizer.ggml.model", "gpt2"));
            meta.push(s("tokenizer.ggml.pre", "gpt-2"));
            (None, (n_vocab - 1) as u32)
        }
        Vocab::Spm => {
            meta.push(s("tokenizer.ggml.model", "llama"));
            (Some(1u32), 2u32)
        }
    };
    meta.push(("tokenizer.ggml.tokens".to_owned(), Value::Array(Array::Str(tokens))));
    meta.push(("tokenizer.ggml.scores".to_owned(), Value::Array(Array::F32(scores))));
    meta.push(("tokenizer.ggml.token_type".to_owned(), Value::Array(Array::I32(types))));
    if o.vocab == Vocab::Bpe {
        meta.push(("tokenizer.ggml.merges".to_owned(), Value::Array(Array::Str(merges))));
    }
    if let Some(b) = bos_eos.0 {
        meta.push(("tokenizer.ggml.bos_token_id".to_owned(), Value::U32(b)));
    }
    meta.push(("tokenizer.ggml.eos_token_id".to_owned(), Value::U32(bos_eos.1)));

    let mut rng = Rng::new(o.seed);
    let kv = N_HEAD_KV * (N_EMBD / N_HEAD);
    let d = o.dtype;
    // `llama.cpp` does not quantise every tensor of a Q4_0 file to Q4_0: the embedding stays at
    // 8 bits and the feed-forward output projections use Q4_1. Do the same, so that files made
    // here have the mixed layout real ones have.
    let (embd_type, down_type) = if d == DType::Q4_0 { (DType::Q8_0, DType::Q4_1) } else { (d, d) };
    let mut t = vec![tensor("token_embd.weight", &[N_EMBD, n_vocab], embd_type, &mut rng, 0.1, 0.0)];
    t.push(tensor("output_norm.weight", &[N_EMBD], DType::F32, &mut rng, 0.05, 1.0));
    if o.separate_output {
        t.push(tensor("output.weight", &[N_EMBD, n_vocab], embd_type, &mut rng, 0.1, 0.0));
    }
    for i in 0..N_LAYER {
        let p = |n: &str| format!("blk.{i}.{n}.weight");
        t.push(tensor(&p("attn_norm"), &[N_EMBD], DType::F32, &mut rng, 0.05, 1.0));
        t.push(tensor(&p("attn_q"), &[N_EMBD, N_EMBD], d, &mut rng, 0.12, 0.0));
        t.push(tensor(&p("attn_k"), &[N_EMBD, kv], d, &mut rng, 0.12, 0.0));
        t.push(tensor(&p("attn_v"), &[N_EMBD, kv], d, &mut rng, 0.12, 0.0));
        t.push(tensor(&p("attn_output"), &[N_EMBD, N_EMBD], d, &mut rng, 0.12, 0.0));
        t.push(tensor(&p("ffn_norm"), &[N_EMBD], DType::F32, &mut rng, 0.05, 1.0));
        t.push(tensor(&p("ffn_gate"), &[N_EMBD, N_FF], d, &mut rng, 0.1, 0.0));
        t.push(tensor(&p("ffn_up"), &[N_EMBD, N_FF], d, &mut rng, 0.1, 0.0));
        t.push(tensor(&p("ffn_down"), &[N_FF, N_EMBD], down_type, &mut rng, 0.1, 0.0));
    }
    writer::build(&meta, &t)
}

/// The tokenizer of a tiny model.
pub fn tokenizer(o: &Options) -> Result<Tokenizer, TokenizerError> {
    let g = Gguf::from_vec(build(o)).map_err(|e| TokenizerError(e.to_string()))?;
    Tokenizer::from_gguf(&g)
}
