//! The Llama architecture: weights, key-value cache, and the forward pass.
//!
//! One decoder block is
//!
//! ```text
//! x += Wo · attention(rope(Wq · rms(x)), rope(Wk · rms(x)), Wv · rms(x))
//! x += Wd · (silu(Wg · rms(x)) * (Wu · rms(x)))
//! ```
//!
//! and the logits are `Wout · rms(x)` for the last token. The forward pass handles several
//! tokens at once, so that every weight row streamed from memory is used for all of them.
//! Each output element is computed by exactly one thread in a fixed order, so results do not
//! depend on the number of threads.

use crate::gguf::{DType, Gguf, GgufError, TensorInfo};
use crate::kernels::{Choice, Kernels};
use crate::mmap::Bytes;
use crate::pool::Pool;
use crate::quant::{Q8Batch, QK, decode_row};
use crate::tokenizer::{TokenId, Tokenizer, TokenizerError};
use std::fmt;
use std::path::Path;
use std::sync::Arc;

/// Tokens processed per pass while reading a prompt.
pub const BATCH: usize = 64;
/// Largest key-value cache accepted, in bytes.
pub const MAX_KV_BYTES: usize = 4 << 30;

/// Why a model could not be loaded or run.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelError {
    /// The file is not a valid GGUF file.
    Gguf(GgufError),
    /// The vocabulary could not be built.
    Tokenizer(TokenizerError),
    /// The file is valid GGUF but not a model this program can run.
    Invalid(String),
    /// The model needs something that is not implemented.
    Unsupported(String),
    /// A request does not fit the model, for example a token id outside the vocabulary.
    Request(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(e) => e.fmt(f),
            Self::Tokenizer(e) => e.fmt(f),
            Self::Invalid(m) => write!(f, "invalid model: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported model: {m}"),
            Self::Request(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<GgufError> for ModelError {
    fn from(e: GgufError) -> Self {
        Self::Gguf(e)
    }
}
impl From<TokenizerError> for ModelError {
    fn from(e: TokenizerError) -> Self {
        Self::Tokenizer(e)
    }
}

type Result<T> = std::result::Result<T, ModelError>;

fn invalid<T>(m: impl Into<String>) -> Result<T> {
    Err(ModelError::Invalid(m.into()))
}

/// Hyperparameters, read from the metadata and checked.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// Model name from `general.name`, if present.
    pub name: String,
    /// Width of the residual stream.
    pub n_embd: usize,
    /// Number of decoder blocks.
    pub n_layer: usize,
    /// Number of query heads.
    pub n_head: usize,
    /// Number of key/value heads (fewer than `n_head` for grouped-query attention).
    pub n_head_kv: usize,
    /// Width of one head.
    pub head_dim: usize,
    /// Width of the feed-forward layer.
    pub n_ff: usize,
    /// Number of tokens the model can produce.
    pub n_vocab: usize,
    /// Context length the model was trained for.
    pub n_ctx_train: usize,
    /// Epsilon of the RMS norm.
    pub rms_eps: f32,
    /// Base of the rotary frequencies.
    pub rope_base: f32,
    /// Number of dimensions per head that are rotated.
    pub rope_dim: usize,
    /// Linear position scaling (positions are divided by this).
    pub rope_scale: f32,
}

/// A weight matrix: `rows` rows of `cols` elements, borrowed from the file.
#[derive(Debug, Clone)]
pub struct Matrix {
    bytes: Arc<Bytes>,
    offset: usize,
    len: usize,
    /// Element type.
    pub dtype: DType,
    /// Output features.
    pub rows: usize,
    /// Input features.
    pub cols: usize,
    row_bytes: usize,
}

impl Matrix {
    fn row(&self, r: usize) -> &[u8] {
        let start = self.offset + r * self.row_bytes;
        self.bytes.as_slice().get(start..start + self.row_bytes).unwrap_or(&[])
    }

    /// Total bytes of weights.
    pub fn n_bytes(&self) -> usize {
        self.len
    }
}

#[derive(Debug)]
struct Layer {
    attn_norm: Vec<f32>,
    wq: Matrix,
    wk: Matrix,
    wv: Matrix,
    wo: Matrix,
    ffn_norm: Vec<f32>,
    w_gate: Matrix,
    w_up: Matrix,
    w_down: Matrix,
}

/// A loaded model.
#[derive(Debug)]
pub struct Model {
    /// Hyperparameters.
    pub config: Config,
    /// The vocabulary and its encoder.
    pub tokenizer: Tokenizer,
    layers: Vec<Layer>,
    tok_embd: Matrix,
    out_norm: Vec<f32>,
    output: Matrix,
    /// Inverse rotary frequency of each rotated pair, including any per-model factors.
    inv_freq: Vec<f32>,
    uses_q8: bool,
    weight_bytes: usize,
}

fn meta_usize(g: &Gguf, arch: &str, key: &str) -> Result<Option<usize>> {
    match g.get(&format!("{arch}.{key}")) {
        None => Ok(None),
        Some(v) => match v.as_u64().and_then(|v| usize::try_from(v).ok()) {
            Some(v) => Ok(Some(v)),
            None => invalid(format!("{arch}.{key} is not a valid count")),
        },
    }
}

fn need(v: Option<usize>, key: &str, max: usize) -> Result<usize> {
    match v {
        Some(v) if (1..=max).contains(&v) => Ok(v),
        Some(v) => invalid(format!("{key} = {v} is outside 1..={max}")),
        None => invalid(format!("missing {key}")),
    }
}

impl Model {
    /// Maps and loads the model at `path`.
    pub fn open(path: &Path) -> Result<Self> {
        Self::from_gguf(&Gguf::open(path)?)
    }

    /// Builds a model from a parsed file, checking that every tensor exists with the shape the
    /// hyperparameters require.
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
        if arch != "llama" {
            return Err(ModelError::Unsupported(format!("architecture {arch:?}; only \"llama\" is implemented")));
        }
        if meta_usize(g, arch, "expert_count")?.is_some_and(|n| n > 0) {
            return Err(ModelError::Unsupported("mixture-of-experts".into()));
        }
        let tokenizer = Tokenizer::from_gguf(g)?;
        let n_embd = need(meta_usize(g, arch, "embedding_length")?, "llama.embedding_length", 1 << 16)?;
        let n_layer = need(meta_usize(g, arch, "block_count")?, "llama.block_count", 512)?;
        let n_head = need(meta_usize(g, arch, "attention.head_count")?, "llama.attention.head_count", 512)?;
        let n_head_kv = meta_usize(g, arch, "attention.head_count_kv")?.unwrap_or(n_head);
        let n_head_kv = need(Some(n_head_kv), "llama.attention.head_count_kv", n_head)?;
        let n_ff = need(meta_usize(g, arch, "feed_forward_length")?, "llama.feed_forward_length", 1 << 18)?;
        let n_ctx_train = need(meta_usize(g, arch, "context_length")?, "llama.context_length", 1 << 24)?;
        if n_head % n_head_kv != 0 {
            return invalid(format!("{n_head} heads cannot share {n_head_kv} key/value heads evenly"));
        }
        let head_dim = match meta_usize(g, arch, "attention.key_length")? {
            Some(k) => need(Some(k), "llama.attention.key_length", 1024)?,
            None if n_embd % n_head == 0 => n_embd / n_head,
            None => return invalid(format!("embedding length {n_embd} is not a multiple of {n_head} heads")),
        };
        let rope_dim = match meta_usize(g, arch, "rope.dimension_count")? {
            Some(d) => d,
            None => head_dim,
        };
        if rope_dim == 0 || rope_dim % 2 != 0 || rope_dim > head_dim {
            return invalid(format!(
                "rope dimension count {rope_dim} must be even and at most the head size {head_dim}"
            ));
        }
        let float = |key: &str, default: f32| -> Result<f32> {
            match g.get(&format!("{arch}.{key}")) {
                None => Ok(default),
                Some(v) => match v.as_f32() {
                    Some(f) if f.is_finite() => Ok(f),
                    _ => invalid(format!("{arch}.{key} is not a finite number")),
                },
            }
        };
        let rms_eps = float("attention.layer_norm_rms_epsilon", 1e-5)?;
        let rope_base = float("rope.freq_base", 10_000.0)?;
        if rms_eps <= 0.0 || rope_base <= 1.0 {
            return invalid("epsilon and rope base must be positive");
        }
        let rope_scale = match g.get(&format!("{arch}.rope.scaling.type")).and_then(|v| v.as_str()) {
            None | Some("none") => 1.0,
            Some("linear") => float("rope.scaling.factor", 1.0)?,
            Some(other) => return Err(ModelError::Unsupported(format!("rope scaling {other:?}"))),
        };
        if rope_scale < 1.0 {
            return invalid("rope scaling factor below 1");
        }

        let tok_info = tensor_info(g, "token_embd.weight")?;
        let n_vocab = tokenizer.len();
        let tok_embd = matrix(g, tok_info, n_embd, None)?;
        if tok_embd.rows < n_vocab {
            return invalid(format!("token_embd has {} rows but the vocabulary has {n_vocab} tokens", tok_embd.rows));
        }
        let output = match g.tensor("output.weight") {
            Some(t) => matrix(g, t, n_embd, Some(tok_embd.rows))?,
            None => tok_embd.clone(),
        };
        let out_norm = vector(g, "output_norm.weight", n_embd)?;
        let (q_dim, kv_dim) = (n_head * head_dim, n_head_kv * head_dim);
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let m = |name: &str, rows: usize, cols: usize| -> Result<Matrix> {
                matrix(g, tensor_info(g, &format!("blk.{i}.{name}.weight"))?, cols, Some(rows))
            };
            layers.push(Layer {
                attn_norm: vector(g, &format!("blk.{i}.attn_norm.weight"), n_embd)?,
                wq: m("attn_q", q_dim, n_embd)?,
                wk: m("attn_k", kv_dim, n_embd)?,
                wv: m("attn_v", kv_dim, n_embd)?,
                wo: m("attn_output", n_embd, q_dim)?,
                ffn_norm: vector(g, &format!("blk.{i}.ffn_norm.weight"), n_embd)?,
                w_gate: m("ffn_gate", n_ff, n_embd)?,
                w_up: m("ffn_up", n_ff, n_embd)?,
                w_down: m("ffn_down", n_embd, n_ff)?,
            });
        }

        // Rotary frequencies: base^(-2i/d), computed the way ggml does (repeated products),
        // divided by the optional per-pair factors, and by the linear scale.
        let factors = match g.tensor("rope_freqs.weight") {
            Some(t) => {
                let v = vector(g, &t.name, rope_dim / 2)?;
                if v.iter().any(|f| !f.is_finite() || *f <= 0.0) {
                    return invalid("rope_freqs.weight holds a non-positive factor");
                }
                Some(v)
            }
            None => None,
        };
        let theta_scale = rope_base.powf(-2.0 / rope_dim as f32);
        let mut theta = 1.0f32;
        let inv_freq = (0..rope_dim / 2)
            .map(|i| {
                let f = theta / factors.as_ref().map_or(1.0, |v| v.get(i).copied().unwrap_or(1.0)) / rope_scale;
                theta *= theta_scale;
                f
            })
            .collect();

        let mut weight_bytes =
            tok_embd.n_bytes() + if g.tensor("output.weight").is_some() { output.n_bytes() } else { 0 };
        let mut uses_q8 = false;
        for l in &layers {
            for m in [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down] {
                weight_bytes += m.n_bytes();
                uses_q8 |= matches!(m.dtype, DType::Q4_0 | DType::Q4_1 | DType::Q8_0);
            }
        }
        uses_q8 |= matches!(output.dtype, DType::Q4_0 | DType::Q4_1 | DType::Q8_0);
        let name = g.get("general.name").and_then(|v| v.as_str()).unwrap_or("").to_owned();
        Ok(Self {
            config: Config {
                name,
                n_embd,
                n_layer,
                n_head,
                n_head_kv,
                head_dim,
                n_ff,
                n_vocab,
                n_ctx_train,
                rms_eps,
                rope_base,
                rope_dim,
                rope_scale,
            },
            tokenizer,
            layers,
            tok_embd,
            out_norm,
            output,
            inv_freq,
            uses_q8,
            weight_bytes,
        })
    }

    /// Bytes of weight data in the file.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// The element type of the largest weight matrices.
    pub fn dtype(&self) -> DType {
        self.layers.first().map_or(self.tok_embd.dtype, |l| l.wq.dtype)
    }

    /// Approximate parameter count.
    pub fn n_params(&self) -> usize {
        let c = &self.config;
        let per_layer = c.n_embd * (2 * c.n_head * c.head_dim + 2 * c.n_head_kv * c.head_dim) + 3 * c.n_embd * c.n_ff;
        c.n_layer * per_layer + self.tok_embd.rows * c.n_embd
    }
}

fn tensor_info<'a>(g: &'a Gguf, name: &str) -> Result<&'a TensorInfo> {
    g.tensor(name).ok_or_else(|| ModelError::Invalid(format!("missing tensor {name}")))
}

/// A 2-D weight with `cols` columns (and `rows` rows, if the caller knows them).
fn matrix(g: &Gguf, t: &TensorInfo, cols: usize, rows: Option<usize>) -> Result<Matrix> {
    let Some(dtype) = t.dtype else {
        return Err(ModelError::Unsupported(format!("tensor {} has ggml type {}", t.name, t.ggml_type)));
    };
    let (&[c, r], true) = (t.dims.as_slice(), t.dims.len() == 2) else {
        return invalid(format!("tensor {} must be two-dimensional, has {:?}", t.name, t.dims));
    };
    if c as usize != cols || rows.is_some_and(|rows| r as usize != rows) {
        return invalid(format!(
            "tensor {} has shape {:?}, expected [{cols}, {}]",
            t.name,
            t.dims,
            rows.map_or("any".into(), |r| r.to_string())
        ));
    }
    let bytes = g.tensor_bytes(t)?;
    let row_bytes =
        dtype.row_bytes(cols).ok_or_else(|| ModelError::Invalid(format!("tensor {} row length", t.name)))?;
    if row_bytes.checked_mul(r as usize) != Some(bytes.len()) {
        return invalid(format!("tensor {} has an inconsistent size", t.name));
    }
    Ok(Matrix {
        bytes: Arc::clone(g.bytes()),
        offset: t.offset,
        len: bytes.len(),
        dtype,
        rows: r as usize,
        cols,
        row_bytes,
    })
}

/// A 1-D tensor decoded to `f32`.
fn vector(g: &Gguf, name: &str, n: usize) -> Result<Vec<f32>> {
    let t = tensor_info(g, name)?;
    if t.dims.as_slice() != [n as u64] {
        return invalid(format!("tensor {name} has shape {:?}, expected [{n}]", t.dims));
    }
    let Some(dtype) = t.dtype else {
        return Err(ModelError::Unsupported(format!("tensor {name} has ggml type {}", t.ggml_type)));
    };
    let mut out = vec![0.0; n];
    decode_row(dtype, g.tensor_bytes(t)?, &mut out);
    Ok(out)
}

/// Threads and kernels shared by sessions.
#[derive(Debug)]
pub struct Runtime {
    /// The worker pool.
    pub pool: Pool,
    /// The kernel table in use.
    pub kernels: Kernels,
}

impl Runtime {
    /// A runtime with `threads` threads (counting the caller) and the chosen kernels.
    pub fn new(threads: usize, kernels: Choice) -> std::result::Result<Self, String> {
        Ok(Self { pool: Pool::new(threads), kernels: Kernels::select(kernels)? })
    }
}

/// Keys and values of every token seen so far, for every layer.
///
/// Laid out `[kv_head][position][head_dim]` so that attention over one head reads a single
/// contiguous run.
#[derive(Debug)]
struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    capacity: usize,
}

/// Scratch space for one batch.
#[derive(Debug, Default)]
struct Scratch {
    x: Vec<f32>,
    xn: Vec<f32>,
    xq: Q8Batch,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    attq: Q8Batch,
    proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    hid: Vec<f32>,
    hidq: Q8Batch,
    tmp: Vec<f32>,
    logits: Vec<f32>,
}

/// A conversation with a model: its cache, its position, and scratch buffers.
#[derive(Debug)]
pub struct Session<'a> {
    model: &'a Model,
    rt: &'a Runtime,
    kv: KvCache,
    pos: usize,
    s: Scratch,
}

impl<'a> Session<'a> {
    /// A fresh session able to hold `n_ctx` tokens.
    pub fn new(model: &'a Model, rt: &'a Runtime, n_ctx: usize) -> Result<Self> {
        let c = &model.config;
        if n_ctx == 0 {
            return Err(ModelError::Request("context length must be at least 1".into()));
        }
        let per_layer = c.n_head_kv.checked_mul(n_ctx).and_then(|v| v.checked_mul(c.head_dim));
        let total = per_layer.and_then(|v| v.checked_mul(c.n_layer * 2 * 4));
        match total {
            Some(t) if t <= MAX_KV_BYTES => {}
            _ => {
                return Err(ModelError::Request(format!(
                    "a context of {n_ctx} tokens needs more than {} GiB of cache",
                    MAX_KV_BYTES >> 30
                )));
            }
        }
        let per_layer = per_layer.unwrap_or(0);
        let kv = KvCache {
            k: (0..c.n_layer).map(|_| vec![0.0; per_layer]).collect(),
            v: (0..c.n_layer).map(|_| vec![0.0; per_layer]).collect(),
            capacity: n_ctx,
        };
        Ok(Self { model, rt, kv, pos: 0, s: Scratch::default() })
    }

    /// The model's tokenizer.
    pub fn tokenizer(&self) -> &'a Tokenizer {
        &self.model.tokenizer
    }

    /// Number of tokens already in the cache.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Context length this session was created with.
    pub fn capacity(&self) -> usize {
        self.kv.capacity
    }

    /// Forgets everything after the first `pos` tokens, so they can be generated again.
    pub fn truncate(&mut self, pos: usize) {
        self.pos = self.pos.min(pos);
    }

    /// Feeds `tokens` and returns the logits for the position after the last of them.
    pub fn forward(&mut self, tokens: &[TokenId]) -> Result<&[f32]> {
        if tokens.is_empty() {
            return Err(ModelError::Request("no tokens to process".into()));
        }
        if self.pos + tokens.len() > self.kv.capacity {
            return Err(ModelError::Request(format!(
                "context full: {} tokens in the cache plus {} new exceeds {}",
                self.pos,
                tokens.len(),
                self.kv.capacity
            )));
        }
        let n_vocab = self.model.config.n_vocab;
        if let Some(bad) = tokens.iter().find(|&&t| t as usize >= n_vocab) {
            return Err(ModelError::Request(format!("token id {bad} is outside the vocabulary of {n_vocab}")));
        }
        let mut chunks = tokens.chunks(BATCH).peekable();
        while let Some(chunk) = chunks.next() {
            self.pass(chunk, chunks.peek().is_none());
        }
        Ok(&self.s.logits)
    }

    /// One pass over at most `BATCH` tokens.
    fn pass(&mut self, tokens: &[TokenId], want_logits: bool) {
        let (m, rt) = (self.model, self.rt);
        let c = &m.config;
        let n = tokens.len();
        let (q_dim, kv_dim) = (c.n_head * c.head_dim, c.n_head_kv * c.head_dim);
        let pos0 = self.pos;
        let s = &mut self.s;
        s.x.resize(n * c.n_embd, 0.0);
        for (t, x) in tokens.iter().zip(s.x.chunks_exact_mut(c.n_embd)) {
            decode_row(m.tok_embd.dtype, m.tok_embd.row(*t as usize), x);
        }
        for (li, layer) in m.layers.iter().enumerate() {
            rms_norm(&s.x, &layer.attn_norm, c.rms_eps, c.n_embd, &mut s.xn);
            if m.uses_q8 {
                quantize(rt, &mut s.xq, &s.xn, c.n_embd);
            }
            matmul(rt, &layer.wq, &s.xn, &s.xq, n, &mut s.q, &mut s.tmp);
            matmul(rt, &layer.wk, &s.xn, &s.xq, n, &mut s.k, &mut s.tmp);
            matmul(rt, &layer.wv, &s.xn, &s.xq, n, &mut s.v, &mut s.tmp);
            let tpc = n.div_ceil(rt.pool.threads() * 2).max(1);
            rt.pool.for_each_chunk2(&mut s.q, tpc * q_dim, &mut s.k, tpc * kv_dim, |ci, qs, ks| {
                for (dt, (q, k)) in qs.chunks_exact_mut(q_dim).zip(ks.chunks_exact_mut(kv_dim)).enumerate() {
                    let pos = (pos0 + ci * tpc + dt) as f32;
                    rope(q, c.head_dim, &m.inv_freq, pos);
                    rope(k, c.head_dim, &m.inv_freq, pos);
                }
            });
            // Append this batch's keys and values to the cache.
            let cap = self.kv.capacity;
            if let (Some(kc), Some(vc)) = (self.kv.k.get_mut(li), self.kv.v.get_mut(li)) {
                for t in 0..n {
                    for g in 0..c.n_head_kv {
                        let dst = (g * cap + pos0 + t) * c.head_dim;
                        let src = t * kv_dim + g * c.head_dim;
                        if let (Some(d), Some(sk)) = (kc.get_mut(dst..dst + c.head_dim), s.k.get(src..src + c.head_dim))
                        {
                            d.copy_from_slice(sk);
                        }
                        if let (Some(d), Some(sv)) = (vc.get_mut(dst..dst + c.head_dim), s.v.get(src..src + c.head_dim))
                        {
                            d.copy_from_slice(sv);
                        }
                    }
                }
            }
            attention(
                rt,
                c,
                self.kv.k.get(li).map_or(&[], |v| v),
                self.kv.v.get(li).map_or(&[], |v| v),
                cap,
                &s.q,
                pos0,
                n,
                &mut s.att,
            );
            if m.uses_q8 {
                quantize(rt, &mut s.attq, &s.att, q_dim);
            }
            matmul(rt, &layer.wo, &s.att, &s.attq, n, &mut s.proj, &mut s.tmp);
            add(&mut s.x, &s.proj);

            rms_norm(&s.x, &layer.ffn_norm, c.rms_eps, c.n_embd, &mut s.xn);
            if m.uses_q8 {
                quantize(rt, &mut s.xq, &s.xn, c.n_embd);
            }
            matmul(rt, &layer.w_gate, &s.xn, &s.xq, n, &mut s.gate, &mut s.tmp);
            matmul(rt, &layer.w_up, &s.xn, &s.xq, n, &mut s.up, &mut s.tmp);
            s.hid.resize(s.gate.len().min(s.up.len()), 0.0);
            let (gate, up) = (&s.gate, &s.up);
            rt.pool.for_each_chunk(&mut s.hid, SWIGLU_CHUNK, |ci, part| {
                let lo = ci * SWIGLU_CHUNK;
                let (g, u) = (gate.get(lo..lo + part.len()).unwrap_or(&[]), up.get(lo..lo + part.len()).unwrap_or(&[]));
                for ((o, &g), &u) in part.iter_mut().zip(g).zip(u) {
                    *o = g / (1.0 + (-g).exp()) * u;
                }
            });
            if m.uses_q8 {
                quantize(rt, &mut s.hidq, &s.hid, c.n_ff);
            }
            matmul(rt, &layer.w_down, &s.hid, &s.hidq, n, &mut s.proj, &mut s.tmp);
            add(&mut s.x, &s.proj);
        }
        self.pos += n;
        if want_logits {
            let last = s.x.get((n - 1) * c.n_embd..n * c.n_embd).unwrap_or(&[]).to_vec();
            rms_norm(&last, &m.out_norm, c.rms_eps, c.n_embd, &mut s.xn);
            if m.uses_q8 {
                quantize(rt, &mut s.xq, &s.xn, c.n_embd);
            }
            // Only the rows that correspond to tokens in the vocabulary.
            s.logits.resize(c.n_vocab, 0.0);
            let out = &m.output;
            let chunk = c.n_vocab.div_ceil(rt.pool.threads() * 4).max(8);
            let (xs, xq) = s.xq.row(0);
            let xn = &s.xn;
            rt.pool.for_each_chunk(&mut s.logits, chunk, |ci, part| {
                for (j, o) in part.iter_mut().enumerate() {
                    *o = rt.kernels.dot_row(out.dtype, out.row(ci * chunk + j), xn, xs, xq);
                }
            });
        }
    }
}

/// Values per chunk for work that is split over the pool but costs little per value.
const SWIGLU_CHUNK: usize = 4096;

/// Quantises `x`, rows of `cols`, into `q`, using the pool for large batches. Each block is
/// independent, so the result does not depend on how the work is split.
fn quantize(rt: &Runtime, q: &mut Q8Batch, x: &[f32], cols: usize) {
    if !q.prepare(x.len(), cols) {
        return;
    }
    let rows_per = (SWIGLU_CHUNK / cols).max(1);
    let k = &rt.kernels;
    let Q8Batch { scales, qs, .. } = q;
    rt.pool.for_each_chunk2(scales, rows_per * (cols / QK), qs, rows_per * cols, |ci, sc, qv| {
        let lo = ci * rows_per * cols;
        k.quantize(x.get(lo..lo + qv.len()).unwrap_or(&[]), sc, qv);
    });
}

/// `out[t] = rms_norm(x[t]) * weight`, rows of `n` elements.
fn rms_norm(x: &[f32], weight: &[f32], eps: f32, n: usize, out: &mut Vec<f32>) {
    out.clear();
    for row in x.chunks_exact(n) {
        let ss: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let scale = 1.0 / ((ss / n as f64) as f32 + eps).sqrt();
        out.extend(row.iter().zip(weight).map(|(&v, &w)| v * scale * w));
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

/// Rotates consecutive pairs `(x[2i], x[2i+1])` of every head by `pos * inv_freq[i]`.
/// Dimensions beyond `2 * inv_freq.len()` are left alone.
fn rope(x: &mut [f32], head_dim: usize, inv_freq: &[f32], pos: f32) {
    for head in x.chunks_exact_mut(head_dim) {
        for (pair, &f) in head.as_chunks_mut::<2>().0.iter_mut().zip(inv_freq) {
            let (sin, cos) = (pos * f).sin_cos();
            let [a, b] = pair;
            let (x0, x1) = (*a, *b);
            *a = x0 * cos - x1 * sin;
            *b = x0 * sin + x1 * cos;
        }
    }
}

/// `out[t][r] = w[r] . x[t]` for `n` activation rows `x` of `w.cols` elements.
///
/// `out` is token-major. For one token each thread writes its rows straight into `out`; for
/// several, rows are computed into `tmp` as `[row][token]` so that a chunk of rows is one
/// contiguous slice, and transposed afterwards.
fn matmul(rt: &Runtime, w: &Matrix, x: &[f32], xq: &Q8Batch, n: usize, out: &mut Vec<f32>, tmp: &mut Vec<f32>) {
    let rows = w.rows;
    let cols = w.cols;
    let k = &rt.kernels;
    // A chunk of rows is the unit of work handed to a thread. It should hold enough
    // multiply-adds to be worth the hand-out (about 16k), and there should be a few chunks per
    // thread so that the last one does not leave the others waiting.
    let chunk = rows.div_ceil(rt.pool.threads() * 4).max((16_384 / cols.max(1)).max(4)).min(rows.max(1));
    out.resize(n * rows, 0.0);
    let quantised = matches!(w.dtype, DType::Q4_0 | DType::Q4_1 | DType::Q8_0);
    let act = |t: usize| -> (&[f32], &[f32], &[i8]) {
        let (xs, xi) = if quantised { xq.row(t) } else { (&[][..], &[][..]) };
        (x.get(t * cols..(t + 1) * cols).unwrap_or(&[]), xs, xi)
    };
    if n == 1 {
        let (xf, xs, xi) = act(0);
        rt.pool.for_each_chunk(out, chunk, |ci, part| {
            for (j, o) in part.iter_mut().enumerate() {
                *o = k.dot_row(w.dtype, w.row(ci * chunk + j), xf, xs, xi);
            }
        });
        return;
    }
    // Several tokens: rows are computed into `tmp` as `[row][token]`, four tokens at a time so
    // that each weight row is read once for four activations. The four activations stay in the
    // first-level cache while the thread walks down its chunk of rows, and the chunk of weight
    // rows (a few hundred KB at most) stays in the second-level cache across the token groups.
    tmp.resize(n * rows, 0.0);
    rt.pool.for_each_chunk(tmp, chunk * n, |ci, part| {
        let r0 = ci * chunk;
        let n_rows = part.len() / n;
        let mut t = 0;
        while t + 4 <= n {
            let cols4 = [act(t), act(t + 1), act(t + 2), act(t + 3)];
            let xf: [&[f32]; 4] = cols4.map(|a| a.0);
            let xs: [&[f32]; 4] = cols4.map(|a| a.1);
            let xi: [&[i8]; 4] = cols4.map(|a| a.2);
            for j in 0..n_rows {
                let res = k.dot_row4(w.dtype, w.row(r0 + j), &xf, &xs, &xi);
                if let Some(dst) = part.get_mut(j * n + t..j * n + t + 4) {
                    dst.copy_from_slice(&res);
                }
            }
            t += 4;
        }
        for t in t..n {
            let (xf, xs, xi) = act(t);
            for j in 0..n_rows {
                if let Some(o) = part.get_mut(j * n + t) {
                    *o = k.dot_row(w.dtype, w.row(r0 + j), xf, xs, xi);
                }
            }
        }
    });
    let tmp: &[f32] = tmp;
    let tokens_per = n.div_ceil(rt.pool.threads()).max(1);
    rt.pool.for_each_chunk(out, tokens_per * rows, |ci, part| {
        let t0 = ci * tokens_per;
        for (dt, row) in part.chunks_exact_mut(rows).enumerate() {
            for (r, o) in row.iter_mut().enumerate() {
                *o = tmp.get(r * n + t0 + dt).copied().unwrap_or(0.0);
            }
        }
    });
}

/// Causal attention for `n` new tokens starting at position `pos0`.
#[allow(clippy::too_many_arguments)]
fn attention(
    rt: &Runtime,
    c: &Config,
    kc: &[f32],
    vc: &[f32],
    cap: usize,
    q: &[f32],
    pos0: usize,
    n: usize,
    out: &mut Vec<f32>,
) {
    let hd = c.head_dim;
    let group = c.n_head / c.n_head_kv;
    let scale = 1.0 / (hd as f32).sqrt();
    out.resize(n * c.n_head * hd, 0.0);
    let k = &rt.kernels;
    rt.pool.for_each_chunk(out, hd, |ci, o| {
        let (t, h) = (ci / c.n_head, ci % c.n_head);
        let g = h / group;
        let len = pos0 + t + 1;
        let base = g * cap * hd;
        let qh = q.get((t * c.n_head + h) * hd..(t * c.n_head + h + 1) * hd).unwrap_or(&[]);
        let keys = kc.get(base..base + len * hd).unwrap_or(&[]);
        let vals = vc.get(base..base + len * hd).unwrap_or(&[]);
        let mut scores: Vec<f32> = keys.chunks_exact(hd).map(|kr| k.dot_f32(qh, kr) * scale).collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for s in &mut scores {
            *s = (*s - max).exp();
            sum += *s;
        }
        o.fill(0.0);
        for (s, v) in scores.iter().zip(vals.chunks_exact(hd)) {
            k.axpy(s / sum, v, o);
        }
    });
}
