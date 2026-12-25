# Design

This document records how protostar is put together and why. It describes the code as it is;
the README has the measurements.

## Layout

| file | job |
|---|---|
| `src/mmap.rs` | read-only memory map of the model file (`unsafe`, one call) |
| `src/gguf.rs` | GGUF parser and a writer used by tests; treats the file as hostile |
| `src/quant.rs` | f16, Q8_0, Q4_0, Q4_1: encoders, decoders, activation quantiser |
| `src/kernels.rs`, `src/kernels/avx2.rs` | dot products: scalar reference and AVX2 (`unsafe`) |
| `src/pool.rs` | thread pool with scoped chunk jobs (`unsafe`) |
| `src/tokenizer/` | SentencePiece-style and byte-level BPE tokenisers read from the model file |
| `src/model.rs` | Llama forward pass, KV cache, sessions |
| `src/sampler.rs` | the `Sampler` trait and the standard sampler |
| `src/generate.rs` | the generation loop |
| `src/look.rs` | the probability ledger, terminal and SVG |
| `src/tiny.rs` | random tiny models, so tests need no download |
| `src/main.rs` | command line |

`unsafe` appears in three modules only: `mmap`, `pool` and `kernels/avx2`. Each block has a
`SAFETY:` comment. The crate sets `unsafe_code = "deny"` and those modules opt out.

## Reading a model file

The file is mapped, never copied. Tensor weights are used in place, as byte slices of the map.
Every number in the header is checked before it is used:

* a count is compared with the bytes that remain before anything is allocated for it;
* strings, arrays, key names, tensor names and dimensions have fixed upper limits;
* each tensor's offset and size are computed with checked arithmetic and must lie inside the file;
* a tensor's shape must match what the architecture needs (`Model::from_gguf` checks them all);
* duplicate keys and duplicate tensor names are rejected.

Anything wrong gives a `GgufError` or `ModelError`. The tests flip bytes, truncate at every
interesting offset and rewrite counts, and require an error or a clean load, never a panic.

One limit remains: the map reads the file lazily. If another process shortens the file while it
is loaded, a read can fault. Protostar does not defend against that.

## Number formats

Weights may be F32, F16, Q8_0, Q4_0 or Q4_1. A matrix keeps its stored format.

For a quantised matrix the activation vector is quantised to Q8_0 once per layer step and shared
by every matrix that reads it (query, key and value share one; gate and up share one). The dot
product is then an integer dot product over 32-element blocks, scaled by the two block scales.
That is what `ggml` does, and it is why quantised weights are fast: the inner loop is `maddubs`
and `madd` on bytes. The activation scale is rounded through f16, as in `ggml`.

F32 and F16 matrices multiply float activations directly.

## Kernels

`Kernels` is a table of plain function pointers. `Kernels::select` fills it with the AVX2
versions if `is_x86_feature_detected!` says AVX2, FMA and F16C are present and the caller did not
ask for scalar; otherwise with the scalar versions. The AVX2 functions are `#[target_feature]`
functions that are reachable only through that table, so they cannot be called on a CPU that
lacks the features. `protostar info` lists the sets this CPU can run and the one in use.

Every kernel has a scalar twin written for clarity. Property tests run both on random input and
require agreement within `2·n·ε·Σ|terms|`. The integer part of a quantised dot product is exact in
both; only the order of the float additions differs, and that bound is what such a reordering can
cost. The int8 trick (`sign`/`maddubs`) cannot saturate: the largest pair sum is 2·127·128 = 32512,
below 32767. A test checks every weight from -128 to 127 against every activation from -127 to 127.

The trick moves the sign of the weight onto the activation, so it needs the activation never to
be -128 (negating it would wrap). The activation quantiser stops at -127.

The activation quantiser is a kernel too. It rounds half to even with `cvtps_epi32`, takes the
block maximum the way `f32::max` does (NaN is ignored) and rounds the scale through half
precision with F16C; a property test compares it with the scalar one, bit for bit, including
ties, NaN and infinity.

## Threads

The pool has N-1 workers and the calling thread takes part. A job is a function and a range of
chunk indices. Workers spin briefly, then yield the CPU a few dozen times, then sleep on a condition
variable, so a decode step, which issues many short jobs, does not pay for a wake-up each time, and
an idle pool uses no CPU. The caller waits for the workers the same way, so on a machine with fewer
free CPUs than threads the spinning does not take the time slice of a thread that has work to do.

The pool runs one job at a time. A flag is taken for the whole of `run`; a second caller, whether
another thread or a job that calls the pool again, finds it taken and runs its chunks itself, in
order, instead of waiting. That keeps the shared counters single-owner, and nesting cannot
deadlock. `for_each_chunk` also clamps every slice to the buffer, so a bad chunk index could not
reach outside it even if that guarantee failed.

Each output element is computed by exactly one thread, in a fixed order, so the logits do not
depend on the thread count. A test checks that bitwise.

## The forward pass

Standard Llama: RMSNorm, rotary embeddings on adjacent pairs, grouped-query attention, SwiGLU,
tied output weights when the file has no `output.weight`. The normalisation sums squares in f64.
RoPE frequencies come from the model's `rope.freq_base`, optional `rope_freqs.weight` factors and
linear scaling; other scaling schemes are refused with an error.

The KV cache is f32, laid out `[kv head][position][head dim]`, so one head's keys are contiguous
and the score loop is a run of dot products. A prompt is processed in batches of up to 64 tokens.
Within a batch, a thread takes a chunk of weight rows and walks down it for four tokens at a time:
each weight block is loaded and decoded once and used for four activation rows, with a separate
running sum for each. The four activations stay in the first-level cache and the chunk of weight
rows in the second-level cache across the groups. The quantised four-column kernels do the same
operations in the same order as the one-column ones, so a prompt gives the same logits however it
is split into batches (a test checks this). Generation is the one-token case and is limited by
memory bandwidth.

## Tokenisers

Both tokenisers follow `llama.cpp`'s `llama-vocab.cpp`, because the model was trained against that
behaviour and a different split gives different token ids.

* SentencePiece style (`tokenizer.ggml.model = llama`): spaces become `▁`, a space is added in
  front, then the pair with the best score is merged repeatedly, left to right on ties. Bytes
  without a piece fall back to `<0xXX>` tokens.
* Byte-level BPE (`gpt2`): the text is cut by a pre-tokenizer, each piece is mapped byte by byte
  to printable characters, then merged by rank. The pre-tokenisers are written as scanners over
  Unicode general categories (no regex engine). Three are implemented: `gpt-2`, `smollm`
  (digits split one by one) and `llama3`.
* Special tokens in the prompt are cut out first, longest first.

Decoding a stream of tokens can end in the middle of a UTF-8 sequence. `Utf8Stream` holds back an
incomplete tail and releases it when the next token completes it, so output never contains a
broken character. Its result equals `String::from_utf8_lossy` of the whole byte string.

## Sampling

`Sampler` has two methods: `sample(&Context, &mut [f32]) -> TokenId` and `accept(TokenId)`. The
sampler may change the logits it is given. By convention a token that must not be chosen gets
`-inf`. `Standard` applies temperature, top-k and top-p, then draws from a seeded xoshiro256++.
The same seed gives the same text on any machine and any thread count.

`examples/choices.rs` wraps another sampler and allows only tokens that continue one of a list of
strings; it is the worked example of the extension point.

## `look`

`look` runs a normal generation and records, at every step, the softmax over the whole
vocabulary: the chosen token, the likeliest tokens (five by default) and which of them the sampler cut. The terminal
form is a ledger with one line per token. The SVG is drawn from the same rows: it carries no
script and no external references, and its text is what the model produced.

## What is not here

No K-quants, no GPU, no other architectures than Llama, no batching of several requests, no
server. These are limits of scope, listed in the README.
