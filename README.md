# protostar

A CPU inference engine for Llama-family models in GGUF files, in about 5,200 lines of Rust (unit tests included) with no machine-learning framework.

![protostar look: 24 generated tokens, each with its probability and the alternatives the model weighed](assets/look.svg)

`protostar look` on SmolLM2-135M-Instruct (Q8_0). Every row is one generated token: how likely the model thought it was, what else it considered, and which of those the sampler cut (struck through). The image is the output of the command in the next section, not a mock-up.

## Try it in a minute

You need Rust 1.90 or newer. The model download is about 650 MB for all six files; `scripts/fetch-models.sh models Q8_0` fetches two of them (about 170 MB).

```sh
cargo build --release
scripts/fetch-models.sh models Q8_0          # checks each file against a pinned SHA-256

target/release/protostar run  models/SmolLM2-135M-Instruct-Q8_0.gguf "Why is the sky blue?" --chat
target/release/protostar look models/SmolLM2-135M-Instruct-Q8_0.gguf "Why is the sky blue?" --chat \
    -n 24 --seed 3 --svg look.svg
```

With a fixed `--seed` the text is the same on every run, on any number of threads. Other commands:

```sh
protostar info      MODEL            # layers, width, heads, weight formats, kernels available
protostar tokenize  MODEL "text"     # token ids, as the model's own tokenizer makes them
protostar bench     MODEL            # speed and peak memory
protostar tiny-model FILE            # a small random model; needs no download
```

The random model gives gibberish. It exists so the tests, and the CI, need no download.

## How it works

```
 model.gguf ──mmap──▶ checked parser ──▶ Model        weights stay in the mapped file
                                           │
 prompt ─▶ tokenizer ─▶ ids ─▶ Session::forward ─▶ logits ─▶ Sampler ─▶ id ─▶ text
           (from the file)      │                                              (UTF-8 safe)
                                ├─ RMSNorm, RoPE, grouped-query attention, SwiGLU
                                ├─ KV cache (f32)
                                └─ matrix products: scalar or AVX2, split over a thread pool
```

* The file is memory-mapped and every offset, count and length in it is checked before use. A truncated or corrupted file gives an error message.
* Weights may be F32, F16, Q8_0, Q4_0 or Q4_1. Quantised matrices are multiplied in integers against 8-bit activations, as `ggml` does.
* Each kernel has a plain scalar version and an AVX2 version. The AVX2 one is picked at run time if the CPU has it.
* The tokenizer is built from the vocabulary stored in the file: SentencePiece-style or byte-level BPE. Streaming output never prints half a character.
* Sampling is a trait. `examples/choices.rs` is a complete second sampler that restricts the answer to a list of strings.

[docs/DESIGN.md](docs/DESIGN.md) has the details.

## Does it give the right answers?

Checked against llama.cpp build 13681 (commit `1d113fe07`, CPU only, the `ghcr.io/ggml-org/llama.cpp:full` image) on the same files, with `scripts/compare-llamacpp.sh`.

**Tokenizer.** 32 difficult texts (Tajik, Russian, emoji, code, runs of whitespace, odd Unicode, control characters; `tests/golden/texts.json`) give identical token ids on all six model files. On the SmolLM2 file the ids are also stored in `tests/golden/tokens-smollm2.json`, and `cargo test` checks them (and that plain text decodes back to itself) when the file is present.

**Logits.** At each step of a 32-token greedy run on five prompts, protostar's log-probabilities for the reference's ten likeliest tokens are compared with the reference's, after the same text.

| file | steps | same top-1 | largest difference | mean difference |
|---|--:|--:|--:|--:|
| SmolLM2-135M-Instruct f16 | 129 | 129 | 0.014 | 0.0012 |
| stories15M f32 | 160 | 159 | 0.008 | 0.0008 |
| SmolLM2-135M-Instruct Q8_0 | 128 | 124 | 0.57 | 0.109 |
| SmolLM2-135M-Instruct Q4_0 | 142 | 138 | 0.69 | 0.099 |
| stories15M Q8_0 | 160 | 155 | 0.28 | 0.055 |
| stories15M Q4_0 | 160 | 157 | 0.46 | 0.058 |

Float files agree to about a thousandth. Quantised files do not agree that closely, and I could not make them. What I found:

* The first layer matches closely: the sums of its outputs agree to three or four significant digits. Later layers drift apart, as the next point suggests they would.
* The 8-bit rounding of activations is a step function. A difference of one unit in the last place, from adding floats in a different order, can flip one rounding and move the logits by a few hundredths. protostar's own scalar and AVX2 kernels, which differ in nothing but summation order, show the same spread against each other on the same file (`examples/refcheck.rs kernels`): mean 0.087 on SmolLM2 Q8_0, 0.085 on Q4_0, 0.039 on stories15M Q8_0, and 0.00001 on the F16 file where nothing is rounded to 8 bits.
* So the quantised differences look like noise of that kind, not a bug in one kernel. That is a conclusion from these measurements, not a proof. I did not find a way to make the two engines round identically.

Top-1 agreement on the quantised files is 95–97%; the disagreements are cases where two tokens were close.

## Speed and memory

@@BENCH@@

## Design decisions

* **No dependencies for the maths.** The only runtime dependencies are `memmap2` and `unicode-general-category`. Kernels, threads, tokenizers and sampling are in the repository, so everything a token passes through can be read.
* **Weights stay in the file.** Loading maps the file and checks it. A 270 MB model is ready in milliseconds and its pages are shared with the page cache.
* **Results do not depend on the thread count.** Each output value is computed by one thread in a fixed order. Seeds reproduce text on a laptop and on a server.
* **`unsafe` in three small modules.** `mmap.rs`, `pool.rs` and `kernels/avx2.rs`; each block has a `SAFETY:` comment and the unsafe kernels are tested against the safe ones with property tests.
* **The scalar kernels are the specification.** The AVX2 kernels must agree with them within `2·n·ε·Σ|terms|`; the integer part of a quantised dot product is exact on both sides.
* **Errors, not panics, for anything that comes from a file or the command line.** `unwrap`, `expect`, `panic` and slice indexing in the parser are denied by lint outside tests.

## Limits

* Architecture: Llama only. I tested two models, SmolLM2-135M-Instruct and stories15M; no larger model has been run. No sliding-window attention, no mixture-of-experts, no other architectures. Rope scaling: none or linear.
* Formats: F32, F16, Q8_0, Q4_0, Q4_1. No K-quants (`Q4_K_M` and friends), no I-quants. A file using them is refused with a message.
* Tokenizers: SentencePiece-style (`llama`) and byte-level BPE (`gpt2`) with the `gpt-2`, `smollm` and `llama3` pre-tokenizers. Other pre-tokenizer names are refused.
* x86-64 with AVX2 gets the fast kernels. Everything else runs the scalar ones, which are several times slower. No NEON, no AVX-512, no GPU.
* The KV cache is f32, 4 bytes per value. Long contexts on bigger models cost memory accordingly; the context is capped at 2048 by default (`--ctx`).
* One conversation at a time. There is no server.
* Quantised files do not reproduce llama.cpp's logits exactly (see above). Float files do, to about 0.01.
* The model file is mapped, not copied. If something else truncates the file while protostar runs, reading it can fault.
* Measured only on the machine named in the benchmark section, on the models listed there.

## Tests

```sh
cargo test                       # 63 tests; a few seconds once built
PROTOSTAR_MODELS=models cargo test --test tokenizer   # also compares ids with llama.cpp's, from files
scripts/compare-llamacpp.sh models                     # needs docker; compares logits live
```

The suite builds a tiny random Llama in memory (F32, F16, Q8_0, Q4_0, Q4_1; BPE and SentencePiece vocabularies), so it needs no download. It checks the forward pass against an independent f64 implementation, SIMD against scalar, batched against one-token-at-a-time, one thread against many, and feeds the parser truncated, flipped and absurd files.

## Licence

MIT or Apache-2.0, at your option. The models are not part of this repository.

* SmolLM2-135M-Instruct: Apache-2.0 (checked on the model card, and on the GGUF conversions by bartowski).
* stories15M: MIT (weights from karpathy/tinyllamas; the ggml-org GGUF copy states no licence of its own).
