# protostar

A CPU inference engine for Llama-family models in GGUF files, in about 5,300 lines of Rust (unit tests included) with no machine-learning framework.

![protostar look: 24 generated tokens, each with its probability and the alternatives the model weighed](assets/look.svg)

`protostar look` on SmolLM2-135M-Instruct (Q8_0). Every row is one generated token: how likely the model thought it was, what else it considered, and which of those the sampler cut (struck through). The image is the output of the second command below.

## Try it in a minute

Rust 1.90 or newer is needed (built and tested with 1.100). `scripts/fetch-models.sh models` downloads all six test models (about 650 MB); the command below fetches the one used here (145 MB) and checks it against a pinned SHA-256.

```sh
cargo build --release
scripts/fetch-models.sh models SmolLM2-135M-Instruct-Q8_0

target/release/protostar run  models/SmolLM2-135M-Instruct-Q8_0.gguf "Why is the sky blue?" --chat
target/release/protostar look models/SmolLM2-135M-Instruct-Q8_0.gguf "Why is the sky blue?" --chat \
    -n 24 --seed 3 --svg look.svg
```

A fixed `--seed` gives the same text on every run and at any thread count. Other commands:

```sh
protostar info       MODEL         # layers, width, heads, weight formats, kernels available
protostar tokenize   MODEL "text"  # token ids, as the model's own tokenizer makes them
protostar bench      MODEL         # speed and peak memory
protostar tiny-model FILE          # a small random model, for tests; it produces gibberish
```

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
* Weights may be F32, F16, Q8_0, Q4_0 or Q4_1. Quantised matrices are multiplied in integers against 8-bit activations, as `ggml` does. A prompt is processed four tokens at a time per weight row.
* Each kernel has a scalar version and an AVX2 version; the AVX2 one is chosen at run time if the CPU has it.
* The tokenizer is built from the vocabulary in the file (SentencePiece-style or byte-level BPE). Streaming output never prints half a character.
* Sampling is a trait. `examples/choices.rs` is a complete second sampler that restricts the answer to a list of strings.

[docs/DESIGN.md](docs/DESIGN.md) has the details.

## Does it give the right answers?

Compared with llama.cpp build 13681 (commit `1d113fe07`, CPU) on the same files, with `scripts/compare-llamacpp.sh`.

**Tokenizer.** 32 difficult texts (Tajik, Russian, emoji, code, runs of whitespace, odd Unicode, control characters) give identical token ids on all six model files.

**Logits.** At each step of a 32-token greedy run on five prompts, the log-probabilities of the reference's ten likeliest tokens are compared with protostar's, after the same text:

| file | steps | same top-1 | largest difference | mean difference |
|---|--:|--:|--:|--:|
| SmolLM2-135M-Instruct f16 | 129 | 129 | 0.014 | 0.0012 |
| stories15M f32 | 160 | 159 | 0.008 | 0.0008 |
| SmolLM2-135M-Instruct Q8_0 | 128 | 124 | 0.57 | 0.109 |
| SmolLM2-135M-Instruct Q4_0 | 142 | 138 | 0.69 | 0.099 |
| stories15M Q8_0 | 160 | 155 | 0.28 | 0.055 |
| stories15M Q4_0 | 160 | 157 | 0.46 | 0.058 |

Float files agree to about a thousandth. Quantised files do not reproduce llama.cpp's logits exactly. Activations are rounded to 8 bits, which is a step function, so a one-bit difference in a float sum (from adding in a different order) can flip a rounding and move the logits by a few hundredths. protostar's own scalar and AVX2 kernels, which differ only in summation order, differ from each other by the same amount on the same files. The checks behind this are in [docs/ACCURACY.md](docs/ACCURACY.md); the conclusion is inferred from them, not proved.

## Memory

Peak resident memory (`VmHWM`, which includes the pages of the mapped file that were read) while processing a 64-token prompt and generating 32 tokens, on one thread. The llama.cpp figures are `llama-bench` build 13681 with its default f16 KV cache and batch sizes.

| file | protostar MiB | llama.cpp MiB |
|---|--:|--:|
| SmolLM2-135M-Instruct f16 (271 MB) | 285 | 301 |
| SmolLM2-135M-Instruct Q8_0 (145 MB) | 165 | 181 |
| SmolLM2-135M-Instruct Q4_0 (92 MB) | 114 | 185 |
| stories15M f32 (98 MB) | 77 | 121 |
| stories15M Q8_0 (27 MB) | 33 | 49 |
| stories15M Q4_0 (19 MB) | 30 | 45 |

Conditions: Intel Core i7-13620H, six hardware threads, AVX2 kernels, measured on 2026-12-25 with `REFERENCE=1 scripts/bench.sh`. Speed figures and their conditions are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md); no speed comparison with llama.cpp is made yet.

## Design decisions

* **No dependencies for the maths.** The runtime dependencies are `memmap2` and `unicode-general-category`. Kernels, threads, tokenizers and sampling are in the repository.
* **Weights stay in the file.** Loading maps the file and checks it; nothing is copied or converted, so resident memory stays close to the file size.
* **Results do not depend on the thread count.** Each output value is computed by one thread in a fixed order.
* **`unsafe` in three small modules.** `mmap.rs`, `pool.rs` and `kernels/avx2.rs`. Each block has a `SAFETY:` comment, and the unsafe kernels are tested against the safe ones with property tests.
* **The scalar kernels are the specification.** The AVX2 kernels must agree with them within `2·n·ε·Σ|terms|`; the integer part of a quantised dot product is exact on both sides.
* **Errors, not panics, for input from files or the command line.** `unwrap`, `expect` and `panic` are denied by lint outside tests, and slice indexing in the parser.
* **One job at a time in the pool.** A second caller, or a job that calls the pool again, runs serially.

## Limits

* Llama architecture only. Tested on two models, SmolLM2-135M-Instruct and stories15M; no larger model has been run. No sliding-window attention, mixture-of-experts or other architectures. Rope scaling: none or linear.
* Formats: F32, F16, Q8_0, Q4_0, Q4_1. K-quants and I-quants are refused with a message.
* Tokenizers: SentencePiece-style (`llama`) and byte-level BPE (`gpt2`) with the `gpt-2`, `smollm` and `llama3` pre-tokenizers. Other pre-tokenizers are refused.
* x86-64 with AVX2 gets the fast kernels; everything else runs the scalar ones, which are slower. No NEON, AVX-512 or GPU.
* The KV cache is f32. The context is capped at 2048 by default (`--ctx`).
* One conversation at a time; there is no server.
* Quantised files do not reproduce llama.cpp's logits exactly (see above); float files agree to about 0.01.
* A seed gives the same text at any thread count. Other machines and C libraries were not checked; their `exp` and `sin` may round differently.
* The model file is mapped, not copied. If another process truncates it while protostar runs, reading it can fault.
* Speed was measured on one machine, under load; see docs/BENCHMARKS.md.

## Tests

```sh
cargo test                                            # no download needed
PROTOSTAR_MODELS=models cargo test --test tokenizer   # also checks ids recorded from llama.cpp
```

[docs/TESTING.md](docs/TESTING.md) lists what is covered.

## Licence

MIT or Apache-2.0, at your option. The models are not part of this repository.

* SmolLM2-135M-Instruct: Apache-2.0 (model card, and the GGUF conversions by bartowski).
* stories15M: MIT (weights from karpathy/tinyllamas; the ggml-org GGUF copy states no licence of its own).
