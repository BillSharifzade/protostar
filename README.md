# protostar

A CPU inference engine for Llama-family models in GGUF files, in about 5,200 lines of Rust (unit tests included) with no machine-learning framework.

![protostar look: 24 generated tokens, each with its probability and the alternatives the model weighed](assets/look.svg)

`protostar look` on SmolLM2-135M-Instruct (Q8_0). Every row is one generated token: how likely the model thought it was, what else it considered, and which of those the sampler cut (struck through). The image is the output of the command in the next section, not a mock-up.

## Try it in a minute

You need Rust 1.90 or newer (built and tested here with 1.100). The model download is about 650 MB for all six files; `scripts/fetch-models.sh models SmolLM2-135M-Instruct-Q8_0` fetches the one used below (145 MB).

```sh
cargo build --release
scripts/fetch-models.sh models SmolLM2-135M-Instruct-Q8_0   # checks the file against a pinned SHA-256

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

On the float files the mean difference is about a thousandth and the largest 0.014. Quantised files do not agree that closely, and I could not make them. What I found:

* The first layer matches closely: on SmolLM2 Q8_0, for one prompt, the sums of its outputs agree to three or four significant digits. Later layers drift apart, as the next point suggests they would.
* The 8-bit rounding of activations is a step function. A difference of one unit in the last place, from adding floats in a different order, can flip one rounding and move the logits by a few hundredths. protostar's own scalar and AVX2 kernels, which differ in nothing but summation order, show the same spread against each other on the same file (`examples/refcheck.rs kernels`): mean 0.087 on SmolLM2 Q8_0, 0.085 on Q4_0, 0.039 on stories15M Q8_0, and 0.00001 on the F16 file where nothing is rounded to 8 bits.
* So the quantised differences look like noise of that kind, not a bug in one kernel. That is a conclusion from these measurements, not a proof. I did not find a way to make the two engines round identically.

Top-1 agreement on the quantised files is 97–98%.

## Speed and memory

Measured on 2026-12-25 with:

```sh
REFERENCE=1 scripts/bench.sh     # about four minutes; without REFERENCE=1 it skips llama.cpp
```

Conditions, which matter a great deal here:

* CPU: Intel Core i7-13620H laptop. The run was limited to six hardware threads (one performance core with both its threads, and four efficiency cores), with AVX2 kernels.
* **The machine was not idle.** Other programs kept all 16 hardware threads busy for the whole run; the load average was 26 before and 29 after. Every figure is the best of three runs, because other work can only slow a run down, but the speeds below are still noisy. An earlier run of the same cells (median of three instead of best, load average 21–25) gave protostar figures more than twice as low in places, for example 12 instead of 28 prompt tokens/s on SmolLM2 Q8_0 at one thread. More threads often made generation slower in both programs.
* Prompt of 64 tokens, then 32 generated tokens, greedy. Peak RSS is the process's high-water mark (`VmHWM`), which includes the pages of the memory-mapped file that were read. The llama.cpp column is `llama-bench` from build 13681, in a container limited to the same number of CPUs, with its default f16 KV cache and batch sizes.

| file | weights | threads | prompt tok/s: protostar / llama.cpp | generate tok/s: protostar / llama.cpp | first token ms (protostar) | peak RSS MiB: protostar / llama.cpp |
|---|---|--:|--:|--:|--:|--:|
| SmolLM2-135M-Instruct-f16 | F16 | 1 | 35.0 / 124.6 | 23.6 / 36.0 | 110.8 | 285 / 301 |
| SmolLM2-135M-Instruct-f16 | F16 | 4 | 47.7 / 463.7 | 10.4 / 60.4 | 106.6 | 285 / 301 |
| SmolLM2-135M-Instruct-Q8_0 | Q8_0 | 1 | 28.4 / 83.5 | 18.6 / 19.5 | 140.4 | 165 / 181 |
| SmolLM2-135M-Instruct-Q8_0 | Q8_0 | 4 | 36.5 / 85.3 | 12.2 / 16.9 | 216.7 | 165 / 181 |
| SmolLM2-135M-Instruct-Q4_0 | Q4_0 | 1 | 25.3 / 100.8 | 20.2 / 29.8 | 169.0 | 114 / 185 |
| SmolLM2-135M-Instruct-Q4_0 | Q4_0 | 4 | 34.1 / 115.1 | 12.5 / 28.9 | 251.5 | 114 / 188 |
| stories15M | F32 | 1 | 650.7 / 396.8 | 129.9 / 63.5 | 11.8 | 77 / 121 |
| stories15M | F32 | 4 | 390.1 / 941.2 | 65.6 / 38.5 | 21.6 | 77 / 117 |
| stories15M-q8_0 | Q8_0 | 1 | 450.8 / 707.9 | 172.8 / 97.0 | 13.7 | 33 / 49 |
| stories15M-q8_0 | Q8_0 | 4 | 240.7 / 1175.9 | 108.0 / 69.7 | 28.4 | 33 / 49 |
| stories15M-q4_0 | Q4_0 | 1 | 413.3 / 4444.4 | 198.3 / 628.1 | 14.4 | 30 / 45 |
| stories15M-q4_0 | Q4_0 | 4 | 279.8 / 5758.4 | 118.3 / 158.6 | 29.5 | 30 / 47 |

What I take from this, and no more:

* **Memory** does not depend on load, so it is the figure to trust. protostar's peak resident memory is close to the file size plus a few MiB, and 5–40% below llama.cpp's on these files.
* **Speed**: llama.cpp had the higher prompt rate in 11 of the 12 rows and the higher generation rate in 8 of 12; on prompts the gap is often several times. The load on this machine is too high to say by how much. protostar's kernels are the AVX2 integer and float dot products and nothing more; I have not tuned them further.
* For protostar, generation is slower at 4 threads than at 1 on every file, and so is prompt processing on the stories files. With the CPUs oversubscribed, a thread that waits for a descheduled one wastes its time slice; that is my reading, not something I isolated. I did not measure thread scaling on an idle machine.
* `--kernels scalar` is slower than AVX2; I did not measure by how much.

## Design decisions

* **No dependencies for the maths.** The only runtime dependencies are `memmap2` and `unicode-general-category`. Kernels, threads, tokenizers and sampling are in the repository, so everything a token passes through can be read.
* **Weights stay in the file.** Loading maps the file and checks it; nothing is copied or converted, so resident memory stays close to the file size and the pages are shared with the page cache.
* **Results do not depend on the thread count.** Each output value is computed by one thread in a fixed order. A seed gives the same text at any thread count. I have not checked other machines or C libraries, whose `exp` and `sin` may round differently.
* **`unsafe` in three small modules.** `mmap.rs`, `pool.rs` and `kernels/avx2.rs`; each block has a `SAFETY:` comment and the unsafe kernels are tested against the safe ones with property tests.
* **The scalar kernels are the specification.** The AVX2 kernels must agree with them within `2·n·ε·Σ|terms|`; the integer part of a quantised dot product is exact on both sides.
* **Errors, not panics, for anything that comes from a file or the command line.** `unwrap`, `expect`, `panic` and slice indexing in the parser are denied by lint outside tests.

## Limits

* Architecture: Llama only. I tested two models, SmolLM2-135M-Instruct and stories15M; no larger model has been run. No sliding-window attention, no mixture-of-experts, no other architectures. Rope scaling: none or linear.
* Formats: F32, F16, Q8_0, Q4_0, Q4_1. No K-quants (`Q4_K_M` and friends), no I-quants. A file using them is refused with a message.
* Tokenizers: SentencePiece-style (`llama`) and byte-level BPE (`gpt2`) with the `gpt-2`, `smollm` and `llama3` pre-tokenizers. Other pre-tokenizer names are refused.
* x86-64 with AVX2 gets the fast kernels. Everything else runs the scalar ones, which are slower. No NEON, no AVX-512, no GPU.
* The KV cache is f32, 4 bytes per value. Long contexts on bigger models cost memory accordingly; the context is capped at 2048 by default (`--ctx`).
* One conversation at a time. There is no server.
* Quantised files do not reproduce llama.cpp's logits exactly (see above). Float files do, to about 0.01.
* The model file is mapped, not copied. If something else truncates the file while protostar runs, reading it can fault.
* Measured only on the machine named in the benchmark section, on the models listed there.

## Tests

```sh
cargo test                       # 64 tests; a few seconds once built
PROTOSTAR_MODELS=models cargo test --test tokenizer   # also compares ids with llama.cpp's, from files
scripts/compare-llamacpp.sh models                     # needs docker; compares logits live
```

The suite builds a tiny random Llama in memory (F32, F16, Q8_0, Q4_0, Q4_1; BPE and SentencePiece vocabularies), so it needs no download. It checks the forward pass against an independent f64 implementation, SIMD against scalar, batched against one-token-at-a-time, one thread against many, and feeds the parser truncated, flipped and absurd files.

## Licence

MIT or Apache-2.0, at your option. The models are not part of this repository.

* SmolLM2-135M-Instruct: Apache-2.0 (checked on the model card, and on the GGUF conversions by bartowski).
* stories15M: MIT (weights from karpathy/tinyllamas; the ggml-org GGUF copy states no licence of its own).
