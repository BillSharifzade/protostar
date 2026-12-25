# Testing

```sh
cargo test                                            # 71 tests, none needs a download
PROTOSTAR_MODELS=models cargo test --test tokenizer   # also checks token ids recorded from llama.cpp
scripts/compare-llamacpp.sh models                    # logits against a live llama.cpp; needs docker
```

All tests run on a tiny random Llama written by `src/tiny.rs`, in F32, F16, Q8_0, Q4_0 and Q4_1,
with byte-level BPE and SentencePiece vocabularies. No model file is committed or downloaded.

| where | what it checks |
|---|---|
| `src/gguf.rs`, `tests/hostile.rs` | The parser: truncation at every interesting offset, random garbage, flipped bytes, absurd counts and lengths, nested arrays, tensors outside the file, wrong shapes, missing tensors, unsupported tensor types (a K-quant is refused with a message that names the type). Every case must give an error or a clean load, never a panic or a large allocation. |
| `src/quant.rs` | f16 conversion against the `half` crate; round-trip error bounds for every format. |
| `src/kernels.rs` | Property tests: the AVX2 kernels against scalar within `2·n·ε·Σ|terms|` for every dot product and `axpy`; four columns at once against four single columns (bit for bit for quantised types); the vector activation quantiser against the scalar one bit for bit, including ties, NaN and infinity. Plain tests: every weight from -128 to 127 against every activation from -127 to 127 gives exactly the integer product in every kernel set (single and four columns) (the `sign` trick the vector kernels use needs this), and the extreme blocks do not saturate. Sets the CPU lacks are skipped, and the test says so. |
| `src/pool.rs` | Every chunk runs once; chunks are disjoint; back-to-back jobs; wake-up after idle; a panicking job is re-raised and the pool survives; several threads sharing one pool; a job that calls the pool again; two buffers chunked together. |
| `src/tokenizer/`, `tests/tokenizer.rs` | Round trips on both vocabularies, no panic on arbitrary strings, streaming output equals decoding all at once, special tokens only on request, byte fallback for multi-byte characters, and (with the models present) 32 reference tokenisations. |
| `src/sampler.rs` | The generator is reproducible; top-k and top-p are respected; the same seed gives the same tokens; greedy takes the lowest index on ties; temperature moves between greedy and spread. |
| `tests/engine.rs` | The forward pass against an independent f64 implementation for every weight format; SIMD against scalar; a batch against token-by-token; one thread against many (bit for bit); tied output weights; a SentencePiece model; requests that do not fit are errors. |
| `tests/choices.rs` | The `Choices` sampler from `examples/choices.rs` always produces one of the allowed strings, for both vocabularies, several seeds and temperatures. |
| `tests/cli.rs` | The real binary: `run` is reproducible for a seed, output does not depend on threads or kernels, `look` prints a ledger and writes a valid SVG without scripts, `info`, `tokenize`, `bench`, and bad input (empty, truncated, corrupted files, a directory, bad numbers) gives a message and exit status 1 or 2, never a panic or a signal. |

The tests that compare quantised models with the f64 reference allow a tolerance of 0.03 on the
logits, because the reference does not round activations to 8 bits.
