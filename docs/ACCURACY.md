# Accuracy against llama.cpp

Reference: llama.cpp build 13681 (commit `1d113fe07`), CPU only, from the
`ghcr.io/ggml-org/llama.cpp:full` image, with an f32 KV cache (`-ctk f32 -ctv f32`). The checks are
run by `scripts/compare-llamacpp.sh`, which starts the reference server in a container and drives
it from `examples/refcheck.rs`.

## Tokenizer

32 texts (`tests/golden/texts.json`: Tajik, Russian, emoji, code, runs of whitespace, odd Unicode,
control characters, special-token markers) are tokenised by both programs with special tokens
added and parsed. The ids are identical on all six model files.

For the SmolLM2 file the reference ids are stored in `tests/golden/tokens-smollm2.json`.
`cargo test --test tokenizer` compares them with protostar's when the file is present (set
`PROTOSTAR_MODELS` to the directory), and checks that plain text decodes back to itself.

## Logits

At each step of a 32-token greedy run on five prompts, protostar's log-probabilities for the
reference's ten likeliest tokens are compared with the reference's, after the same text. The text
is protostar's own greedy output, fed to the reference as a prompt, so both sides always see the
same tokens. A run ends early if the reference stops.

| file | steps | same top-1 | largest difference | mean difference |
|---|--:|--:|--:|--:|
| SmolLM2-135M-Instruct f16 | 129 | 129 | 0.014 | 0.0012 |
| stories15M f32 | 160 | 159 | 0.008 | 0.0008 |
| SmolLM2-135M-Instruct Q8_0 | 128 | 124 | 0.57 | 0.109 |
| SmolLM2-135M-Instruct Q4_0 | 142 | 138 | 0.69 | 0.099 |
| stories15M Q8_0 | 160 | 155 | 0.28 | 0.055 |
| stories15M Q4_0 | 160 | 157 | 0.46 | 0.058 |

The float files agree to about a thousandth on average. The quantised files do not.

## Why the quantised files differ

What was checked, in order:

1. **Weights and layout.** The Q8_0 and Q4_0 formats were read from `ggml-common.h`, and the
   encoders reproduce `quantize_row_*_ref`. With the Q8_0 weights decoded to f32 and f32
   activations, protostar's logits for one prompt's five likeliest tokens are within 0.14 of the
   reference's *F16* file (three of the five within 0.08), so the weights are read correctly.
2. **The reference's own spread.** The reference's Q8_0 file against the reference's F16 file
   differs by about 0.1 as well, so part of the gap is the file, not the engine.
3. **Repacking.** The reference was run with and without weight repacking (`-nr`): identical
   output.
4. **Activation quantiser.** protostar quantises activations as ggml's AVX2 code does (scale by
   127/amax, round half to even, scale rounded through f16). Changing from an earlier variant
   moved single logits by a few hundredths but not the overall spread.
5. **Layer by layer.** For one prompt on SmolLM2 Q8_0, the sums of the first layer's outputs agree
   to three or four significant digits (for example the feed-forward output −44.72 against
   −44.70). Later layers drift further apart.
6. **Sensitivity.** Multiplying the input of one forward pass by 1 + 10⁻⁷ (a one-bit change in
   many values) on stories15M Q8_0 moved the logits by up to 0.25 at some steps, and not at all at
   others. The 8-bit rounding of activations is a step function: a one-bit difference can flip
   one rounding, and the change then passes through the remaining layers.
7. **Scalar against AVX2.** protostar's own scalar and AVX2 kernels differ only in the order of
   float additions. `refcheck kernels` compares them on the same file and the same text:

   | file | mean difference | largest |
   |---|--:|--:|
   | SmolLM2 f16 | 0.00001 | 0.00004 |
   | SmolLM2 Q8_0 | 0.087 | 0.44 |
   | SmolLM2 Q4_0 | 0.085 | 0.49 |
   | stories15M Q8_0 | 0.039 | 0.20 |

   This is the same size as the gap to the reference. On the F16 file, where nothing is rounded to
   8 bits, the two kernel sets agree almost exactly.

Conclusion: the differences on quantised files look like rounding noise of this kind, not a defect
in one kernel. This is inferred from the measurements above; it is not a proof, and no way was
found to make the two engines round identically.

## Reproducing

```sh
scripts/fetch-models.sh models
scripts/compare-llamacpp.sh models      # needs docker
```

The script exits non-zero if a token id differs, if a log-probability differs by more than 1, or
if fewer than 90% of the greedy choices agree.
