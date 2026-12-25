# Benchmarks

`scripts/bench.sh` produces every figure below.

```sh
scripts/fetch-models.sh models
scripts/bench.sh                  # protostar; one and four threads
REFERENCE=1 scripts/bench.sh      # and llama.cpp's llama-bench on the same files
THREADS=1 PATTERN='stories15M*' scripts/bench.sh   # a small run
```

## Conditions

* Intel Core i7-13620H, AVX2 kernels. No other benchmark ran on these CPUs, and the machine was otherwise close to idle (load average 0.7 to 3.4 during the runs).
* One thread runs on one performance core; four threads run on four performance cores (CPUs 0, 2, 4, 6, one hardware thread per core). The script pins protostar with `taskset` and the llama.cpp container with `--cpuset-cpus`; both run at normal priority, and the container is limited to 1 GB.
* llama.cpp is `llama-bench` from build 13681 (commit `1d113fe07`, image `ghcr.io/ggml-org/llama.cpp:full`) with its default f16 KV cache and batch sizes. protostar uses an f32 KV cache.
* A 64-token prompt, then 32 generated tokens. Each run is its own process, so peak memory is per run.
* Each cell is the best of three full passes of the script (each pass already takes the best of three runs), for both programs. A single pass moved by up to 30 percent from the next on this laptop, which changes clock speed with temperature and load; the best pass is the one closest to an idle core.
* protostar commit `dfc940f`, 2026-12-25. The later commits change only a corner case of the quantiser (blocks of subnormal numbers), a port number and the documentation.

## protostar

The CPU column is the CPU time of the calling thread per prompt token; with four threads it is the share of the work the calling thread did, not the total.

| file | threads | prompt tok/s | generate tok/s | first token ms | peak RSS MiB | prompt CPU µs per token |
|---|--:|--:|--:|--:|--:|--:|
| SmolLM2-135M-Instruct f16 | 1 | 232 | 56 | 22.8 | 285 | 4,300 |
| SmolLM2-135M-Instruct f16 | 4 | 697 | 134 | 9.5 | 285 | 1,434 |
| SmolLM2-135M-Instruct Q8_0 | 1 | 208 | 69 | 21.6 | 165 | 4,785 |
| SmolLM2-135M-Instruct Q8_0 | 4 | 611 | 187 | 8.2 | 165 | 1,643 |
| SmolLM2-135M-Instruct Q4_0 | 1 | 230 | 74 | 19.2 | 114 | 4,335 |
| SmolLM2-135M-Instruct Q4_0 | 4 | 711 | 214 | 6.7 | 114 | 1,401 |
| stories15M f32 | 1 | 3,142 | 301 | 4.2 | 77 | 327 |
| stories15M f32 | 4 | 8,668 | 669 | 1.9 | 77 | 109 |
| stories15M Q8_0 | 1 | 3,014 | 689 | 2.4 | 33 | 327 |
| stories15M Q8_0 | 4 | 8,458 | 2,052 | 1.0 | 33 | 109 |
| stories15M Q4_0 | 1 | 3,134 | 702 | 2.4 | 30 | 312 |
| stories15M Q4_0 | 4 | 8,443 | 2,008 | 1.0 | 30 | 109 |

## llama.cpp

| file | threads | prompt tok/s | generate tok/s | peak RSS MiB |
|---|--:|--:|--:|--:|
| SmolLM2-135M-Instruct f16 | 1 | 329 | 55 | 302 |
| SmolLM2-135M-Instruct f16 | 4 | 1,060 | 119 | 303 |
| SmolLM2-135M-Instruct Q8_0 | 1 | 349 | 93 | 182 |
| SmolLM2-135M-Instruct Q8_0 | 4 | 1,141 | 185 | 183 |
| SmolLM2-135M-Instruct Q4_0 | 1 | 510 | 147 | 186 |
| SmolLM2-135M-Instruct Q4_0 | 4 | 1,581 | 254 | 186 |
| stories15M f32 | 1 | 3,872 | 286 | 121 |
| stories15M f32 | 4 | 12,949 | 587 | 118 |
| stories15M Q8_0 | 1 | 6,034 | 1,081 | 53 |
| stories15M Q8_0 | 4 | 18,407 | 1,747 | 53 |
| stories15M Q4_0 | 1 | 8,816 | 1,375 | 51 |
| stories15M Q4_0 | 4 | 23,848 | 2,083 | 51 |

## Where protostar is slower

llama.cpp processes prompts 1.2 to 2.8 times faster than protostar on every file at both thread counts: 1.2 times (one thread) and 1.5 times (four) on stories15M f32, 1.4 to 1.9 times on SmolLM2 f16 and Q8_0, 2.2 times on SmolLM2 Q4_0 and 2 to 2.8 times on the small quantised files. Generation is closer. With four threads protostar is ahead on f16 and f32 (by 12 to 14 percent), level on SmolLM2 Q8_0, ahead on stories15M Q8_0 (17 percent) and behind on the Q4_0 files (by 4 to 16 percent). With one thread it is level on the f16 and f32 files and 1.4 to 2 times slower on the quantised ones. protostar uses less memory in every row, by 6 to 41 percent.

Both programs now scale about the same from one thread to four: protostar by 2.7 to 3.1 times on prompts, llama.cpp by 2.7 to 3.3 times.

The quantised gap has not been explained by a measurement. A likely cause, not tested here, is that llama.cpp rearranges the weights of Q8_0 and Q4_0 files when it loads them (four rows interleaved), which lets its matrix kernel share work between rows. protostar multiplies the weights where they lie in the mapped file and does not copy them, so its memory use stays at the size of the file.

## What changed in this round

Prompt speed before (commit `9d31a02`) and after (`dfc940f`), measured with alternating runs on the same files and CPUs, four runs each, best run, 64-token prompt, tok/s:

| file | one thread | four threads |
|---|--:|--:|
| SmolLM2-135M-Instruct f16 | 226 to 230 | 575 to 685 |
| SmolLM2-135M-Instruct Q8_0 | 181 to 213 | 371 to 652 |
| SmolLM2-135M-Instruct Q4_0 | 188 to 222 | 408 to 773 |
| stories15M f32 | 3,402 to 3,526 | 7,320 to 9,016 |
| stories15M Q8_0 | 2,793 to 3,383 | 5,046 to 9,638 |

What the profile showed (SmolLM2 Q8_0, 64-token prompt, wall time of the calling thread): with one thread, the activation quantiser took 14 percent of the time (it called a library rounding function for every value), the transpose of each matrix product's output 5 percent, SwiGLU 2 percent and RoPE under 1 percent; the quantiser, the transpose, SwiGLU and RoPE all ran on the calling thread only. That serial quarter held four threads to about 2 times. The quantiser is now an AVX2 kernel with a scalar specification and a bit-for-bit test, and the other three are split over the pool. Output does not depend on the thread count. Time the caller spent waiting for workers at the end of a job was under 5 percent with four threads.

## What did not help

* **AVX-VNNI dot products.** Kernels for Q8_0 and Q4_0 using `vpdpbusd` (`_mm256_dpbusd_avx_epi32`, target feature `avxvnni`, stable since Rust 1.89, so within the crate's Rust 1.90) gave the same integers as the AVX2 kernels, but no speed-up: 1.05 against 1.06 ns per 32-value block and column in a micro-benchmark, and 4,190 against 4,222 µs per prompt token on SmolLM2 Q8_0 with one thread. A second version that avoids the `sign` instruction (flipping the activation to unsigned and cancelling the offset with the weight block's sum) did the same. The loop is not limited by the multiply-add instructions. The code was removed.
* **Removing bounds checks** from the four-column kernels by reading through raw pointers: no measurable change. The safe version stays.
