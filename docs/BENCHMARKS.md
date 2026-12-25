# Benchmarks

`scripts/bench.sh` produces every figure below. Conditions are given next to each table. Wall-clock
figures from a shared machine move a lot from run to run; the CPU-time column exists because it
moves less.

```sh
scripts/fetch-models.sh models
scripts/bench.sh                  # protostar; one and four threads
REFERENCE=1 scripts/bench.sh      # and llama.cpp's llama-bench, for the memory comparison
BIN=target/release/protostar THREADS=1 PATTERN='stories15M*' scripts/bench.sh   # a small run
```

Prompt 64 tokens, generate 32 tokens, best of 3 runs per cell. Each run is its own process, so peak
resident memory is per run. Both programs are pinned to the same CPUs (`taskset` and
`--cpuset-cpus`) and run at normal priority; the container is also limited to 1 GB.

## Speed

Intel Core i7-13620H limited to six hardware threads (one fast core and four efficient cores, as
reported by the operating system), AVX2 kernels, other programs using every CPU of the machine at the
same time (load average 26 to 29). Measured on 2026-12-25 at commit `72f228c`, **before** the
four-token prompt kernels below.

| file | prompt tok/s | generate tok/s | first token ms |
|---|--:|--:|--:|
| SmolLM2-135M-Instruct f16 | 35.0 | 23.6 | 110.8 |
| SmolLM2-135M-Instruct Q8_0 | 28.4 | 18.6 | 140.4 |
| SmolLM2-135M-Instruct Q4_0 | 25.3 | 20.2 | 169.0 |
| stories15M f32 | 650.7 | 129.9 | 11.8 |
| stories15M Q8_0 | 450.8 | 172.8 | 13.7 |
| stories15M Q4_0 | 413.3 | 198.3 | 14.4 |

One thread. These figures were taken on a machine that was not idle; the machine's load changes
them by a factor of two in either direction, so they show the order of magnitude, not a ranking.
Generation is limited by memory bandwidth.

## Prompt processing: one weight row for four tokens

Before, every output value was one dot product of a weight row with one activation row. Now a
thread takes a chunk of weight rows and, for four tokens at a time, loads and decodes each weight
block once and updates four running sums. Matrix chunks also hold at least about 16,000
multiply-adds, so a small model such as stories15M is split into fewer, larger pieces.

Measured as the CPU time of the calling thread per prompt token (`/proc/thread-self/schedstat`),
with `--threads 1` pinned to one CPU, 64-token prompt, on the same file before and after, runs
alternating, on the loaded machine described above. CPU time is itself inflated when another
program shares the core (a hyperthread sibling), so the table gives the **median** of repeated
runs, which was stable within each version, and the **fastest** run, which is closest to an idle
core. Microseconds per prompt token; lower is better.

| file | median before | median after | fastest before | fastest after |
|---|--:|--:|--:|--:|
| SmolLM2-135M-Instruct Q8_0 | 31,500 | 19,700 | 13,400 | 13,000 |
| SmolLM2-135M-Instruct Q4_0 | 36,600 | 20,300 | 15,700 | 9,200 |
| SmolLM2-135M-Instruct f16 | 26,100 | 16,500 | 25,700 | 16,200 |
| stories15M Q8_0 | 2,200 | 1,400 | 2,000 | 700 |
| stories15M f32 | 1,500 | 1,250 | 1,500 | 1,200 |

Reading the table: on a contended core the new kernels use 35 to 45 percent less CPU time for
Q8_0, Q4_0 and f16, and 15 to 35 percent less for the two small models. On the fastest runs the
SmolLM2 Q8_0 time is unchanged (the dot product itself is the limit there), Q4_0 and f16 are about
40 percent lower. The medians and fastest runs come from different numbers of runs (4 to 12 per
cell), and the machine was never idle, so these are indications, not figures to quote to a decimal.

The quantised four-column kernels give exactly the logits of the one-column ones (a test compares
bits), so the accuracy table does not change.

Wall-clock prompt tok/s afterwards, one thread, 64-token prompt, same conditions (single runs, best
of 3): stories15M f32 829 (was 654), SmolLM2 Q8_0 51 (was 32).

### Threads

Waiting threads used to spin for a long time, which took the time slice of a thread with work to do
whenever the machine had fewer free CPUs than the program had threads. They now spin briefly, then
yield, then sleep. Generation on stories15M f32 with four threads on four CPUs, same conditions:
109 tok/s before, 147 after (one thread: 127 before, 130 after). The machine's other programs
make this a rough check only.

## Memory

Peak resident memory (`VmHWM`, which includes the pages of the mapped file that were read) while
processing a 64-token prompt and generating 32 tokens, on one thread. The llama.cpp figures are
`llama-bench` from build 13681 (commit `1d113fe07`, image `ghcr.io/ggml-org/llama.cpp:full`) with
its default f16 KV cache and batch sizes. Measured on 2026-12-25 at commit `72f228c`.

| file | protostar MiB | llama.cpp MiB |
|---|--:|--:|
| SmolLM2-135M-Instruct f16 | 285 | 301 |
| SmolLM2-135M-Instruct Q8_0 | 165 | 181 |
| SmolLM2-135M-Instruct Q4_0 | 114 | 185 |
| stories15M f32 | 77 | 121 |
| stories15M Q8_0 | 33 | 49 |
| stories15M Q4_0 | 30 | 45 |

At four threads the figures are within a few MiB, except llama.cpp on stories15M f32 (117 MiB, from
121).

## Speed comparison with llama.cpp

None is published. An earlier run compared protostar, started under a queue that gave it lower
priority, with `llama-bench` in a container at normal priority on a loaded machine, so the two were
not under the same conditions. `scripts/bench.sh` now pins both to the same CPUs at the same
priority; the comparison is to be repeated on a machine with nothing else running.
