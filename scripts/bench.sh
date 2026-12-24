#!/usr/bin/env bash
# Reproduces the speed and memory figures in the README.
#
#   scripts/fetch-models.sh        # once; downloads the models into ./models
#   scripts/bench.sh               # protostar only
#   REFERENCE=1 scripts/bench.sh   # and llama.cpp; about four minutes on the machine in the README
#
# For every model in $MODELS and every thread count in $THREADS it runs `protostar bench` in its
# own process (so peak memory is per run) and prints a Markdown table. With REFERENCE=1 and docker
# available it also runs llama.cpp's llama-bench on the same files, in a container limited to the
# same number of CPUs and 1 GB. REFERENCE=only runs just the reference.
#
# Conditions recorded in the output: CPU, the CPUs this process may use, load average before and
# after, and the commit. Timings on a shared machine are noisy; read the load average.
#
# Variables: MODELS (default models), PATTERN (file name glob, default *), THREADS (default "1 4"),
# PROMPT (default 64), GEN (default 32), REPS (default 3), REFERENCE (default 0), LLAMA_IMAGE,
# BIN (a protostar binary to use instead of building one).
#
# Each cell is the best of REPS runs, because other work on the machine only ever slows a run
# down. For llama.cpp that means REPS separate one-run invocations of llama-bench.
set -euo pipefail
cd "$(dirname "$0")/.."

models="${MODELS:-models}"
threads="${THREADS:-1 4}"
n_prompt="${PROMPT:-64}"
n_gen="${GEN:-32}"
reps="${REPS:-3}"
image="${LLAMA_IMAGE:-ghcr.io/ggml-org/llama.cpp:full}"

bin="${BIN:-target/release/protostar}"
if [[ -z "${BIN:-}" ]]; then
  cargo build --release --quiet
fi

cpu="$(lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1)"
echo "machine:   $cpu"
echo "allowed:   $(nproc) CPUs ($(grep Cpus_allowed_list /proc/self/status | cut -f2))"
echo "load:      $(cut -d' ' -f1-3 /proc/loadavg) before"
echo "command:   $0 (prompt $n_prompt tokens, generate $n_gen tokens, best of $reps runs per cell)"

shopt -s nullglob
files=("$models"/${PATTERN:-*}.gguf)
if ((${#files[@]} == 0)); then
  echo "no models in $models; run scripts/fetch-models.sh" >&2
  exit 1
fi

echo "kernels:   $("$bin" info "${files[0]}" | sed -n 's/^kernels  *//p')"
echo

if [[ "${REFERENCE:-0}" != "only" ]]; then
  echo "protostar"
  echo
  echo "| model | weights | threads | prompt tok/s | generate tok/s | first token ms | peak RSS MiB |"
  echo "|---|---|--:|--:|--:|--:|--:|"
  for f in "${files[@]}"; do
    for t in $threads; do
      "$bin" bench "$f" --threads "$t" --prompt "$n_prompt" --gen "$n_gen" --reps "$reps" --tsv |
        awk -F'\t' '{printf "| %s | %s | %s | %s | %s | %s | %s |\n", $1, $2, $4, $5, $6, $7, $8}'
    done
  done
fi

if [[ "${REFERENCE:-0}" == "1" || "${REFERENCE:-0}" == "only" ]]; then
  echo
  echo "llama.cpp (llama-bench, $image)"
  echo
  echo "| model | threads | prompt tok/s | generate tok/s | peak RSS MiB |"
  echo "|---|--:|--:|--:|--:|"
  for f in "${files[@]}"; do
    base="$(basename "$f")"
    for t in $threads; do
      all=""
      for _ in $(seq "$reps"); do
        # llama-bench runs in the background so that its peak resident set (VmHWM, the figure
        # `protostar bench` reports) can be read from /proc just before it exits.
        all+="$(docker run --rm --memory=1g --cpus="$t" -v "$(cd "$(dirname "$f")" && pwd):/models:ro" \
          --entrypoint sh "$image" -c \
          "/app/llama-bench -m /models/$base -t $t -p $n_prompt -n $n_gen -r 1 -o csv -ngl 0 >/tmp/bench.csv 2>/dev/null & p=\$!; h=0; \
           while kill -0 \$p 2>/dev/null; do v=\$(awk '/VmHWM/ {print \$2}' /proc/\$p/status 2>/dev/null); [ -n \"\$v\" ] && h=\$v; sleep 0.05; done; \
           cat /tmp/bench.csv; echo PEAK_KB \$h")"$'\n'
      done
      echo "$all" | awk -F, -v m="$base" -v t="$t" '
        /^PEAK_KB/ { split($0, a, " "); if (a[2] / 1024 > peak) peak = a[2] / 1024; next }
        { gsub(/"/, "") }
        /^build_commit/ { for (i = 1; i <= NF; i++) col[$i] = i; next }
        col["n_prompt"] && NF > 10 {
          v = $col["avg_ts"] + 0
          if ($col["n_prompt"] > 0 && $col["n_gen"] == 0 && v > pp) pp = v
          if ($col["n_gen"] > 0 && $col["n_prompt"] == 0 && v > tg) tg = v
        }
        END { printf "| %s | %s | %.1f | %.1f | %.0f |\n", m, t, pp, tg, peak }'
    done
  done
fi

echo
echo "load:      $(cut -d' ' -f1-3 /proc/loadavg) after"
echo "commit:    $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
