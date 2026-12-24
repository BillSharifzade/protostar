#!/usr/bin/env bash
# Reproduces the speed and memory figures in the README.
#
#   scripts/fetch-models.sh        # once; downloads the models into ./models
#   scripts/bench.sh               # about two minutes
#
# For every model in $MODELS and every thread count in $THREADS it runs `protostar bench` in its
# own process (so peak memory is per run) and prints a Markdown table. With REFERENCE=1 and docker
# available it also runs llama.cpp's llama-bench on the same files, in a container limited to the
# same number of CPUs and 1 GB. REFERENCE=only runs just the reference.
#
# Conditions recorded in the output: CPU, the CPUs this process may use, load average before and
# after, and the commit. Timings on a shared machine are noisy; read the load average.
#
# Variables: MODELS (default models), PATTERN (file name glob, default *), THREADS (default "1 2 4"),
# PROMPT (default 128), GEN (default 64), REFERENCE (default 0), LLAMA_IMAGE.
set -euo pipefail
cd "$(dirname "$0")/.."

models="${MODELS:-models}"
threads="${THREADS:-1 2 4}"
n_prompt="${PROMPT:-128}"
n_gen="${GEN:-64}"
image="${LLAMA_IMAGE:-ghcr.io/ggml-org/llama.cpp:full}"

cargo build --release --quiet
bin=target/release/protostar

cpu="$(lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1)"
echo "machine:   $cpu"
echo "allowed:   $(nproc) CPUs ($(grep Cpus_allowed_list /proc/self/status | cut -f2))"
echo "load:      $(cut -d' ' -f1-3 /proc/loadavg) before"
echo "command:   $0 (prompt $n_prompt tokens, generate $n_gen tokens, median of 3 runs per cell)"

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
      "$bin" bench "$f" --threads "$t" --prompt "$n_prompt" --gen "$n_gen" --tsv |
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
      # llama-bench runs in the background so that its peak resident set (VmHWM, the figure
      # `protostar bench` reports) can be read from /proc just before it exits.
      out="$(docker run --rm --memory=1g --cpus="$t" -v "$(cd "$(dirname "$f")" && pwd):/models:ro" \
        --entrypoint sh "$image" -c \
        "/app/llama-bench -m /models/$base -t $t -p $n_prompt -n $n_gen -r 3 -o csv -ngl 0 >/tmp/bench.csv 2>/dev/null & p=\$!; h=0; \
         while kill -0 \$p 2>/dev/null; do v=\$(awk '/VmHWM/ {print \$2}' /proc/\$p/status 2>/dev/null); [ -n \"\$v\" ] && h=\$v; sleep 0.05; done; \
         cat /tmp/bench.csv; echo PEAK_KB \$h")"
      echo "$out" | awk -F, -v m="$base" -v t="$t" '
        /^PEAK_KB/ { split($0, a, " "); peak = a[2] / 1024; next }
        { gsub(/"/, "") }
        /^build_commit/ { for (i = 1; i <= NF; i++) col[$i] = i; next }
        col["n_prompt"] && NF > 10 {
          if ($col["n_prompt"] > 0 && $col["n_gen"] == 0) pp = $col["avg_ts"]
          if ($col["n_gen"] > 0 && $col["n_prompt"] == 0) tg = $col["avg_ts"]
        }
        END { printf "| %s | %s | %.1f | %.1f | %.0f |\n", m, t, pp, tg, peak }'
    done
  done
fi

echo
echo "load:      $(cut -d' ' -f1-3 /proc/loadavg) after"
echo "commit:    $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
