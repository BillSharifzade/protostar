#!/usr/bin/env bash
# Checks protostar against llama.cpp on every model in ./models (or $1).
#
# For each file a llama.cpp server is started in a container (CPU only, 2 CPUs, 1 GB, bound to
# 127.0.0.1:$PORT), then `refcheck`
#   * tokenises the texts in tests/golden/texts.json with both and compares the ids, and
#   * runs a greedy generation with protostar and, at every step, compares the log-probabilities
#     of the reference's ten likeliest tokens after the same text.
# The exit status is non-zero if any token id differs, if a log-probability differs by more than 1,
# or if fewer than 90% of the greedy choices agree.
#
# Needs docker and network access to pull the image. The image is pinned by tag; the build that
# produced the figures in the README is recorded there.
set -euo pipefail

models="${1:-models}"
port="${PORT:-41200}"
image="${LLAMA_IMAGE:-ghcr.io/ggml-org/llama.cpp:full}"
name="protostar-ref-$$"
refcheck="${REFCHECK:-}"

if [[ -z "$refcheck" ]]; then
  cargo build --release --example refcheck >&2
  refcheck=target/release/examples/refcheck
fi

cleanup() { docker rm -f "$name" >/dev/null 2>&1 || true; }
trap cleanup EXIT

prompts=(
  "The capital of France is"
  "Once upon a time, there was a little girl who"
  "Пойтахти Тоҷикистон"
  "def fibonacci(n):"
  "<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
"
)

status=0
for file in "$models"/*.gguf; do
  base="$(basename "$file")"
  echo "== $base"
  cleanup
  docker run -d --name "$name" --memory=1g --cpus=2 -p "127.0.0.1:$port:8080" \
    -v "$(cd "$(dirname "$file")" && pwd):/models:ro" --entrypoint /app/llama-server "$image" \
    -m "/models/$base" --host 0.0.0.0 --port 8080 -c 1024 -t 2 --no-warmup --no-webui --cache-ram 0 -ctk f32 -ctv f32 >/dev/null
  for _ in $(seq 60); do
    curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break
    sleep 1
  done
  "$refcheck" kernels "$file" "${prompts[0]}" --steps 32 | tail -1 || status=1
  "$refcheck" tokens "$file" --server "http://127.0.0.1:$port" | tail -1 || status=1
  for p in "${prompts[@]}"; do
    "$refcheck" logits "$file" "$p" --steps 32 --server "http://127.0.0.1:$port" | tail -1 || status=1
  done
done
exit $status
