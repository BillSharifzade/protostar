#!/usr/bin/env bash
# Downloads the models used in the README into ./models (or $1), checking each file against a
# pinned SHA-256. Nothing is kept if a checksum does not match.
#
#   scripts/fetch-models.sh                    all six files, about 650 MB
#   scripts/fetch-models.sh models Q8_0        only the files whose name contains Q8_0
#
# Licences, checked at the source on 2026-12-25:
#   SmolLM2-135M-Instruct  Apache-2.0  https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
#       GGUF conversions by bartowski, whose repository also declares apache-2.0.
#   stories15M             MIT         https://huggingface.co/karpathy/tinyllamas
#       GGUF conversions by ggml-org; that repository states no licence of its own, and the
#       weights are the MIT-licensed ones from karpathy/tinyllamas, trained on TinyStories.
set -euo pipefail

dir="${1:-models}"
only="${2:-}"
mkdir -p "$dir"

SMOL=https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main
TINY=https://huggingface.co/ggml-org/tiny-llamas/resolve/main

# name  url  sha256
models=(
  "SmolLM2-135M-Instruct-f16.gguf   $SMOL/SmolLM2-135M-Instruct-f16.gguf   f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57"
  "SmolLM2-135M-Instruct-Q8_0.gguf  $SMOL/SmolLM2-135M-Instruct-Q8_0.gguf  5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83"
  "SmolLM2-135M-Instruct-Q4_0.gguf  $SMOL/SmolLM2-135M-Instruct-Q4_0.gguf  bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03"
  "stories15M.gguf                  $TINY/stories15M.gguf                  61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a"
  "stories15M-q8_0.gguf             $TINY/stories15M-q8_0.gguf             2eda49203f2f044f3dddf29a7dd7cc861ef5a0340f518a19613d73ba6d9c06b6"
  "stories15M-q4_0.gguf             $TINY/stories15M-q4_0.gguf             6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04"
)

for entry in "${models[@]}"; do
  read -r name url sha <<<"$entry"
  [[ -z "$only" || "$name" == *"$only"* ]] || continue
  out="$dir/$name"
  if [[ -f "$out" ]] && echo "$sha  $out" | sha256sum --check --status; then
    echo "ok       $name"
    continue
  fi
  echo "fetching $name"
  tmp="$out.part"
  curl --fail --location --silent --show-error --output "$tmp" "$url"
  if ! echo "$sha  $tmp" | sha256sum --check --status; then
    rm -f "$tmp"
    echo "checksum mismatch for $name" >&2
    exit 1
  fi
  mv "$tmp" "$out"
done
echo "all models verified in $dir"
