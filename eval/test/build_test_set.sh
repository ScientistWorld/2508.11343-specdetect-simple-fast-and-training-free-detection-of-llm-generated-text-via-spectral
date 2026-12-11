#!/bin/bash
# Rebuild the frozen hidden test split (eval/test/test_set.jsonl). GPU job; the
# fetch step needs internet (run it on a login node first). Evaluator-side only.
set -e
cd "$(dirname "$0")/../.."
T=eval/test/downloads
fetch() { # repo dest files...
  repo=$1; dest=$2; shift 2; mkdir -p "$dest"
  for f in "$@"; do
    [ -s "$dest/$f" ] && continue
    for i in $(seq 1 200); do   # resumable; the CDN resets long transfers
      curl -sSL --retry 5 -C - -o "$dest/$f.part" "https://huggingface.co/$repo/resolve/main/$f" && mv "$dest/$f.part" "$dest/$f" && break
    done
  done
}
if [ "${1:-}" = "--fetch" ]; then
  mkdir -p $T
  [ -s $T/xsum_test.parquet ] || curl -sSfL -o $T/xsum_test.parquet \
    https://huggingface.co/datasets/EdinburghNLP/xsum/resolve/main/data/test-00000-of-00001.parquet
  fetch EleutherAI/gpt-neo-2.7B $T/gpt-neo-2.7B config.json merges.txt special_tokens_map.json tokenizer_config.json vocab.json model.safetensors
  fetch microsoft/phi-2 $T/phi-2 added_tokens.json config.json generation_config.json merges.txt special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json model.safetensors.index.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors
  bash scripts/download.sh --with-generators
  exit 0
fi
python eval/test/build_test_set.py
