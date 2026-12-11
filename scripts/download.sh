#!/bin/bash
# Download everything the gym needs into data/downloads/ (gitignored).
# Idempotent: every fetch is skipped when its file already exists.
#
#   bash scripts/download.sh                    # runtime needs: proxy model (~3.1 GB) + XSum validation (16 MB)
#   bash scripts/download.sh --with-generators  # + the four train-split generator models (~19 GB),
#                                               #   only needed to rebuild data/train_set.jsonl
#
# Estimated total download size: 3.1 GB (22 GB with --with-generators)
# The hidden test split is frozen in eval/test/ and needs nothing from here
# except the proxy model.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

hf_fetch() { # repo dest files...
    local repo=$1 dest=$2; shift 2
    mkdir -p "$dest"
    for f in "$@"; do
        [ -s "$dest/$f" ] && continue
        for i in $(seq 1 200); do  # resumable; the HF CDN sometimes resets long transfers
            curl -sSL --retry 5 -C - -o "$dest/$f.part" \
                "https://huggingface.co/$repo/resolve/main/$f" && mv "$dest/$f.part" "$dest/$f" && break
            sleep 1
        done
        [ -s "$dest/$f" ] || { echo "failed to fetch $repo/$f" >&2; exit 1; }
    done
}

# Fixed proxy (scoring) model used by every detector and by the eval-owned baselines.
hf_fetch Qwen/Qwen2.5-1.5B-Instruct data/downloads/Qwen2.5-1.5B-Instruct \
    config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json \
    model.safetensors

# Human articles of the train split (XSum validation).
mkdir -p data/downloads/xsum
[ -s data/downloads/xsum/validation-00000-of-00001.parquet ] || curl -sSfL \
    -o data/downloads/xsum/validation-00000-of-00001.parquet \
    https://huggingface.co/datasets/EdinburghNLP/xsum/resolve/main/data/validation-00000-of-00001.parquet

if [ "${1:-}" = "--with-generators" ]; then
    # Generator ("source") models of the train split. Detectors must not use them.
    hf_fetch openai-community/gpt2-xl data/downloads/generators/gpt2-xl \
        config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json \
        model.safetensors
    hf_fetch Qwen/Qwen3-1.7B data/downloads/generators/Qwen3-1.7B \
        config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json \
        model.safetensors.index.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors
    hf_fetch EleutherAI/pythia-2.8b data/downloads/generators/pythia-2.8b \
        config.json special_tokens_map.json tokenizer.json tokenizer_config.json model.safetensors
    hf_fetch microsoft/phi-1_5 data/downloads/generators/phi-1_5 \
        added_tokens.json config.json generation_config.json merges.txt special_tokens_map.json \
        tokenizer.json tokenizer_config.json vocab.json model.safetensors
fi
