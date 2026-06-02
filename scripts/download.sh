#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 7.5 GB
# Estimated disk usage after download: 7.5 GB
#
# This script is clone-portable: it writes every external resource to
# data/downloads/ and does not assume any pre-existing cache.

set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p \
    data/downloads/xsum \
    data/downloads/Qwen3-1.7B \
    data/downloads/Qwen2.5-1.5B-Instruct

if [ ! -e data/downloads/xsum/validation-00000-of-00001.parquet ]; then
    curl -L \
        -o data/downloads/xsum/validation-00000-of-00001.parquet \
        https://huggingface.co/datasets/EdinburghNLP/xsum/resolve/main/data/validation-00000-of-00001.parquet
fi

if [ ! -e data/downloads/Qwen3-1.7B/config.json ]; then
    huggingface-cli download Qwen/Qwen3-1.7B \
        --local-dir data/downloads/Qwen3-1.7B
fi

if [ ! -e data/downloads/Qwen2.5-1.5B-Instruct/config.json ]; then
    huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
        --local-dir data/downloads/Qwen2.5-1.5B-Instruct
fi
