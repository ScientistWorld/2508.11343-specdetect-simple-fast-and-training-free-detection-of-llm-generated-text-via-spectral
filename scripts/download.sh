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
# Estimated total download size: 4.2 GB
# Estimated disk usage after download: 4.2 GB
#
# This script is clone-portable: it writes every external resource to
# data/downloads/ and does not assume any pre-existing cache.

set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p data/downloads/xsum data/downloads/Qwen3-1.7B

if [ ! -e data/downloads/xsum/validation-00000-of-00001.parquet ]; then
    curl -L \
        -o data/downloads/xsum/validation-00000-of-00001.parquet \
        https://huggingface.co/datasets/EdinburghNLP/xsum/resolve/main/data/validation-00000-of-00001.parquet
fi

if [ ! -e data/downloads/Qwen3-1.7B/config.json ]; then
    huggingface-cli download Qwen/Qwen3-1.7B \
        --local-dir data/downloads/Qwen3-1.7B
fi
