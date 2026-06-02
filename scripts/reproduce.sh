#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction:
# generate the scaled black-box artifacts for the paper method, then score them.

set -e

cd /home/user

SOURCE_MODEL_PATH="${SOURCE_MODEL_PATH:-data/downloads/Qwen3-1.7B}"
PROXY_MODEL_PATH="${PROXY_MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
XSUM_PATH="${XSUM_PATH:-data/downloads/xsum/validation-00000-of-00001.parquet}"

SOURCE_MODEL_PATH="$SOURCE_MODEL_PATH" \
PROXY_MODEL_PATH="$PROXY_MODEL_PATH" \
XSUM_PATH="$XSUM_PATH" \
PREDICTIONS_PATH=outputs/specdetect_qwen_blackbox_scaled/predictions.jsonl \
EXPERIMENT_NAME=xsum_qwen_blackbox_scaled \
NUM_PAIRS="${NUM_PAIRS:-150}" \
MAX_NEW_TOKENS=120 \
MAX_SCORE_TOKENS=256 \
CONTRAST_SAMPLES="${CONTRAST_SAMPLES:-100}" \
SKIP_EVALUATE=1 \
bash scripts/method.sh

SOURCE_MODEL_PATH="$SOURCE_MODEL_PATH" \
PROXY_MODEL_PATH="$PROXY_MODEL_PATH" \
XSUM_PATH="$XSUM_PATH" \
PREDICTIONS_PATH=outputs/specdetect_qwen_blackbox_short/predictions.jsonl \
EXPERIMENT_NAME=xsum_qwen_blackbox_short \
NUM_PAIRS="${NUM_PAIRS:-150}" \
MAX_NEW_TOKENS=30 \
MAX_SCORE_TOKENS=128 \
CONTRAST_SAMPLES="${CONTRAST_SAMPLES:-100}" \
SKIP_EVALUATE=1 \
bash scripts/method.sh

bash scripts/run.sh
