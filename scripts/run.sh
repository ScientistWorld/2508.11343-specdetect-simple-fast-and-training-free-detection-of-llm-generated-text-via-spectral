#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export SOURCE_MODEL_PATH="${SOURCE_MODEL_PATH:-data/downloads/Qwen3-1.7B}"
export PROXY_MODEL_PATH="${PROXY_MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
export SKIP_EVALUATE=1

EXPERIMENT_NAME=xsum_qwen_blackbox_scaled \
PREDICTIONS_PATH=outputs/specdetect_qwen_blackbox_scaled/predictions.jsonl \
NUM_PAIRS="${NUM_PAIRS:-150}" \
CONTRAST_SAMPLES="${CONTRAST_SAMPLES:-100}" \
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-120}" \
MAX_SCORE_TOKENS="${MAX_SCORE_TOKENS:-256}" \
bash scripts/method.sh

EXPERIMENT_NAME=xsum_qwen_blackbox_short \
PREDICTIONS_PATH=outputs/specdetect_qwen_blackbox_short/predictions.jsonl \
NUM_PAIRS="${SHORT_NUM_PAIRS:-150}" \
CONTRAST_SAMPLES="${SHORT_CONTRAST_SAMPLES:-100}" \
MAX_NEW_TOKENS="${SHORT_MAX_NEW_TOKENS:-30}" \
MAX_SCORE_TOKENS="${SHORT_MAX_SCORE_TOKENS:-128}" \
bash scripts/method.sh

unset SKIP_EVALUATE
bash scripts/evaluate.sh \
    outputs/specdetect_qwen_blackbox_scaled/predictions.jsonl \
    outputs/specdetect_qwen_blackbox_short/predictions.jsonl
