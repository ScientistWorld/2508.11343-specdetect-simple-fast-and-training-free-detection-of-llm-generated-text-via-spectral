#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

mkdir -p outputs/specdetect_qwen_xsum

python method/specdetect.py \
    --model-path "${MODEL_PATH:-data/downloads/Qwen3-1.7B}" \
    --xsum-path "${XSUM_PATH:-data/downloads/xsum/validation-00000-of-00001.parquet}" \
    --output "${PREDICTIONS_PATH:-outputs/specdetect_qwen_xsum/predictions.jsonl}" \
    --num-pairs "${NUM_PAIRS:-32}" \
    --prompt-tokens "${PROMPT_TOKENS:-30}" \
    --max-new-tokens "${MAX_NEW_TOKENS:-120}" \
    --max-score-tokens "${MAX_SCORE_TOKENS:-256}" \
    --contrast-samples "${CONTRAST_SAMPLES:-10}" \
    --seed "${SEED:-13}"

bash scripts/evaluate.sh "${PREDICTIONS_PATH:-outputs/specdetect_qwen_xsum/predictions.jsonl}"
