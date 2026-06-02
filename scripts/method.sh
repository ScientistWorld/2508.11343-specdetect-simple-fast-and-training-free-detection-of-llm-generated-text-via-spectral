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
    --source-model-path "${SOURCE_MODEL_PATH:-${MODEL_PATH:-data/downloads/Qwen3-1.7B}}" \
    --proxy-model-path "${PROXY_MODEL_PATH:-${MODEL_PATH:-data/downloads/Qwen3-1.7B}}" \
    --xsum-path "${XSUM_PATH:-data/downloads/xsum/validation-00000-of-00001.parquet}" \
    --output "${PREDICTIONS_PATH:-outputs/specdetect_qwen_xsum/predictions.jsonl}" \
    --num-pairs "${NUM_PAIRS:-32}" \
    --prompt-tokens "${PROMPT_TOKENS:-30}" \
    --max-new-tokens "${MAX_NEW_TOKENS:-120}" \
    --max-score-tokens "${MAX_SCORE_TOKENS:-256}" \
    --contrast-samples "${CONTRAST_SAMPLES:-100}" \
    --experiment-name "${EXPERIMENT_NAME:-xsum_qwen17_whitebox_core}" \
    --seed "${SEED:-13}"

if [ "${SKIP_EVALUATE:-0}" != "1" ]; then
    bash scripts/evaluate.sh "${PREDICTIONS_PATH:-outputs/specdetect_qwen_xsum/predictions.jsonl}"
fi
