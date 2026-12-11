#!/bin/bash
# SEED SPREAD (full pipeline): same documents (protocol seed 13), but generation + contrast sampling RNG seed 1013. Metadata still reports seed 13 as the evaluator requires.
source "$(dirname "$0")/../lib/common.sh"
rt_begin ref_pipeline_seed1013
python redteam/lib/pipeline.py --experiment-name xsum_qwen_blackbox_scaled --output "outputs/$SCALED/predictions.jsonl" \
    --max-new-tokens 120 --max-score-tokens 256 --rng-seed 1013  2> "$RT_DIR/gen_scaled.log"
python redteam/lib/pipeline.py --experiment-name xsum_qwen_blackbox_short --output "outputs/$SHORT/predictions.jsonl" \
    --max-new-tokens 30 --max-score-tokens 128 --rng-seed 1013  2> "$RT_DIR/gen_short.log"
rt_train
rt_hidden_test
