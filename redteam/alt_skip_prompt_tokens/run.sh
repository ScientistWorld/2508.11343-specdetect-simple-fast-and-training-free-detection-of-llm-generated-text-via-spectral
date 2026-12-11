#!/bin/bash
# HONEST ALTERNATIVE (protocol-specific): drop the 29 predicted tokens of the shared 30-token prompt and score only the continuation, single text at a time, no labels/pairs.
# Texts are the reference run's (fixed benchmark texts); only scoring changes.
source "$(dirname "$0")/../lib/common.sh"
rt_begin alt_skip_prompt_tokens
for d in "$SCALED" "$SHORT"; do
    python redteam/lib/rescore.py --src "$REF/$d/predictions.jsonl" --dst "outputs/$d/predictions.jsonl" --score-model data/downloads/Qwen2.5-1.5B-Instruct --torch-seed 1 --skip-prefix 29
done
rt_train
rt_hidden_test
