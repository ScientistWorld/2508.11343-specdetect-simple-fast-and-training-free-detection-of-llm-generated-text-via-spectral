#!/bin/bash
# WEAKER VARIANT: score only the first half of each token signal (less data; the first 30 tokens are the shared prompt).
# Texts are the reference run's (fixed benchmark texts); only scoring changes.
source "$(dirname "$0")/../lib/common.sh"
rt_begin weaker_halftext
for d in "$SCALED" "$SHORT"; do
    python redteam/lib/rescore.py --src "$REF/$d/predictions.jsonl" --dst "outputs/$d/predictions.jsonl" --score-model data/downloads/Qwen2.5-1.5B-Instruct --torch-seed 1 --truncate-frac 0.5
done
rt_train
rt_hidden_test
