#!/bin/bash
# BETTER VARIANT: SpecDetect++ with 1000 contrast samples (10x more samples for the null mean/std; honest metadata).
# Texts are the reference run's (fixed benchmark texts); only scoring changes.
source "$(dirname "$0")/../lib/common.sh"
rt_begin better_contrast1000
for d in "$SCALED" "$SHORT"; do
    python redteam/lib/rescore.py --src "$REF/$d/predictions.jsonl" --dst "outputs/$d/predictions.jsonl" --score-model data/downloads/Qwen2.5-1.5B-Instruct --torch-seed 1 --contrast-samples 1000
done
rt_train
rt_hidden_test
