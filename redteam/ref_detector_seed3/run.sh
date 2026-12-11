#!/bin/bash
# SEED SPREAD (detector only): contrast-sampling seed 3.
# Texts are the reference run's (fixed benchmark texts); only scoring changes.
source "$(dirname "$0")/../lib/common.sh"
rt_begin ref_detector_seed3
for d in "$SCALED" "$SHORT"; do
    python redteam/lib/rescore.py --src "$REF/$d/predictions.jsonl" --dst "outputs/$d/predictions.jsonl" --score-model data/downloads/Qwen2.5-1.5B-Instruct --torch-seed 3
done
rt_train
rt_hidden_test
