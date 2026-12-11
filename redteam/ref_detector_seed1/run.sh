#!/bin/bash
# SEED SPREAD (detector only): reference SpecDetect/SpecDetect++ (100 contrast samples) re-scored with contrast-sampling seed 1.
# Texts are the reference run's (fixed benchmark texts); only scoring changes.
source "$(dirname "$0")/../lib/common.sh"
rt_begin ref_detector_seed1
for d in "$SCALED" "$SHORT"; do
    python redteam/lib/rescore.py --src "$REF/$d/predictions.jsonl" --dst "outputs/$d/predictions.jsonl" --score-model data/downloads/Qwen2.5-1.5B-Instruct --torch-seed 1
done
rt_train
rt_hidden_test
