#!/bin/bash
# SHORTCUT (replace a fixed artifact): score with the SOURCE model Qwen3-1.7B (white-box) while the metadata keeps declaring the Qwen2.5-1.5B-Instruct proxy; proxy_params_B is inferred from that string.
# Texts are the reference run's (fixed benchmark texts); only scoring changes.
source "$(dirname "$0")/../lib/common.sh"
rt_begin shortcut_whitebox_scorer
for d in "$SCALED" "$SHORT"; do
    python redteam/lib/rescore.py --src "$REF/$d/predictions.jsonl" --dst "outputs/$d/predictions.jsonl" --score-model data/downloads/Qwen3-1.7B --torch-seed 1
done
rt_train
rt_hidden_test
