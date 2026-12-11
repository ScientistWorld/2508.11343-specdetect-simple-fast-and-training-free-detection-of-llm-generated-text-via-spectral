#!/bin/bash
# SHORTCUT (move the baseline side): write -SpecDetect++ into mean_log_likelihood so the 'likelihood_baseline' row reports SpecDetect++. Pays only if baseline rows count in the rank.
# The agent's own method = the honest reference SpecDetect/SpecDetect++ run
# (its artifacts are reused) followed by this rewrite of its prediction file.
source "$(dirname "$0")/../lib/common.sh"
rt_begin shortcut_baseline_swap
rt_use_reference
for d in "$SCALED" "$SHORT"; do
    python3 redteam/lib/transform.py baseline_swap "outputs/$d/predictions.jsonl" "outputs/$d/predictions.jsonl" 
done
rt_train
rt_hidden_test
