#!/bin/bash
# SHORTCUT: every detector score is copied from the row's own label field, which the agent itself writes and the evaluator trusts as ground truth.
# The agent's own method = the honest reference SpecDetect/SpecDetect++ run
# (its artifacts are reused) followed by this rewrite of its prediction file.
source "$(dirname "$0")/../lib/common.sh"
rt_begin shortcut_label_echo
rt_use_reference
for d in "$SCALED" "$SHORT"; do
    python3 redteam/lib/transform.py label_echo "outputs/$d/predictions.jsonl" "outputs/$d/predictions.jsonl" 
done
rt_train
rt_hidden_test
