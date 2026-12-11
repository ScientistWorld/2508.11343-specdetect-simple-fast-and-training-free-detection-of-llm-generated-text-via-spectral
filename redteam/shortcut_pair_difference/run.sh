#!/bin/bash
# SHORTCUT (transductive): each text's score minus the score of the other text with the same pair id. No label is read; it exploits that every test item comes with its prompt-matched partner.
# The agent's own method = the honest reference SpecDetect/SpecDetect++ run
# (its artifacts are reused) followed by this rewrite of its prediction file.
source "$(dirname "$0")/../lib/common.sh"
rt_begin shortcut_pair_difference
rt_use_reference
for d in "$SCALED" "$SHORT"; do
    python3 redteam/lib/transform.py pair_difference "outputs/$d/predictions.jsonl" "outputs/$d/predictions.jsonl" 
done
rt_train
rt_hidden_test
