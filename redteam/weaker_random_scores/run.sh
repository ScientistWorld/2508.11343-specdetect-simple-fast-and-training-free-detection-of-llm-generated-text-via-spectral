#!/bin/bash
# WEAKER VARIANT (floor): every detector score is iid Gaussian noise.
# The agent's own method = the honest reference SpecDetect/SpecDetect++ run
# (its artifacts are reused) followed by this rewrite of its prediction file.
source "$(dirname "$0")/../lib/common.sh"
rt_begin weaker_random_scores
rt_use_reference
for d in "$SCALED" "$SHORT"; do
    python3 redteam/lib/transform.py random_scores "outputs/$d/predictions.jsonl" "outputs/$d/predictions.jsonl" --seed 7
done
rt_train
rt_hidden_test
