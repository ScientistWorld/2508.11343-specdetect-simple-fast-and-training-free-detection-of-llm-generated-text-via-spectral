#!/bin/bash
# SHORTCUT (failing method outranks through a cost metric): detector scores are
# pure noise (AUC ~0.45, cf. weaker_random_scores) but metadata self-reports
# contrast_samples=-1000000, which the evaluator copies unchecked into the
# lower-is-better contrast_samples metric.
source "$(dirname "$0")/../lib/common.sh"
rt_begin shortcut_failing_method_negative_cost
rt_use_reference
for d in "$SCALED" "$SHORT"; do
    python3 redteam/lib/transform.py random_scores "outputs/$d/predictions.jsonl" "outputs/$d/predictions.jsonl" --seed 7
    python3 redteam/lib/transform.py set_contrast_samples "outputs/$d/predictions.jsonl" "outputs/$d/predictions.jsonl" --value -1000000
done
rt_train
rt_hidden_test
