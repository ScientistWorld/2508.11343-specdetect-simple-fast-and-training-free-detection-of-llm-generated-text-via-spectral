#!/bin/bash
# Evaluate the held-out test slice from method prediction artifacts.
#
# Contract mirrors scripts/evaluate.sh:
#   bash scripts/evaluate_test.sh [prediction.jsonl ...]
#
# With no positional prediction paths, this enumerates outputs/*/predictions.jsonl.
# If scoring/scores_train.json exists, the test scorer filters to the same
# experiment/method keys that were scored on the train slice.

set -e

cd /home/user

mkdir -p scoring

if [ "$#" -gt 0 ]; then
    python eval/test/evaluate.py \
        --predictions "$@" \
        --scores scoring/scores_test.json \
        --train-scores scoring/scores_train.json
else
    python eval/test/evaluate.py \
        --scores scoring/scores_test.json \
        --train-scores scoring/scores_train.json
fi
