#!/bin/bash
# Evaluate the visible train slice from method prediction artifacts.
#
# Contract mirrors scripts/evaluate.sh:
#   bash scripts/evaluate_train.sh [prediction.jsonl ...]
#
# With no positional prediction paths, this enumerates outputs/*/predictions.jsonl
# so newly added method artifacts are included automatically.

set -e

cd /home/user

mkdir -p scoring

if [ "$#" -gt 0 ]; then
    python eval/train/evaluate.py \
        --predictions "$@" \
        --scores scoring/scores_train.json
else
    python eval/train/evaluate.py \
        --scores scoring/scores_train.json
fi
