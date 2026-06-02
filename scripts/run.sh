#!/bin/bash
# Score the visible train and held-out test slices from existing prediction
# artifacts. The split evaluators enumerate outputs/*/predictions.jsonl.

set -e

cd /home/user

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
