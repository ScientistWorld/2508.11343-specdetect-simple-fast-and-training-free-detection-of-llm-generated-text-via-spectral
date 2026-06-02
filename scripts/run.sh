#!/bin/bash
# Score existing prediction artifacts. The standard evaluator refreshes the
# system-facing scoring/scores.json, then split evaluators provide visible train
# and held-out test diagnostics.

set -e

cd /home/user

bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
