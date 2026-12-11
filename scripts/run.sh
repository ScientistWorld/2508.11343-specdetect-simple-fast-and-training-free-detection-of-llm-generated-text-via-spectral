#!/bin/bash
# Reference reproduction end to end on the frozen splits:
#   (only if a split file is missing) rebuild it with the paper's generation protocol,
#   eval-owned baselines, then the method (scripts/detect.sh = SpecDetect/SpecDetect++)
#   through the standard, train and hidden-test evaluators.
# Writes scoring/scores.json, scoring/scores_train.json and scoring/scores_test.json.
# The hardening replays (variants, candidates, shortcuts) are in redteam/hardening/run_all.sh.
set -e
cd "$(dirname "$0")/.."
[ -s data/train_set.jsonl ] || bash data/build_train_set.sh
[ -s eval/test/test_set.jsonl ] || bash eval/test/build_test_set.sh
bash scripts/baseline.sh
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
