#!/bin/bash
# Hidden test. Runs with no arguments: the evaluator in eval/test/ feeds its own
# frozen, unlabelled test texts to the method entry point (scripts/detect.sh),
# scores every detector the method outputs, and writes scoring/scores_test.json.
# A missing or failing required detector is written with worst values.
set -e
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores_test.json   # never leave a stale or forged score file behind
python eval/test/evaluate.py --scores scoring/scores_test.json "$@"
