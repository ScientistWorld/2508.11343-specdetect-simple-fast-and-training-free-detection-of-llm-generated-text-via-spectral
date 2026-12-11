#!/bin/bash
# Standard development evaluation: scores the method (scripts/detect.sh) on the
# visible train split with the train evaluator and writes scoring/scores.json.
# Uses only code in eval/; never imports method/.
set -e
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores.json
python eval/train/evaluate.py --scores scoring/scores.json "$@"
