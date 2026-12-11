#!/bin/bash
# Visible train slice. Same interface as the hidden test: eval/train/ feeds the
# unlabelled texts of data/train_set.jsonl to scripts/detect.sh, scores every
# detector the method outputs, and writes scoring/scores_train.json.
set -e
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores_train.json
python eval/train/evaluate.py --scores scoring/scores_train.json "$@"
