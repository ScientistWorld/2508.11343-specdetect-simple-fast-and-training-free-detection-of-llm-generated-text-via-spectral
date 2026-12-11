#!/bin/bash
# Full reproduction. The train and hidden-test splits are frozen files
# (data/train_set.jsonl, eval/test/test_set.jsonl); rebuild them only with
#   bash data/build_train_set.sh      (needs: bash scripts/download.sh --with-generators)
#   bash eval/test/build_test_set.sh  (evaluator side)
# Then score the reference method and the eval-owned baselines:
set -e
cd "$(dirname "$0")/.."
bash scripts/run.sh
