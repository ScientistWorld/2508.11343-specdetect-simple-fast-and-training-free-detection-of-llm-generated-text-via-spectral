#!/bin/bash
# Rebuild the frozen visible train split (data/train_set.jsonl). GPU job.
# Requires: bash scripts/download.sh --with-generators
set -e
cd "$(dirname "$0")/.."
python data/build_train_set.py "$@"
