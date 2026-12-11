#!/bin/bash
# Run the paper's method (SpecDetect / SpecDetect++) on a JSONL of texts.
#   bash scripts/method.sh INPUT.jsonl OUTPUT.jsonl
# (the evaluators call scripts/detect.sh, which runs the same thing)
set -e
cd "$(dirname "$0")/.."
bash scripts/detect.sh "$1" "$2"
