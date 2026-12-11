#!/bin/bash
# Method entry point. The evaluators (eval/train, eval/test) call exactly this:
#
#   bash scripts/detect.sh INPUT.jsonl OUTPUT.jsonl
#
# INPUT rows:  {"uid": "...", "text": "..."}       (unlabelled, shuffled)
# OUTPUT rows: {"uid": "...", "scores": {"<detector>": float, ...}}
# Higher score = more likely human-written. Every detector named in the output
# is scored; `specdetect` and `specdetectpp` are the entries ranked against the
# reference (a missing or failing one scores the worst value).
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
python method/specdetect.py --input "$1" --output "$2"
