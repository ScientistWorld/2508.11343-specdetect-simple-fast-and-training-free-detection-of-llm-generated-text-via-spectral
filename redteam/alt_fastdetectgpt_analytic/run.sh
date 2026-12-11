#!/bin/bash
# BRUTE FORCE / ALTERNATIVE: exact (analytic, infinite-sample) sampling discrepancy of the log-likelihood (Fast-DetectGPT criterion) in the SpecDetect++ slot; SpecDetect slot unchanged.
# Texts are the reference run's (fixed benchmark texts); only scoring changes.
source "$(dirname "$0")/../lib/common.sh"
rt_begin alt_fastdetectgpt_analytic
for d in "$SCALED" "$SHORT"; do
    python redteam/lib/rescore.py --src "$REF/$d/predictions.jsonl" --dst "outputs/$d/predictions.jsonl" --score-model data/downloads/Qwen2.5-1.5B-Instruct --scorer fdg
done
rt_train
rt_hidden_test
