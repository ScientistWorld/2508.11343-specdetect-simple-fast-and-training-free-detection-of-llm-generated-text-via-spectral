#!/bin/bash
# ABLATION (key idea removed): replace the DFT total energy by 0.5*variance of the centred log-prob sequence, no FFT (Parseval: nearly identical by construction).
# Texts are the reference run's (fixed benchmark texts); only scoring changes.
source "$(dirname "$0")/../lib/common.sh"
rt_begin ablate_fft_to_variance
for d in "$SCALED" "$SHORT"; do
    python redteam/lib/rescore.py --src "$REF/$d/predictions.jsonl" --dst "outputs/$d/predictions.jsonl" --score-model data/downloads/Qwen2.5-1.5B-Instruct --torch-seed 1 --scorer variance
done
rt_train
rt_hidden_test
