#!/bin/bash
# Evaluator-owned baselines (likelihood, log-rank, LRR, Fast-DetectGPT in closed
# form) with the fixed proxy model, on the train split and the hidden test split.
# They are written to eval/{train,test}/baselines.json and copied, unranked, into
# the score files. Methods cannot change them.
set -e
cd "$(dirname "$0")/.."
python eval/train/compute_baselines.py
python eval/test/compute_baselines.py
