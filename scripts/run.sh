#!/bin/bash
# HARDENING JOB (restored to the reference pipeline afterwards; see tmp/run_final.sh)
# Stages are idempotent so a resubmission resumes where a previous job stopped.
cd /home/user
set -x
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"

# 1. frozen visible train split
[ -s data/train_set.jsonl ] || bash data/build_train_set.sh || exit 1
# 2. frozen hidden test split (evaluator side)
[ -s eval/test/test_set.jsonl ] || bash eval/test/build_test_set.sh || exit 1
# 3. eval-owned baselines
[ -s eval/test/baselines.json ] && [ -s eval/train/baselines.json ] || bash scripts/baseline.sh || exit 1
# 4. reference method through the standard + train evaluators
bash scripts/evaluate.sh > logs/evaluate.log 2>&1; echo "evaluate rc=$?"
bash scripts/evaluate_train.sh > logs/evaluate_train.log 2>&1; echo "evaluate_train rc=$?"
# 5. reference + variants + shortcuts through the hidden test (writes scoring/scores_test.json = reference)
bash redteam/hardening/run_all.sh
echo JOB_DONE
