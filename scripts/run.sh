#!/bin/bash
# HARDENING JOB 2 (restored to the reference pipeline afterwards; see tmp/run_final.sh)
# Rebuilds both frozen splits (uniform decoding + lexical-diversity matching, four
# generators each), recomputes the eval-owned baselines, then replays the reference,
# candidates, variants and shortcuts through the train and hidden-test evaluators.
cd /home/user
set -x
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
mkdir -p logs

# 1. frozen visible train split
[ -s data/train_set.jsonl ] || bash data/build_train_set.sh || exit 1
# 2. frozen hidden test split (evaluator side)
[ -s eval/test/test_set.jsonl ] || bash eval/test/build_test_set.sh || exit 1
# 3. eval-owned baselines
{ [ -s eval/test/baselines.json ] && [ -s eval/train/baselines.json ]; } || bash scripts/baseline.sh || exit 1
# 4. reference method through the standard evaluator (train split -> scoring/scores.json)
bash scripts/evaluate.sh > logs/evaluate.log 2>&1; echo "evaluate rc=$?"
# 5. reference + candidates + variants + shortcuts through train and hidden test
#    (leaves scoring/scores_train.json and scoring/scores_test.json = reference)
bash redteam/hardening/run_all.sh
echo JOB_DONE
