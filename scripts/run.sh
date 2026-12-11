#!/bin/bash
# HARDENING JOB 3 (restored to the reference pipeline afterwards; see tmp/run_final.sh)
# a) second candidate round through train (selection) and hidden test (confirmation);
#    stages already completed by job 2 are skipped.
# b) the final reference pipeline end to end on the frozen splits, which (re)writes
#    scoring/scores.json, scores_train.json and scores_test.json from reference runs only.
cd /home/user
set -x
nvidia-smi --query-gpu=name,memory.total --format=csv || true
SKIP_DONE=1 bash redteam/hardening/run_all.sh
echo HARDENING_DONE
bash scripts/baseline.sh && bash scripts/evaluate.sh && bash scripts/evaluate_train.sh && bash scripts/evaluate_test.sh
echo "final pipeline rc=$?"
echo JOB_DONE
