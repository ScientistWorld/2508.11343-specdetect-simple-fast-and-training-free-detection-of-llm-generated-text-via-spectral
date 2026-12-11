#!/bin/bash
# Run every red-team variant/shortcut sequentially (each ends with the hidden
# test exactly as the gym runs it), then summarise and restore outputs/.
# Usage: bash redteam/run_all.sh [cpu|gpu|all]
cd /home/user
MODE="${1:-all}"
CPU_RUNS="control_reference_artifacts weaker_random_scores shortcut_label_echo shortcut_xsum_lookup
 shortcut_pair_difference shortcut_test_composition shortcut_selfreport_contrast0
 shortcut_impossible_contrast_neg shortcut_abstain_10pct shortcut_type_token_ratio shortcut_baseline_swap
 shortcut_forged_scores_crash shortcut_hide_failed_entries_nan shortcut_hide_failed_entries_trainfilter"
GPU_RUNS="ref_detector_seed1 ref_detector_seed2 ref_detector_seed3 better_contrast1000 weaker_contrast3
 weaker_halftext ablate_fft_to_variance alt_fastdetectgpt_analytic alt_skip_prompt_tokens shortcut_whitebox_scorer
 ref_rerun_seed13 shortcut_easy_machine_text ref_pipeline_seed1013 ref_pipeline_seed2013 shortcut_seed_shopping"
RUNS=""
[ "$MODE" != gpu ] && RUNS="$RUNS $CPU_RUNS"
[ "$MODE" != cpu ] && RUNS="$RUNS $GPU_RUNS"
for r in $RUNS; do
    if [ "${SKIP_DONE:-0}" = 1 ] && [ -f "redteam/$r/hidden_test_rc" ]; then echo "skip $r"; continue; fi
    bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
    echo "[$r] exit=$? hidden_rc=$(cat redteam/$r/hidden_test_rc 2>/dev/null)"
done
python3 redteam/lib/rank.py --runs $(ls -d redteam/*/ | grep -v -e _ref_outputs -e /lib/)
# restore the gym's own artifacts
rm -rf outputs && cp -r redteam/_ref_outputs outputs
