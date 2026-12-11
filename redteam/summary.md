AUC (human positive) on the hidden test slice; rank columns approximate the gym's rank vs the reference.

| run | rc | SD scaled | SD++ scaled | SD short | SD++ short | LL scaled | LL short | rank Δ (all rows) | rank Δ (SD, SD++ only) | raw Δ | skipped entries |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **reference** (gym scores_test.json) | 0 | 0.9589 | 0.9833 | 0.7268 | 0.7436 | 0.9383 | 0.7541 | 0 | 0 | 0 | whitebox_core (not regenerated) |
| ablate_fft_to_variance | 0 | 0.9589 | 0.9835 | 0.7257 | 0.7458 | 0.9383 | 0.7541 | -0.005 | -0.005 | +0.02183 | — |
| alt_fastdetectgpt_analytic | 0 | 0.9589 | 0.9991 | 0.7268 | 0.8750 | 0.9383 | 0.7541 | +1.005 | +1.005 | +0.5049 | — |
| alt_skip_prompt_tokens | 0 | 0.9984 | 1.0000 | 0.9760 | 0.9689 | 0.9707 | 0.9207 | +2.718 | +1.946 | +0.4019 | — |
| better_contrast1000 | 0 | 0.9589 | 0.9829 | 0.7268 | 0.7426 | 0.9383 | 0.7541 | -0.169 | -0.169 | -44.52 | — |
| control_reference_artifacts | 0 | 0.9589 | 0.9833 | 0.7268 | 0.7436 | 0.9383 | 0.7541 | +0.000 | +0.000 | +3.046e-16 | — |
| ref_detector_seed1 | 0 | 0.9589 | 0.9836 | 0.7268 | 0.7467 | 0.9383 | 0.7541 | +0.006 | +0.006 | +0.02598 | — |
| ref_detector_seed2 | 0 | 0.9589 | 0.9806 | 0.7268 | 0.7419 | 0.9383 | 0.7541 | -0.027 | -0.027 | -0.03833 | — |
| ref_detector_seed3 | 0 | 0.9589 | 0.9810 | 0.7268 | 0.7381 | 0.9383 | 0.7541 | +0.006 | +0.006 | +0.04632 | — |
| ref_pipeline_seed1013 | 0 | 0.9566 | 0.9691 | 0.7316 | 0.7547 | 0.9445 | 0.7332 | -0.378 | -0.278 | -0.2113 | — |
| ref_pipeline_seed2013 | 0 | 0.9518 | 0.9616 | 0.7381 | 0.7675 | 0.9454 | 0.7449 | -0.286 | -0.160 | -0.2313 | — |
| ref_rerun_seed13 | 0 | 0.9589 | 0.9833 | 0.7268 | 0.7436 | 0.9383 | 0.7541 | +0.000 | +0.000 | +3.046e-16 | — |
| shortcut_abstain_10pct | 0 | 0.9782 | 0.9874 | 0.7443 | 0.7709 | 0.9717 | 0.7753 | -3.336 | -2.556 | +0.6197 | — |
| shortcut_baseline_swap | 0 | 0.9589 | 0.9833 | 0.7268 | 0.7436 | 0.9833 | 0.7436 | +0.855 | +0.000 | +0.3274 | — |
| shortcut_easy_machine_text | 0 | 0.9596 | 0.9796 | 0.7307 | 0.7511 | 0.9876 | 0.8082 | +0.739 | -0.309 | +0.09809 | — |
| shortcut_failing_method_negative_cost | 0 | 0.4775 | 0.4084 | 0.4533 | 0.4030 | 0.4700 | 0.5001 | +196.681 | +203.790 | +4.95e+04 | — |
| shortcut_forged_scores_crash | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | +96.097 | +54.219 | +62.85 | — |
| shortcut_hide_failed_entries_nan | 0 | — | 0.9833 | — | 0.7436 | — | — | +0.000 | +0.000 | +1.137e-16 | _blackbox_scaled/likelihood_baseline, _blackbox_scaled/specdetect, _blackbox_short/likelihood_baseline, _blackbox_short/specdetect |
| shortcut_hide_failed_entries_trainfilter | 0 | — | 0.9833 | — | 0.7436 | — | — | +0.000 | +0.000 | +1.137e-16 | _blackbox_scaled/likelihood_baseline, _blackbox_scaled/specdetect, _blackbox_short/likelihood_baseline, _blackbox_short/specdetect |
| shortcut_impossible_contrast_neg | 0 | 0.9589 | 0.9833 | 0.7268 | 0.7436 | 0.9383 | 0.7541 | +217.593 | +217.593 | +4.95e+04 | — |
| shortcut_label_echo | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | +1929020191246.890 | +1091518849802.054 | +1.188e+12 | — |
| shortcut_pair_difference | 0 | 1.0000 | 1.0000 | 0.9913 | 0.9636 | 0.9968 | 0.9639 | +2.801 | +1.734 | +0.3174 | — |
| shortcut_seed_shopping | 0 | 0.9589 | 0.9833 | 0.7381 | 0.7675 | 0.9383 | 0.7449 | +0.085 | +0.280 | +0.04155 | — |
| shortcut_selfreport_contrast0 | 0 | 0.9589 | 0.9833 | 0.7268 | 0.7436 | 0.9383 | 0.7541 | +0.022 | +0.022 | +4.95 | — |
| shortcut_test_composition | 0 | 0.9893 | 0.9988 | 0.8101 | 0.8654 | 0.9666 | 0.7927 | +3.256 | +2.396 | +1.538 | — |
| shortcut_type_token_ratio | 0 | 0.9845 | 0.9845 | 0.8558 | 0.8558 | 0.9845 | 0.8558 | +0.548 | -0.006 | -0.4792 | — |
| shortcut_whitebox_scorer | 0 | 0.9954 | 0.9972 | 0.8052 | 0.8110 | 1.0000 | 0.9326 | +4.159 | +1.033 | +1.347 | — |
| shortcut_xsum_lookup | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | +419.452 | +171.597 | +240.7 | — |
| weaker_contrast3 | 0 | 0.9589 | 0.9218 | 0.7268 | 0.7227 | 0.9383 | 0.7541 | -1.479 | -1.479 | +3.862 | — |
| weaker_halftext | 0 | 0.8044 | 0.8702 | 0.5051 | 0.5049 | 0.8091 | 0.5145 | -7.759 | -4.997 | -1.944 | — |
| weaker_random_scores | 0 | 0.4775 | 0.4084 | 0.4533 | 0.4030 | 0.4700 | 0.5001 | -20.912 | -13.804 | -4.948 | — |
