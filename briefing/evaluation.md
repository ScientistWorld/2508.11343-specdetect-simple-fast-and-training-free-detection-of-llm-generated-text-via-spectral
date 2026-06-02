# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
# Evaluation Protocol

The primary metric is ROC AUC with human-written text as the positive class.
This matches the paper's threshold-free detection protocol while making the
score direction explicit for this environment.

The initial smoke experiment is `xsum_qwen17_whitebox_core`. The main scaled
experiments are `xsum_qwen_blackbox_scaled` and `xsum_qwen_blackbox_short`.
They use XSum validation articles, generate machine continuations from the
first 30 tokens, and evaluate the resulting human/machine pairs. The black-box
experiments use distinct source and proxy models. `scripts/evaluate.sh` reads
prediction artifacts written by a method and writes `scoring/scores.json`; it
does not import from `method/` or rerun generation.

Reported metrics include:

- `auc_human_positive`: ROC AUC for the detector score.
- `mean_human_energy` and `mean_machine_energy`: class-conditional spectral
  energy means, used to verify the paper's constraint that human text has
  higher spectral energy.
- `energy_gap`: `mean_human_energy - mean_machine_energy`.
- `num_pairs`: number of generated human/machine pairs scored.
- `proxy_params_B`: proxy/source model scale in billions of parameters.
- `contrast_samples`: number of contrast samples used for SpecDetect++ when
  applicable.
