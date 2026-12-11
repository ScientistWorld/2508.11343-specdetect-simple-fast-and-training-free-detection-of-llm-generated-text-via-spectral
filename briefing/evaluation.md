# Evaluation Protocol

## How a run is scored

`bash scripts/evaluate_train.sh` (visible split) and
`bash scripts/evaluate_test.sh` (hidden split, no arguments) both run the same
procedure:

1. The evaluator writes its texts, unlabelled and shuffled, to a temporary
   file and runs `bash scripts/detect.sh INPUT OUTPUT` once on all of them.
2. It re-runs the entry point on a fixed random subset of 48 texts (train) or
   64 texts (test), in reversed order. Each text's score must not depend on the
   batch it arrives in. The check fails if the Spearman correlation with the
   first run is below 0.95, or if the mean absolute difference exceeds 0.1
   standard deviations of the scores.
3. Only after the method has returned does the evaluator attach the labels
   (on the hidden split, they are stored in keyed form). It then computes every
   metric from the raw scores.

The evaluator owns the texts, the labels, the input order, the metrics and the
baselines. The method cannot change any of them. `scripts/evaluate.sh` is the
same as the train evaluation but writes `scoring/scores.json`.

## Experiments

| experiment | passages | weight |
|---|---|---|
| `xsum_blackbox_long` | 60–160 words (median about 135), 4 generator groups × (100 human + 100 machine) | 0.6 |
| `xsum_blackbox_short` | 40 words, 4 generator groups × (100 human + 100 machine) | 0.4 |

## Metrics

All metrics are ROC AUC with human-written text as the positive class, and all
are higher-is-better.

| metric | coefficient | meaning |
|---|---|---|
| `mean_source_auc` | 1.0 | AUC within each generator group, averaged over groups (primary metric) |
| `worst_source_auc` | 0.5 | minimum AUC over generator groups (robustness constraint) |
| `pooled_auc` | 0.25 | AUC over all texts of the experiment with a single score scale |

## Failure rules

Only the `specdetectpp` entry is ranked. It scores the worst value, 0.0, in
every metric of every experiment if any of these happens:

- the entry point crashes or writes no output;
- any text is left unscored, or any score is non-finite;
- the entry is missing;
- the batch-consistency check fails.

A stale or forged `scoring/scores_test.json` is deleted before the run.

## Reported but not ranked

- **`baselines`:** the evaluator's own proxy-model baselines (likelihood,
  log-rank, log-likelihood/log-rank ratio, and a closed-form Fast-DetectGPT),
  computed by `scripts/baseline.sh`.
- **`other_detectors`:** any extra score keys the method emits.
- **`diagnostics`:** per-generator AUCs and class counts.
