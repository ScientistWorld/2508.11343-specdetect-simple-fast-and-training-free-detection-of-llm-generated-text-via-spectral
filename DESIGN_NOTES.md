> **Superseded (iteration 11, hardening).** This file describes earlier iterations of the gym (prompt-paired artifacts, experiments `xsum_qwen_blackbox_*`). The final environment, with an evaluator-owned hidden test, `scripts/detect.sh` interface and experiments `xsum_blackbox_long` / `xsum_blackbox_short`, is described in `HARDENING.md`, `briefing/` and `scoring/`.

# Design Notes

## Checks

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test script calls `eval/test/evaluate.py`, writes `scoring/scores_test.json`, and filters to train-scored experiment/method keys when train scores exist.
- Checked for train/test cross-imports and hardcoded method defaults. The split evaluators duplicate logic and enumerate `outputs/*/predictions.jsonl` when no explicit artifact paths are passed.
- Checked `scoring/reference.json` for paper-agreement metrics. No metric rewards matching a published value; metrics measure detection quality, paired separation, coverage, or resource constraints.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.

## Changes

- Added protocol integrity checks to both split evaluators. Declared experiments now reject mismatched pair counts, prompt/length settings, seeds, source/proxy model paths, duplicate `(id, label)` rows, incomplete pairs, empty text, non-finite `num_tokens`, and non-contiguous integer ids.
- Added `pairwise_accuracy` to train and test scoring. This uses each shared prompt pair directly and makes it harder to game the evaluation with a detector that only exploits global score distribution.
- Added `valid_pair_fraction` to train and test scoring. This penalizes artifacts that emit finite scores only for easy rows while relying on AUC's row filtering.
- Added a top-level `slice` marker to train/test score outputs.
- Added required `description` fields to every nonzero metric in `scoring/reference.json` and registered the new paired/coverage metrics there.
- Removed generated local `__pycache__` directories.

## Runtime Concerns For Runner

- I did not run evaluators or experiments in this design-only pass. The next runner should verify that the existing prediction artifacts pass the stricter metadata checks and that the new metrics appear for every scored detector.
- The evaluator still trusts method-provided labels and text content because this pass was limited to evaluation files and did not introduce a hidden manifest of canonical sample hashes. The new protocol checks reduce easy tampering, but a stronger future improvement would bind `(experiment, id, label)` to canonical text hashes generated from the benchmark data.
- `energy_gap`, `mean_human_energy`, and `mean_machine_energy` are only emitted for detector results that include `specdetect_energy`; generic custom detector fields receive AUC, pairwise accuracy, coverage, pair count, and resource metrics. This is acceptable for method-agnostic scoring but worth watching if the scoring harness expects every reference metric on every method result.
