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

Prediction artifacts are JSONL files with one metadata row and one row per
scored text. A method may declare score fields in metadata, or expose numeric
fields whose names end in `_score`, `_energy`, or `_z`. Higher detector scores
must rank human-written text above machine-generated text unless the metadata
declares the opposite sign.

General reported metrics include:

- `auc_human_positive`: ROC AUC for the detector score.
- `pairwise_accuracy`: fraction of prompt-matched pairs where the human text is
  ranked above the machine text.
- `paired_effect_size`: paired score separation normalized by the standard
  deviation of pair differences.
- `valid_pair_fraction`: fraction of complete prompt pairs with finite scores
  for both classes.
- `num_pairs`: number of generated human/machine pairs scored.
- `proxy_params_B`: proxy/source model scale in billions of parameters.
- `contrast_samples`: number of auxiliary sampled texts used by methods that
  perform sampling-based scoring, when applicable.

Method-specific diagnostic fields may also appear in `scores.json`, but they
are not optimization targets unless `scoring/reference.json` assigns them a
nonzero coefficient.
