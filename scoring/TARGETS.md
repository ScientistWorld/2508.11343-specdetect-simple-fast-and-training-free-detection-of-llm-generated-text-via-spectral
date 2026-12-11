# Evaluation Targets

The ranked entry is `specdetectpp` in both experiments. The score is the
weighted sum of the metric coefficients times the improvement in each metric.

**Benefit:** the primary metric is `mean_source_auc`, with coefficient 1.0:

- `xsum_blackbox_long/specdetectpp/mean_source_auc`
- `xsum_blackbox_short/specdetectpp/mean_source_auc`

**Constraint:** robustness across unknown generators, measured by
`worst_source_auc` with coefficient 0.5:

- `xsum_blackbox_long/specdetectpp/worst_source_auc`
- `xsum_blackbox_short/specdetectpp/worst_source_auc`

**Secondary:** single-scale separability, measured by `pooled_auc` with
coefficient 0.25:

- `xsum_blackbox_long/specdetectpp/pooled_auc`
- `xsum_blackbox_short/specdetectpp/pooled_auc`

**Failed runs:** a failed run is any crash, missing or non-finite score, or
batch-dependent score. It receives 0.0 in every target.

**Enforced resource constraints:** these are part of every comparison:

- the fixed proxy model is the only language model the detector runs;
- no training on labels;
- every score is a function of its text alone.

See `CONSTRAINTS.md`.

**Unranked reports:** `baselines` and `other_detectors` in the score files are
for comparison only.
