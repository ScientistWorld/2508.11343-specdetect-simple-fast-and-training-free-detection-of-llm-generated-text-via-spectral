# Baselines

The baselines are owned by the evaluator. `scripts/baseline.sh` runs
`eval/train/compute_baselines.py` and `eval/test/compute_baselines.py`. These
score every text of the split with the fixed proxy model, using:

- likelihood (mean log-probability);
- log-rank;
- the log-likelihood/log-rank ratio;
- the closed-form (analytic) Fast-DetectGPT criterion.

They write `eval/{train,test}/baselines.json`. The evaluators copy these
numbers into each score file under `baselines`. They are not ranked, and a
method cannot change them.

Hidden-test values for the primary metric (`mean_source_auc`):

| baseline | long | short |
|---|---|---|
| likelihood | 0.523 | 0.590 |
| log-rank | 0.580 | 0.625 |
| LRR | 0.709 | 0.698 |
| Fast-DetectGPT (analytic) | 0.825 | 0.723 |
