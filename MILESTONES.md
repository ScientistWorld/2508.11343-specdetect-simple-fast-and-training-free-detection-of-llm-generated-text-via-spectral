# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-02 11:26] - method_runs
- Implemented the paper's actual SpecDetect FFT total-energy score and SpecDetect++ sampled z-score.
- Ran an end-to-end XSum smoke job with generated human/machine pairs and evaluation artifacts.

### [2026-06-02 11:26] - core_claim
- Ran a non-trivial black-box XSum setting with distinct source and proxy models.
- Verified human text has higher average spectral energy than generated text and the detector achieves useful AUC.

### [2026-06-02 11:26] - core_claim_plus
- Added a short-text black-box stress experiment.
- Reran both black-box experiments with the paper's default 100 SpecDetect++ contrast samples.

### [2026-06-02 11:34] - core_claim_plus
- Continued-agent audit verified the method implementation against the paper and upstream release.
- `python validate.py --compare` passed, including evaluation/method separation and score comparison.

## Stop Justification
- Completed at milestone `core_claim_plus`.
