# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-02 10:45] - method_runs
- Implemented the paper's token log-probability spectral-energy detector and sampling z-score extension.
- Ran the pipeline end-to-end on XSum with local source/proxy models and wrote evaluable JSONL predictions.

### [2026-06-02 11:05] - core_claim
- Ran a scaled black-box XSum benchmark with distinct source and proxy models.
- Confirmed the detector separates human and generated text with non-trivial ROC AUC and positive human-minus-machine spectral energy.

### [2026-06-02 11:30] - core_claim_plus
- Added a short-text black-box stress setting.
- Reran both black-box experiments with 100 contrast samples for SpecDetect++, matching the paper's default sampling budget.

## Stop Justification
- Completed at milestone `core_claim_plus`. Higher milestones would require additional datasets, source models, and paper baselines beyond the current compute budget.
