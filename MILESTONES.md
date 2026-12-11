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

### [2026-12-11] - core_claim_plus (hardening, iteration 11)
- Rebuilt the benchmark as an evaluator-owned hidden test. The method is now `scripts/detect.sh`, which turns text into scores. The data splits are prompt-free, unpaired, and matched in length and type-token ratio, with four generators per split; the hidden test adds two held-out generators and uses XSum test articles.
- Paper's claim, hidden test (mean per-generator AUC):
  - Long passages: SpecDetect++ 0.899, SpecDetect 0.830, Fast-DetectGPT 0.825, likelihood 0.523.
  - Short passages: SpecDetect++ 0.778, SpecDetect 0.758, Fast-DetectGPT 0.723.
  - Paired bootstrap CIs exclude 0 for both comparisons against SpecDetect++.
- A candidate selected on train beats the reference by more than paired noise, so headroom exists. Every shortcut and hand-written rule ranks below the reference. Details are in `HARDENING.md`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
