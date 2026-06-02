# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with working method artifacts,
black-box XSum scores, train/test scoring artifacts, and packaging scripts in
place. The claimed milestone is justified: the implementation runs the paper's
detector family on paired human/generated XSum text using distinct source and
scoring models, and the reproduced scores support the core detection claim on
two scaled settings.

## Issues Found

- Minor: `scoring/EXPERIMENTS.md` documented the smoke-test experiment even
  though `scoring/scores.json` only scores the two black-box experiments.
- Minor: `briefing/evaluation.md` also highlighted the smoke-test experiment,
  which made the method-agnostic evaluation guide less precise for from-scratch
  agents.
- Minor: `eval/evaluate.py` documented generic score-field support but only
  scored the current paper-specific artifact fields. This made
  `scripts/evaluate.sh` less reusable for future methods than the briefing
  promised.

## Fixes Applied

- Removed the inactive smoke-test section from `scoring/EXPERIMENTS.md` so it
  now matches the active `scores.json` experiment structure.
- Tightened `briefing/evaluation.md` to describe only the scored black-box
  experiments and general metrics.
- Updated `eval/evaluate.py` to discover declared score fields via metadata and
  numeric fields ending in `_score`, `_energy`, or `_z`, while preserving the
  current `likelihood_baseline`, `specdetect`, and `specdetectpp` outputs.

Validation checks performed:

- `bash -n scripts/*.sh` passed.
- `bash scripts/evaluate.sh` regenerated `scoring/scores.json` from existing
  method outputs.
- `python validate.py --compare` passed.
- Verified the XSum dataset URL and both Hugging Face model repositories used
  by `scripts/download.sh` resolve with HTTP 200.

## Final Judgment

The workspace is ready to serve as a research gym in both improve and
from-scratch modes. Problem/evaluation documents are method-agnostic, evaluation
reads method outputs without importing from `method/`, scoring coefficients now
rank general scientific quantities, train/test artifacts are complete, and the
top-level evaluator can score future methods that follow the documented JSONL
contract.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled XSum/Qwen reproduction rather than the paper's full
  model scale and full experiment suite.
