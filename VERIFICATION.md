# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with working method artifacts,
black-box XSum scores, train/test scoring artifacts, and packaging scripts in
place. The claimed milestone was broadly justified: the implementation runs the
paper's detector family on paired human/generated XSum text using distinct
source and proxy models, and the reproduced scores support the core detection
claim on two scaled settings.

## Issues Found

- Minor: `briefing/evaluation.md` described method-specific diagnostic fields
  as part of the general evaluation protocol, which leaked solution details into
  a method-agnostic briefing file.
- Minor: method-specific diagnostic metrics in `scoring/reference.json` had
  nonzero coefficients. This could have biased future gym scoring toward one
  implementation's internal quantities instead of general detection quality.
- Cosmetic: the top-level evaluator docstring and default paths still referred
  to the earlier smoke artifact naming.

## Fixes Applied

- Rewrote `briefing/evaluation.md` to specify the reusable prediction artifact
  format and general detection metrics without naming the paper's internal
  computation.
- Updated `scoring/TARGETS.md` to clarify that zero-coefficient diagnostics are
  not optimization targets.
- Set coefficients for `energy_gap`, `mean_human_energy`, and
  `mean_machine_energy` to `0.0` in `scoring/reference.json`, keeping them as
  optional diagnostics only.
- Updated `eval/evaluate.py`'s description and default prediction paths to the
  final black-box artifacts.

Validation checks performed:

- `python validate.py --compare` passed.
- `bash -n scripts/*.sh` passed.
- `bash scripts/evaluate.sh` regenerated `scoring/scores.json` from existing
  method outputs.
- Verified the XSum dataset URL and both Hugging Face model repositories used
  by `scripts/download.sh` resolve with HTTP 200.

## Final Judgment

The workspace is ready to serve as a research gym in both improve and
from-scratch modes. Problem/evaluation documents are method-agnostic, evaluation
reads method outputs without importing from `method/`, scoring coefficients now
rank general scientific quantities, and train/test artifacts are complete.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled XSum/Qwen reproduction rather than the paper's full
  model scale and full experiment suite.
