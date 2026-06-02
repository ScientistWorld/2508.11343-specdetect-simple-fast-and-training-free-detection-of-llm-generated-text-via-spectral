# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-02 10:45] - none
- Read the paper and extracted the core method: token log-probability signal,
  mean centering, FFT total energy, and sampling z-score extension.
- Implemented a scaled XSum/Qwen3-1.7B reproduction pipeline and prepared the
  first GPU smoke job. No milestone above `none` is claimed before job results.

### [2026-06-02 11:00] - method_runs
- Job `0337ce41-a36` ran SpecDetect and SpecDetect++ end-to-end on 32 XSum
  human/machine pairs.
- The method wrote prediction artifacts and `scoring/scores.json`; SpecDetect
  and SpecDetect++ both achieved AUC 1.0000 with a positive spectral energy gap.
- The likelihood baseline was also perfect, so `core_claim` is deferred until a
  harder black-box job finishes.

## Stop Justification
- Not stopped.
