# Reproduction Milestones

**Current: core_claim_plus**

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

### [2026-06-02 11:10] - core_claim_plus
- Job `abab795f-5c6` ran the scaled black-box benchmark with Qwen3-1.7B as source
  and Qwen2.5-1.5B-Instruct as proxy on 150 XSum pairs.
- SpecDetect reached AUC 0.9381 and SpecDetect++ reached AUC 0.9519 with a
  positive spectral energy gap (+1.5266), supporting the core claim.
- The short-text stress setting also remained non-trivial: SpecDetect AUC 0.7256,
  SpecDetect++ AUC 0.7492, and energy gap +0.9340.

### [2026-06-02 11:25] - core_claim_plus
- Job `40dcdf27-590` reran both black-box experiments with the paper-default
  100 contrast samples for SpecDetect++.
- Scaled black-box SpecDetect++ improved to AUC 0.9541 while preserving the
  positive energy gap (+1.5266).
- Short-text SpecDetect++ improved to AUC 0.7645 and retained the positive
  energy gap (+0.9340), confirming the stress setting remains useful and
  non-trivial.

## Stop Justification
- Stopped at `core_claim_plus`: the paper's actual algorithm runs end-to-end,
  the core black-box claim is reproduced on a scaled public XSum/Qwen setup,
  and a short-text stress setting plus default SpecDetect++ sampling budget are
  packaged for future agents.
