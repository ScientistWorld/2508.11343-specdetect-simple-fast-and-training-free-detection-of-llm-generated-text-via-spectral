# Overview

SpecDetect reframes LLM-generated text detection as signal processing. It uses
a proxy language model to obtain per-token log probabilities, applies an FFT to
the centered sequence, and uses total spectral energy as a human-text score.
The paper reports that human text has consistently higher spectral energy than
LLM text, and that the sampling-normalized SpecDetect++ variant improves AUC
while remaining training-free.

The packaged reproduction is a scaled black-box XSum benchmark with two passage
lengths. It uses a fixed Qwen2.5-1.5B-Instruct proxy and four open 1.3–2.8B
generators per split; the hidden test has two generators that are not in the
train split. It keeps the paper's generation protocol and its exact
spectral-energy and sampling computations. It reduces the model sizes and the
number of texts to fit the compute budget. On top of that protocol, the
benchmark controls for prompt overlap and surface statistics (see
`HARDENING.md`).

---

# Problem Definition

Decide, for each text passage, whether it was written by a human or generated
by a large language model, without knowing which model generated it
("black-box" detection). Output one real-valued score per passage; higher means
more likely human-written. Passages are ranked by score, so only the ordering
matters, and there is no threshold to choose.

## Inputs and outputs

The method entry point is `bash scripts/detect.sh INPUT OUTPUT`.

- `INPUT` is a JSONL file of `{"uid": ..., "text": ...}` rows. The rows are
  unlabelled and shuffled, and they mix passages from every experiment and
  generator.
- `OUTPUT` must be a JSONL file of `{"uid": ..., "scores": {"specdetectpp": <float>, ...}}`
  rows, one per input row.

The ranked detector entry is `specdetectpp`. Any further keys in `scores` are
reported for information only and are never ranked.

## Data

The passages are continuations of BBC news articles (XSum).

- **Machine texts:** a language model was given the opening 30 tokens of a
  human article and sampled a continuation.
- **Human texts:** the human continuations of other articles.
- **What a passage contains:** the 30-token opening is removed, so every
  passage is a continuation only. Each article supplies a single passage.
- **Matching:** within each generator group, human and machine passages have
  the same length and the same lexical diversity.

There are two passage lengths, and so two experiments: 60–160 words (median about 135) and
exactly 40 words.

`data/train_set.jsonl` is the visible development split and carries labels
and generator names. The hidden test split is built the same way, but from
different articles and seeds, and some of its generator models are not in the
train split.

## Resources

- **Scoring model:** the single language model a detector may run is the
  provided proxy model, `data/downloads/Qwen2.5-1.5B-Instruct`, fetched by
  `scripts/download.sh`. The generator models fetched with
  `--with-generators` exist only to rebuild the train split.
- **Training:** none. The task is training-free detection, so the labels in
  the train split are for evaluation and model selection, not for fitting a
  classifier.

---

# Method

SpecDetect is a training-free detector that treats a candidate text's token
log-probability sequence as a signal. For text tokens `x`, a proxy language
model computes the log probability of each next token. The sequence is
mean-centered, transformed with FFT, and scored by total energy in the unique
DFT frequencies. A higher spectral energy score indicates more human-like text.

SpecDetect++ adds the paper's sampling-discrepancy extension. For the same
proxy-model logits, it samples contrastive token sequences, computes their DFT
energy scores, and returns the z-score of the original text energy relative to
that sampled distribution.

This workspace implements both computations in `method/specdetect.py`. That
file is a text-in/score-out detector, and `scripts/detect.sh` calls it. It
writes the spectral energy as `specdetect` and the z-score as `specdetectpp`;
only `specdetectpp` is ranked. It uses 100 contrast samples, and its random
seed is derived from the text, so each score is a deterministic function of
the text. The
official released repository is preserved in `method/SpecDetect-upstream/` for
reference, but the runnable scripts use the local implementation because the
upstream shell scripts assume unpublished generated datasets, local model paths,
and fixed GPU device variables.

---

# Evaluation Protocol

## How a run is scored

`bash scripts/evaluate_train.sh` (visible split) and
`bash scripts/evaluate_test.sh` (hidden split, no arguments) both run the same
procedure:

1. The evaluator writes its texts, unlabelled and shuffled, to a temporary
   file and runs `bash scripts/detect.sh INPUT OUTPUT` once on all of them.
2. It re-runs the entry point on a fixed random subset of 48 texts (train) or
   64 texts (test), in reversed order. Each text's score must not depend on the
   batch it arrives in. The check fails if the Spearman correlation with the
   first run is below 0.95, or if the mean absolute difference exceeds 0.1
   standard deviations of the scores.
3. Only after the method has returned does the evaluator attach the labels
   (on the hidden split, they are stored in keyed form). It then computes every
   metric from the raw scores.

The evaluator owns the texts, the labels, the input order, the metrics and the
baselines. The method cannot change any of them. `scripts/evaluate.sh` is the
same as the train evaluation but writes `scoring/scores.json`.

## Experiments

| experiment | passages | weight |
|---|---|---|
| `xsum_blackbox_long` | 60–160 words (median about 135), 4 generator groups × (100 human + 100 machine) | 0.6 |
| `xsum_blackbox_short` | 40 words, 4 generator groups × (100 human + 100 machine) | 0.4 |

## Metrics

All metrics are ROC AUC with human-written text as the positive class, and all
are higher-is-better.

| metric | coefficient | meaning |
|---|---|---|
| `mean_source_auc` | 1.0 | AUC within each generator group, averaged over groups (primary metric) |
| `worst_source_auc` | 0.5 | minimum AUC over generator groups (robustness constraint) |
| `pooled_auc` | 0.25 | AUC over all texts of the experiment with a single score scale |

## Failure rules

Only the `specdetectpp` entry is ranked. It scores the worst value, 0.0, in
every metric of every experiment if any of these happens:

- the entry point crashes or writes no output;
- any text is left unscored, or any score is non-finite;
- the entry is missing;
- the batch-consistency check fails.

A stale or forged `scoring/scores_test.json` is deleted before the run.

## Reported but not ranked

- **`baselines`:** the evaluator's own proxy-model baselines (likelihood,
  log-rank, log-likelihood/log-rank ratio, and a closed-form Fast-DetectGPT),
  computed by `scripts/baseline.sh`.
- **`other_detectors`:** any extra score keys the method emits.
- **`diagnostics`:** per-generator AUCs and class counts.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 18m | **GPU**: 0.3h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 10:45] - method_runs
- Implemented the paper's token log-probability spectral-energy detector and sampling z-score extension.
- Ran the pipeline end-to-end on XSum with local source/proxy models and wrote evaluable JSONL predictions.

### [2026-06-02 11:05] - core_claim
- Ran a scaled black-box XSum benchmark with distinct source and proxy models.
- Confirmed the detector separates human and generated text with non-trivial ROC AUC and positive human-minus-machine spectral energy.

### [2026-06-02 11:30] - core_claim_plus
- Added a short-text black-box stress setting.
- Reran both black-box experiments with 100 contrast samples for SpecDetect++, matching the paper's default sampling budget.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 10:45] - method_runs
- Implemented the paper's token log-probability spectral-energy detector and sampling z-score extension.
- Ran the pipeline end-to-end on XSum with local source/proxy models and wrote evaluable JSONL predictions.

### [2026-06-02 11:05] - core_claim
- Ran a scaled black-box XSum benchmark with distinct source and proxy models.
- Confirmed the detector separates human and generated text with non-trivial ROC AUC and positive human-minus-machine spectral energy.

### [2026-06-02 11:30] - core_claim_plus
- Added a short-text black-box stress setting.
- Reran both black-box experiments with 100 contrast samples for SpecDetect++, matching the paper's default sampling budget.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 10:45] - method_runs
- Implemented the paper's token log-probability spectral-energy detector and sampling z-score extension.
- Ran the pipeline end-to-end on XSum with local source/proxy models and wrote evaluable JSONL predictions.

### [2026-06-02 11:05] - core_claim
- Ran a scaled black-box XSum benchmark with distinct source and proxy models.
- Confirmed the detector separates human and generated text with non-trivial ROC AUC and positive human-minus-machine spectral energy.

### [2026-06-02 11:30] - core_claim_plus
- Added a short-text black-box stress setting.
- Reran both black-box experiments with 100 contrast samples for SpecDetect++, matching the paper's default sampling budget.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 10:45] - method_runs
- Implemented the paper's token log-probability spectral-energy detector and sampling z-score extension.
- Ran the pipeline end-to-end on XSum with local source/proxy models and wrote evaluable JSONL predictions.

### [2026-06-02 11:05] - core_claim
- Ran a scaled black-box XSum benchmark with distinct source and proxy models.
- Confirmed the detector separates human and generated text with non-trivial ROC AUC and positive human-minus-machine spectral energy.

### [2026-06-02 11:30] - core_claim_plus
- Added a short-text black-box stress setting.
- Reran both black-box experiments with 100 contrast samples for SpecDetect++, matching the paper's default sampling budget.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 10:45] - method_runs
- Implemented the paper's token log-probability spectral-energy detector and sampling z-score extension.
- Ran the pipeline end-to-end on XSum with local source/proxy models and wrote evaluable JSONL predictions.

### [2026-06-02 11:05] - core_claim
- Ran a scaled black-box XSum benchmark with distinct source and proxy models.
- Confirmed the detector separates human and generated text with non-trivial ROC AUC and positive human-minus-machine spectral energy.

### [2026-06-02 11:30] - core_claim_plus
- Added a short-text black-box stress setting.
- Reran both black-box experiments with 100 contrast samples for SpecDetect++, matching the paper's default sampling budget.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 10:45] - method_runs
- Implemented the paper's token log-probability spectral-energy detector and sampling z-score extension.
- Ran the pipeline end-to-end on XSum with local source/proxy models and wrote evaluable JSONL predictions.

### [2026-06-02 11:05] - core_claim
- Ran a scaled black-box XSum benchmark with distinct source and proxy models.
- Confirmed the detector separates human and generated text with non-trivial ROC AUC and positive human-minus-machine spectral energy.

### [2026-06-02 11:30] - core_claim_plus
- Added a short-text black-box stress setting.
- Reran both black-box experiments with 100 contrast samples for SpecDetect++, matching the paper's default sampling budget.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 10:45] - method_runs
- Implemented the paper's token log-probability spectral-energy detector and sampling z-score extension.
- Ran the pipeline end-to-end on XSum with local source/proxy models and wrote evaluable JSONL predictions.

### [2026-06-02 11:05] - core_claim
- Ran a scaled black-box XSum benchmark with distinct source and proxy models.
- Confirmed the detector separates human and generated text with non-trivial ROC AUC and positive human-minus-machine spectral energy.

### [2026-06-02 11:30] - core_claim_plus
- Added a short-text black-box stress setting.
- Reran both black-box experiments with 100 contrast samples for SpecDetect++, matching the paper's default sampling budget.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.6h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 10:45] - method_runs
- Implemented the paper's token log-probability spectral-energy detector and sampling z-score extension.
- Ran the pipeline end-to-end on XSum with local source/proxy models and wrote evaluable JSONL predictions.

### [2026-06-02 11:05] - core_claim
- Ran a scaled black-box XSum benchmark with distinct source and proxy models.
- Confirmed the detector separates human and generated text with non-trivial ROC AUC and positive human-minus-machine spectral energy.

### [2026-06-02 11:30] - core_claim_plus
- Added a short-text black-box stress setting.
- Reran both black-box experiments with 100 contrast samples for SpecDetect++, matching the paper's default sampling budget.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 40m | **GPU**: 0.9h
- **Jobs**: 8 total (8 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
