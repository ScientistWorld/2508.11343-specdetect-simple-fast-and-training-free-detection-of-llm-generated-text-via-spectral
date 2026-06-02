# Research Direction

## Research Problem

This gym studies training-free detection of LLM-generated text when the detector
has access only to a proxy language model and unlabeled text artifacts. The
scientific question is whether probability-sequence statistics from a proxy
model can reliably distinguish human text from machine-generated text,
including black-box cases where the generator and scorer are different models.

## Core Contribution Scope

Valid improvements should remain within training-free or calibration-light
statistical detection from proxy-model token probabilities. Examples include
better sequence-level features, stronger calibration across prompts and
lengths, more reliable uncertainty estimates, or improved robustness analysis
under the same paired text protocol.

## Out of Bounds

Do not replace the benchmark with a supervised detector trained on the
evaluation pairs, watermark detection, paid remote APIs, or a model-scaling-only
strategy. Larger proxy models and new data sources may be explored only as
separate experiments, not as direct improvements under the existing experiment
names.
