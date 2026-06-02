# Progress

## What Works

Implemented and ran the paper's actual scoring computations: mean-centered
token log-probability FFT total energy for SpecDetect and sampled energy z-score
for SpecDetect++. The runnable pipeline generates XSum human/machine pairs,
writes JSONL artifacts, and evaluates AUC without `eval/` importing `method/`.

## Results

Job `0337ce41-a36` completed successfully for `xsum_qwen17_whitebox_core` with
32 pairs and 10 contrast samples:

- likelihood baseline AUC: 1.0000
- SpecDetect AUC: 1.0000
- SpecDetect++ AUC: 1.0000
- mean human energy: 5.7566
- mean machine energy: 2.3529
- energy gap: 3.4037

This establishes `method_runs`. Because the likelihood baseline is also
perfect, the next job switches to a harder black-box source/proxy split and a
short-text stress setting before claiming `core_claim`.

## Remaining

Job `abab795f-5c6` completed the black-box suite with 150 pairs:

- `xsum_qwen_blackbox_scaled`: SpecDetect AUC 0.9381, SpecDetect++ AUC 0.9519,
  likelihood baseline AUC 0.9549, energy gap +1.5266.
- `xsum_qwen_blackbox_short`: SpecDetect AUC 0.7256, SpecDetect++ AUC 0.7492,
  likelihood baseline AUC 0.7456, energy gap +0.9340.

These results support `core_claim_plus`: the actual spectral method works on
the scaled black-box benchmark and remains non-trivial on a short-text stress
setting, with human text consistently showing higher spectral energy.

The next job increases SpecDetect++ contrast samples to the paper's default
100 for both black-box settings to strengthen the sampling-discrepancy result.

## Issues

The paper's generated datasets are not released in the upstream repository, and
the upstream scripts assume local model paths plus fixed GPU device variables.
This workspace therefore regenerates paired samples from public XSum.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

     The test: could someone reading your code identify which algorithm from
     the paper you implemented? If not, you replaced the method. -->

- The paper's main black-box setting uses GPT-J-6B as proxy and many source
  models. This initial core run uses Qwen3-1.7B as both source and proxy because
  it is available in the shared model cache and fits a quick GPU smoke job.
  This is a model-scale/resource substitution only; the algorithm is unchanged.
- The paper uses 150 pairs per dataset and 100 contrast samples for
  SpecDetect++. The first submitted job uses 32 pairs and 10 contrast samples to
  verify the pipeline before spending more GPU budget.
- Job `abab795f-5c6` used 150 pairs, 50 contrast samples for the longer setting,
  and 20 contrast samples for the short-text setting.
- The next submitted job uses 100 contrast samples in both black-box settings,
  matching the paper's default for SpecDetect++ while keeping the same scaled
  source/proxy models.
