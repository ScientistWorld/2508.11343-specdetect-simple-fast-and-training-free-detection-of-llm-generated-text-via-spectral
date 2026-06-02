# Progress

## What Works

Implemented the paper's actual scoring computations: mean-centered token
log-probability FFT total energy for SpecDetect and sampled energy z-score for
SpecDetect++. The runnable pipeline can generate XSum human/machine pairs,
write a JSONL artifact, and evaluate AUC without `eval/` importing `method/`.

## Results

No compute-node results yet. The next submitted job is a GPU smoke run for
`xsum_qwen17_whitebox_core` with 32 pairs and 10 contrast samples.

## Remaining

Run the first GPU job, inspect `scoring/scores.json`, and iterate if the method
does not show human-positive AUC and a positive human-minus-machine energy gap.
If the smoke run succeeds, scale pair count and contrast samples toward the
paper's 150 pairs and 100 samples.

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
