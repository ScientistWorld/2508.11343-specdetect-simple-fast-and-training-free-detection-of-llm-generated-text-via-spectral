# Overview

- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->
# Overview

SpecDetect reframes LLM-generated text detection as signal processing. It uses
a proxy language model to obtain per-token log probabilities, applies an FFT to
the centered sequence, and uses total spectral energy as a human-text score.
The paper reports that human text has consistently higher spectral energy than
LLM text, and that the sampling-normalized SpecDetect++ variant improves AUC
while remaining training-free.

The packaged reproduction first smoke-tests a scaled white-box XSum benchmark,
then runs black-box XSum experiments with Qwen3-1.7B as source and
Qwen2.5-1.5B-Instruct as proxy. It preserves the paper's generation protocol
structure and exact spectral/sampling computations while reducing model size and
sample count for the available compute budget.
