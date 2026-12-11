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
