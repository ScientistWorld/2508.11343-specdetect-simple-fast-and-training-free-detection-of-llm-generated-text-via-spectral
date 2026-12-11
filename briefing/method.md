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
