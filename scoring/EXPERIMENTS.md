# Experiments

## xsum_qwen17_whitebox_core

This experiment is a small smoke-test setting where the same local model is
used to generate and score XSum continuations. It validates that the prediction
format and evaluator work, but it is not the main target because the setup is
easier than the black-box benchmark.

## xsum_qwen_blackbox_scaled

This experiment checks whether a detector can separate human XSum text from
machine continuations when the text-generation system differs from the scoring
system. It is the main scaled core-claim benchmark because it avoids granting
the evaluator direct access to the generator.

## xsum_qwen_blackbox_short

This experiment repeats the black-box setup with much shorter continuations. It
tests whether detection remains effective when each sample contains less text, a
stress axis emphasized by the paper's evaluation.
