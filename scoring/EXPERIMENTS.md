# Experiments

Both experiments score one ranked detector entry (`specdetectpp`) on
evaluator-owned texts. Higher AUC is better.

## xsum_blackbox_long (weight 0.6)

**Question:** can a training-free detector, using only a fixed proxy language
model, separate human news continuations from machine continuations when it
does not know which model wrote them?

**Setup:** passages are 60–160 words (median about 135). There are several generator
groups, and some are not seen in the train split. Within each group, human and
machine passages are matched in length and lexical diversity, so surface
statistics carry no label signal.

**Metrics:**

- **Mean per-generator AUC (primary).** Corresponds to the paper's main
  black-box comparison.
- **Worst per-generator AUC (constraint).** An average gain must not come from
  giving up one generator.
- **Pooled AUC.** Measures whether a single threshold would work across
  generators.

## xsum_blackbox_short (weight 0.4)

**Question:** does the same detector stay useful when each passage is only 40
words long?

**Setup:** the same groups and matching as the long experiment. This is the
paper's text-length stress axis: shorter passages carry less evidence, and
every detector loses accuracy.
