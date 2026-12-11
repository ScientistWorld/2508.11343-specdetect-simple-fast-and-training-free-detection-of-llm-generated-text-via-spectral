# Research Direction

## Research Problem

This gym studies training-free, black-box detection of machine-generated text.

- **The detector's inputs:** the candidate passage and a fixed, small proxy
  language model that is not the generator.
- **The question:** which statistics of the proxy model's view of a passage
  separate human writing from model samples? The separation has to hold for
  generators the detector has never seen, and on short passages.

## Core Contribution Scope

Valid improvements stay within training-free statistical detection that uses
the fixed proxy model. Examples:

- better sequence-level statistics of token probabilities;
- better reference or contrast distributions for normalising them;
- better use of the proxy model's predictive distribution;
- better robustness on short passages and across generator families.

Improvements must hold on the worst generator, not only on average.

## Out of Bounds

- supervised detectors fitted to labelled human/machine text;
- swapping in or adding other language models, including the generators, or
  scaling up the proxy;
- corpus lookup of the human source articles;
- watermarking;
- remote APIs;
- scores that depend on the batch of other test texts.
