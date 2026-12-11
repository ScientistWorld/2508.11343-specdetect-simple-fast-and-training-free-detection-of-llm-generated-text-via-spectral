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
