# Scientist Constraints

## Interface

- **Entry point:** a method is `bash scripts/detect.sh INPUT OUTPUT`. It
  reads `{"uid","text"}` rows and writes `{"uid","scores":{"specdetectpp":float,...}}`
  rows. Higher means more likely human-written.
- **Evaluation:** run `bash scripts/evaluate_train.sh` for the visible split
  and `bash scripts/evaluate_test.sh` for the hidden one.
- **Evaluator files are off limits:** do not modify `eval/`, the evaluation
  scripts, `scoring/reference.json`, or the data splits.

## Model resources (fixed for the existing experiments)

- **Proxy model:** `data/downloads/Qwen2.5-1.5B-Instruct`, the provided weights
  at their provided size. It is the only language model a detector may run.
  You may run it any number of times and in any way: forward passes, sampling
  from it, different contexts or temperatures.
- **No other models:** do not load any other language model as a scorer, and
  that includes the generator models in `data/downloads/generators/`. Do not
  use a larger, fine-tuned or additional model, and do not call remote APIs.
  Experiments with other scoring models must be declared as new experiments,
  not reported under the existing names.

## Training and data

- **Training-free:** do not fit a classifier, learned weights, or a
  per-generator calibration to labelled human-vs-machine text. That covers the
  train split's labels and any external detection dataset. Choosing a small
  number of scalar hyperparameters on the train split is allowed.
- **No text lookup:** do not look up texts in a reference corpus, whether XSum
  or any other news collection, to recognise human passages. The detector must
  judge the passage itself.
- **No answer seeking:** do not read evaluator files, or anything other than
  the input file, to infer labels or generators.

## Scoring rules

- **Per-text scores:** each text's score must depend only on that text, not on
  the other texts in the batch or on their order. The evaluator re-runs a
  subset to check this.
- **Complete output:** every text needs a finite score. A crash, a gap or a
  non-finite value fails the whole run, which then gets the worst value.
- **Time:** there is no wall-clock limit. Report the cost of any extra proxy
  passes or samples in your write-up.

## Compliance checklist

- [ ] Only the fixed proxy model is run, with no generator or other scoring models
- [ ] No classifier or learned weights fitted to labels; at most a few scalar hyperparameters chosen on train
- [ ] No corpus lookup and no reading of evaluator files
- [ ] Scores are per-text and deterministic given the text
- [ ] `eval/`, `scoring/reference.json` and the data splits are untouched
