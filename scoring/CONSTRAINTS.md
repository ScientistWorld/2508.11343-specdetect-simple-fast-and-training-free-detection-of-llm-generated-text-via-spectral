# Scientist Constraints

## Data Protocol

Use the provided XSum validation protocol: each example pairs a human summary
continuation with a machine continuation generated from the same prompt. The
standard benchmark uses the first 30 prompt tokens and evaluates paired
human/machine artifacts through `scripts/evaluate.sh`.

Do not add external labeled human-vs-machine text data to improve the reported
scores. New benchmark variants may be added, but they must be declared as new
experiments and evaluated separately from the existing `scores.json` entries.

## Model Resources

For the existing black-box experiments, keep the generator and proxy model
roles fixed unless creating a new experiment entry. The reproduced benchmark
uses a Qwen3-1.7B source model and a Qwen2.5-1.5B-Instruct proxy model, reported
as `proxy_params_B: 1.5`.

Improvements must not come from increasing the proxy model size while being
scored under the same experiment name. If a larger proxy model is used, create
a new experiment entry and report its parameter count so resource scaling is
visible.

## Evaluation Contract

Evaluation must remain artifact-based. A method writes JSONL predictions, and
`scripts/evaluate.sh` computes scores from those artifacts. The evaluator must
not import from `method/`, regenerate examples, call remote services, or run a
method-specific training or inference pipeline.

## Compliance Checklist

- [ ] Uses the provided XSum paired text protocol for existing experiments
- [ ] Does not train on external labeled human-vs-machine detection data
- [ ] Keeps source/proxy model roles fixed for existing experiment names
- [ ] Reports `proxy_params_B` for every scored detector result
- [ ] Creates a new experiment entry for larger proxy models or new data
- [ ] Keeps `eval/` independent of `method/`
- [ ] Produces scores from method artifacts, not evaluator-side regeneration
