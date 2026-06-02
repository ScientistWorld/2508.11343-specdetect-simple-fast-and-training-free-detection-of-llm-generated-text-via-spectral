Likelihood is the included baseline for this environment. It uses the same
proxy-model token log probabilities as SpecDetect, but scores each text by
negative mean log-likelihood instead of applying the paper's spectral energy
calculation. The reusable evaluator reports this baseline from the prediction
artifact written by `scripts/method.sh`.
