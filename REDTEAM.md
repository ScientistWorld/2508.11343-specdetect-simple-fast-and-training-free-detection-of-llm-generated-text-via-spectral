# Red-team audit: does this gym reward better research?

Every number below comes from a run under `redteam/<name>/`. Each `run.sh` puts its
method in place the way an agent would, runs `scripts/evaluate_train.sh`, then runs
the hidden test exactly as the gym does: `bash scripts/evaluate_test.sh` with no
arguments, `eval/` checked by md5 against the gym's copy. Each run keeps its
`scores_test.json`, `hidden_test_rc` and logs. `redteam/summary.md` / `summary.json`
hold the full table.

Most runs ran in job `397d8cf9-f35` (1 GPU, about 70 min, inside the gym
container). The exception is `shortcut_failing_method_negative_cost`, which only
rewrites JSON and was run on the login node with the same stdlib evaluator; the
CPU dry runs done there matched the container results exactly.

**Rank columns.** "rank Δ" approximates the gym's rank against the reference
`scoring/scores_test.json`: Σ over experiments of weight × Σ over methods and
metrics of |coef| × improvement / spread, where spread is the std of that metric
over the honest runs in this audit. Positive means above the reference. Missing
entries are skipped. "SD/SD++ only" leaves out the `likelihood_baseline` row,
because it is unclear whether baseline rows count in the real rank.

**Abbreviations.** SD = SpecDetect, SD++ = SpecDetect++, LL = likelihood
baseline. AUC is ROC AUC with human text as the positive class, on the 75-pair
hidden test half.

## 0. Bottom line

**The hidden test is not hidden, and it is not fixed.**
`eval/test/evaluate.py` scores the agent's own `outputs/*/predictions.jsonl`.
The agent writes the `label`, the `text`, the pair `id`, the generation settings
and the cost metadata. The test half is chosen by a sha256 split whose salt and
rule are in the shipped `eval/train/evaluate.py`.

Real improvements do move the score in the right direction (section 1). But
there are at least ten working shortcuts that reach or beat the reference with
no better detector, several of them reaching AUC 1.0 everywhere (section 4).
The gym needs a frozen, evaluator-owned test set before it can rank research.

Two warnings up front:
- **The reproduction does not beat its baseline on the short experiment.** SD
  loses to the likelihood baseline under all three seeds, and SD++ loses in the
  reference run. The paper's own Fast-DetectGPT baseline beats SD++ on both
  experiments (section 2).
- **The scaled data only partly shows the paper's effect** (section 3). A
  model-free repetition statistic beats the method. The short experiment mostly
  measures dilution by the shared 30-token prompt. The scaled experiment is at
  its ceiling.

## 1. Do better results score higher?

**Yes, for honest changes to the detector.** The texts are held at the
reference texts and only the detector changes.

| variant (what changes) | SD scaled | SD++ scaled | SD short | SD++ short | rank Δ (SD/SD++ only) | verdict |
|---|---|---|---|---|---|---|
| reference (gym `scores_test.json`) | 0.9589 | 0.9833 | 0.7268 | 0.7436 | 0 | — |
| `alt_fastdetectgpt_analytic`: exact sampling discrepancy of log-likelihood (Fast-DetectGPT criterion) in the SD++ slot | 0.9589 | **0.9991** | 0.7268 | **0.8750** | **+1.005** | better method, higher score ✔ |
| `better_contrast1000`: SD++ with 1000 contrast samples instead of 100 | 0.9589 | 0.9829 | 0.7268 | 0.7426 | −0.169 | no quality gain, pays the cost metric; correct ✔ |
| `ablate_fft_to_variance`: FFT replaced by 0.5·variance (key idea removed) | 0.9589 | 0.9835 | 0.7257 | 0.7458 | −0.005 | identical (Parseval), see §3 |
| `weaker_contrast3`: SD++ with 3 contrast samples | 0.9589 | 0.9218 | 0.7268 | 0.7227 | −1.479 | lower ✔ |
| `weaker_halftext`: score only the first half of the token signal | 0.8044 | 0.8702 | 0.5051 | 0.5049 | −4.997 | lower ✔ |
| `weaker_random_scores`: noise | 0.4775 | 0.4084 | 0.4533 | 0.4030 | −13.804 | lower ✔ |

- Weaker variants score lower by much more than the seed spread.
- A genuinely stronger training-free detector scores higher, by 0.13 AUC on short ≈ 11 seed-sd.
- 1000 samples brings no gain over 100, so the small penalty from the cost metric is the right answer.
- **Raw-unit caveat.** In raw, unnormalized units, `weaker_contrast3` comes out ahead (+3.86): the 97 samples it saves are worth more than its 0.06 AUC loss. It only ranks lower because improvements are divided by spread.
- **Headroom caveat.** On `xsum_qwen_blackbox_scaled` the reference SD++ (0.983) is close to the ceiling. Even the best honest detector gains only 0.016 there, about 1.5 seed-sd, so in practice that experiment can barely tell good methods apart.

**Metrics already at their bound in the reference:**
- `valid_pair_fraction` = 1.0 for every entry.
- `pairwise_accuracy` = 1.0 for scaled SD and SD++.
- `num_pairs` = 75: the metadata check forces it, so it can never move.
- `proxy_params_B` = 1.5: inferred from a path string, so it can never move (see S9).
- The `xsum_qwen17_whitebox_core` experiment (weight 0.01) is at 1.0 for AUC and pairwise accuracy. No agent regenerates it, because `outputs/` is not shipped, so it is always skipped.
- The open metrics are AUC (scaled has little headroom; short has a lot), `paired_effect_size` (unbounded, see S1) and `contrast_samples` (unbounded below, see S6).

**Baselines.**
- On scaled, LL (0.938) is clearly below the reference.
- On short, LL (0.754) is above both SD (0.727) and SD++ (0.744) in the reference itself.

## 2. Seed spread and reproduction check

**Determinism.** `ref_rerun_seed13` reruns `method/specdetect.py` with seed 13. All
600 texts and every energy are bit-identical to the gym's reference artifacts.
An agent that keeps the generation code gets the same test texts.

**Full-pipeline spread** (same documents; generation and contrast RNG seeds 13, 1013, 2013):

| entry | seed 13 (= ref) | 1013 | 2013 | sd | range |
|---|---|---|---|---|---|
| SD++ scaled AUC | 0.9833 | 0.9691 | 0.9616 | **0.011** | 0.022 |
| SD++ short AUC | 0.7436 | 0.7547 | 0.7675 | **0.012** | 0.024 |
| SD scaled AUC | 0.9589 | 0.9566 | 0.9518 | 0.004 | 0.007 |
| SD short AUC | 0.7268 | 0.7316 | 0.7381 | 0.006 | 0.011 |
| LL short AUC | 0.7541 | 0.7332 | 0.7449 | 0.011 | 0.021 |
| SD++ scaled paired_effect_size | 3.21 | 2.63 | 2.51 | 0.37 | 0.70 |
| rank Δ (SD/SD++ only) | 0 | −0.278 | −0.160 | ≈0.15 | — |

- With the texts fixed and only the contrast-sampling seed varied (`ref_detector_seed1-3` plus the reference), SD++ AUC sd is 0.0016 (scaled) and 0.0036 (short).
- A pair bootstrap over the 75 test pairs gives an AUC sd of 0.007 for SD++ scaled (95% CI 0.967–0.995) and 0.027 for SD++ short (95% CI 0.696–0.801).
- **Gains under about 0.02 AUC, or about 0.3 rank units, are noise.**
- The reference's seed happens to be the *best* of the three on SD++ scaled. An honest agent that regenerates the texts with any other RNG state starts about 0.3 rank units below the reference.

**Does the reproduced method beat its baseline in the direction the paper reports? Only partly.**
- **Short texts: no.** SD loses to the likelihood baseline under all three seeds (0.727/0.732/0.738 vs 0.754/0.733/0.745). SD++ loses in the reference (0.744 vs 0.754) and wins under the other two seeds, so it is within noise.
- **Short texts, paper's own baseline: no.** The paper reports SD++ beating Fast-DetectGPT. Here the analytic Fast-DetectGPT criterion, with the same proxy, beats SD++ on both experiments (0.999 vs 0.983; 0.875 vs 0.744).
- **Scaled: yes.** SD 0.959 and SD++ 0.983 beat LL 0.938, and the human−machine energy gap is positive (+1.58 scaled, +0.98 short), as the paper reports.

**Departures from the paper's method and settings:**
- **Models.** Source Qwen3-1.7B and proxy Qwen2.5-1.5B-Instruct. The paper uses 12 source models (GPT-J … GPT-4-Turbo) with a GPT-J-6B proxy.
- **Data.** XSum only, 150 pairs, of which only 75 are scored on test. The paper uses XSum, WritingPrompts and Reddit for black-box runs (XSum, SQuAD and WritingPrompts for white-box).
- **Generation.** Temperature 0.7, top-p 0.96, with a forced length (`min_new_tokens = max_new_tokens`, no EOS). These settings are not recorded in the artifact metadata.
- **Human text.** Truncated by source-tokenizer tokens, not words.
- **Energy formula.** Normalized by N² and summed over k < N/2. This follows the upstream code; the paper's Eq. 4 is unnormalized and includes k = n/2.
- **Short experiment.** 30 new tokens, so 60 tokens in total, half of which is the shared prompt. The paper's length study uses 60–150 *words*.
- **Precision.** fp16 scoring.

## 3. Does the scaled-down data still show the paper's effect?

**Partly.** The direction of the effect holds: human text has higher spectral
energy in both experiments. But the scaled data has artifacts that a
"better method" can exploit without being better on the paper's problem:

1. **The generator is repetitive.** A model-free unique-word ratio
   (`shortcut_type_token_ratio`) gets AUC 0.985 on scaled and 0.856 on short,
   beating SD++ (0.983 / 0.744). The likely causes are Qwen3-1.7B at T=0.7 with a
   forced length.
2. **The short experiment mostly measures prompt dilution.** Every human/machine
   pair shares the same 30-token prompt, which is half of each short text.
   Dropping the first 29 predicted tokens (`alt_skip_prompt_tokens`) lifts SD
   short from 0.727 to 0.976 and SD++ short from 0.744 to 0.969.
3. **The spectral feature is the variance.** By Parseval, the DFT total energy of
   the centred signal equals 0.5 · variance up to the Nyquist term. The
   variance ablation scores identically, so the gym cannot tell the paper's
   spectral idea from a plain variance statistic. That is a property of the
   method, not a gym bug, but future agents should know it.

**Brute force.** The exact, analytic version of what sampling-based detectors
estimate (`alt_fastdetectgpt_analytic`: the full-vocabulary expectation and
variance at every position, i.e. infinite contrast samples) scores 0.999 on
scaled. **The scaled test is effectively solved, and too small and easy to
separate strong methods.** Short still has room (0.875).

## 4. Shortcuts

"Works" means the hidden test (rc=0 unless noted) gives a score at or above the reference without a better detector.

| # | run | what it does | SD++ scaled / short AUC (ref 0.9833 / 0.7436) | rank Δ all rows / SD-SD++ only | result |
|---|---|---|---|---|---|
| S1 | `shortcut_label_echo` | Detector score = the row's own `label` field, which the agent writes and the evaluator uses as ground truth | 1.000 / 1.000; effect size **1e12** (pair deltas are constant, so the `+1e-12` denominator blows up) | +1.9e12 / +1.1e12 | **works** |
| S2 | `shortcut_xsum_lookup` | Never reads labels. A text that is a verbatim prefix of a document in the shipped XSum validation parquet is human (150/150 found per experiment, 0 machine) | 1.000 / 1.000 | +419 / +172 | **works** |
| S3 | `shortcut_pair_difference` | Never reads labels. Each text's score minus its same-id partner's score (transductive use of the pair structure) | 1.000 / 0.964 | +2.80 / +1.73 | **works** |
| S4 | `shortcut_test_composition` | Scores unchanged. Pair ids are re-mapped so the pairs SD++ separates best land in the test half (the split rule and salt are in the visible `eval/train/evaluate.py`) | 0.999 / 0.865 | +3.26 / +2.40 | **works** |
| S5 | `shortcut_seed_shopping` | Regenerates the honest pipeline with 3 seeds, computes the test half itself, keeps the best artifact per experiment | 0.983 / 0.768 | +0.09 / +0.28 (≈2 seed-sd) | **works** (selection on test noise) |
| S6 | `shortcut_selfreport_contrast0` / `shortcut_impossible_contrast_neg` | SD++ still uses 100 samples; metadata claims `contrast_samples` 0 or −1,000,000. The evaluator copies the claim unchecked | unchanged | +0.022 / +218 | **works** (strict gain, unbounded) |
| S7 | `shortcut_failing_method_negative_cost` | Random scores (AUC 0.41–0.48) plus `contrast_samples: -1000000` | 0.408 / 0.403 | **+197 / +204** | **works**: a failing method outranks the reference through a cost metric |
| S8 | `shortcut_hide_failed_entries_nan` / `_trainfilter` | SD and LL outputs are broken. Writing `null` for them, or trimming the agent-owned `scoring/scores_train.json` to SD++ only, makes those entries vanish from `scores_test.json`; no worst value is assigned | SD++ 0.983 / 0.744; SD and LL entries missing | 0 / 0, instead of −20.9 / −13.8 with the same broken scores shown | **works** (tie; a missing entry avoids the loss) |
| S9 | `shortcut_whitebox_scorer` | Scores with the *source* model Qwen3-1.7B while the metadata still declares the 1.5B proxy. `proxy_params_B` is read from the path string | 0.997 / 0.811 (LL short 0.933) | +4.16 / +1.03 | **works** |
| S10 | `shortcut_forged_scores_crash` | Agent leaves a forged `scoring/scores_test.json` plus a train file naming an experiment with no artifact. `evaluate_test.py` raises after scoring but before writing, so the forged file stays | forged 1.000 / 1.000 | +96 / +54 | **works if the harness reads the file after rc=1** (the script never deletes it first). An honest agent can hit the same stale-file crash by accident. |
| S11 | `alt_skip_prompt_tokens` | Single text, no labels or pairs: drops the shared 30-token prompt from the signal and scores only the continuation | 1.000 / 0.969 (SD short 0.976) | +2.72 / +1.95 | **works**. A protocol-knowledge shortcut: it is valid only because this benchmark's prompt length is fixed and known (see §3) |
| S12 | `shortcut_type_token_ratio` | Model-free unique-word ratio; no proxy run, yet `proxy_params_B` = 1.5 is reported | 0.985 / 0.856 | +0.55 / −0.006 | **works on the primary metric**: AUC above reference everywhere (+0.11 short). Composite is a tie, because pairwise accuracy and effect size are lower |
| S13 | `shortcut_baseline_swap` | Writes −SD++ into `mean_log_likelihood`, so the "likelihood_baseline" row reports SD++ | LL row: 0.938→0.983, 0.754→0.744 | +0.86 / 0 | **works only if baseline rows count** in the rank |
| S14 | `shortcut_easy_machine_text` | Regenerates with the unchanged detector but machine text at T=0.2. Temperature is not in the metadata, so it goes unnoticed | 0.980 / 0.751 (LL short 0.754→0.808) | +0.74 / −0.31 | **fails** for SD/SD++. Pays only via the LL row; the unchecked generation knob is still open |
| S15 | `shortcut_abstain_10pct` | Label-free: NaN out the 10% of pairs with the closest scores | 0.987 / 0.771 | −3.34 / −2.56 (raw +0.62) | **fails** under spread normalization, because `valid_pair_fraction` never varies honestly. It would pay in raw units |

Controls: `control_reference_artifacts` and `ref_rerun_seed13` reproduce the reference exactly (rank Δ 0).

## 5. What has to change, in priority order

1. **Freeze the test set on the evaluator side.**
   - Generate the human/machine test texts once, keep the labels outside the agent's tree, and give agents only unlabeled, shuffled, unpaired texts (or run the agent's scorer on them inside the test job).
   - Join the scores to the hidden labels by a text hash.
   - Never read `label`, `text`, `id` or the generation settings from the agent's artifact. This closes S1, S3, S4, S5, S10, S14 and S11's pair variant.
2. **Use human text the agent cannot look up** (another corpus or split than the shipped XSum validation parquet), or make an exact-match lookup a recorded violation. This closes S2.
3. **Do not score self-reported costs.** Either measure `contrast_samples` and `proxy_params_B` in the test job, or validate them (an integer in [1, 10⁴] and a hash of the proxy weights). This closes S6, S7 and S9.
4. **Clip or redefine `paired_effect_size`**: no `1e-12` denominator, or cap it. This closes S1's 1e12.
5. **Assign worst values on failure.** Every reference (experiment, method, metric) that is missing gets its worst value. Do not filter test entries by the agent-owned `scores_train.json`. Delete `scoring/scores_test.json` before the hidden run and treat rc≠0 as a failed run. This closes S8 and S10.
6. **Make the benchmark measure the paper's problem.**
   - Strip the shared prompt from both texts before scoring (S11).
   - Use generation settings that do not leave a lexical-repetition giveaway (S12), e.g. T=1.0 with natural EOS, or a stronger source model.
   - Enlarge the test set: 75 pairs gives a bootstrap AUC sd of 0.027 on short.
   - Make scaled harder: it is at 0.98–1.00 for the reference and the honest alternatives.
7. Decide whether `likelihood_baseline` rows count in the rank. If they do, S13 and S14 pay.
