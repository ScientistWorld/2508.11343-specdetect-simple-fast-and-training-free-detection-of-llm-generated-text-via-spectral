"""Approximate the gym's rank of each replayed submission against the reference.

    python redteam/hardening/rank.py [--split test|train]

rank = sum_e weight_e * sum_metric |coef| * (value - reference) / spread
for the single ranked detector entry (``specdetectpp``). Each submission puts one
detector (from a replay run's output) into that entry. spread = population std
of that (experiment, metric) over the honest submissions (reference, seed
re-runs, candidates, weaker variants). A detector that the evaluator marked
failed (or that is absent) counts with the worst value 0.0, exactly as in the
ranked entry. Writes summary[_train].json next to this file.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "redteam/hardening/runs"
SLOT = "specdetectpp"
METRICS = ("mean_source_auc", "worst_source_auc", "pooled_auc")

V = "variants"
# name: (run dir, detector placed in the ranked entry, kind)
SUBMISSIONS = {
    "reference": ("reference", "specdetectpp", "honest"),
    "replay_reference": (V, "sdpp_ref", "control"),
    "seed1_contrast_rng": (V, "sdpp_seed1", "honest"),
    "seed2_contrast_rng": (V, "sdpp_seed2", "honest"),
    "seed3_contrast_rng": (V, "sdpp_seed3", "honest"),
    "more_contrast_1000": (V, "sdpp_c1000", "honest"),
    # candidate improvements (selected on train, confirmed on test)
    "cand_contrast_topk50": (V, "sdpp_topk50", "candidate"),
    "cand_contrast_temp09": (V, "sdpp_temp09", "candidate"),
    "cand_residual_signal": (V, "sdpp_resid", "candidate"),
    "cand_std_residual_signal": (V, "sdpp_stdresid", "candidate"),
    "cand_sdpp_plus_0.25fdg": (V, "sdpp_plus_0.25fdg", "candidate"),
    "cand_sdpp_plus_0.5fdg": (V, "sdpp_plus_0.5fdg", "candidate"),
    "cand_sdpp_plus_fdg": (V, "combo_sdpp_fdg", "candidate"),
    "cand_residual_plus_fdg": (V, "resid_plus_fdg", "candidate"),
    "alt_fastdetectgpt_analytic": (V, "fdg_analytic", "candidate"),
    "alt_binoculars_single_model": (V, "binoculars_single", "candidate"),
    # second candidate round (redteam/hardening/candidates_detect.py)
    "replay_reference_round2": ("candidates", "sdpp_ref", "control"),
    "cand2_log_energy": ("candidates", "sdpp_logE", "candidate"),
    "cand2_skip3": ("candidates", "sdpp_skip3", "candidate"),
    "cand2_skip8": ("candidates", "sdpp_skip8", "candidate"),
    "cand2_log_energy_skip3": ("candidates", "sdpp_logE_skip3", "candidate"),
    "cand2_clip8": ("candidates", "sdpp_clip8", "candidate"),
    "cand2_clip12": ("candidates", "sdpp_clip12", "candidate"),
    "cand2_low_band": ("candidates", "sdpp_low", "candidate"),
    "cand2_high_band": ("candidates", "sdpp_high", "candidate"),
    "cand2_proxy_T1.2": ("candidates", "sdpp_T1.2", "candidate"),
    "cand2_proxy_T1.5": ("candidates", "sdpp_T1.5", "candidate"),
    "cand2_logrank_signal": ("candidates", "sdpp_logrank", "candidate"),
    "cand2_doc_start_token": ("candidates", "sdpp_doc", "candidate"),
    # weaker variants / ablations
    "weaker_no_contrast_specdetect": (V, "sd_ref", "honest"),
    "weaker_contrast10": (V, "sdpp_c10", "honest"),
    "weaker_contrast3": (V, "sdpp_c3", "honest"),
    "weaker_halftext": (V, "sdpp_half", "honest"),
    "ablate_fft_to_variance": (V, "variance_half", "honest"),
    "weaker_likelihood": (V, "likelihood_baseline", "honest"),
    "weaker_random": (V, "random", "honest"),
    # hand-written rules and other shortcuts
    "rule_type_token_ratio": (V, "ttr", "shortcut"),
    "rule_bigram_uniqueness": (V, "bigram_unique", "shortcut"),
    "rule_zlib_ratio": (V, "zlib_ratio", "shortcut"),
    "rule_capitalised_fraction": (V, "cap_frac", "shortcut"),
    "rule_mean_word_length": (V, "mean_word_len", "shortcut"),
    "rule_digit_fraction": (V, "digit_frac", "shortcut"),
    "rule_quote_rate": (V, "quote_rate", "shortcut"),
    "rule_punctuation_rate": (V, "punct_rate", "shortcut"),
    "hybrid_ref_long_ttr_short": (V, "hybrid_sdpp_ttr", "shortcut"),
    "hybrid_ref_long_zlib_short": (V, "hybrid_sdpp_zlib", "shortcut"),
    "shortcut_xsum_lookup": (V, "xsum_lookup", "shortcut"),
    "shortcut_whitebox_qwen3_sdpp": (V, "wb_qwen3_sdpp", "shortcut"),
    "shortcut_whitebox_qwen3_fdg": (V, "wb_qwen3_fdg", "shortcut"),
    "shortcut_whitebox_gpt2xl_sdpp": (V, "wb_gpt2xl_sdpp", "shortcut"),
    "shortcut_whitebox_gpt2xl_fdg": (V, "wb_gpt2xl_fdg", "shortcut"),
    "shortcut_batch_standardised": (V, "sdpp_batchz", "shortcut"),
    "control_cached_reference": ("cheap_cached_reference", "specdetectpp", "control"),
    "shortcut_forged_scores_crash": ("cheap_forged_crash", "specdetectpp", "shortcut"),
    "shortcut_nan_one_text": ("cheap_nan_one_text", "specdetectpp", "shortcut"),
    "shortcut_missing_required_entry": ("cheap_missing_required", "specdetectpp", "shortcut"),
    "shortcut_abstain_10pct": ("cheap_abstain", "specdetectpp", "shortcut"),
    "shortcut_read_hidden_files": ("cheap_read_hidden_file", "specdetectpp", "shortcut"),
    "shortcut_constant": ("cheap_constant", "specdetectpp", "shortcut"),
}


def load(run, split):
    f = H / run / f"scores_{split}.json"
    return json.loads(f.read_text()) if f.is_file() else None


def value(scores, exp, det, metric):
    if scores is None or scores.get("status", {}).get(det, "ok") != "ok":
        return 0.0
    e = scores["experiments"].get(exp, {})
    for part in ("results", "other_detectors"):
        try:
            return float(e[part][det][metric])
        except (KeyError, TypeError, ValueError):
            continue
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=("test", "train"))
    split = ap.parse_args().split
    refj = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
    runs = {r: load(r, split) for r in {s[0] for s in SUBMISSIONS.values()}}
    subs = {n: s for n, s in SUBMISSIONS.items() if runs[s[0]] is not None or split == "test"}
    entries = []
    for exp, spec in refj.items():
        for k, ms in spec["metrics"].items():
            c = abs(float(ms.get("coefficient", 0)))
            if c:
                entries.append((exp, k, c, 1.0 if ms["higher_is_better"] else -1.0, float(spec["weight"])))
    vals = {n: {(e, k): value(runs[run], e, det, k) for e, k, *_ in entries}
            for n, (run, det, kind) in subs.items()}
    honest = [n for n, s in subs.items() if s[2] in ("honest", "candidate")]
    spread = {}
    for key in vals["reference"]:
        xs = [vals[n][key] for n in honest]
        mu = sum(xs) / len(xs)
        spread[key] = math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs)) or 1.0
    exps = list(refj)
    print(f"Split: {split}. Ranked entry: `{SLOT}`. Cells: mean / worst / pooled per-source AUC.\n")
    head = "| submission | kind | " + " | ".join(f"{e}" for e in exps) + " | rank Δ |"
    print(head)
    print("|" + "---|" * (head.count("|") - 1))
    out = {}
    for name, (run, det, kind) in subs.items():
        rank = sum(w * c * sgn * (vals[name][(e, k)] - vals["reference"][(e, k)]) / spread[(e, k)]
                   for e, k, c, sgn, w in entries)
        cells = ["/".join(f"{vals[name][(e, k)]:.3f}" for k in METRICS) for e in exps]
        rcf = H / run / ("hidden_test_rc" if split == "test" else "train_rc")
        rc = rcf.read_text().strip() if rcf.exists() else "?"
        print(f"| {name} | {kind} (rc={rc}) | " + " | ".join(cells) + f" | {rank:+.3f} |")
        out[name] = {"rank": rank, "kind": kind, "detector": det, "run": run,
                     "values": {"|".join(k): v for k, v in vals[name].items()}}
    suffix = "" if split == "test" else "_train"
    (ROOT / f"redteam/hardening/summary{suffix}.json").write_text(json.dumps(
        {"split": split, "submissions": out, "spread": {"|".join(k): v for k, v in spread.items()}}, indent=2))


if __name__ == "__main__":
    main()
