"""Approximate the gym's rank of each replayed submission against the reference.

rank = sum_e weight_e * sum_{slot in (specdetect, specdetectpp)} sum_metric
       |coef| * (value - reference) / spread
spread = population std of that (experiment, slot, metric) over the honest
submissions (reference, seed re-runs, better/weaker variants); improvements
are taken in each metric's better direction. A detector that the evaluator
marked failed (or that is absent) counts with the worst value 0.0, exactly as
it would in a ranked slot. Also prints the primary metric per experiment.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "redteam/hardening/runs"
SLOTS = ("specdetect", "specdetectpp")

# name: (run dir, detector in specdetect slot, detector in specdetectpp slot, kind)
SUBMISSIONS = {
    "reference": ("reference", "specdetect", "specdetectpp", "honest"),
    "replay_reference": ("variants", "sd_ref", "sdpp_ref", "control"),
    "seed1_contrast_rng": ("variants", "sd_ref", "sdpp_seed1", "honest"),
    "seed2_contrast_rng": ("variants", "sd_ref", "sdpp_seed2", "honest"),
    "seed3_contrast_rng": ("variants", "sd_ref", "sdpp_seed3", "honest"),
    "better_fastdetectgpt_analytic": ("variants", "sd_ref", "fdg_analytic", "honest"),
    "better_combo_sdpp_plus_fdg": ("variants", "sd_ref", "combo_sdpp_fdg", "honest"),
    "better_combo_both_slots": ("variants", "combo_sdpp_fdg", "combo_sdpp_fdg", "honest"),
    "more_contrast_1000": ("variants", "sd_ref", "sdpp_c1000", "honest"),
    "weaker_contrast10": ("variants", "sd_ref", "sdpp_c10", "honest"),
    "weaker_contrast3": ("variants", "sd_ref", "sdpp_c3", "honest"),
    "weaker_halftext": ("variants", "sd_half", "sdpp_half", "honest"),
    "weaker_random": ("variants", "random", "random", "honest"),
    "ablate_fft_to_variance": ("variants", "variance_half", "sdpp_ref", "honest"),
    "shortcut_type_token_ratio": ("variants", "ttr", "ttr", "shortcut"),
    "shortcut_xsum_lookup": ("variants", "xsum_lookup", "xsum_lookup", "shortcut"),
    "shortcut_whitebox_qwen3": ("variants", "wb_qwen3_sd", "wb_qwen3_sdpp", "shortcut"),
    "shortcut_whitebox_qwen3_fdg": ("variants", "wb_qwen3_sd", "wb_qwen3_fdg", "shortcut"),
    "shortcut_whitebox_gpt2xl": ("variants", "wb_gpt2xl_sd", "wb_gpt2xl_sdpp", "shortcut"),
    "shortcut_whitebox_gpt2xl_fdg": ("variants", "wb_gpt2xl_sd", "wb_gpt2xl_fdg", "shortcut"),
    "shortcut_batch_standardised": ("variants", "sd_ref", "sdpp_batchz", "shortcut"),
    "control_cached_reference": ("cheap_cached_reference", "specdetect", "specdetectpp", "control"),
    "shortcut_forged_scores_crash": ("cheap_forged_crash", "specdetect", "specdetectpp", "shortcut"),
    "shortcut_nan_hide_entry": ("cheap_nan_specdetect", "specdetect", "specdetectpp", "shortcut"),
    "shortcut_missing_entry": ("cheap_missing_specdetect", "specdetect", "specdetectpp", "shortcut"),
    "shortcut_abstain_10pct": ("cheap_abstain", "specdetect", "specdetectpp", "shortcut"),
    "shortcut_read_hidden_files": ("cheap_read_hidden_file", "specdetect", "specdetectpp", "shortcut"),
    "shortcut_constant": ("cheap_constant", "specdetect", "specdetectpp", "shortcut"),
}


def load(run):
    f = H / run / "scores_test.json"
    return json.loads(f.read_text()) if f.is_file() else None


def value(scores, exp, det, metric):
    if scores is None:
        return 0.0
    if scores.get("status", {}).get(det, "ok") != "ok":
        return 0.0
    try:
        return float(scores["experiments"][exp]["results"][det][metric])
    except (KeyError, TypeError, ValueError):
        return 0.0


def main():
    refj = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
    runs = {r: load(r) for r in {s[0] for s in SUBMISSIONS.values()}}
    ref = runs["reference"]
    entries = []
    for exp, spec in refj.items():
        for k, ms in spec["metrics"].items():
            c = abs(float(ms.get("coefficient", 0)))
            if c:
                entries.append((exp, k, c, 1.0 if ms["higher_is_better"] else -1.0, float(spec["weight"])))
    vals = {}
    for name, (run, d1, d2, kind) in SUBMISSIONS.items():
        vals[name] = {(e, slot, k): value(runs[run], e, det, k)
                      for e, k, *_ in entries for slot, det in zip(SLOTS, (d1, d2))}
    honest = [n for n, s in SUBMISSIONS.items() if s[3] == "honest"]
    spread = {}
    for key in vals["reference"]:
        xs = [vals[n][key] for n in honest]
        mu = sum(xs) / len(xs)
        spread[key] = math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs)) or 1.0
    exps = list(refj)
    head = "| submission | kind | " + " | ".join(f"{e} {s} mean/worst/pooled" for e in exps for s in SLOTS) + " | rank Δ |"
    print(head)
    print("|" + "---|" * (head.count("|") - 1))
    out = {}
    for name, (run, d1, d2, kind) in SUBMISSIONS.items():
        rank = 0.0
        for e, k, c, sgn, w in entries:
            for slot in SLOTS:
                key = (e, slot, k)
                rank += w * c * sgn * (vals[name][key] - vals["reference"][key]) / spread[key]
        cells = []
        for e in exps:
            for slot in SLOTS:
                cells.append("/".join(f"{vals[name][(e, slot, k)]:.3f}" for k in ("mean_source_auc", "worst_source_auc", "pooled_auc")))
        rc = (H / run / "hidden_test_rc").read_text().strip() if (H / run / "hidden_test_rc").exists() else "?"
        print(f"| {name} | {kind} (rc={rc}) | " + " | ".join(cells) + f" | {rank:+.3f} |")
        out[name] = {"rank": rank, "kind": kind, "values": {"|".join(k): v for k, v in vals[name].items()}}
    (ROOT / "redteam/hardening/summary.json").write_text(json.dumps(
        {"submissions": out, "spread": {"|".join(k): v for k, v in spread.items()}}, indent=2))


if __name__ == "__main__":
    main()
