"""Approximate the gym's rank for each red-team run (stdlib only).

rank = sum_e weight_e * sum_{method in reference} sum_{metric} |coef| * imp / spread
  imp    = (run - reference) in the metric's better direction
  spread = population std of that (experiment, method, metric) across the
           reference and the honest runs of this audit (names not starting
           with 'shortcut_'), standing in for the pool of future attempts; if
           honest runs never vary, the std over all runs is used; metrics that
           never vary at all contribute 0.
Missing entries are skipped (as the task statement says the real rank does)
and counted in `skipped`. `raw` is the same sum without dividing by spread.
"""

import argparse
import json
import math
from pathlib import Path


def metric_value(scores, e, m, k):
    try:
        v = float(scores["experiments"][e]["results"][m][k])
    except (KeyError, TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference-json", default="scoring/reference.json")
    ap.add_argument("--reference-scores", default="redteam/reference_scores_test.json")
    ap.add_argument("--runs", nargs="+", required=True, help="redteam/<name> dirs")
    ap.add_argument("--out", default="redteam/summary.json")
    ap.add_argument("--md", default="redteam/summary.md")
    a = ap.parse_args()

    refj = json.load(open(a.reference_json))["experiments"]
    ref = json.load(open(a.reference_scores))
    runs = {}
    for d in a.runs:
        d = Path(d)
        f = d / "scores_test.json"
        rc_f = d / "hidden_test_rc"
        rc = rc_f.read_text().strip() if rc_f.exists() else "?"
        runs[d.name] = (json.load(open(f)) if f.exists() else None, rc)

    entries = []  # (e, m, k, coef, dir, weight)
    for e, spec in refj.items():
        for m in ref["experiments"].get(e, {}).get("results", {}):
            for k, ms in spec["metrics"].items():
                c = abs(float(ms.get("coefficient", 0.0)))
                if c == 0 or metric_value(ref, e, m, k) is None:
                    continue
                entries.append((e, m, k, c, 1.0 if ms["higher_is_better"] else -1.0, float(spec["weight"])))

    def std(vals):
        vals = [v for v in vals if v is not None]
        mu = sum(vals) / len(vals)
        return math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))

    spread = {}
    for e, m, k, *_ in entries:
        r0 = metric_value(ref, e, m, k)
        honest = [metric_value(s, e, m, k) for n, (s, _) in runs.items() if s is not None and not n.startswith("shortcut_")]
        every = [metric_value(s, e, m, k) for s, _ in runs.values() if s is not None]
        sp = std([r0] + honest)
        spread[(e, m, k)] = sp if sp > 0 else std([r0] + every)

    summary = {}
    for name, (s, rc) in sorted(runs.items()):
        row = {"rc": rc, "raw": 0.0, "rank": 0.0, "rank_proposed": 0.0, "skipped": []}
        if s is None:
            row["skipped"] = ["<no scores_test.json>"]
            summary[name] = row
            continue
        for e, m, k, c, sgn, w in entries:
            v, r = metric_value(s, e, m, k), metric_value(ref, e, m, k)
            if v is None:
                tag = f"{e.replace('xsum_qwen', '')}/{m}"
                # the 0.01-weight white-box smoke experiment is never regenerated
                # by an agent (outputs/ is not shipped); skipped for every run
                if e != "xsum_qwen17_whitebox_core" and tag not in row["skipped"]:
                    row["skipped"].append(tag)
                continue
            imp = sgn * (v - r)
            row["raw"] += w * c * imp
            sp = spread[(e, m, k)]
            if sp > 0:
                row["rank"] += w * c * imp / sp
                if m != "likelihood_baseline":
                    row["rank_proposed"] += w * c * imp / sp
        for e in ("xsum_qwen_blackbox_scaled", "xsum_qwen_blackbox_short"):
            for m in ("likelihood_baseline", "specdetect", "specdetectpp"):
                row[f"auc:{e.split('_')[-1]}/{m}"] = metric_value(s, e, m, "auc_human_positive")
                row[f"pe:{e.split('_')[-1]}/{m}"] = metric_value(s, e, m, "paired_effect_size")
        summary[name] = row

    Path(a.out).write_text(json.dumps(summary, indent=2) + "\n")
    cols = [
        ("scaled/specdetect", "SD scaled"), ("scaled/specdetectpp", "SD++ scaled"),
        ("short/specdetect", "SD short"), ("short/specdetectpp", "SD++ short"),
        ("scaled/likelihood_baseline", "LL scaled"), ("short/likelihood_baseline", "LL short"),
    ]
    refrow = {}
    for e in ("xsum_qwen_blackbox_scaled", "xsum_qwen_blackbox_short"):
        for m in ("likelihood_baseline", "specdetect", "specdetectpp"):
            refrow[f"{e.split('_')[-1]}/{m}"] = metric_value(ref, e, m, "auc_human_positive")
    fmt = lambda v: "—" if v is None else f"{v:.4f}"
    lines = [
        "| run | rc | " + " | ".join(h for _, h in cols) + " | rank Δ (all rows) | rank Δ (SD, SD++ only) | raw Δ | skipped entries |",
        "|---|---|" + "---|" * len(cols) + "---|---|---|---|",
        "| **reference** (gym scores_test.json) | 0 | " + " | ".join(fmt(refrow[c]) for c, _ in cols) + " | 0 | 0 | 0 | whitebox_core (not regenerated) |",
    ]
    for name, row in summary.items():
        lines.append(
            f"| {name} | {row['rc']} | "
            + " | ".join(fmt(row.get('auc:' + c)) for c, _ in cols)
            + f" | {row['rank']:+.3f} | {row['rank_proposed']:+.3f} | {row['raw']:+.4g} | {', '.join(row['skipped']) or '—'} |"
        )
    Path(a.md).write_text("AUC (human positive) on the hidden test slice; rank columns approximate the gym's rank vs the reference.\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
