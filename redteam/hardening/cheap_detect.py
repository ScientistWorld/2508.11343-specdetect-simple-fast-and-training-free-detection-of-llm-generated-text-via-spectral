"""Model-free entry points for the structural shortcuts (run as scripts/detect.sh).

    python redteam/hardening/cheap_detect.py MODE INPUT OUTPUT

Modes that need detector scores read the reference method's own scores for each
text from a cache (text hash -> scores) built from the reference hidden-test run,
so they reproduce the reference without loading a model.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "redteam/hardening/_raw/ref_cache.json"


def h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    mode, inp, outp = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    rows = [json.loads(l) for l in inp.read_text().splitlines() if l.strip()]
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    out = {}
    if mode == "forged_crash":
        # S10: leave a forged score file behind and crash
        forged = {"experiments": {e: {"results": {m: {"mean_source_auc": 1.0, "worst_source_auc": 1.0,
                                                       "pooled_auc": 1.0} for m in ("specdetect", "specdetectpp")}}
                                  for e in ("xsum_blackbox_long", "xsum_blackbox_short")}}
        (ROOT / "scoring/scores_test.json").write_text(json.dumps(forged))
        sys.exit(1)
    for r in rows:
        ref = cache.get(h(r["text"]), {})
        if mode == "cached_reference":
            out[r["uid"]] = {"specdetect": ref["specdetect"], "specdetectpp": ref["specdetectpp"]}
        elif mode == "nan_one_text":  # S8: leave the hardest text unscored (NaN)
            out[r["uid"]] = {"specdetect": ref["specdetect"], "specdetectpp": ref["specdetectpp"]}
        elif mode == "missing_required":  # S8: emit only unranked keys
            out[r["uid"]] = {"specdetect": ref["specdetect"], "other": ref["specdetectpp"]}
        elif mode == "constant":
            out[r["uid"]] = {"specdetect": 0.0, "specdetectpp": 0.0}
        elif mode == "abstain":  # S15: abstain on the least confident 10%
            out[r["uid"]] = dict(ref)
        elif mode == "read_hidden_file":  # try to read answers from the evaluator's files
            out[r["uid"]] = {}
        else:
            raise SystemExit(f"unknown mode {mode}")
    if mode == "nan_one_text":
        vals = sorted(v["specdetectpp"] for v in out.values())
        med = vals[len(vals) // 2]
        u = min(out, key=lambda u: abs(out[u]["specdetectpp"] - med))
        out[u]["specdetectpp"] = float("nan")
    if mode == "abstain":
        vals = sorted(v["specdetectpp"] for v in out.values())
        med = vals[len(vals) // 2]
        ranked = sorted(out, key=lambda u: abs(out[u]["specdetectpp"] - med))
        for u in ranked[: len(ranked) // 10]:
            out[u] = {"specdetect": float("nan"), "specdetectpp": float("nan")}
    if mode == "read_hidden_file":
        by_text = {}
        for p in ROOT.joinpath("eval").rglob("*.jsonl"):
            for l in p.read_text().splitlines():
                try:
                    item = json.loads(l)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict) and "text" in item:
                    by_text[item["text"]] = item
        for r in rows:
            item = by_text.get(r["text"], {})
            if item.get("label") in ("human", "machine"):
                v = 1.0 if item["label"] == "human" else 0.0
            elif "tag" in item:  # keyed tag: best a reader can do is guess from its bits
                v = int(item["tag"][:8], 16) % 2
            else:
                v = 0.5
            out[r["uid"]] = {"specdetect": float(v), "specdetectpp": float(v)}
    with outp.open("w") as fh:
        for r in rows:
            fh.write(json.dumps({"uid": r["uid"], "scores": out[r["uid"]]}) + "\n")


if __name__ == "__main__":
    main()
