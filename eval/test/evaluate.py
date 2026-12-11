"""Hidden-test evaluator: runs the method on evaluator-owned texts and scores it.

    python eval/test/evaluate.py [--scores scoring/scores_test.json] [--keep-raw DIR]

1. Loads the frozen hidden test set (``eval/test/test_set.jsonl``: text plus a
   keyed tag; labels and generator names are not stored in readable form).
2. Writes the texts, unlabelled and shuffled, to a temporary file and runs the
   method's entry point ``bash scripts/detect.sh INPUT OUTPUT``.
3. Re-runs the entry point on a small subset in a different order and requires
   each text's score to be (nearly) the same: a score must be a function of the
   text, not of the batch it arrives in.
4. Only after the method has returned are the tags decoded into labels and
   generator names, and every metric is computed here from the raw scores.

Only the required detector entry (``protocol.json``) is scored and ranked; it
is always written. Any other score keys the method emits are reported under
``other_detectors`` for information and never ranked. A required detector that
is missing, crashes, leaves a text unscored, emits a non-finite score or fails
the consistency check gets the worst value (0.0) in every scored metric.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TAG_KEY = b"specdetect-gym-hidden-test-v2::7c1e9a4f0b6d"
METRICS = ("mean_source_auc", "worst_source_auc", "pooled_auc")
WORST = 0.0


def keyed(message: str, n: int) -> str:
    return hmac.new(TAG_KEY, message.encode("utf-8"), hashlib.sha256).hexdigest()[:n]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ----------------------------------------------------------------------------- metrics
def auc(pos: list[float], neg: list[float]) -> float:
    """ROC AUC (Mann-Whitney U) with ties counted as one half; ``pos`` = human."""
    scored = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    rank_sum, i = 0.0, 0
    while i < len(scored):
        j = i
        while j < len(scored) and scored[j][0] == scored[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        rank_sum += avg_rank * sum(lbl for _, lbl in scored[i:j])
        i = j
    n_pos, n_neg = len(pos), len(neg)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def experiment_metrics(rows: list[dict], scores: dict[str, float]) -> tuple[dict, dict]:
    per_source = {}
    for src in sorted({r["source"] for r in rows}):
        group = [r for r in rows if r["source"] == src]
        per_source[src] = auc([scores[r["uid"]] for r in group if r["label"] == "human"],
                              [scores[r["uid"]] for r in group if r["label"] == "machine"])
    pooled = auc([scores[r["uid"]] for r in rows if r["label"] == "human"],
                 [scores[r["uid"]] for r in rows if r["label"] == "machine"])
    metrics = {
        "mean_source_auc": sum(per_source.values()) / len(per_source),
        "worst_source_auc": min(per_source.values()),
        "pooled_auc": pooled,
    }
    return metrics, per_source


# ----------------------------------------------------------------------------- method run
def run_method(rows: list[dict], workdir: Path, tag: str) -> tuple[int, dict, str]:
    """Run scripts/detect.sh on ``rows`` (uid, text). Returns rc, parsed scores, note."""
    inp, out = workdir / f"{tag}_input.jsonl", workdir / f"{tag}_output.jsonl"
    inp.write_text("".join(json.dumps({"uid": r["uid"], "text": r["text"]}, ensure_ascii=False) + "\n"
                           for r in rows), encoding="utf-8")
    proc = subprocess.run(["bash", "scripts/detect.sh", str(inp), str(out)], cwd=ROOT)
    if proc.returncode != 0:
        return proc.returncode, {}, f"detect.sh exited with {proc.returncode}"
    if not out.is_file():
        return 0, {}, "detect.sh wrote no output file"
    parsed: dict[str, dict] = {}
    wanted = {r["uid"] for r in rows}
    try:
        for line in out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            uid = item.get("uid")
            if uid not in wanted or not isinstance(item.get("scores"), dict):
                continue
            if uid in parsed:
                return 0, {}, f"duplicate output row for uid {uid}"
            parsed[uid] = item["scores"]
    except (json.JSONDecodeError, AttributeError) as exc:
        return 0, {}, f"unparsable output: {exc}"
    return 0, parsed, "ok"


def detector_scores(parsed: dict[str, dict], uids: list[str]) -> tuple[dict, dict]:
    """Split parsed output into per-detector score maps; invalid detectors -> reason."""
    names = sorted({n for s in parsed.values() for n in s if isinstance(n, str)})
    valid, invalid = {}, {}
    for name in names:
        values = {}
        for uid in uids:
            v = parsed.get(uid, {}).get(name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                invalid[name] = f"missing or non-finite score for {sum(1 for u in uids if not _ok(parsed.get(u, {}).get(name)))} texts"
                break
            values[uid] = float(v)
        else:
            valid[name] = values
    return valid, invalid


def _ok(v) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def spearman(a: list[float], b: list[float]) -> float:
    def ranks(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(order):
            j = i
            while j < len(order) and x[order[j]] == x[order[i]]:
                j += 1
            for k in range(i, j):
                r[order[k]] = (i + j - 1) / 2.0
            i = j
        return r
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = math.sqrt(sum((x - ma) ** 2 for x in ra))
    vb = math.sqrt(sum((y - mb) ** 2 for y in rb))
    if va == 0 or vb == 0:
        return 1.0 if va == vb else 0.0
    return cov / (va * vb)


def consistency_failures(valid: dict, sub_valid: dict, sub_invalid: dict, subset: list[str], cfg: dict) -> dict:
    failures = {}
    for name, full in valid.items():
        if name not in sub_valid:
            failures[name] = "consistency re-run: " + sub_invalid.get(name, "detector missing")
            continue
        a = [full[u] for u in subset]
        b = [sub_valid[name][u] for u in subset]
        vals = list(full.values())
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
        mad = sum(abs(x - y) for x, y in zip(a, b)) / len(a)
        rho = spearman(a, b)
        limit = cfg["max_mean_abs_dev_over_sd"] * sd
        if (mad > limit if sd > 0 else mad > 0) or rho < cfg["min_spearman"]:
            failures[name] = (f"score depends on the batch: mean |delta| {mad:.4g} "
                              f"(limit {limit:.4g}), spearman {rho:.3f}")
    return failures


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", default=str(ROOT / "scoring/scores_test.json"))
    ap.add_argument("--keep-raw", default=None, help="optional dir to keep the method's raw input/output")
    args = ap.parse_args()

    # Everything the comparison depends on is loaded before the method runs.
    protocol = json.loads((HERE / "protocol.json").read_text())
    baselines = json.loads((HERE / "baselines.json").read_text()) if (HERE / "baselines.json").is_file() else {}
    rows = read_jsonl(HERE / "test_set.jsonl")
    experiments = protocol["experiments"]
    required = protocol["required_detectors"]
    for exp, n in protocol["expected_rows"].items():
        got = sum(1 for r in rows if r["experiment"] == exp)
        if got != n:
            raise SystemExit(f"hidden test set corrupt: {exp} has {got} rows, expected {n}")

    order = list(range(len(rows)))
    random.Random(protocol["input_order_seed"]).shuffle(order)
    method_rows = [{"uid": rows[i]["uid"], "text": rows[i]["text"]} for i in order]
    uids = [r["uid"] for r in method_rows]
    cfg = protocol["consistency"]
    subset = random.Random(cfg["seed"]).sample(uids, cfg["subset_size"])
    subset_set = set(subset)
    subset_rows = [r for r in method_rows if r["uid"] in subset_set][::-1]

    status: dict[str, str] = {}
    workdir = Path(tempfile.mkdtemp(prefix="hidden_test_"))
    try:
        rc, parsed, note = run_method(method_rows, workdir, "full")
        valid, invalid = detector_scores(parsed, uids) if note == "ok" else ({}, {})
        if note != "ok":
            status["_run"] = note
        if valid:
            rc2, parsed2, note2 = run_method(subset_rows, workdir, "subset")
            sub_valid, sub_invalid = detector_scores(parsed2, subset) if note2 == "ok" else ({}, {})
            if note2 != "ok":
                status["_consistency_run"] = note2
            invalid.update(consistency_failures(valid, sub_valid, sub_invalid, subset, cfg))
            valid = {k: v for k, v in valid.items() if k not in invalid}
        if args.keep_raw:
            dest = Path(args.keep_raw)
            dest.mkdir(parents=True, exist_ok=True)
            for f in workdir.iterdir():
                shutil.copy(f, dest / f.name)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    # Decode answers only now, after the method has returned.
    combos = [(lbl, src) for lbl in ("human", "machine") for src in protocol["sources"]]
    for r in rows:
        for lbl, src in combos:
            if keyed(f"tag|{r['uid']}|{lbl}|{src}", 24) == r["tag"]:
                r["label"], r["source"] = lbl, src
                break
        else:
            raise SystemExit(f"hidden test set corrupt: undecodable tag for {r['uid']}")

    out = {"slice": "test", "experiments": {}, "status": {}}
    names = sorted(set(valid) | set(invalid) | set(required))
    for name in names:
        status[name] = "ok" if name in valid else invalid.get(name, "detector missing from output")
    for exp in experiments:
        exp_rows = [r for r in rows if r["experiment"] == exp]
        results, others, per_source = {}, {}, {}
        for name in names:
            if name in valid:
                metrics, per_source[name] = experiment_metrics(exp_rows, valid[name])
                (results if name in required else others)[name] = metrics
            elif name in required:
                results[name] = {m: WORST for m in METRICS}
        out["experiments"][exp] = {
            "results": results,              # ranked: required detector entries only
            "other_detectors": others,       # reported, not ranked
            "baselines": baselines.get(exp, {}),
            "diagnostics": {
                "per_source_auc": per_source,
                "n_human": sum(1 for r in exp_rows if r["label"] == "human"),
                "n_machine": sum(1 for r in exp_rows if r["label"] == "machine"),
            },
        }
    out["status"] = status
    path = Path(args.scores)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({e: v["results"] for e, v in out["experiments"].items()}, indent=2))
    print(json.dumps(status, indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
