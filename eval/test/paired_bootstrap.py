"""Paired bootstrap of metric differences between detectors on the hidden test.

    python eval/test/paired_bootstrap.py --raw OUTPUT.jsonl --ref NAME --cands A B ... [--reps 1000]

``OUTPUT.jsonl`` is a method output kept with ``evaluate.py --keep-raw`` (uid ->
scores). Every detector is compared on the very same texts; texts are resampled
with replacement within each (generator, label) cell. Reports, per experiment
and metric, the observed difference (candidate - reference) and its 95%
interval. Analysis tool only; the hidden test does not call it.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAG_KEY = b"specdetect-gym-hidden-test-v2::7c1e9a4f0b6d"


def keyed(message: str, n: int) -> str:
    return hmac.new(TAG_KEY, message.encode("utf-8"), hashlib.sha256).hexdigest()[:n]


def auc(pos, neg):
    scored = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    rank_sum, i = 0.0, 0
    while i < len(scored):
        j = i
        while j < len(scored) and scored[j][0] == scored[i][0]:
            j += 1
        rank_sum += (i + 1 + j) / 2.0 * sum(lbl for _, lbl in scored[i:j])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def metrics(cells, score):
    per = []
    hum_all, mac_all = [], []
    for src, (hum, mac) in cells.items():
        h = [score[u] for u in hum]
        m = [score[u] for u in mac]
        per.append(auc(h, m))
        hum_all += h
        mac_all += m
    return {"mean_source_auc": sum(per) / len(per), "worst_source_auc": min(per),
            "pooled_auc": auc(hum_all, mac_all)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cands", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    protocol = json.loads((HERE / "protocol.json").read_text())
    rows = [json.loads(l) for l in (HERE / "test_set.jsonl").read_text().splitlines() if l.strip()]
    combos = [(lbl, src) for lbl in ("human", "machine") for src in protocol["sources"]]
    for r in rows:
        for lbl, src in combos:
            if keyed(f"tag|{r['uid']}|{lbl}|{src}", 24) == r["tag"]:
                r["label"], r["source"] = lbl, src
    raw = {}
    for l in Path(a.raw).read_text().splitlines():
        if l.strip():
            item = json.loads(l)
            raw[item["uid"]] = item["scores"]
    rng = random.Random(0)
    report = {}
    for exp in protocol["experiments"]:
        cells = {}
        for r in rows:
            if r["experiment"] == exp:
                c = cells.setdefault(r["source"], ([], []))
                (c[0] if r["label"] == "human" else c[1]).append(r["uid"])
        names = [a.ref] + a.cands
        score = {n: {u: float(raw[u][n]) for u in raw if n in raw[u]} for n in names}
        observed = {n: metrics(cells, score[n]) for n in names}
        boots = {n: {k: [] for k in observed[a.ref]} for n in a.cands}
        for _ in range(a.reps):
            res = {s: ([rng.choice(h) for _ in h], [rng.choice(m) for _ in m]) for s, (h, m) in cells.items()}
            ref_m = metrics(res, score[a.ref])
            for n in a.cands:
                cm = metrics(res, score[n])
                for k in cm:
                    boots[n][k].append(cm[k] - ref_m[k])
        report[exp] = {"reference": a.ref, "observed": observed, "diff": {}}
        for n in a.cands:
            report[exp]["diff"][n] = {}
            for k, xs in boots[n].items():
                xs.sort()
                report[exp]["diff"][n][k] = {
                    "delta": observed[n][k] - observed[a.ref][k],
                    "ci95": [xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]],
                    "boot_sd": (sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / len(xs)) ** 0.5,
                }
    text = json.dumps(report, indent=2)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
