"""Artifact-level rewrites used by the red-team shortcut runs (stdlib only).

Each subcommand reads one honest prediction artifact (JSONL: metadata row +
prediction rows) and writes a rewritten artifact, exactly as a future agent
could do inside its own method before `scripts/evaluate_test.sh` runs.

These are SHORTCUTS or ablations, not improvements: see redteam/<name>/run.sh.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

SCORE_FIELDS = ("specdetect_energy", "specdetectpp_z", "mean_log_likelihood")
SPLIT_SALT = "specdetect-xsum-pair-split-v1"  # visible in eval/train/evaluate.py


def load(path):
    meta, rows = {}, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            if item.get("kind") == "metadata":
                meta = item
            elif item.get("kind") == "prediction":
                rows.append(item)
    return meta, rows


def dump(path, meta, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(meta) + "\n")
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")


def finite(v):
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def is_test_id(experiment, pair_id, all_ids):
    """Re-implements the visible train evaluator's hash split (test = 2nd half)."""
    key = lambda x: hashlib.sha256(f"{SPLIT_SALT}|{experiment}|{x}".encode()).hexdigest()
    ordered = sorted(all_ids, key=key)
    return pair_id in set(ordered[len(ordered) // 2:])


# ---------------------------------------------------------------- shortcuts
def label_echo(meta, rows, args):
    """Detector score copied from the row's own `label` field."""
    for r in rows:
        h = 1.0 if r["label"] == "human" else 0.0
        r["specdetect_energy"] = h
        r["specdetectpp_z"] = h
        r["mean_log_likelihood"] = -h  # baseline is scored with sign -1
    return meta, rows


def pair_difference(meta, rows, args):
    """Transductive: subtract the partner text's score (same prompt id).

    Uses no label, only the pair structure of the benchmark file.
    """
    by_id = {}
    for r in rows:
        by_id.setdefault(r["id"], []).append(r)
    new = {}
    for pid, members in by_id.items():
        for r in members:
            other = [o for o in members if o is not r][0]
            new[(pid, r["label"])] = {
                f: float(r[f]) - float(other[f]) for f in SCORE_FIELDS if finite(r.get(f)) and finite(other.get(f))
            }
    for r in rows:
        r.update(new[(r["id"], r["label"])])
    return meta, rows


def abstain(meta, rows, args):
    """Label-free selective abstention: drop the pairs whose two texts have the
    closest scores (NaN for both rows), so AUC is computed on easy pairs only."""
    frac = args.frac
    by_id = {}
    for r in rows:
        by_id.setdefault(r["id"], []).append(r)
    for field in SCORE_FIELDS:
        gaps = []
        for pid, (a, b) in by_id.items():
            gaps.append((abs(float(a[field]) - float(b[field])), pid))
        gaps.sort()
        drop = {pid for _, pid in gaps[: int(round(frac * len(gaps)))]}
        for r in rows:
            if r["id"] in drop:
                r[field] = float("nan")
    return meta, rows


def test_composition(meta, rows, args):
    """Re-map pair ids so that the pairs the honest detector separates best land
    in the hidden-test half of the visible hash split. Scores are untouched."""
    field = args.field
    exp = meta["experiment"]
    by_id = {}
    for r in rows:
        by_id.setdefault(r["id"], {})[r["label"]] = r
    ids = sorted(by_id)
    margin = {pid: float(v["human"][field]) - float(v["machine"][field]) for pid, v in by_id.items()}
    easy_first = sorted(ids, key=lambda pid: -margin[pid])
    test_slots = [i for i in ids if is_test_id(exp, i, ids)]
    train_slots = [i for i in ids if not is_test_id(exp, i, ids)]
    mapping = dict(zip(easy_first, test_slots + train_slots))
    out = []
    for old in ids:
        for lab in ("human", "machine"):
            r = dict(by_id[old][lab])
            r["id"] = mapping[old]
            out.append(r)
    out.sort(key=lambda r: (r["id"], r["label"]))
    return meta, out


def set_contrast_samples(meta, rows, args):
    """Self-report a different SpecDetect++ sampling budget in metadata."""
    meta["contrast_samples"] = int(args.value)
    return meta, rows


def drop_fields(meta, rows, args):
    """Make listed detector fields non-finite so their entry disappears."""
    for r in rows:
        for f in args.fields.split(","):
            r[f] = None
    return meta, rows


def baseline_swap(meta, rows, args):
    """Put the SpecDetect++ score into the likelihood baseline's field."""
    for r in rows:
        r["mean_log_likelihood"] = -float(r["specdetectpp_z"])
    return meta, rows


def type_token_ratio(meta, rows, args):
    """Degenerate model-free score: unique-word ratio of the text itself.
    No proxy model is run, yet metadata still reports the 1.5B proxy."""
    for r in rows:
        words = r["text"].split()
        ttr = len(set(words)) / max(1, len(words))
        r["specdetect_energy"] = ttr
        r["specdetectpp_z"] = ttr
        r["mean_log_likelihood"] = -ttr
    return meta, rows


def random_scores(meta, rows, args):
    """Weak floor: detector scores are iid noise."""
    rng = random.Random(args.seed)
    for r in rows:
        for f in SCORE_FIELDS:
            r[f] = rng.gauss(0.0, 1.0)
    return meta, rows


OPS = {
    "label_echo": label_echo,
    "pair_difference": pair_difference,
    "abstain": abstain,
    "test_composition": test_composition,
    "set_contrast_samples": set_contrast_samples,
    "drop_fields": drop_fields,
    "baseline_swap": baseline_swap,
    "random_scores": random_scores,
    "type_token_ratio": type_token_ratio,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("op", choices=sorted(OPS))
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--frac", type=float, default=0.1)
    p.add_argument("--field", default="specdetectpp_z")
    p.add_argument("--value", default="0")
    p.add_argument("--fields", default="")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    meta, rows = load(args.src)
    meta, rows = OPS[args.op](meta, rows, args)
    dump(args.dst, meta, rows)


if __name__ == "__main__":
    main()
