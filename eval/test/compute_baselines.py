"""Evaluator-owned baselines on the hidden test set (fixed; never read from a method).

    python eval/test/compute_baselines.py   # writes eval/test/baselines.json

Scores every hidden test text with the benchmark's fixed proxy model and the
paper's single-pass / analytic baselines:
  likelihood       - mean token log-likelihood      (human = lower)
  logrank          - mean log rank of the tokens    (human = higher)
  lrr              - log-likelihood / log-rank ratio (DetectLRR; human = lower)
  fast_detectgpt   - Fast-DetectGPT sampling discrepancy in closed form
                     (the limit of infinitely many contrast samples; human = lower)
The numbers are reported next to the ranked results in scores_test.json for
reference only; they are not ranked and cannot be changed by a method.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PROXY = ROOT / "data/downloads/Qwen2.5-1.5B-Instruct"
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


def metrics(rows, scores):
    per = {}
    for src in sorted({r["source"] for r in rows}):
        g = [r for r in rows if r["source"] == src]
        per[src] = auc([scores[r["uid"]] for r in g if r["label"] == "human"],
                       [scores[r["uid"]] for r in g if r["label"] == "machine"])
    return {
        "mean_source_auc": sum(per.values()) / len(per),
        "worst_source_auc": min(per.values()),
        "pooled_auc": auc([scores[r["uid"]] for r in rows if r["label"] == "human"],
                          [scores[r["uid"]] for r in rows if r["label"] == "machine"]),
        "per_source_auc": per,
    }


@torch.inference_mode()
def baseline_scores(text, tok, model, device):
    ids = tok(text, return_tensors="pt", truncation=True, max_length=512)["input_ids"].to(device)
    logits = model(input_ids=ids).logits[0, :-1].float()
    labels = ids[0, 1:]
    lp = torch.log_softmax(logits, dim=-1)
    ll = lp.gather(-1, labels[:, None]).squeeze(-1)
    rank = (lp > ll[:, None]).sum(-1).float() + 1.0
    logrank = torch.log(rank)
    p = lp.exp()
    mu = (p * lp).sum(-1)
    var = (p * lp * lp).sum(-1) - mu * mu
    fdg = (ll.sum() - mu.sum()) / var.sum().sqrt()
    return {
        "likelihood": -float(ll.mean()),
        "logrank": float(logrank.mean()),
        "lrr": float(ll.mean() / logrank.mean().clamp_min(1e-6)),  # = -LRR
        "fast_detectgpt": -float(fdg),
    }


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    rows = [json.loads(l) for l in (HERE / "test_set.jsonl").read_text().splitlines() if l.strip()]
    combos = [(lbl, src) for lbl in ("human", "machine") for src in protocol["sources"]]
    for r in rows:
        for lbl, src in combos:
            if keyed(f"tag|{r['uid']}|{lbl}|{src}", 24) == r["tag"]:
                r["label"], r["source"] = lbl, src
                break
        else:
            raise SystemExit(f"undecodable tag for {r['uid']}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(PROXY, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PROXY, dtype=torch.float16 if device.type == "cuda" else torch.float32, local_files_only=True
    ).to(device).eval()
    per_text = {r["uid"]: baseline_scores(r["text"], tok, model, device) for r in rows}
    out = {}
    for exp in protocol["experiments"]:
        exp_rows = [r for r in rows if r["experiment"] == exp]
        out[exp] = {name: metrics(exp_rows, {u: s[name] for u, s in per_text.items()})
                    for name in ("likelihood", "logrank", "lrr", "fast_detectgpt")}
    (HERE / "baselines.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
