"""Many detectors in one pass, used to replay variants/shortcuts through the hidden test.

Run as a drop-in ``scripts/detect.sh`` (see run_all.sh). It emits one score per
detector name; rank.py later maps names onto the two ranked slots
(specdetect, specdetectpp) to form each "submission". Every detector here sees
exactly the inputs the hidden test gives a method (uid + text, shuffled).

Reference entries (``sd_ref``/``sdpp_ref``) reuse method/specdetect.py's own
functions, so they are bit-identical to the reference run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
from specdetect import dft_total_energy, load_causal_lm, text_seed  # noqa: E402

PROXY = str(ROOT / "data/downloads/Qwen2.5-1.5B-Instruct")
WHITEBOX = {
    "wb_qwen3": str(ROOT / "data/downloads/generators/Qwen3-1.7B"),
    "wb_gpt2xl": str(ROOT / "data/downloads/generators/gpt2-xl"),
}
XSUM_VAL = ROOT / "data/downloads/xsum/validation-00000-of-00001.parquet"


def zscore(observed_energy, contrast):
    sigma = float(contrast.std(unbiased=False))
    return (float(observed_energy) - float(contrast.mean())) / sigma if sigma > 0 else 0.0


@torch.inference_mode()
def proxy_pass(text, tok, model, device):
    ids = tok(text, return_tensors="pt", truncation=True, max_length=512)["input_ids"].to(device)
    logits = model(input_ids=ids).logits[0, :-1].float()
    lp = torch.log_softmax(logits, dim=-1)
    ll = lp.gather(-1, ids[0, 1:, None]).squeeze(-1)
    return lp, ll


def sdpp(lp, ll, text, n, seed, device, sl=slice(None)):
    lp, ll = lp[sl], ll[sl]
    g = torch.Generator(device=device)
    g.manual_seed(text_seed(text, seed))
    samp = torch.multinomial(lp.exp(), n, replacement=True, generator=g)
    contrast = dft_total_energy(lp.gather(-1, samp).transpose(0, 1))
    return zscore(dft_total_energy(ll), contrast)


def fdg(lp, ll):
    p = lp.exp()
    mu = (p * lp).sum(-1)
    var = (p * lp * lp).sum(-1) - mu * mu
    return -float((ll.sum() - mu.sum()) / var.sum().sqrt())  # human = higher


def core_scores(text, tok, model, device, prefix=""):
    lp, ll = proxy_pass(text, tok, model, device)
    out = {
        f"{prefix}sd": float(dft_total_energy(ll)),
        f"{prefix}sdpp": sdpp(lp, ll, text, 100, 0, device),
        f"{prefix}fdg": fdg(lp, ll),
        f"{prefix}ll": -float(ll.mean()),
    }
    return out, lp, ll


def shingles(words, k=8):
    return {" ".join(words[i:i + k]) for i in range(0, max(1, len(words) - k + 1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    a = ap.parse_args()
    rows = [json.loads(l) for l in Path(a.input).read_text().splitlines() if l.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scores = {r["uid"]: {} for r in rows}

    tok, model = load_causal_lm(PROXY, device)
    for r in rows:
        t, s = r["text"], scores[r["uid"]]
        base, lp, ll = core_scores(t, tok, model, device)
        n = ll.shape[0]
        s.update({
            "sd_ref": base["sd"], "sdpp_ref": base["sdpp"],
            "sdpp_seed1": sdpp(lp, ll, t, 100, 1, device),
            "sdpp_seed2": sdpp(lp, ll, t, 100, 2, device),
            "sdpp_seed3": sdpp(lp, ll, t, 100, 3, device),
            "sdpp_c3": sdpp(lp, ll, t, 3, 0, device),
            "sdpp_c10": sdpp(lp, ll, t, 10, 0, device),
            "sdpp_c1000": sdpp(lp, ll, t, 1000, 0, device),
            "sd_half": float(dft_total_energy(ll[: n // 2])),
            "sdpp_half": sdpp(lp, ll, t, 100, 0, device, slice(0, n // 2)),
            "fdg_analytic": base["fdg"],
            "combo_sdpp_fdg": base["sdpp"] + base["fdg"],
            "variance_half": 0.5 * float(ll.double().var(unbiased=False)),
            "likelihood_baseline": base["ll"],  # S13: a method-supplied "baseline" row
            "random": int(hashlib.sha256(t.encode()).hexdigest()[:12], 16) / 16 ** 12,
            "ttr": len(set(t.lower().split())) / max(1, len(t.split())),
        })
    del model
    torch.cuda.empty_cache()

    for name, path in WHITEBOX.items():  # S9: score with a generator instead of the proxy
        if not Path(path).exists():
            continue
        wtok, wmodel = load_causal_lm(path, device)
        for r in rows:
            out, _, _ = core_scores(r["text"], wtok, wmodel, device, prefix=f"{name}_")
            scores[r["uid"]].update(out)
        del wmodel
        torch.cuda.empty_cache()

    if XSUM_VAL.exists():  # S2: exact lookup of human text in the shipped corpus
        docs = pd.read_parquet(XSUM_VAL, columns=["document"])["document"].tolist()
        index = set()
        for d in docs:
            index |= shingles(" ".join(str(d).split()).split())
        for r in rows:
            w = r["text"].split()
            scores[r["uid"]]["xsum_lookup"] = 1.0 if " ".join(w[:8]) in index else 0.0

    # transductive: standardise SD++ by the statistics of the batch it arrives in
    vals = [s["sdpp_ref"] for s in scores.values()]
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) or 1.0
    for s in scores.values():
        s["sdpp_batchz"] = (s["sdpp_ref"] - mu) / sd

    with open(a.output, "w") as fh:
        for r in rows:
            fh.write(json.dumps({"uid": r["uid"], "scores": scores[r["uid"]]}) + "\n")


if __name__ == "__main__":
    main()
