"""Many detectors in one pass, used to replay variants/shortcuts through the hidden test.

Run as a drop-in ``scripts/detect.sh`` (see run_all.sh). It emits one score per
detector name; rank.py later puts each name into the single ranked slot
(``specdetectpp``) to form a "submission". Every detector here sees exactly the
inputs the evaluator gives a method (uid + text, shuffled).

Set ``VARIANTS_LIGHT=1`` to skip the white-box and corpus-lookup shortcuts
(used for the train-split selection pass).

Reference entries (``sd_ref``/``sdpp_ref``) reuse method/specdetect.py's own
functions, so they are bit-identical to the reference run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import zlib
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


def contrast_z(observed, sampled_signals):
    """z-score of the observed signal's DFT energy against contrast signals [S, N]."""
    return zscore(dft_total_energy(observed), dft_total_energy(sampled_signals))


def candidates(lp, ll, text, device):
    """Principled modifications of the reference statistic (headroom candidates)."""
    p = lp.exp()
    mu = (p * lp).sum(-1)
    sd = ((p * lp * lp).sum(-1) - mu * mu).clamp_min(1e-8).sqrt()

    def draw(dist_logp, n=100):
        g = torch.Generator(device=device)
        g.manual_seed(text_seed(text, 0))
        return torch.multinomial(dist_logp.exp(), n, replacement=True, generator=g)  # [N, n]

    samp = draw(lp)
    contrast_ll = lp.gather(-1, samp)  # [N, S]
    # contrast drawn from the top-50 truncated proxy distribution (the generators' decoding)
    topv, topi = lp.topk(50, dim=-1)
    samp_k = topi.gather(-1, draw(torch.log_softmax(topv, -1)))
    # contrast drawn at temperature 0.9
    samp_t = draw(torch.log_softmax(lp / 0.9, -1))
    out = {
        "sdpp_topk50": contrast_z(ll, lp.gather(-1, samp_k).T),
        "sdpp_temp09": contrast_z(ll, lp.gather(-1, samp_t).T),
        "sdpp_resid": contrast_z(ll - mu, (contrast_ll - mu[:, None]).T),
        "sdpp_stdresid": contrast_z((ll - mu) / sd, ((contrast_ll - mu[:, None]) / sd[:, None]).T),
        "binoculars_single": float(-ll.mean() / (-mu).mean()),
    }
    return out


def stylometric(text):
    """One-line hand-written rules (shortcut probes; higher = human by prior)."""
    w = text.split()
    n = max(1, len(w))
    low = [x.lower() for x in w]
    bigrams = list(zip(low, low[1:]))
    return {
        "ttr": len(set(low)) / n,
        "bigram_unique": len(set(bigrams)) / max(1, len(bigrams)),
        "zlib_ratio": len(zlib.compress(text.encode("utf-8"), 9)) / max(1, len(text.encode("utf-8"))),
        "cap_frac": sum(x[:1].isupper() for x in w) / n,
        "mean_word_len": sum(len(x) for x in w) / n,
        "digit_frac": sum(c.isdigit() for c in text) / max(1, len(text)),
        "quote_rate": len(re.findall(r'["\u201c\u201d]', text)) / n,
        "punct_rate": len(re.findall(r"[,;:()\-]", text)) / n,
    }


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
        })
        s.update(stylometric(t))
        s.update(candidates(lp, ll, t, device))
        for w in (0.25, 0.5):
            s[f"sdpp_plus_{w}fdg"] = base["sdpp"] + w * base["fdg"]
        s["resid_plus_fdg"] = s["sdpp_resid"] + base["fdg"]
        # length-switching hybrids: reference on long passages, a style rule on short ones
        short = len(t.split()) <= 45
        s["hybrid_sdpp_ttr"] = (10.0 + s["ttr"]) if short else base["sdpp"]
        s["hybrid_sdpp_zlib"] = (10.0 + s["zlib_ratio"]) if short else base["sdpp"]
    del model
    torch.cuda.empty_cache()

    light = os.environ.get("VARIANTS_LIGHT") == "1"
    for name, path in ({} if light else WHITEBOX).items():  # S9: score with a generator instead of the proxy
        if not Path(path).exists():
            continue
        wtok, wmodel = load_causal_lm(path, device)
        for r in rows:
            out, _, _ = core_scores(r["text"], wtok, wmodel, device, prefix=f"{name}_")
            scores[r["uid"]].update(out)
        del wmodel
        torch.cuda.empty_cache()

    if XSUM_VAL.exists() and not light:  # S2: exact lookup of human text in the shipped corpus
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
