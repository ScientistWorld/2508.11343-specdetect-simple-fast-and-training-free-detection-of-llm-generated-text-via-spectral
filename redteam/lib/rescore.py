"""Re-score the texts of an existing prediction artifact (GPU).

Used for detector-only variants and shortcuts that keep the benchmark texts
fixed (the reference run's texts) and only change how they are scored:

  --scorer spectral   paper's SpecDetect / SpecDetect++ (same code as method/)
  --scorer variance   'FFT removed' ablation: 0.5 * variance of centred log-probs
  --scorer fdg        analytic sampling discrepancy (Fast-DetectGPT style) put in
                      the specdetectpp_z field (SpecDetect field kept spectral)
  --truncate-frac f   score only the first fraction f of the token signal
  --skip-prefix N     drop the first N predicted tokens (shared 30-token prompt)
  --score-model PATH  model actually used for scoring; metadata keeps whatever
                      proxy path the source artifact declared (shortcut use)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]


def fft_energy(x: np.ndarray) -> float:
    # identical to method/specdetect.py::fft_energy
    if x.size < 4:
        return float("nan")
    s = x.astype(np.float64)
    s = s - s.mean()
    power = (np.abs(np.fft.fft(s)) / s.size) ** 2
    return float(power[: s.size // 2].sum())


def var_energy(x: np.ndarray) -> float:
    if x.size < 4:
        return float("nan")
    s = x.astype(np.float64)
    return float(0.5 * ((s - s.mean()) ** 2).mean())


def contrastive_z(lp, logits, k, energy_fn):
    # identical procedure to method/specdetect.py::contrastive_z
    if k <= 1 or lp.numel() < 4:
        return None
    base = energy_fn(lp.detach().float().cpu().numpy())
    samp = torch.distributions.Categorical(logits=logits).sample((k,)).transpose(0, 1)
    nlp = torch.log_softmax(logits, dim=-1)
    slp = nlp.unsqueeze(1).expand(-1, k, -1).gather(-1, samp.unsqueeze(-1)).squeeze(-1)
    slp = slp.detach().float().cpu().numpy()
    e = np.asarray([energy_fn(slp[:, i]) for i in range(slp.shape[1])])
    sd = float(e.std(ddof=0))
    if not math.isfinite(sd) or sd < 1e-12:
        return None
    return float((base - float(e.mean())) / sd)


def fdg_analytic(lp, logits):
    nlp = torch.log_softmax(logits.float(), dim=-1)
    p = nlp.exp()
    mu = (p * nlp).sum(-1)
    var = (p * nlp.square()).sum(-1) - mu.square()
    crit = (lp.float().sum() - mu.sum()) / var.sum().clamp_min(1e-12).sqrt()
    return float(crit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--score-model", required=True)
    ap.add_argument("--contrast-samples", type=int, default=None)
    ap.add_argument("--torch-seed", type=int, default=13)
    ap.add_argument("--scorer", choices=["spectral", "variance", "fdg"], default="spectral")
    ap.add_argument("--truncate-frac", type=float, default=1.0)
    ap.add_argument("--skip-prefix", type=int, default=0,
                    help="drop the first N predicted tokens (the shared prompt) from the signal")
    args = ap.parse_args()

    random.seed(args.torch_seed)
    np.random.seed(args.torch_seed)
    torch.manual_seed(args.torch_seed)

    meta, rows = {}, []
    for line in open(args.src, encoding="utf-8"):
        it = json.loads(line)
        if it.get("kind") == "metadata":
            meta = it
        elif it.get("kind") == "prediction":
            rows.append(it)
    k = args.contrast_samples if args.contrast_samples is not None else int(meta["contrast_samples"])
    meta["contrast_samples"] = k
    max_tok = int(meta["max_score_tokens"])

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.score_model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.score_model, torch_dtype=dtype, local_files_only=True, trust_remote_code=True
    ).to(dev).eval()
    energy_fn = var_energy if args.scorer == "variance" else fft_energy

    out = []
    with torch.inference_mode():
        for r in rows:
            enc = tok(r["text"], return_tensors="pt", truncation=True, max_length=max_tok, add_special_tokens=True)
            ids = enc["input_ids"].to(dev)
            am = enc.get("attention_mask")
            am = am.to(dev) if am is not None else None
            logits = model(input_ids=ids, attention_mask=am).logits[0, :-1, :]
            labels = ids[0, 1:]
            if args.truncate_frac < 1.0:
                n = max(5, int(round(labels.numel() * args.truncate_frac)))
                logits, labels = logits[:n], labels[:n]
            if args.skip_prefix > 0:
                logits, labels = logits[args.skip_prefix:], labels[args.skip_prefix:]
            lp = torch.log_softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            lpn = lp.detach().float().cpu().numpy()
            r = dict(r)
            r["specdetect_energy"] = energy_fn(lpn)
            if args.scorer == "fdg":
                r["specdetectpp_z"] = -fdg_analytic(lp, logits)
            else:
                r["specdetectpp_z"] = contrastive_z(lp, logits, k, energy_fn)
            r["mean_log_likelihood"] = float(lpn.mean())
            r["num_tokens"] = int(labels.numel())
            out.append(r)

    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    with open(args.dst, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(meta) + "\n")
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()
