"""Second round of candidate improvements (fixed proxy, training-free, per-text).

Run as a drop-in ``scripts/detect.sh`` (see run_candidates.sh). Every detector
keeps the fixed proxy model and is a function of the text alone. Selection rule
(fixed before looking at the hidden test): the candidate with the highest
train-split rank is the "better variant"; its hidden-test result is reported
with a paired bootstrap against ``sdpp_ref`` (bit-identical to the reference).

Candidates
* sdpp_logE        z-score of log energy (the contrast energies are right-skewed)
* sdpp_skip{3,8}   drop the first k positions (no left context: noisy surprisal)
* sdpp_clip{8,12}  floor log-probabilities at -k before the transform (robust energy)
* sdpp_logrank     log-rank signal instead of log-probability
* sdpp_low/high    spectral energy restricted to the lower/upper half of the band
* sdpp_T{1.2,1.5}  temperature-calibrated proxy (signal and contrast from softmax(z/T))
* sdpp_doc         score with a document-start token prepended (first token scored too)
* sdpp_logE_skip3  combination of the two cheapest changes
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
from specdetect import dft_total_energy, load_causal_lm, text_seed  # noqa: E402

PROXY = str(ROOT / "data/downloads/Qwen2.5-1.5B-Instruct")
S = 100


def band_energy(signals, lo_frac, hi_frac):
    s = signals.double()
    n = s.shape[-1]
    c = s - s.mean(dim=-1, keepdim=True)
    p = (torch.fft.fft(c, dim=-1).abs() / n) ** 2
    lo, hi = max(1, int(n * lo_frac)), max(2, int(n * hi_frac))
    return p[..., lo:hi].sum(dim=-1)


def z(obs, contrast):
    obs, contrast = obs.double(), contrast.double()
    sd = float(contrast.std(unbiased=False))
    return (float(obs) - float(contrast.mean())) / sd if sd > 0 else 0.0


def draw(logp, text, device):
    g = torch.Generator(device=device)
    g.manual_seed(text_seed(text, 0))
    return torch.multinomial(logp.exp(), S, replacement=True, generator=g)  # [N, S]


@torch.inference_mode()
def forward(text, tok, model, device, prefix_ids=None):
    ids = tok(text, return_tensors="pt", truncation=True, max_length=512)["input_ids"].to(device)
    if prefix_ids is not None:
        ids = torch.cat([torch.tensor([prefix_ids], device=device), ids], dim=1)
    logits = model(input_ids=ids).logits[0, :-1].float()
    return logits, ids[0, 1:]


def sdpp_from(logp, tgt, text, device, energy=dft_total_energy, sl=slice(None), floor=None, log=False):
    samp = draw(logp, text, device)
    obs = logp.gather(-1, tgt[:, None]).squeeze(-1)
    con = logp.gather(-1, samp)
    obs, con = obs[sl], con[sl]
    if floor is not None:
        obs, con = obs.clamp_min(-floor), con.clamp_min(-floor)
    eo, ec = energy(obs), energy(con.T)
    if log:
        eo, ec = eo.clamp_min(1e-12).log(), ec.clamp_min(1e-12).log()
    return z(eo, ec)


def scores_for(text, tok, model, device, doc_prefix):
    logits, tgt = forward(text, tok, model, device)
    lp = torch.log_softmax(logits, dim=-1)
    out = {
        "sdpp_ref": sdpp_from(lp, tgt, text, device),
        "sdpp_logE": sdpp_from(lp, tgt, text, device, log=True),
        "sdpp_skip3": sdpp_from(lp, tgt, text, device, sl=slice(3, None)),
        "sdpp_skip8": sdpp_from(lp, tgt, text, device, sl=slice(8, None)),
        "sdpp_logE_skip3": sdpp_from(lp, tgt, text, device, sl=slice(3, None), log=True),
        "sdpp_clip8": sdpp_from(lp, tgt, text, device, floor=8.0),
        "sdpp_clip12": sdpp_from(lp, tgt, text, device, floor=12.0),
        "sdpp_low": sdpp_from(lp, tgt, text, device, energy=lambda s: band_energy(s, 0.0, 0.25)),
        "sdpp_high": sdpp_from(lp, tgt, text, device, energy=lambda s: band_energy(s, 0.25, 0.5)),
    }
    for t in (1.2, 1.5):
        out[f"sdpp_T{t}"] = sdpp_from(torch.log_softmax(logits / t, dim=-1), tgt, text, device)
    # log-rank signal: log(1 + rank) of the observed / sampled token under the proxy
    order = lp.argsort(dim=-1, descending=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(-1, order, torch.arange(lp.shape[-1], device=device).expand_as(order))
    logrank = torch.log1p(ranks.float())
    samp = draw(lp, text, device)
    out["sdpp_logrank"] = z(dft_total_energy(logrank.gather(-1, tgt[:, None]).squeeze(-1)),
                            dft_total_energy(logrank.gather(-1, samp).T))
    del order, ranks, logrank
    # document-start token prepended
    if doc_prefix is not None:
        logits_d, tgt_d = forward(text, tok, model, device, prefix_ids=doc_prefix)
        out["sdpp_doc"] = sdpp_from(torch.log_softmax(logits_d, dim=-1), tgt_d, text, device)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    a = ap.parse_args()
    rows = [json.loads(l) for l in Path(a.input).read_text().splitlines() if l.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok, model = load_causal_lm(PROXY, device)
    eos = tok.eos_token_id if tok.bos_token_id is None else tok.bos_token_id
    doc_prefix = [eos] if eos is not None else None
    with open(a.output, "w") as fh:
        for r in rows:
            fh.write(json.dumps({"uid": r["uid"], "scores": scores_for(r["text"], tok, model, device, doc_prefix)}) + "\n")


if __name__ == "__main__":
    main()
