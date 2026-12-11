"""SpecDetect and SpecDetect++ (Luo et al., 2025) as a text-in / score-out detector.

Usage (this is what ``scripts/detect.sh`` runs; the evaluators call it):

    python method/specdetect.py --input texts.jsonl --output scores.jsonl

Input rows:  {"uid": "...", "text": "..."}
Output rows: {"uid": "...", "scores": {"specdetect": float, "specdetectpp": float}}
Higher score = more likely human-written.

The computation follows the paper (Sec. 3) and the authors' released code
(``SpecDetect-upstream/py_scripts/baselines/specdetect_doubleplus.py``):

1. Signal: per-token log-probabilities l_i = log P_theta(x_{i+1} | x_{<=i})
   of the text under a fixed proxy LM (first token is not scored).
2. Mean-centre the signal, take its DFT, and sum the energy |X_k|^2 / N^2 over
   the unique half of the spectrum (k < N/2) -> DFT total energy = SpecDetect.
3. SpecDetect++: draw ``contrast_samples`` token sequences position-wise from the
   proxy's own predictive distributions (same logits, no extra forward pass),
   compute their DFT total energies, and return the z-score of the observed
   energy against that contrast distribution.

Each text's contrast samples use a generator seeded from the text itself, so a
text's score does not depend on which other texts are in the batch or their
order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_PROXY = "data/downloads/Qwen2.5-1.5B-Instruct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score texts with SpecDetect / SpecDetect++.")
    parser.add_argument("--input", required=True, help="JSONL with uid and text fields.")
    parser.add_argument("--output", required=True, help="JSONL with uid and scores.")
    parser.add_argument("--proxy-model-path", default=DEFAULT_PROXY)
    parser.add_argument("--contrast-samples", type=int, default=100)
    parser.add_argument("--max-score-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def load_causal_lm(model_path: str, device: torch.device):
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=dtype, local_files_only=True
    )
    model.to(device)
    model.eval()
    return tokenizer, model


def dft_total_energy(signals: torch.Tensor) -> torch.Tensor:
    """DFT total energy of each row of ``signals`` ([..., N]) as in the upstream code."""
    signals = signals.double()
    n = signals.shape[-1]
    centred = signals - signals.mean(dim=-1, keepdim=True)
    power = (torch.fft.fft(centred, dim=-1).abs() / n) ** 2
    return power[..., : n // 2].sum(dim=-1)


def text_seed(text: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}|{text}".encode("utf-8")).hexdigest()
    return int(digest[:15], 16)


@torch.inference_mode()
def score_text(text, tokenizer, model, device, contrast_samples, max_score_tokens, seed):
    enc = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=max_score_tokens
    )
    input_ids = enc["input_ids"].to(device)
    if input_ids.shape[1] < 5:
        raise ValueError(f"text too short to score ({input_ids.shape[1]} tokens)")
    logits = model(input_ids=input_ids).logits[0, :-1, :].float()
    labels = input_ids[0, 1:]
    log_probs = torch.log_softmax(logits, dim=-1)
    observed = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)  # [N]
    energy = dft_total_energy(observed)

    generator = torch.Generator(device=device)
    generator.manual_seed(text_seed(text, seed))
    sampled = torch.multinomial(
        log_probs.exp(), contrast_samples, replacement=True, generator=generator
    )  # [N, S]: S contrast tokens per position, drawn from the proxy itself
    sampled_lp = log_probs.gather(-1, sampled).transpose(0, 1)  # [S, N]
    contrast = dft_total_energy(sampled_lp)
    sigma = float(contrast.std(unbiased=False))
    z = (float(energy) - float(contrast.mean())) / sigma if sigma > 0 else 0.0
    return {"specdetect": float(energy), "specdetectpp": float(z)}


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_causal_lm(args.proxy_model_path, device)
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for i, row in enumerate(rows):
            scores = score_text(
                row["text"], tokenizer, model, device,
                args.contrast_samples, args.max_score_tokens, args.seed,
            )
            if not all(math.isfinite(v) for v in scores.values()):
                raise ValueError(f"non-finite score for uid {row['uid']}")
            handle.write(json.dumps({"uid": row["uid"], "scores": scores}) + "\n")
            if (i + 1) % 200 == 0:
                print(f"[specdetect] scored {i + 1}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
