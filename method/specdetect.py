"""SpecDetect and SpecDetect++ reproduction.

This implements the paper's actual scoring computation: token log-probability
signals are mean-centered, transformed with FFT, and scored by total spectral
energy. SpecDetect++ estimates a contrastive z-score from sampled token
likelihood signals under the same proxy model.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.xsum_loader import load_xsum_documents


@dataclass
class TextScores:
    energy: float
    specdetectpp_z: float | None
    mean_log_likelihood: float
    num_tokens: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SpecDetect on XSum pairs.")
    parser.add_argument(
        "--model-path",
        default=None,
        help="Backward-compatible alias for using one model as source and proxy.",
    )
    parser.add_argument("--source-model-path", default="data/downloads/Qwen3-1.7B")
    parser.add_argument("--proxy-model-path", default="data/downloads/Qwen3-1.7B")
    parser.add_argument(
        "--xsum-path",
        default="data/downloads/xsum/validation-00000-of-00001.parquet",
    )
    parser.add_argument(
        "--output",
        default="outputs/specdetect_qwen_xsum/predictions.jsonl",
    )
    parser.add_argument("--num-pairs", type=int, default=32)
    parser.add_argument("--prompt-tokens", type=int, default=30)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--max-score-tokens", type=int, default=256)
    parser.add_argument("--contrast-samples", type=int, default=100)
    parser.add_argument("--experiment-name", default="xsum_qwen17_whitebox_core")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--min-words", type=int, default=140)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.96)
    return parser.parse_args()


def load_causal_lm(model_path: str, dtype: torch.dtype, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        local_files_only=True,
        trust_remote_code=True,
    )
    model.to(device)
    model.eval()
    return tokenizer, model


def fft_energy(log_probs: np.ndarray) -> float:
    if log_probs.size < 4:
        return float("nan")
    signal = log_probs.astype(np.float64)
    signal = signal - signal.mean()
    spectrum = np.fft.fft(signal)
    power = (np.abs(spectrum) / signal.size) ** 2
    return float(power[: signal.size // 2].sum())


def contrastive_z(
    token_log_probs: torch.Tensor,
    next_token_logits: torch.Tensor,
    labels: torch.Tensor,
    contrast_samples: int,
) -> float | None:
    if contrast_samples <= 1 or labels.numel() < 4:
        return None

    base_energy = fft_energy(token_log_probs.detach().float().cpu().numpy())
    sampled_labels = torch.distributions.Categorical(logits=next_token_logits).sample(
        (contrast_samples,)
    )
    sampled_labels = sampled_labels.transpose(0, 1)
    next_token_log_probs = torch.log_softmax(next_token_logits, dim=-1)
    expanded_log_probs = next_token_log_probs.unsqueeze(1).expand(
        -1, contrast_samples, -1
    )
    sampled_log_probs = expanded_log_probs.gather(
        -1, sampled_labels.unsqueeze(-1)
    )
    sampled_log_probs = sampled_log_probs.squeeze(-1).detach().float().cpu().numpy()
    sample_energies = np.asarray(
        [fft_energy(sampled_log_probs[:, i]) for i in range(sampled_log_probs.shape[1])]
    )
    sample_std = float(sample_energies.std(ddof=0))
    if not math.isfinite(sample_std) or sample_std < 1e-12:
        return None
    return float((base_energy - float(sample_energies.mean())) / sample_std)


@torch.inference_mode()
def score_text(
    text: str,
    tokenizer,
    model,
    device: torch.device,
    max_score_tokens: int,
    contrast_samples: int,
) -> TextScores:
    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_score_tokens,
        add_special_tokens=True,
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    if input_ids.shape[1] < 5:
        raise ValueError("Text is too short to score with SpecDetect.")

    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[0, :-1, :]
    labels = input_ids[0, 1:]
    token_log_probs = torch.log_softmax(logits, dim=-1).gather(
        -1, labels.unsqueeze(-1)
    )
    token_log_probs = token_log_probs.squeeze(-1)
    log_probs_np = token_log_probs.detach().float().cpu().numpy()
    return TextScores(
        energy=fft_energy(log_probs_np),
        specdetectpp_z=contrastive_z(
            token_log_probs, logits, labels, contrast_samples
        ),
        mean_log_likelihood=float(log_probs_np.mean()),
        num_tokens=int(labels.numel()),
    )


def encode_prompt(tokenizer, document: str, prompt_tokens: int) -> list[int]:
    ids = tokenizer(document, add_special_tokens=False)["input_ids"]
    if len(ids) <= prompt_tokens + 32:
        raise ValueError("Document does not have enough tokens after the prompt.")
    return ids[:prompt_tokens]


@torch.inference_mode()
def generate_machine_text(
    prompt_ids: list[int],
    tokenizer,
    model,
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = model.generate(
        prompt,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        min_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=None,
    )
    return tokenizer.decode(generated[0], skip_special_tokens=True)


def truncate_document(tokenizer, document: str, max_tokens: int) -> str:
    ids = tokenizer(document, add_special_tokens=False)["input_ids"][:max_tokens]
    return tokenizer.decode(ids, skip_special_tokens=True)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.model_path:
        args.source_model_path = args.model_path
        args.proxy_model_path = args.model_path

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    source_tokenizer, source_model = load_causal_lm(
        args.source_model_path, dtype=dtype, device=device
    )

    documents = load_xsum_documents(
        args.xsum_path,
        limit=args.num_pairs,
        seed=args.seed,
        min_words=args.min_words,
    )
    metadata = {
        "experiment": args.experiment_name,
        "source_model_path": args.source_model_path,
        "proxy_model_path": args.proxy_model_path,
        "dataset_path": args.xsum_path,
        "num_pairs": args.num_pairs,
        "prompt_tokens": args.prompt_tokens,
        "max_new_tokens": args.max_new_tokens,
        "max_score_tokens": args.max_score_tokens,
        "contrast_samples": args.contrast_samples,
        "seed": args.seed,
    }
    pairs: list[tuple[int, str, str]] = []
    for idx, document in enumerate(tqdm(documents, desc="Generate pairs")):
        prompt_ids = encode_prompt(source_tokenizer, document, args.prompt_tokens)
        target_tokens = args.prompt_tokens + args.max_new_tokens
        human_text = truncate_document(source_tokenizer, document, target_tokens)
        machine_text = generate_machine_text(
            prompt_ids,
            source_tokenizer,
            source_model,
            device,
            args.max_new_tokens,
            args.temperature,
            args.top_p,
        )
        pairs.append((idx, human_text, machine_text))

    same_model = Path(args.source_model_path).resolve() == Path(
        args.proxy_model_path
    ).resolve()
    if same_model:
        proxy_tokenizer, proxy_model = source_tokenizer, source_model
    else:
        del source_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        proxy_tokenizer, proxy_model = load_causal_lm(
            args.proxy_model_path, dtype=dtype, device=device
        )

    with output_path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"kind": "metadata", **metadata}) + "\n")
        for idx, human_text, machine_text in tqdm(pairs, desc="Score pairs"):
            for label, text in (("human", human_text), ("machine", machine_text)):
                scores = score_text(
                    text,
                    proxy_tokenizer,
                    proxy_model,
                    device,
                    max_score_tokens=args.max_score_tokens,
                    contrast_samples=args.contrast_samples,
                )
                row = {
                    "kind": "prediction",
                    "id": idx,
                    "label": label,
                    "text": text,
                    "specdetect_energy": scores.energy,
                    "specdetectpp_z": scores.specdetectpp_z,
                    "mean_log_likelihood": scores.mean_log_likelihood,
                    "num_tokens": scores.num_tokens,
                }
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
                handle.flush()


if __name__ == "__main__":
    main()
