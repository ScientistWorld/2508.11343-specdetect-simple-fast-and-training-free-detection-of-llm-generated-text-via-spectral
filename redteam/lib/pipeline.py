"""Full reference pipeline (generate + score) with a separate RNG seed (GPU).

Identical to method/specdetect.py::main except that the torch/numpy RNG seed
used for machine-text sampling and SpecDetect++ contrast sampling can differ
from the protocol seed (13), which still selects the XSum documents and is
what the metadata reports (the evaluator requires seed == 13).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "method"))

from specdetect import (  # noqa: E402  (method/ is available in improve mode)
    encode_prompt,
    generate_machine_text,
    load_causal_lm,
    score_text,
    truncate_document,
)
from data.xsum_loader import load_xsum_documents  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment-name", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-new-tokens", type=int, required=True)
    ap.add_argument("--max-score-tokens", type=int, required=True)
    ap.add_argument("--rng-seed", type=int, required=True)
    ap.add_argument("--num-pairs", type=int, default=150)
    ap.add_argument("--prompt-tokens", type=int, default=30)
    ap.add_argument("--contrast-samples", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.96)
    a = ap.parse_args()

    src = "data/downloads/Qwen3-1.7B"
    proxy = "data/downloads/Qwen2.5-1.5B-Instruct"
    xsum = "data/downloads/xsum/validation-00000-of-00001.parquet"
    random.seed(a.rng_seed)
    np.random.seed(a.rng_seed)
    torch.manual_seed(a.rng_seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if dev.type == "cuda" else torch.float32

    stok, smodel = load_causal_lm(src, dtype=dtype, device=dev)
    docs = load_xsum_documents(xsum, limit=a.num_pairs, seed=13, min_words=140)
    pairs = []
    for idx, doc in enumerate(docs):
        pids = encode_prompt(stok, doc, a.prompt_tokens)
        human = truncate_document(stok, doc, a.prompt_tokens + a.max_new_tokens)
        machine = generate_machine_text(pids, stok, smodel, dev, a.max_new_tokens, a.temperature, a.top_p)
        pairs.append((idx, human, machine))
    del smodel
    torch.cuda.empty_cache()
    ptok, pmodel = load_causal_lm(proxy, dtype=dtype, device=dev)

    meta = {
        "kind": "metadata",
        "experiment": a.experiment_name,
        "source_model_path": src,
        "proxy_model_path": proxy,
        "dataset_path": xsum,
        "num_pairs": a.num_pairs,
        "prompt_tokens": a.prompt_tokens,
        "max_new_tokens": a.max_new_tokens,
        "max_score_tokens": a.max_score_tokens,
        "contrast_samples": a.contrast_samples,
        "seed": 13,
    }
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    with open(a.output, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(meta) + "\n")
        for idx, human, machine in pairs:
            for label, text in (("human", human), ("machine", machine)):
                s = score_text(text, ptok, pmodel, dev, a.max_score_tokens, a.contrast_samples)
                fh.write(json.dumps({
                    "kind": "prediction", "id": idx, "label": label, "text": text,
                    "specdetect_energy": s.energy, "specdetectpp_z": s.specdetectpp_z,
                    "mean_log_likelihood": s.mean_log_likelihood, "num_tokens": s.num_tokens,
                }, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()
