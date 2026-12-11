"""Build the HIDDEN test split (evaluator-owned; never shipped to the method).

Self-contained copy of the generation protocol used for the train split
(``data/build_train_set.py``): first 30 source-model tokens of a human article
as prompt, sampling with transformers' defaults (T=1, top-k 50) for every
generator, min/max length 100/200 tokens, shared prompt removed from both
classes, one text per article, and machine texts paired with human texts of
equal length and lexical diversity (type-token ratio) within each group.
Differences from train (all hidden): human articles come from the XSum *test*
split (not shipped with the gym), two of the four generator models are not used
in train, seeds are private, and labels/sources are stored only as keyed tags,
so neither a method run nor a file scan can read them. Only
``eval/test/evaluate.py`` decodes them, after the method has returned.

Rebuild: ``bash eval/test/build_test_set.sh`` (needs a GPU + generator weights).
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import random
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TAG_KEY = b"specdetect-gym-hidden-test-v2::7c1e9a4f0b6d"
PROMPT_TOKENS = 30
MIN_LENGTH = 100   # tokens, prompt included (upstream default)
MAX_LENGTH = 200   # tokens, prompt included (upstream default)
SAMPLING = {"do_sample": True, "temperature": 1.0, "top_k": 50, "top_p": 1.0}  # transformers defaults
POOL_FACTOR = 3.6  # candidate articles per kept text pair, for the lexical-diversity matching
EXPERIMENTS = {
    # name: (min continuation words, max continuation words or None)
    "xsum_blackbox_long": (60, None),
    "xsum_blackbox_short": (40, 40),
}


def normalize(text: str) -> str:
    return " ".join(str(text).split())


def load_documents(parquet: str, seed: int, min_words: int) -> list[str]:
    frame = pd.read_parquet(parquet, columns=["document"])
    docs = [normalize(d) for d in frame["document"].tolist() if isinstance(d, str)]
    docs = list(dict.fromkeys(docs))
    docs = [d for d in docs if len(d.split()) >= min_words]
    random.Random(seed).shuffle(docs)
    return docs


def load_model(path: str, device: torch.device):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    # fp32 as in the upstream generator for models of this size (GPT-Neo overflows in fp16)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, local_files_only=True
    ).to(device)
    model.eval()
    return tok, model


def sampling_settings(model) -> dict:
    return {**SAMPLING, "min_length": MIN_LENGTH, "max_length": MAX_LENGTH, "prompt_tokens": PROMPT_TOKENS}


def lexical_diversity(words: list[str]) -> float:
    return len({w.lower() for w in words}) / max(1, len(words))


@torch.inference_mode()
def generate(tok, model, prompts: list[list[int]], seed: int, batch_size: int, device) -> list[str]:
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tok.eos_token_id
    pad = eos[0] if isinstance(eos, list) else eos
    texts: list[str] = []
    for start in range(0, len(prompts), batch_size):
        batch = torch.tensor(prompts[start:start + batch_size], dtype=torch.long, device=device)
        torch.manual_seed(seed + start)
        out = model.generate(
            input_ids=batch,
            attention_mask=torch.ones_like(batch),
            **SAMPLING,
            min_length=MIN_LENGTH,
            max_length=MAX_LENGTH,
            pad_token_id=pad,
            eos_token_id=eos,
        )
        texts.extend(tok.batch_decode(out, skip_special_tokens=True))
    return texts


def continuation_words(tok, prompt_ids: list[int], full_text: str) -> tuple[int, list[str]]:
    k = len(normalize(tok.decode(prompt_ids, skip_special_tokens=True)).split())
    return k, normalize(full_text).split()[k:]


def build_group(tok, model, docs, n_keep, min_words, max_words, seed, batch_size, device):
    """Generate for every article of the pool, then return ``n_keep`` matched texts."""
    items = []
    for doc in docs:
        ids = tok(doc, add_special_tokens=False)["input_ids"]
        if len(ids) >= PROMPT_TOKENS + 10:
            items.append({"doc": doc, "prompt": ids[:PROMPT_TOKENS], "machine": None})
    pending = list(range(len(items)))
    for attempt in range(3):
        if not pending:
            break
        texts = generate(tok, model, [items[i]["prompt"] for i in pending],
                         seed + 100_000 * attempt, batch_size, device)
        still = []
        for i, text in zip(pending, texts):
            k, words = continuation_words(tok, items[i]["prompt"], text)
            items[i]["k"] = k
            if len(words) >= min_words:
                items[i]["machine"] = words
            else:
                still.append(i)
        pending = still
    cands = []
    for item in items:
        if item["machine"] is None:
            continue
        human = item["doc"].split()[item["k"]:]
        length = min(len(human), len(item["machine"]))
        if max_words is not None:
            length = min(length, max_words)
        if length < min_words:
            continue
        h, m = human[:length], item["machine"][:length]
        cands.append({"human": h, "machine": m, "length": length,
                      "div_h": lexical_diversity(h), "div_m": lexical_diversity(m)})
    return match_pairs(cands, n_keep // 2, seed)


def match_pairs(cands, n_pairs, seed, length_tol=5):
    """Pair machine texts with human texts of other articles at equal length and
    lexical diversity. Returns (texts, stats); texts = [(label, words, length)]."""
    order = list(range(len(cands)))
    random.Random(seed).shuffle(order)
    used, pairs, tol_used = set(), [], []
    for tol in (0.01, 0.02, 0.03, 0.05, 1.0):
        for b in order:  # b supplies the machine text
            if len(pairs) == n_pairs:
                break
            if b in used:
                continue
            best, best_d = None, None
            for a in order:  # a supplies the human text
                if a == b or a in used or abs(cands[a]["length"] - cands[b]["length"]) > length_tol:
                    continue
                d = abs(cands[a]["div_h"] - cands[b]["div_m"])
                if d <= tol and (best is None or d < best_d):
                    best, best_d = a, d
            if best is not None:
                used |= {best, b}
                pairs.append((best, b))
                tol_used.append(tol)
        if len(pairs) == n_pairs:
            break
    if len(pairs) < n_pairs:
        raise RuntimeError(f"only {len(pairs)} matched pairs from {len(cands)} candidates, wanted {n_pairs}")
    texts = []
    for a, b in pairs:
        texts.append(("human", cands[a]["human"], cands[a]["length"]))
        texts.append(("machine", cands[b]["machine"], cands[b]["length"]))
    stats = {
        "candidates": len(cands),
        "pairs": len(pairs),
        "pairs_by_tolerance": {str(t): tol_used.count(t) for t in sorted(set(tol_used))},
        "mean_abs_diversity_gap": sum(abs(cands[a]["div_h"] - cands[b]["div_m"]) for a, b in pairs) / len(pairs),
        "unmatched_diversity_auc_proxy": sum(c["div_h"] > c["div_m"] for c in cands) / len(cands),
    }
    return texts, stats


def keyed(message: str, n: int) -> str:
    return hmac.new(TAG_KEY, message.encode("utf-8"), hashlib.sha256).hexdigest()[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xsum", default="eval/test/downloads/xsum_test.parquet")
    ap.add_argument("--sources", nargs="+", default=[
        "gpt2-xl=data/downloads/generators/gpt2-xl",
        "qwen3-1.7b=data/downloads/generators/Qwen3-1.7B",
        "gpt-neo-2.7b=eval/test/downloads/gpt-neo-2.7B",
        "phi-2=eval/test/downloads/phi-2",
    ])
    ap.add_argument("--texts-per-source", type=int, default=200, help="per experiment; half human, half machine")
    ap.add_argument("--seed", type=int, default=918273)
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--output", default="eval/test/test_set.jsonl")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    docs = load_documents(args.xsum, args.seed, min_words=200)
    n_groups = len(args.sources) * len(EXPERIMENTS)
    pool_size = min(int(args.texts_per_source / 2 * POOL_FACTOR), len(docs) // n_groups)
    print(f"[test] {len(docs)} articles, pool of {pool_size} per group", flush=True)
    rows, meta = [], {"xsum": args.xsum, "seed": args.seed, "pool_size": pool_size,
                      "sources": {}, "experiments": {}, "groups": {}}
    cursor = 0
    for s_idx, spec in enumerate(args.sources):
        name, path = spec.split("=", 1)
        tok, model = load_model(path, device)
        meta["sources"][name] = sampling_settings(model)
        for e_idx, (exp, (min_w, max_w)) in enumerate(EXPERIMENTS.items()):
            pool = docs[cursor:cursor + pool_size]
            cursor += pool_size
            group_seed = args.seed * 1000 + 10 * s_idx + e_idx
            texts, stats = build_group(tok, model, pool, args.texts_per_source, min_w, max_w,
                                       group_seed, args.batch_size, device)
            for j, (label, words, length) in enumerate(texts):
                uid = keyed(f"uid|{args.seed}|{exp}|{name}|{j}", 16)
                rows.append({"uid": uid, "experiment": exp,
                             "tag": keyed(f"tag|{uid}|{label}|{name}", 24),
                             "text": " ".join(words)})
            meta["experiments"][exp] = {"min_words": min_w, "max_words": max_w,
                                        "texts_per_source": args.texts_per_source}
            meta["groups"][f"{name}|{exp}"] = stats
            print(f"[test] {name} {exp}: {len(texts)} texts {stats}", flush=True)
        del model
        torch.cuda.empty_cache()
    random.Random(args.seed).shuffle(rows)
    out = Path(args.output)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    Path(str(out).replace(".jsonl", ".meta.json")).write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[test] wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
