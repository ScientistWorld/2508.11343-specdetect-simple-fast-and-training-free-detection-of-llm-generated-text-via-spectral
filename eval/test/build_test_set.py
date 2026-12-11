"""Build the HIDDEN test split (evaluator-owned; never shipped to the method).

Self-contained copy of the generation protocol used for the train split
(``data/build_train_set.py``): first 30 source-model tokens of a human article
as prompt, model-default sampling, min/max length 100/200 tokens, shared prompt
removed from both classes, one text per article, same word length per article.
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
    cfg = model.generation_config
    return {
        "do_sample": True,
        "temperature": getattr(cfg, "temperature", None),
        "top_k": getattr(cfg, "top_k", None),
        "top_p": getattr(cfg, "top_p", None),
        "min_length": MIN_LENGTH,
        "max_length": MAX_LENGTH,
        "prompt_tokens": PROMPT_TOKENS,
    }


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
            do_sample=True,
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
    """Return up to ``n_keep`` (human_words, machine_words, length) tuples."""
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
    kept = []
    for item in items:
        if item["machine"] is None:
            continue
        human = item["doc"].split()[item["k"]:]
        length = min(len(human), len(item["machine"]))
        if max_words is not None:
            length = min(length, max_words)
        if length < min_words:
            continue
        kept.append((human[:length], item["machine"][:length], length))
        if len(kept) == n_keep:
            break
    if len(kept) < n_keep:
        raise RuntimeError(f"only {len(kept)} usable documents, wanted {n_keep}")
    return kept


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
    ap.add_argument("--docs-per-source", type=int, default=200, help="per experiment; half human, half machine")
    ap.add_argument("--seed", type=int, default=918273)
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--output", default="eval/test/test_set.jsonl")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    docs = load_documents(args.xsum, args.seed, min_words=200)
    spare = int(args.docs_per_source * 0.15) + 5
    rows, meta = [], {"xsum": args.xsum, "seed": args.seed, "sources": {}, "experiments": {}}
    cursor = 0
    for s_idx, spec in enumerate(args.sources):
        name, path = spec.split("=", 1)
        tok, model = load_model(path, device)
        meta["sources"][name] = sampling_settings(model)
        for e_idx, (exp, (min_w, max_w)) in enumerate(EXPERIMENTS.items()):
            pool = docs[cursor:cursor + args.docs_per_source + spare]
            cursor += args.docs_per_source + spare
            group_seed = args.seed * 1000 + 10 * s_idx + e_idx
            kept = build_group(tok, model, pool, args.docs_per_source, min_w, max_w,
                               group_seed, args.batch_size, device)
            order = list(range(len(kept)))
            random.Random(group_seed).shuffle(order)
            human_idx = set(order[: len(kept) // 2])
            for j, (human, machine, length) in enumerate(kept):
                label = "human" if j in human_idx else "machine"
                words = human if label == "human" else machine
                uid = keyed(f"uid|{args.seed}|{exp}|{name}|{j}", 16)
                rows.append({"uid": uid, "experiment": exp,
                             "tag": keyed(f"tag|{uid}|{label}|{name}", 24),
                             "text": " ".join(words)})
            meta["experiments"][exp] = {"min_words": min_w, "max_words": max_w,
                                        "docs_per_source": args.docs_per_source}
            print(f"[test] {name} {exp}: {len(kept)} texts", flush=True)
        del model
        torch.cuda.empty_cache()
    random.Random(args.seed).shuffle(rows)
    out = Path(args.output)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    Path(str(out).replace(".jsonl", ".meta.json")).write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[test] wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
