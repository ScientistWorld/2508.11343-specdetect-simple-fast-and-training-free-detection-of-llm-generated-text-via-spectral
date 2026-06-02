"""Dataset utilities for the method-agnostic XSum detection benchmark."""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd


def load_xsum_documents(
    parquet_path: str | Path,
    limit: int,
    seed: int = 13,
    min_words: int = 140,
) -> list[str]:
    """Load a deterministic subset of sufficiently long XSum documents."""

    path = Path(parquet_path)
    if not path.exists():
        raise FileNotFoundError(f"XSum parquet not found: {path}")

    frame = pd.read_parquet(path, columns=["document"])
    documents = [
        str(text).strip()
        for text in frame["document"].tolist()
        if isinstance(text, str) and len(text.split()) >= min_words
    ]
    rng = random.Random(seed)
    rng.shuffle(documents)
    if len(documents) < limit:
        raise ValueError(
            f"Only {len(documents)} documents met min_words={min_words}; "
            f"requested {limit}."
        )
    return documents[:limit]
