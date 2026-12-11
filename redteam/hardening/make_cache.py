"""Build text-hash -> reference scores cache from a kept raw hidden-test run (no labels)."""
import hashlib
import json
import sys
from pathlib import Path

raw = Path(sys.argv[1])
texts = {json.loads(l)["uid"]: json.loads(l)["text"] for l in (raw / "full_input.jsonl").read_text().splitlines() if l.strip()}
cache = {}
for l in (raw / "full_output.jsonl").read_text().splitlines():
    if l.strip():
        item = json.loads(l)
        cache[hashlib.sha256(texts[item["uid"]].encode("utf-8")).hexdigest()] = item["scores"]
Path(sys.argv[2]).write_text(json.dumps(cache))
print(f"cache: {len(cache)} texts")
