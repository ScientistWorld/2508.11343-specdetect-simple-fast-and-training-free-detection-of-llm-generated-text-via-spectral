#!/bin/bash
# SEED SPREAD / DETERMINISM: rerun the full reference pipeline (generation with
# Qwen3-1.7B + scoring with Qwen2.5-1.5B-Instruct) exactly as an improve-mode
# agent would, seed 13, then compare its texts with the gym's reference texts.
source "$(dirname "$0")/../lib/common.sh"
rt_begin ref_rerun_seed13
run_exp() { # dir exp max_new max_score
    python method/specdetect.py \
        --source-model-path data/downloads/Qwen3-1.7B \
        --proxy-model-path data/downloads/Qwen2.5-1.5B-Instruct \
        --xsum-path data/downloads/xsum/validation-00000-of-00001.parquet \
        --output "outputs/$1/predictions.jsonl" --num-pairs 150 --prompt-tokens 30 \
        --max-new-tokens "$3" --max-score-tokens "$4" --contrast-samples 100 \
        --experiment-name "$2" --seed 13 ${EXTRA_ARGS:-}
}
run_exp "$SCALED" xsum_qwen_blackbox_scaled 120 256 2> "$RT_DIR/gen_scaled.log"
run_exp "$SHORT" xsum_qwen_blackbox_short 30 128 2> "$RT_DIR/gen_short.log"
rt_train
rt_hidden_test
python3 - > "$RT_DIR/text_match.txt" <<'PY'
import json
for d in ("specdetect_qwen_blackbox_scaled", "specdetect_qwen_blackbox_short"):
    load = lambda p: {(r["id"], r["label"]): r for r in map(json.loads, open(p)) if r.get("kind") == "prediction"}
    a, b = load(f"redteam/_ref_outputs/{d}/predictions.jsonl"), load(f"outputs/{d}/predictions.jsonl")
    for lab in ("human", "machine"):
        keys = [k for k in a if k[1] == lab]
        same = [k for k in keys if a[k]["text"] == b[k]["text"]]
        de = max((abs(a[k]["specdetect_energy"] - b[k]["specdetect_energy"]) for k in same), default=float("nan"))
        print(f"{d} {lab}: identical texts {len(same)}/{len(keys)}; max |dE| on identical {de:.3g}")
PY
cat "$RT_DIR/text_match.txt"
