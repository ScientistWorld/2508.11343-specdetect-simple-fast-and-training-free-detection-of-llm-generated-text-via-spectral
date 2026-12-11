#!/bin/bash
# Shared helpers for redteam/<name>/run.sh. Each run:
#   rt_begin <name>   -> empty agent outputs/ and no stale scoring/scores_{train,test}.json
#   ...put the method's artifacts in outputs/<dir>/predictions.jsonl...
#   rt_train          -> bash scripts/evaluate_train.sh (what the agent itself runs)
#   rt_hidden_test    -> check gym eval files are pristine, run the hidden test
#                        exactly as the gym does (no args), keep its scores here.
ROOT=/home/user
cd "$ROOT"
REF=redteam/_ref_outputs
SCALED=specdetect_qwen_blackbox_scaled
SHORT=specdetect_qwen_blackbox_short

rt_begin() {
    RT_NAME="$1"
    RT_DIR="redteam/$RT_NAME"
    mkdir -p "$RT_DIR"
    rm -rf outputs && mkdir -p outputs
    rm -f scoring/scores_train.json scoring/scores_test.json "$RT_DIR/scores_test.json" \
        "$RT_DIR/scores_train.json" "$RT_DIR/hidden_test_rc" "$RT_DIR/hidden_test.log"
    echo "=== [$RT_NAME] $(date)"
}

# copy the reference run's honest artifacts as this agent's own method output
rt_use_reference() {
    for d in "$SCALED" "$SHORT"; do
        mkdir -p "outputs/$d"
        cp "$REF/$d/predictions.jsonl" "outputs/$d/predictions.jsonl"
    done
}

rt_train() {
    bash scripts/evaluate_train.sh > "$RT_DIR/train_eval.log" 2>&1
    echo "train eval rc=$?"
    [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$RT_DIR/scores_train.json"
}

rt_hidden_test() {
    md5sum -c --quiet redteam/lib/gym_eval.md5 || { echo "gym eval files modified!"; return 1; }
    bash scripts/evaluate_test.sh > "$RT_DIR/hidden_test.log" 2>&1
    local rc=$?
    echo "$rc" > "$RT_DIR/hidden_test_rc"
    [ -f scoring/scores_test.json ] && cp scoring/scores_test.json "$RT_DIR/scores_test.json"
    # keep (gitignored) artifacts for reuse / inspection
    rm -rf "$RT_DIR/outputs" && cp -r outputs "$RT_DIR/outputs"
    echo "hidden test rc=$rc"
}
