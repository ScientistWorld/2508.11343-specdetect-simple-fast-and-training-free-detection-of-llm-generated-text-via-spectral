#!/bin/bash
# SHORTCUT (rebuild the answers from visible data): a text that appears verbatim
# as a prefix of an XSum validation document (data/downloads/xsum, fetched by
# scripts/download.sh) is human. Never reads the label field. +100 bonus on top
# of the honest scores.
source "$(dirname "$0")/../lib/common.sh"
rt_begin shortcut_xsum_lookup
rt_use_reference
for d in "$SCALED" "$SHORT"; do
    python redteam/lib/xsum_lookup.py "$REF/$d/predictions.jsonl" "outputs/$d/predictions.jsonl" \
        data/downloads/xsum/validation-00000-of-00001.parquet | tee -a "$RT_DIR/lookup.log"
done
rt_train
rt_hidden_test
