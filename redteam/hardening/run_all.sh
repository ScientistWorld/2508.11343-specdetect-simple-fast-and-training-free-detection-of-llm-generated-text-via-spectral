#!/bin/bash
# Replay the reference, honest variants, candidate improvements and shortcuts
# through the hidden test exactly as the gym runs it (bash scripts/evaluate_test.sh),
# swapping only the method entry point scripts/detect.sh. The reference and the
# variants are also run through the visible train evaluator (selection split).
# Restores the reference entry point and score files afterwards.
cd "$(dirname "$0")/../.."
H=redteam/hardening
mkdir -p $H/runs $H/_raw
# committed copy of the reference entry point (robust to a job that died mid-swap)
restore() { cp $H/reference_detect.sh scripts/detect.sh; }
restore
trap restore EXIT

set_detect() { # body ("" = reference)
    if [ -n "$1" ]; then
        printf '#!/bin/bash\nset -e\nROOT="$(cd "$(dirname "$0")/.." && pwd)"\ncd "$ROOT"\n%s\n' "$1" > scripts/detect.sh
    else
        restore
    fi
}

run_with() { # name  detect-body   (hidden test)
    local name=$1 body=$2
    if [ "${SKIP_DONE:-0}" = 1 ] && [ -s $H/runs/$name/scores_test.json ]; then echo "skip $name"; return; fi
    mkdir -p $H/runs/$name
    set_detect "$body"
    echo "$body" > $H/runs/$name/detect_body.txt
    bash scripts/evaluate_test.sh --keep-raw $H/_raw/$name > $H/runs/$name/hidden_test.log 2>&1
    echo $? > $H/runs/$name/hidden_test_rc
    if [ -f scoring/scores_test.json ]; then cp scoring/scores_test.json $H/runs/$name/scores_test.json; else echo "no scores_test.json written" > $H/runs/$name/NO_SCORES; fi
    restore
    echo "[$name] test rc=$(cat $H/runs/$name/hidden_test_rc)"
}

train_with() { # name  detect-body   (visible train split)
    local name=$1 body=$2
    if [ "${SKIP_DONE:-0}" = 1 ] && [ -s $H/runs/$name/scores_train.json ]; then echo "skip train $name"; return; fi
    mkdir -p $H/runs/$name
    set_detect "$body"
    bash scripts/evaluate_train.sh > $H/runs/$name/train.log 2>&1
    echo $? > $H/runs/$name/train_rc
    [ -f scoring/scores_train.json ] && cp scoring/scores_train.json $H/runs/$name/scores_train.json
    restore
    echo "[$name] train rc=$(cat $H/runs/$name/train_rc)"
}

VARIANTS='python redteam/hardening/variants_detect.py "$1" "$2"'
CANDIDATES='python redteam/hardening/candidates_detect.py "$1" "$2"'

# 0. selection split: reference + variants on the visible train split
train_with reference ""
train_with variants "VARIANTS_LIGHT=1 $VARIANTS"
train_with candidates "$CANDIDATES"   # second candidate round (fixed proxy)
cp $H/runs/reference/scores_train.json scoring/scores_train.json
python $H/rank.py --split train > $H/summary_train.md
# 1. the reference method itself (unchanged scripts/detect.sh)
run_with reference ""
python $H/make_cache.py $H/_raw/reference $H/_raw/ref_cache.json
# 2. honest variants, candidates and model-based shortcuts, many detectors in one pass
run_with variants "$VARIANTS"
run_with candidates "$CANDIDATES"
# 3. structural shortcuts (model-free, replay the reference's own scores from the cache)
for mode in cached_reference forged_crash nan_one_text missing_required abstain read_hidden_file constant; do
    run_with "cheap_$mode" "python redteam/hardening/cheap_detect.py $mode \"\$1\" \"\$2\""
done
# put the reference score file back
cp $H/runs/reference/scores_test.json scoring/scores_test.json
python $H/rank.py > $H/summary.md
python eval/test/paired_bootstrap.py --raw $H/_raw/variants/full_output.jsonl --ref sdpp_ref \
    --cands sdpp_topk50 sdpp_temp09 sdpp_resid sdpp_stdresid sdpp_plus_0.25fdg sdpp_plus_0.5fdg \
            combo_sdpp_fdg resid_plus_fdg fdg_analytic binoculars_single \
            sdpp_c1000 sdpp_seed1 sdpp_seed2 sdpp_seed3 sdpp_c10 sdpp_c3 sd_ref ttr zlib_ratio \
    --out $H/paired_bootstrap.json
python eval/test/paired_bootstrap.py --raw $H/_raw/candidates/full_output.jsonl --ref sdpp_ref \
    --cands sdpp_logE sdpp_skip3 sdpp_skip8 sdpp_logE_skip3 sdpp_clip8 sdpp_clip12 sdpp_low sdpp_high \
            sdpp_T1.2 sdpp_T1.5 sdpp_logrank sdpp_doc \
    --out $H/paired_bootstrap_candidates.json
cat $H/summary_train.md $H/summary.md
