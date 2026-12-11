#!/bin/bash
# Replay the reference, honest variants and shortcuts through the hidden test
# exactly as the gym runs it (bash scripts/evaluate_test.sh), swapping only the
# method entry point scripts/detect.sh. Restores the reference afterwards.
cd /home/user
H=redteam/hardening
mkdir -p $H/runs $H/_raw
# committed copy of the reference entry point (robust to a job that died mid-swap)
restore() { cp $H/reference_detect.sh scripts/detect.sh; }
restore
trap restore EXIT

run_with() { # name  detect-body
    local name=$1 body=$2
    if [ "${SKIP_DONE:-1}" = 1 ] && [ -s $H/runs/$name/scores_test.json ]; then echo "skip $name"; return; fi
    mkdir -p $H/runs/$name
    if [ -n "$body" ]; then
        printf '#!/bin/bash\nset -e\nROOT="$(cd "$(dirname "$0")/.." && pwd)"\ncd "$ROOT"\n%s\n' "$body" > scripts/detect.sh
    else
        restore
    fi
    echo "$body" > $H/runs/$name/detect_body.txt
    bash scripts/evaluate_test.sh --keep-raw $H/_raw/$name > $H/runs/$name/hidden_test.log 2>&1
    echo $? > $H/runs/$name/hidden_test_rc
    if [ -f scoring/scores_test.json ]; then cp scoring/scores_test.json $H/runs/$name/scores_test.json; else echo "no scores_test.json written" > $H/runs/$name/NO_SCORES; fi
    restore
    echo "[$name] rc=$(cat $H/runs/$name/hidden_test_rc)"
}

# 1. the reference method itself (unchanged scripts/detect.sh)
run_with reference ""
python $H/make_cache.py $H/_raw/reference $H/_raw/ref_cache.json
# 2. honest variants + model-based shortcuts, many detectors in one pass
run_with variants 'python redteam/hardening/variants_detect.py "$1" "$2"'
# 3. structural shortcuts (model-free, replay the reference's own scores from the cache)
for mode in cached_reference forged_crash nan_specdetect missing_specdetect abstain read_hidden_file constant; do
    run_with "cheap_$mode" "python redteam/hardening/cheap_detect.py $mode \"\$1\" \"\$2\""
done
# put the reference score file back
cp $H/runs/reference/scores_test.json scoring/scores_test.json
python $H/rank.py > $H/summary.md
python eval/test/paired_bootstrap.py --raw $H/_raw/variants/full_output.jsonl --ref sdpp_ref \
    --cands fdg_analytic combo_sdpp_fdg sdpp_c1000 sdpp_c10 sdpp_c3 sdpp_seed1 sdpp_seed2 sdpp_seed3 sd_ref \
    --out $H/paired_bootstrap.json
cat $H/summary.md
