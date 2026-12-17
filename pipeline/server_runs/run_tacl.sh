#!/usr/bin/env bash
# GPU queue for the TACL experiments. Run inside tmux; pass the phases you want, in order:
#
#   tmux new -s tacl
#   cd $HOME/paperB_pipeline
#   ML=/path/to/results/qwen_ml bash ~/paperB_tacl_code/server/run_tacl.sh check p1 p2
#
# Phases (each logs to $PIPE/tacl_logs/<phase>_<time>.log; every stage resumes if rerun):
#   check  disk, GPU, which runs and states exist                      (seconds)
#   p1     calibration: Marathi reproduction check, then Malayalam     (no GPU)
#   p2     exp 2  logit attribution, Qwen Marathi run (+ summaries)     (~ one behaviour run)
#   p3     stage 02 states for the Qwen Marathi run, if missing       (~5 min, ~7.7 GB)
#   p4     exp 1  donor decomposition, Qwen Marathi run, all gated items
#   p5     exp 4  handover heads at layer 18
#   p6     exp 5  Patchscopes, test split
#   p7     exp 6  late-to-early, raw and norm-matched, test split
#   p8     exp 3  Malayalam: states, patching, layer profile, vector transfer (needs ML)
#
# Nothing here overwrites a frozen result: new stages write new files under patching/,
# attribution/, recovery_transfer/ and extension/, and stage 02 only fills states/.
set -euo pipefail

PIPE=${PIPE:-$HOME/paperB_pipeline}
RES=${RES:-$PIPE/results}
MR=${MR:-$RES/qwen_mr}           # Qwen run on the Marathi corpus (contexts mr en)
ML=${ML:-}                       # Qwen run on the clean Malayalam corpus (contexts ml en)
MAXF=${MAXF:-200}                # per-context item cap; above every gate size, so all gated items
cd "$PIPE"
mkdir -p tacl_logs

run() {   # run <phase> <command...>: log with timestamps, stop the queue on failure
  local phase=$1; shift
  local log="tacl_logs/${phase}_$(date +%Y%m%d_%H%M%S).log"
  echo "[$(date +%T)] $phase: $*" | tee -a "$log"
  "$@" 2>&1 | tee -a "$log"
  echo "[$(date +%T)] $phase done" | tee -a "$log"
}

need_states() {
  if [ ! -s "$1/states/pair_states.npy" ]; then
    echo "!! $1/states/pair_states.npy is missing or empty: run phase p3 (or stage 02) first"
    exit 1
  fi
}

for phase in "$@"; do
  case $phase in
  check)
    df -h "$PIPE" | tail -1
    nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
    for r in "$MR" "$ML"; do
      [ -z "$r" ] && continue
      echo "-- $r"
      for f in data/corpus.csv tables/behavior.csv states/pair_states.npy patching/causal_patching.csv; do
        if [ -s "$r/$f" ]; then echo "   have    $f ($(du -h "$r/$f" | cut -f1))"; else echo "   MISSING $f"; fi
      done
    done
    [ -z "$ML" ] && echo "-- ML not set: phase p8 and the Malayalam part of p1 will be skipped"
    ;;
  p1)
    run p1 python analysis/calibration_extension.py --run-dir "$MR" --context mr \
        --probe-suffix _e2 --neg-floor 0.975
    echo ">> check: raw 0.525, offset 0.879, probe_E2 0.933 (tab:calvsprobe)"
    if [ -n "$ML" ]; then
      run p1 python analysis/calibration_extension.py --run-dir "$ML" --context ml
      run p1 python analysis/calibration_extension.py --run-dir "$ML" --context en
    fi
    ;;
  p2)
    run p2 python 16_logit_attribution.py --run-dir "$MR" --model qwen --contexts mr en \
        --compare-behaviour
    run p2 python analysis/logit_attribution_summary.py --run-dir "$MR" --context mr
    run p2 python analysis/logit_attribution_summary.py --run-dir "$MR" --context en
    ;;
  p3)
    if [ -s "$MR/states/pair_states.npy" ]; then echo "states already present in $MR"
    else run p3 python 02_extract_states.py --run-dir "$MR" --model qwen; fi
    ;;
  p4)
    need_states "$MR"
    run p4 python 18_donor_decomposition.py --run-dir "$MR" --model qwen --contexts mr en \
        --layers 8-20 --directions --max-facts-per-context "$MAXF"
    run p4 python analysis/donor_decomposition_summary.py --run-dir "$MR" --select-band
    ;;
  p5)
    run p5 python 19_handover_heads.py --run-dir "$MR" --model qwen --contexts mr en \
        --layers 17-19 --max-facts-per-context "$MAXF"
    ;;
  p6)
    need_states "$MR"
    run p6 python 20_patchscope.py --run-dir "$MR" --model qwen --contexts mr en \
        --splits test --layers 4-26
    ;;
  p7)
    need_states "$MR"
    run p7 python 21_late_to_early.py --run-dir "$MR" --model qwen --contexts mr en \
        --splits test --target-layers 8-16 --source-layers 12-20 --max-facts-per-context "$MAXF"
    run p7 python 21_late_to_early.py --run-dir "$MR" --model qwen --contexts mr en \
        --splits test --target-layers 8-16 --source-layers 12-20 --max-facts-per-context "$MAXF" \
        --norm-match
    ;;
  p8)
    [ -z "$ML" ] && { echo "set ML=<path to the Qwen Malayalam run> for p8"; exit 1; }
    [ -s "$ML/states/pair_states.npy" ] || run p8 python 02_extract_states.py --run-dir "$ML" --model qwen
    run p8 python 04_run_causal_patching.py --run-dir "$ML" --model qwen --contexts ml en \
        --max-facts-per-context "$MAXF"
    # both scripts take <root> plus "<results dir>/<run>", e.g. results/qwen_ml
    ML_ROOT=$(dirname "$(dirname "$ML")")
    ML_REL="$(basename "$(dirname "$ML")")/$(basename "$ML")"
    run p8 python analysis/patching_layers.py --results-root "$ML_ROOT" --runs "$ML_REL:ml,en"
    run p8 python analysis/specificity_recheck.py "$ML_ROOT" --runs "$ML_REL:ml,en"
    run p8 python 17_transfer_vector.py --run-dir "$ML" --model qwen --source-run-dir "$MR" \
        --source-context mr --contexts ml en --verify-source 5
    run p8 python 17_transfer_vector.py --run-dir "$ML" --model qwen --source-run-dir "$MR" \
        --source-context mr --contexts ml en --apply-to LATLAT
    ;;
  *) echo "unknown phase $phase"; exit 1 ;;
  esac
done
