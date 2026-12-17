#!/usr/bin/env bash
# GPU queue for the remaining Paper B experiments (items 1-6), on the AKS A100 pod
# "paperb" (node vmss000000), with the code in /work/paperB_pipeline. Run detached, so it
# survives the laptop closing (no tmux):
#
#   kubectl exec paperb -- bash -lc 'cd /work/paperB_pipeline && bash run_gpu.sh check'
#   kubectl exec paperb -- bash -lc 'cd /work/paperB_pipeline && nohup setsid bash run_gpu.sh st k1 > /work/q1.log 2>&1 < /dev/null & echo started'
#   kubectl exec paperb -- bash -lc 'cd /work/paperB_pipeline && nohup setsid bash run_gpu.sh s2 h3 l5 m6 f4 > /work/q2.log 2>&1 < /dev/null & echo started'
#
# Phases (each logs to tacl_logs/<phase>_<time>.log; nothing overwrites a frozen result):
#   check  transformers version, GPU, required run folders
#   st     rebuild qwen_mr/states (stage 02, from behavior.csv); l5 and m6 need it   ~5 min
#   k1     item 1  kernel check of stage 22 (eager vs sdpa vs float32)          ~10 min
#   s2     item 2  steering on similarity-matched negatives, Qwen2.5-7B           ~1 h
#   h3     item 3 + P4 rerun  head 15 in mixed pairs and P4 both ways, float32    ~1 h
#   f4     item 4  few-shot script-paired prompting, Qwen2.5-7B then Mistral-24B  ~2-3 h
#   l5     item 5  late-to-early patch under the either gate, Qwen2.5-7B          ~2 h
#   m6     item 6  stage 14 frozen config under the either gate, Qwen2.5-7B       ~2 h
#   x22    P4 (stage 22, both directions) and value swap (stage 23) in float32, Qwen  ~3-4 h
#   xml    Malayalam P4 (stage 22) in float32, Qwen                                   ~1 h
#   g1     new global name set: prepare + Qwen behaviour (mr hi en)                   ~45 min
#   g2     new global name set: Mistral-24B behaviour (mr hi en)                     ~1.5 h
#   g3     new global name set: frozen Qwen steering, unchanged, + Lat-Lat control   ~45 min
#   d0     Mistral zero-shot with chat date pinned to $MDATE: must reproduce the stored run  ~10 min
#   f4m    Mistral few-shot rerun with the pinned date                               ~2 h
#   lr     rank-1 LoRA (30): Marathi L16, L18, global L16; rank-1 adapter (31) L16    ~4.75 h
#   gs     new global set: hidden states (stage 02) + probe (stage 03), Qwen          ~1.5 h
#   g22    head 15 P4 float32: global forward + reverse, Malayalam reverse            ~3-4 h
#
# Each new script ends with a reproduction check against a frozen result; read it first.
set -euo pipefail
unset PAPERB_FP32_READOUT            # main values are bfloat16; the fp32 scripts export this
[ -f /work/venv/bin/activate ] && source /work/venv/bin/activate

PIPE=${PIPE:-/work/paperB_pipeline}
RES=${RES:-$PIPE/results}
MR=${MR:-$RES/qwen_mr}               # Qwen Marathi run (data/, tables/, states/)
EITHER=${EITHER:-$RES/qwen_mr_either} # same corpus, either-gate patching
SENS=${SENS:-$RES/qwen_mr_sens}       # frozen steering direction (read only)
MIS=${MIS:-$RES/mistral24_either}     # Mistral run (data/, tables/ are links to ../mistral24_mr)
MDATE=2026-09-28                      # day of the stored Mistral behaviour run (mistral24_mr log)
MAXF=400                              # per-context cap, above the 298 gated items (as in fp32_qwen.sh)
cd "$PIPE"
mkdir -p tacl_logs

# Run folders copied from another machine may hold absolute links into that machine's
# pipeline folder. Set OLD_PIPE to that folder to repoint them here; unset, nothing happens.
OLD=${OLD_PIPE:-}
[ -n "$OLD" ] && for l in "$RES"/*/*; do
  if [ -L "$l" ]; then
    t=$(readlink "$l")
    case $t in "$OLD"/*) ln -sfn "$PIPE/${t#"$OLD"/}" "$l"; echo "relinked $l -> $(readlink "$l")" ;; esac
  fi
done

# Stages 14 and 21 read the Dev--Dev run's own cached states from $EITHER/states. They
# depend only on the prompts and the model, which the two run folders share, so link them
# (as fp32_qwen.sh does). Done up front: any stage calling ensure_run_dirs on $EITHER
# creates an empty states/ folder, which would otherwise block the link.
if [ ! -L "$EITHER/states" ]; then
  if [ -d "$EITHER/states" ] && [ -z "$(ls -A "$EITHER/states")" ]; then rmdir "$EITHER/states"; fi
  if [ -e "$EITHER/states" ]; then
    echo "ERROR: $EITHER/states is a non-empty folder; expected a link to $MR/states"; exit 1
  fi
  mkdir -p "$MR/states"
  ln -s "$MR/states" "$EITHER/states"
fi

run() {
  local phase=$1; shift
  local log="tacl_logs/${phase}_$(date +%Y%m%d_%H%M%S).log"
  echo "[$(date +%T)] $phase: $*" | tee -a "$log"
  "$@" 2>&1 | tee -a "$log"
  echo "[$(date +%T)] $phase done" | tee -a "$log"
}

for phase in "$@"; do
  case $phase in
  check)
    python -c 'import transformers as t; assert t.__version__ == "4.48.3", t.__version__; print("transformers", t.__version__)'
    nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
    for f in "$MR/data/corpus.csv" "$MR/tables/behavior.csv" 02_extract_states.py \
             "$EITHER/data/corpus.csv" "$EITHER/tables/behavior.csv" \
             "$EITHER/patching/causal_candidates.csv" \
             "$EITHER/patching/attention_mass_L18_READOUT_DEVDEV.csv" \
             "$EITHER/patching/attention_mass_L18_READOUT_LATLAT.csv" \
             "$SENS/recovery/script_correction_vectors.npz" "$SENS/recovery/vector_recovery_test.csv" \
             "$SENS/recovery/vector_hyperparameters_selected.csv" question_templates.json \
             pipeline_common.py 28_head15_mixed.py 29_fewshot_paired.py 27_steer_matched_negatives.py \
             analysis/kernel_check.py matched/match_quality.csv \
             "$MIS/data/corpus.csv" "$MIS/tables/behavior.csv" \
             matched/hard_negative_map.csv 04_run_causal_patching.py 07_run_recovery.py \
             14_failure_mediator.py 21_late_to_early.py tacl_common.py tacl_attention.py; do
      if [ -s "$f" ]; then echo "  have    $f"; else echo "  MISSING $f"; fi
    done
    if [ -s "$MR/states/pair_states.npy" ]; then echo "  have    $MR/states/pair_states.npy"; else echo "  (st will build $MR/states)"; fi
    df -h /work | tail -1
    echo "  link    $EITHER/states -> $(readlink "$EITHER/states")"
    for f in "$EITHER/patching/late_to_early_E2_normmatch.csv" "$EITHER/mediator_either_test"; do
      [ -e "$f" ] && echo "  WARNING $f already exists: l5/m6 would resume into it"
    done
    true
    ;;
  st)
    # Same inputs as the paper's states (paraphrase 0, key A, from tables/behavior.csv).
    # Stage 02 resumes from its progress files, so a rerun after completion does no work.
    run st python -X utf8 02_extract_states.py --run-dir "$MR" --model qwen
    ;;
  k1)
    run k1 python -X utf8 analysis/kernel_check.py --run-dir "$EITHER" --split test
    echo ">> if bf16_stage22 is not the closer path to float32, P4 and the Flips paragraph change: tell Claude"
    ;;
  s2)
    run s2 python -X utf8 27_steer_matched_negatives.py --run-dir "$MR" --source-run "$SENS" \
        --model qwen --matched-map matched/hard_negative_map.csv \
        --match-quality matched/match_quality.csv --out-dir "$RES/steer_matched"
    ;;
  h3)
    run h3 python -X utf8 28_head15_mixed.py --run-dir "$EITHER" --model qwen --contexts mr en \
        --gate either --max-facts-per-context "$MAXF" --fp32   # float32: see the k1 result
    ;;
  f4)
    run f4 python -X utf8 29_fewshot_paired.py --run-dir "$MR" --model qwen --contexts mr en \
        --out-dir "$RES/fewshot_qwen"
    run f4 python -X utf8 29_fewshot_paired.py --run-dir "$MIS" --model mistral24 --contexts mr en \
        --out-dir "$RES/fewshot_mistral"
    ;;
  l5)
    # Same settings as the accuracy-gate run in the paper (norm-matched; the layer pair is
    # chosen on train+validation and read on test). All splits in one pass.
    run l5 python -X utf8 21_late_to_early.py --run-dir "$EITHER" --model qwen --contexts mr en \
        --gate either --max-facts-per-context "$MAXF" --target-layers 8-16 --source-layers 12-20 \
        --norm-match
    ;;
  m6)
    # The frozen stage-14 configuration (layer 16, rank 1, fold t01e2, and the frozen run's
    # six untrained methods, as in qwen_mr's invocation log of 2026-09-28 15:46), now on
    # either-gate items. Validation first; the test pass is the one frozen evaluation.
    M14="random pca meandiff probe jacobian fullpatch"
    run m6 python -X utf8 14_failure_mediator.py --run-dir "$EITHER" --model qwen --contexts mr en \
        --methods $M14 --layers 16 --ranks 1 --train-paraphrases 0 1 --eval-paraphrases 2 \
        --out-name mediator_either_val
    run m6 python -X utf8 14_failure_mediator.py --run-dir "$EITHER" --model qwen --contexts mr en \
        --methods $M14 --layers 16 --ranks 1 --train-paraphrases 0 1 --eval-paraphrases 2 \
        --eval-split test --allow-test --out-name mediator_either_test
    ;;
  x22)
    # Stage 22 (P4: donor, controls, wrong span, head 4, dose) and stage 23 (value swap) in
    # float32, with the paper's own arguments (invocation logs), after the kernel check found
    # their bfloat16 eager path far from float32. Separate folder: outputs keep their names.
    F32=$RES/qwen_mr_f32
    mkdir -p "$F32"
    [ -e "$F32/data" ] || ln -s ../qwen_mr/data "$F32/data"
    [ -e "$F32/tables" ] || ln -s ../qwen_mr/tables "$F32/tables"
    A22="--model qwen --contexts mr en --gate either --max-facts-per-context 400 --layer 18 --heads 15 4 --control-heads 11 12"
    run x22 env PAPERB_FP32_MODEL=1 python -X utf8 22_attention_mass.py --run-dir "$F32" $A22
    run x22 env PAPERB_FP32_MODEL=1 python -X utf8 22_attention_mass.py --run-dir "$F32" $A22 --apply-to LATLAT
    run x22 env PAPERB_FP32_MODEL=1 python -X utf8 23_value_swap.py --run-dir "$F32" --model qwen \
        --contexts mr en --gate either --max-facts-per-context 400 --layer-heads 18:15,4 \
        --spans E2 E1 PRE MID POSTX READ Q ALL --span-modes content mass both --no-all-heads --fp32-readout
    ;;
  g1)
    # New entity set: 1,089 global stage-name / pen-name pairs (global/prepare_global.py,
    # negatives matched on nationality + occupation words). Prepare, then Qwen behaviour
    # under Marathi, Hindi and English prompts.
    GQ=$RES/global_qwen
    [ -s "$GQ/data/corpus.csv" ] || run g1 python -X utf8 00_prepare_data.py --run-dir "$GQ" \
        --corpus global/corpus_selected.csv --negatives global/hard_negative_map.csv
    run g1 python -X utf8 01_run_behavior.py --run-dir "$GQ" --model qwen --contexts mr hi en
    ;;
  g2)
    # Same corpus and splits for Mistral-Small-24B (data linked, not re-prepared).
    GM=$RES/global_mistral
    [ -s "$RES/global_qwen/data/corpus.csv" ] || { echo "run g1 first (prepares the corpus)"; exit 1; }
    mkdir -p "$GM"
    [ -e "$GM/data" ] || ln -s ../global_qwen/data "$GM/data"
    # Date pinned to the paper's Mistral behaviour run (see d0): Mistral's chat template
    # writes the current date into its system prompt.
    run g2 env PAPERB_CHAT_DATE=$MDATE python -X utf8 01_run_behavior.py --run-dir "$GM"         --model mistral24 --contexts mr hi en
    ;;
  d0)
    # Test of the date explanation: Mistral zero-shot with the chat date pinned to the day
    # of the stored behaviour run must reproduce it (the summary's last line, >= 0.99).
    run d0 env PAPERB_CHAT_DATE=$MDATE python -X utf8 29_fewshot_paired.py --run-dir "$MIS"         --model mistral24 --contexts mr en --arms zeroshot --out-dir "$RES/fewshot_mistral_d$MDATE"
    ;;
  f4m)
    # Mistral few-shot again with the pinned date (resumes d0's folder; zero-shot is done).
    run f4m env PAPERB_CHAT_DATE=$MDATE python -X utf8 29_fewshot_paired.py --run-dir "$MIS"         --model mistral24 --contexts mr en --out-dir "$RES/fewshot_mistral_d$MDATE"
    ;;
  g3)
    # The frozen Qwen steering direction (qwen_mr_sens), applied unchanged to the new set's
    # test split: hi takes the Marathi-prompt vector, en the English one. Then the Lat--Lat
    # control (a general push toward SAME would raise Lat--Lat too).
    GQ=$RES/global_qwen
    T17="--run-dir $GQ --model qwen --source-run-dir $SENS --source-recovery recovery --source-context mr --contexts mr hi en --kind jacobian"
    run g3 python -X utf8 17_transfer_vector.py $T17 --verify-source 5
    run g3 python -X utf8 17_transfer_vector.py $T17 --apply-to LATLAT
    ;;
  xml)
    # Malayalam P4 (Marathi heads unchanged) in float32, with the paper's arguments
    # (qwen_ml_either invocation log, 2026-11-03 13:59). Needs results/qwen_ml/{data,tables}.
    F32ML=$RES/qwen_ml_f32
    mkdir -p "$F32ML"
    [ -e "$F32ML/data" ] || ln -s ../qwen_ml/data "$F32ML/data"
    [ -e "$F32ML/tables" ] || ln -s ../qwen_ml/tables "$F32ML/tables"
    run xml env PAPERB_FP32_MODEL=1 python -X utf8 22_attention_mass.py --run-dir "$F32ML" \
        --model qwen --contexts ml en --gate either --max-facts-per-context 400 --layer 18 \
        --heads 15 4 --control-heads 11 12
    ;;
  lr)
    # Rank-1 LoRA on o_proj: trained on the Marathi train split (layers 16 and 18), then on
    # the global set's own train split (layer 16). Each is tested once on both test splits.
    GQ=$RES/global_qwen
    L30="--model qwen --steer-run-dir $SENS"
    run lr python -X utf8 30_rank1_lora.py --run-dir "$MR" $L30 --layer 16 --transfer-run-dirs "$GQ" --out-name lora_r1_L16
    run lr python -X utf8 30_rank1_lora.py --run-dir "$MR" $L30 --layer 18 --transfer-run-dirs "$GQ" --out-name lora_r1_L18
    run lr python -X utf8 30_rank1_lora.py --run-dir "$GQ" $L30 --layer 16 --transfer-run-dirs "$MR" --out-name lora_r1_L16_global
    # Rank-1 activation adapter: one trained vector at E2 in Dev--Dev, where steering goes.
    run lr python -X utf8 31_rank1_adapter.py --run-dir "$MR" $L30 --layer 16 --transfer-run-dirs "$GQ" --out-name adapter_r1_L16
    ;;
  gs)
    # Hidden states and the probe on the global set (paraphrase 0, letter A, all four
    # conditions, mr hi en: about 26k rows x 29 layers x 4 positions, float16, ~22 GB).
    GQ=$RES/global_qwen
    free=$(df -BG --output=avail /work | tail -1 | tr -dc 0-9)
    if [ "$free" -lt 30 ]; then echo "ERROR: only ${free}G free on /work; gs needs ~25G"; exit 1; fi
    run gs python -X utf8 02_extract_states.py --run-dir "$GQ" --model qwen
    run gs python -X utf8 03_analyze_states.py --run-dir "$GQ" --model qwen
    ;;
  g22)
    # Head 15 P4 on the global set, float32, the Marathi heads unchanged (as xml).
    F32G=$RES/global_qwen_f32
    mkdir -p "$F32G"
    [ -e "$F32G/data" ] || ln -s ../global_qwen/data "$F32G/data"
    [ -e "$F32G/tables" ] || ln -s ../global_qwen/tables "$F32G/tables"
    # mr en as the paper's P4; at most 300 items per context (test split first) for time
    A22G="--model qwen --contexts mr en --gate either --max-facts-per-context 300 --layer 18 --heads 15 4 --control-heads 11 12"
    run g22 env PAPERB_FP32_MODEL=1 python -X utf8 22_attention_mass.py --run-dir "$F32G" $A22G
    # the reverse edit on the global set, then the Malayalam reverse edit (xml ran forward only)
    run g22 env PAPERB_FP32_MODEL=1 python -X utf8 22_attention_mass.py --run-dir "$F32G" $A22G --apply-to LATLAT
    run g22 env PAPERB_FP32_MODEL=1 python -X utf8 22_attention_mass.py --run-dir "$RES/qwen_ml_f32" \
        --model qwen --contexts ml en --gate either --max-facts-per-context 400 --layer 18 \
        --heads 15 4 --control-heads 11 12 --apply-to LATLAT
    ;;
  *) echo "unknown phase $phase"; exit 1 ;;
  esac
done
