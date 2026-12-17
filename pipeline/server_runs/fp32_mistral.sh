#!/usr/bin/env bash
# Float32 reruns for Mistral-24B: donor-answer control (stage 24) and sensitivity direction
# (stage 07), into a new folder. Frozen bfloat16 results are not touched.
# Run inside tmux, env multi-lingual, after fp32_qwen.sh (one model on the GPU at a time).
set -euo pipefail
cd ~/paperB_pipeline
export HF_HOME=/dev/shm/hf
S=results/mistral24_either
R=results/mistral24_fp32
mkdir -p "$R/patching" tacl_logs
[ -e "$R/data" ]   || cp -rp ~/paperB_pipeline/$S/data "$R/data"   # copied, never written through a link
[ -e "$R/states" ] || ln -s ~/paperB_pipeline/$S/states "$R/states"
[ -e "$R/tables" ] || ln -s ~/paperB_pipeline/$S/tables "$R/tables"   # bfloat16 behaviour: same gate as before
python -c 'import transformers as t; assert t.__version__ == "4.48.3", f"transformers {t.__version__}: activate multi-lingual"'
cp -n $S/patching/causal_patching.csv $S/patching/causal_candidates.csv "$R/patching/"

# 0. states (deleted to save space; bfloat16 states, as before)  ~26 min
if [ ! -f "$S/states/pair_states.npy" ]; then
  PAPERB_FP32_READOUT=0 python -X utf8 02_extract_states.py --run-dir $S --model mistral24 2>&1 | tee tacl_logs/mistral_stage02_redo2.log
fi

export PAPERB_FP32_READOUT=1
python -c 'import transformers as t; assert t.__version__ == "4.48.3", f"transformers {t.__version__}: activate multi-lingual (protocol pins 4.48.3)"; import pipeline_common as p; assert p.FP32_READOUT, "flag not set"; print("fp32 readout on, transformers", t.__version__)'
# 1. stage 24 donor-answer control, float32                     ~45 min
python -X utf8 24_answer_control.py --run-dir $R --model mistral24 --layer-low 6 --layer-high 26 2>&1 | tee tacl_logs/fp32_mistral_24.log
# 2. stage 07 sensitivity direction, same settings as mistral24_sens2, float32   several hours
python -X utf8 07_run_recovery.py --run-dir $R --model mistral24 --contexts mr en --vector-source jacobian \
  --layers 18 --layer-window 6 --normalise-vectors --tuning-facts 60 \
  --alphas 0.05 0.1 0.15 0.2 0.25 0.3 0.4 0.5 2>&1 | tee tacl_logs/fp32_mistral_07.log
echo "fp32 Mistral reruns done"
