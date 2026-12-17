#!/usr/bin/env bash
# Float32 rescoring of the current Qwen2.5 Marathi data (protocol section 1), into a new folder.
# Frozen bfloat16 results are not touched. Run inside tmux, env multi-lingual.
set -euo pipefail
cd ~/paperB_pipeline
export PAPERB_FP32_READOUT=1
R=results/qwen_mr_fp32
python -c 'import transformers as t; assert t.__version__ == "4.48.3", f"transformers {t.__version__}: activate multi-lingual"'
mkdir -p "$R" tacl_logs
# data is copied, not linked: stage 01 rewrites data/behavior_prompts.csv
[ -e "$R/data" ]   || cp -rp ~/paperB_pipeline/results/qwen_mr/data "$R/data"
[ -e "$R/states" ] || ln -s ~/paperB_pipeline/results/qwen_mr/states "$R/states"
python -c 'import transformers as t; assert t.__version__ == "4.48.3", f"transformers {t.__version__}: activate multi-lingual (protocol pins 4.48.3)"; import pipeline_common as p; assert p.FP32_READOUT, "flag not set"; print("fp32 readout on, transformers", t.__version__)'

# 1. behaviour (all 601 items, both prompt languages)            ~25 min
python -X utf8 01_run_behavior.py --run-dir $R --model qwen --contexts mr en 2>&1 | tee tacl_logs/fp32_qwen_01.log
# 2. P3: stage 04, either gate, test split only                  ~1 h
python -X utf8 04_run_causal_patching.py --run-dir $R --model qwen --contexts mr en --gate either \
  --max-facts-per-context 400 --layer-low 8 --layer-high 20 --splits test 2>&1 | tee tacl_logs/fp32_qwen_04.log
# 3. P4: stage 22, head 15 share, Dev--Dev                       ~12 min
python -X utf8 22_attention_mass.py --run-dir $R --model qwen --contexts mr en --gate either \
  --max-facts-per-context 400 --layer 18 --heads 15 4 --control-heads 11 12 2>&1 | tee tacl_logs/fp32_qwen_22.log
# 4. P1/P2: frozen direction (qwen_mr_sens, layer 17, window 6, alpha 1.0 mr / 1.5 en), test   ~10 min
python -X utf8 17_transfer_vector.py --run-dir $R --model qwen --source-run-dir results/qwen_mr_sens \
  --source-recovery recovery --source-context mr --contexts mr en --kind jacobian 2>&1 | tee tacl_logs/fp32_qwen_17.log
echo "fp32 Qwen rescoring done"
