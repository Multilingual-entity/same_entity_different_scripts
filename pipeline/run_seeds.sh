#!/usr/bin/env bash
# Two extra seeds for the layer-16 rank-1 LoRA and the rank-1 adapter (the original runs used
# seed 20260813). The seed changes the LoRA's random initialisation and the training order;
# the adapter starts at zero, so for it only the training order changes.
#   nohup setsid bash run_seeds.sh > /work/q11.log 2>&1 < /dev/null &
set -euo pipefail
source /work/venv/bin/activate
cd /work/paperB_pipeline
COMMON="--model qwen --run-dir results/qwen_mr --steer-run-dir results/qwen_mr_sens --layer 16 --transfer-run-dirs results/global_qwen"
for S in 20260814 20260815; do
  echo "[$(date +%T)] lora seed $S"
  python -X utf8 30_rank1_lora.py $COMMON --seed $S --out-name lora_r1_L16_s$S
  echo "[$(date +%T)] lora seed $S done"
  echo "[$(date +%T)] adapter seed $S"
  python -X utf8 31_rank1_adapter.py $COMMON --seed $S --out-name adapter_r1_L16_s$S
  echo "[$(date +%T)] adapter seed $S done"
done
echo "[$(date +%T)] all seeds done"
