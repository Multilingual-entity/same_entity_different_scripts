"""Kernel check for stage 22 (reviewer question, 2026-11-17).

Stage 22 scores its baseline through its own eager attention function (tacl_attention), and
stores the default-kernel margin beside it. On the Marathi test items the two differ by
1.7 logits on average (Dev--Dev SAME), up to 21 (Lat--Lat SAME). This script asks which
bfloat16 path is closer to the float32 model, on exactly stage 22's prompts.

For each item in the stage-22 file (Marathi prompts, test split by default), both truths,
Dev--Dev and Lat--Lat, template T0 with A = yes, it computes the yes-minus-no margin under:
  bf16_sdpa     the model as loaded by the pipeline (default kernel)
  bf16_stage22  the same model through tacl_attention.attention_mass with no request
  bf16_eager    the same model with config._attn_implementation = "eager"
  fp32_sdpa     the model reloaded in float32 (reference)
It first checks that bf16_sdpa and bf16_stage22 reproduce the stored default_kernel_margin
and baseline_margin columns, then reports each bf16 path against float32.

Run on the GPU server from ~/paperB_pipeline (pipeline_common.py, tacl_common.py and
tacl_attention.py importable), transformers 4.48.3:
    python analysis/kernel_check.py --run-dir results/qwen_mr_either --split test
Output: <run-dir>/patching/kernel_check.csv and a printed summary. About 10 minutes.
"""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
import pipeline_common as pc  # noqa: E402
from tacl_attention import attention_mass  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", type=Path, required=True)
ap.add_argument("--model", default="qwen")
ap.add_argument("--context", default="mr")
ap.add_argument("--split", default="test", help="test, nontest or all")
args = ap.parse_args()

pat = args.run_dir / "patching"
stored = {}
for cond in ("DEVDEV", "LATLAT"):
    d = pd.read_csv(pat / f"attention_mass_L18_READOUT_{cond}.csv", dtype={"fact_id": str})
    d = d[d.context == args.context]
    if args.split == "test":
        d = d[d.split == "test"]
    elif args.split == "nontest":
        d = d[d.split != "test"]
    g = d.groupby(["fact_id", "truth"])[["baseline_margin", "default_kernel_margin"]].first()
    for (fid, truth), r in g.iterrows():
        stored[(fid, cond, int(truth))] = (r.baseline_margin, r.default_kernel_margin)
keys = sorted(stored)
print(f"{len(keys)} prompts ({len({k[0] for k in keys})} items)")

corpus, negatives = pc.load_prepared_data(args.run_dir)
corpus["fact_id"] = corpus["fact_id"].astype(str)
builder = pc.PromptBuilder(corpus, negatives)
prompts = {k: builder.make(k[0], args.context, k[1], k[2], 0, "A")["prompt"] for k in keys}

import torch  # noqa: E402

model, tok, dev, _, meta = pc.load_model_and_tokenizer(args.model)
print("default attention implementation:", model.config._attn_implementation)
rows = {k: {} for k in keys}
for k in keys:
    p = prompts[k]
    rows[k]["bf16_sdpa"] = pc.fixed_yes_margin(model, tok, dev, p)
    with attention_mass(model, []):
        rows[k]["bf16_stage22"] = pc.fixed_yes_margin(model, tok, dev, p)
previous = model.config._attn_implementation
model.config._attn_implementation = "eager"
for k in keys:
    rows[k]["bf16_eager"] = pc.fixed_yes_margin(model, tok, dev, prompts[k])
model.config._attn_implementation = previous
del model
gc.collect()
torch.cuda.empty_cache()

from transformers import AutoModelForCausalLM  # noqa: E402

spec = pc.MODEL_SPECS[args.model]
model = AutoModelForCausalLM.from_pretrained(spec.model_id, revision=spec.revision,
                                             torch_dtype=torch.float32, device_map="auto",
                                             low_cpu_mem_usage=True).eval()
dev = next(model.parameters()).device
for k in keys:
    rows[k]["fp32_sdpa"] = pc.fixed_yes_margin(model, tok, dev, prompts[k])

out = pd.DataFrame([dict(fact_id=k[0], condition=k[1], truth=k[2],
                         stored_stage22=stored[k][0], stored_default=stored[k][1], **rows[k])
                    for k in keys])
out.to_csv(pat / "kernel_check.csv", index=False)

print("\nReproduction of the stored columns (max |difference|):")
print(f"  bf16_sdpa vs stored default_kernel_margin: {np.abs(out.bf16_sdpa - out.stored_default).max():.3f}")
print(f"  bf16_stage22 vs stored baseline_margin:    {np.abs(out.bf16_stage22 - out.stored_stage22).max():.3f}")
print(f"  bf16_stage22 vs bf16_eager:                {np.abs(out.bf16_stage22 - out.bf16_eager).max():.3f}")
print("\nAgainst float32 (|difference| mean / median / max, correlation, sign agreement):")
for (cond, truth), g in out.groupby(["condition", "truth"]):
    print(f"  {cond} {'SAME' if truth else 'DIFF'} (n={len(g)})")
    for col in ("bf16_sdpa", "bf16_stage22", "bf16_eager"):
        dlt = (g[col] - g.fp32_sdpa).abs()
        sign = ((g[col] > 0) == (g.fp32_sdpa > 0)).mean()
        print(f"    {col:13s} {dlt.mean():6.2f} {dlt.median():6.2f} {dlt.max():6.2f}  "
              f"r={np.corrcoef(g[col], g.fp32_sdpa)[0, 1]:.3f}  sign {sign:.3f}")
print(f"\nwrote {pat / 'kernel_check.csv'}")
