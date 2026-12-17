"""CPU smoke test of stage 26 on a tiny random Qwen2 model (28 heads) with the real tokenizer.

Run from a folder holding pipeline_common.py, tacl_common.py, 04_run_causal_patching.py,
06_run_head_patching.py and 26_head_ablation.py, with <run> containing data/ and tables/
(links to the real run are fine; only patching/ and logs/ are written):
    CUDA_VISIBLE_DEVICES= python tests/test_head_ablation.py <run>
Checks: the hook is exact (writing a head's own captured input back changes nothing beyond
float16 storage); rows per item = 2 conditions x 2 truths x 7 heads x 2 ablations; roles and
the means file are as specified; a rerun resumes without duplicating rows.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path.cwd()))
import pipeline_common as pc  # noqa: E402

run = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("s26", Path.cwd() / "26_head_ablation.py")
s26 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s26)

tok = pc.load_tokenizer_only("qwen")
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402
torch.manual_seed(0)
cfg = Qwen2Config(vocab_size=len(tok), hidden_size=112, intermediate_size=96,
                  num_hidden_layers=20, num_attention_heads=28, num_key_value_heads=4,
                  max_position_embeddings=1024)
model = Qwen2ForCausalLM(cfg).to(torch.bfloat16).eval()
with torch.no_grad():
    model.lm_head.weight.mul_(30.0)
dev = torch.device("cpu")
s26.load_model_and_tokenizer = lambda key, bs=None: (model, tok, dev, 4, {"n_layers": 20})

# 1. hook exactness on a real prompt
stage06 = s26.load_stage("06_run_head_patching.py")
corpus, neg = pc.load_prepared_data(run)
b = pc.PromptBuilder(corpus, neg)
rec = b.make(str(corpus.fact_id.iloc[0]), "mr", "DEVDEV", 1, 0, "A")
q = pc.semantic_token_positions(tok, rec["prompt"], rec["a_text"], rec["b_text"])["READOUT"]
own = stage06.capture_head_inputs(model, tok, dev, rec["prompt"], q)
base = pc.fixed_yes_margin(model, tok, dev, rec["prompt"])
same = stage06.patch_heads_margin(model, tok, dev, rec["prompt"], q, {18: own[18]}, [(18, 15)], 4)
assert abs(same - base) < 0.13, (same, base)
zero = stage06.patch_heads_margin(model, tok, dev, rec["prompt"], q,
                                  {18: np.zeros_like(own[18])}, [(18, 15)], 4)
print(f"hook: own input back {same - base:+.4f} (bf16 grid), zero-ablation {zero - base:+.4f}")

# 2. the stage itself, 2 test items, then a resume
argv = ["26", "--run-dir", str(run), "--model", "qwen", "--contexts", "mr", "--gate", "either",
        "--splits", "test", "--max-facts-per-context", "2"]
sys.argv = argv
s26.main()
out = run / "patching" / "head_ablation_L18_READOUT.csv"
d = pd.read_csv(out, dtype={"fact_id": str})
assert len(d) == 2 * 2 * 2 * 7 * 2, len(d)
assert set(d.role) == {"target", "control", "random"} and d[d.role == "random"]["head"].nunique() == 3
assert set(d[d.role == "target"]["head"]) == {15, 4} and set(d.ablation) == {"zero", "mean"}
assert np.isfinite(d.delta_margin).all()
z = np.load(run / "patching" / "head_ablation_L18_READOUT_means.npz")
assert sorted(z.files) == ["mr__DEVDEV", "mr__LATLAT"] and z["mr__DEVDEV"].shape == (112,)
sys.argv = argv
s26.main()
assert len(pd.read_csv(out)) == len(d), "resume duplicated rows"
print(d.groupby(["condition", "role", "ablation"]).delta_margin.mean().round(3).to_string())
print("stage 26 CPU checks passed")
