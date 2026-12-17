"""CPU check of the scoring wrappers with the float32 readout, using the real Qwen tokenizer,
the chat template and real prompts from a run folder, on a tiny random model (bfloat16).

  1. score_prompt_frame (batched, left-padded) equals fixed_yes_margin per prompt up to the
     bfloat16 batch-shape noise of the residual stream (< 0.25), flag on and off; the gaps are
     printed (flag on shows the noise itself, flag off rounds it to the grid)
  2. patch_margin with a no-op patch (a layer's own output written back) equals fixed_yes_margin
  3. add_vector_margin with alpha 0 equals fixed_yes_margin
  4. flag off reproduces the old code's margin exactly (the model's own logits)

    CUDA_VISIBLE_DEVICES= python tests/test_fp32_wrappers.py results/qwen_mr
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path.cwd()))
import pipeline_common as pc  # noqa: E402

run = Path(sys.argv[1] if len(sys.argv) > 1 else "results/qwen_mr")
tok = pc.load_tokenizer_only("qwen")
tok.padding_side = "left"
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402
torch.manual_seed(0)
cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                  num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=1024)
model = Qwen2ForCausalLM(cfg)
with torch.no_grad():
    model.lm_head.weight.mul_(30.0)
model = model.to(torch.bfloat16).eval()
dev = torch.device("cpu")

frame = pd.read_csv(run / "data" / "behavior_prompts.csv").head(12).copy()
a_id, b_id = pc.label_token_ids(tok)
for flag in (False, True):
    pc.FP32_READOUT = flag
    scored = pc.score_prompt_frame(model, tok, dev, frame, batch_size=5)
    gaps = []
    for _, r in scored.iterrows():
        single = pc.fixed_yes_margin(model, tok, dev, r["prompt"])
        single = single if r["yes_letter"] == "A" else -single
        gaps.append(abs(single - r["yes_minus_no_margin"]))
    assert max(gaps) < 0.25, (flag, gaps)
    print(f"flag {'on ' if flag else 'off'}: batched vs single, max gap {max(gaps):.4f}, "
          f"share exactly equal {np.mean(np.array(gaps) == 0):.2f}")
    p = frame["prompt"].iloc[0]
    base = pc.fixed_yes_margin(model, tok, dev, p)
    enc = tok(pc.format_chat(tok, p), return_tensors="pt")
    with torch.no_grad():
        hs = model(**enc, output_hidden_states=True).hidden_states
    pos = enc["input_ids"].shape[1] - 1
    same = pc.patch_margin(model, tok, dev, p, [(1, pos, hs[2][0, pos].float().numpy())])
    assert abs(same - base) < 1e-3, ("patch no-op", flag, same, base)
    zero = pc.add_vector_margin(model, tok, dev, p, [(1, pos, np.ones(64, np.float32), 0.0)])
    assert abs(zero - base) < 1e-6, ("alpha 0", flag, zero, base)
    if not flag:
        with torch.no_grad():
            lg = model(**enc, use_cache=False).logits[0, -1].float()
        assert float(lg[a_id] - lg[b_id]) == base, "flag off is not the old computation"
    print(f"flag {'on ' if flag else 'off'}: 12 prompts ok; example margin {base:+.4f}")
pc.FP32_READOUT = False
print("wrapper checks passed")
