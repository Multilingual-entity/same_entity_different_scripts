"""CPU smoke test of stage 25 on a tiny random Qwen2 model with the real tokenizer.

Run from a folder holding pipeline_common.py, 07_run_recovery.py, 14_failure_mediator.py and
25_matched_meandiff.py:
    CUDA_VISIBLE_DEVICES= python tests/test_matched_meandiff.py <source run> <scratch out dir>
Checks: the item list equals stage 14's gated[:60] (31 for Marathi in the Qwen run); vectors
are unit length at E2 in the band and zero elsewhere; alpha 0 gives the unmodified margin;
outputs have stage 07's columns.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path.cwd()))
import pipeline_common as pc  # noqa: E402

src, out = Path(sys.argv[1]), Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("s25", Path.cwd() / "25_matched_meandiff.py")
s25 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s25)

tok = pc.load_tokenizer_only("qwen")
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402
torch.manual_seed(0)
cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=96,
                  num_hidden_layers=28, num_attention_heads=8, num_key_value_heads=2,
                  max_position_embeddings=1024)
model = Qwen2ForCausalLM(cfg).to(torch.bfloat16).eval()
s25.load_model = lambda key, bs=None: (model, tok, torch.device("cpu"), 4, {"n_layers": 28})
# the source run's state cache holds the real model's 3584-d states; the tiny model must
# capture its own, so the cache is switched off here (the real run uses it, as stage 07 did)
_Orig = s25.stage14.StateSource


class LiveOnly(_Orig):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.cached, self.index = None, {}


s25.stage14.StateSource = LiveOnly

sys.argv = ["25", "--run-dir", str(out), "--source-run", str(src), "--contexts", "mr",
            "--tuning-facts", "2", "--alphas", "0", "1", "--max-test-facts", "1"]
s25.main()

R = out / "recovery"
cand = pd.read_csv(src / "patching" / "causal_candidates.csv")
want = [f for f, _ in s25.stage14.behavioural_groups(cand, "mr", "train")["gated"][:60]]
items = pd.read_csv(R / "matched_meandiff_items.csv")
assert items.fact_id.tolist() == want, "items differ from the Jacobian run's"
print(f"items: {len(want)} gated train items, identical to stage 14's list")

z = np.load(R / "matched_meandiff_vectors.npz")
for k in z.files:
    v = z[k].astype(np.float32)
    n = np.linalg.norm(v[:, 1], axis=-1)
    assert np.allclose(n[12:18], 1, atol=1e-2) and np.all(n[:12] == 0) and np.all(n[18:] == 0), (k, n)
    assert np.all(v[:, [0, 2, 3]] == 0), k
print("vectors: unit length at E2, layers 12-17 only")

tune = pd.read_csv(R / "vector_tuning_validation.csv")
corpus, neg = pc.load_prepared_data(src)
b = pc.PromptBuilder(corpus, neg)
r = tune[tune.alpha == 0].iloc[0]
rec = b.make(str(r.fact_id), "mr", "DEVDEV", int(r.truth), 0, r.yes_letter)
base = pc.fixed_yes_margin(model, tok, torch.device("cpu"), rec["prompt"])
base = base if r.yes_letter == "A" else -base
assert abs(base - r.yes_minus_no_margin) < 1e-6, (base, r.yes_minus_no_margin)
print("alpha 0 reproduces the unmodified margin")

test = pd.read_csv(R / "vector_recovery_test.csv")
ref = ["fact_id", "context", "split", "truth", "paraphrase_id", "yes_letter", "vector_kind",
       "layer", "layer_window", "alpha", "yes_minus_no_margin", "correct"]
assert test.columns.tolist() == ref, test.columns.tolist()
assert len(test) == 2 * 12, len(test)
print("stage 25 CPU checks passed")
