"""CPU checks for 16_logit_attribution.py on tiny random models.

The decomposition is only useful if the components sum to the margin the model actually
produces. This builds small random Qwen2, Llama and Gemma-2 models (no download), runs
attribute_batch on a left-padded batch, and checks that the summed contributions equal
the model's own semantic margin. Gemma-2 matters most: its sandwich norm and logit
soft-cap are where an attribution written for Qwen would silently go wrong.

    PIPELINE=<folder holding pipeline_common.py and 16_logit_attribution.py> \
        python tests/test_logit_attribution.py
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import (BatchEncoding, Gemma2Config, Gemma2ForCausalLM, LlamaConfig,
                          LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM)

PIPELINE = Path(os.environ.get("PIPELINE", Path(__file__).resolve().parents[1] / "pipeline"))
sys.path.insert(0, str(PIPELINE))
spec = importlib.util.spec_from_file_location("la", PIPELINE / "16_logit_attribution.py")
la = importlib.util.module_from_spec(spec)
spec.loader.exec_module(la)

VOCAB, A_ID, B_ID = 64, 5, 6


class FakeTokenizer:
    """Token ids are character codes mod the vocabulary; left padding with id 0."""
    pad_token_id = 0

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True,
                 max_length=384):
        ids = [[3 + (ord(ch) % (VOCAB - 3)) for ch in t][:max_length] for t in texts]
        width = max(map(len, ids))
        input_ids = torch.zeros(len(ids), width, dtype=torch.long)
        mask = torch.zeros(len(ids), width, dtype=torch.long)
        for i, row in enumerate(ids):
            input_ids[i, width - len(row):] = torch.tensor(row)
            mask[i, width - len(row):] = 1
        return BatchEncoding({"input_ids": input_ids, "attention_mask": mask})


def tiny(kind: str):
    common = dict(vocab_size=VOCAB, hidden_size=32, intermediate_size=64,
                  num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                  max_position_embeddings=128)
    if kind == "qwen":
        model = Qwen2ForCausalLM(Qwen2Config(**common))
    elif kind == "llama":
        model = LlamaForCausalLM(LlamaConfig(**common))
    else:
        model = Gemma2ForCausalLM(Gemma2Config(**common, head_dim=8,
                                               final_logit_softcapping=30.0,
                                               attn_logit_softcapping=50.0,
                                               query_pre_attn_scalar=8,
                                               sliding_window=16))
        # random init leaves the norm weights at zero, i.e. gain 1; make them non-trivial
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "norm" in name:
                    p.normal_(0.0, 0.3)
    torch.manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and kind != "gemma":
                p.copy_(1.0 + 0.3 * torch.randn_like(p))
    return model.eval()


def check(kind: str, dtype=torch.float32, tol=1e-3) -> float:
    torch.manual_seed(1)
    model = tiny(kind).to(dtype)
    la.format_chat = lambda _tok, p: p              # no chat template on a fake tokenizer
    tok = FakeTokenizer()
    prompts = ["same person? [ab] [cd]", "x [abcdef] [g] ?", "short?", "a much longer prompt [q] [r] ?"]
    yes_is_a = np.array([True, False, True, False])
    _, gain, eps = la.final_norm_parts(model)
    w = model.get_output_embeddings().weight.detach().float()
    direction = (w[A_ID] - w[B_ID]) * gain
    contrib, pre, capped = la.attribute_batch(model, tok, torch.device("cpu"), prompts,
                                              yes_is_a, direction, eps, la.softcap_of(model),
                                              A_ID, B_ID)
    assert contrib.shape == (4, 1 + 2 * model.config.num_hidden_layers), contrib.shape
    err = np.abs(contrib.sum(axis=1) - pre).max()
    scale = np.abs(pre).max()
    print(f"  {kind:6} {str(dtype):15} max |sum - actual| {err:.2e}  (|margin| up to {scale:.2f})")
    assert err <= tol * max(1.0, scale), f"{kind}: reconstruction error {err}"
    if la.softcap_of(model) is None:
        # uncapped: the independently computed margin must equal the model's logits
        gap = np.abs(pre - capped).max()
        assert gap <= tol * max(1.0, scale), f"{kind}: pre-cap margin != logits ({gap})"
    else:
        # capped: the stored capped margin must be the soft-capped pre-cap logits
        assert np.all(np.abs(capped) <= 2 * la.softcap_of(model) + 1e-3)
    # The attention/MLP split. The sum telescopes whatever the split, so check the
    # attention terms on their own: the residual stream after attention is the input of
    # the pre-MLP norm (post_attention_layernorm in Qwen/Llama, pre_feedforward_layernorm
    # in Gemma-2), and attention's write is that minus the block's input.
    layers = la.get_layers(model)
    mids, ins = {}, {}
    def grab(store, layer):
        def hook(_m, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            store[layer] = h[:, -1].detach().float()
        return hook
    handles = []
    for i, block in enumerate(layers):
        pre_mlp = (block.pre_feedforward_layernorm if hasattr(block, "pre_feedforward_layernorm")
                   else block.post_attention_layernorm)
        handles.append(pre_mlp.register_forward_pre_hook(grab(mids, i), with_kwargs=True))
        handles.append(block.register_forward_pre_hook(grab(ins, i), with_kwargs=True))
    enc = tok(prompts)
    with torch.no_grad():
        model(**enc, use_cache=False)
    for h in handles:
        h.remove()
    sign = np.where(yes_is_a, 1.0, -1.0)
    for i in range(len(layers)):
        attn_write = mids[i] - ins[i]
        expected = (attn_write @ direction).numpy()
        got = contrib[:, 1 + 2 * i] / sign
        ratio = got / np.where(np.abs(expected) < 1e-9, np.nan, expected)
        # same 1/rms factor for every layer of a prompt, so the ratio is constant per row
        if i == 0:
            first_ratio = ratio
        assert np.allclose(ratio, first_ratio, rtol=1e-2 if dtype == torch.float32 else 0.2,
                           equal_nan=True), f"{kind}: attention split wrong at layer {i}"
    # the semantic sign: flipping the yes letter must flip every contribution
    flipped, pre2, _ = la.attribute_batch(model, tok, torch.device("cpu"), prompts,
                                          ~yes_is_a, direction, eps, la.softcap_of(model),
                                          A_ID, B_ID)
    assert np.allclose(flipped, -contrib, atol=1e-5) and np.allclose(pre2, -pre, atol=1e-5)
    # left padding must not change a prompt's attribution
    alone, _, _ = la.attribute_batch(model, tok, torch.device("cpu"), prompts[2:3],
                                     yes_is_a[2:3], direction, eps, la.softcap_of(model),
                                     A_ID, B_ID)
    assert np.allclose(alone[0], contrib[2], atol=1e-3 if dtype == torch.float32 else 0.5), \
        "padding changed the attribution"
    return err


def main() -> None:
    print("16_logit_attribution reconstruction checks:")
    for kind in ("qwen", "llama", "gemma"):
        check(kind, torch.float32, tol=1e-4)
    # large logits, so Gemma's soft-cap is saturated
    global tiny
    small = tiny

    def large(kind):
        model = small(kind)
        with torch.no_grad():
            model.get_output_embeddings().weight.mul_(400.0)
        return model
    tiny = large
    for kind in ("qwen", "gemma"):
        check(kind, torch.float32, tol=1e-4)
    tiny = small
    for kind in ("qwen", "gemma"):
        check(kind, torch.bfloat16, tol=5e-2)
    print("all passed")


if __name__ == "__main__":
    main()
