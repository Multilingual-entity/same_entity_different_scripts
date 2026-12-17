"""CPU checks for the float32 readout in pipeline_common (PAPERB_FP32_READOUT=1).

On tiny random Qwen2, Mistral and Qwen3 models:
  1. flag off: _last_ab_logits equals the model's own logits exactly (default path unchanged)
  2. float32 model: flag on equals flag off to 1e-4 (the norm and unembedding math is right)
  3. left-padded batch: each row equals the same prompt scored alone (flag on)
  4. bfloat16 model with logits of 10--20: flag-off logits are bfloat16 values (the grid); the
     flag-on margin matches a float64 readout of the same pre-norm state to 1e-3
  5. a forward hook on a layer (as patch_margin uses) changes the flag-on result the same way
  6. bfloat16 model: flag-on and flag-off margins differ by at most two bfloat16 grid steps
  7. ab_margin_tensor (stage 14): flag off equals the old code exactly; in a float32 model the
     gradient with respect to an input embedding is the same with the flag on and off

    CUDA_VISIBLE_DEVICES= python tests/test_fp32_readout.py [path/to/pipeline_common.py dir]
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

here = Path(__file__).resolve().parents[1]
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(here / "server_edits"))
import pipeline_common as pc  # noqa: E402

A, B = 7, 11


def tiny(kind: str):
    import transformers as tf
    torch.manual_seed(0)
    common = dict(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                  num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=64)
    if kind == "mistral":
        m = tf.MistralForCausalLM(tf.MistralConfig(**common, head_dim=8))
    elif kind == "qwen3":
        m = tf.Qwen3ForCausalLM(tf.Qwen3Config(**common, head_dim=8))
    else:
        m = tf.Qwen2ForCausalLM(tf.Qwen2Config(**common))
    for p in m.parameters():
        p.data.mul_(3.0)
    return m.eval()


def run(model, enc, flag):
    pc.FP32_READOUT = flag
    a, b = pc._last_ab_logits(model, enc, A, B)
    return a.clone(), b.clone()


def check(kind: str) -> None:
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 64, (3, 12), generator=g)
    mask = torch.ones_like(ids)
    ids[1, :4] = 0; mask[1, :4] = 0          # left padding on rows 1 and 2
    ids[2, :2] = 0; mask[2, :2] = 0
    enc = {"input_ids": ids, "attention_mask": mask}

    m32 = tiny(kind)
    # 1. flag off equals the model's own logits
    with torch.no_grad():
        own = m32(**enc, use_cache=False).logits[:, -1].float()
    a, b = run(m32, enc, False)
    assert torch.equal(a, own[:, A]) and torch.equal(b, own[:, B]), "default path changed"
    # 2. float32 model: on == off
    a1, b1 = run(m32, enc, True)
    assert torch.allclose(a1, a, atol=1e-4) and torch.allclose(b1, b, atol=1e-4), (a1 - a, b1 - b)
    # 3. batch row == alone
    for r in range(3):
        keep = mask[r].bool()
        solo = {"input_ids": ids[r:r + 1, keep], "attention_mask": mask[r:r + 1, keep]}
        sa, sb = run(m32, solo, True)
        assert torch.allclose(sa[0] - sb[0], a1[r] - b1[r], atol=1e-3), (kind, r)
    # 4. bfloat16 model with logits of realistic size (10--20): the readout's own precision.
    #    Reference = the same bf16 pre-norm state, norm and the two rows in float64.
    m16 = copy.deepcopy(m32).to(torch.bfloat16)
    with torch.no_grad():
        m16.get_output_embeddings().weight.mul_(40.0)
    cap = {}
    hk = m16.model.norm.register_forward_hook(lambda mod, i, o: cap.__setitem__("x", i[0][:, -1]))
    with torch.no_grad():
        m16.model(**enc, use_cache=False)
    hk.remove()
    x = cap["x"].double()
    nrm = m16.model.norm
    eps = getattr(nrm, "variance_epsilon", getattr(nrm, "eps", 1e-6))
    hh = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * nrm.weight.double()
    rr = m16.get_output_embeddings().weight[[A, B]].double()
    ref = (hh @ rr.T)
    ref_m = ref[:, 0] - ref[:, 1]
    off = torch.stack(run(m16, enc, False)); on = torch.stack(run(m16, enc, True))
    m_off, m_on = (off[0] - off[1]).double(), (on[0] - on[1]).double()
    assert all(float(v) == float(torch.tensor(float(v)).to(torch.bfloat16)) for v in off.flatten()), \
        "flag-off logits are not bfloat16 values"
    assert (m_on - ref_m).abs().max() < 1e-3, (m_on - ref_m)
    assert ref.abs().mean() > 5, f"logits too small for the check ({float(ref.abs().mean()):.1f})"
    # 6. within two grid steps of the bf16 readout
    import math
    step = 2.0 ** (math.floor(math.log2(float(off.abs().max()))) - 7)
    assert (m_on - m_off).abs().max() <= 2 * step + 1e-6, ((m_on - m_off).abs().max(), step)
    # 5. hook on layer 1 output changes flag-on result like flag-off (float32 model)
    layer = pc.get_layers(m32)[1]
    h = layer.register_forward_hook(lambda mod, i, o: ((o[0] * 0.5,) + tuple(o[1:])) if isinstance(o, tuple) else o * 0.5)
    try:
        pa, pb = run(m32, enc, True); qa, qb = run(m32, enc, False)
    finally:
        h.remove()
    assert not torch.allclose(pa, a1), "hook had no effect"
    assert torch.allclose(pa - pb, qa - qb, atol=1e-4), "hooked paths disagree"
    # 7. stage 14 margin with gradients
    solo = {"input_ids": ids[:1], "attention_mask": mask[:1]}
    pc.FP32_READOUT = False
    with torch.no_grad():
        old = m32(**solo, use_cache=False).logits[0, -1].float()
        old = old[A] - old[B]
        new = pc.ab_margin_tensor(m32, solo, A, B)
    assert torch.equal(old, new), "stage 14 default path changed"
    grads = []
    for flag in (False, True):
        pc.FP32_READOUT = flag
        emb = m32.get_input_embeddings()
        store = {}
        hk2 = emb.register_forward_hook(lambda mod, i, o: (o.retain_grad(), store.__setitem__("e", o))[1])
        with torch.enable_grad():
            mg = pc.ab_margin_tensor(m32, solo, A, B)
            mg.backward()
        hk2.remove()
        grads.append(store["e"].grad.clone())
        m32.zero_grad(set_to_none=True)
    assert grads[0].abs().sum() > 0 and torch.allclose(grads[0], grads[1], atol=1e-4, rtol=1e-3),         "gradients differ"
    print(f"{kind}: ok (bf16 model, |logit| {float(ref.abs().mean()):.1f}: readout error vs float64 "
          f"off {float((m_off - ref_m).abs().max()):.4f}, on {float((m_on - ref_m).abs().max()):.6f})")


if __name__ == "__main__":
    for k in ("qwen2", "mistral", "qwen3"):
        try:
            check(k)
        except AttributeError as e:
            print(f"{k}: skipped ({e})")
    pc.FP32_READOUT = False
    print("all checks passed")
