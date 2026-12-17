"""CPU checks for pipeline/tacl_values.py and the site hooks of 23_value_swap.py.

On tiny random Mistral and Qwen2 models, in float32:
  1. recording changes nothing: logits equal the eager kernel's
  2. with the target's own record as donor, content, mass, both and full leave the logits
     unchanged (each rebuilds o exactly)
  3. mass with a donor equals stage 22's attention_mass with the donor's share
  4. content with a donor moves the logits (the swap is live)
  5. a site hook patching a block's own output leaves the logits unchanged

    CUDA_VISIBLE_DEVICES= python tests/test_value_swap.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from tacl_attention import attention_mass, observed_mass  # noqa: E402
from tacl_common import load_stage  # noqa: E402
from tacl_values import recorded, value_swap  # noqa: E402

LAYER, HEAD, Q = 1, 3, 9
SPAN = [4, 5, 6]


def tiny(kind: str):
    from transformers import MistralConfig, MistralForCausalLM, Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    common = dict(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                  num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=64,
                  attn_implementation="eager")
    if kind == "mistral":
        model = MistralForCausalLM(MistralConfig(**common, head_dim=8))
    else:
        model = Qwen2ForCausalLM(Qwen2Config(**common))
    for p in model.parameters():
        p.data.mul_(4.0)                      # large weights, so swaps visibly move logits
    return model.eval()


def logits(model, ids, requests=()):
    with torch.no_grad():
        if requests:
            with value_swap(model, list(requests)):
                return model(input_ids=ids, use_cache=False).logits[0, -1]
        return model(input_ids=ids, use_cache=False).logits[0, -1]


def record(model, ids, q, span):
    with torch.no_grad(), value_swap(model, [(LAYER, HEAD, q, span, "record", None)]):
        out = model(input_ids=ids, use_cache=False).logits[0, -1]
    return out, recorded()[(LAYER, HEAD)]


def check(kind: str) -> None:
    model = tiny(kind)
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 64, (1, 12), generator=g)
    donor_ids = torch.randint(0, 64, (1, 14), generator=g)
    eager = logits(model, ids)

    out, own = record(model, ids, Q, SPAN)
    assert torch.allclose(out, eager, atol=1e-5), f"{kind}: recording changed the logits"
    for mode in ("content", "mass", "both", "full"):
        got = logits(model, ids, [(LAYER, HEAD, Q, SPAN, mode, own)])
        assert torch.allclose(got, eager, atol=1e-4), f"{kind}: {mode} with own donor moved logits"

    d_span = [5, 6, 7, 8]
    _, donor = record(model, donor_ids, 11, d_span)
    with torch.no_grad(), attention_mass(model, [(LAYER, HEAD, Q, SPAN, donor[2])]):
        ref = model(input_ids=ids, use_cache=False).logits[0, -1]
    got = logits(model, ids, [(LAYER, HEAD, Q, SPAN, "mass", donor)])
    assert torch.allclose(got, ref, atol=1e-4), f"{kind}: mass differs from attention_mass"
    moved = logits(model, ids, [(LAYER, HEAD, Q, SPAN, "content", donor)])
    assert (moved - eager).abs().max() > 1e-3, f"{kind}: content swap did not move logits"

    # tagged records keep spans apart, and "both" over every position equals "full"
    every = list(range(Q + 1))
    with torch.no_grad(), value_swap(model, [(LAYER, HEAD, 11, d_span, "record", None, "E2"),
                                             (LAYER, HEAD, 11, list(range(12)), "record", None, "ALL")]):
        model(input_ids=donor_ids, use_cache=False)
    tagged = recorded()
    assert abs(tagged[(LAYER, HEAD, "E2")][2] - donor[2]) < 1e-6, f"{kind}: tagged record differs"
    assert abs(tagged[(LAYER, HEAD, "ALL")][2] - 1.0) < 1e-5, f"{kind}: ALL span mass is not 1"
    full = logits(model, ids, [(LAYER, HEAD, Q, SPAN, "full", donor)])
    both_all = logits(model, ids, [(LAYER, HEAD, Q, every, "both", tagged[(LAYER, HEAD, "ALL")])])
    assert torch.allclose(full, both_all, atol=1e-4), f"{kind}: both on ALL differs from full"

    s23 = load_stage("23_value_swap.py")
    for site in s23.SITES:
        with torch.no_grad(), s23.site_hooks(model, {(LAYER, site): Q}, None) as cap:
            model(input_ids=ids, use_cache=False)
        vec = cap[(LAYER, site)]
        with torch.no_grad(), s23.site_hooks(model, None, {(LAYER, site): (Q, vec)}):
            got = model(input_ids=ids, use_cache=False).logits[0, -1]
        assert torch.allclose(got, eager, atol=1e-5), f"{kind}: {site} self-patch moved logits"
        with torch.no_grad(), s23.site_hooks(model, None, {(LAYER, site): (Q, vec * 0 + 3.0)}):
            got = model(input_ids=ids, use_cache=False).logits[0, -1]
        assert (got - eager).abs().max() > 1e-4, f"{kind}: {site} patch is not live"
    # float32 readout: equals the model's own logits in a float32 model, and in bfloat16 it
    # leaves the 0.125 grid while staying within one grid step of the bf16 margin
    from tacl_common import fp32_readout_margin
    m32 = fp32_readout_margin(model, ids, 3, 7)
    assert abs(m32 - float(eager[3] - eager[7])) < 1e-3, f"{kind}: fp32 readout differs in fp32"
    bf = tiny(kind).to(torch.bfloat16)
    with torch.no_grad():
        lb = bf(input_ids=ids, use_cache=False).logits[0, -1].float()
    mb, m32b = float(lb[3] - lb[7]), fp32_readout_margin(bf, ids, 3, 7)
    assert abs(m32b - mb) <= 0.5 + 1e-6, f"{kind}: fp32 readout far from bf16 margin ({m32b} vs {mb})"
    print(f"  {kind}: bf16 margin {mb:+.4f}, fp32 readout {m32b:+.4f}")
    print(f"  {kind}: record, own-donor identity (4 modes), mass = attention_mass, "
          f"content live, tagged spans, both(ALL) = full, site hooks (3): ok")


if __name__ == "__main__":
    for kind in ("mistral", "qwen"):
        check(kind)
    print("all value-swap checks passed")
