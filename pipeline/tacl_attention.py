"""Set how much one attention head attends to a span, inside the model's own forward pass.

Used by stage 22. An attention function is registered with transformers under the name
"tacl_mass" and is selected only for the forward passes made inside `attention_mass`.
It computes attention exactly as the model's eager kernel does (key/value repetition,
scaling, Gemma-2's logit soft-cap, the causal mask, a float32 softmax) and then, for each
requested (layer, head, query position), rescales that one row of attention weights so
the span receives a chosen share of the mass:

    w[span]  <- w[span]  * target / mass_now
    w[other] <- w[other] * (1 - target) / (1 - mass_now)

The relative weights inside the span, and inside the rest, are unchanged, so the only
thing that moves is how much the head looks at the span. Every other head, query
position and layer is computed as usual. With no request active the function reproduces
eager attention, which tests/test_new_stages.py checks.
"""
from __future__ import annotations

import sys
from contextlib import contextmanager

NAME = "tacl_mass"
_REQUESTS: dict[int, list[tuple[int, int, list[int], float]]] = {}
_OBSERVED: dict[tuple[int, int, int], float] = {}


def _mass_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None,
                    softcap=None, **kwargs):
    import torch
    from torch import nn

    repeat_kv = sys.modules[type(module).__module__].repeat_kv
    if scaling is None:
        scaling = module.head_dim ** -0.5
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    w = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if softcap is not None:
        w = torch.tanh(w / softcap) * softcap
    if attention_mask is not None:
        w = w + attention_mask[:, :, :, : key_states.shape[-2]]
    w = nn.functional.softmax(w, dim=-1, dtype=torch.float32)
    if _REQUESTS.get(module.layer_idx) and w.shape[0] != 1:
        raise ValueError("attention_mass works on one prompt at a time (batch size 1)")
    for head, q, span, target in _REQUESTS.get(module.layer_idx, []):
        if q >= w.shape[2]:
            continue
        row = w[:, head, q, :]
        inside = torch.zeros_like(row, dtype=torch.bool)
        inside[:, span] = True
        now = row[inside].sum()
        _OBSERVED[(module.layer_idx, head, q)] = float(now)
        if target is None:
            continue
        now = now.clamp(1e-8, 1 - 1e-8)
        scale = torch.where(inside, target / now, (1 - target) / (1 - now))
        w[:, head, q, :] = row * scale
    w = w.to(query.dtype)
    w = nn.functional.dropout(w, p=dropout, training=module.training)
    out = torch.matmul(w, value_states).transpose(1, 2).contiguous()
    return out, w


def _register() -> None:
    from transformers import modeling_utils
    funcs = modeling_utils.ALL_ATTENTION_FUNCTIONS
    if NAME not in funcs:
        try:
            funcs[NAME] = _mass_attention
        except TypeError:                       # newer versions: AttentionInterface
            funcs.register(NAME, _mass_attention)


@contextmanager
def attention_mass(model, requests: list[tuple[int, int, int, list[int], float | None]]):
    """requests: (layer, head, query_position, span_token_indices, target_mass or None).

    A target of None changes nothing and only records the current mass, readable from
    observed_mass() afterwards.
    """
    _register()
    _REQUESTS.clear()
    _OBSERVED.clear()
    for layer, head, q, span, target in requests:
        _REQUESTS.setdefault(int(layer), []).append((int(head), int(q), list(span), target))
    previous = model.config._attn_implementation
    model.config._attn_implementation = NAME
    try:
        yield
    finally:
        model.config._attn_implementation = previous
        _REQUESTS.clear()


def observed_mass() -> dict[tuple[int, int, int], float]:
    return dict(_OBSERVED)
