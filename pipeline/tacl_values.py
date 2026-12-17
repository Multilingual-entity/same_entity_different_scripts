"""Swap what one attention head reads from a span, or how much it reads, inside the forward pass.

Used by stage 23. An attention function registered with transformers as "tacl_values"
computes attention exactly as the eager kernel does (as tacl_attention.py does) and then,
for a requested (layer, head, query position, span), splits that head's output at the
query, before o_proj, into what comes from the span and the rest:

    o = c + r,   c = sum_{j in S} w_j v_j,   m = sum_{j in S} w_j,   mu = c / m

In record mode it stores (o, c, m). In apply mode it rebuilds the output from the
target's own (r, m, mu) and a donor's recorded (o', m', mu'):

    content   r + m mu'                          what the head reads from S is the donor's;
                                                 how much it reads stays the target's
    mass      r (1 - m') / (1 - m) + m' mu       how much is the donor's; what is read stays
                                                 the target's (stage 22's intervention, which
                                                 rescales the weights, gives exactly this)
    both      r (1 - m') / (1 - m) + m' mu'
    full      o'                                 the donor head's whole output (stage 19's
                                                 single-head patch)

The rest r is the target's own in every mode, so content and mass split what the span
contributes. Every other head, query position and layer is computed as usual. With no
request active the function reproduces eager attention (tests/test_value_swap.py).
"""
from __future__ import annotations

import sys
from contextlib import contextmanager

NAME = "tacl_values"
MODES = ("record", "content", "mass", "both", "full")
_REQUESTS: dict[int, list[tuple]] = {}
_RECORDED: dict[tuple[int, int], tuple] = {}


def _values_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None,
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
    requests = _REQUESTS.get(module.layer_idx, [])
    if requests and w.shape[0] != 1:
        raise ValueError("value_swap works on one prompt at a time (batch size 1)")
    w_low = w.to(query.dtype)
    w_low = nn.functional.dropout(w_low, p=dropout, training=module.training)
    out = torch.matmul(w_low, value_states)                       # [B, H, q, D]
    for head, q, span, mode, donor, tag in requests:
        if q >= w.shape[2]:
            continue
        row = w[0, head, q, :]
        vs = value_states[0, head].float()
        idx = torch.as_tensor(span, device=row.device)
        m = row[idx].sum()
        c = (row[idx, None] * vs[idx]).sum(0)
        o = row @ vs
        if mode == "record":
            key = (module.layer_idx, head) if tag is None else (module.layer_idx, head, tag)
            _RECORDED[key] = (o.detach().cpu(), c.detach().cpu(), float(m))
            continue
        d_o, d_c, d_m = (t.to(row.device) if hasattr(t, "to") else t for t in donor)
        r = o - c
        mu = c / m.clamp_min(1e-8)
        d_mu = d_c / max(d_m, 1e-8)
        keep = (1 - d_m) / (1 - m).clamp_min(1e-8)
        if mode == "content":
            new = r + m * d_mu
        elif mode == "mass":
            new = r * keep + d_m * mu
        elif mode == "both":
            new = r * keep + d_m * d_mu
        elif mode == "full":
            new = d_o
        else:
            raise ValueError(f"unknown mode {mode}")
        out[0, head, q, :] = new.to(out.dtype)
    return out.transpose(1, 2).contiguous(), w_low


def _register() -> None:
    from transformers import modeling_utils
    funcs = modeling_utils.ALL_ATTENTION_FUNCTIONS
    if NAME not in funcs:
        try:
            funcs[NAME] = _values_attention
        except TypeError:                       # newer versions: AttentionInterface
            funcs.register(NAME, _values_attention)


@contextmanager
def value_swap(model, requests: list[tuple]):
    """requests: (layer, head, query_position, span_token_indices, mode, donor or None[, tag]).

    mode "record" changes nothing and stores (o, c, m) for that head, readable from
    recorded() afterwards under (layer, head), or (layer, head, tag) when a tag is given, so
    one pass can record several spans; the other modes take donor = such a record.
    """
    _register()
    _REQUESTS.clear()
    if any(r[4] == "record" for r in requests):
        _RECORDED.clear()
    for layer, head, q, span, mode, donor, *tag in requests:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode}")
        _REQUESTS.setdefault(int(layer), []).append(
            (int(head), int(q), list(span), mode, donor, tag[0] if tag else None))
    previous = model.config._attn_implementation
    model.config._attn_implementation = NAME
    try:
        yield
    finally:
        model.config._attn_implementation = previous
        _REQUESTS.clear()


def recorded() -> dict[tuple[int, int], tuple]:
    return dict(_RECORDED)
