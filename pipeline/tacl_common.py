"""Shared plumbing for stages 18-21, so they select items and read states exactly as 04 does.

Stage files whose names start with a digit cannot be imported normally; load_stage loads
one by path, which keeps a single definition of the causal gate (04's stable_candidates)
and of the head hooks (06) instead of copies that could drift.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
POSITIONS = ["E1", "E2", "Q", "READOUT"]


def load_stage(filename: str):
    spec = importlib.util.spec_from_file_location(filename.replace(".py", "").lstrip("0123456789_"),
                                                  HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def add_selection_args(parser) -> None:
    """The item-selection flags of 04_run_causal_patching.py, same names and defaults."""
    parser.add_argument("--contexts", nargs="+", default=["mr", "en"])
    parser.add_argument("--splits", nargs="+", default=None,
                        choices=["train", "validation", "test"],
                        help="restrict to these splits; 'train validation' for selection, "
                             "'test' for the single evaluation pass")
    parser.add_argument("--max-facts-per-context", type=int, default=60)
    parser.add_argument("--gate", choices=["accuracy", "margin", "either"], default="accuracy")
    parser.add_argument("--gate-polarity", choices=["positive", "negative"], default="positive")
    parser.add_argument("--margin-gap", type=float, default=4.0)


def gated_items(run_dir: Path, corpus: pd.DataFrame, args) -> pd.DataFrame:
    """Gated (context, fact_id, split) rows, selected and ordered as stage 04 selects them."""
    stage04 = load_stage("04_run_causal_patching.py")
    behavior = pd.read_csv(run_dir / "tables" / "behavior.csv")
    cand = stage04.stable_candidates(behavior, corpus, gate=args.gate,
                                     polarity=args.gate_polarity, margin_gap=args.margin_gap)
    sel = cand.loc[(cand["stable"] == 1) & cand["context"].isin(args.contexts)].copy()
    sel["fact_id"] = sel["fact_id"].astype(str)
    if args.splits:
        sel = sel.loc[sel["split"].isin(args.splits)]
    sel = (sel.sort_values(["context", "split", "fact_id"])
              .groupby("context", group_keys=False).head(args.max_facts_per_context))
    print("gated items by context and split: "
          + str(sel.groupby(["context", "split"]).fact_id.nunique().to_dict()))
    return sel[["context", "fact_id", "split"]].reset_index(drop=True)


def load_states(run_dir: Path):
    """Pair states [rows, layers, 4 positions, d] and an index (fact, ctx, cond, truth)->row."""
    meta = pd.read_csv(run_dir / "states" / "pair_state_metadata.csv", dtype={"fact_id": str})
    states = np.load(run_dir / "states" / "pair_states.npy", mmap_mode="r")
    index = {(str(r.fact_id), r.context, r.condition, int(r.truth)): int(r.state_row)
             for r in meta.itertuples()}
    margin = dict(zip(meta.state_row.astype(int), meta.yes_minus_no_margin.astype(float)))
    return meta, states, index, margin


def e2_state(states, row: int, layer: int) -> np.ndarray:
    return np.asarray(states[row, layer, POSITIONS.index("E2")], dtype=np.float32)


def parse_layers(spec: str, n_layers: int) -> list[int]:
    """'15-17' or '8,12,16' or '8-20' -> sorted layer list inside the model."""
    out = set()
    for part in spec.split(","):
        if "-" in part:
            lo, hi = map(int, part.split("-"))
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    bad = sorted(l for l in out if not 0 <= l < n_layers)
    if bad:
        raise SystemExit(f"layers {bad} are outside this model's 0..{n_layers - 1}")
    return sorted(out)


def name_token_spans(tokenizer, prompt: str, a_text: str, b_text: str) -> dict[str, list[int]]:
    """Token indices of each name plus its closing bracket, located as stage 02 locates E1/E2."""
    from pipeline_common import MAX_LENGTH, format_chat

    formatted = format_chat(tokenizer, prompt)
    enc = tokenizer(formatted, return_tensors="pt", return_offsets_mapping=True,
                    truncation=True, max_length=MAX_LENGTH)
    offsets = enc["offset_mapping"][0].tolist()
    a0 = formatted.find(a_text)
    a1 = formatted.find("]", a0 + len(a_text))
    b0 = formatted.find(b_text, a1 + 1)
    b1 = formatted.find("]", b0 + len(b_text))
    if min(a0, a1, b0, b1) < 0:
        raise ValueError("could not locate both names in the formatted prompt")

    def covering(lo: int, hi: int) -> list[int]:
        return [i for i, (s, e) in enumerate(offsets) if e > s and s <= hi and e > lo]
    return {"E1": covering(a0, a1), "E2": covering(b0, b1)}


def write_rows(path: Path, rows: list[dict], first: bool) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(path, mode="w" if first else "a", header=first, index=False)


def fp32_readout_margin(model, input_ids, a_id: int, b_id: int) -> float:
    """logit(A) - logit(B) at the last position, with the final norm and the two unembedding
    rows computed in float32.

    In bfloat16 the logits (magnitude 10--20) have a resolution of 0.0625--0.125, so every
    margin sits on that grid and small effects round to exactly 0. The residual stream up to
    the final norm is the model's own; only the readout is lifted to float32. RMSNorm as in
    Qwen2, Llama and Mistral (weight * x / rms); Gemma's (1 + weight) form is handled too.
    """
    import torch

    norm = model.model.norm
    captured = {}
    handle = norm.register_forward_hook(lambda m, i, o: captured.__setitem__("x", i[0][0, -1]))
    try:
        with torch.inference_mode():
            model.model(input_ids=input_ids, use_cache=False)
    finally:
        handle.remove()
    with torch.no_grad():
        x = captured["x"].float()
        eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
        w = norm.weight.float()
        if "gemma" in type(norm).__name__.lower():
            w = 1.0 + w
        h = x * torch.rsqrt(x.pow(2).mean() + eps) * w
        rows = model.get_output_embeddings().weight[[a_id, b_id]].float()
        logits = rows @ h
        if getattr(model.config, "final_logit_softcapping", None):
            cap = model.config.final_logit_softcapping
            logits = torch.tanh(logits / cap) * cap
    return float(logits[0] - logits[1])


def fp32_yes_margin(model, tokenizer, device, prompt: str) -> float:
    """fixed_yes_margin with the readout in float32 (fp32_readout_margin)."""
    from pipeline_common import MAX_LENGTH, format_chat, label_token_ids

    a_id, b_id = label_token_ids(tokenizer)
    enc = tokenizer(format_chat(tokenizer, prompt), return_tensors="pt", truncation=True,
                    max_length=MAX_LENGTH).to(device)
    return fp32_readout_margin(model, enc["input_ids"], a_id, b_id)
