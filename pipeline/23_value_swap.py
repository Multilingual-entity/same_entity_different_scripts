"""Does Mistral's handover run through what the heads read, or through the MLPs? (value swap)

In Qwen, stage 22 showed that raising head 15's attention share on the second name at the
handover layer raises SAME margins. In Mistral-Small-24B the same test is null on Marathi
prompts (layer 21 head 10, layer 20 heads 6 and 30), and the all-heads attention patch is
only 34--50% of the residual patch. Two accounts remain: the heads look enough but read
the wrong thing (values), or the rest of the handover runs outside attention (MLPs). This
stage separates them on the same items, at the readout, for each layer in --layer-heads:

  resid      the layer's output at the readout, copied from the item's Lat--Lat run
  attn_out   the attention block's output at the readout (all heads, after o_proj)
  mlp_out    the MLP block's output at the readout
  per head, and for all heads of the layer together (pipeline/tacl_values.py):
    content  keep the Dev--Dev attention share on E2, read the Lat--Lat E2 content
    mass     the Lat--Lat share on E2, the Dev--Dev content (stage 22's test)
    both     both from Lat--Lat
    full     the head's whole Lat--Lat output (per head only)

With --spans the head swaps act on other parts of the prompt instead of (or as well as) E2:
E1, PRE (before E1), MID (between the names), POST (after E2 up to the readout), Q (the question
mark alone) and ALL (every position; "both" on ALL equals "full", a check). The first E2 run
showed that the handover heads' full Lat--Lat output carries a large effect but swapping what they
read from E2 carries almost none; the span run locates where it comes from.

Prediction if the handover runs through values: content gives a SAME gain where mass
gives none, and content plus mass approaches both. If it runs through the MLPs: mlp_out
carries what attn_out leaves of resid, and the head-level swaps stay small. Every margin,
the baseline included, is computed through the same attention function.

    python 23_value_swap.py --run-dir results/mistral24_either --model mistral24 \
        --contexts mr en --gate either --max-facts-per-context 200 \
        --layer-heads 20:6,30 21:10
    python 23_value_swap.py ... --layer-heads 19:6 20:6,30 21:10 --spans E1 PRE MID POST Q ALL         --span-modes both content --no-all-heads --skip-sites
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager

from pipeline_common import (
    PromptBuilder,
    add_common_args,
    check_contexts,
    cleanup_model,
    ensure_run_dirs,
    fixed_yes_margin,
    load_model_and_tokenizer,
    load_prepared_data,
    read_json,
    seed_everything,
    semantic_token_positions,
    write_json,
)
from tacl_common import add_selection_args, fp32_yes_margin, gated_items, name_token_spans, write_rows
from tacl_values import recorded, value_swap

SITES = ("resid", "attn_out", "mlp_out")
SPANS = ("E2", "E1", "PRE", "MID", "POST", "POSTX", "READ", "Q", "ALL")


def prompt_spans(tokenizer, rec: dict, q: int) -> dict[str, list[int]]:
    """Token spans of one prompt, up to and including the query position q:
    PRE before the first name, E1 and E2 the names with their closing brackets (as stage 22),
    MID between them, POST after E2 up to q (the question mark and the answer cue, q
    included), POSTX the same without q, READ the query position q alone (its own value,
    computed from the residual stream at q), Q the question-mark token alone, ALL every
    position <= q. PRE + E1 + MID + E2 + POSTX + READ partitions ALL."""
    names = name_token_spans(tokenizer, rec["prompt"], rec["a_text"], rec["b_text"])
    e1, e2 = names["E1"], names["E2"]
    qm = semantic_token_positions(tokenizer, rec["prompt"], rec["a_text"], rec["b_text"])["Q"]
    return {"E1": e1, "E2": e2, "PRE": list(range(0, min(e1))),
            "MID": list(range(max(e1) + 1, min(e2))), "POST": list(range(max(e2) + 1, q + 1)),
            "POSTX": list(range(max(e2) + 1, q)), "READ": [q],
            "Q": [qm], "ALL": list(range(0, q + 1))}


def parse_layer_heads(specs: list[str]) -> dict[int, list[int]]:
    out = {}
    for spec in specs:
        layer, _, heads = spec.partition(":")
        out[int(layer)] = [int(h) for h in heads.split(",") if h]
    return out


def site_module(model, layer: int, site: str):
    block = model.model.layers[layer]
    return {"resid": block, "attn_out": block.self_attn, "mlp_out": block.mlp}[site]


@contextmanager
def site_hooks(model, record: dict | None, patch: dict | None):
    """record: {(layer, site): position} -> fills record_out[(layer, site)] with the vector.
    patch: {(layer, site): (position, vector)} -> replaces the output at that position."""
    handles, captured = [], {}

    def make(key, pos, vec):
        def hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if vec is None:
                captured[key] = hidden[0, pos].detach().clone()
                return None
            hidden = hidden.clone()
            hidden[0, pos] = vec.to(hidden.dtype)
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden
        return hook

    for key, pos in (record or {}).items():
        handles.append(site_module(model, *key).register_forward_hook(make(key, pos, None)))
    for key, (pos, vec) in (patch or {}).items():
        handles.append(site_module(model, *key).register_forward_hook(make(key, pos, vec)))
    try:
        yield captured
    finally:
        for h in handles:
            h.remove()


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    add_selection_args(parser)
    parser.add_argument("--layer-heads", nargs="+", default=["20:6,30", "21:10"],
                        help="layer:head,head ... ; 'L:' tests the layer's sites and all heads only")
    parser.add_argument("--query", default="READOUT", choices=["READOUT", "Q"])
    parser.add_argument("--spans", nargs="+", default=["E2"], choices=SPANS,
                        help="spans the head swaps act on (see prompt_spans)")
    parser.add_argument("--span-modes", nargs="+", default=["content", "mass", "both"],
                        choices=["content", "mass", "both"])
    parser.add_argument("--no-all-heads", action="store_true",
                        help="skip the all-heads swaps (named heads only)")
    parser.add_argument("--fp32-readout", action="store_true",
                        help="score every margin with the final norm and unembedding in float32 "
                             "(tacl_common.fp32_readout_margin); bf16 margins sit on a 0.0625-0.125 grid")
    parser.add_argument("--skip-sites", action="store_true",
                        help="skip resid / attn_out / mlp_out and the full-head patches")
    args = parser.parse_args()
    check_contexts(args.contexts)
    seed_everything(args.seed)
    paths = ensure_run_dirs(args.run_dir)
    plan = parse_layer_heads(args.layer_heads)
    tag = "_".join(f"L{l}" for l in sorted(plan)) + f"_{args.query}"
    if args.spans != ["E2"]:
        tag += "_spans_" + "-".join(args.spans)
    if args.fp32_readout:
        tag += "_fp32"
    score = fp32_yes_margin if args.fp32_readout else fixed_yes_margin
    out_path = paths["patching"] / f"value_swap_{tag}.csv"
    done_path = paths["patching"] / f"value_swap_{tag}.done.json"
    if args.force:
        for p in (out_path, done_path):
            if p.exists():
                p.unlink()
    done = set(read_json(done_path).get("completed", [])) if done_path.exists() else set()

    corpus, negatives = load_prepared_data(args.run_dir)
    corpus["fact_id"] = corpus["fact_id"].astype(str)
    items = gated_items(args.run_dir, corpus, args)
    if items.empty:
        print("no gated items; nothing to do")
        return
    builder = PromptBuilder(corpus, negatives)
    model, tokenizer, device, _, mmeta = load_model_and_tokenizer(args.model, args.batch_size)
    n_heads = model.config.num_attention_heads
    for layer, heads in plan.items():
        if not 0 <= layer < mmeta["n_layers"] or any(not 0 <= h < n_heads for h in heads):
            raise SystemExit(f"layer {layer} or heads {heads} outside this model")
    rec_heads = {l: (list(range(n_heads)) if not args.no_all_heads else hs) for l, hs in plan.items()}
    first = not out_path.exists()

    def run(prompt, requests, record=None, patch=None):
        with value_swap(model, requests), site_hooks(model, record, patch) as cap:
            margin = score(model, tokenizer, device, prompt)
        return margin, cap

    from tqdm.auto import tqdm
    for item in tqdm(list(items.itertuples()), desc="Value swap"):
        key = f"{item.context}:{item.fact_id}"
        if key in done:
            continue
        fid, ctx = item.fact_id, item.context
        rows = []
        for truth in (1, 0):
            tgt = builder.make(fid, ctx, "DEVDEV", truth, 0, "A")
            don = builder.make(fid, ctx, "LATLAT", truth, 0, "A")
            tq = semantic_token_positions(tokenizer, tgt["prompt"], tgt["a_text"], tgt["b_text"])[args.query]
            dq = semantic_token_positions(tokenizer, don["prompt"], don["a_text"], don["b_text"])[args.query]
            tsp = prompt_spans(tokenizer, tgt, tq)
            dsp = prompt_spans(tokenizer, don, dq)

            def rec_all(prompt, q, sp):
                req = [(l, h, q, sp[name], "record", None, name)
                       for l in plan for h in rec_heads[l] for name in args.spans]
                sites = None if args.skip_sites else {(l, s): q for l in plan for s in SITES}
                margin, cap = run(prompt, req, record=sites)
                return margin, recorded(), cap

            base, own, _ = rec_all(tgt["prompt"], tq, tsp)
            donor_margin, donor, donor_sites = rec_all(don["prompt"], dq, dsp)
            default = score(model, tokenizer, device, tgt["prompt"])

            def record_row(layer, kind, heads, span, patched):
                hs = _heads(heads, n_heads)
                mass = lambda rec: ";".join(f"{rec[(layer, h, span)][2]:.4f}" for h in hs) if span else ""
                rows.append(dict(
                    fact_id=fid, context=ctx, split=item.split, truth=truth, layer=layer,
                    query=args.query, kind=kind, heads=heads, span=span or "",
                    span_tokens_target=len(tsp[span]) if span else "",
                    span_tokens_donor=len(dsp[span]) if span else "",
                    own_mass=mass(own), donor_mass=mass(donor),
                    baseline_margin=base, donor_margin=donor_margin,
                    default_kernel_margin=default, patched_margin=patched,
                    delta_margin=patched - base))

            for layer, heads in plan.items():
                if not args.skip_sites:
                    for site in SITES:
                        m, _ = run(tgt["prompt"], [], patch={(layer, site): (tq, donor_sites[(layer, site)])})
                        record_row(layer, site, "all", None, m)
                sets = [[h] for h in heads] + ([] if args.no_all_heads else [list(range(n_heads))])
                for span in args.spans:
                    for mode in args.span_modes:
                        for hs in sets:
                            req = [(layer, h, tq, tsp[span], mode, donor[(layer, h, span)]) for h in hs]
                            m, _ = run(tgt["prompt"], req)
                            record_row(layer, mode, "all" if len(hs) == n_heads else str(hs[0]), span, m)
                if not args.skip_sites:
                    for h in heads:
                        rec = donor[(layer, h, args.spans[0])]
                        m, _ = run(tgt["prompt"], [(layer, h, tq, tsp[args.spans[0]], "full", rec)])
                        record_row(layer, "full", str(h), None, m)
        write_rows(out_path, rows, first)
        first = False
        done.add(key)
        write_json(done_path, {"completed": sorted(done)})
    cleanup_model(model)
    print(f"wrote {out_path}")


def _heads(spec: str, n_heads: int) -> list[int]:
    return list(range(n_heads)) if spec == "all" else [int(spec)]


if __name__ == "__main__":
    main()
