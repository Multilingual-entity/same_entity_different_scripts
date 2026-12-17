"""Is the Dev--Dev failure where the handover heads look? (attention-mass intervention)

Stage 19 found that a few layer-18 heads, chiefly head 15 and head 4, carry the second
entity's evidence to the answer, and that head 15 attends to the second name far less
from the readout in Dev--Dev (0.29 of its attention, Marathi prompts) than in Lat--Lat
(0.83). That is an observation. This stage tests it causally: it changes only how much a
head attends to the second name, inside the forward pass (pipeline/tacl_attention.py),
and measures the answer margin. The values the head reads are left as they are, so a
gain cannot come from importing Latin information; it can only come from looking more.

For each gated item, both answers, at --layer and --query (default 18, READOUT):

  donor        each head in --heads gets the attention share on E2 that the same head
               has in the item's other-script run (Lat--Lat for a Dev--Dev target);
               alone, and all --heads together
  fixed        the share is set to each value in --fixed-masses
  wrong span   the donor's E2 share is put on E1 instead (looking more, at the wrong name)
  control      the same donor-share intervention on --control-heads, heads whose patch
               effect was about zero in stage 19

With --apply-to LATLAT the donor share comes from Dev--Dev, which LOWERS head 15's
attention in the working run: the necessity direction. A causal account predicts that
raising the share in Dev--Dev raises SAME margins without raising DIFFERENT ones, and
that lowering it in Lat--Lat lowers them.

    python 22_attention_mass.py --run-dir results/qwen_mr --model qwen --contexts mr en \
        --layer 18 --heads 15 4 --control-heads 11 12
    python 22_attention_mass.py ... --apply-to LATLAT
"""
from __future__ import annotations

import argparse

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
from tacl_attention import attention_mass, observed_mass
from tacl_common import add_selection_args, gated_items, name_token_spans, write_rows


def margin_with(model, tokenizer, device, prompt, requests):
    with attention_mass(model, requests):
        return fixed_yes_margin(model, tokenizer, device, prompt)


def masses(model, tokenizer, device, prompt, layer, heads, q, span):
    """The current attention share of each head on the span (no change made)."""
    with attention_mass(model, [(layer, h, q, span, None) for h in heads]):
        fixed_yes_margin(model, tokenizer, device, prompt)
    seen = observed_mass()
    return {h: seen[(layer, h, q)] for h in heads}


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    add_selection_args(parser)
    parser.add_argument("--layer", type=int, default=18)
    parser.add_argument("--heads", type=int, nargs="+", default=[15, 4])
    parser.add_argument("--control-heads", type=int, nargs="+", default=[11, 12])
    parser.add_argument("--query", default="READOUT", choices=["READOUT", "Q"])
    parser.add_argument("--fixed-masses", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7, 0.9])
    parser.add_argument("--apply-to", default="DEVDEV", choices=["DEVDEV", "LATLAT"])
    args = parser.parse_args()
    check_contexts(args.contexts)
    seed_everything(args.seed)
    paths = ensure_run_dirs(args.run_dir)
    tag = f"L{args.layer}_{args.query}_{args.apply_to}"
    out_path = paths["patching"] / f"attention_mass_{tag}.csv"
    done_path = paths["patching"] / f"attention_mass_{tag}.done.json"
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
    if not 0 <= args.layer < mmeta["n_layers"]:
        raise SystemExit(f"layer {args.layer} outside 0..{mmeta['n_layers'] - 1}")
    donor_cond = "LATLAT" if args.apply_to == "DEVDEV" else "DEVDEV"
    all_heads = list(dict.fromkeys(args.heads + args.control_heads))
    first = not out_path.exists()

    from tqdm.auto import tqdm
    for item in tqdm(list(items.itertuples()), desc="Attention mass"):
        key = f"{item.context}:{item.fact_id}"
        if key in done:
            continue
        fid, ctx = item.fact_id, item.context
        rows = []
        for truth in (1, 0):
            tgt = builder.make(fid, ctx, args.apply_to, truth, 0, "A")
            don = builder.make(fid, ctx, donor_cond, truth, 0, "A")
            tq = semantic_token_positions(tokenizer, tgt["prompt"], tgt["a_text"], tgt["b_text"])[args.query]
            dq = semantic_token_positions(tokenizer, don["prompt"], don["a_text"], don["b_text"])[args.query]
            tspan = name_token_spans(tokenizer, tgt["prompt"], tgt["a_text"], tgt["b_text"])
            dspan = name_token_spans(tokenizer, don["prompt"], don["a_text"], don["b_text"])
            # The unpatched margin is measured through the same attention function as
            # every intervention, so a delta is the intervention and nothing else. (The
            # model's default kernel can differ: under sdpa, transformers 4.48 skips
            # Gemma-2's attention soft-cap, which the eager computation applies.)
            base = margin_with(model, tokenizer, device, tgt["prompt"], [])
            default = fixed_yes_margin(model, tokenizer, device, tgt["prompt"])
            own = masses(model, tokenizer, device, tgt["prompt"], args.layer, all_heads, tq, tspan["E2"])
            donor = masses(model, tokenizer, device, don["prompt"], args.layer, all_heads, dq, dspan["E2"])

            def record(kind, heads, span_name, target, patched):
                rows.append(dict(
                    fact_id=fid, context=ctx, split=item.split, truth=truth,
                    apply_to=args.apply_to, layer=args.layer, query=args.query, kind=kind,
                    heads="+".join(map(str, heads)), span=span_name,
                    target_mass=target, own_mass=";".join(f"{own[h]:.4f}" for h in heads),
                    donor_mass=";".join(f"{donor[h]:.4f}" for h in heads),
                    baseline_margin=base, default_kernel_margin=default,
                    patched_margin=patched, delta_margin=patched - base))

            sets = [[h] for h in all_heads] + ([args.heads] if len(args.heads) > 1 else [])
            for heads in sets:
                kind = "control" if set(heads) <= set(args.control_heads) else "donor"
                req = [(args.layer, h, tq, tspan["E2"], donor[h]) for h in heads]
                record(kind, heads, "E2", "donor", margin_with(model, tokenizer, device, tgt["prompt"], req))
            for h in args.heads:
                req = [(args.layer, h, tq, tspan["E1"], donor[h])]
                record("wrong_span", [h], "E1", "donor_E2_share",
                       margin_with(model, tokenizer, device, tgt["prompt"], req))
                for m in args.fixed_masses:
                    req = [(args.layer, h, tq, tspan["E2"], m)]
                    record("fixed", [h], "E2", m, margin_with(model, tokenizer, device, tgt["prompt"], req))
        write_rows(out_path, rows, first)
        first = False
        done.add(key)
        write_json(done_path, {"completed": sorted(done)})
    cleanup_model(model)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
