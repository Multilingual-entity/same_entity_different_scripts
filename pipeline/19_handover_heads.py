"""Which attention heads carry the second entity's evidence to the answer? (plan experiment 4)

Patching shows E2 dominating up to layer 17 and the question mark and readout taking over
at layer 18 in Qwen (tab:profile, tab:patchpeak). Something at that layer reads E2 into
the later positions. Stage 06 screened heads over a wide band and found no sparse
mechanism; this stage asks the narrower question at the handover layer only.

For each gated item (Dev--Dev target, paraphrase 0, answer key A) and each layer in
--layers (default 18), it records:

  head patches      the output of ONE head (its slice of the o_proj input) at the
                    question mark or the readout, copied from the item's own Lat--Lat run,
                    and the resulting margin change; plus all heads of the layer together
  attention         for every head, the attention weight from the question mark and the
                    readout onto each name span (name tokens plus closing bracket), in
                    the Dev--Dev and the Lat--Lat run

Prediction if a few heads route the decision: their single-head patches carry a large
share of the all-heads patch, and their attention from the readout to E2 is high, and
lower in Dev--Dev than in Lat--Lat.

Attention weights need the eager kernel; it is switched on only for the forward pass that
reads them, so margins are scored with the kernel every other stage uses.

    python 19_handover_heads.py --run-dir results/qwen_mr --model qwen --contexts mr en \
        --splits test --layers 18
"""
from __future__ import annotations

import argparse

from pipeline_common import (
    MAX_LENGTH,
    PromptBuilder,
    add_common_args,
    check_contexts,
    cleanup_model,
    ensure_run_dirs,
    fixed_yes_margin,
    format_chat,
    load_model_and_tokenizer,
    load_prepared_data,
    read_json,
    seed_everything,
    semantic_token_positions,
    write_json,
)
from tacl_common import (
    add_selection_args,
    gated_items,
    load_stage,
    name_token_spans,
    parse_layers,
    write_rows,
)

SITES = ("Q", "READOUT")


def head_dim_of(model) -> int:
    cfg = model.config
    return int(getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)


def attention_maps(model, tokenizer, device, prompt: str, layers: list[int]):
    """Attention weights [heads, query, key] at each requested layer, eager kernel."""
    import torch

    enc = tokenizer(format_chat(tokenizer, prompt), return_tensors="pt", truncation=True,
                    max_length=MAX_LENGTH).to(device)
    previous = model.config._attn_implementation
    model.config._attn_implementation = "eager"
    try:
        with torch.inference_mode():
            out = model(**enc, use_cache=False, output_attentions=True)
    finally:
        model.config._attn_implementation = previous
    maps = {layer: out.attentions[layer][0].float().cpu().numpy() for layer in layers}
    del enc, out
    return maps


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    add_selection_args(parser)
    parser.add_argument("--layers", default="18")
    parser.add_argument("--truths", type=int, nargs="+", default=[1], choices=[0, 1])
    parser.add_argument("--head-sets", nargs="+", default=[], metavar="H,H,...",
                        help="also patch these heads jointly, e.g. 15,4 15,4,18,20,13; rows "
                             "get head '15+4'. Single-head effects do not add up, so the "
                             "joint patch is what says how much a set carries")
    parser.add_argument("--only-sets", action="store_true",
                        help="skip the single-head and all-heads patches and the attention "
                             "maps; write to handover_head_sets.csv")
    args = parser.parse_args()
    head_sets = [[int(h) for h in hs.split(",")] for hs in args.head_sets]
    check_contexts(args.contexts)
    seed_everything(args.seed)
    paths = ensure_run_dirs(args.run_dir)
    patch_path = paths["patching"] / ("handover_head_sets.csv" if args.only_sets
                                      else "handover_head_patching.csv")
    attn_path = paths["patching"] / "handover_attention.csv"
    done_path = paths["patching"] / ("handover_head_sets.done.json" if args.only_sets
                                     else "handover_heads.done.json")
    if args.force:
        for p in (patch_path, attn_path, done_path):
            if p.exists():
                p.unlink()
    done = set(read_json(done_path).get("completed", [])) if done_path.exists() else set()

    stage06 = load_stage("06_run_head_patching.py")
    corpus, negatives = load_prepared_data(args.run_dir)
    corpus["fact_id"] = corpus["fact_id"].astype(str)
    items = gated_items(args.run_dir, corpus, args)
    if items.empty:
        print("no gated items; nothing to do")
        return
    builder = PromptBuilder(corpus, negatives)
    model, tokenizer, device, _, mmeta = load_model_and_tokenizer(args.model, args.batch_size)
    layers = parse_layers(args.layers, mmeta["n_layers"])
    n_heads = int(model.config.num_attention_heads)
    hdim = head_dim_of(model)
    print(f"layers {layers}, {n_heads} heads of dim {hdim}")
    first_p, first_a = not patch_path.exists(), not attn_path.exists()

    from tqdm.auto import tqdm
    for item in tqdm(list(items.itertuples()), desc="Handover heads"):
        key = f"{item.context}:{item.fact_id}"
        if key in done:
            continue
        fid, ctx = item.fact_id, item.context
        prows, arows = [], []
        for truth in args.truths:
            target = builder.make(fid, ctx, "DEVDEV", truth, 0, "A")
            donor = builder.make(fid, ctx, "LATLAT", truth, 0, "A")
            tpos = semantic_token_positions(tokenizer, target["prompt"], target["a_text"],
                                            target["b_text"])
            dpos = semantic_token_positions(tokenizer, donor["prompt"], donor["a_text"],
                                            donor["b_text"])
            baseline = fixed_yes_margin(model, tokenizer, device, target["prompt"])
            source_margin = fixed_yes_margin(model, tokenizer, device, donor["prompt"])
            for site in SITES:
                source = stage06.capture_head_inputs(model, tokenizer, device,
                                                     donor["prompt"], dpos[site])
                for layer in layers:
                    for hs in head_sets:
                        patched_set = stage06.patch_heads_margin(
                            model, tokenizer, device, target["prompt"], tpos[site],
                            {layer: source[layer]}, [(layer, h) for h in hs], hdim)
                        prows.append(dict(fact_id=fid, context=ctx, split=item.split,
                                          truth=truth, layer=layer, site=site,
                                          head="+".join(map(str, hs)),
                                          baseline_margin=baseline, source_margin=source_margin,
                                          delta_margin=patched_set - baseline))
                    if args.only_sets:
                        continue
                    sites_all = [(layer, h) for h in range(n_heads)]
                    patched_all = stage06.patch_heads_margin(
                        model, tokenizer, device, target["prompt"], tpos[site],
                        {layer: source[layer]}, sites_all, hdim)
                    prows.append(dict(fact_id=fid, context=ctx, split=item.split, truth=truth,
                                      layer=layer, site=site, head="all",
                                      baseline_margin=baseline, source_margin=source_margin,
                                      delta_margin=patched_all - baseline))
                    for head in range(n_heads):
                        patched = stage06.patch_heads_margin(
                            model, tokenizer, device, target["prompt"], tpos[site],
                            {layer: source[layer]}, [(layer, head)], hdim)
                        prows.append(dict(fact_id=fid, context=ctx, split=item.split,
                                          truth=truth, layer=layer, site=site, head=head,
                                          baseline_margin=baseline,
                                          source_margin=source_margin,
                                          delta_margin=patched - baseline))
            for cond, rec, pos in (() if args.only_sets else
                                   (("DEVDEV", target, tpos), ("LATLAT", donor, dpos))):
                spans = name_token_spans(tokenizer, rec["prompt"], rec["a_text"], rec["b_text"])
                maps = attention_maps(model, tokenizer, device, rec["prompt"], layers)
                for layer, att in maps.items():
                    for site in SITES:
                        q = pos[site]
                        for head in range(att.shape[0]):
                            arows.append(dict(fact_id=fid, context=ctx, split=item.split,
                                              truth=truth, condition=cond, layer=layer,
                                              query=site, head=head,
                                              to_E2=float(att[head, q, spans["E2"]].sum()),
                                              to_E1=float(att[head, q, spans["E1"]].sum()),
                                              to_E2_bracket=float(att[head, q, pos["E2"]])))
        write_rows(patch_path, prows, first_p)
        write_rows(attn_path, arows, first_a)
        first_p = first_a = False
        done.add(key)
        write_json(done_path, {"completed": sorted(done)})
    cleanup_model(model)
    print(f"wrote {patch_path} and {attn_path}")


if __name__ == "__main__":
    main()
