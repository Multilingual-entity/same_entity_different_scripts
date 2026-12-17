"""Stage 26: hard ablation of the handover heads (reviewer check on the soft attention edit).

Stage 22 changes only head 15's attention share on the second name (values untouched) and
finds a monotone, two-way effect (Dev--Dev +0.65 when raised, Lat--Lat -0.51 when lowered).
A published critique (Gautam et al. 2026, arXiv 2606.05817) found soft head edits weak next
to full ablation. This stage reports the full ablation of the same head, at the same site, on
the same items, so the soft edit can be read as a fraction of it.

For each gated item, both truths, Dev--Dev and Lat--Lat (paraphrase 0, answer key A), at
--layer (18) and the READOUT position, the head's slice of the o_proj input is replaced by
  zero   zeros
  mean   the mean of that slice over every gated item of the same context and condition,
         both truths (label-free; computed in a first pass and saved)
for --heads (15, 4), --control-heads (11, 12) and --random-heads heads drawn once with the
seed from the rest of the layer. Margins as stage 19 (fixed_yes_margin, no hooks for the
baseline). Uses stage 06's capture_head_inputs / patch_heads_margin, as stage 19 does.

    python 26_head_ablation.py --run-dir results/qwen_mr_either --model qwen --contexts mr en \
        --gate either --max-facts-per-context 400
"""
from __future__ import annotations

import argparse

import numpy as np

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
from tacl_common import add_selection_args, gated_items, load_stage, write_rows

CONDITIONS = ("DEVDEV", "LATLAT")


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    add_selection_args(parser)
    parser.add_argument("--layer", type=int, default=18)
    parser.add_argument("--site", default="READOUT", choices=["READOUT", "Q"])
    parser.add_argument("--heads", type=int, nargs="+", default=[15, 4])
    parser.add_argument("--control-heads", type=int, nargs="+", default=[11, 12])
    parser.add_argument("--random-heads", type=int, default=3)
    args = parser.parse_args()
    check_contexts(args.contexts)
    seed_everything(args.seed)
    paths = ensure_run_dirs(args.run_dir)
    tag = f"L{args.layer}_{args.site}"
    out_path = paths["patching"] / f"head_ablation_{tag}.csv"
    done_path = paths["patching"] / f"head_ablation_{tag}.done.json"
    mean_path = paths["patching"] / f"head_ablation_{tag}_means.npz"
    if args.force:
        for p in (out_path, done_path, mean_path):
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
    n_heads = int(model.config.num_attention_heads)
    hdim = int(getattr(model.config, "head_dim", 0) or model.config.hidden_size // n_heads)
    named = list(dict.fromkeys(args.heads + args.control_heads))
    rest = [h for h in range(n_heads) if h not in named]
    rnd = sorted(np.random.default_rng(args.seed).choice(rest, args.random_heads, replace=False).tolist())
    roles = {**{h: "target" for h in args.heads}, **{h: "control" for h in args.control_heads},
             **{h: "random" for h in rnd}}
    print(f"layer {args.layer}, site {args.site}, {n_heads} heads of dim {hdim}; "
          f"targets {args.heads}, controls {args.control_heads}, random {rnd}")

    def prompt_and_pos(fid, ctx, cond, truth):
        rec = builder.make(fid, ctx, cond, truth, 0, "A")
        pos = semantic_token_positions(tokenizer, rec["prompt"], rec["a_text"], rec["b_text"])
        return rec["prompt"], pos[args.site]

    from tqdm.auto import tqdm
    # pass 1: mean o_proj input at the site, per context and condition (label-free)
    if mean_path.exists():
        z = np.load(mean_path)
        means = {tuple(k.split("__")): z[k] for k in z.files}
    else:
        acc = {}
        for item in tqdm(list(items.itertuples()), desc="Means"):
            for cond in CONDITIONS:
                for truth in (1, 0):
                    p, q = prompt_and_pos(item.fact_id, item.context, cond, truth)
                    x = stage06.capture_head_inputs(model, tokenizer, device, p, q)[args.layer]
                    acc.setdefault((item.context, cond), []).append(x.astype(np.float32))
        means = {k: np.mean(v, axis=0) for k, v in acc.items()}
        np.savez(mean_path, **{f"{c}__{d}": v for (c, d), v in means.items()})
        print("means saved:", {k: len(v) for k, v in acc.items()})

    first = not out_path.exists()
    for item in tqdm(list(items.itertuples()), desc="Head ablation"):
        key = f"{item.context}:{item.fact_id}"
        if key in done:
            continue
        rows = []
        for cond in CONDITIONS:
            for truth in (1, 0):
                p, q = prompt_and_pos(item.fact_id, item.context, cond, truth)
                base = fixed_yes_margin(model, tokenizer, device, p)
                sources = {"zero": np.zeros_like(means[(item.context, cond)]),
                           "mean": means[(item.context, cond)]}
                for head, role in roles.items():
                    for abl, src in sources.items():
                        m = stage06.patch_heads_margin(model, tokenizer, device, p, q,
                                                       {args.layer: src}, [(args.layer, head)], hdim)
                        rows.append(dict(fact_id=item.fact_id, context=item.context,
                                         split=item.split, truth=truth, condition=cond,
                                         layer=args.layer, site=args.site, head=head,
                                         role=role, ablation=abl, baseline_margin=base,
                                         patched_margin=m, delta_margin=m - base))
        write_rows(out_path, rows, first)
        first = False
        done.add(key)
        write_json(done_path, {"completed": sorted(done)})
    cleanup_model(model)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
