"""Does the Dev--Dev run hold the evidence it needs, only too late? (plan experiment 6)

Back-patching (as in "Hopping Too Late", Biran et al., 2024): take the Dev--Dev run's own
E2 state from a LATER layer and paste it into an EARLIER layer of the same prompt, so the
layers that compare the names see a state that has already been processed further. No
Latin donor and no other prompt is involved, so a gain would be a repair that needs only
the native input.

For each gated item, both answers, every (source layer s, target layer t) with s > t
from the given grids, plus s == t as the noise floor. With --norm-match the pasted vector
is rescaled to the norm of the state it replaces, because residual norms grow with depth
and a raw paste can change the margin through magnitude alone; both are useful, so run
with and without it.

A repair should raise SAME margins without raising DIFFERENT ones.

    python 21_late_to_early.py --run-dir results/qwen_mr --model qwen --contexts mr en \
        --splits test --target-layers 8-16 --source-layers 12-20
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from pipeline_common import (
    PromptBuilder,
    add_common_args,
    check_contexts,
    cleanup_model,
    ensure_run_dirs,
    fixed_yes_margin,
    load_model_and_tokenizer,
    load_prepared_data,
    patch_margin,
    read_json,
    seed_everything,
    semantic_token_positions,
    write_json,
)
from tacl_common import (
    POSITIONS,
    add_selection_args,
    gated_items,
    load_states,
    parse_layers,
    write_rows,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    add_selection_args(parser)
    parser.add_argument("--target-layers", default="8-16")
    parser.add_argument("--source-layers", default="12-20")
    parser.add_argument("--site", default="E2", choices=["E1", "E2"])
    parser.add_argument("--norm-match", action="store_true")
    args = parser.parse_args()
    check_contexts(args.contexts)
    seed_everything(args.seed)
    paths = ensure_run_dirs(args.run_dir)
    tag = f"{args.site}{'_normmatch' if args.norm_match else ''}"
    out_path = paths["patching"] / f"late_to_early_{tag}.csv"
    done_path = paths["patching"] / f"late_to_early_{tag}.done.json"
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
    _, states, index, _ = load_states(args.run_dir)
    builder = PromptBuilder(corpus, negatives)
    model, tokenizer, device, _, mmeta = load_model_and_tokenizer(args.model, args.batch_size)
    last = mmeta["n_layers"] - 1                   # stored after the final norm: excluded
    targets = parse_layers(args.target_layers, last)
    sources = parse_layers(args.source_layers, last)
    pairs = [(s, t) for t in targets for s in sources if s > t] + [(t, t) for t in targets]
    pos_idx = POSITIONS.index(args.site)
    first = not out_path.exists()

    from tqdm.auto import tqdm
    for item in tqdm(list(items.itertuples()), desc="Late-to-early"):
        key = f"{item.context}:{item.fact_id}"
        if key in done:
            continue
        fid, ctx = item.fact_id, item.context
        rows = []
        for truth in (1, 0):
            target = builder.make(fid, ctx, "DEVDEV", truth, 0, "A")
            pos = semantic_token_positions(tokenizer, target["prompt"], target["a_text"],
                                           target["b_text"])[args.site]
            baseline = fixed_yes_margin(model, tokenizer, device, target["prompt"])
            srow = index[(fid, ctx, "DEVDEV", truth)]
            for s, t in pairs:
                vec = np.asarray(states[srow, s, pos_idx], dtype=np.float32)
                own = np.asarray(states[srow, t, pos_idx], dtype=np.float32)
                if args.norm_match:
                    vec = vec * (np.linalg.norm(own) / max(np.linalg.norm(vec), 1e-8))
                patched = patch_margin(model, tokenizer, device, target["prompt"],
                                       [(t, pos, vec)])
                rows.append(dict(fact_id=fid, context=ctx, split=item.split, truth=truth,
                                 source_layer=s, target_layer=t, norm_match=args.norm_match,
                                 baseline_margin=baseline, patched_margin=patched,
                                 delta_margin=patched - baseline,
                                 baseline_correct=int((baseline > 0) == bool(truth)),
                                 patched_correct=int((patched > 0) == bool(truth))))
        write_rows(out_path, rows, first)
        first = False
        done.add(key)
        write_json(done_path, {"completed": sorted(done)})
    cleanup_model(model)
    res = pd.read_csv(out_path)
    summ = (res.groupby(["context", "truth", "target_layer", "source_layer"])
               .agg(delta=("delta_margin", "mean"), accuracy=("patched_correct", "mean"),
                    baseline_accuracy=("baseline_correct", "mean")).reset_index())
    summ.to_csv(out_path.with_name(out_path.stem + "_summary.csv"), index=False)
    best = summ[summ.truth == 1].sort_values("delta", ascending=False).head(10)
    print("largest SAME gains (check the DIFFERENT rows for the same layers):")
    print(best.to_string(index=False))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
