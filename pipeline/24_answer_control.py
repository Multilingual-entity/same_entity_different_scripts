"""Donor-answer control for the E2 patch (review 2026-11-05, point 2).

Stage 04's wrong-entity donor is another fact's Lat--Lat SAME pair, so it carries the
"same person" relation signal of its own pair. This stage separates script from relation
by patching the E2 state of the Dev--Dev SAME target with five donors, at every layer of
the stage 04 sweep, on the items stage 04 already patched (read from causal_patching.csv):

  correct         own fact, LATLAT, SAME        (reproduces stage 04 single_factorial)
  wrong_same      wrong fact, LATLAT, SAME      (reproduces stage 04 wrong_entity_control)
  wrong_diff      wrong fact, LATLAT, DIFFERENT (Latin script, no same-person relation)
  own_diff        own fact, LATLAT, DIFFERENT   (same E1 person, E2 = the distractor, Latin)
  wrong_same_dev  wrong fact, DEVDEV, SAME      (relation, native script)
  wrong_diff_dev  wrong fact, DEVDEV, DIFFERENT (optional, --donors; native script, no relation)

Reading: wrong_diff ~ wrong_same -> script signal; wrong_diff ~ 0 and wrong_same_dev ~
wrong_same -> relation signal. Uses stage 04's patch_margin (bfloat16), as stage 04 did,
so the two reproduction rows must match stage 04 to its precision.
Writes <run>/patching/answer_control.csv. Does not touch stage 04 outputs.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from pipeline_common import (
    PromptBuilder,
    add_common_args,
    append_records,
    ensure_run_dirs,
    load_model_and_tokenizer,
    load_prepared_data,
    patch_margin,
    read_json,
    seed_everything,
    semantic_token_positions,
    write_json,
)

POSITIONS = ["E1", "E2", "Q", "READOUT"]
E2 = POSITIONS.index("E2")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--layer-low", type=int, required=True)
    ap.add_argument("--layer-high", type=int, required=True)
    ap.add_argument("--max-items", type=int, default=None, help="smoke test only")
    ap.add_argument("--donors", nargs="+", default=None,
                    help="run only these donors; output gets the suffix _<donors>")
    args = ap.parse_args()
    seed_everything(args.seed)
    paths = ensure_run_dirs(args.run_dir)
    tag = "" if not args.donors else "_" + "-".join(args.donors)
    out = paths["patching"] / f"answer_control{tag}.csv"
    partial = paths["patching"] / f"answer_control{tag}.partial.csv"
    done_path = paths["patching"] / f"answer_control{tag}.done.json"
    if out.exists() and not args.force:
        print(f"Already complete: {out}. Use --force to rerun.")
        return
    if args.force:
        for p in (out, partial, done_path):
            if p.exists():
                p.unlink()

    s04 = pd.read_csv(paths["patching"] / "causal_patching.csv", dtype={"fact_id": str},
                      usecols=["fact_id", "context", "split"])
    items = s04.drop_duplicates(["fact_id", "context"]).sort_values(["context", "split", "fact_id"])
    if args.max_items:
        items = items.groupby("context", group_keys=False).head(args.max_items)
    print("items:", items.groupby("context").fact_id.nunique().to_dict())

    corpus, negatives = load_prepared_data(args.run_dir)
    builder = PromptBuilder(corpus, negatives)
    wrong_of = dict(zip(negatives["fact_id"].astype(str), negatives["negative_fact_id"].astype(str)))
    meta = pd.read_csv(paths["states"] / "pair_state_metadata.csv")
    states = np.load(paths["states"] / "pair_states.npy", mmap_mode="r")
    idx = {(str(r.fact_id), r.context, r.condition, int(r.truth)): int(r.state_row)
           for r in meta.itertuples()}
    margin_of = dict(zip(meta["state_row"], meta["yes_minus_no_margin"]))

    model, tokenizer, device, _, model_meta = load_model_and_tokenizer(args.model, args.batch_size)
    n_layers = model_meta["n_layers"]
    layers = [l for l in range(args.layer_low, args.layer_high + 1) if 0 <= l < n_layers]
    print(f"layers {layers[0]}--{layers[-1]} of {n_layers}")

    completed = set(read_json(done_path).get("completed", [])) if done_path.exists() else set()
    missing = []
    for it in items.itertuples():
        fid, ctx = str(it.fact_id), it.context
        key = f"{ctx}:{fid}"
        if key in completed:
            continue
        wf = wrong_of.get(fid)
        target = builder.make(fid, ctx, "DEVDEV", 1, 0, "A")
        pos = semantic_token_positions(tokenizer, target["prompt"], target["a_text"], target["b_text"])
        base_row = idx[(fid, ctx, "DEVDEV", 1)]
        baseline = float(margin_of[base_row])
        donors = {
            "correct": (fid, "LATLAT", 1),
            "wrong_same": (wf, "LATLAT", 1),
            "wrong_diff": (wf, "LATLAT", 0),
            "own_diff": (fid, "LATLAT", 0),
            "wrong_same_dev": (wf, "DEVDEV", 1),
            "wrong_diff_dev": (wf, "DEVDEV", 0),
        }
        if args.donors:
            donors = {k: v for k, v in donors.items() if k in args.donors}
        else:
            donors.pop("wrong_diff_dev")
        recs = []
        for donor, (dfid, cond, truth) in donors.items():
            row = idx.get((dfid, ctx, cond, truth))
            if row is None:
                missing.append((fid, ctx, donor, dfid))
                continue
            for layer in layers:
                patched = patch_margin(model, tokenizer, device, target["prompt"],
                                       [(layer, pos["E2"], states[row, layer, E2])])
                recs.append({
                    "fact_id": fid, "context": ctx, "split": it.split, "donor": donor,
                    "donor_fact_id": dfid, "donor_condition": cond, "donor_truth": truth,
                    "layer": layer, "baseline_margin": baseline,
                    "donor_margin": float(margin_of[row]), "patched_margin": patched,
                    "delta_margin": patched - baseline,
                })
        append_records(partial, recs)
        completed.add(key)
        write_json(done_path, {"completed": sorted(completed)})
        print(f"completed {key}: {len(recs)}")
    partial.replace(out)
    print("Saved:", out)
    if missing:
        print(f"{len(missing)} donor states missing (item, context, donor, donor fact):", missing[:10])


if __name__ == "__main__":
    main()
