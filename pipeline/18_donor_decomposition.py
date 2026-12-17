"""Separate script, relation and identity in what an E2 patch transfers (plan experiment 1).

Stage 04's wrong-entity control replaces the Dev--Dev E2 state with the Lat--Lat state of
the distractor's pair WITH THE SAME ANSWER. On SAME targets it recovers 55-75 percent of
the correct donor's effect, so what it transfers may be partly the same-or-different
relation itself rather than anything about script. This stage adds the donors that take
that apart. For each gated item, both pair polarities, and every layer:

  donor                 state taken from                         carries
  correct_LL            this pair, Lat--Lat                      script + relation + identity
  same_answer_LL        other fact's pair, same answer, Lat--Lat script + relation
  opposite_answer_LL    other fact's pair, other answer, L--L    script, wrong relation
  same_answer_DD        other fact's pair, same answer, Dev--Dev relation, native script
  own_anchor_opposite   this anchor with the other partner, L--L  script, same first name,
                                                                 wrong relation
  own_state             this pair, Dev--Dev (saved state)        nothing: the noise floor

The "other fact" is one fact per target, shared by the three donors above, chosen so
that neither of its pairs names anyone the target pair names. Stage 04's wrong-entity
donor, the distractor, meets that for SAME targets except on the 2-cycles of the map, and
it is used whenever it does (donor_is_distractor = 1), so same_answer_LL reproduces the
paper's control there. It never meets it for a DIFFERENT target, whose second person IS
the distractor: in the Marathi and Hindi runs the distractor's pairs share a person with
all 601 DIFFERENT targets, and its opposite-answer pair with 116 of 601 SAME targets.
Otherwise the first qualifying fact of the same split, in sorted order, is used, and only
if the split has none, the first qualifying fact of any split.

so that, per item and layer,

  identity = correct_LL - same_answer_LL
  relation = same_answer_LL - opposite_answer_LL
  script   = same_answer_LL - same_answer_DD

With --directions, two more patches split the correct donor's change along and across
the mean Lat--Lat minus Dev--Dev direction at E2 (stage 07's "full" vector, built here on
training facts only, both answers):

  along_general         target + (delta . g) g
  across_general        target + delta - (delta . g) g        (the two sum to correct_LL)

A pure script-driven threshold push predicts that opposite_answer_LL still raises SAME
margins and also raises DIFFERENT margins; a relation signal predicts it lowers them.
analysis/donor_decomposition_summary.py computes the contrasts, intervals and the
SAME-versus-DIFFERENT separation (AUROC) for each donor.

Targets are the paraphrase-0, answer-key-A Dev--Dev prompts stage 04 patches; every patch
is a single-prompt forward pass, and each target's unpatched margin is measured the same
way, so deltas carry no batch-shape noise.

    python 18_donor_decomposition.py --run-dir results/qwen_mr --model qwen \
        --contexts mr en --splits test --layers 8-20 --directions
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
    patch_margin,
    read_json,
    seed_everything,
    semantic_token_positions,
    write_json,
)
from tacl_common import (
    POSITIONS,
    add_selection_args,
    e2_state,
    gated_items,
    load_states,
    parse_layers,
    write_rows,
)

DONORS = {
    # name: (which fact, condition, same answer as target?)
    "correct_LL": ("self", "LATLAT", True),
    "same_answer_LL": ("distractor", "LATLAT", True),
    "opposite_answer_LL": ("distractor", "LATLAT", False),
    "same_answer_DD": ("distractor", "DEVDEV", True),
    "own_anchor_opposite": ("self", "LATLAT", False),
    # The target's own saved Dev--Dev state: a no-op up to float16 storage and the batch
    # it was extracted in, so its delta is the noise floor for every other row.
    "own_state": ("self", "DEVDEV", True),
}


def persons(fid: str, truth: int, distractor: dict) -> set:
    """The people a pair names: one for a SAME pair, the anchor and its distractor otherwise."""
    return {fid} if truth == 1 else {fid, distractor[fid]}


def other_fact(fid: str, truth: int, distractor: dict, same_split: list[str],
               everyone: list[str] | None = None) -> tuple[str, bool]:
    """One donor fact neither of whose pairs names anyone the target pair names.

    Both of the candidate's pairs are checked, because the same fact supplies the
    same-answer and the opposite-answer donors. The distractor (stage 04's wrong-entity
    donor) is tried first, then the other facts of the same split in sorted order, then,
    only if the split has none (possible in a very small split), every other fact.
    Patching fits nothing, so borrowing a donor state across splits leaks nothing.
    """
    target = persons(fid, truth, distractor)
    first = distractor[fid]
    order = [first] + [f for f in same_split if f not in (fid, first)]
    order += [f for f in (everyone or []) if f not in set(order) | {fid}]
    for cand in order:
        if not (persons(cand, 0, distractor) | persons(cand, 1, distractor)) & target:
            return cand, cand == first
    raise SystemExit(f"no person-disjoint donor fact for {fid}")


def general_directions(meta, states, corpus, contexts, layers):
    """Unit mean (Lat--Lat minus Dev--Dev) E2 direction per (context, layer), train facts."""
    train = set(corpus.loc[corpus["split"] == "train", "fact_id"].astype(str))
    out = {}
    for ctx in contexts:
        m = meta[(meta.context == ctx) & meta.fact_id.isin(train)]
        ll = m[m.condition == "LATLAT"].set_index(["fact_id", "truth"]).state_row
        dd = m[m.condition == "DEVDEV"].set_index(["fact_id", "truth"]).state_row
        keys = ll.index.intersection(dd.index)
        if len(keys) == 0:
            raise SystemExit(f"no training facts with both Lat--Lat and Dev--Dev states in {ctx}")
        rows_ll, rows_dd = ll.loc[keys].to_numpy(), dd.loc[keys].to_numpy()
        e2 = POSITIONS.index("E2")
        for layer in layers:
            diff = (np.asarray(states[rows_ll, layer, e2], dtype=np.float32)
                    - np.asarray(states[rows_dd, layer, e2], dtype=np.float32)).mean(axis=0)
            out[(ctx, layer)] = diff / max(float(np.linalg.norm(diff)), 1e-8)
        print(f"general direction for {ctx}: {len(keys)} training (fact, answer) pairs")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    add_selection_args(parser)
    parser.add_argument("--layers", default="8-20", help="e.g. 8-20 or 15-17")
    parser.add_argument("--directions", action="store_true",
                        help="also patch the correct donor's change along and across the "
                             "mean Lat--Lat minus Dev--Dev direction")
    args = parser.parse_args()
    check_contexts(args.contexts)
    seed_everything(args.seed)
    paths = ensure_run_dirs(args.run_dir)
    out_path = paths["patching"] / "donor_decomposition.csv"
    done_path = paths["patching"] / "donor_decomposition.done.json"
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
    meta, states, index, _ = load_states(args.run_dir)
    distractor = dict(zip(negatives["fact_id"].astype(str),
                          negatives["negative_fact_id"].astype(str)))
    builder = PromptBuilder(corpus, negatives)
    split_facts = {s: sorted(g.fact_id) for s, g in corpus.groupby("split")}
    all_facts = sorted(corpus.fact_id)
    model, tokenizer, device, _, mmeta = load_model_and_tokenizer(args.model, args.batch_size)
    # stage 02 stores the last layer after the final norm, so it cannot be pasted back
    layers = parse_layers(args.layers, mmeta["n_layers"] - 1)
    directions = (general_directions(meta, states, corpus, args.contexts, layers)
                  if args.directions else {})
    missing = []
    first = not out_path.exists()

    from tqdm.auto import tqdm
    for item in tqdm(list(items.itertuples()), desc="Donor decomposition"):
        key = f"{item.context}:{item.fact_id}"
        if key in done:
            continue
        fid, ctx = item.fact_id, item.context
        rows = []
        for truth in (1, 0):
            target = builder.make(fid, ctx, "DEVDEV", truth, 0, "A")
            pos = semantic_token_positions(tokenizer, target["prompt"], target["a_text"],
                                           target["b_text"])["E2"]
            baseline = fixed_yes_margin(model, tokenizer, device, target["prompt"])
            target_row = index[(fid, ctx, "DEVDEV", truth)]
            donor_rows = {}
            other, other_is_distractor = other_fact(fid, truth, distractor,
                                                    split_facts[item.split], all_facts)
            for name, (who, cond, same) in DONORS.items():
                donor_truth = truth if same else 1 - truth
                if who == "self":
                    donor_fid, is_distractor = fid, False
                else:
                    donor_fid, is_distractor = other, other_is_distractor
                row = index.get((donor_fid, ctx, cond, donor_truth))
                if row is None:
                    missing.append((ctx, fid, truth, name))
                    continue
                donor_rows[name] = (row, donor_fid, donor_truth, cond, is_distractor)
            for layer in layers:
                patches = {name: e2_state(states, r[0], layer)
                           for name, r in donor_rows.items()}
                if args.directions and "correct_LL" in patches:
                    x = e2_state(states, target_row, layer)
                    delta = patches["correct_LL"] - x
                    g = directions[(ctx, layer)]
                    along = float(delta @ g) * g
                    patches["along_general"] = x + along
                    patches["across_general"] = x + delta - along
                for name, vector in patches.items():
                    patched = patch_margin(model, tokenizer, device, target["prompt"],
                                           [(layer, pos, vector)])
                    info = donor_rows.get(name, (None, fid, truth, "LATLAT", False))
                    rows.append({
                        "fact_id": fid, "context": ctx, "split": item.split,
                        "truth": truth, "layer": layer, "donor": name,
                        "donor_fact_id": info[1], "donor_truth": info[2],
                        "donor_condition": info[3], "donor_is_distractor": int(info[4]),
                        "baseline_margin": baseline, "patched_margin": patched,
                        "delta_margin": patched - baseline,
                    })
        write_rows(out_path, rows, first)
        first = False
        done.add(key)
        write_json(done_path, {"completed": sorted(done)})
    if missing:
        print(f"{len(missing)} donor states missing (skipped), e.g. {missing[:3]}")
    cleanup_model(model)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
