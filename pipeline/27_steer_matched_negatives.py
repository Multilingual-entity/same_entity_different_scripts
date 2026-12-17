"""Item 2: does the steering direction keep false matches rare on similarity-matched negatives?

The paper's negatives share occupation and country with the target but are not matched on
name similarity. Appendix app:matchedneg rebuilt the map so each negative is as similar to
the first name as the true second name is (144 "tight" items), and the raw model still
rejects them. This stage asks the open question: with the steering direction applied, does
the false-match rate stay low on those negatives too?

Nothing is re-tuned. The direction, its layers (12-17, added at E2) and alpha are read from
the frozen steering run (--source-run, results/qwen_mr_sens). For every item, both maps:

  truth 0 (DIFFERENT), Dev--Dev, 3 templates x 2 answer keys, with and without steering
  truth 1 (SAME) once (the map does not touch positives), with and without steering

Outputs in --out-dir:
  steer_matched_rows.csv     one row per prompt
  steer_matched_summary.txt  false-match rates per map, split and subset, steered vs raw

    python -X utf8 27_steer_matched_negatives.py --run-dir results/qwen_mr \
        --source-run results/qwen_mr_sens --matched-map matched/hard_negative_map.csv \
        --match-quality matched/match_quality.csv --out-dir results/steer_matched --model qwen
"""
from __future__ import annotations

import argparse
import importlib.util
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import pipeline_common as pc

HERE = Path(__file__).resolve().parent


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


stage07 = _load("stage07", "07_run_recovery.py")


def main() -> None:
    ap = argparse.ArgumentParser()
    pc.add_common_args(ap)
    ap.add_argument("--source-run", type=Path, required=True,
                    help="frozen steering run with recovery/script_correction_vectors.npz "
                         "and recovery/vector_hyperparameters_selected.csv (read only)")
    ap.add_argument("--matched-map", type=Path, required=True)
    ap.add_argument("--match-quality", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--context", default="mr")
    ap.add_argument("--kind", default="jacobian")
    ap.add_argument("--layer", type=int, default=17)
    ap.add_argument("--layer-window", type=int, default=6)
    ap.add_argument("--alpha", type=float, default=None,
                    help="override; default is the frozen alpha of --source-run")
    ap.add_argument("--max-facts", type=int, default=None, help="smoke tests only")
    args = ap.parse_args()
    pc.seed_everything(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    corpus, shipped = pc.load_prepared_data(args.run_dir)
    corpus["fact_id"] = corpus["fact_id"].astype(str)
    matched = pd.read_csv(args.matched_map, dtype={"fact_id": str, "negative_fact_id": str})
    quality = pd.read_csv(args.match_quality, dtype={"fact_id": str})
    tight = set(quality.loc[quality.tight.astype(str) == "True", "fact_id"])
    ids = set(corpus.fact_id)
    missing = sorted(set(matched.fact_id) - ids) + sorted(set(matched.negative_fact_id) - ids)
    if missing:
        raise SystemExit(f"matched map names {len(missing)} ids absent from the corpus, "
                         f"e.g. {missing[:5]}: wrong corpus?")
    print(f"tight items: {len(tight)} (paper: 144)")

    out_path = args.out_dir / "steer_matched_rows.csv"
    if out_path.exists() and not args.force:
        raise SystemExit(f"{out_path} exists; pass --force to start again")
    if out_path.exists():
        out_path.unlink()

    vec_file = np.load(args.source_run / "recovery" / "script_correction_vectors.npz")
    key = f"{args.context}__{args.kind}"
    # used exactly as stored, as stage 17 uses it (already unit length per layer)
    vectors = vec_file[key].astype(np.float32)
    sel = pd.read_csv(args.source_run / "recovery" / "vector_hyperparameters_selected.csv")
    frozen = sel.loc[sel.context == args.context]
    alpha = args.alpha if args.alpha is not None else float(frozen.alpha.iloc[0])
    if args.alpha is None and int(frozen.layer.iloc[0]) != args.layer:
        raise SystemExit(f"frozen layer {frozen.layer.iloc[0]} differs from --layer {args.layer}")

    model, tokenizer, device, _, meta = pc.load_model_and_tokenizer(args.model, args.batch_size)
    _, bands = stage07.windows_for((args.layer,), meta["n_layers"], args.layer_window, False)
    band = bands[args.layer]
    norms = [float(np.linalg.norm(vectors[L, stage07.POSITIONS.index("E2")])) for L in band]
    if not all(abs(n - 1) < 0.01 for n in norms):
        raise SystemExit(f"direction is not unit length in the band: {norms}")
    print(f"direction {key}, layers {band}, alpha {alpha}")
    e2 = stage07.POSITIONS.index("E2")
    builders = {"shipped": pc.PromptBuilder(corpus, shipped),
                "matched": pc.PromptBuilder(corpus, matched)}

    def margins(builder, fid, truth, para, letter):
        rec = builder.make(fid, args.context, "DEVDEV", truth, para, letter)
        pos = pc.semantic_token_positions(tokenizer, rec["prompt"], rec["a_text"],
                                          rec["b_text"])["E2"]
        raw = pc.fixed_yes_margin(model, tokenizer, device, rec["prompt"])
        adds = [(L, pos, vectors[L, e2], alpha) for L in band]
        steered = pc.add_vector_margin(model, tokenizer, device, rec["prompt"], adds)
        return (rec["b_text"], stage07.semantic_margin(raw, letter),
                stage07.semantic_margin(steered, letter))

    facts = corpus[["fact_id", "split"]].itertuples(index=False)
    facts = list(facts)[: args.max_facts] if args.max_facts else list(facts)
    rows = []
    from tqdm.auto import tqdm
    for fid, split in tqdm(facts, desc="items"):
        jobs = [("shipped", 0), ("matched", 0), ("shipped", 1)]
        for (map_name, truth), para, letter in product(jobs, (0, 1, 2), ("A", "B")):
            b_text, raw, steered = margins(builders[map_name], fid, truth, para, letter)
            for state, m in (("raw", raw), ("steered", steered)):
                rows.append(dict(fact_id=fid, split=split, tight=int(fid in tight),
                                 negative_map=map_name if truth == 0 else "positive",
                                 truth=truth, paraphrase_id=para, yes_letter=letter,
                                 b_text=b_text, state=state, alpha=alpha,
                                 yes_minus_no_margin=m,
                                 correct=stage07.correct_from_margin(m, truth)))
        if len(rows) >= 2000:
            pd.DataFrame(rows).to_csv(out_path, mode="a", header=not out_path.exists(), index=False)
            rows = []
    if rows:
        pd.DataFrame(rows).to_csv(out_path, mode="a", header=not out_path.exists(), index=False)
    pc.cleanup_model(model)

    d = pd.read_csv(out_path, dtype={"fact_id": str})
    # a zero margin counts as an error, as in the paper: a false match for negatives
    d["said_same"] = np.where(d.truth == 1, d.correct, 1 - d.correct)
    lines = []
    for subset, sub in (("all items", d), ("tight items", d[d.tight == 1])):
        for split in ("test", "validation", "train", "all"):
            s = sub if split == "all" else sub[sub.split == split]
            if s.empty:
                continue
            t = (s.groupby(["negative_map", "state"]).said_same.mean().unstack() * 100).round(1)
            n = s.groupby("negative_map").fact_id.nunique().to_dict()
            lines.append(f"== {subset}, split {split} (items per map {n})\n"
                         f"rows: false-match rate for negatives, same-person accuracy for "
                         f"positives (%)\n{t.to_string()}\n")
    # End-to-end check: on the original map the steered test prompts are exactly the frozen
    # steering run's test prompts, so the margins must match its vector_recovery_test.csv.
    ref = pd.read_csv(args.source_run / "recovery" / "vector_recovery_test.csv",
                      dtype={"fact_id": str})
    ref = ref[(ref.context == args.context) & (ref.vector_kind == args.kind)]
    mine = d[(d.state == "steered") & (d.negative_map != "matched") & (d.split == "test")]
    k = ["fact_id", "truth", "paraphrase_id", "yes_letter"]
    both = mine.merge(ref, on=k, suffixes=("", "_ref"))
    if len(both):
        diff = (both.yes_minus_no_margin - both.yes_minus_no_margin_ref).abs()
        agree = (both.correct == both.correct_ref).mean()
        lines.append(f"== reproduction of the frozen steering test ({len(both)} prompts): "
                     f"max |margin diff| {diff.max():.3f}, median {diff.median():.3f}, "
                     f"same answer {agree:.4f}. Expect about 0 (batch-shape noise only); "
                     f"if not, the direction or alpha was loaded wrongly: stop.")
    text = "\n".join(lines)
    (args.out_dir / "steer_matched_summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
