"""Apply a correction vector learned on one run, unchanged, to another run's prompts.

The question: does the shared direction that improves Marathi Dev--Dev also improve
Malayalam, without being refitted on Malayalam? If it does, the direction is not tied to
Devanagari. If it does not, the Marathi result is script-specific, which is also worth
knowing. Either way nothing about the vector, its layer band or its scale is chosen on
the target corpus, so the target's test split is touched exactly once.

Everything comes from the source run as it was frozen:

  vector        <source>/<recovery dir>/script_correction_vectors.npz, key
                "<source context>__<kind>"; already normalised if the source run was
  layer, alpha  <source>/<recovery dir>/vector_hyperparameters_selected.csv, the row of
                the source context
  layer window  <source>/<recovery dir>/vector_tuning_validation.csv, column layer_window

Any of these can be overridden, and an override is printed so it cannot pass silently.
The band arithmetic is windows_for from 07_run_recovery.py, copied here because a module
whose name starts with a digit cannot be imported normally. The selected layer stage 07
writes is already in model space, so the band is rebuilt without rescaling; a source run
made with --scale-layers needs --band instead.

The vector is added to the target condition's block output at the second entity, at
every layer of the band, exactly as stage 07 adds it. --apply-to LATLAT is the control
that separates a script-specific correction from a general push towards SAME, as in
tab:calibration's condition control.

--verify-source N first re-scores N test entities of the source run with its own
vector and compares the margins with the source's vector_recovery_test.csv. Agreement to
within the batch-shape noise of app:surface shows the vector, band and scale were loaded
correctly before any target prompt is scored.

    python 17_transfer_vector.py --run-dir results/qwen_ml --model qwen \
        --source-run-dir results_mr/qwen_mr --source-context mr \
        --contexts ml en --verify-source 5
    python 17_transfer_vector.py ... --apply-to LATLAT        # the control

Writes <run-dir>/recovery_transfer/vector_transfer_<apply-to>_<split>.csv and a summary
beside it that joins the unmodified margins from tables/behavior.csv.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline_common import (
    PromptBuilder,
    add_common_args,
    add_vector_margin,
    check_contexts,
    cleanup_model,
    ensure_run_dirs,
    load_model_and_tokenizer,
    load_prepared_data,
    scale_layer,
    seed_everything,
    semantic_token_positions,
)

POSITIONS = ["E1", "E2", "Q", "READOUT"]
KEYS = ["fact_id", "context", "truth", "paraphrase_id", "yes_letter"]


def windows_for(reference_layers, n_layers: int, layer_window: int,
                scale: bool) -> tuple[list[int], dict[int, list[int]]]:
    """Copied unchanged from 07_run_recovery.py."""
    def to_model(ref: int) -> int:
        return scale_layer(ref, n_layers) if scale else ref

    candidate_layers, layer_bands = [], {}
    for ref in reference_layers:
        model_layer = to_model(ref)
        if model_layer >= n_layers:
            continue
        lo_ref = max(0, ref - layer_window + 1)
        lo, hi = to_model(lo_ref), model_layer
        band = [L for L in range(lo, hi + 1) if L < n_layers]
        if model_layer not in candidate_layers:
            candidate_layers.append(model_layer)
            layer_bands[model_layer] = band
    candidate_layers.sort()
    return candidate_layers, layer_bands


def semantic_margin(raw_a_minus_b: float, yes_letter: str) -> float:
    return raw_a_minus_b if yes_letter == "A" else -raw_a_minus_b


def correct_from_margin(margin: float, truth: int) -> int:
    return int(margin > 0) if int(truth) == 1 else int(margin < 0)


def source_settings(rec: Path, source_context: str, kind: str, args):
    vectors = np.load(rec / "script_correction_vectors.npz")
    key = f"{source_context}__{kind}"
    if key not in vectors.files:
        raise SystemExit(f"{key} not in {rec / 'script_correction_vectors.npz'}; "
                         f"has {sorted(vectors.files)}")
    vector = vectors[key].astype(np.float32)               # [layers, positions, d]

    selected = pd.read_csv(rec / "vector_hyperparameters_selected.csv")
    row = selected.loc[selected.context == source_context]
    if row.empty:
        raise SystemExit(f"no selected setting for {source_context} in {rec}")
    layer, alpha = int(row.iloc[0].layer), float(row.iloc[0].alpha)

    window = None
    tuning_path = rec / "vector_tuning_validation.csv"
    if tuning_path.exists():
        tuning = pd.read_csv(tuning_path, usecols=lambda c: c in {"context", "layer_window"})
        if "layer_window" in tuning:
            found = sorted(tuning.loc[tuning.context == source_context, "layer_window"].unique())
            if len(found) == 1:
                window = int(found[0])
            elif len(found) > 1:
                raise SystemExit(f"{tuning_path} has several layer windows {found}; "
                                 f"pass --layer-window")
    for name, given in (("layer", args.layer), ("alpha", args.alpha),
                        ("layer_window", args.layer_window)):
        if given is not None:
            print(f"OVERRIDE: {name} = {given} instead of the source run's setting")
    layer = args.layer if args.layer is not None else layer
    alpha = args.alpha if args.alpha is not None else alpha
    window = args.layer_window if args.layer_window is not None else window
    if window is None:
        raise SystemExit("could not read the source layer window; pass --layer-window")
    return vector, layer, alpha, window


def score(model, tokenizer, device, builder, facts, context, condition, vector, band,
          alpha, site, split_of, paraphrases):
    rows = []
    for fid, truth, paraphrase_id, yes_letter in product(facts, (1, 0), paraphrases,
                                                         ("A", "B")):
        record = builder.make(fid, context, condition, truth, paraphrase_id, yes_letter)
        position = semantic_token_positions(
            tokenizer, record["prompt"], record["a_text"], record["b_text"])[site]
        additions = [(L, position, vector[L, POSITIONS.index("E2")], alpha) for L in band]
        raw = add_vector_margin(model, tokenizer, device, record["prompt"], additions)
        margin = semantic_margin(raw, yes_letter)
        rows.append({"fact_id": fid, "context": context, "split": split_of[fid],
                     "truth": truth, "paraphrase_id": paraphrase_id,
                     "yes_letter": yes_letter, "yes_minus_no_margin": margin,
                     "correct": correct_from_margin(margin, truth)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--source-run-dir", type=Path, required=True)
    parser.add_argument("--source-recovery", default=None,
                        help="recovery folder inside the source run; default "
                             "recovery_window if present, else recovery")
    parser.add_argument("--source-context", required=True,
                        help="the source vector's prompt language, e.g. mr")
    parser.add_argument("--contexts", nargs="+", required=True,
                        help="target prompt languages, e.g. ml en")
    parser.add_argument("--context-map", nargs="+", default=None, metavar="TARGET=SOURCE",
                        help="which source vector each target language receives. Default: "
                             "en=en if the source has an English vector, and every other "
                             "target language takes --source-context")
    parser.add_argument("--kind", default="additive",
                        choices=["additive", "full", "first_entity", "second_entity",
                                 "jacobian"])
    parser.add_argument("--layer", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--layer-window", type=int, default=None)
    parser.add_argument("--band", type=int, nargs=2, default=None, metavar=("FIRST", "LAST"),
                        help="give the layer band directly, in model layers. Needed only "
                             "for a source run made with --scale-layers, whose band cannot "
                             "be rebuilt from the selected layer alone")
    parser.add_argument("--apply-to", default="DEVDEV",
                        choices=["DEVDEV", "LATLAT", "LATDEV", "DEVLAT"])
    parser.add_argument("--apply-site", default="E2", choices=POSITIONS)
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--verify-source", type=int, default=0, metavar="N")
    args = parser.parse_args()
    check_contexts(args.contexts)
    seed_everything(args.seed)

    rec = args.source_run_dir / (args.source_recovery or (
        "recovery_window" if (args.source_run_dir / "recovery_window").exists()
        else "recovery"))
    print(f"source vectors from {rec}")
    npz = np.load(rec / "script_correction_vectors.npz")
    source_contexts = {k.split("__")[0] for k in npz.files}
    mapping = {}
    for target in args.contexts:
        mapping[target] = ("en" if target == "en" and "en" in source_contexts
                           else args.source_context)
    for item in args.context_map or []:
        target, source = item.split("=")
        mapping[target] = source
    print("vector for each target language: "
          + ", ".join(f"{t} <- {s}" for t, s in mapping.items()))

    paths = ensure_run_dirs(args.run_dir)
    out_dir = args.run_dir / "recovery_transfer"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"vector_transfer_{args.apply_to}_{args.split}.csv"
    if out_path.exists() and not args.force:
        print(f"Already complete: {out_path}. Use --force to rerun.")
        return

    model, tokenizer, device, _, meta = load_model_and_tokenizer(args.model, args.batch_size)
    n_layers = meta["n_layers"]
    settings = {}
    for source in sorted(set(mapping.values())):
        vector, layer, alpha, window = source_settings(rec, source, args.kind, args)
        if vector.shape[0] != n_layers:
            raise SystemExit(f"source vector has {vector.shape[0]} layers, this model "
                             f"{n_layers}; the source run used a different model")
        if args.band is not None:
            band = list(range(args.band[0], args.band[1] + 1))
            print(f"OVERRIDE: band {band}")
        else:
            # The selected layer is already in model space, so the band is rebuilt
            # unscaled; this matches stage 07 for any run made without --scale-layers.
            _, bands = windows_for((layer,), n_layers, window, False)
            band = bands[layer]
        settings[source] = (vector, band, alpha)
        print(f"  {source}: kind {args.kind}, grid layer {layer}, window {window} -> "
              f"band {band}, alpha {alpha}")

    if args.verify_source:
        s_corpus, s_neg = load_prepared_data(args.source_run_dir)
        s_corpus["fact_id"] = s_corpus["fact_id"].astype(str)
        s_split = dict(zip(s_corpus.fact_id, s_corpus.split))
        test_path = rec / "vector_recovery_test.csv"
        ref = pd.read_csv(test_path, dtype={"fact_id": str})
        ref = ref[(ref.context == args.source_context) & (ref.vector_kind == args.kind)]
        facts = sorted(ref.fact_id.unique())[: args.verify_source]
        vector, band, alpha = settings[args.source_context]
        check = score(model, tokenizer, device, PromptBuilder(s_corpus, s_neg), facts,
                      args.source_context, "DEVDEV", vector, band, alpha,
                      args.apply_site, s_split, (0, 1, 2))
        joined = check.merge(ref[KEYS + ["yes_minus_no_margin"]], on=KEYS,
                             suffixes=("", "_source"))
        diff = (joined.yes_minus_no_margin - joined.yes_minus_no_margin_source).abs()
        scale = float(joined.yes_minus_no_margin_source.abs().median())
        same_call = float(((joined.yes_minus_no_margin > 0)
                           == (joined.yes_minus_no_margin_source > 0)).mean())
        print(f"verify-source: {len(joined)} prompts on {len(facts)} source test "
              f"entities; |margin - source file| median {diff.median():.4f}, "
              f"max {diff.max():.4f}, against a median |margin| of {scale:.2f}; "
              f"same yes/no call on {same_call:.1%}")
        # The source file was written by stage 07 one prompt at a time, as here, so a
        # correct load reproduces it up to GPU rounding. In bfloat16 that rounding is
        # not small in absolute terms: margins of 10-20 logits move in steps of
        # 0.0625-0.125, so a fresh run on another day differs by 0.125-0.5 (and the
        # paper reports batch effects up to 1.5). The test is therefore relative to the
        # margins' own size, plus agreement of the yes/no call. A wrong band, scale or
        # vector moves margins by whole units and flips calls.
        if len(joined) == 0 or diff.median() > 0.05 * max(scale, 1e-8) or same_call < 0.95:
            raise SystemExit("the source vector does not reproduce its own test margins; "
                             "check the recovery folder, kind, layer window and alpha "
                             "before scoring the target")

    corpus, negatives = load_prepared_data(args.run_dir)
    corpus["fact_id"] = corpus["fact_id"].astype(str)
    split_of = dict(zip(corpus.fact_id, corpus.split))
    facts = corpus.loc[corpus.split == args.split, "fact_id"].tolist()
    builder = PromptBuilder(corpus, negatives)
    frames = []
    for target in args.contexts:
        vector, band, alpha = settings[mapping[target]]
        frame = score(model, tokenizer, device, builder, facts, target, args.apply_to,
                      vector, band, alpha, args.apply_site, split_of, (0, 1, 2))
        frame["source_context"] = mapping[target]
        frame["vector_kind"] = args.kind
        frame["band"] = "-".join(map(str, (band[0], band[-1])))
        frame["alpha"] = alpha
        frame["apply_to"] = args.apply_to
        frames.append(frame)
        print(f"scored {len(frame)} {target} prompts")
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(out_path, index=False)

    beh_path = paths["tables"] / "behavior.csv"
    if beh_path.exists():
        beh = pd.read_csv(beh_path, dtype={"fact_id": str})
        beh = beh[beh.condition == args.apply_to]
        joined = result.merge(beh[KEYS + ["yes_minus_no_margin", "correct"]], on=KEYS,
                              suffixes=("", "_unmodified"))
        summary = (joined.groupby(["context", "truth"], as_index=False)
                   .agg(accuracy=("correct", "mean"),
                        accuracy_unmodified=("correct_unmodified", "mean"),
                        mean_margin=("yes_minus_no_margin", "mean"),
                        mean_margin_unmodified=("yes_minus_no_margin_unmodified", "mean"),
                        n_facts=("fact_id", "nunique")))
        summary.to_csv(out_path.with_name(out_path.stem + "_summary.csv"), index=False)
        print(summary.to_string(index=False))
    else:
        print(f"no {beh_path}; run stage 01 for the unmodified comparison")
    cleanup_model(model)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
