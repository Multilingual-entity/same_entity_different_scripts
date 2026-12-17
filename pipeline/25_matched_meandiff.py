"""Stage 25: difference-of-means baselines matched to the Jacobian direction of stage 07.

Reviewer question: is the Jacobian direction better than the standard contrastive
(difference-of-means, CAA-style) steering vector, or only better than one built from other
examples? The stage 07 mean-difference run used every training person; the Jacobian run used
the gated (failing) training items only. This stage builds difference-of-means vectors from
exactly the Jacobian run's items and changes nothing else:

  items      stage 14 behavioural_groups(..., "train")["gated"][:60], from the source run's
             patching/causal_candidates.csv (Qwen2.5 Marathi: 31 items, English: 60)
  states     the E2 state at the output of each block (StateSource, paraphrase 0), the site
             the Jacobian gradient is taken at
  band       grid layer 17, window 6 -> layers 12-17, one vector per layer, added at E2
  scale      unit length per layer (stage 07 --normalise-vectors)
  tuning     first 60 validation facts, paraphrase 0, both answer keys, balanced accuracy,
             the same tie-break as stage 07; each kind gets its own alpha
  test       every test fact, 3 paraphrases x 2 answer keys x both truths, Dev--Dev

Two kinds:
  meandiff_script    Lat--Lat SAME minus Dev--Dev SAME     (the script contrast)
  meandiff_evidence  Dev--Dev SAME minus Dev--Dev DIFFERENT (the answer contrast, CAA-like)

The source run is read only. Outputs go to <run-dir>/recovery with stage 07's column names.

    python -X utf8 25_matched_meandiff.py --run-dir results/qwen_mr_meandiff_matched \
        --source-run results/qwen_mr_sens --model qwen --contexts mr en \
        --alphas 0.5 1 1.5 2 3 4 6 8 12 16 24 32 48 64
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
KINDS = ("meandiff_script", "meandiff_evidence")


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


stage07 = _load("stage07", "07_run_recovery.py")
stage14 = _load("stage14", "14_failure_mediator.py")
load_model = pc.load_model_and_tokenizer   # replaced by the CPU test


def build_vectors(source, candidates, contexts, n_layers, d_model, band):
    """{(context, kind): [n_layers, 4, d]} with only the E2 slot of the band filled."""
    out, used = {}, {}
    e2 = stage07.POSITIONS.index("E2")
    for ctx in contexts:
        gated = stage14.behavioural_groups(candidates, ctx, "train")["gated"][:60]
        if not gated:
            raise SystemExit(f"{ctx}: no gated train items")
        used[ctx] = [f for f, _ in gated]
        for kind in KINDS:
            out[(ctx, kind)] = np.zeros((n_layers, len(stage07.POSITIONS), d_model), np.float32)
        for layer in band:
            script, evidence = [], []
            for fid, truth in gated:
                dd = source.e2_state(fid, ctx, "DEVDEV", truth, 0, layer)
                ll = source.e2_state(fid, ctx, "LATLAT", truth, 0, layer)
                dd_other = source.e2_state(fid, ctx, "DEVDEV", 1 - truth, 0, layer)
                script.append(ll - dd)
                # toward the gate polarity's correct answer: SAME minus DIFFERENT for positives
                evidence.append(dd - dd_other)
            out[(ctx, "meandiff_script")][layer, e2] = np.mean(script, axis=0)
            out[(ctx, "meandiff_evidence")][layer, e2] = np.mean(evidence, axis=0)
        print(f"{ctx}: difference-of-means over {len(gated)} gated train items "
              f"(the Jacobian run's items), layers {band}")
    return stage07.unit_vectors(out), used


def main() -> None:
    ap = argparse.ArgumentParser()
    pc.add_common_args(ap)
    ap.add_argument("--source-run", type=Path, required=True,
                    help="run holding data/, states/ and patching/causal_candidates.csv "
                         "(read only); the Jacobian run, results/qwen_mr_sens")
    ap.add_argument("--contexts", nargs="+", default=["mr", "en"])
    ap.add_argument("--layer", type=int, default=17)
    ap.add_argument("--layer-window", type=int, default=6)
    ap.add_argument("--tuning-facts", type=int, default=60)
    ap.add_argument("--alphas", type=float, nargs="+",
                    default=[0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64])
    ap.add_argument("--max-test-facts", type=int, default=None, help="smoke tests only")
    args = ap.parse_args()
    pc.check_contexts(args.contexts)
    pc.seed_everything(args.seed)
    if args.run_dir.resolve() == args.source_run.resolve():
        raise SystemExit("--run-dir must differ from --source-run (the source is read only)")

    src = {"states": args.source_run / "states"}
    corpus, negatives = pc.load_prepared_data(args.source_run)
    candidates = pd.read_csv(args.source_run / "patching" / "causal_candidates.csv")
    paths = pc.ensure_run_dirs(args.run_dir)
    model, tokenizer, device, _, meta = load_model(args.model, args.batch_size)
    n_layers = meta["n_layers"]
    _, bands = stage07.windows_for((args.layer,), n_layers, args.layer_window, False)
    band = bands[args.layer]

    builder = pc.PromptBuilder(corpus, negatives)
    source = stage14.StateSource(model, tokenizer, device, builder, src)
    d_model = model.config.hidden_size
    vectors, used = build_vectors(source, candidates, args.contexts, n_layers, d_model, band)
    np.savez_compressed(paths["recovery"] / "matched_meandiff_vectors.npz",
                        **{f"{c}__{k}": v.astype(np.float16) for (c, k), v in vectors.items()})
    pd.DataFrame([(c, f) for c, fs in used.items() for f in fs],
                 columns=["context", "fact_id"]).to_csv(
        paths["recovery"] / "matched_meandiff_items.csv", index=False)

    e2 = stage07.POSITIONS.index("E2")

    def margin(kind, ctx, fid, truth, para, letter, alpha):
        rec = builder.make(fid, ctx, "DEVDEV", truth, para, letter)
        pos = pc.semantic_token_positions(tokenizer, rec["prompt"], rec["a_text"],
                                          rec["b_text"])["E2"]
        adds = [(L, pos, vectors[(ctx, kind)][L, e2], alpha) for L in band]
        raw = pc.add_vector_margin(model, tokenizer, device, rec["prompt"], adds)
        return stage07.semantic_margin(raw, letter)

    validation = corpus.loc[corpus.split == "validation", "fact_id"].astype(str).tolist()
    validation = validation[: args.tuning_facts]
    rows = []
    for ctx, kind, alpha in product(args.contexts, KINDS, args.alphas):
        for fid, truth, letter in product(validation, (1, 0), ("A", "B")):
            m = margin(kind, ctx, fid, truth, 0, letter, alpha)
            rows.append({"fact_id": fid, "context": ctx, "vector_kind": kind, "truth": truth,
                         "yes_letter": letter, "layer": args.layer,
                         "layer_window": args.layer_window, "alpha": alpha,
                         "yes_minus_no_margin": m,
                         "correct": stage07.correct_from_margin(m, truth)})
    tuning = pd.DataFrame(rows)
    tuning.to_csv(paths["recovery"] / "vector_tuning_validation.csv", index=False)
    acc = (tuning.groupby(["context", "vector_kind", "alpha", "truth"]).correct.mean()
                 .unstack("truth").rename(columns={0: "different_accuracy", 1: "same_accuracy"})
                 .reset_index())
    acc["balanced_accuracy"] = (acc.different_accuracy + acc.same_accuracy) / 2
    best = (acc.sort_values(["balanced_accuracy", "different_accuracy", "alpha"],
                            ascending=[False, False, True])
               .groupby(["context", "vector_kind"]).head(1))
    best.insert(2, "layer", args.layer)
    best.to_csv(paths["recovery"] / "vector_hyperparameters_selected.csv", index=False)
    print(best.to_string(index=False))
    edge = best[best.alpha == max(args.alphas)]
    if len(edge):
        print("WARNING: alpha at the top of the grid for", edge[["context", "vector_kind"]]
              .to_dict("records"), "- extend --alphas")

    test = corpus.loc[corpus.split == "test", "fact_id"].astype(str).tolist()
    test = test[: args.max_test_facts] if args.max_test_facts else test
    rows = []
    for r in best.itertuples():
        for fid, truth, para, letter in product(test, (1, 0), (0, 1, 2), ("A", "B")):
            m = margin(r.vector_kind, r.context, fid, truth, para, letter, float(r.alpha))
            rows.append({"fact_id": fid, "context": r.context, "split": "test", "truth": truth,
                         "paraphrase_id": para, "yes_letter": letter,
                         "vector_kind": r.vector_kind, "layer": args.layer,
                         "layer_window": args.layer_window, "alpha": float(r.alpha),
                         "yes_minus_no_margin": m,
                         "correct": stage07.correct_from_margin(m, truth)})
        print(f"test done: {r.context} {r.vector_kind} alpha {r.alpha}")
    out = pd.DataFrame(rows)
    out.to_csv(paths["recovery"] / "vector_recovery_test.csv", index=False)
    print(out.groupby(["context", "vector_kind", "truth"]).correct.mean().unstack().to_string())


if __name__ == "__main__":
    main()
