"""Section A of recheck_headlines.py for any run: the sensitivity direction against the
unmodified model, the offset chosen by stage 07's rule, the best threshold at the
direction's false-positive rate, and entity AUROC, with intervals.

    python analysis/sens_direction_check.py --results results --base mistral24_either \
        --sens mistral24_sens --contexts mr en
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import recheck_headlines as rh

sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--sens", required=True)
    ap.add_argument("--contexts", nargs="+", default=["mr", "en"])
    ap.add_argument("--tuning-facts", type=int, default=60)
    args = ap.parse_args()
    read = lambda p: pd.read_csv(p, dtype={"fact_id": str})
    B, S = args.results / args.base, args.results / args.sens

    corpus = read(B / "data/corpus.csv")
    beh = read(B / "tables/behavior.csv")
    test = sorted(set(corpus[corpus.split == "test"].fact_id))
    tune = list(corpus[corpus.split == "validation"].fact_id)[:args.tuning_facts]
    sens = read(S / "recovery/vector_recovery_test.csv")
    sel = pd.read_csv(S / "recovery/vector_hyperparameters_selected.csv")
    tuned = read(S / "recovery/vector_tuning_validation.csv")
    print(f"{args.sens}: {len(test)} test entities")
    print(f"   tuning facts = first {args.tuning_facts} validation facts: "
          f"{set(tuned.fact_id) == set(tune)}")
    print("   selected:", sel[["context", "layer", "alpha", "same_accuracy",
                                 "different_accuracy"]].to_dict("records"))
    if "alpha" in tuned:
        print("   validation grid (balanced accuracy by alpha):")
        g = tuned.groupby(["context", "alpha"]).apply(
            lambda d: (rh.tpr(d) + 1 - rh.fpr(d)) / 2, include_groups=False)
        print(g.unstack(0).round(3).to_string())
    rng = np.random.default_rng(rh.SEED)
    for ctx in args.contexts:
        t = beh[(beh.context == ctx) & (beh.condition == "DEVDEV") & beh.fact_id.isin(test)]
        j = sens[(sens.context == ctx) & (sens.vector_kind == "jacobian")]
        c = rh.offset_same_rule(beh, ctx, tune)
        print(f"  {ctx}: unmodified TPR {rh.tpr(t):.3f} FPR {rh.fpr(t):.3f} | direction TPR "
              f"{rh.tpr(j):.3f} FPR {rh.fpr(j):.3f} | offset by the same rule c={c:+.2f} TPR "
              f"{rh.tpr(t, c):.3f} FPR {rh.fpr(t, c):.3f} | best threshold at the direction's "
              f"FPR TPR {rh.best_threshold_tpr(t, rh.fpr(j)):.3f}")
        rh.show(ctx, rh.compare(t, j, test, rng))


if __name__ == "__main__":
    main()
