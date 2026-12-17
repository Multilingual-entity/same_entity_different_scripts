"""Is the probe's gain over the calibration offset just string similarity?

tab:calvsprobe reports the E2 probe at 0.933 against a validation-chosen offset at 0.879,
+0.054 [0.017, 0.092], on Dev--Dev test entities. strong_surface_baseline.py shows string
classifiers reach the same accuracy as the probe. If a string classifier also beats the
offset by about as much, the probe-over-offset gain says the label is recoverable, not
that the model holds something the strings do not.

On the tab:calvsprobe unit (Dev--Dev, test entities with both truths, six prompt margins
averaged per entity and truth) this reports, with the same entity-clustered bootstrap as
calibration_extension.py:

  raw, offset, probe            as calibration_extension.py prints them (reproduction)
  string_<kind>                 the strong_surface_baseline.py classifiers, fitted on train
  margin+string                 logistic regression of truth on [model margin, strongest
                                string score], fitted on validation entities: does the
                                model's own margin add anything to the strings?
  paired differences            string minus offset, probe minus string, margin+string
                                minus string

    python analysis/string_vs_offset.py --results results --run qwen_mr --context mr --probe-suffix _e2
    python analysis/string_vs_offset.py --results results --run qwen_ml --context ml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

import calibration_extension as ce
import strong_surface_baseline as sb

sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--context", required=True)
    ap.add_argument("--probe-position", default="E2")
    ap.add_argument("--probe-suffix", default="")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    run_dir = args.results / args.run

    # model side, exactly as calibration_extension.py
    corpus, beh = ce.load(run_dir, None)
    va = ce.entity_frame(beh, args.context, "DEVDEV", "validation")
    te = ce.entity_frame(beh, args.context, "DEVDEV", "test")
    yv, yt = va.truth.to_numpy(int), te.truth.to_numpy(int)
    mv, mt = va.margin.to_numpy(), te.margin.to_numpy()
    ids = te.fact_id.to_numpy()
    preds = {"raw": (mt > 0).astype(int)}
    c = ce.best_offset(mv, yv)
    preds["offset"] = (mt + c > 0).astype(int)
    p, layer = ce.probe_predictions(run_dir, args.context, args.probe_position,
                                    args.probe_suffix, te)
    if p is not None:
        preds[f"probe_{args.probe_position}"] = p

    # string side, exactly as strong_surface_baseline.py
    corpus["fact_id"] = corpus.fact_id.astype(str)
    neg = pd.read_csv(run_dir / "data/hard_negative_map.csv", dtype=str)
    d, cols = sb.add_features(sb.pair_frame(corpus, neg))
    train, val = d[d.split == "train"], d[d.split == "validation"]
    models = {k: sb.fit(k, train[cols[k]], train.y) for k in cols}
    vscore = {k: balanced_accuracy_score(val.y, models[k].predict(val[cols[k]])) for k in models}
    best = max(vscore, key=vscore.get)
    key = d.set_index(["fact_id", "y"])

    def string_on(frame, kind):
        rows = key.loc[list(zip(frame.fact_id, frame.truth))]
        return models[kind].predict_proba(rows[cols[kind]])[:, 1]

    for kind in ("five", "phonetic", best):
        preds[f"string_{kind}"] = (string_on(te, kind) > 0.5).astype(int)
    sv, st = string_on(va, best), string_on(te, best)
    stack = LogisticRegression(max_iter=2000).fit(np.c_[mv, sv], yv)
    preds["margin+string"] = (stack.predict_proba(np.c_[mt, st])[:, 1] > 0.5).astype(int)

    print(f"=== {args.run}, {args.context} prompts, Dev--Dev, {len(np.unique(ids))} test "
          f"entities (tab:calvsprobe unit); strongest string on validation: {best} ===")
    print(f"  {'rule':22}{'BA':>7}{'TPR':>7}{'FPR':>7}")
    rows = []
    for name, pr in preds.items():
        tpr, fpr = ce.rates(pr, yt)
        ba = ce.bal_acc(pr, yt)
        print(f"  {name:22}{ba:>7.3f}{tpr:>7.3f}{fpr:>7.3f}")
        rows.append(dict(rule=name, value=ba, tpr=tpr, fpr=fpr))
    print(f"  offset c={c:+.2f}; probe layer {layer}")

    print("  paired differences in balanced accuracy, entity-clustered 95% intervals:")
    probe = f"probe_{args.probe_position}"
    pairs = [("offset", "raw"), (probe, "offset")]
    pairs += [(f"string_{k}", "offset") for k in dict.fromkeys(("five", "phonetic", best))]
    pairs += [(probe, f"string_{best}"), ("margin+string", f"string_{best}")]
    for a, b in pairs:
        if a not in preds or b not in preds:
            continue
        pa, pb = preds[a], preds[b]
        point = ce.bal_acc(pa, yt) - ce.bal_acc(pb, yt)
        lo, hi = ce.paired_boot(lambda s: ce.bal_acc(pa[s], yt[s]) - ce.bal_acc(pb[s], yt[s]),
                                ids, ce.SEED)
        flag = "*" if lo > 0 or hi < 0 else ""
        print(f"    {a} minus {b}: {point:+.3f} [{lo:+.3f}, {hi:+.3f}] {flag}")
        rows.append(dict(rule=f"{a}-{b}", value=point, lo=lo, hi=hi))
    out = args.out or run_dir / "tables" / f"string_vs_offset_{args.context}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
