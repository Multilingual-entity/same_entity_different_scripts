"""Does the sensitivity direction matter when true matches are rare?

Merging duplicates or verifying a match is an accept/reject decision over a pool where most
candidate pairs are different people. With a share pi of true matches, an operating point
with per-prompt rates (TPR, FPR) has

    precision = pi TPR / (pi TPR + (1 - pi) FPR)

so a low false-same rate matters more the rarer the matches. For each run and prevalence this
reports, on the held-out Dev--Dev test entities (ties count as errors, the pipeline rule):

  raw         the unmodified model (margin > 0)
  offset      the constant chosen by stage 07's rule (recheck_headlines.offset_same_rule)
  direction   the sensitivity direction
  raw@prec    the raw margin at its best threshold among those reaching at least the
              direction's precision: its recall (a test-curve diagnostic, as the matched-FPR
              comparison is)

and the direction's recall gain over raw@prec, with an entity-clustered bootstrap interval.

    python analysis/prevalence_precision.py --results results
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import recheck_headlines as rh

sys.stdout.reconfigure(encoding="utf-8")
PREVALENCES = (0.2, 0.1, 0.02)


def rates(d, shift=0.0):
    m = d.yes_minus_no_margin.to_numpy() + shift
    y = d.truth.to_numpy()
    return float((m[y == 1] > 0).mean()), float((m[y == 0] >= 0).mean())


def precision(tpr, fpr, pi):
    den = pi * tpr + (1 - pi) * fpr
    return pi * tpr / den if den > 0 else np.nan


def recall_at_precision(base, target, pi):
    """Highest raw-margin recall over thresholds whose precision reaches target."""
    pos = base[base.truth == 1].yes_minus_no_margin.to_numpy()
    neg = base[base.truth == 0].yes_minus_no_margin.to_numpy()
    th = np.r_[np.unique(np.r_[pos, neg]), np.inf]
    tpr = (pos[None, :] > th[:, None]).mean(1)
    fpr = (neg[None, :] >= th[:, None]).mean(1)
    den = pi * tpr + (1 - pi) * fpr
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(den > 0, pi * tpr / den, np.nan)
    ok = prec >= target - 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def runs(R: Path, read):
    out = []
    c = read(R / "qwen_mr/data/corpus.csv")
    b = read(R / "qwen_mr/tables/behavior.csv")
    s = read(R / "qwen_mr_sens/recovery/vector_recovery_test.csv")
    s = s[s.vector_kind == "jacobian"]
    for ctx in ("mr", "en"):
        out.append(("Qwen, Marathi corpus", ctx, c, b, s[s.context == ctx], "own direction"))
    c = read(R / "qwen_ml/data/corpus.csv")
    b = read(R / "qwen_ml/tables/behavior.csv")
    s = read(R / "qwen_ml/recovery_transfer/vector_transfer_DEVDEV_test.csv")
    for ctx in ("ml", "en"):
        out.append(("Qwen, Malayalam corpus", ctx, c, b, s[s.context == ctx], "Marathi direction, unchanged"))
    c = read(R / "mistral24_either/data/corpus.csv")
    b = read(R / "mistral24_either/tables/behavior.csv")
    s = read(R / "mistral24_sens/recovery/vector_recovery_test.csv")
    s = s[s.vector_kind == "jacobian"]
    for ctx in ("mr", "en"):
        out.append(("Mistral (provisional)", ctx, c, b, s[s.context == ctx], "own direction"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=rh.DRAWS)
    args = ap.parse_args()
    read = lambda p: pd.read_csv(p, dtype={"fact_id": str})
    rows = []
    for name, ctx, corpus, beh, treated, note in runs(args.results, read):
        test = sorted(set(corpus[corpus.split == "test"].fact_id))
        tune = list(corpus[corpus.split == "validation"].fact_id)[:60]
        base = beh[(beh.context == ctx) & (beh.condition == "DEVDEV") & beh.fact_id.isin(test)]
        treated = treated[treated.fact_id.isin(test)]
        c = rh.offset_same_rule(beh, ctx, tune)
        g0 = {k: d for k, d in base.groupby("fact_id")}
        g1 = {k: d for k, d in treated.groupby("fact_id")}
        ids = [k for k in test if k in g0 and k in g1]
        pts = {"raw": rates(base), "offset": rates(base, c), "direction": rates(treated)}
        print(f"\n=== {name}, {ctx} prompts, {len(ids)} test entities ({note}); offset c={c:+.2f} ===")
        print("  rates (TPR / false-same): " + "; ".join(
            f"{k} {t:.3f} / {f:.3f}" for k, (t, f) in pts.items()))
        print(f"  {'1 match in':>11} {'raw P':>7} {'offset P':>9} {'dir P':>7} "
              f"{'dir R':>7} {'raw R @ dir P':>14}   recall gain [95%]")
        rng = np.random.default_rng(rh.SEED)
        for pi in PREVALENCES:
            pr = {k: precision(t, f, pi) for k, (t, f) in pts.items()}
            target = pr["direction"]
            r_raw = recall_at_precision(base, target, pi)
            gain = pts["direction"][0] - r_raw
            draws = []
            for _ in range(args.draws):
                sel = rng.choice(ids, len(ids))
                b_ = pd.concat([g0[k] for k in sel])
                t_ = pd.concat([g1[k] for k in sel])
                tp, fp = rates(t_)
                draws.append(tp - recall_at_precision(b_, precision(tp, fp, pi), pi))
            lo, hi = np.quantile(draws, [0.025, 0.975])
            flag = "*" if lo > 0 or hi < 0 else ""
            print(f"  {round(1 / pi):>11} {pr['raw']:>7.3f} {pr['offset']:>9.3f} {target:>7.3f} "
                  f"{pts['direction'][0]:>7.3f} {r_raw:>14.3f}   {gain:+.3f} [{lo:+.3f}, {hi:+.3f}] {flag}")
            rows.append(dict(run=name, context=ctx, one_in=round(1 / pi), raw_precision=pr["raw"],
                             offset_precision=pr["offset"], direction_precision=target,
                             direction_recall=pts["direction"][0], raw_recall_at_dir_precision=r_raw,
                             offset_recall=pts["offset"][0], recall_gain=gain, lo=lo, hi=hi))
    path = args.results / "prevalence_precision.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
