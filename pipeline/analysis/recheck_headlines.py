"""Recompute every headline number of the 3 November server runs from the saved files.

The numbers were first read from terminal output of one-off scripts. This file is those
scripts, saved, run against the copied result folders, so each number in the paper has a
script that reproduces it. Bootstraps use the same seed and draw order as the originals.

    python analysis/recheck_headlines.py --root <folder holding results/>

Sections
  A  sensitivity direction, Marathi run: test accuracy, the offset chosen by the same
     rule, the best threshold at the same false-positive rate, entity AUROC, intervals
  B  the same direction applied to Lat--Lat (the control)
  C  the Marathi vectors applied unchanged to Malayalam: sensitivity and mean-difference
  D  late-to-early patching: layer pair chosen on train+validation, reported on test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
SEED = 20260813
DRAWS = 2000


def auc(p, n) -> float:
    r = pd.Series(np.r_[p, n]).rank().to_numpy()
    return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def entity(d: pd.DataFrame, ids) -> pd.DataFrame:
    return d.groupby(["fact_id", "truth"]).yes_minus_no_margin.mean().unstack().loc[ids]


def tpr(d, shift=0.0):
    return float(((d[d.truth == 1].yes_minus_no_margin + shift) > 0).mean())


def fpr(d, shift=0.0):
    return float(((d[d.truth == 0].yes_minus_no_margin + shift) > 0).mean())


def best_threshold_tpr(base: pd.DataFrame, max_fpr: float) -> float:
    """Highest base TPR at FPR <= max_fpr over every threshold (a test-curve diagnostic)."""
    negs = base[base.truth == 0].yes_minus_no_margin.to_numpy()
    pos = base[base.truth == 1].yes_minus_no_margin.to_numpy()
    return max(float((pos > th).mean()) for th in np.r_[np.sort(negs), negs.max() + 1]
               if (negs > th).mean() <= max_fpr + 1e-12)


def offset_same_rule(beh: pd.DataFrame, ctx: str, tune: list) -> float:
    """Stage 07's selection rule applied to a constant: balanced accuracy on the first 60
    validation facts, paraphrase 0, both answer keys; ties to higher DIFFERENT accuracy,
    then the smaller constant."""
    v = beh[(beh.context == ctx) & (beh.condition == "DEVDEV") & beh.fact_id.isin(tune)
            & (beh.paraphrase_id == 0)]
    best = None
    for c in np.linspace(-20, 20, 4001):
        t, n = tpr(v, c), 1 - fpr(v, c)
        key = ((t + n) / 2, n, -abs(c))
        if best is None or key > best[0]:
            best = (key, float(c))
    return best[1]


def compare(base: pd.DataFrame, treated: pd.DataFrame, ids: list, rng) -> dict:
    """AUROC gain and TPR gain over the best threshold at the treated FPR, with intervals."""
    e0, e1 = entity(base, ids), entity(treated, ids)
    g0 = {k: d for k, d in base.groupby("fact_id")}
    g1 = {k: d for k, d in treated.groupby("fact_id")}

    def matched(sel):
        a = pd.concat([g0[k] for k in sel])
        b = pd.concat([g1[k] for k in sel])
        return tpr(b) - best_threshold_tpr(a, fpr(b))

    d_auc, d_tpr = [], []
    for _ in range(DRAWS):
        sel = list(rng.choice(ids, len(ids)))
        d_auc.append(auc(e1.loc[sel, 1].values, e1.loc[sel, 0].values)
                     - auc(e0.loc[sel, 1].values, e0.loc[sel, 0].values))
        d_tpr.append(matched(sel))
    return dict(auc0=auc(e0[1].values, e0[0].values), auc1=auc(e1[1].values, e1[0].values),
                auc_ci=np.quantile(d_auc, [0.025, 0.975]), tpr_gain=matched(ids),
                tpr_ci=np.quantile(d_tpr, [0.025, 0.975]))


def show(label: str, r: dict) -> None:
    print(f"    {label}: AUROC {r['auc0']:.3f} -> {r['auc1']:.3f}, gain "
          f"{r['auc1'] - r['auc0']:+.3f} [{r['auc_ci'][0]:+.3f}, {r['auc_ci'][1]:+.3f}] | "
          f"TPR over best threshold at matched FPR {r['tpr_gain']:+.3f} "
          f"[{r['tpr_ci'][0]:+.3f}, {r['tpr_ci'][1]:+.3f}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()
    R = args.root / "results"
    read = lambda p: pd.read_csv(p, dtype={"fact_id": str})

    # ---------------------------------------------------------------- A
    corpus = read(R / "qwen_mr/data/corpus.csv")
    beh = read(R / "qwen_mr/tables/behavior.csv")
    test = sorted(set(corpus[corpus.split == "test"].fact_id))
    tune = list(corpus[corpus.split == "validation"].fact_id)[:60]
    sens = read(R / "qwen_mr_sens/recovery/vector_recovery_test.csv")
    sel = pd.read_csv(R / "qwen_mr_sens/recovery/vector_hyperparameters_selected.csv")
    tuned = read(R / "qwen_mr_sens/recovery/vector_tuning_validation.csv")
    print("A. sensitivity direction, Marathi run, 120 test entities")
    print(f"   tuning facts = first 60 validation facts: {set(tuned.fact_id) == set(tune)}")
    print("   selected:", sel[["context", "layer", "alpha", "same_accuracy",
                                 "different_accuracy"]].to_dict("records"))
    rng = np.random.default_rng(SEED)
    for ctx in ("mr", "en"):
        t = beh[(beh.context == ctx) & (beh.condition == "DEVDEV") & beh.fact_id.isin(test)]
        j = sens[(sens.context == ctx) & (sens.vector_kind == "jacobian")]
        c = offset_same_rule(beh, ctx, tune)
        print(f"  {ctx}: unmodified TPR {tpr(t):.3f} FPR {fpr(t):.3f} | direction TPR {tpr(j):.3f} "
              f"FPR {fpr(j):.3f} | offset by the same rule c={c:+.2f} TPR {tpr(t, c):.3f} "
              f"FPR {fpr(t, c):.3f} | best threshold at the direction's FPR TPR "
              f"{best_threshold_tpr(t, fpr(j)):.3f}")
        show(ctx, compare(t, j, test, rng))

    # ---------------------------------------------------------------- B
    print("\nB. the same direction applied to Lat--Lat (control), 120 test entities")
    ll = read(R / "qwen_mr_sens_ll/recovery/vector_recovery_test.csv")
    sel_ll = pd.read_csv(R / "qwen_mr_sens_ll/recovery/vector_hyperparameters_selected.csv")
    print("   selected:", sel_ll[["context", "layer", "alpha"]].to_dict("records"))
    rng = np.random.default_rng(SEED)
    for ctx in ("mr", "en"):
        t = beh[(beh.context == ctx) & (beh.condition == "LATLAT") & beh.fact_id.isin(test)]
        j = ll[(ll.context == ctx) & (ll.vector_kind == "jacobian")]
        print(f"  {ctx}: Lat--Lat TPR {tpr(t):.3f} -> {tpr(j):.3f}, FPR {fpr(t):.3f} -> {fpr(j):.3f}")
        e0, e1 = entity(t, test), entity(j, test)
        d = [auc(e1.loc[i, 1].values, e1.loc[i, 0].values) - auc(e0.loc[i, 1].values, e0.loc[i, 0].values)
             for i in (list(rng.choice(test, len(test))) for _ in range(DRAWS))]
        print(f"    Lat--Lat AUROC {auc(e0[1].values, e0[0].values):.3f} -> "
              f"{auc(e1[1].values, e1[0].values):.3f}, gain CI "
              f"[{np.quantile(d, .025):+.3f}, {np.quantile(d, .975):+.3f}]")

    # ---------------------------------------------------------------- C
    print("\nC. Marathi vectors applied unchanged to Malayalam, 76 test entities")
    mlc = read(R / "qwen_ml/data/corpus.csv")
    mlb = read(R / "qwen_ml/tables/behavior.csv")
    mtest = sorted(set(mlc[mlc.split == "test"].fact_id))
    rng = np.random.default_rng(SEED)
    for name, f in (("sensitivity", "vector_transfer_DEVDEV_test.csv"),
                    ("mean-difference", "meandiff_vector_transfer_DEVDEV_test.csv")):
        v = read(R / "qwen_ml/recovery_transfer" / f)
        for ctx in ("ml", "en"):
            t = mlb[(mlb.context == ctx) & (mlb.condition == "DEVDEV") & mlb.fact_id.isin(mtest)]
            j = v[v.context == ctx]
            print(f"  {name:15} {ctx}: TPR {tpr(t):.3f} -> {tpr(j):.3f}, "
                  f"FPR {fpr(t):.3f} -> {fpr(j):.3f}")
            show(f"{name} {ctx}", compare(t, j, mtest, rng))
    v = read(R / "qwen_ml/recovery_transfer/vector_transfer_LATLAT_test.csv")
    for ctx in ("ml", "en"):
        t = mlb[(mlb.context == ctx) & (mlb.condition == "LATLAT") & mlb.fact_id.isin(mtest)]
        j = v[v.context == ctx]
        print(f"  mean-difference Lat--Lat control {ctx}: TPR {tpr(t):.3f} -> {tpr(j):.3f}, "
              f"FPR {fpr(t):.3f} -> {fpr(j):.3f}")

    # ---------------------------------------------------------------- D
    print("\nD. late-to-early patching, norm-matched, pair chosen on train+validation")
    rows = read(R / "qwen_mr/patching/late_to_early_E2_normmatch.csv")
    rows = rows.drop_duplicates(["fact_id", "context", "truth", "source_layer", "target_layer"])
    for ctx in ("mr", "en"):
        d = rows[rows.context == ctx]
        g = d[d.split != "test"].pivot_table(index=["target_layer", "source_layer"],
                                             columns="truth", values="delta_margin")
        g["selective"] = g[1] - g[0].clip(lower=0)
        t_, s_ = g["selective"].idxmax()
        te = d[(d.split == "test") & (d.target_layer == t_) & (d.source_layer == s_)]
        n_sel = d[d.split != "test"].fact_id.nunique()
        print(f"  {ctx}: chosen on {n_sel} non-test items: {s_} -> {t_} (SAME "
              f"{g.loc[(t_, s_), 1]:+.2f}, DIFFERENT {g.loc[(t_, s_), 0]:+.2f}) | test "
              f"({te.fact_id.nunique()}): SAME {te[te.truth == 1].delta_margin.mean():+.2f}, "
              f"DIFFERENT {te[te.truth == 0].delta_margin.mean():+.2f}, SAME accuracy "
              f"{te[te.truth == 1].patched_correct.mean():.2f}")


if __name__ == "__main__":
    main()
