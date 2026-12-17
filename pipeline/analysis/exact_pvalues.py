"""Two checks the 2026-11-04 review asked for, from the saved files (CPU only).

1. P1 at more than one operating point. The matched-FPR comparison sets the raw-margin
   threshold at the direction's false-same rate (1.1% in Qwen Marathi), which a handful of
   DIFFERENT prompts determine. Here both the directed and the raw margins are swept, and
   the recall gain is reported at false-same budgets of 1, 2 and 5 percent, with the
   partial AUROC up to 5 percent (normalised by 0.05). Prompt level, ties count as errors.

2. Exact bootstrap p-values (two-sided, 2 min(P(d <= 0), P(d >= 0)), 2000 entity-clustered
   draws) for the rows multiplicity.py could only approximate: the three that sat near the
   BH cut and the asymmetric Malayalam transfer row.

    python analysis/exact_pvalues.py --results results
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import calibration_extension as ce
import donor_similarity_check as dsc
import recheck_headlines as rh

sys.stdout.reconfigure(encoding="utf-8")
BUDGETS = (0.01, 0.02, 0.05)


def boot_p(draws) -> float:
    d = np.asarray(draws)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(min(1.0, max(p, 1 / (len(d) + 1))))


def roc(m_pos, m_neg):
    th = np.r_[-np.inf, np.unique(np.r_[m_pos, m_neg]), np.inf]
    tpr = (m_pos[None, :] > th[:, None]).mean(1)
    fpr = (m_neg[None, :] >= th[:, None]).mean(1)
    return tpr, fpr


def tpr_at(tpr, fpr, b):
    ok = fpr <= b + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def pauc(tpr, fpr, b):
    o = np.argsort(fpr, kind="stable")
    f, t = fpr[o], np.maximum.accumulate(tpr[o])
    grid = np.linspace(0, b, 201)
    return float(np.trapz(np.interp(grid, f, t, left=0.0), grid) / b)


def stats(base, treated):
    out = {}
    curves = {}
    for k, d in (("raw", base), ("dir", treated)):
        y, m = d.truth.to_numpy(), d.yes_minus_no_margin.to_numpy()
        curves[k] = roc(m[y == 1], m[y == 0])
    for b in BUDGETS:
        out[f"recall gain @{b:.0%}"] = tpr_at(*curves["dir"], b) - tpr_at(*curves["raw"], b)
    out["pAUROC<=5% gain"] = pauc(*curves["dir"], 0.05) - pauc(*curves["raw"], 0.05)
    return out


def operating_points(R: Path, read) -> None:
    print("1. Recall gain of the direction over the raw margin at fixed false-same budgets")
    sets = []
    c = read(R / "qwen_mr/data/corpus.csv")
    b = read(R / "qwen_mr/tables/behavior.csv")
    s = read(R / "qwen_mr_sens/recovery/vector_recovery_test.csv")
    s = s[s.vector_kind == "jacobian"]
    sets += [("Qwen Marathi", ctx, c, b, s[s.context == ctx]) for ctx in ("mr", "en")]
    c = read(R / "qwen_ml/data/corpus.csv")
    b = read(R / "qwen_ml/tables/behavior.csv")
    s = read(R / "qwen_ml/recovery_transfer/vector_transfer_DEVDEV_test.csv")
    sets += [("Qwen Malayalam (transfer)", ctx, c, b, s[s.context == ctx]) for ctx in ("ml", "en")]
    c = read(R / "mistral24_either/data/corpus.csv")
    b = read(R / "mistral24_either/tables/behavior.csv")
    s = read(R / "mistral24_sens/recovery/vector_recovery_test.csv")
    s = s[s.vector_kind == "jacobian"]
    sets += [("Mistral (provisional)", ctx, c, b, s[s.context == ctx]) for ctx in ("mr", "en")]
    for name, ctx, corpus, beh, treated in sets:
        test = sorted(set(corpus[corpus.split == "test"].fact_id))
        base = beh[(beh.context == ctx) & (beh.condition == "DEVDEV") & beh.fact_id.isin(test)]
        g0 = {k: d for k, d in base.groupby("fact_id")}
        g1 = {k: d for k, d in treated.groupby("fact_id")}
        ids = [k for k in test if k in g0 and k in g1]
        point = stats(base, treated)
        rng = np.random.default_rng(rh.SEED)
        draws = {k: [] for k in point}
        for _ in range(rh.DRAWS):
            sel = rng.choice(ids, len(ids))
            st = stats(pd.concat([g0[k] for k in sel]), pd.concat([g1[k] for k in sel]))
            for k in st:
                draws[k].append(st[k])
        print(f"  {name}, {ctx} prompts ({len(ids)} entities)")
        for k, v in point.items():
            lo, hi = np.quantile(draws[k], [0.025, 0.975])
            flag = "*" if lo > 0 or hi < 0 else ""
            print(f"    {k:22} {v:+.3f} [{lo:+.3f}, {hi:+.3f}] p={boot_p(draws[k]):.4f} {flag}")


def specificity_test(R: Path, run: str, ctx: str, layers) -> None:
    d = pd.read_csv(R / run / "patching/causal_patching.csv", dtype={"fact_id": str})
    d["layer"] = pd.to_numeric(d.layer_or_window, errors="coerce")
    s = d[(d.truth == 1) & (d.context == ctx) & (d.split == "test") & d.layer.isin(layers)]
    c = s[(s.experiment == "single_factorial") & (s.site == "E2")
          & (s.source_condition == "LATLAT")].groupby("fact_id").delta_margin.mean()
    w = s[s.experiment == "wrong_entity_control"].groupby("fact_id").delta_margin.mean()
    v = (c - w).dropna().to_numpy()
    rng = dsc.rng_for(run, ctx, "exact p specificity")
    draws = [rng.choice(v, len(v)).mean() for _ in range(rh.DRAWS)]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    print(f"  specificity {run} {ctx} test {layers.start}-{layers.stop - 1}: {v.mean():+.2f} "
          f"[{lo:+.2f}, {hi:+.2f}] n={len(v)} p={boot_p(draws):.4f}")


def donor_intercept(R: Path, run: str, ctx: str, layers) -> None:
    f = dsc.item_frame(R / run, ctx, list(layers))
    y, x = f["diff"].to_numpy(), f[["d_sim_e1"]].to_numpy()
    rng = dsc.rng_for(run, ctx, "exact p intercept")
    n = len(y)
    draws = []
    for _ in range(rh.DRAWS):
        i = rng.integers(0, n, n)
        draws.append(dsc.ols(y[i], x[i])[0])
    lo, hi = np.quantile(draws, [0.025, 0.975])
    print(f"  donor intercept {run} {ctx}: {dsc.ols(y, x)[0]:+.2f} [{lo:+.2f}, {hi:+.2f}] "
          f"n={n} p={boot_p(draws):.4f}")


def string_minus_offset(R: Path, run: str, ctx: str) -> None:
    """Runs string_vs_offset.py with ce.paired_boot wrapped to report the exact p."""
    import string_vs_offset as svo
    orig = ce.paired_boot

    def with_p(values_fn, ids, seed):
        rng = np.random.default_rng(seed)
        uniq = np.unique(ids)
        idx = {u: np.flatnonzero(ids == u) for u in uniq}
        vals = [values_fn(np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))]))
                for _ in range(ce.DRAWS)]
        lo, hi = np.percentile(vals, [2.5, 97.5])
        print(f"      exact p={boot_p(vals):.4f}")
        return float(lo), float(hi)

    ce.paired_boot = with_p
    argv = sys.argv
    sys.argv = ["string_vs_offset.py", "--results", str(R), "--run", run, "--context", ctx,
                "--probe-suffix", "_e2" if run == "qwen_mr" else "",
                "--out", str(Path("/tmp") / f"svo_p_{run}_{ctx}.csv")]
    try:
        svo.main()
    finally:
        sys.argv, ce.paired_boot = argv, orig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--skip", nargs="*", default=[])
    args = ap.parse_args()
    read = lambda p: pd.read_csv(p, dtype={"fact_id": str})
    R = args.results
    if "ops" not in args.skip:
        operating_points(R, read)
    print("\n2. Exact bootstrap p-values for the borderline rows")
    specificity_test(R, "qwen_ml_either", "ml", range(15, 18))
    donor_intercept(R, "qwen_mr", "mr", range(15, 18))
    print("  string minus offset, qwen_mr en (each paired difference below prints its p first):")
    string_minus_offset(R, "qwen_mr", "en")


if __name__ == "__main__":
    main()
