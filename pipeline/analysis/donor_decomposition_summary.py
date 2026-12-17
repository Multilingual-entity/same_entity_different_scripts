"""Contrasts and separation for pipeline/18_donor_decomposition.py.

Per context:
  1. Mean margin change (positive = towards SAME) by donor, layer and answer.
  2. Per-item contrasts over a band, with item-clustered 95% intervals:
       identity = correct_LL - same_answer_LL
       relation = same_answer_LL - opposite_answer_LL
       script   = same_answer_LL - same_answer_DD
     The band is either given (--band 15-17) or chosen as the three-layer band with the
     largest identity contrast on non-test items (--select-band), then reported on test.
  3. Separation: for each donor, the AUROC between SAME and DIFFERENT patched margins
     over the items that have both, against the unpatched AUROC. A donor that only
     moves the threshold leaves it unchanged; one that adds evidence raises it.
  4. With --directions in stage 18: how much of the correct donor's effect lies along
     the general direction, for SAME and for DIFFERENT targets.

    python analysis/donor_decomposition_summary.py --run-dir <results>/qwen_mr --select-band
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20260813
DRAWS = 2000
CONTRASTS = {"identity": ("correct_LL", "same_answer_LL"),
             "relation": ("same_answer_LL", "opposite_answer_LL"),
             "script": ("same_answer_LL", "same_answer_DD")}


def rng_for(*key):
    digest = hashlib.sha256("|".join(map(str, key)).encode()).digest()[:8]
    return np.random.default_rng(SEED + int.from_bytes(digest, "big") % 2 ** 32)


def boot(values: np.ndarray, *key):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float(np.mean(values)) if len(values) else float("nan"), float("nan"), float("nan")
    rng = rng_for(*key)
    draws = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(DRAWS)]
    return float(values.mean()), *map(float, np.quantile(draws, [0.025, 0.975]))


def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank(method="average").to_numpy()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def contrast_values(frame, layers, truth, a, b):
    """Per-item mean over the band of donor a minus donor b, for one answer."""
    sub = frame[frame.layer.isin(layers) & (frame.truth == truth)]
    piv = sub.pivot_table(index="fact_id", columns="donor", values="delta_margin", aggfunc="mean")
    if a not in piv or b not in piv:
        return np.array([])
    return (piv[a] - piv[b]).dropna().to_numpy()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--band", default=None, help="e.g. 15-17")
    ap.add_argument("--select-band", action="store_true",
                    help="choose the 3-layer band with the largest identity contrast on "
                         "non-test items and report it on test")
    ap.add_argument("--report-split", default="test")
    args = ap.parse_args()
    d = pd.read_csv(args.run_dir / "patching" / "donor_decomposition.csv",
                    dtype={"fact_id": str})
    rows = []
    for ctx, frame in d.groupby("context"):
        print(f"\n===== {args.run_dir.name}, {ctx} prompts =====")
        noise = frame[frame.donor == "own_state"].delta_margin.abs()
        if len(noise):
            print(f"  noise floor (own saved state): median |delta| {noise.median():.3f}, "
                  f"99th pct {noise.quantile(0.99):.3f}")
        # 1. profile
        prof = frame.groupby(["truth", "donor", "layer"]).delta_margin.mean().unstack("layer")
        print("  mean margin change by donor and layer (+ = towards SAME):")
        print(prof.round(2).to_string())

        # band
        if args.band:
            lo, hi = map(int, args.band.split("-"))
            band = list(range(lo, hi + 1))
            how = "given"
        elif args.select_band:
            off = frame[frame.split != args.report_split]
            layers = sorted(frame.layer.unique())
            best, best_v = None, -np.inf
            for start in layers:
                cand = [l for l in range(start, start + 3)]
                if not set(cand) <= set(layers):
                    continue
                v = contrast_values(off, cand, 1, *CONTRASTS["identity"])
                if len(v) and v.mean() > best_v:
                    best, best_v = cand, v.mean()
            if best is None:
                raise SystemExit("no non-test items to select a band on; pass --band")
            band, how = best, "chosen on non-test items"
        else:
            raise SystemExit("pass --band or --select-band")
        rep = frame[frame.split == args.report_split]
        print(f"  band {band[0]}-{band[-1]} ({how}); reported on {args.report_split}, "
              f"{rep.fact_id.nunique()} items")

        # 2. contrasts
        for truth in (1, 0):
            label = "SAME" if truth else "DIFFERENT"
            for name, (a, b) in CONTRASTS.items():
                v = contrast_values(rep, band, truth, a, b)
                m, lo_, hi_ = boot(v, ctx, name, truth)
                flag = "  excludes 0" if (lo_ > 0 or hi_ < 0) else ""
                print(f"    {label:9} {name:8} {m:+.2f} [{lo_:+.2f}, {hi_:+.2f}] n={len(v)}{flag}")
                rows.append(dict(context=ctx, quantity=f"{name} ({label})", band=f"{band[0]}-{band[-1]}",
                                 mean=m, lo=lo_, hi=hi_, n=len(v)))

        # 3. separation
        sub = rep[rep.layer.isin(band)]
        per = sub.groupby(["fact_id", "truth", "donor"]).patched_margin.mean().unstack("donor")
        base = sub.groupby(["fact_id", "truth"]).baseline_margin.first()
        print("  SAME-versus-DIFFERENT separation (AUROC over items with both answers):")
        b_auc = auc(base.xs(1, level="truth"), base.xs(0, level="truth"))
        print(f"    unpatched           {b_auc:.3f}")
        rows.append(dict(context=ctx, quantity="AUROC unpatched", mean=b_auc))
        for donor in per.columns:
            col = per[donor]
            a_ = auc(col.xs(1, level="truth").dropna(), col.xs(0, level="truth").dropna())
            print(f"    {donor:20} {a_:.3f}")
            rows.append(dict(context=ctx, quantity=f"AUROC {donor}", mean=a_))

        # 4. along / across the general direction
        if {"along_general", "across_general", "correct_LL"} <= set(rep.donor):
            for truth in (1, 0):
                s = rep[rep.layer.isin(band) & (rep.truth == truth)]
                m = s.groupby("donor").delta_margin.mean()
                share = m["along_general"] / m["correct_LL"] if m["correct_LL"] else float("nan")
                print(f"    {'SAME' if truth else 'DIFFERENT':9} correct {m['correct_LL']:+.2f} = "
                      f"along general {m['along_general']:+.2f} + across {m['across_general']:+.2f}"
                      f" (non-additive remainder {m['correct_LL'] - m['along_general'] - m['across_general']:+.2f});"
                      f" along share {share:.2f}")
    out = args.run_dir / "patching" / "donor_decomposition_summary.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
