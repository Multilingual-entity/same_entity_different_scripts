"""Intervals for report section 2.3 (late bias components, Qwen2.5 Marathi run).

1. Share of the Dev--Dev minus Lat--Lat bias shift carried by the top-3 components ranked on
   train (attn_24, mlp_26, mlp_24), on test, entity bootstrap of the ratio of means.
2. Whole-margin bias shift under English prompts (claimed: none).
3. Late-to-early patch, norm-matched (pair chosen on train+validation: Marathi 19 -> 15,
   English 20 -> 9), test: SAME and DIFFERENT mean margin change and the share of wrong
   SAME answers that flip, entity bootstrap.

    python analysis/section23_intervals.py <results>/qwen_mr <late_to_early_E2_normmatch.csv>
2000 draws, seed 20260813 (same as logit_attribution_summary.py).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import logit_attribution_summary as la  # noqa: E402

run = Path(sys.argv[1])
names, contrib, meta = la.load(run)


def ci(draws):
    return np.percentile(draws, [2.5, 97.5])


for ctx in ("mr", "en"):
    _, tr_bias, _, _ = la.shifts(contrib, meta, ctx, "DEVDEV", "LATLAT", "train")
    _, te_bias, _, _ = la.shifts(contrib, meta, ctx, "DEVDEV", "LATLAT", "test")
    top3 = np.argsort(tr_bias.mean(0))[:3]  # most negative on train
    rng = np.random.default_rng(la.SEED)
    n = te_bias.shape[0]
    share, whole = [], []
    for _ in range(la.DRAWS):
        b = te_bias[rng.integers(0, n, n)]
        whole.append(b.sum(1).mean())
        share.append(b[:, top3].sum(1).mean() / b.sum(1).mean())
    pt_whole = te_bias.sum(1).mean()
    pt_share = te_bias[:, top3].sum(1).mean() / pt_whole
    lo, hi = ci(whole)
    slo, shi = ci(share)
    print(f"{ctx}: test n={n}  whole bias shift {pt_whole:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
          f"top3 {[names[i] for i in top3]} share {pt_share:.2f} [{slo:.2f}, {shi:.2f}]")

def late_to_early(d, ctx, src, tgt):
    d = d[(d.context == ctx) & (d.split == "test") & (d.source_layer == src) & (d.target_layer == tgt)]
    s_delta = d[d.truth == 1].groupby("fact_id").delta_margin.mean()
    d_delta = d[d.truth == 0].groupby("fact_id").delta_margin.mean()
    wrong = d[(d.truth == 1) & (d.baseline_correct == 0)]
    flip = (wrong.patched_correct == 1).groupby(wrong.fact_id).agg(["sum", "count"])
    pts = {"SAME": s_delta.mean(), "DIFFERENT": d_delta.mean(),
           "flip": flip["sum"].sum() / flip["count"].sum()}
    rng = np.random.default_rng(la.SEED)
    bs = {k: [] for k in pts}
    for _ in range(la.DRAWS):
        bs["SAME"].append(s_delta.loc[rng.choice(s_delta.index.values, len(s_delta))].mean())
        bs["DIFFERENT"].append(d_delta.loc[rng.choice(d_delta.index.values, len(d_delta))].mean())
        f = flip.loc[rng.choice(flip.index.values, len(flip))]
        bs["flip"].append(f["sum"].sum() / f["count"].sum())
    print(f"late-to-early {src}->{tgt}, {ctx} test: {len(s_delta)} SAME / {len(d_delta)} DIFFERENT "
          f"entities, {len(wrong)} wrong SAME prompts")
    for k in pts:
        lo, hi = ci(bs[k])
        print(f"  {k:9s} {pts[k]:+.3f} [{lo:+.3f}, {hi:+.3f}]")


d = pd.read_csv(sys.argv[2], dtype={"fact_id": str})
late_to_early(d, "mr", 19, 15)
late_to_early(d, "en", 20, 9)
