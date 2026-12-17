"""Stage 26 summary: margin change when a layer-18 head's READOUT output is zeroed or replaced
by its mean, per prompt language, split (test / non-test), condition and truth.
Item bootstrap, 20000 draws, seed 20260813 (as true_failure_subset.py).

    python analysis/head_ablation_summary.py <head_ablation_L18_READOUT.csv>
"""
import sys

import numpy as np
import pandas as pd

d = pd.read_csv(sys.argv[1], dtype={"fact_id": str})
rng = np.random.default_rng(20260813)


def boot(v):
    v = np.asarray(v)
    m = rng.choice(v, (20000, len(v))).mean(1)
    return v.mean(), *np.percentile(m, [2.5, 97.5])


for ctx in ("mr", "en"):
    for split in ("test", "nontest"):
        x = d[(d.context == ctx) & ((d.split == "test") == (split == "test"))]
        print(f"== {ctx} prompts, {split}, items {x.fact_id.nunique()}")
        for (cond, truth), g in x.groupby(["condition", "truth"]):
            out = []
            for (role, head, abl), h in g.groupby(["role", "head", "ablation"]):
                if role == "random":
                    continue
                m, lo, hi = boot(h.groupby("fact_id").delta_margin.mean())
                out.append(f"h{head}{abl[0]} {m:+.2f}[{lo:+.2f},{hi:+.2f}]")
            r = g[g.role == "random"].groupby("ablation").delta_margin.mean()
            print(f"  {cond} {'SAME' if truth else 'DIFF'}: " + "  ".join(out)
                  + f"  | random z {r['zero']:+.2f} m {r['mean']:+.2f}")
