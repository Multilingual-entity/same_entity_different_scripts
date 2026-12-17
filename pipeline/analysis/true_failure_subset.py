"""P3 and P4 on the true-failure subset of the either gate (review 2026-11-05, point 3).

True failure = majority of templates wrong on Dev--Dev SAME and majority right on Lat--Lat
SAME (pos_DEVDEV < 0.5 and pos_LATLAT > 0.5 in causal_candidates.csv). Reports the full set
first, which must reproduce P3 = +1.15 and P4 = +0.65.
Usage: python analysis/true_failure_subset.py <dir with causal_candidates.csv,
causal_patching.csv, attention_mass_L18_READOUT_DEVDEV.csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(sys.argv[1])
rng = np.random.default_rng(20260813)   # protocol seed; items = entities


def boot(v, draws=20000):
    v = np.asarray(v)
    m = rng.choice(v, size=(draws, len(v)), replace=True).mean(1)
    p = 2 * min((m <= 0).mean(), (m >= 0).mean())
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), max(p, 1 / draws)


cand = pd.read_csv(D / "causal_candidates.csv", dtype={"fact_id": str})
cand = cand[cand.stable == 1]
cand["kind"] = np.where((cand.pos_DEVDEV < 0.5) & (cand.pos_LATLAT > 0.5), "true_failure",
                np.where(cand.pos_DEVDEV < 0.5, "wrong_both", "right_devdev"))
kind = dict(zip(zip(cand.fact_id, cand.context), cand.kind))

s = pd.read_csv(D / "causal_patching.csv", dtype={"fact_id": str}, low_memory=False)
s = s[(s.truth == 1) & (s.context == "mr") & (s.split == "test")]
s["layer"] = pd.to_numeric(s.layer_or_window, errors="coerce")
s = s[s.layer.isin([15, 16, 17])]
c = s[(s.experiment == "single_factorial") & (s.site == "E2") & (s.source_condition == "LATLAT")]
w = s[s.experiment == "wrong_entity_control"]
p3 = (c.groupby("fact_id").delta_margin.mean() - w.groupby("fact_id").delta_margin.mean()).dropna()

a = pd.read_csv(D / "attention_mass_L18_READOUT_DEVDEV.csv", dtype={"fact_id": str})
a = a[(a.context == "mr") & (a.split == "test") & (a.truth == 1) & (a.kind == "donor")
      & (a.heads.astype(str) == "15") & (a.span == "E2") & (a.target_mass.astype(str) == "donor")]
p4 = a.groupby("fact_id").delta_margin.mean()

print("Marathi test items by type:",
      pd.Series([kind[(f, "mr")] for f in p3.index]).value_counts().to_dict())
for name, v in (("P3 specificity 15-17", p3), ("P4 head-15 E2 share", p4)):
    for sub in ("all", "true_failure", "not_true_failure"):
        if sub == "all":
            x = v
        else:
            keep = [(kind[(f, "mr")] == "true_failure") == (sub == "true_failure") for f in v.index]
            x = v[keep]
        m, lo, hi, p = boot(x.to_numpy())
        print(f"{name:22s} {sub:17s} n={len(x):3d}  {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  p {p:.4f}")
