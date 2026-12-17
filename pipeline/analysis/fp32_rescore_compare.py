"""P1 and P2 on the float32 rescoring next to the bfloat16 values (protocol section 1).

Same code path for both: exact_pvalues.stats (P1, pAUROC <= 5% gain, prompt level, ties as
errors) and recheck_headlines.entity / auc (P2, entity AUROC gain), 120 Marathi test entities,
2000 entity-clustered draws, seed 20260813.

    python analysis/fp32_rescore_compare.py <bf16 dir> <fp32 run dir>
bf16 dir: behavior.csv, corpus.csv, vector_recovery_test.csv (from qwen_mr, qwen_mr_sens)
fp32 dir: tables/behavior.csv, recovery_transfer/vector_transfer_DEVDEV_test.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exact_pvalues as ep  # noqa: E402
import recheck_headlines as rh  # noqa: E402

read = lambda p: pd.read_csv(p, dtype={"fact_id": str})
bf, fp = Path(sys.argv[1]), Path(sys.argv[2])
corpus = read(bf / "corpus.csv")
test = sorted(set(corpus[corpus.split == "test"].fact_id))
runs = {
    "bfloat16": (read(bf / "behavior.csv"), read(bf / "vector_recovery_test.csv").query("vector_kind == 'jacobian'")),
    "float32": (read(fp / "tables" / "behavior.csv"), read(fp / "recovery_transfer" / "vector_transfer_DEVDEV_test.csv")),
}
for ctx in ("mr", "en"):
    for name, (beh, treated) in runs.items():
        base = beh[(beh.context == ctx) & (beh.condition == "DEVDEV") & beh.fact_id.isin(test)]
        tr = treated[(treated.context == ctx) & treated.fact_id.isin(test)]
        g0 = {k: d for k, d in base.groupby("fact_id")}
        g1 = {k: d for k, d in tr.groupby("fact_id")}
        ids = [k for k in test if k in g0 and k in g1]
        e0, e1 = rh.entity(base, ids), rh.entity(tr, ids)
        point = ep.stats(base, tr)["pAUROC<=5% gain"]
        auc_gain = rh.auc(e1[1].values, e1[0].values) - rh.auc(e0[1].values, e0[0].values)
        rng = np.random.default_rng(rh.SEED)
        d1, d2 = [], []
        for _ in range(rh.DRAWS):
            sel = list(rng.choice(ids, len(ids)))
            d1.append(ep.stats(pd.concat([g0[k] for k in sel]), pd.concat([g1[k] for k in sel]))["pAUROC<=5% gain"])
            d2.append(rh.auc(e1.loc[sel, 1].values, e1.loc[sel, 0].values)
                      - rh.auc(e0.loc[sel, 1].values, e0.loc[sel, 0].values))
        q1, q2 = np.quantile(d1, [.025, .975]), np.quantile(d2, [.025, .975])
        bp = lambda d: max(2 * min(np.mean(np.array(d) <= 0), np.mean(np.array(d) >= 0)), 1 / rh.DRAWS)
        print(f"   bootstrap p: P1 {bp(d1):.4f}  P2 {bp(d2):.4f}")
        print(f"{ctx} {name:8s} n={len(ids)}  P1 pAUROC gain {point:+.3f} [{q1[0]:+.3f}, {q1[1]:+.3f}]  "
              f"P2 AUROC gain {auc_gain:+.3f} [{q2[0]:+.3f}, {q2[1]:+.3f}]  "
              f"| SAME {rh.tpr(base):.3f}->{rh.tpr(tr):.3f} false-same {rh.fpr(base):.3f}->{rh.fpr(tr):.3f}")
