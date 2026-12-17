"""Jacobian direction vs difference-of-means vectors built from the same items (stage 25),
plus the earlier all-train mean-difference vector. Qwen2.5, 120 test entities, Dev--Dev.

For each direction: SAME / false-same rate (ties as errors), entity AUROC gain, pAUROC (<= 5%)
gain (P1's statistic), recall over the best raw threshold at the direction's false-same rate.
Then Jacobian minus each baseline on AUROC and pAUROC, paired entity bootstrap.
2000 draws, seed 20260813.

    python analysis/matched_meandiff_compare.py <tacl_results/results> <results_copy dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exact_pvalues as ep  # noqa: E402
import recheck_headlines as rh  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
read = lambda p: pd.read_csv(p, dtype={"fact_id": str})
T, C = Path(sys.argv[1]), Path(sys.argv[2])
corpus = read(T / "qwen_mr/data/corpus.csv")
beh = read(T / "qwen_mr/tables/behavior.csv")
test = sorted(set(corpus[corpus.split == "test"].fact_id))
jac = read(T / "qwen_mr_sens/recovery/vector_recovery_test.csv")
old = read(Path(__file__).resolve().parent.parent / "frozen_vector/recovery_window/vector_recovery_test.csv")
new = read(C / "qwen_mr_meandiff_matched/recovery/vector_recovery_test.csv")
dirs = {
    "jacobian (31 items)": jac[jac.vector_kind == "jacobian"],
    "meandiff script, same 31 items": new[new.vector_kind == "meandiff_script"],
    "meandiff answer (CAA-like), same 31 items": new[new.vector_kind == "meandiff_evidence"],
    "meandiff script, all train (old)": old[old.vector_kind == "full"],
}


def ent_auc(d, ids):
    e = rh.entity(d, ids)
    return rh.auc(e[1].values, e[0].values)


for ctx in ("mr", "en"):
    base = beh[(beh.context == ctx) & (beh.condition == "DEVDEV") & beh.fact_id.isin(test)]
    print(f"\n=== {ctx} prompts (base SAME {rh.tpr(base):.3f}, false-same {rh.fpr(base):.3f})")
    sub = {k: v[(v.context == ctx) & v.fact_id.isin(test)] for k, v in dirs.items()}
    ids = sorted(set(base.fact_id).intersection(*[set(v.fact_id) for v in sub.values()]))
    g0 = {k: d for k, d in base.groupby("fact_id")}
    gs = {n: {k: d for k, d in v.groupby("fact_id")} for n, v in sub.items()}
    rng = np.random.default_rng(rh.SEED)
    draws = []
    for _ in range(rh.DRAWS):
        sel = list(rng.choice(ids, len(ids)))
        b = pd.concat([g0[k] for k in sel])
        row = {}
        for n, g in gs.items():
            t = pd.concat([g[k] for k in sel])
            row[n] = (ep.stats(b, t)["pAUROC<=5% gain"], ent_auc(t, sel) - ent_auc(b, sel))
        draws.append(row)
    a0 = ent_auc(base, ids)
    for n, t in sub.items():
        p = ep.stats(base, t)["pAUROC<=5% gain"]
        a = ent_auc(t, ids) - a0
        pq = np.quantile([d[n][0] for d in draws], [.025, .975])
        aq = np.quantile([d[n][1] for d in draws], [.025, .975])
        thr = rh.tpr(t) - rh.best_threshold_tpr(base, rh.fpr(t))
        print(f"  {n:42s} SAME {rh.tpr(t):.3f} false-same {rh.fpr(t):.3f} | pAUROC {p:+.3f} "
              f"[{pq[0]:+.3f}, {pq[1]:+.3f}] | AUROC {a:+.3f} [{aq[0]:+.3f}, {aq[1]:+.3f}] "
              f"| recall over threshold at its FPR {thr:+.3f}")
    j = "jacobian (31 items)"
    for n in list(sub)[1:]:
        dp = [d[j][0] - d[n][0] for d in draws]
        da = [d[j][1] - d[n][1] for d in draws]
        bp = lambda x: max(2 * min(np.mean(np.array(x) <= 0), np.mean(np.array(x) >= 0)), 1 / rh.DRAWS)
        print(f"  jacobian minus {n:36s} pAUROC {np.mean(dp):+.3f} [{np.quantile(dp, .025):+.3f}, "
              f"{np.quantile(dp, .975):+.3f}] p {bp(dp):.4f} | AUROC {np.mean(da):+.3f} "
              f"[{np.quantile(da, .025):+.3f}, {np.quantile(da, .975):+.3f}] p {bp(da):.4f}")
