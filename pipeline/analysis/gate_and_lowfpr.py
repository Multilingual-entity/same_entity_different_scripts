import importlib.util

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("s04", "04_run_causal_patching.py")
s04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s04)


def pauc(p, n, b=0.05):
    th = np.r_[-np.inf, np.unique(np.r_[p, n]), np.inf]
    tpr = (p[None, :] > th[:, None]).mean(1)
    fpr = (n[None, :] >= th[:, None]).mean(1)
    o = np.argsort(fpr, kind="stable")
    f, t = fpr[o], np.maximum.accumulate(tpr[o])
    g = np.linspace(0, b, 201)
    return np.trapezoid(np.interp(g, f, t, left=0), g) / b


rng = np.random.default_rng(20260813)
for run in ("qwen_mr", "qwen3_mr", "mistral24_mr"):
    b = pd.read_csv(f"results/{run}/tables/behavior.csv")
    c = pd.read_csv(f"results/{run}/data/corpus.csv")
    b["fact_id"] = b.fact_id.astype(str)
    c["fact_id"] = c.fact_id.astype(str)
    acc = s04.stable_candidates(b, c, gate="accuracy", polarity="positive", margin_gap=4.0)
    eit = s04.stable_candidates(b, c, gate="either", polarity="positive", margin_gap=4.0)
    for ctx in ("mr", "en"):
        A = set(acc[(acc.stable == 1) & (acc.context == ctx)].fact_id)
        E = set(eit[(eit.stable == 1) & (eit.context == ctx)].fact_id)
        s = (b[(b.context == ctx) & (b.truth == 1)]
             .groupby(["fact_id", "condition"]).yes_minus_no_margin.mean().unstack())
        sa = (b[(b.context == ctx) & (b.truth == 1)]
              .groupby(["fact_id", "condition"]).correct.mean().unstack())
        sub, suba = s.loc[sorted(E)], sa.loc[sorted(E)]
        dev_wrong = (suba["DEVDEV"] < 0.5).mean()
        print(f"{run:13} {ctx}: either-gate {len(E)}, accuracy-gate failures among them {len(E & A)} "
              f"({len(E & A) / max(len(E), 1):.0%}); Dev--Dev SAME majority-wrong {dev_wrong:.0%}; "
              f"mean SAME margin in gated set Dev {sub.DEVDEV.mean():+.1f} Lat {sub.LATLAT.mean():+.1f}; "
              f"all items Dev {s.DEVDEV.mean():+.1f} Lat {s.LATLAT.mean():+.1f}")
        pa, groups = {}, {}
        for cond in ("DEVDEV", "LATLAT"):
            d = b[(b.context == ctx) & (b.condition == cond)]
            groups[cond] = {k: g for k, g in d.groupby("fact_id")}
            pa[cond] = pauc(d[d.truth == 1].yes_minus_no_margin.to_numpy(),
                            d[d.truth == 0].yes_minus_no_margin.to_numpy())
        ids = sorted(set(groups["DEVDEV"]) & set(groups["LATLAT"]))
        draws = []
        for _ in range(500):
            sel = rng.choice(ids, len(ids))
            v = {}
            for cond in ("DEVDEV", "LATLAT"):
                d = pd.concat([groups[cond][k] for k in sel])
                v[cond] = pauc(d[d.truth == 1].yes_minus_no_margin.to_numpy(),
                               d[d.truth == 0].yes_minus_no_margin.to_numpy())
            draws.append(v["LATLAT"] - v["DEVDEV"])
        lo, hi = np.quantile(draws, [0.025, 0.975])
        print(f"{'':13}     pAUROC (false-same <= 5%) Dev {pa['DEVDEV']:.3f} Lat {pa['LATLAT']:.3f} "
              f"gap {pa['LATLAT'] - pa['DEVDEV']:+.3f} [{lo:+.3f}, {hi:+.3f}] (500 entity draws)")
