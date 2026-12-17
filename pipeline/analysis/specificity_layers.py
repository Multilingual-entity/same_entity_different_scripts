"""Entity specificity (correct minus wrong-entity Lat--Lat donor) and reverse patching, by layer."""
import hashlib
import sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
BASE = sys.argv[1] if len(sys.argv) > 1 else "."  # folder holding results_mr and results_hi
RUNS = [("results_mr/qwen_mr", ["mr", "en"]), ("results_hi/qwen_hi", ["hi"])]


def boot(v, *key, n=2000):
    digest = hashlib.sha256("|".join(map(str, key)).encode()).digest()[:8]
    rng = np.random.default_rng(20260813 + int.from_bytes(digest, "big") % 2 ** 32)
    v = np.asarray(v)
    d = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return v.mean(), *np.quantile(d, [0.025, 0.975])


for run, ctxs in RUNS:
    d = pd.read_csv(f"{BASE}/{run}/patching/causal_patching.csv")
    d["layer"] = pd.to_numeric(d.layer_or_window, errors="coerce")
    d = d[d.truth == 1]
    for ctx in ctxs:
        s = d[d.context == ctx]
        print(f"\n===== {run} {ctx} =====")
        print("wrong-entity rows:", s[s.experiment == "wrong_entity_control"]
              .groupby(["split", "site", "source_condition"]).size().to_dict())
        corr = s[(s.experiment == "single_factorial") & (s.site == "E2")
                 & (s.source_condition == "LATLAT")]
        wrong = s[s.experiment == "wrong_entity_control"]
        rev = s[s.experiment == "reverse_DD_into_LL"]
        for split in ("test", "all"):
            c = corr if split == "all" else corr[corr.split == "test"]
            w = wrong if split == "all" else wrong[wrong.split == "test"]
            rows = []
            for layer in range(8, 21):
                cl = c[c.layer == layer].set_index("fact_id").delta_margin
                wl = w[w.layer == layer].groupby("fact_id").delta_margin.mean()
                sh = cl.index.intersection(wl.index)
                if len(sh) == 0:
                    continue
                m, lo, hi = boot((cl.loc[sh] - wl.loc[sh]).to_numpy(), run, ctx, split, layer)
                rows.append((layer, len(sh), cl.loc[sh].mean(), wl.loc[sh].mean(), m, lo, hi))
            print(f"  [{split}] layer  n  correct  wrong  correct-wrong [95% CI]")
            for r in rows:
                star = " *" if r[5] > 0 or r[6] < 0 else ""
                print(f"     {r[0]:>4} {r[1]:>3} {r[2]:+7.2f} {r[3]:+7.2f} {r[4]:+7.2f} "
                      f"[{r[5]:+.2f}, {r[6]:+.2f}]{star}")
        rt = rev[rev.split == "test"]
        if len(rt):
            prof = rt.groupby(["site", "layer"]).delta_margin.mean().unstack(0)
            print("  reverse patching (Dev--Dev state into Lat--Lat), test, by layer:")
            print(prof.round(2).to_string())
