"""Recheck the facts the experiment plan rests on, from the frozen patching files."""
import sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
BASE = sys.argv[1] if len(sys.argv) > 1 else "."  # folder holding results_mr and results_hi
RUNS = {"qwen_mr": ("results_mr/qwen_mr", 1), "qwen_hi": ("results_hi/qwen_hi", 1),
        "gemma_mr": ("results_mr/gemma_mr", 0), "gemma_hi": ("results_hi/gemma_hi", 0),
        "llama_mr": ("results_mr/llama_mr", 1), "llama_hi": ("results_hi/llama_hi", 1),
        "mistral24_mr": ("results_mr/mistral24_mr", 1)}

for name, (run, gate) in RUNS.items():
    d = pd.read_csv(f"{BASE}/{run}/patching/causal_patching.csv")
    d["layer"] = pd.to_numeric(d.layer_or_window, errors="coerce")
    sign = 1.0 if gate == 1 else -1.0
    print(f"\n===== {name} (gate truth={gate}) =====")
    print("  rows by experiment x truth:",
          d.groupby(["experiment", "truth"]).size().unstack(fill_value=0).to_dict("index"))
    g = d[d.truth == gate]
    for ctx in sorted(g.context.unique()):
        s = g[g.context == ctx]
        sf = s[s.experiment == "single_factorial"]
        # handover: per-layer E2 vs READOUT, three donors
        prof = sf.groupby(["site", "layer"]).delta_margin.mean().unstack(0) * sign
        if {"E2", "READOUT"} <= set(prof.columns):
            e2_peak = int(prof.E2.idxmax())
            after = prof.loc[prof.index > e2_peak]
            drop = after[after.E2 < 0.25 * prof.E2.max()]
            handover = int(drop.index.min()) if len(drop) else None
            r_jump = prof.READOUT.diff()
            print(f"  {ctx}: E2 peak L{e2_peak} ({prof.E2.max():.2f}); E2 below a quarter of "
                  f"peak from L{handover}; largest readout rise at L{int(r_jump.idxmax())}")
        # specific band and general share, matched items, Lat--Lat donor
        c = sf[(sf.site == "E2") & (sf.source_condition == "LATLAT")]
        w = s[s.experiment == "wrong_entity_control"]
        sig, ratios = [], []
        for L in sorted(set(c.layer.dropna()) & set(w.layer.dropna())):
            cl = c[c.layer == L].groupby("fact_id").delta_margin.mean() * sign
            wl = w[w.layer == L].groupby("fact_id").delta_margin.mean() * sign
            sh = cl.index.intersection(wl.index)
            if len(sh) < 5:
                continue
            diff = cl.loc[sh] - wl.loc[sh]
            if diff.mean() > 2 * diff.std(ddof=1) / np.sqrt(len(sh)):
                sig.append(int(L))
            if cl.loc[sh].mean() > 0.25:
                ratios.append(wl.loc[sh].mean() / cl.loc[sh].mean())
        if sig:
            print(f"     specific (diff > 2 SE) at layers {sig}; wrong/correct ratio where "
                  f"correct > 0.25: {min(ratios):.2f}-{max(ratios):.2f} "
                  f"(median {np.median(ratios):.2f}), n={c.fact_id.nunique()}")
        else:
            print(f"     no layer with diff > 2 SE; ratios {np.round(ratios, 2).tolist()}")
