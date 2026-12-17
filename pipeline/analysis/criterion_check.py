"""Does the general (any-Latin-donor) component push DIFFERENT pairs towards 'same' too?

Raw yes-minus-no margin change (positive = towards SAME), E2, Lat--Lat donors, by truth.
If the wrong-entity donor raises the margin of SAME and DIFFERENT pairs alike, the general
component is a criterion shift. The correct donor of a DIFFERENT pair is that pair's own
Lat--Lat state, which says 'different', so it should raise SAME margins and lower or
spare DIFFERENT ones: that is the discrimination part.

Caveat: stage 04's wrong-entity donor for a DIFFERENT target (A, D) is D's own DIFFERENT
pair, which names D, the target's second person. For DIFFERENT targets it is therefore not
an other-person donor; pipeline/18_donor_decomposition.py chooses person-disjoint donors.
"""
import sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
BASE = sys.argv[1] if len(sys.argv) > 1 else "."
RUNS = {"qwen_mr": "results_mr/qwen_mr", "qwen_hi": "results_hi/qwen_hi",
        "gemma_mr": "results_mr/gemma_mr", "llama_mr": "results_mr/llama_mr",
        "mistral24_mr": "results_mr/mistral24_mr"}
BANDS = {"qwen": (15, 17), "gemma": (9, 12), "llama": (8, 12), "mistral24": (13, 18)}


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


for name, run in RUNS.items():
    d = pd.read_csv(f"{BASE}/{run}/patching/causal_patching.csv")
    d["layer"] = pd.to_numeric(d.layer_or_window, errors="coerce")
    lo, hi = BANDS[name.split("_")[0]]
    d = d[d.layer.between(lo, hi)]
    print(f"\n{name}, layers {lo}-{hi}, raw margin change (+ = towards SAME), mean [2 SE]:")
    for ctx in sorted(d.context.unique()):
        for truth in (1, 0):
            s = d[(d.context == ctx) & (d.truth == truth)]
            c = s[(s.experiment == "single_factorial") & (s.site == "E2")
                  & (s.source_condition == "LATLAT")].groupby("fact_id").delta_margin.mean()
            w = s[s.experiment == "wrong_entity_control"].groupby("fact_id").delta_margin.mean()
            sh = c.index.intersection(w.index)
            c, w = c.loc[sh], w.loc[sh]
            label = "SAME     " if truth else "DIFFERENT"
            print(f"  {ctx} {label} n={len(sh):3d}  correct donor {c.mean():+.2f} [{2*se(c):.2f}]"
                  f"   wrong-entity donor {w.mean():+.2f} [{2*se(w):.2f}]")
