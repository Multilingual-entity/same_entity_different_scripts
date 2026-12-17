"""CPU only. Is the global set's all-'no' baseline real, or a scoring problem?"""
import pandas as pd

import os
R = os.environ.get("RESULTS", "results").rstrip("/") + "/"
for run in ("global_qwen", "qwen_mr"):
    b = pd.read_csv(R + run + "/tables/behavior.csv", dtype={"fact_id": str})
    if "anchor" in b:
        b = b[b.anchor.fillna("none") == "none"]
    c = pd.read_csv(R + run + "/data/corpus.csv", dtype={"fact_id": str})
    print(f"\n{run}: {len(b)} rows, contexts {sorted(b.context.unique())}")
    s = b.groupby(["context", "condition", "truth"]).correct.mean().unstack("truth")
    s.columns = [f"correct_truth{t}" for t in s.columns]
    print(s.round(3).to_string())
    print("margin quantiles (all rows):", b.yes_minus_no_margin.quantile([.05, .5, .95]).round(2).tolist())
    first = c.fact_id[c.split == "test"].head(4).tolist()
    f = b[b.fact_id.isin(first) & (b.truth == 1)]
    print("first 4 test entities, SAME correct rate:", round(f.correct.mean(), 3),
          "| names:", c[c.fact_id.isin(first)][["name_a_lat", "name_b_lat"]].values.tolist())
    v = c.fact_id[c.split == "validation"].head(4).tolist()
    w = b[b.fact_id.isin(v) & (b.paraphrase_id == 2) & (b.context == "mr")]
    print("first 4 validation entities, mr, paraphrase 2: correct by truth",
          w.groupby("truth").correct.mean().round(3).to_dict())
