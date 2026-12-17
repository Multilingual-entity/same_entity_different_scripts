"""CPU only. Why does Mistral's zero-shot rerun agree with the behaviour run on only 96.4%?
If the flips sit on near-zero reference margins, it is bf16 batch-shape noise; if they
sit on large margins, the prompts or the model differ."""
import sys
import numpy as np
import pandas as pd

import os
R = os.environ.get("RESULTS", "results").rstrip("/") + "/"
new = pd.read_csv(R + sys.argv[1] + "/fewshot_rows.csv", dtype={"fact_id": str})
new = new[new.arm == "zeroshot"]
beh = pd.read_csv(R + "mistral24_either/tables/behavior.csv", dtype={"fact_id": str})
if "anchor" in beh:
    beh = beh[beh.anchor.fillna("none") == "none"]
k = ["fact_id", "context", "condition", "truth", "paraphrase_id", "yes_letter"]
b = new.merge(beh[k + ["yes_minus_no_margin", "correct"]], on=k, suffixes=("", "_ref"))
b["d"] = (b.yes_minus_no_margin - b.yes_minus_no_margin_ref).abs()
b["flip"] = b.correct != b.correct_ref
ref = b.yes_minus_no_margin_ref.abs()
print(f"{len(b)} prompts, {b.flip.sum()} flips; duplicated keys in behavior.csv: "
      f"{beh.duplicated(k).sum()}")
print("exact zero margins: new", (b.yes_minus_no_margin == 0).sum(), " ref", (ref == 0).sum())
print("margin steps (share of ref margins on a 0.125 grid):",
      round(float(np.mean(np.isclose((ref * 8) % 1, 0) | np.isclose((ref * 8) % 1, 1))), 3))
print("identical margins:", round(float((b.d == 0).mean()), 3))
print("|ref margin| of flipped prompts: quantiles",
      np.round(np.quantile(ref[b.flip], [0, .5, .9, 1]), 3).tolist())
for t in (0.25, 0.5, 1, 2):
    print(f"  flips with |ref| <= {t}: {(ref[b.flip] <= t).mean():.3f};"
          f" all prompts with |ref| <= {t}: {(ref <= t).mean():.3f}")
print("\nflip rate and median |diff| by context, condition:")
print(b.groupby(["context", "condition"]).agg(flip=("flip", "mean"), med=("d", "median"),
                                               n=("d", "size")).round(3).to_string())
print("\nbehaviour.csv columns:", list(beh.columns))
