import sys
import pandas as pd
d = pd.read_csv(sys.argv[1] + "/results_mr/qwen_mr/patching/causal_patching.csv")
d["layer"] = pd.to_numeric(d.layer_or_window, errors="coerce")
d = d[(d.truth == 1) & (d.context == "mr") & (d.split == "test") & d.layer.between(10, 18)]
c = d[(d.experiment == "single_factorial") & (d.site == "E2") & (d.source_condition == "LATLAT")]
w = d[d.experiment == "wrong_entity_control"]
cm, wm = c.groupby("fact_id").delta_margin.mean(), w.groupby("fact_id").delta_margin.mean()
sh = cm.index.intersection(wm.index)
print(len(sh), round(cm.loc[sh].mean(), 2), round(wm.loc[sh].mean(), 2),
      round(wm.loc[sh].mean() / cm.loc[sh].mean(), 2), round((cm.loc[sh] - wm.loc[sh]).mean(), 2))
