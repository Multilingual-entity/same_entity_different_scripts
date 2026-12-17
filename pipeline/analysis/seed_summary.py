"""Mean and range over the three seeds of the rank-1 LoRA (stage 30) and adapter (stage 31).

    python analysis/seed_summary.py            # from pipeline/, results in results/
"""
import os
import pandas as pd

R = os.environ.get("RESULTS", "results")
runs = {"lora": ["qwen_mr/lora_r1_L16", "qwen_mr/lora_r1_L16_s20260814", "qwen_mr/lora_r1_L16_s20260815"],
        "adapter": ["qwen_mr/adapter_r1_L16", "qwen_mr/adapter_r1_L16_s20260814",
                    "qwen_mr/adapter_r1_L16_s20260815"]}
for kind, dirs in runs.items():
    rows = []
    for d in dirs:
        s = pd.read_csv(f"{R}/{d}/test_summary.csv")
        def g(run, ctx, cond, col):
            x = s[(s.run == run) & (s.context == ctx) & (s.condition == cond)]
            return float(x[f"{col}_{kind}"].iloc[0])
        c = pd.read_csv(f"{R}/{d}/direction_cosines.csv")
        cos16 = float(c[(c.vector == "mr__jacobian") & (c.layer == 16)].cosine.iloc[0])
        rows.append(dict(
            run=d.split("/")[-1],
            mr_DD_SAME=g("qwen_mr", "mr", "DEVDEV", "SAME"), mr_DD_FM=g("qwen_mr", "mr", "DEVDEV", "FM"),
            mr_DD_BA=g("qwen_mr", "mr", "DEVDEV", "BA"), mr_LL_BA=g("qwen_mr", "mr", "LATLAT", "BA"),
            en_DD_BA=g("qwen_mr", "en", "DEVDEV", "BA"),
            glob_mr_DD_SAME=g("global_qwen", "mr", "DEVDEV", "SAME"),
            glob_mr_DD_FM=g("global_qwen", "mr", "DEVDEV", "FM"),
            cos_mr_L16=cos16))
    df = pd.DataFrame(rows)
    print(f"\n== {kind}")
    print(df.round(3).to_string(index=False))
    num = df.drop(columns="run")
    print("mean  ", num.mean().round(3).to_dict())
    print("range ", {k: (round(num[k].min(), 3), round(num[k].max(), 3)) for k in num})
