"""Batch Calibration (Zhou et al., ICLR 2024) as a label-free baseline, next to the labelled
offset (stage 07's rule) and the steering direction. Dev--Dev, test entities, all 6 prompts.

On a binary yes/no margin Batch Calibration subtracts the mean margin of an unlabelled batch
of test prompts. Variants:
  BC, one batch      mean over every test prompt of the condition (prompt language fixed)
  BC, per template   mean per (paraphrase, answer key), as BC is applied per template
  BC at prevalence p the batch holds a share p of same-person prompts (here 50%); the mean a
                     batch of that make-up would give is p*mean(SAME) + (1-p)*mean(DIFFERENT)
A constant shift leaves the prompt-level ranking unchanged, so its pAUROC gain is 0 by
construction; only the per-template variant can move it.
Intervals: 2000 entity draws, seed 20260813; the BC mean is recomputed in every draw.

    python analysis/batch_calibration.py <tacl_results/results> <results_copy dir>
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
runs = {
    "Qwen2.5-7B": (T / "qwen_mr", T / "qwen_mr_sens/recovery/vector_recovery_test.csv", "jacobian"),
    "Mistral-24B": (C / "mistral24_either", C / "mistral24_sens2/recovery/vector_recovery_test.csv",
                    "jacobian"),
}


def shifted(d, by_template):
    d = d.copy()
    if by_template:
        d["yes_minus_no_margin"] -= d.groupby(["paraphrase_id", "yes_letter"]).yes_minus_no_margin.transform("mean")
    else:
        d["yes_minus_no_margin"] -= d.yes_minus_no_margin.mean()
    return d


def at_prevalence(d, p):
    m1 = d[d.truth == 1].yes_minus_no_margin.mean()
    m0 = d[d.truth == 0].yes_minus_no_margin.mean()
    d = d.copy()
    d["yes_minus_no_margin"] -= p * m1 + (1 - p) * m0
    return d


def stats(base, t):
    s, f = rh.tpr(t), rh.fpr(t)
    return {"SAME": s, "false-same": f, "balanced": (s + 1 - f) / 2,
            "pAUROC gain": ep.stats(base, t)["pAUROC<=5% gain"]}


for name, (R, vec, kind) in runs.items():
    corpus, beh = read(R / "data/corpus.csv"), read(R / "tables/behavior.csv")
    test = sorted(set(corpus[corpus.split == "test"].fact_id))
    tune = list(corpus[corpus.split == "validation"].fact_id.astype(str))[:60]
    v = read(vec)
    for ctx in ("mr", "en"):
        base = beh[(beh.context == ctx) & (beh.condition == "DEVDEV") & beh.fact_id.isin(test)]
        c = rh.offset_same_rule(beh, ctx, tune)
        off = base.copy()
        off["yes_minus_no_margin"] += c
        methods = {
            "raw": lambda b: b,
            f"offset, labelled (c={c:+.2f})": lambda b, c=c: b.assign(yes_minus_no_margin=b.yes_minus_no_margin + c),
            "BC, one batch (50% same)": lambda b: shifted(b, False),
            "BC, per template": lambda b: shifted(b, True),
            "BC, batch 10% same": lambda b: at_prevalence(b, 0.10),
            "BC, batch 1% same": lambda b: at_prevalence(b, 0.01),
        }
        steer = v[(v.context == ctx) & (v.vector_kind == kind) & v.fact_id.isin(test)]
        g = {k: d for k, d in base.groupby("fact_id")}
        gs = {k: d for k, d in steer.groupby("fact_id")}
        rng = np.random.default_rng(rh.SEED)
        draws = {m: [] for m in list(methods) + ["steering direction"]}
        for _ in range(rh.DRAWS):
            sel = list(rng.choice(test, len(test)))
            b = pd.concat([g[k] for k in sel])
            for m, f in methods.items():
                t = f(b)
                draws[m].append((rh.tpr(t), rh.fpr(t)))
            t = pd.concat([gs[k] for k in sel])
            draws["steering direction"].append((rh.tpr(t), rh.fpr(t)))
        print(f"\n=== {name}, {ctx} prompts, {len(test)} test entities")
        rows = [(m, f(base)) for m, f in methods.items()] + [("steering direction", steer)]
        for m, t in rows:
            s = stats(base, t)
            q = np.quantile(np.array(draws[m]), [.025, .975], axis=0)
            print(f"  {m:28s} SAME {s['SAME']:.3f} [{q[0,0]:.3f}, {q[1,0]:.3f}]  "
                  f"false-same {s['false-same']:.3f} [{q[0,1]:.3f}, {q[1,1]:.3f}]  "
                  f"balanced {s['balanced']:.3f}  pAUROC gain {s['pAUROC gain']:+.3f}")

# Steering minus BC per template, pAUROC (<= 5%) gain, paired entity bootstrap.
print("\n=== steering minus BC per template, pAUROC gain (paired, 2000 draws)")
for name, (R, vec, kind) in runs.items():
    corpus, beh = read(R / "data/corpus.csv"), read(R / "tables/behavior.csv")
    test = sorted(set(corpus[corpus.split == "test"].fact_id))
    v = read(vec)
    for ctx in ("mr", "en"):
        base = beh[(beh.context == ctx) & (beh.condition == "DEVDEV") & beh.fact_id.isin(test)]
        steer = v[(v.context == ctx) & (v.vector_kind == kind) & v.fact_id.isin(test)]
        g = {k: d for k, d in base.groupby("fact_id")}
        gs = {k: d for k, d in steer.groupby("fact_id")}
        diff = lambda b, s: ep.stats(b, s)["pAUROC<=5% gain"] - ep.stats(b, shifted(b, True))["pAUROC<=5% gain"]
        point = diff(base, steer)
        rng = np.random.default_rng(rh.SEED)
        d = []
        for _ in range(rh.DRAWS):
            sel = list(rng.choice(test, len(test)))
            d.append(diff(pd.concat([g[k] for k in sel]), pd.concat([gs[k] for k in sel])))
        p = max(2 * min(np.mean(np.array(d) <= 0), np.mean(np.array(d) >= 0)), 1 / rh.DRAWS)
        print(f"  {name}, {ctx}: {point:+.3f} [{np.quantile(d, .025):+.3f}, {np.quantile(d, .975):+.3f}] p {p:.4f}")
