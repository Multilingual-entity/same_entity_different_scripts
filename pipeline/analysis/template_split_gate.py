"""Template-split check of the either gate (report 2.5 gate note).

Stage 04 and stage 22 patch one prompt per item: paraphrase 0, A = yes. The gate was computed
on all six prompts (3 paraphrases x 2 answer keys), the patched one included. Here the gate
(and the true-failure label) is recomputed on prompts that exclude the patched one, and P3 and
P4 are re-measured on the existing patches of the items that pass:

  held-out A: paraphrases 1 and 2 only (4 prompts; the patched paraphrase is unseen)
  held-out B: every prompt except paraphrase 0 / A = yes (5 prompts)

The gate logic is stage 04's stable_candidates (either gate, positive polarity, margin gap 4.0),
re-implemented here and checked to reproduce causal_candidates.csv on all six prompts.
Items that pass a held-out gate but not the original one were never patched; their number is
printed (coverage), and the effects are on the patched items that pass.

    python analysis/template_split_gate.py <behavior.csv> <dir with causal_candidates.csv,
        causal_patching.csv, attention_mass_L18_READOUT_DEVDEV.csv>
Seed 20260813, 20000 draws (as true_failure_subset.py).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

beh = pd.read_csv(sys.argv[1], dtype={"fact_id": str})
D = Path(sys.argv[2])
GAP = 4.0


def gate(b):
    g = (b.groupby(["fact_id", "context", "condition", "truth"], as_index=False)
          .agg(acc=("correct", "mean"), margin=("yes_minus_no_margin", "mean")))
    out = []
    for ctx, sub in g.groupby("context"):
        pos = sub[sub.truth == 1].pivot(index="fact_id", columns="condition", values="acc")
        neg = sub[sub.truth == 0].pivot(index="fact_id", columns="condition", values="acc")
        mar = sub[sub.truth == 1].pivot(index="fact_id", columns="condition", values="margin")
        j = pos.add_prefix("pos_").join(neg.add_prefix("neg_"), how="inner").join(
            mar.add_prefix("margin_"), how="left")
        gap = j.margin_LATLAT - j.margin_DEVDEV
        other = (j.neg_LATLAT >= 0.70) & (j.neg_DEVDEV >= 0.70)
        by_acc = (j.pos_LATLAT >= 0.80) & (j.pos_DEVDEV <= 0.20)
        by_mar = (gap >= GAP) & (j.pos_DEVDEV < 0.80)
        j["stable"] = ((by_acc | by_mar) & other).fillna(False).astype(int)
        j["true_failure"] = (j.pos_DEVDEV < 0.5) & (j.pos_LATLAT > 0.5)
        j["context"] = ctx
        out.append(j.reset_index())
    return pd.concat(out, ignore_index=True)


rng = np.random.default_rng(20260813)


def boot(v, draws=20000):
    v = np.asarray(v)
    m = rng.choice(v, size=(draws, len(v)), replace=True).mean(1)
    p = 2 * min((m <= 0).mean(), (m >= 0).mean())
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), max(p, 1 / draws)


# original gate reproduced
ref = pd.read_csv(D / "causal_candidates.csv", dtype={"fact_id": str})
full = gate(beh)
chk = ref.merge(full[["fact_id", "context", "stable"]], on=["fact_id", "context"], suffixes=("", "_re"))
print(f"reproduce causal_candidates.csv on six prompts: {len(chk)} rows, "
      f"stable mismatches {(chk.stable != chk.stable_re).sum()}")

split = dict(zip(ref.fact_id, ref.split))
s = pd.read_csv(D / "causal_patching.csv", dtype={"fact_id": str}, low_memory=False)
s = s[(s.truth == 1) & (s.context == "mr") & (s.split == "test")]
s["layer"] = pd.to_numeric(s.layer_or_window, errors="coerce")
s = s[s.layer.isin([15, 16, 17])]
c = s[(s.experiment == "single_factorial") & (s.site == "E2") & (s.source_condition == "LATLAT")]
w = s[s.experiment == "wrong_entity_control"]
p3 = (c.groupby("fact_id").delta_margin.mean() - w.groupby("fact_id").delta_margin.mean()).dropna()
a = pd.read_csv(D / "attention_mass_L18_READOUT_DEVDEV.csv", dtype={"fact_id": str})
a = a[(a.context == "mr") & (a.split == "test") & (a.truth == 1) & (a.kind == "donor")
      & (a.heads.astype(str) == "15") & (a.span == "E2") & (a.target_mass.astype(str) == "donor")]
p4 = a.groupby("fact_id").delta_margin.mean()

variants = {
    "six prompts (as reported)": beh,
    "held-out A: paraphrases 1-2": beh[beh.paraphrase_id != 0],
    "held-out B: all but patched prompt": beh[~((beh.paraphrase_id == 0) & (beh.yes_letter == "A"))],
}
for name, b in variants.items():
    g = gate(b)
    g = g[(g.context == "mr") & (g.stable == 1)]
    g = g[g.fact_id.map(split) == "test"]
    gated, tf = set(g.fact_id), set(g.fact_id[g.true_failure])
    patched = set(p3.index)
    print(f"\n{name}: Marathi test gated {len(gated)} (true failures {len(tf)}); "
          f"patched {len(gated & patched)}, never patched {len(gated - patched)}")
    for lab, v, keep in (("P3 specificity 15-17, true failures", p3, tf),
                         ("P4 head-15 E2 share, all gated", p4, gated)):
        x = v[v.index.isin(keep)]
        m, lo, hi, p = boot(x.to_numpy())
        print(f"  {lab:38s} n={len(x):3d}  {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  p {p:.4f}")
