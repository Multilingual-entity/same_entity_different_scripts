"""Recheck of the late-band entity-specificity contrast before it goes into the paper.

1. Reproduce the paper's 10-18 contrast with the paper's own bootstrap convention
   (analysis/patching_bootstrap.py: _rng keyed on run, context, label, split; 2000 draws).
2. For band widths 2-5, choose the band on train+validation items only and report it on
   test, so the result does not rest on the width I picked after seeing the profile.
3. The 15-17 contrast on test and on every gated item, with item counts.
"""
import hashlib
import sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("results_root", nargs="?", default=".")
_ap.add_argument("--runs", nargs="+",
                 default=["results_mr/qwen_mr:mr,en", "results_hi/qwen_hi:hi"],
                 help="run path, a colon, then its prompt languages")
_ap.add_argument("--gate-truth", type=int, default=1, choices=[0, 1])
_args = _ap.parse_args()
BASE = _args.results_root
RUNS = [(r.split(":")[0], r.split(":")[1].split(",")) for r in _args.runs]
SEED = 20260813


def _rng(*parts):
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()[:8]
    return np.random.default_rng(SEED + int.from_bytes(digest, "big") % (2 ** 32))


def _boot(values, rng, n_boot=2000):
    draws = np.array([rng.choice(values, len(values), replace=True).mean()
                      for _ in range(n_boot)])
    return float(values.mean()), *np.quantile(draws, [0.025, 0.975])


def contrast(s, layers, mask):
    c = s[(s.experiment == "single_factorial") & (s.site == "E2")
          & (s.source_condition == "LATLAT") & mask & s.layer.isin(layers)]
    w = s[(s.experiment == "wrong_entity_control") & mask & s.layer.isin(layers)]
    cm = c.groupby("fact_id").delta_margin.mean()
    wm = w.groupby("fact_id").delta_margin.mean()
    sh = cm.index.intersection(wm.index)
    return (cm.loc[sh] - wm.loc[sh]).to_numpy(), cm.loc[sh].to_numpy(), wm.loc[sh].to_numpy()


for run, ctxs in RUNS:
    d = pd.read_csv(f"{BASE}/{run}/patching/causal_patching.csv")
    d["layer"] = pd.to_numeric(d.layer_or_window, errors="coerce")
    d = d[d.truth == _args.gate_truth]
    if _args.gate_truth == 0:
        d = d.assign(delta_margin=-d.delta_margin)     # report towards the correct answer
    name = run.split("/")[1]
    for ctx in ctxs:
        s = d[d.context == ctx]
        test, off, every = s.split == "test", s.split != "test", s.split.notna()
        v, _, _ = contrast(s, range(10, 19), test)
        m, lo, hi = _boot(v, _rng(name, ctx, "E2 minus wrong-entity", "test"))
        print(f"\n{name} {ctx}: paper 10-18, test  {m:+.2f} [{lo:+.2f}, {hi:+.2f}] n={len(v)}")
        for width in (2, 3, 4, 5):
            bands = {a: contrast(s, range(a, a + width), off)[0].mean()
                     for a in range(8, 21 - width + 1)}
            a = max(bands, key=bands.get)
            v, _, _ = contrast(s, range(a, a + width), test)
            m, lo, hi = _boot(v, _rng(name, ctx, f"width{width}", "test"))
            print(f"   width {width}: chosen off-test {a}-{a + width - 1}  test {m:+.2f} "
                  f"[{lo:+.2f}, {hi:+.2f}]")
        for label, mask in (("test", test), ("all", every)):
            v, c, w = contrast(s, range(15, 18), mask)
            m, lo, hi = _boot(v, _rng(name, ctx, "E2 minus wrong-entity, 15-17", label))
            print(f"   15-17 {label:4s}: correct {c.mean():+.2f} wrong {w.mean():+.2f} "
                  f"diff {m:+.2f} [{lo:+.2f}, {hi:+.2f}] n={len(v)}  "
                  f"specific share {m / c.mean():.2f}")
