"""Does averaging the patching effect over layers 10-18 hide anything?

Read-only. For each run, prompt language and site, on the held-out test items: the band
average the paper reports (reproduced), how many layers of the band are positive, the
peak layer chosen on the train and validation items and measured on test, the readout
over 10-17 (without the handover layer 18), and how many items move the wrong way at E2.
Effects average the three Latin-bearing donors, as the paper's site columns do.

    python analysis/patching_layers.py --results-root <folder holding results_mr, results_hi>
"""
import argparse
import hashlib
import sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--results-root", required=True)
ap.add_argument("--runs", nargs="+",
                default=["results_mr/qwen_mr:mr,en", "results_hi/qwen_hi:hi"],
                help="run path relative to --results-root, a colon, then its prompt "
                     "languages; e.g. results_ml/qwen_ml:ml,en for Malayalam")
ap.add_argument("--gate-truth", type=int, default=1, choices=[0, 1],
                help="0 for a model gated on DIFFERENT pairs, such as Gemma")
_args = ap.parse_args()
BASE = _args.results_root
RUNS = [(r.split(":")[0], r.split(":")[1].split(",")) for r in _args.runs]


def boot(v, *key, n=2000):
    """Item bootstrap, seeded by the cell so a value does not depend on loop order."""
    digest = hashlib.sha256("|".join(map(str, key)).encode()).digest()[:8]
    rng = np.random.default_rng(20260813 + int.from_bytes(digest, "big") % 2 ** 32)
    v = np.asarray(v)
    d = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return v.mean(), *np.quantile(d, [0.025, 0.975])


for run, ctxs in RUNS:
    d = pd.read_csv(f"{BASE}/{run}/patching/causal_patching.csv")
    d["layer"] = pd.to_numeric(d.layer_or_window, errors="coerce")
    sign = 1.0 if _args.gate_truth == 1 else -1.0
    d = d[(d.truth == _args.gate_truth) & (d.experiment == "single_factorial")]
    d = d.assign(delta_margin=sign * d.delta_margin)
    for ctx in ctxs:
        s = d[d.context == ctx]
        print(f"\n===== {run} {ctx} =====")
        # per item, per site, per layer: mean over the three donors
        per = s.groupby(["split", "site", "layer", "fact_id"]).delta_margin.mean().reset_index()
        test = per[per.split == "test"]
        nontest = per[per.split != "test"]
        for site in ["E1", "E2", "Q", "READOUT"]:
            t = test[test.site == site]
            band = t[t.layer.between(10, 18)].groupby("fact_id").delta_margin.mean()
            m, lo, hi = boot(band, run, ctx, site, 'band')
            # layer profile on test
            prof = t.groupby("layer").delta_margin.mean()
            pos_layers = int((prof.loc[10:18] > 0).sum())
            # peak chosen on non-test gated items, reported on test
            nt = nontest[nontest.site == site].groupby("layer").delta_margin.mean().loc[8:20]
            peak = int(nt.idxmax())
            pk = t[t.layer == peak].delta_margin
            pm, plo, phi = boot(pk, run, ctx, site, 'peak')
            line = (f"  {site:7s} band10-18 {m:+.2f} [{lo:+.2f},{hi:+.2f}] n={len(band)} | "
                    f"layers>0 in band {pos_layers}/9 | peak L{peak} (chosen off-test) "
                    f"{pm:+.2f} [{plo:+.2f},{phi:+.2f}]")
            if site == "READOUT":
                b17 = t[t.layer.between(10, 17)].groupby("fact_id").delta_margin.mean()
                m17, lo17, hi17 = boot(b17, run, ctx, site, 'band17')
                line += f" | band10-17 {m17:+.2f} [{lo17:+.2f},{hi17:+.2f}]"
            if site == "E2":
                neg_band = int((band < 0).sum())
                neg_peak = int((pk < 0).sum())
                line += f" | items<0: band {neg_band}/{len(band)}, peak {neg_peak}/{len(pk)}"
            print(line)
        print("  test profile (mean over items and donors):")
        tab = test[test.layer.between(8, 20)].pivot_table(index="layer", columns="site",
                                                          values="delta_margin", aggfunc="mean")
        print(tab[["E1", "E2", "Q", "READOUT"]].round(2).to_string())
