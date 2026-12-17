"""Entity specificity with the layer (or band) chosen on train+validation, reported on test."""
import hashlib
import sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
BASE = sys.argv[1] if len(sys.argv) > 1 else "."  # folder holding results_mr and results_hi
RUNS = [("results_mr/qwen_mr", ["mr", "en"]), ("results_hi/qwen_hi", ["hi"])]


def boot(v, *key, n=2000):
    digest = hashlib.sha256("|".join(map(str, key)).encode()).digest()[:8]
    rng = np.random.default_rng(20260813 + int.from_bytes(digest, "big") % 2 ** 32)
    v = np.asarray(v)
    d = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return v.mean(), *np.quantile(d, [0.025, 0.975])


def contrast(s, layers, split_mask):
    c = s[(s.experiment == "single_factorial") & (s.site == "E2")
          & (s.source_condition == "LATLAT") & split_mask(s) & s.layer.isin(layers)]
    w = s[(s.experiment == "wrong_entity_control") & split_mask(s) & s.layer.isin(layers)]
    cm = c.groupby("fact_id").delta_margin.mean()
    wm = w.groupby("fact_id").delta_margin.mean()
    sh = cm.index.intersection(wm.index)
    return (cm.loc[sh] - wm.loc[sh]).to_numpy()


for run, ctxs in RUNS:
    d = pd.read_csv(f"{BASE}/{run}/patching/causal_patching.csv")
    d["layer"] = pd.to_numeric(d.layer_or_window, errors="coerce")
    d = d[d.truth == 1]
    for ctx in ctxs:
        s = d[d.context == ctx]
        off = lambda f: f.split != "test"
        on = lambda f: f.split == "test"
        # single layer chosen off-test
        scores = {L: contrast(s, [L], off).mean() for L in range(8, 21)}
        best = max(scores, key=scores.get)
        m, lo, hi = boot(contrast(s, [best], on), run, ctx, "layer", best)
        # contiguous band of 3 chosen off-test
        bands = {(a, a + 2): contrast(s, list(range(a, a + 3)), off).mean() for a in range(8, 19)}
        bb = max(bands, key=bands.get)
        mb, lob, hib = boot(contrast(s, list(range(bb[0], bb[1] + 1)), on), run, ctx, "band", bb)
        # the paper's band, for reference
        mp, lop, hip = boot(contrast(s, list(range(10, 19)), on), run, ctx, "paper")
        n_off = len(contrast(s, [best], off))
        print(f"{run.split('/')[1]} {ctx}: paper band 10-18 {mp:+.2f} [{lop:+.2f}, {hip:+.2f}] | "
              f"layer chosen off-test L{best} (n_off={n_off}) -> test {m:+.2f} [{lo:+.2f}, {hi:+.2f}] | "
              f"3-layer band chosen off-test {bb[0]}-{bb[1]} -> test {mb:+.2f} [{lob:+.2f}, {hib:+.2f}]")
