"""Summarise stage 24 (donor-answer control). CPU only.

Per context and layer band: mean SAME margin change per donor, and paired contrasts with
95% bootstrap intervals over items (2000 draws):
  correct - wrong_same       (identity, stage 04's specificity)
  wrong_same - wrong_diff    (relation: same answer vs different answer, both Latin)
  wrong_same - wrong_same_dev (script: Latin vs native, both same answer)
Also checks the reproduction rows against stage 04 (causal_patching.csv).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def boot(x: np.ndarray, draws: int, rng) -> tuple[float, float, float]:
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    m = rng.choice(x, size=(draws, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--bands", nargs="+", default=["10-13", "14-18", "19-22", "23-26", "10-26"])
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    d = pd.read_csv(a.run_dir / "patching" / "answer_control.csv", dtype={"fact_id": str})
    extra = a.run_dir / "patching" / "answer_control_wrong_diff_dev.csv"
    if extra.exists():
        d = pd.concat([d, pd.read_csv(extra, dtype={"fact_id": str})], ignore_index=True)
        print(f"added {extra.name}")
    # True failure: majority of templates wrong on Dev--Dev SAME and right on Lat--Lat SAME.
    c = pd.read_csv(a.run_dir / "patching" / "causal_candidates.csv", dtype={"fact_id": str})
    true_fail = set(zip(c.fact_id[(c.pos_DEVDEV < 0.5) & (c.pos_LATLAT > 0.5)],
                        c.context[(c.pos_DEVDEV < 0.5) & (c.pos_LATLAT > 0.5)]))
    d["true_failure"] = [(f, x) in true_fail for f, x in zip(d.fact_id, d.context)]

    # Reproduction check against stage 04.
    s = pd.read_csv(a.run_dir / "patching" / "causal_patching.csv", dtype={"fact_id": str},
                    low_memory=False)
    s = s[(s.truth == 1) & (s.site == "E2")]
    ref = pd.concat([
        s[(s.experiment == "single_factorial") & (s.source_condition == "LATLAT")].assign(donor="correct"),
        s[s.experiment == "wrong_entity_control"].assign(donor="wrong_same"),
    ])
    ref["layer"] = ref["layer_or_window"].astype(int)
    m = d.merge(ref[["fact_id", "context", "donor", "layer", "patched_margin"]],
                on=["fact_id", "context", "donor", "layer"], suffixes=("", "_s04"))
    diff = (m.patched_margin - m.patched_margin_s04).abs()
    print(f"reproduction vs stage 04: {len(m)} rows, max |diff| {diff.max():.4f}, "
          f"share > 0.13: {(diff > 0.13).mean():.3f}")

    rows = []
    for ctx in sorted(d.context.unique()):
        for split in ("all", "test", "true_failure", "true_failure_test"):
            dc = d[d.context == ctx]
            if "test" in split:
                dc = dc[dc.split == "test"]
            if split.startswith("true_failure"):
                dc = dc[dc.true_failure]
            if dc.empty:
                continue
            for band in a.bands:
                lo, hi = map(int, band.split("-"))
                b = dc[(dc.layer >= lo) & (dc.layer <= hi)]
                w = b.groupby(["fact_id", "donor"]).delta_margin.mean().unstack()
                r = {"context": ctx, "split": split, "band": band, "n": len(w)}
                for donor in w.columns:
                    r[donor] = round(w[donor].mean(), 3)
                for name, x, y in [("id", "correct", "wrong_same"),
                                   ("relation", "wrong_same", "wrong_diff"),
                                   ("script", "wrong_same", "wrong_same_dev"),
                                   ("native_verdict", "wrong_same_dev", "wrong_diff_dev")]:
                    if x in w and y in w:
                        mu, l, h = boot((w[x] - w[y]).to_numpy(), a.draws, rng)
                        r[name] = f"{mu:+.2f} [{l:+.2f}, {h:+.2f}]"
                rows.append(r)
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(out.to_string(index=False))
    out.to_csv(a.run_dir / "patching" / "answer_control_summary.csv", index=False)


if __name__ == "__main__":
    main()
