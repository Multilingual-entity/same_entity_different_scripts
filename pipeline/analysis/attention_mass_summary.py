"""Summarise pipeline/22_attention_mass.py: does changing where a head looks change the answer?

For each prompt language and direction (Dev--Dev raised towards the Lat--Lat share, or
Lat--Lat lowered towards the Dev--Dev share), on test items and separately on non-test
items, with item-clustered 95% intervals:

  - each intervention's mean margin change on SAME pairs and on DIFFERENT pairs; a
    causal account of the handover heads predicts SAME up without DIFFERENT up when the
    share on E2 is raised, and SAME down when it is lowered in the working run
  - control heads and the wrong-span version, which should do little
  - the dose-response over fixed shares on E2
  - how far each head's E2 share was moved (own -> donor)

    python analysis/attention_mass_summary.py --run-dir <results>/qwen_mr
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
SEED, DRAWS = 20260813, 2000


def boot(values, *key):
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return (float(v.mean()) if len(v) else float("nan")), float("nan"), float("nan")
    digest = hashlib.sha256("|".join(map(str, key)).encode()).digest()[:8]
    rng = np.random.default_rng(SEED + int.from_bytes(digest, "big") % 2 ** 32)
    draws = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(DRAWS)]
    return float(v.mean()), *map(float, np.quantile(draws, [0.025, 0.975]))


def fmt(m, lo, hi):
    flag = " *" if (lo > 0 or hi < 0) else ""
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]{flag}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    args = ap.parse_args()
    files = sorted((args.run_dir / "patching").glob("attention_mass_*.csv"))
    if not files:
        raise SystemExit("no attention_mass_*.csv in patching/")
    for f in files:
        d = pd.read_csv(f, dtype={"fact_id": str, "heads": str})
        for ctx, g in d.groupby("context"):
            print(f"\n===== {f.stem}, {ctx} prompts =====")
            for split_name, part in (("test", g[g.split == "test"]), ("non-test", g[g.split != "test"])):
                if part.empty:
                    continue
                print(f"  -- {split_name} ({part.fact_id.nunique()} items); margin change, "
                      f"* = interval excludes 0")
                print(f"     {'intervention':34}{'SAME':>24}{'DIFFERENT':>24}")
                order = [("donor", h) for h in sorted(part[part.kind == "donor"].heads.unique(), key=len)]
                order += [("control", h) for h in sorted(part[part.kind == "control"].heads.unique())]
                order += [("wrong_span", h) for h in sorted(part[part.kind == "wrong_span"].heads.unique())]
                for kind, heads in order:
                    s = part[(part.kind == kind) & (part.heads == heads)]
                    cells = []
                    for truth in (1, 0):
                        v = s[s.truth == truth].groupby("fact_id").delta_margin.mean()
                        cells.append(fmt(*boot(v, f.stem, ctx, split_name, kind, heads, truth)))
                    label = {"donor": "E2 share set to other script's",
                             "control": "control head, same",
                             "wrong_span": "that share put on E1 instead"}[kind]
                    print(f"     {label + ' (head ' + heads + ')':34}{cells[0]:>24}{cells[1]:>24}")
                fx = part[part.kind == "fixed"].copy()
                if len(fx):
                    fx["target_mass"] = fx.target_mass.astype(float)
                    tab = fx.groupby(["heads", "target_mass", "truth"]).delta_margin.mean().unstack("truth")
                    tab.columns = ["DIFFERENT" if c == 0 else "SAME" for c in tab.columns]
                    print("     dose-response, fixed E2 share (mean margin change):")
                    print("       " + tab.round(2).to_string().replace("\n", "\n       "))
                dn = part[(part.kind == "donor") & ~part.heads.str.contains(r"\+")]
                if len(dn):
                    moved = dn.drop_duplicates(["fact_id", "truth", "heads"]).groupby("heads").agg(
                        own=("own_mass", lambda x: x.astype(float).mean()),
                        donor=("donor_mass", lambda x: x.astype(float).mean()))
                    print("     E2 share moved (mean own -> donor): " + "; ".join(
                        f"head {h} {r.own:.2f} -> {r.donor:.2f}" for h, r in moved.iterrows()))


if __name__ == "__main__":
    main()
