"""Which attention heads carry the second entity's evidence to the answer? (stage 19 output)

Reads patching/handover_head_patching.csv and patching/handover_attention.csv.

1. The whole attention layer: all heads patched together at the question mark and the
   readout, per layer, against the residual patch at the same site (tab:profile) for scale.
2. Single heads at one layer and site: heads are RANKED on train+validation items and the
   same ranking is REPORTED on test, with item-clustered intervals. Single-head deltas are
   not additive, so "share" is each head's single-head delta over the all-heads delta.
3. Attention of the top heads from that site onto the second name (name tokens plus its
   closing bracket) and the first, in Dev--Dev and in Lat--Lat, on test items.
4. Across all heads: does a head's patch effect go with how much it attends to E2?

    python analysis/handover_heads_summary.py --run-dir <results>/qwen_mr --layer 18 --site READOUT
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
    digest = hashlib.sha256("|".join(map(str, key)).encode()).digest()[:8]
    rng = np.random.default_rng(SEED + int.from_bytes(digest, "big") % 2 ** 32)
    draws = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(DRAWS)]
    return float(v.mean()), *map(float, np.quantile(draws, [0.025, 0.975]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--site", default="READOUT", choices=["Q", "READOUT"])
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()
    pdir = args.run_dir / "patching"
    p = pd.read_csv(pdir / "handover_head_patching.csv", dtype={"fact_id": str, "head": str})
    a = pd.read_csv(pdir / "handover_attention.csv", dtype={"fact_id": str})
    cp_path = pdir / "causal_patching.csv"
    cp = pd.read_csv(cp_path, dtype={"fact_id": str}) if cp_path.exists() else None

    for ctx in sorted(p.context.unique()):
        d = p[p.context == ctx]
        print(f"\n===== {args.run_dir.name}, {ctx} prompts "
              f"({d.fact_id.nunique()} gated items; test {d[d.split == 'test'].fact_id.nunique()}) =====")

        # 1. whole attention layer vs residual patch
        print("  1. all heads patched together (test items), against the residual patch:")
        for site in ("Q", "READOUT"):
            for layer in sorted(d.layer.unique()):
                s = d[(d["head"] == "all") & (d.site == site) & (d.layer == layer) & (d.split == "test")]
                m, lo, hi = boot(s.delta_margin, ctx, site, layer, "all")
                resid = ""
                if cp is not None:
                    r = cp[(cp.context == ctx) & (cp.experiment == "single_factorial")
                           & (cp.site == site) & (cp.source_condition == "LATLAT")
                           & (cp.layer_or_window.astype(str) == str(layer)) & (cp.truth == 1)
                           & (cp.split == "test")]
                    if len(r):
                        resid = f" | residual patch {r.delta_margin.mean():+.2f}"
                print(f"     {site:7} layer {layer}: all heads {m:+.2f} [{lo:+.2f}, {hi:+.2f}]{resid}")

        # 2. single heads: rank off-test, report on test
        s = d[(d["head"] != "all") & (d.site == args.site) & (d.layer == args.layer)].copy()
        s["head"] = s["head"].astype(int)
        all_heads = d[(d["head"] == "all") & (d.site == args.site) & (d.layer == args.layer)]
        rank = (s[s.split != "test"].groupby("head").delta_margin.mean()
                .sort_values(ascending=False))
        all_test = all_heads[all_heads.split == "test"].delta_margin.mean()
        all_off = all_heads[all_heads.split != "test"].delta_margin.mean()
        print(f"  2. single heads at layer {args.layer}, {args.site}; ranked on "
              f"{s[s.split != 'test'].fact_id.nunique()} non-test items, reported on test "
              f"(all heads: {all_off:+.2f} non-test, {all_test:+.2f} test)")
        test = s[s.split == "test"]
        cum = 0.0
        for k, head in enumerate(rank.index[: args.top], start=1):
            v = test[test["head"] == head].delta_margin
            m, lo, hi = boot(v, ctx, "head", head)
            cum += m
            print(f"     #{k} head {head:2}: non-test {rank[head]:+.2f} | test {m:+.2f} "
                  f"[{lo:+.2f}, {hi:+.2f}]  share of all-heads {m / all_test:.2f}  "
                  f"(top-{k} sum {cum / all_test:.2f})")
        rest = test[~test["head"].isin(rank.index[: args.top])].groupby("head").delta_margin.mean()
        print(f"     remaining {len(rest)} heads on test: mean {rest.mean():+.2f}, "
              f"max {rest.max():+.2f}")
        # stability of the ranking
        rank_test = test.groupby("head").delta_margin.mean().sort_values(ascending=False)
        overlap = len(set(rank.index[: args.top]) & set(rank_test.index[: args.top]))
        print(f"     top-{args.top} on non-test and on test share {overlap} heads; "
              f"Spearman of the full ranking "
              f"{pd.Series(rank).corr(pd.Series(rank_test), method='spearman'):.2f}")

        # 3. attention of the top heads
        at = a[(a.context == ctx) & (a.layer == args.layer) & (a["query"] == args.site)
               & (a.split == "test")]
        print(f"  3. attention from {args.site} at layer {args.layer}, test items "
              f"(share of attention on each name span):")
        for head in rank.index[: args.top]:
            h = at[at["head"] == head].groupby("condition")[["to_E2", "to_E1"]].mean()
            if {"DEVDEV", "LATLAT"} <= set(h.index):
                print(f"     head {head:2}: to E2  Dev--Dev {h.loc['DEVDEV', 'to_E2']:.3f}  "
                      f"Lat--Lat {h.loc['LATLAT', 'to_E2']:.3f} | to E1  Dev--Dev "
                      f"{h.loc['DEVDEV', 'to_E1']:.3f}  Lat--Lat {h.loc['LATLAT', 'to_E1']:.3f}")
        per_head = at.groupby(["head", "condition"]).to_E2.mean().unstack()
        print(f"     all heads, mean attention to E2: Dev--Dev {per_head['DEVDEV'].mean():.3f}, "
              f"Lat--Lat {per_head['LATLAT'].mean():.3f}")

        # 4. effect versus attention, across heads
        eff = test.groupby("head").delta_margin.mean()
        both = pd.concat([eff.rename("effect"), per_head["LATLAT"].rename("attn_LL"),
                          per_head["DEVDEV"].rename("attn_DD")], axis=1).dropna()
        print(f"  4. across {len(both)} heads (test): Spearman(effect, attention to E2 in "
              f"Lat--Lat) {both.effect.corr(both.attn_LL, method='spearman'):+.2f}, "
              f"(effect, attention in Dev--Dev) {both.effect.corr(both.attn_DD, method='spearman'):+.2f}")


if __name__ == "__main__":
    main()
