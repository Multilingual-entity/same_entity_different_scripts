"""Summary of 23_value_swap.py: does Mistral's handover run through values or through MLPs?

For each prompt language, item set (test, non-test, all), layer and intervention: mean margin
change on SAME and DIFFERENT pairs with an item-clustered 95% interval, and the SAME change as a
share of the layer's resid patch on the same items. The logged prediction
(PROTOCOL_2026-11-04.md, section 5):
  values   head content > 0 where head mass is about 0, and content + mass close to both
  MLPs     mlp_out carries most of (resid - attn_out), head content about 0

    python analysis/value_swap_summary.py --run-dir results/mistral24_either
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
ORDER = ["resid", "attn_out", "mlp_out", "full", "both", "content", "mass"]


def rng_for(*key):
    digest = hashlib.sha256("|".join(map(str, key)).encode()).digest()[:8]
    return np.random.default_rng(SEED + int.from_bytes(digest, "big") % 2 ** 32)


def ci(v: np.ndarray, *key) -> tuple[float, float]:
    rng = rng_for(*key)
    draws = [rng.choice(v, len(v)).mean() for _ in range(DRAWS)]
    return tuple(np.quantile(draws, [0.025, 0.975]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--file", default="value_swap_L19_L20_L21_READOUT.csv")
    args = ap.parse_args()
    d = pd.read_csv(args.run_dir / "patching" / args.file, dtype={"fact_id": str, "heads": str})
    if "span" not in d:
        d["span"] = np.where(d.kind.isin(["content", "mass", "both"]), "E2", "")
    d["span"] = d["span"].fillna("")
    zero = (d.delta_margin == 0).mean()
    grid = np.isclose(d.patched_margin * 16, np.round(d.patched_margin * 16)).mean()
    print(f"{args.file}: item changes exactly 0: {zero:.1%}; margins on the 0.0625 grid: {grid:.1%}")
    d["group"] = np.where(d.split == "test", "test", "non-test")
    out = []
    for ctx in sorted(d.context.unique()):
        for group in ("test", "non-test", "all"):
            g = d[d.context == ctx] if group == "all" else d[(d.context == ctx) & (d.group == group)]
            n = g.fact_id.nunique()
            print(f"\n===== {ctx} prompts, {group} items (n={n}) =====")
            print(f"  {'layer':>5} {'kind':9} {'heads':>5} {'span':>5} {'SAME':>22} {'DIFFERENT':>22} "
                  f"{'share of resid':>15}")
            for layer in sorted(g.layer.unique()):
                gl = g[g.layer == layer]
                resid = gl[(gl.kind == "resid") & (gl.truth == 1)].delta_margin.mean()
                keys = (gl[["kind", "heads", "span"]].drop_duplicates()
                        .assign(o=lambda x: x.kind.map(ORDER.index))
                        .sort_values(["heads", "o", "span"]))
                for kind, heads, span in zip(keys.kind, keys.heads, keys.span):
                    cell = {}
                    for truth in (1, 0):
                        v = (gl[(gl.kind == kind) & (gl.heads == heads) & (gl.span == span)
                                & (gl.truth == truth)]
                             .groupby("fact_id").delta_margin.mean().to_numpy())
                        lo, hi = ci(v, ctx, group, layer, kind, heads, span, truth)
                        cell[truth] = (v.mean(), lo, hi)
                    s = cell[1][0] / resid if resid == resid and resid else np.nan
                    fmt = lambda c: (f"{c[0]:+.2f} [{c[1]:+.2f}, {c[2]:+.2f}]"
                                     + ("*" if c[1] > 0 or c[2] < 0 else " "))
                    print(f"  {layer:>5} {kind:9} {heads:>5} {span:>5} {fmt(cell[1]):>22} {fmt(cell[0]):>22} "
                          f"{s:>15.2f}")
                    out.append(dict(context=ctx, group=group, n=n, layer=layer, kind=kind,
                                    heads=heads, span=span, same=cell[1][0], same_lo=cell[1][1],
                                    same_hi=cell[1][2], diff=cell[0][0], diff_lo=cell[0][1],
                                    diff_hi=cell[0][2], share_of_resid=s))
    path = args.run_dir / "patching" / args.file.replace("value_swap_", "value_swap_summary_")
    pd.DataFrame(out).to_csv(path, index=False)
    print(f"\nSaved: {path}")

    # attention share on each span at the readout for the named heads, Dev--Dev vs Lat--Lat
    print("\nAttention share on each span at the readout (mean over SAME items, all splits):")
    s = d[d.kind.isin(["mass", "content", "both"]) & (d.heads != "all") & (d.truth == 1)]
    s = s.drop_duplicates(["fact_id", "context", "layer", "heads", "span"])
    for (ctx, layer, h, sp), g in s.groupby(["context", "layer", "heads", "span"]):
        print(f"  {ctx} L{layer} head {h} {sp:>4}: Dev--Dev {g.own_mass.astype(float).mean():.3f}, "
              f"Lat--Lat {g.donor_mass.astype(float).mean():.3f}")


if __name__ == "__main__":
    main()
