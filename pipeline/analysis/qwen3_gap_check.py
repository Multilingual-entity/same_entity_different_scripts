"""Qwen3-8B against Qwen2.5-7B on the Marathi corpus: size of the script gap, and why it shrank.

From the stage 01 behaviour files only (no GPU). For each model and prompt language:
  1. SAME gap: Lat--Lat minus Dev--Dev same-person accuracy, entity level, with interval
  2. separation: entity AUROC per script, and the Lat--Lat minus Dev--Dev AUROC gap with interval
  3. cutoff vs separation: balanced accuracy at the model's own cutoff (margin > 0) and at the best
     in-sample cutoff (optimistic for both models alike)
  4. which items stay hard: native-script same-person items failed on most prompts, and the overlap
     between the two models
  5. tokenizer: whether both models cut the Devanagari names into the same tokens (needs the tokenizers)

    python analysis/qwen3_gap_check.py --results results --runs qwen_mr qwen3_mr --models qwen qwen3
    add --paraphrases 0 1 to drop a template, --out to name the output file
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
SEED = 20260813


def auc(p, n) -> float:
    r = pd.Series(np.r_[p, n]).rank().to_numpy()
    return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def best_ba(p, n) -> float:
    th = np.unique(np.r_[p, n])
    return max(((p > t).mean() + (n <= t).mean()) / 2 for t in th)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--runs", nargs=2, required=True)
    ap.add_argument("--models", nargs=2, default=None, help="model keys, for the tokenizer check")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--paraphrases", type=int, nargs="+", default=None,
                    help="keep only these paraphrase_id values (default: all)")
    ap.add_argument("--out", type=Path, default=None, help="default: <results>/qwen3_gap_check.csv")
    args = ap.parse_args()
    rows, fails = [], {}
    for run in args.runs:
        b = pd.read_csv(args.results / run / "tables" / "behavior.csv", dtype={"fact_id": str})
        if args.paraphrases is not None:
            b = b[b.paraphrase_id.isin(args.paraphrases)]
        print(f"\n===== {run} =====")
        for ctx in ("mr", "en"):
            s = b[b.context == ctx]
            acc = (s[s.truth == 1].groupby(["fact_id", "condition"]).correct.mean().unstack()
                   [["DEVDEV", "LATLAT"]].dropna())
            g = (acc.LATLAT - acc.DEVDEV).to_numpy()
            rng = np.random.default_rng(SEED)
            gd = [g[rng.integers(0, len(g), len(g))].mean() for _ in range(args.draws)]
            m = s.groupby(["fact_id", "truth", "condition"]).yes_minus_no_margin.mean().unstack()
            P, N = m.xs(1, level="truth"), m.xs(0, level="truth")
            ids = P.index.intersection(N.index).to_numpy()
            gap = lambda sel: (auc(P.loc[sel, "LATLAT"].values, N.loc[sel, "LATLAT"].values)
                               - auc(P.loc[sel, "DEVDEV"].values, N.loc[sel, "DEVDEV"].values))
            rng = np.random.default_rng(SEED)
            ad = [gap(rng.choice(ids, len(ids))) for _ in range(min(args.draws, 1000))]
            out = dict(run=run, context=ctx, n=len(g),
                       same_acc_dev=acc.DEVDEV.mean(), same_acc_lat=acc.LATLAT.mean(),
                       same_gap=g.mean(), same_gap_lo=np.quantile(gd, .025), same_gap_hi=np.quantile(gd, .975),
                       auroc_gap=gap(ids), auroc_gap_lo=np.quantile(ad, .025), auroc_gap_hi=np.quantile(ad, .975))
            for cond in ("DEVDEV", "LATLAT"):
                p, n = P[cond].values, N[cond].values
                out[f"diff_acc_{cond.lower()}"] = (s[(s.truth == 0) & (s.condition == cond)].correct.mean())
                out[f"auroc_{cond.lower()}"] = auc(p, n)
                out[f"ba_own_{cond.lower()}"] = ((p > 0).mean() + (n <= 0).mean()) / 2
                out[f"ba_best_{cond.lower()}"] = best_ba(p, n)
                out[f"mean_margin_same_{cond.lower()}"] = p.mean()
                out[f"mean_margin_diff_{cond.lower()}"] = n.mean()
            rows.append(out)
            print(f"  {ctx}: SAME accuracy Dev {out['same_acc_dev']:.3f} Lat {out['same_acc_lat']:.3f}; "
                  f"gap {out['same_gap']:+.3f} [{out['same_gap_lo']:+.3f}, {out['same_gap_hi']:+.3f}]; "
                  f"DIFFERENT accuracy Dev {out['diff_acc_devdev']:.3f} Lat {out['diff_acc_latlat']:.3f}")
            print(f"      AUROC Dev {out['auroc_devdev']:.3f} Lat {out['auroc_latlat']:.3f}; gap "
                  f"{out['auroc_gap']:+.3f} [{out['auroc_gap_lo']:+.3f}, {out['auroc_gap_hi']:+.3f}]")
            print(f"      Dev--Dev balanced accuracy at own cutoff {out['ba_own_devdev']:.3f}, at best in-sample "
                  f"cutoff {out['ba_best_devdev']:.3f}; mean margin SAME {out['mean_margin_same_devdev']:+.2f} "
                  f"DIFFERENT {out['mean_margin_diff_devdev']:+.2f}")
            sd = s[(s.truth == 1) & (s.condition == "DEVDEV")].groupby("fact_id").correct.mean()
            fails[(run, ctx)] = set(sd[sd < 0.5].index)
    print("\nItems failed on most native-script prompts (SAME):")
    for ctx in ("mr", "en"):
        a, q = fails[(args.runs[0], ctx)], fails[(args.runs[1], ctx)]
        print(f"  {ctx}: {args.runs[0]} {len(a)}, {args.runs[1]} {len(q)}, "
              f"{args.runs[1]} failures also failed by {args.runs[0]}: {len(q & a)} of {len(q)}")
        rows.append(dict(run="overlap", context=ctx, n=len(q), same_gap=len(q & a)))
    if args.models:
        root = Path(__file__).resolve().parents[1]
        sys.path[:0] = [str(root), str(root / "pipeline")]
        import pipeline_common as pc
        c = pd.read_csv(args.results / args.runs[0] / "data" / "corpus.csv")
        names = pd.concat([c.name_a_dev, c.name_b_dev]).dropna().unique()
        t0, t1 = (pc.load_tokenizer_only(k) for k in args.models)
        n0 = np.array([len(t0.encode(x, add_special_tokens=False)) for x in names])
        n1 = np.array([len(t1.encode(x, add_special_tokens=False)) for x in names])
        same = np.mean([t0.encode(x, add_special_tokens=False) == t1.encode(x, add_special_tokens=False)
                        for x in names])
        print(f"\nTokenizer: {len(names)} Devanagari names; tokens per name {n0.mean():.2f} vs {n1.mean():.2f}; "
              f"identical token sequences {same:.1%}")
    out = args.out or args.results / "qwen3_gap_check.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
