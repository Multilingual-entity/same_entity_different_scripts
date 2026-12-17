"""Check every number in the paper's frozen-test mediator table against the item file."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAPER = (Path.home() / "Downloads" / "when_entities_align" / "final_draft.tex")
ROWS = {"Whole patch": ("fullpatch", 0), "Local sensitivity": ("jacobian", 1),
        "Mean difference": ("meandiff", 1), "Donor PCA": ("pca", 1),
        "Probe": ("probe", 1), "Random": ("random", 1)}


def pf(f: pd.DataFrame, col: str) -> float:
    return f.groupby("fact_id")[col].mean().mean() if len(f) else float("nan")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    d = pd.read_csv(ROOT / "mediator_pull/mr_test_/mediator_items.csv")
    d["fact_id"] = d.fact_id.astype(str)
    d = d[d.layer == 16]

    T = PAPER.read_text(encoding="utf-8")
    i = T.index(r"\label{tab:mediator}")
    body = T[T.index(r"\begin{tabular}{lccccccc}", i - 3000):i]

    stated = {}
    for line in body.splitlines():
        m = re.match(r"\s*([A-Za-z' ]+?)\s*&(.+?)\\\\", line)
        if m and m.group(1).strip() in ROWS:
            vals = [v.strip().replace("$", "").replace("−", "-")
                    for v in m.group(2).split("&")]
            stated[m.group(1).strip()] = [float(v) for v in vals]

    print(f"{len(stated)} rows read from the paper\n")
    bad = 0
    for name, said in stated.items():
        method, rank = ROWS[name]
        got = []
        for ctx in ("mr", "en"):
            a = d[(d.context == ctx) & (d.method == method) & (d["rank"] == rank)]
            col = "delta_full" if method == "fullpatch" else "delta_mediated"
            got += [pf(a[a.group == "gated"], col),
                    pf(a[a.group == "never"], col),
                    pf(a[a.group == "never"], "abs_change")]
        marks = []
        for s, g in zip(said, got):
            ok = abs(g - s) < 0.005
            bad += not ok
            marks.append("ok" if ok else f"PAPER {s:.2f} DATA {g:.2f}")
        print(f"  {name:20}{'  '.join(marks)}")

    # the claim the section rests on: signed equals absolute for the mean difference
    print()
    for ctx in ("mr", "en"):
        a = d[(d.context == ctx) & (d.method == "meandiff") & (d["rank"] == 1)
              & (d.group == "never")]
        s, ab = pf(a, "delta_mediated"), pf(a, "abs_change")
        print(f"  mean difference on never, {ctx}: signed {s:.2f}, absolute {ab:.2f}, "
              f"{'coincide' if abs(s - ab) < 0.02 else 'DIFFER'}")

    neg = d[(d.group == "negatives")]
    print(f"  negative-pair accuracy: min {neg.mediated_correct.min():.2f}, "
          f"max {neg.mediated_correct.max():.2f}")

    print()
    if bad:
        print(f"{bad} cell(s) disagree")
        raise SystemExit(1)
    print(f"every cell in tab:mediator matches the item file ({len(stated) * 6} cells)")


if __name__ == "__main__":
    main()
