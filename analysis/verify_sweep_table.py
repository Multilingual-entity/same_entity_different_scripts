"""Check every number in the paper's subspace sweep table against the item files."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAPER = (Path.home() / "Downloads" / "when_entities_align" / "final_draft.tex")
COLUMNS = [("fullpatch", 0), ("jacobian", 1), ("jacobian", 8), ("meandiff", 1),
           ("pca", 1), ("probe", 1), ("random", 1)]


def cell(d: pd.DataFrame, layer: int, method: str, rank: int) -> float:
    h = d[(d.layer == layer) & (d.method == method) & (d["rank"] == rank)]
    if h.empty:
        return float("nan")
    per_fold = [h[h.fold == f].groupby("fact_id").delta_mediated.mean().mean()
                for f in sorted(h.fold.unique())]
    return float(np.nanmean(per_fold))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    T = PAPER.read_text(encoding="utf-8")
    i = T.index(r"\label{tab:sweep}")
    body = T[T.index(r"\begin{tabular}{lrrrrrrr}", i - 3000):i]

    which, stated = None, {}
    for line in body.splitlines():
        if "Marathi prompts" in line:
            which = "mr"
        elif "Hindi prompts" in line:
            which = "hi"
        m = re.match(r"\s*(1[2-7])\s*&(.+?)\\\\", line)
        if m and which:
            vals = [v.strip().replace("$", "").replace("−", "-")
                    for v in m.group(2).split("&")]
            stated[(which, int(m.group(1)))] = [float(v) for v in vals]

    print(f"{len(stated)} rows read from the paper\n")
    bad = 0
    for (ctx, layer), said in sorted(stated.items()):
        src = "mr_val_" if ctx == "mr" else "hi_"
        d = pd.read_csv(ROOT / f"mediator_pull/{src}/mediator_items.csv")
        d["fact_id"] = d.fact_id.astype(str)
        d = d[(d.context == ctx) & (d.group == "gated")]
        got = [cell(d, layer, m, r) for m, r in COLUMNS]
        for (m, r), s, g in zip(COLUMNS, said, got):
            ok = abs(g - s) < 0.005
            bad += not ok
            if not ok:
                print(f"  MISMATCH {ctx} L{layer} {m} r{r}: paper {s:.2f}, data {g:.2f}")
        print(f"  {ctx} L{layer}: {'ok' if all(abs(g - s) < 0.005 for s, g in zip(said, got)) else 'SEE ABOVE'}")

    print()
    if bad:
        print(f"{bad} cell(s) disagree")
        raise SystemExit(1)
    print(f"every cell in tab:sweep matches the item files ({len(stated) * len(COLUMNS)} cells)")

    # the claims made in the appendix prose
    probe = [stated[k][5] for k in stated]
    rand = [stated[k][6] for k in stated]
    print(f"probe max {max(probe):+.2f} (prose says never exceeds 0.08)")
    print(f"random max {max(rand):+.2f} (prose says never exceeds 0.06)")


if __name__ == "__main__":
    main()
