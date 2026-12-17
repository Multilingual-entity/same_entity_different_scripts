"""Check every number in the paper's arms table against the item files.

Written after two near-misses: values typed from a pattern rather than computed, and a
ratio whose numerator and denominator were aggregated differently. This recomputes each
cell and compares it to what the paper says.

    python analysis/verify_arms_table.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAPER = (Path.home() / "Downloads" / "when_entities_align" / "final_draft.tex")
ARMS = {"Item's own": "matched", "Another item's": "shuffled", "Constant": "fixed"}
COLUMNS = ["mr", "hi", "en"]


def per_fact(f: pd.DataFrame, col: str) -> float:
    return f.groupby("fact_id")[col].mean().mean() if len(f) else float("nan")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    d = pd.concat([pd.read_csv(ROOT / f"mediator_pull/{t}/mediator_items.csv")
                   for t in ("mr_arms", "hi_arms")], ignore_index=True)
    d["fact_id"] = d.fact_id.astype(str)
    d = d[(d.layer == 16) & (d.method == "jacobian") & (d["rank"] == 1)]

    text = PAPER.read_text(encoding="utf-8")
    body = text[text.index(r"\label{tab:arms}") - 2200:text.index(r"\label{tab:arms}")]

    stated, arm = {}, None
    for line in body.splitlines():
        for name in ARMS:
            if line.strip().startswith(name):
                arm = ARMS[name]
        m = re.search(r"&\s*(t\d\d[a-z]\d)\s*&(.+?)\\\\", line)
        if m and arm:
            vals = [v.strip().replace("$", "").replace("−", "-")
                    for v in m.group(2).split("&")]
            for ctx, v in zip(COLUMNS, vals):
                stated[(arm, m.group(1), ctx)] = float(v)

    print(f"{len(stated)} cells read from the paper\n")
    print(f"{'arm':10}{'fold':8}{'ctx':5}{'paper':>8}{'data':>8}  verdict")
    bad = 0
    for (arm, fold, ctx), said in sorted(stated.items()):
        a = d[(d.context == ctx) & (d.fold == fold) & (d.coefficient == arm)]
        g = per_fact(a[a.group == "gated"], "delta_mediated")
        n = per_fact(a[a.group == "never"], "delta_mediated")
        got = n / g
        ok = abs(got - said) < 0.005
        bad += not ok
        print(f"{arm:10}{fold:8}{ctx:5}{said:>8.2f}{got:>8.2f}  {'ok' if ok else 'MISMATCH'}")

    print()
    if bad:
        print(f"{bad} cell(s) disagree with the data")
        raise SystemExit(1)
    print("every cell in tab:arms matches the item files")

    # The two ranges quoted in the prose must bracket the table.
    item_derived = [v for (a, _, _), v in stated.items() if a != "fixed"]
    constant = [v for (a, _, _), v in stated.items() if a == "fixed"]
    print(f"item-derived range {min(item_derived):+.2f} to {max(item_derived):+.2f} "
          f"(prose says -0.15 to 0.23)")
    print(f"constant range     {min(constant):+.2f} to {max(constant):+.2f} "
          f"(prose says 0.68 to 1.10)")


if __name__ == "__main__":
    main()
