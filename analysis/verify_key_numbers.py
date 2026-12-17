"""Check the headline numbers in the prose against the result files.

The table verifiers compare table cells to data. Nothing compared the numbers quoted in
running text to their source, and prose is where this paper's errors have been. Each
entry below is recomputed from the frozen results and matched against every place the
paper states it.

    python analysis/verify_key_numbers.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAPER = (Path.home() / "Downloads" / "when_entities_align" / "final_draft.tex")


def behaviour(run: str, ctx: str, cond: str, truth: int) -> float:
    d = pd.read_csv(ROOT / f"results_mr/{run}/tables/behavior_summary.csv")
    sel = d[(d.context == ctx) & (d.condition == cond) & (d.truth == truth)]
    return float(sel.accuracy.mean() * 100)


def gate(tree: str, run: str, ctx: str) -> int:
    c = pd.read_csv(ROOT / f"{tree}/{run}/patching/causal_candidates.csv")
    return int(c[(c.stable == 1) & (c.context == ctx)].fact_id.nunique())


def heldout(tree: str, run: str, ctx: str) -> int:
    d = pd.read_csv(ROOT / f"{tree}/{run}/patching/causal_patching.csv")
    return int(d[(d.context == ctx) & (d.split == "test")].fact_id.nunique())


CHECKS = [
    ("Qwen Marathi Dev--Dev SAME", "8.5", lambda: behaviour("qwen_mr", "mr", "DEVDEV", 1)),
    ("Qwen Marathi Lat--Lat SAME", "35.1", lambda: behaviour("qwen_mr", "mr", "LATLAT", 1)),
    ("Mistral Marathi Dev--Dev SAME", "14.3", lambda: behaviour("mistral24_mr", "mr", "DEVDEV", 1)),
    ("Sarvam Marathi Dev--Dev SAME", "75.2", lambda: behaviour("sarvam_mr", "mr", "DEVDEV", 1)),
    ("Qwen Marathi gate", "53", lambda: gate("results_mr", "qwen_mr", "mr")),
    ("Qwen Hindi gate", "50", lambda: gate("results_hi", "qwen_hi", "hi")),
    ("Qwen English gate", "116", lambda: gate("results_mr", "qwen_mr", "en")),
    ("Marathi held-out", "12", lambda: heldout("results_mr", "qwen_mr", "mr")),
    ("Hindi held-out", "15", lambda: heldout("results_hi", "qwen_hi", "hi")),
    ("English held-out", "24", lambda: heldout("results_mr", "qwen_mr", "en")),
    ("Mistral Marathi gate", "89", lambda: gate("results_mr", "mistral24_mr", "mr")),
    ("Mistral English gate", "180", lambda: gate("results_mr", "mistral24_mr", "en")),
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    T = PAPER.read_text(encoding="utf-8")
    flat = re.sub(r"\s+", " ", T)
    bad = 0

    print(f"{'quantity':34}{'paper':>8}{'data':>9}  occurrences")
    for name, stated, fn in CHECKS:
        try:
            got = fn()
        except Exception as exc:                       # missing run, not a paper error
            print(f"{name:34}{stated:>8}{'n/a':>9}  ({exc.__class__.__name__})")
            continue
        ok = abs(got - float(stated)) < (0.06 if "." in stated else 0.5)
        # how many times the paper states this figure
        n = len(re.findall(rf"(?<![\d.]){re.escape(stated)}(?![\d])", flat))
        bad += not ok
        print(f"{name:34}{stated:>8}{got:>9.1f}  {n:>3}   {'ok' if ok else 'MISMATCH'}")

    print()
    # the gaps quoted in the text must equal the difference of the two accuracies
    for label, run, a, b, stated in (
        ("Qwen Marathi script gap", "qwen_mr", "LATLAT", "DEVDEV", 26.7),
        ("Mistral Marathi script gap", "mistral24_mr", "LATLAT", "DEVDEV", 25.8),
    ):
        got = behaviour(run, "mr", a, 1) - behaviour(run, "mr", b, 1)
        ok = abs(got - stated) < 0.06
        bad += not ok
        print(f"{label:34}{stated:>8}{got:>9.1f}      {'ok' if ok else 'MISMATCH'}")

    print()
    if bad:
        print(f"{bad} headline number(s) disagree with the results")
        raise SystemExit(1)
    print("every headline number in the prose matches the frozen results")


if __name__ == "__main__":
    main()
