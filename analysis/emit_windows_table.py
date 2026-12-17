"""Regenerate tab:windows from the patching results, rewriting it in place.

Raising the English cap moved every English cell here. recompute_windows_table.py holds
the paper's values in a STATED dict, so it verifies but cannot update; this emits the
rows from data and refuses to touch a Marathi cell.

    python analysis/emit_windows_table.py            # dry run with a diff
    python analysis/emit_windows_table.py --write
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAPER = (Path.home() / "Downloads" / "when_entities_align" / "final_draft.tex")
BS = chr(92)

ROWS = [
    ("Layers 9--11", "window_factorial", "9_11", "E2"),
    ("Layers 12--14", "window_factorial", "12_14", "E2"),
    ("Layers 15--17", "window_factorial", "15_17", "E2"),
    ("Layers 12--17", "window_factorial", "12_17", "E2"),
    ("Layers 18--20", "window_factorial", "18_20", "E2"),
    ("E1+E2, 12--17", "joint_12_17", "12_17", "E1+E2"),
    ("E2+Q, 12--17", "joint_12_17", "12_17", "E2+Q"),
    ("E1+E2+Q, 12--17", "joint_12_17", "12_17", "E1+E2+Q"),
]


def value(d: pd.DataFrame, ctx: str, exp: str, window: str, sites: str) -> str:
    s = d[(d.experiment == exp) & (d.context == ctx)
          & (d.layer_or_window.astype(str) == window)]
    if sites in ("E1+E2", "E2+Q", "E1+E2+Q"):
        s = s[s.site == sites]
    if s.empty:
        return "--"
    m = s.groupby("fact_id").delta_margin.mean().mean()
    f = s.groupby("fact_id").patched_correct.max().mean()
    num = f"$-{abs(m):.2f}$" if m < 0 else f"{m:.2f}"
    return f"{num} ({f:.2f})"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    d = pd.read_csv(ROOT / "results_mr/qwen_mr/patching/causal_patching.csv")
    d = d[(d.truth == 1) & (d.source_condition == "LATLAT")]

    T = PAPER.read_text(encoding="utf-8")
    i = T.index(BS + "label{tab:windows}")
    start = T.index(BS + "toprule", i)
    end = T.index(BS + "bottomrule", start)
    body = T[start:end]

    fresh = {label: (value(d, "mr", e, w, s), value(d, "en", e, w, s))
             for label, e, w, s in ROWS}

    out, changed, frozen_moved = [], 0, []
    for line in body.splitlines():
        parts = line.split("&")
        if len(parts) != 3:
            out.append(line)
            continue
        label = parts[0].strip()
        if label not in fresh:
            out.append(line)
            continue
        new = list(parts)
        for k, side in enumerate((0, 1), start=1):
            raw = parts[k]
            core = raw.strip()
            tail = BS + BS if core.endswith(BS + BS) else ""
            if tail:
                core = core[:-2].strip()
            bold = core.startswith(BS + "textbf{")
            v = fresh[label][side]
            if bold:
                v = BS + "textbf{" + v + "}"
            if core != v:
                changed += 1
                if side == 0:
                    frozen_moved.append(f"{label}: {core} -> {v}")
            lead = raw[:len(raw) - len(raw.lstrip())]
            pad = " " * max(0, len(core) - len(v))
            new[k] = f"{lead}{v}{pad}{tail}" + ("" if tail else " ")
        out.append("&".join(new).rstrip() if not line.rstrip().endswith(BS + BS)
                   else "&".join(new))

    print(f"{changed} cell(s) rewritten")
    if frozen_moved:
        for f in frozen_moved:
            print(f"  WARNING frozen Marathi cell would move: {f}")
        raise SystemExit("refusing to write; a Marathi cell changed")

    if not args.write:
        for a, b in zip(body.splitlines(), out):
            if a != b:
                print(f"  -  {a}")
                print(f"  +  {b}")
        print("\n(dry run; pass --write to replace the table body)")
        return
    PAPER.write_text(T[:start] + "\n".join(out) + T[end:], encoding="utf-8", newline="\n")
    print("tab:windows body rewritten")


if __name__ == "__main__":
    main()
