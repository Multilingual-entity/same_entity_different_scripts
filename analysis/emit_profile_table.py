"""Regenerate the body of tab:profile, rewriting it in place.

Raising the English cap from 60 to the full 116 and 107 changed every English cell in
this table. There was no emitter, only verify_declined_tables.py, so the cells would
have had to be retyped. This emits them with the same selection that verifier uses, so
the two cannot disagree.

    python analysis/emit_profile_table.py            # print the rows and the diff
    python analysis/emit_profile_table.py --write    # replace them in the paper
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER = (Path.home() / "Downloads" / "when_entities_align" / "final_draft.tex")
SITES = ["E1", "E2", "Q", "READOUT"]
BS = chr(92)


def patching(tree: str, run: str) -> pd.DataFrame:
    d = pd.read_csv(ROOT / f"{tree}/{run}/patching/causal_patching.csv")
    return d.assign(layer=pd.to_numeric(d.layer_or_window, errors="coerce"))


def cell(d: pd.DataFrame, ctx: str, layer: float, site: str) -> str:
    """One cell in the paper's own notation: negatives as $-0.46$, not a bare minus."""
    sel = d[(d.experiment == "single_factorial") & (d.source_condition == "LATLAT")
            & (d.truth == 1) & (d.context == ctx) & (d.layer == layer)
            & (d.site == site)]
    if not len(sel):
        return "---"
    v = float(sel.delta_margin.mean())
    return f"$-{abs(v):.2f}$" if v < 0 else f"{v:.2f}"


def repad(original: str, fresh: str) -> str:
    """Keep the column padding the table was written with.

    Rebuilding rows by joining on ' & ' reflows every line and produces a diff in which
    real changes are invisible among whitespace ones.
    """
    lead = original[:len(original) - len(original.lstrip())]
    trail = original[len(original.rstrip()):]
    tail = ""
    core = original.strip()
    if core.endswith(BS + BS):
        tail = BS + BS
        core = core[:-2].rstrip()
    pad = " " * max(0, len(core) - len(fresh))
    return f"{lead}{fresh}{pad}{tail}{trail}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    T = PAPER.read_text(encoding="utf-8")
    i = T.index(BS + "label{tab:profile}")
    start = T.index(BS + "toprule", i)
    end = T.index(BS + "bottomrule", start)
    body = T[start:end]

    frames = {"Marathi": (patching("results_mr", "qwen_mr"), "mr"),
              "Hindi": (patching("results_hi", "qwen_hi"), "hi")}
    corpus = None
    out_lines, changed, kept, by_ctx = [], 0, 0, {}
    for line in body.splitlines():
        raw = line.split("&")
        cells = [c.strip() for c in raw]
        if len(cells) < 10:
            out_lines.append(line)
            continue
        if cells[0] and not cells[0].startswith(BS):
            corpus = cells[0]
        if corpus not in frames:
            out_lines.append(line)
            continue
        m = re.search(r"-?\d+", cells[1])
        if not m:
            out_lines.append(line)
            continue
        layer = float(m.group(0))
        d, native = frames[corpus]
        new = list(raw)
        for offset, ctx in ((2, native), (6, "en")):
            for k, site in enumerate(SITES):
                idx = offset + k
                if idx >= len(new):
                    continue
                fresh = cell(d, ctx, layer, site)
                # Bolding marks the per-column peak and is the author's, not the
                # data's. Stripping it would look like a value change and silently
                # remove the emphasis the table depends on.
                before = new[idx].strip().replace(BS + BS, "").strip()
                if before.startswith(BS + "textbf{"):
                    fresh = BS + "textbf{" + fresh + "}"
                if before != fresh:
                    changed += 1
                    by_ctx[ctx] = by_ctx.get(ctx, 0) + 1
                else:
                    kept += 1
                new[idx] = repad(new[idx], fresh)
        out_lines.append("&".join(new))

    rebuilt = "\n".join(out_lines)
    print(f"{changed} cell(s) rewritten, {kept} unchanged")
    print(f"  by context: {by_ctx}")
    frozen = {k: v for k, v in by_ctx.items() if k in ("mr", "hi")}
    if frozen:
        print(f"  WARNING: {frozen} frozen cells would change. Raising the English cap "
              f"must not move them; stop and find out why.")
    if not args.write:
        for a, b in zip(body.splitlines(), out_lines):
            if a != b:
                print(f"  -  {a[:100]}")
                print(f"  +  {b[:100]}")
        print("\n(dry run; pass --write to replace the table body)")
        return

    PAPER.write_text(T[:start] + rebuilt + T[end:], encoding="utf-8", newline="\n")
    print("tab:profile body rewritten")


if __name__ == "__main__":
    main()
