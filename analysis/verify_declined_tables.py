"""Check three tables paper_tables.py declines to generate.

Those declines are reasonable: each needs a grouping the summary files do not store. But
'not generated' became 'never checked', and half this paper's tables are in that state.
These three are the load-bearing ones, so they are recomputed from causal_patching.csv
and surface_baseline.csv directly.

    python analysis/verify_declined_tables.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAPER = (Path.home() / "Downloads" / "when_entities_align" / "final_draft.tex")
BAD = 0


def table_body(label: str) -> str:
    T = PAPER.read_text(encoding="utf-8")
    i = T.index(r"\label{" + label + "}")
    start = T.index(r"\toprule", i)
    return T[start:T.index(r"\bottomrule", start)]


SKIPPED: list[str] = []


def num(cell: str) -> float | None:
    """A cell's value, or None.

    Anything that looks numeric but does not parse is recorded. A verifier that
    silently drops cells checks less than it claims to: the row terminator on a bold
    last column was enough to hide two whole table columns from this script.
    """
    c = cell.strip().rstrip("\\").strip()
    c = c.replace(r"\textbf{", "").replace("}", "")
    c = c.replace("$-$", "-").replace("$", "").replace("---", "")
    m = re.fullmatch(r"-?\d+(?:\.\d+)?", c)
    if m:
        return float(m.group(0))
    if re.search(r"\d", c):
        SKIPPED.append(cell.strip())
    return None


def report(name: str, stated, got, tol: float = 0.006) -> None:
    global BAD
    ok = got is not None and abs(got - stated) < tol
    BAD += not ok
    shown = "n/a" if got is None else f"{got:.3f}"
    print(f"  {name:44}{stated:>8.3f}{shown:>9}  {'ok' if ok else 'MISMATCH'}")


def patching(tree: str, run: str):
    d = pd.read_csv(ROOT / f"{tree}/{run}/patching/causal_patching.csv")
    return d.assign(layer=pd.to_numeric(d.layer_or_window, errors="coerce"))


def check_profile() -> None:
    print("tab:profile  mean margin change by layer and site, Lat--Lat source, all splits")
    frames = {"Marathi": (patching("results_mr", "qwen_mr"), "mr"),
              "Hindi": (patching("results_hi", "qwen_hi"), "hi")}
    sites = ["E1", "E2", "Q", "READOUT"]
    corpus = None
    for line in table_body("tab:profile").splitlines():
        cells = [c.strip() for c in line.split("&")]
        if len(cells) < 10:
            continue
        if cells[0] and not cells[0].startswith("\\"):
            corpus = cells[0]
        if corpus not in frames:
            continue
        layer = num(cells[1])
        if layer is None:
            continue
        d, native = frames[corpus]
        for offset, ctx in ((2, native), (6, "en")):
            for k, site in enumerate(sites):
                stated = num(cells[offset + k])
                if stated is None:
                    continue
                sel = d[(d.experiment == "single_factorial")
                        & (d.source_condition == "LATLAT") & (d.truth == 1)
                        & (d.context == ctx) & (d.layer == layer) & (d.site == site)]
                got = float(sel.delta_margin.mean()) if len(sel) else None
                report(f"{corpus} L{int(layer)} {ctx} {site}", stated, got)


def check_donor() -> None:
    print("\ntab:donor  E2 variants, held-out test items, peak over layers 10--18")
    cols = [("Marathi", "results_mr", "qwen_mr", "mr"),
            ("English", "results_mr", "qwen_mr", "en"),
            ("Hindi", "results_hi", "qwen_hi", "hi")]
    rows = {"Lat--Lat (used throughout)": "LATLAT", "Lat--Dev": "LATDEV",
            "Dev--Lat": "DEVLAT"}
    for line in table_body("tab:donor").splitlines():
        cells = [c.strip() for c in line.split("&")]
        if len(cells) < 5:
            continue
        variant = cells[1].strip()
        if variant not in rows:
            continue
        for k, (name, tree, run, ctx) in enumerate(cols):
            stated = num(cells[2 + k])
            if stated is None:
                continue
            d = patching(tree, run)
            sel = d[(d.experiment == "single_factorial") & (d.truth == 1)
                    & (d.context == ctx) & (d.split == "test") & (d.site == "E2")
                    & (d.source_condition == rows[variant])
                    & (d.layer >= 10) & (d.layer <= 18)]
            got = (float(sel.groupby("layer").delta_margin.mean().max())
                   if len(sel) else None)
            report(f"{variant} {name}", stated, got)


def check_surface() -> None:
    print("\ntab:surface  string classifier against the probe")
    keys = {
        "Surface baseline, balanced accuracy": "surface balanced accuracy, test pairs",
        "Probe, balanced accuracy": "probe, all",
        "Surface recovery on the model's failures":
            "surface recovery on the model's failures",
        "Probe where the surface baseline is correct": "probe, surface right",
        "Probe where the surface baseline is wrong": "probe, surface wrong",
    }
    src = {c: pd.read_csv(ROOT / f"{t}/{r}/tables/surface_baseline.csv")
           for c, t, r in (("Marathi", "results_mr", "qwen_mr"),
                           ("Hindi", "results_hi", "qwen_hi"))}
    for line in table_body("tab:surface").splitlines():
        cells = [c.strip() for c in line.split("&")]
        if len(cells) < 3 or cells[0] not in keys:
            continue
        for k, corpus in enumerate(("Marathi", "Hindi")):
            stated = num(cells[1 + k])
            if stated is None:
                continue
            row = src[corpus][src[corpus].quantity == keys[cells[0]]]
            got = float(row.value.iloc[0]) if len(row) else None
            report(f"{cells[0][:34]} {corpus}", stated, got)
    print("  note: the AUC rows and probe recovery are not in surface_baseline.csv "
          "and remain unchecked")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    check_profile()
    check_donor()
    check_surface()
    print()
    if SKIPPED:
        print(f"{len(SKIPPED)} numeric-looking cell(s) could not be parsed and were NOT "
              f"checked: {SKIPPED[:6]}")
        print()
    if BAD:
        print(f"{BAD} cell(s) disagree")
        raise SystemExit(1)
    print("every checked cell in tab:profile, tab:donor and tab:surface matches")


if __name__ == "__main__":
    main()
