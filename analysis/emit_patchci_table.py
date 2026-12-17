"""Generate the body of tab:patchci from patching_bootstrap.py, and rewrite it in place.

Typing bootstrap output into LaTeX by hand has produced one wrong cell already. This
emits the rows, so the table cannot drift from the analysis that produced it.

    python analysis/emit_patchci_table.py            # print the rows
    python analysis/emit_patchci_table.py --write    # replace them in the paper
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = (Path.home() / "Downloads" / "when_entities_align" / "final_draft.tex")
LABELS = [("E1", "First entity (E1)"), ("E2", "Second entity (E2)"),
          ("Q", "Question mark (Q)"), ("READOUT", "Readout (R)"),
          ("E2 minus wrong-entity", "E2 minus wrong-entity donor")]
COLS = ["mr", "hi", "en"]
BOLD = {"E2"}


def values(split: str) -> dict:
    out = {}
    for results, contexts, keep in (("../results_mr", ["mr", "en"], {"mr", "en"}),
                                    ("../results_hi", ["hi"], {"hi"})):
        r = subprocess.run(
            [sys.executable, str(HERE / "patching_bootstrap.py"), "--results", results,
             "--contexts", *contexts, "--split", split],
            capture_output=True, text=True, cwd=HERE.parent)
        block = re.search(r"^qwen_\w+\n(.*?)(?:\n\n|\Z)", r.stdout, re.S | re.M)
        if not block:
            raise SystemExit(f"no qwen block:\n{r.stdout[-500:]}\n{r.stderr[-500:]}")
        for line in block.group(1).splitlines():
            m = re.match(r"\s+(\w+)\s+(.+?)\s+([+-][\d.]+) \[\s*([+-][\d.]+),"
                         r"\s*([+-][\d.]+)\]\s+n=\s*(\d+)", line)
            if m and m.group(1) in keep:
                out[(m.group(1), m.group(2).strip())] = (
                    float(m.group(3)), float(m.group(4)), float(m.group(5)), int(m.group(6)))
    return out


def cell(v, bold: bool) -> str:
    if v is None:
        return "--"
    mean, lo, hi, _ = v
    def f(x: float) -> str:
        return f"$-${abs(x):.2f}" if x < 0 else f"{x:.2f}"
    head = rf"\textbf{{{mean:.2f}}}" if bold and mean >= 0 else f(mean)
    return f"{head} [{f(lo)}, {f(hi)}]"


def rows_for(split: str) -> tuple[str, list[int]]:
    got = values(split)
    ns = [got.get((c, "E2"), (0, 0, 0, 0))[3] for c in COLS]
    body = ""
    for key, label in LABELS:
        cells = [cell(got.get((c, key)), key in BOLD) for c in COLS]
        body += f"{label} & " + " & ".join(cells) + r" \\" + "\n"
    return body, ns


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    test_body, test_n = rows_for("test")
    all_body, all_n = rows_for("all")
    print(f"held-out n: {test_n}   full gated n: {all_n}\n")
    print(test_body)
    print(all_body)
    if not args.write:
        print("(dry run; pass --write to replace the table body)")
        return

    T = PAPER.read_text(encoding="utf-8")
    i = T.index(r"\label{tab:patchci}")
    start = T.index(r"\midrule", T.index(r"\toprule", i))
    end = T.index(r"\bottomrule", i)
    new = (r"\midrule" "\n"
           r"\multicolumn{4}{l}{\emph{Held-out test items} "
           f"($n={test_n[0]}$, ${test_n[1]}$, ${test_n[2]}$)}}" r" \\" "\n"
           f"{test_body}"
           r"\midrule" "\n"
           r"\multicolumn{4}{l}{\emph{Every gated item patched} "
           f"($n={all_n[0]}$, ${all_n[1]}$, ${all_n[2]}$)}}" r" \\" "\n"
           f"{all_body}")
    PAPER.write_text(T[:start] + new + T[end:], encoding="utf-8")
    print("table body rewritten from the bootstrap output")


if __name__ == "__main__":
    main()
