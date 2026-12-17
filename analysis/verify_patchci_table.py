"""Check tab:patchci against a fresh run of patching_bootstrap.py."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = (Path.home() / "Downloads" / "when_entities_align" / "final_draft.tex")
ROWS = {"First entity (E1)": "E1", "Second entity (E2)": "E2",
        "Question mark (Q)": "Q", "Readout (R)": "READOUT",
        "E2 minus wrong-entity donor": "E2 minus wrong-entity"}
COLS = ["mr", "hi", "en"]


def bootstrap_values(split: str = "test") -> dict:
    """Qwen rows only: Marathi and English from the Marathi run, Hindi from the Hindi run."""
    out = {}
    for results, contexts, keep in (("../results_mr", ["mr", "en"], {"mr", "en"}),
                                    ("../results_hi", ["hi", "en"], {"hi"})):
        r = subprocess.run(
            [sys.executable, str(HERE / "patching_bootstrap.py"),
             "--results", results, "--contexts", *contexts, "--split", split],
            capture_output=True, text=True, cwd=HERE.parent)
        block = re.search(r"^qwen_\w+\n(.*?)(?:\n\n|\Z)", r.stdout, re.S | re.M)
        if not block:
            raise SystemExit(f"no qwen block from {results}:\n{r.stdout[:400]}{r.stderr[:400]}")
        for line in block.group(1).splitlines():
            m = re.match(r"\s+(\w+)\s+(.+?)\s+([+-][\d.]+) \[\s*([+-][\d.]+),\s*([+-][\d.]+)\]", line)
            if m and m.group(1) in keep:
                out[(m.group(1), m.group(2).strip())] = tuple(float(m.group(i)) for i in (3, 4, 5))
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    T = PAPER.read_text(encoding="utf-8")
    i = T.index(r"\label{tab:patchci}")
    body = T[i:T.index(r"\end{tabular}", i)]

    bad = 0
    checked = 0
    got = bootstrap_values("test")
    for line in body.splitlines():
        if "Every gated item" in line:
            print("  -- switching to the full gated set --")
            got = bootstrap_values("all")
        m = re.match(r"\s*(.+?)\s*&(.+?)\\\\", line)
        if not m or m.group(1).strip() not in ROWS:
            continue
        quantity = ROWS[m.group(1).strip()]
        cells = [c.strip() for c in m.group(2).split("&")]
        for ctx, cell in zip(COLS, cells):
            nums = re.findall(r"-?\d+\.\d+", cell.replace("$-$", "-").replace(r"\textbf{", ""))
            if len(nums) != 3:
                print(f"  cannot parse {quantity} {ctx}: {cell!r}")
                bad += 1
                continue
            said = tuple(float(x) for x in nums)
            ref = got.get((ctx, quantity))
            if ref is None:
                print(f"  MISSING from bootstrap: {ctx} {quantity}")
                bad += 1
                continue
            ok = all(abs(a - b) < 0.015 for a, b in zip(said, ref))
            checked += 1
            bad += not ok
            print(f"  {quantity:28}{ctx:4}paper {said}  data {ref}  {'ok' if ok else 'MISMATCH'}")

    print()
    if bad:
        print(f"{bad} problem(s)")
        raise SystemExit(1)
    print(f"every cell in tab:patchci matches patching_bootstrap.py ({checked} cells)")


if __name__ == "__main__":
    main()
