"""Which of the paper's tables is any script actually checking?

paper_tables.py checks the ones it generates. Three later tables have their own
verifiers. Anything in neither list is trusted purely because it was typed correctly,
which is the category two errors have already come from.
"""
import re
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PAPER = (Path.home() / "Downloads" / "when_entities_align" / "final_draft.tex")
T = PAPER.read_text(encoding="utf-8")
B = chr(92)

tables = []
for m in re.finditer(B + B + r"label\{(tab:[^}]*)\}", T):
    tables.append(m.group(1))

out = subprocess.run(
    [sys.executable, str(HERE / "paper_tables.py"), "--check",
     "--results", "../results_mr", "--results", "../results_hi",
     "--paper", str(PAPER)],
    capture_output=True, text=True, cwd=HERE.parent)
blob = out.stdout
checked = set(re.findall(r"^ok\s+(tab:\S+)", blob, re.M))
declined = set(re.findall(r"^  (tab:\S+)\s{2,}", blob, re.M))

# tables with a dedicated verifier in this directory
dedicated = {}
for script in HERE.glob("verify_*table*.py"):
    for lab in re.findall(r"tab:[a-z]+", script.read_text(encoding="utf-8")):
        dedicated.setdefault(lab, script.name)

print(f"{len(tables)} table labels in the paper\n")
print(f"{'label':22}{'status'}")
unverified = []
for t in sorted(set(tables)):
    if t in checked:
        status = "checked by paper_tables.py"
    elif t in dedicated:
        status = f"checked by {dedicated[t]}"
    elif t in declined:
        status = "declined by paper_tables.py, no other check"
        unverified.append(t)
    else:
        status = "NO CHECK AT ALL"
        unverified.append(t)
    print(f"{t:22}{status}")

print()
print(f"{len(unverified)} table(s) without an automated check:")
for t in unverified:
    print(f"  {t}")
