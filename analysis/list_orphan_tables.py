"""Every table label the text never points at, with the prose that should point at it."""
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
T = (Path.home() / "Downloads" / "when_entities_align" / "final_draft.tex").read_text(encoding="utf-8")
B = chr(92)

labels = set(re.findall(B + B + r"label\{([^}]*)\}", T))
refs = {k.strip() for g in re.findall(B + B + r"(?:eq|page|auto)?ref\{([^}]*)\}", T)
        for k in g.split(",")}
orphans = sorted(x for x in labels - refs if x.startswith("tab:"))

for o in orphans:
    i = T.index("label{" + o + "}")
    # the section this table sits in, and that section's prose up to the table
    starts = [m.start() for m in re.finditer(B + B + r"section\{", T) if m.start() < i]
    sec_start = starts[-1] if starts else 0
    prose = T[sec_start:i]
    # strip out any other float bodies so only running text remains
    prose = re.sub(B + B + r"begin\{table\*?\}.*?" + B + B + r"end\{table\*?\}", "",
                   prose, flags=re.S)
    prose = re.sub(B + B + r"begin\{tabular\}.*?" + B + B + r"end\{tabular\}", "",
                   prose, flags=re.S)
    prose = re.sub(B + B + r"caption\{.*", "", prose, flags=re.S)
    prose = re.sub(r"[ \t\n]+", " ", prose).strip()
    print("=" * 92)
    print(f"{o}   (line {T[:i].count(chr(10)) + 1})")
    print("=" * 92)
    print(prose[:900] if prose else "(no prose before this table)")
    print()
