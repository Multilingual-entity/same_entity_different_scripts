"""Two things reviewers flagged about tone and drift.

One: has any part of the paper drifted back to localising the *deficit* to E2, which the
experiments do not support?

Two: how many hedging sentences are there, and where do they cluster? The caveats are
right; stating the same one four times is what makes the paper read as defensive.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

PAPER = (Path.home() / "Downloads" / "when_entities_align" / "final_draft.tex")
B = chr(92)

DRIFT = [
    r"localis\w+ the (deficit|failure|mechanism)",
    r"the (deficit|failure) (is|lies) (at|in) E2",
    r"we localise the",
    r"entity (knowledge|association) is (stored|present) (at|in)",
]
HEDGE = [
    r"we do not claim", r"we do not interpret", r"we do not read",
    r"we do not treat", r"does not (show|establish|prove|separate)",
    r"we cannot say", r"we cannot resolve", r"not evidence that",
    r"rather than a", r"is not in itself", r"we draw no conclusion",
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    T = PAPER.read_text(encoding="utf-8")
    body = re.sub(r"\\begin\{(table|figure)\*?\}.*?\\end\{\1\*?\}", " ", T, flags=re.S)
    body = re.sub(r"\s+", " ", body)

    print("drift toward claims the experiments do not support")
    hits = 0
    for pat in DRIFT:
        for m in re.finditer(pat, body, re.I):
            hits += 1
            print(f"  >> {body[max(0, m.start() - 110):m.end() + 110]}")
    print(f"  {hits} hit(s)" if hits else "  none")

    # where the hedges sit, by section
    starts = [(m.start(), m.group(1))
              for m in re.finditer(r"\\section\*?\{([^}]*)\}", T)]
    print()
    print("hedging sentences by section")
    total = 0
    for pat in HEDGE:
        for m in re.finditer(pat, T, re.I):
            sec = "preamble"
            for pos, name in starts:
                if pos < m.start():
                    sec = name
            total += 1
            HEDGE_BY.setdefault(sec, []).append(re.sub(r"\s+", " ", T[m.start():m.end()]))
    for sec, items in sorted(HEDGE_BY.items(), key=lambda kv: -len(kv[1])):
        print(f"  {len(items):>3}  {sec}")
        if len(items) >= 5:
            print(f"        {', '.join(sorted(set(items)))}")
    print(f"\n  {total} hedging phrases in all")


HEDGE_BY: dict = {}

if __name__ == "__main__":
    main()
