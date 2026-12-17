"""Search the paper for classes of claim the data does not support.

Grepping for the exact sentence I remember writing has now failed twice: the same claim
came back reworded in the conclusion after being removed from the body. These patterns
match the claim rather than the wording, so a paraphrase is still caught. Every hit is
printed for a human to judge; this is a prompt to look, not a test that can pass.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

PAPER = (Path.home() / "Downloads" / "when_entities_align" / "final_draft.tex")

# name -> (why it is wrong, regexes that must all appear in one sentence)
CLAIMS = {
    "the surface baseline matches the probe, full stop": (
        "true on the shipped negatives only; under similarity-matched negatives the "
        "probe is ahead by +0.112 [+0.067, +0.163] in Marathi and +0.083 in English",
        [r"surface|string", r"baseline|classifier",
         r"matches the probe|comparable accuracy|about as well|as well as the probe"],
    ),
    "the intervention closes a fraction of the gap to Lat--Lat": (
        "the same vector raises Lat--Lat acceptance by +0.222 to +0.289 in all four "
        "arms, so the reference is not a ceiling and the fraction is arithmetic",
        [r"percent|\\%|fraction|closes|closure", r"gap", r"Lat--Lat|reference"],
    ),
    "the readout cannot carry the effect": (
        "under Hindi prompts the readout reaches 0.550 against the second entity's "
        "0.546, at comparable negatives",
        [r"readout|final token", r"lowers|falls|nothing|cannot|rules out"],
    ),
    "the healthy and failing conditions gain alike": (
        "Marathi is the only arm where the Lat--Lat gain exceeds the Dev--Dev gain; "
        "in the other three the Dev--Dev gain is larger",
        [r"as much again|as large as|equally|alike", r"Lat--Lat|healthy condition"],
    ),
    "the sensitivity direction has a narrow usable scale": (
        "six consecutive Marathi scales from 1.0 to 1.5 sit within 0.025 of its "
        "maximum on the finer grid",
        [r"sensitivity|jacobian|local", r"one (grid )?step|narrow|single scale|one-step"],
    ),
    "the sensitivity direction trades negatives away immediately": (
        "the coarse grid stepped over the plateau; on the finer grid six Marathi scales "
        "from 1.0 to 1.5 sit within 0.025 of the maximum, and negatives decline "
        "smoothly rather than collapsing",
        [r"sensitivity|jacobian|local", r"negatives", r"trad(e|ing) .*away|as soon as|immediately"],
    ),
    "negative-pair accuracy caps the vector's scale": (
        "the tuning grid holds negative-pair accuracy at 1.00 in all 80 cells, "
        "so the constraint never binds",
        [r"scale|magnitude|alpha", r"negative", r"constrain|cap|intact|preserv|bind"],
    ),
    "the steering vector and the constant arm are the same object": (
        "the vector is a mean activation difference; the constant arm uses the "
        "sensitivity direction",
        [r"same (object|thing)|the same direction", r"cap|constant|universal|fixed"],
    ),
    "movement on never-correct items is damage": (
        "never-correct items are same-person pairs, so positive movement is toward "
        "the gold label",
        [r"never-correct", r"disturb|damage|harm|bias"],
    ),
    "the item's own coefficient is established to be irrelevant": (
        "nine intervals spanning zero bound an advantage loosely, they do not exclude one",
        [r"amount|coefficient|scale", r"does not matter|irrelevant|no role|never beats"],
    ),
    "parameter count is ruled out": (
        "one imperfectly matched 24B pair cannot rule out scale",
        [r"parameter count|scale", r"not the explanation|rules? out|is not why"],
    ),
    "the probe shows the association is present": (
        "the surface baseline decodes as well, so this is label accessibility only",
        [r"probe", r"knowledge is (there|present)|association is (present|stored)|"
         r"knows the|has the (fact|association)"],
    ),
    "mediation is established": (
        "the coefficient arms decline to establish mediation",
        [r"mediator|mediat(es|ion)", r"establish|show|demonstrat|prove"],
    ),
}


def sentences(text: str) -> list[str]:
    body = re.sub(r"\\begin\{(table|figure)\*?\}.*?\\end\{\1\*?\}", " ", text, flags=re.S)
    body = re.sub(r"(?<!\\)%.*", " ", body)   # an escaped \% is not a comment
    body = re.sub(r"\s+", " ", body)
    return re.split(r"(?<=[.:;]) ", body)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    text = PAPER.read_text(encoding="utf-8")
    sents = sentences(text)
    total = 0
    for name, (why, patterns) in CLAIMS.items():
        hits = [s for s in sents
                if all(re.search(p, s, re.I) for p in patterns)]
        print("=" * 90)
        print(name)
        print(f"  wrong because: {why}")
        if not hits:
            print("  no sentence matches")
        for h in hits:
            total += 1
            print(f"  >> {h.strip()[:300]}")
        print()
    print(f"{total} sentence(s) to check by hand across {len(CLAIMS)} claim classes")


if __name__ == "__main__":
    main()
