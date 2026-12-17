"""Turn the global stage-name / pen-name audit sheet into a pipeline corpus plus negatives.

Input: global_devanagari_names_audit.csv (fact_id, name_a_dev, name_a_lat, name_b_dev,
name_b_lat, identification, source_url, qid). Name a is the stage or pen name, name b the
real name; both refer to the same person, so (a, b) is a SAME pair.

The paper's negatives share occupation and country with the target. This sheet has no
Wikidata occupation or country, so they are matched on the identification text instead:
nationality words (capitalised, e.g. "English", "Algerian-French") and occupation words
(e.g. "singer", "actor"; actress counts as actor). For each person the negative is the
other person with the highest score, 2 x shared nationality + shared occupation words,
with at least one shared occupation word; ties are broken with a fixed seed. Two people
are never paired if they share a stage name (two Howard Vernons, two Lauras) or a real
name, since either would make a DIFFERENT pair ambiguous.

Writes corpus_selected.csv and hard_negative_map.csv (the inputs of 00_prepare_data.py)
and negative_match_report.csv (each pair's descriptions, for review).

    python prepare_global.py "global_devanagari_names_audit.csv" --out-dir .
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

STOP = {"and", "the", "of", "who", "also", "used", "former", "a", "an", "in", "for", "with",
        "on", "at", "to", "by", "his", "her", "known", "best", "as", "from", "pseudonym",
        "century", "th", "st", "nd", "rd", "early", "late", "mid", "born", "is", "was"}
SAME_OCC = {"actress": "actor", "singersongwriter": "singer", "songwriter": "songwriter",
            "authoress": "author", "comedienne": "comedian", "poetess": "poet"}
SEED = 20260813


def parse(desc: str):
    desc = re.sub(r"\(.*?\)|\".*?\"", " ", str(desc))       # drop bracketed and quoted asides
    nat, occ = set(), set()
    for raw in re.findall(r"[A-Za-z][A-Za-z\-]*", desc):
        for part in raw.split("-"):
            if not part:
                continue
            low = part.lower()
            if low in STOP or re.fullmatch(r"\d+(st|nd|rd|th)", low):
                continue
            if part[0].isupper():
                nat.add(low)
            else:
                low = SAME_OCC.get(low, low)
                occ.add(low[:-1] if low.endswith("s") and len(low) > 4 else low)
    if "singer" in desc.lower() and "songwriter" in desc.lower():
        occ.add("singer")
    return nat, occ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sheet", type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    args = ap.parse_args()
    g = pd.read_csv(args.sheet, dtype={"fact_id": str})
    g = g.drop_duplicates("fact_id").reset_index(drop=True)
    parsed = [parse(d) for d in g.identification]
    nat = [p[0] for p in parsed]
    occ = [p[1] for p in parsed]
    a_key = g.name_a_lat.str.strip().str.lower().tolist()
    b_key = g.name_b_lat.str.strip().str.lower().tolist()
    rng = np.random.default_rng(SEED)
    n = len(g)
    neg, score, n_nat, n_occ = [], [], [], []
    for i in range(n):
        best, best_s, cands = None, -1.0, []
        for j in range(n):
            if j == i or a_key[j] == a_key[i] or b_key[j] == b_key[i]:
                continue
            o = len(occ[i] & occ[j])
            if o == 0:
                continue
            s = 2 * min(len(nat[i] & nat[j]), 1) + o
            if s > best_s:
                best_s, cands = s, [j]
            elif s == best_s:
                cands.append(j)
        if not cands:                     # no shared occupation word: same nationality only
            cands = [j for j in range(n) if j != i and a_key[j] != a_key[i]
                     and b_key[j] != b_key[i] and nat[i] & nat[j]] or \
                    [j for j in range(n) if j != i and a_key[j] != a_key[i] and b_key[j] != b_key[i]]
            best_s = 0.0
        best = cands[int(rng.integers(len(cands)))]
        neg.append(best)
        score.append(best_s)
        n_nat.append(int(bool(nat[i] & nat[best])))
        n_occ.append(len(occ[i] & occ[best]))

    src = g.source_url.fillna("")
    corpus = pd.DataFrame({
        "fact_id": g.fact_id,
        "qid": g.qid.fillna(g.fact_id),
        "name_a_dev": g.name_a_dev, "name_a_lat": g.name_a_lat,
        "name_b_dev": g.name_b_dev, "name_b_lat": g.name_b_lat,
        "dev_lang": "global",
        "relation_tier": np.where(src.str.contains("pen_names"), "pen_name", "stage_name"),
        "name_b_dev_source": "audit_sheet", "name_b_lat_source": "audit_sheet",
        "generated_lat": False,
        "identification": g.identification, "source_url": g.source_url,
    })
    negatives = pd.DataFrame({"fact_id": g.fact_id,
                              "negative_fact_id": g.fact_id.iloc[neg].values,
                              "negative_match_score": score})
    report = pd.DataFrame({
        "fact_id": g.fact_id, "name_a_lat": g.name_a_lat, "identification": g.identification,
        "negative_fact_id": g.fact_id.iloc[neg].values,
        "negative_name_b_lat": g.name_b_lat.iloc[neg].values,
        "negative_identification": g.identification.iloc[neg].values,
        "same_nationality": n_nat, "shared_occupation_words": n_occ})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    corpus.to_csv(args.out_dir / "corpus_selected.csv", index=False)
    negatives.to_csv(args.out_dir / "hard_negative_map.csv", index=False)
    report.to_csv(args.out_dir / "negative_match_report.csv", index=False)
    print(f"{n} people; negatives with the same nationality {np.mean(n_nat):.1%}, "
          f"sharing an occupation word {np.mean(np.array(n_occ) > 0):.1%}, both "
          f"{np.mean((np.array(n_nat) == 1) & (np.array(n_occ) > 0)):.1%}")


if __name__ == "__main__":
    main()
