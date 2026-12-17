"""Do the Malayalam test people appear in the Marathi run's training split?

The Marathi correction vector, layer and scale were fitted and chosen on the Marathi run's
train and validation items. If a Malayalam test entity was a Marathi training entity, the
"frozen transfer" to Malayalam is not a test on unseen identities. Entities are matched by
Wikidata QID; distractors are checked too, since the negative pair also names a person.

    python analysis/split_overlap_check.py --mr-corpus <qwen_mr>/data/corpus.csv \
        --ml-corpus <qwen_ml>/data/corpus.csv --ml-negatives <qwen_ml>/data/hard_negative_map.csv
"""
import argparse
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--mr-corpus", required=True)
ap.add_argument("--ml-corpus", required=True)
ap.add_argument("--ml-negatives", default=None)
args = ap.parse_args()

mr = pd.read_csv(args.mr_corpus, dtype=str, encoding="utf-8-sig")
ml = pd.read_csv(args.ml_corpus, dtype=str, encoding="utf-8-sig")


def qid_col(frame):
    for c in ("qid", "QID", "wikidata_qid"):
        if c in frame.columns:
            return frame[c].str.upper().str.lstrip("Q").radd("Q")
    return frame["fact_id"].str.upper().str.lstrip("Q").radd("Q")


mr["Q"], ml["Q"] = qid_col(mr), qid_col(ml)
split_mr = dict(zip(mr.Q, mr.split))
ml["split_mr"] = ml.Q.map(split_mr)
print(f"Malayalam items {len(ml)}; found in the Marathi corpus {ml.split_mr.notna().sum()}")
print("rows: Malayalam split; columns: the same entity's split in the Marathi run")
print(pd.crosstab(ml.split, ml.split_mr.fillna("absent"), margins=True))

if args.ml_negatives:
    neg = pd.read_csv(args.ml_negatives, dtype=str, encoding="utf-8-sig")
    by_fact = dict(zip(ml.fact_id, ml.Q))
    test_ids = set(ml.loc[ml.split == "test", "fact_id"])
    used = set(test_ids) | set(neg.loc[neg.fact_id.isin(test_ids), "negative_fact_id"])
    people = {by_fact[f] for f in used if f in by_fact}
    seen = {q for q in people if split_mr.get(q) in ("train", "validation")}
    print(f"\npeople named by Malayalam test pairs (targets and distractors): {len(people)}; "
          f"of these in Marathi train or validation: {len(seen)}")
