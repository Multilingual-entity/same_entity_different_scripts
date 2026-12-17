"""Does a stronger string baseline still lose to the probe?

surface_baseline.py fits five string features. A reviewer can fairly ask whether a
better string reader would close the gap the probe opens under similarity-matched
negatives. This script fits several, all on the strings the model sees in Dev--Dev:

  five        the five features of surface_baseline.py, unchanged
  native      character n-gram overlap (2, 3), TF-IDF cosine on character 1-4 grams,
              fuzzy ratios (plain, partial, token sort, token set), Jaro-Winkler,
              normalised Levenshtein, best token alignment, first/last token agreement
  phonetic    the same measures after romanising the native script and collapsing
              sound-alike spellings (vowel length, aspiration, doubled letters, v/w,
              nasals), so names that sound alike but are written differently score alike
  all         native + phonetic + five, as a logistic model
  all_gbm     the same features, gradient-boosted trees (non-linear)

Every classifier is fitted on the train split. The strongest is chosen on validation
balanced accuracy, never on test. Then, on the held-out test pairs, with item-clustered
bootstrap intervals:

  1. each baseline's balanced accuracy and AUC
  2. recovery on the model's own Dev--Dev failures
  3. the probe (at the validation-chosen layer) minus the strongest baseline, and the
     probe's accuracy on the pairs that baseline gets wrong

    python analysis/strong_surface_baseline.py --results results --run qwen_mr --context mr
    python analysis/strong_surface_baseline.py --results results --run matched_mr --context mr
    python analysis/strong_surface_baseline.py --results results --run qwen_ml --context ml --position E2
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
from indic_transliteration import sanscript
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from unidecode import unidecode

sys.stdout.reconfigure(encoding="utf-8")
SEED, DRAWS = 20260813, 2000
SCHEMES = {"mr": sanscript.DEVANAGARI, "hi": sanscript.DEVANAGARI, "ml": sanscript.MALAYALAM}
FIVE = ["sequence_ratio", "token_jaccard", "char_jaccard", "length_gap", "same_last"]


def five(a: str, b: str) -> list[float]:
    """surface_baseline.py's features, copied so the two scripts agree exactly."""
    a, b = str(a).lower(), str(b).lower()
    ta, tb = set(a.split()), set(b.split())
    ca, cb = set(a), set(b)
    return [
        SequenceMatcher(None, a, b).ratio(),
        len(ta & tb) / max(len(ta | tb), 1),
        len(ca & cb) / max(len(ca | cb), 1),
        abs(len(a) - len(b)) / max(len(a), len(b), 1),
        1.0 if a.split()[-1:] == b.split()[-1:] else 0.0,
    ]


def romanise(text: str, lang: str) -> str:
    out = sanscript.transliterate(str(text), SCHEMES[lang], sanscript.ITRANS)
    return unidecode(out).lower()        # anything the scheme left (chillus, joiners)


def phonetic_key(roman: str) -> str:
    """Collapse spellings that sound alike, so the comparison is closer to sound."""
    s = re.sub(r"[^a-z ]", "", roman.lower())
    for old, new in (("aa", "a"), ("ii", "i"), ("ee", "i"), ("uu", "u"), ("oo", "u"),
                     ("ai", "e"), ("au", "o"), ("w", "v"), ("z", "j"), ("q", "k"),
                     ("x", "ks"), ("ph", "f"), ("sh", "s"), ("ch", "c"), ("kh", "k"),
                     ("gh", "g"), ("th", "t"), ("dh", "d"), ("bh", "b"), ("jh", "j"),
                     ("ng", "n"), ("~n", "n"), ("m ", "n "), ("y", "i")):
        s = s.replace(old, new)
    s = re.sub(r"m(?=[^aeiou ])", "n", s)             # anusvara before a consonant
    s = re.sub(r"h(?=[^aeiou ]|$)", "", s)            # aspiration and final h
    s = re.sub(r"(.)\1+", r"\1", s)                   # doubled letters
    return re.sub(r"\s+", " ", s).strip()


def grams(s: str, n: int) -> set[str]:
    s = f"#{s}#"
    return {s[i:i + n] for i in range(max(len(s) - n + 1, 1))}


def jacc(x: set, y: set) -> float:
    return len(x & y) / max(len(x | y), 1)


def string_measures(a: str, b: str) -> list[float]:
    ta, tb = a.split() or [""], b.split() or [""]
    best = np.mean([max(JaroWinkler.normalized_similarity(t, u) for u in tb) for t in ta])
    return [
        jacc(grams(a, 2), grams(b, 2)),
        jacc(grams(a, 3), grams(b, 3)),
        fuzz.ratio(a, b) / 100,
        fuzz.partial_ratio(a, b) / 100,
        fuzz.token_sort_ratio(a, b) / 100,
        fuzz.token_set_ratio(a, b) / 100,
        JaroWinkler.normalized_similarity(a, b),
        Levenshtein.normalized_similarity(a, b),
        float(best),
        1.0 if ta[0] == tb[0] else 0.0,
        1.0 if ta[-1] == tb[-1] else 0.0,
    ]


MEASURES = ["bigram_jaccard", "trigram_jaccard", "ratio", "partial_ratio", "token_sort",
            "token_set", "jaro_winkler", "levenshtein", "best_token_jw", "same_first",
            "same_last_tok"]


def pair_frame(corpus: pd.DataFrame, negatives: pd.DataFrame) -> pd.DataFrame:
    by = corpus.set_index("fact_id")
    partner = dict(zip(negatives.fact_id, negatives.negative_fact_id))
    rows = []
    for fid in corpus.fact_id:
        r = by.loc[fid]
        rows.append((fid, r.split, 1, r.name_a_dev, r.name_b_dev, r.dev_lang))
        p = partner.get(fid)
        if p in by.index:
            rows.append((fid, r.split, 0, r.name_a_dev, by.loc[p].name_b_dev, r.dev_lang))
    return pd.DataFrame(rows, columns=["fact_id", "split", "y", "a", "b", "lang"])


def add_features(d: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    d = d.copy()
    d["a_rom"] = [romanise(a, l) for a, l in zip(d.a, d.lang)]
    d["b_rom"] = [romanise(b, l) for b, l in zip(d.b, d.lang)]
    d["a_key"] = d.a_rom.map(phonetic_key)
    d["b_key"] = d.b_rom.map(phonetic_key)
    cols = {"five": FIVE, "native": [], "phonetic": []}
    d[FIVE] = [five(a, b) for a, b in zip(d.a, d.b)]
    for view, (ca, cb), group in (("nat", ("a", "b"), "native"),
                                   ("rom", ("a_rom", "b_rom"), "phonetic"),
                                   ("key", ("a_key", "b_key"), "phonetic")):
        names = [f"{view}_{m}" for m in MEASURES]
        d[names] = [string_measures(str(x), str(y)) for x, y in zip(d[ca], d[cb])]
        # TF-IDF on character 1-4 grams, vocabulary from train names only
        train = d[d.split == "train"]
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4)).fit(
            pd.concat([train[ca], train[cb]]).astype(str))
        va, vb = vec.transform(d[ca].astype(str)), vec.transform(d[cb].astype(str))
        d[f"{view}_tfidf_cos"] = np.asarray(va.multiply(vb).sum(axis=1)).ravel()
        d[f"{view}_length_gap"] = [abs(len(str(x)) - len(str(y))) / max(len(str(x)), len(str(y)), 1)
                                   for x, y in zip(d[ca], d[cb])]
        cols[group] += names + [f"{view}_tfidf_cos", f"{view}_length_gap"]
    cols["all"] = cols["five"] + cols["native"] + cols["phonetic"]
    cols["all_gbm"] = cols["all"]
    return d, cols


def fit(kind: str, x, y):
    if kind == "all_gbm":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                              max_leaf_nodes=15, random_state=SEED).fit(x, y)
    if kind == "five":       # exactly surface_baseline.py's classifier, so its numbers reproduce
        return LogisticRegression(max_iter=2000).fit(x, y)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0)).fit(x, y)


def rng_for(*key):
    digest = hashlib.sha256("|".join(map(str, key)).encode()).digest()[:8]
    return np.random.default_rng(SEED + int.from_bytes(digest, "big") % 2 ** 32)


def per_fact(frame: pd.DataFrame, col: str) -> pd.DataFrame:
    """fact_id x truth table of mean correctness, only facts with both pairs."""
    t = frame.pivot_table(index="fact_id", columns="y", values=col, aggfunc="mean")
    return t.dropna()


def bal(t: pd.DataFrame) -> float:
    return 0.5 * (t[1].mean() + t[0].mean())


def boot_diff(tp: pd.DataFrame, tb: pd.DataFrame, *key):
    ids = tp.index.intersection(tb.index)
    p, b = tp.loc[ids].to_numpy(), tb.loc[ids].to_numpy()   # columns ordered 0, 1
    rng = rng_for(*key)
    draws = []
    for _ in range(DRAWS):
        i = rng.integers(0, len(ids), len(ids))
        draws.append(p[i].mean(0).mean() - b[i].mean(0).mean())
    obs = p.mean(0).mean() - b.mean(0).mean()
    return float(obs), *map(float, np.quantile(draws, [0.025, 0.975])), len(ids)


def boot_mean(v, *key):
    v = np.asarray(v, dtype=float)
    if len(v) < 2:
        return float(v.mean()) if len(v) else float("nan"), float("nan"), float("nan")
    rng = rng_for(*key)
    draws = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(DRAWS)]
    return float(v.mean()), *map(float, np.quantile(draws, [0.025, 0.975]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--context", required=True, help="native prompt language: mr, hi or ml")
    ap.add_argument("--position", default="Q", choices=["Q", "E2", "READOUT"])
    ap.add_argument("--probe-tables", default="tables",
                    help="tables directory holding the probe predictions")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    base = args.results / args.run
    corpus = pd.read_csv(base / "data/corpus.csv")
    negatives = pd.read_csv(base / "data/hard_negative_map.csv")
    for f in (corpus, negatives):
        for col in ("fact_id", "negative_fact_id"):
            if col in f:
                f[col] = f[col].astype(str)
    d, cols = add_features(pair_frame(corpus, negatives))
    train, val, test = (d[d.split == s].copy() for s in ("train", "validation", "test"))
    print(f"{args.run}, {args.context} Dev--Dev strings: pairs train {len(train)}, "
          f"validation {len(val)}, test {len(test)}")
    print("example romanisation: " + "; ".join(
        f"{a} -> {r} -> {k}" for a, r, k in test[["a", "a_rom", "a_key"]].head(3).itertuples(index=False)))

    out_rows, models = [], {}
    print(f"\n1. baselines, fitted on train   {'val bal':>8} {'test bal':>9} {'test AUC':>9}")
    for kind in ("five", "native", "phonetic", "all", "all_gbm"):
        m = fit(kind, train[cols[kind]], train.y)
        models[kind] = m
        vb = balanced_accuracy_score(val.y, m.predict(val[cols[kind]])) if len(val) else float("nan")
        tp = m.predict(test[cols[kind]])
        tb = balanced_accuracy_score(test.y, tp)
        ta = roc_auc_score(test.y, m.predict_proba(test[cols[kind]])[:, 1])
        test[f"ok_{kind}"] = (tp == test.y).astype(int)
        print(f"   {kind:30} {vb:8.3f} {tb:9.3f} {ta:9.3f}")
        out_rows.append(dict(quantity=f"{kind} test balanced accuracy", value=tb, n=len(test)))
        out_rows.append(dict(quantity=f"{kind} test AUC", value=ta, n=len(test)))
        out_rows.append(dict(quantity=f"{kind} validation balanced accuracy", value=vb, n=len(val)))
    val_scores = {k: balanced_accuracy_score(val.y, models[k].predict(val[cols[k]]))
                  for k in models} if len(val) else {k: 0 for k in models}
    best = max(val_scores, key=val_scores.get)
    print(f"   strongest on validation: {best}")
    out_rows.append(dict(quantity="strongest baseline (validation)", value=best, n=len(val)))

    b = pd.read_csv(base / "tables/behavior.csv")
    b["fact_id"] = b.fact_id.astype(str)
    mb = b[(b.context == args.context) & (b.condition == "DEVDEV") & (b.truth == 1)]
    acc = mb.groupby("fact_id").correct.mean()
    failed = set(acc[acc <= 0.2].index)
    sub = test[(test.y == 1) & test.fact_id.isin(failed)]
    print(f"\n2. recovery on the model's own Dev--Dev failures (n={len(sub)})")
    for kind in models:
        r = float(sub[f"ok_{kind}"].mean()) if len(sub) else float("nan")
        print(f"   {kind:30} {r:.3f}")
        out_rows.append(dict(quantity=f"{kind} recovery on model failures", value=r, n=len(sub)))

    tabs = base / args.probe_tables
    summ = pd.read_csv(tabs / "relation_probe_heldout_summary.csv")
    preds = pd.read_csv(tabs / "relation_probe_heldout_predictions.csv")
    if args.position not in set(preds.position):
        e2 = tabs / "relation_probe_heldout_predictions_e2.csv"
        if not e2.exists():
            raise SystemExit(f"no {args.position} probe predictions in {tabs}")
        preds = pd.read_csv(e2)
        summ = pd.read_csv(tabs / "relation_probe_heldout_summary_e2.csv")
    preds["fact_id"] = preds.fact_id.astype(str)
    q = summ[(summ.source_context == args.context) & (summ.target_context == args.context)
             & (summ.position == args.position) & (summ.evaluation_split == "validation")]
    layer = int(q.loc[q.balanced_accuracy.idxmax(), "layer"])
    pt = preds[(preds.source_context == args.context) & (preds.target_context == args.context)
               & (preds.position == args.position) & (preds.evaluation_split == "test")
               & (preds.layer == layer)]
    probe = pt.groupby(["fact_id", "truth"]).probe_correct.mean().rename("probe").reset_index()
    merged = test.merge(probe, left_on=["fact_id", "y"], right_on=["fact_id", "truth"])
    if len(merged) < len(test):
        raise SystemExit(f"probe/surface join dropped {len(test) - len(merged)} of {len(test)} "
                         f"test pairs; the two sides use different splits")
    tprobe = per_fact(merged, "probe")
    print(f"\n3. probe at {args.position}, layer {layer} (validation), on the same "
          f"{len(tprobe)} test entities: balanced accuracy {bal(tprobe):.3f}")
    out_rows.append(dict(quantity=f"probe {args.position} L{layer} test balanced accuracy",
                         value=bal(tprobe), n=len(tprobe)))
    print(f"   {'baseline':12}{'baseline':>9}  {'probe - baseline':>28}  "
          f"{'probe where baseline wrong':>34}")
    for kind in models:
        tb = per_fact(merged, f"ok_{kind}")
        diff, lo, hi, n = boot_diff(tprobe, tb, args.run, args.context, kind, "diff")
        wrong = merged[merged[f"ok_{kind}"] == 0]
        # clustered on fact: mean probe correctness per fact among its wrong pairs
        pw = wrong.groupby("fact_id").probe.mean()
        wm, wlo, whi = boot_mean(pw, args.run, args.context, kind, "wrong")
        flag = " *" if (lo > 0 or hi < 0) else ""
        mark = " <- strongest" if kind == best else ""
        print(f"   {kind:12}{bal(tb):9.3f}  {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]{flag:2}"
              f"   {wm:.3f} [{wlo:.3f}, {whi:.3f}] n={len(wrong)} pairs{mark}")
        out_rows.append(dict(quantity=f"probe minus {kind}", value=diff, lo=lo, hi=hi, n=n))
        out_rows.append(dict(quantity=f"probe where {kind} wrong", value=wm, lo=wlo, hi=whi,
                             n=len(wrong)))

    out = args.out or base / args.probe_tables / f"strong_surface_baseline_{args.context}_{args.position}.csv"
    pd.DataFrame(out_rows).to_csv(out, index=False)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
