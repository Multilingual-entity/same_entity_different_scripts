"""Is the correct-donor advantage just spelling?

The specificity contrast (specificity_recheck.py) patches E2 of the Dev--Dev SAME prompt
with the E2 state of a Lat--Lat run, from the item itself (correct donor) or from its
hard-negative partner (wrong donor: same occupation and country, same answer). The
correct donor's E2 is the same person's Latin name, so it is also more alike in spelling
to the target's names. If the advantage were spelling, it should shrink to nothing where
the two donors are equally alike, and a wrong donor should do better the more alike it is.

Per gated item, at --layers, with every string measured after romanising the target's
native-script names and collapsing sound-alike spellings (strong_surface_baseline.py):

  sim_e1, sim_e2   similarity of each donor's E2 name to the target's E1 and E2 names
                   (character-trigram Jaccard on phonetic keys; Jaro-Winkler as a check)
  len_gap          relative length difference between the donor's E2 and the target's E2

Tests, item-clustered bootstrap:
  1. the contrast itself (reproduces specificity_recheck.py's 15-17 row)
  2. regression of (correct - wrong) on the correct-minus-wrong similarity differences;
     the intercept is the correct-donor advantage at equal similarity
  3. the contrast on items where the two donors are about equally alike (|difference in
     sim_e1| below --tol), if there are enough of them
  4. within wrong donors, and within correct donors, Spearman of the patch effect with
     similarity: does looking more alike help a donor?

    python analysis/donor_similarity_check.py --results results \
        --runs qwen_mr:mr,en:15-17 qwen_ml_either:ml,en:15-17 mistral24_either:mr,en:16-18
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import JaroWinkler
from scipy.stats import spearmanr
from unidecode import unidecode

import strong_surface_baseline as sb

sys.stdout.reconfigure(encoding="utf-8")
SEED, DRAWS = 20260813, 2000


def rng_for(*key):
    digest = hashlib.sha256("|".join(map(str, key)).encode()).digest()[:8]
    return np.random.default_rng(SEED + int.from_bytes(digest, "big") % 2 ** 32)


def tri(a: str, b: str) -> float:
    return sb.jacc(sb.grams(a, 3), sb.grams(b, 3))


def latin_key(s: str) -> str:
    return sb.phonetic_key(unidecode(str(s)).lower())


def item_frame(run_dir: Path, ctx: str, layers: list[int]) -> pd.DataFrame:
    d = pd.read_csv(run_dir / "patching/causal_patching.csv", dtype={"fact_id": str,
                                                                     "control_fact_id": str})
    d["layer"] = pd.to_numeric(d.layer_or_window, errors="coerce")
    d = d[(d.truth == 1) & (d.context == ctx) & d.layer.isin(layers)]
    c = d[(d.experiment == "single_factorial") & (d.site == "E2")
          & (d.source_condition == "LATLAT")].groupby("fact_id").delta_margin.mean()
    w = d[d.experiment == "wrong_entity_control"]
    partner = w.groupby("fact_id").control_fact_id.first()
    w = w.groupby("fact_id").delta_margin.mean()
    split = d.groupby("fact_id").split.first()
    ids = c.index.intersection(w.index)
    f = pd.DataFrame({"correct": c.loc[ids], "wrong": w.loc[ids],
                      "partner": partner.loc[ids], "split": split.loc[ids]})
    f["diff"] = f.correct - f.wrong

    corpus = pd.read_csv(run_dir / "data/corpus.csv", dtype={"fact_id": str}).set_index("fact_id")
    rows = []
    for fid, r in f.iterrows():
        t, p = corpus.loc[fid], corpus.loc[r.partner]
        e1 = sb.phonetic_key(sb.romanise(t.name_a_dev, t.dev_lang))
        e2 = sb.phonetic_key(sb.romanise(t.name_b_dev, t.dev_lang))
        out = {}
        for who, donor in (("c", latin_key(t.name_b_lat)), ("w", latin_key(p.name_b_lat))):
            out[f"sim_e1_{who}"] = tri(donor, e1)
            out[f"sim_e2_{who}"] = tri(donor, e2)
            out[f"jw_e1_{who}"] = JaroWinkler.normalized_similarity(donor, e1)
            out[f"len_{who}"] = abs(len(donor) - len(e2)) / max(len(donor), len(e2), 1)
        rows.append(out)
    f = pd.concat([f.reset_index(names="fact_id"), pd.DataFrame(rows)], axis=1)
    for m in ("sim_e1", "sim_e2", "jw_e1", "len"):
        f[f"d_{m}"] = f[f"{m}_c"] - f[f"{m}_w"]
    return f


def boot(fn, n, *key):
    rng = rng_for(*key)
    draws = [fn(rng.integers(0, n, n)) for _ in range(DRAWS)]
    return np.quantile(np.asarray(draws), [0.025, 0.975], axis=0)


def ols(y, x):
    X = np.c_[np.ones(len(y)), x]
    return np.linalg.lstsq(X, y, rcond=None)[0]


def report(f: pd.DataFrame, label: str, tol: float) -> list[dict]:
    rows, n = [], len(f)
    y = f["diff"].to_numpy()
    lo, hi = boot(lambda i: y[i].mean(), n, label, "contrast")
    print(f"  1. correct {f.correct.mean():+.2f}  wrong {f.wrong.mean():+.2f}  "
          f"diff {y.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]  n={n}")
    rows.append(dict(test="contrast", value=y.mean(), lo=lo, hi=hi, n=n))
    print(f"     similarity to target E1, correct vs wrong donor: "
          f"{f.sim_e1_c.mean():.2f} vs {f.sim_e1_w.mean():.2f}; to target E2: "
          f"{f.sim_e2_c.mean():.2f} vs {f.sim_e2_w.mean():.2f}")

    for name, cols in (("sim_e1", ["d_sim_e1"]),
                       ("sim_e1+sim_e2+len", ["d_sim_e1", "d_sim_e2", "d_len"]),
                       ("jw_e1", ["d_jw_e1"])):
        x = f[cols].to_numpy()
        b = ols(y, x)
        ci = boot(lambda i: ols(y[i], x[i]), n, label, name)
        star = "*" if ci[0][0] > 0 or ci[1][0] < 0 else ""
        slopes = ", ".join(f"{c} {b[k + 1]:+.2f} [{ci[0][k + 1]:+.2f}, {ci[1][k + 1]:+.2f}]"
                           for k, c in enumerate(cols))
        print(f"  2. diff ~ {name}: intercept {b[0]:+.2f} [{ci[0][0]:+.2f}, {ci[1][0]:+.2f}] "
              f"{star} | {slopes}")
        rows.append(dict(test=f"intercept {name}", value=b[0], lo=ci[0][0], hi=ci[1][0], n=n))
    print(f"     range of d_sim_e1: {f.d_sim_e1.min():+.2f} to {f.d_sim_e1.max():+.2f}; "
          f"items with |d_sim_e1| < {tol}: {(f.d_sim_e1.abs() < tol).sum()}")

    m = f[f.d_sim_e1.abs() < tol]
    if len(m) >= 8:
        v = m["diff"].to_numpy()
        lo, hi = boot(lambda i: v[i].mean(), len(v), label, "matched")
        print(f"  3. equally alike donors: diff {v.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] n={len(v)}")
        rows.append(dict(test="matched subset", value=v.mean(), lo=lo, hi=hi, n=len(v)))
    else:
        print(f"  3. equally alike donors: only {len(m)} items, not reported")

    for who, col in (("wrong", "wrong"), ("correct", "correct")):
        rho = spearmanr(f[col], f[f"sim_e1_{'w' if who == 'wrong' else 'c'}"]).statistic
        print(f"  4. {who} donors: Spearman(effect, similarity to E1) {rho:+.2f}")
        rows.append(dict(test=f"spearman {who}", value=rho, n=n))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="run:ctx,ctx:lo-hi")
    ap.add_argument("--tol", type=float, default=0.10)
    ap.add_argument("--splits", default="all", choices=["all", "test"])
    args = ap.parse_args()
    out = []
    for spec in args.runs:
        run, ctxs, band = spec.split(":")
        lo, hi = map(int, band.split("-"))
        for ctx in ctxs.split(","):
            f = item_frame(args.results / run, ctx, list(range(lo, hi + 1)))
            if args.splits == "test":
                f = f[f.split == "test"].reset_index(drop=True)
            label = f"{run} {ctx} layers {lo}-{hi} ({args.splits} items)"
            print(f"\n===== {label} =====")
            for r in report(f, label, args.tol):
                out.append(dict(run=run, context=ctx, layers=band, splits=args.splits, **r))
    path = args.results / f"donor_similarity_check_{args.splits}.csv"
    pd.DataFrame(out).to_csv(path, index=False)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
