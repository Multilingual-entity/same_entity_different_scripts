"""Threshold or discrimination? The calibration comparison for any run and prompt language.

The paper's tab:calvsprobe and tab:calibration answer this for Qwen on the Marathi corpus.
Their scripts (calibration_baseline.py, probe_versus_calibration.py) hard-code that run,
and their outputs are frozen. This script asks the same questions of any run, so the
Malayalam corpus and the other models can be put beside the Marathi result, without
touching the frozen scripts or their numbers.

For one run and one prompt language it reports, on the test split, with every parameter
chosen on validation:

  1. Prompt-level accuracy by condition, the unit of tab:behaviour.
  2. Entity-level AUROC by condition, the unit of tab:calibration, and the
     Lat--Lat minus native gap with a paired entity-clustered interval.
  3. Decision rules on the native condition at entity level (six prompt margins averaged
     per entity and truth, the unit of tab:calvsprobe):
       raw              margin > 0
       offset           one constant, chosen for balanced accuracy on validation; no floor,
                        as in tab:calvsprobe
       offset_floor     the same under a negative-pair accuracy floor (--neg-floor), as in
                        tab:calibration
       affine           logistic regression of truth on the validation margin; a strictly
                        increasing map, so its AUROC equals raw by construction and only
                        its balanced accuracy is informative
       fpr<=x           the threshold that maximises validation TPR subject to validation
                        FPR <= x, applied to test; a deployable operating point
       probe_<pos>      the Lat--Lat-trained probe from stage 03, layer chosen on
                        validation balanced accuracy, if its predictions exist
  4. Paired entity-clustered intervals on balanced-accuracy differences: offset minus
     raw, probe minus offset.
  5. Per-template calibration at prompt level. One constant per paraphrase, chosen on
     validation prompts, against one constant for all prompts. This is the only place a
     per-template rule can matter: at entity level the six prompts are averaged over all
     three paraphrases, so per-paraphrase constants add their mean to every entity and
     act as one global constant. Pooled over prompts they reorder prompts of different
     templates, so pooled AUROC can change, and that change is reported with an
     entity-clustered interval.

Reproduction check before trusting a new run: on results/qwen_mr with --context mr and
--probe-suffix _e2 this should print raw 0.525, offset 0.879 and E2 probe 0.933, the
values in tab:calvsprobe. If it does not, the difference is in this script, not the run.

    python analysis/calibration_extension.py --run-dir <results>/qwen_mr --context mr \
        --probe-suffix _e2
    python analysis/calibration_extension.py --run-dir <results>/qwen_ml --context ml
    python analysis/calibration_extension.py --run-dir <results>/gemma_ml --context ml \
        --eligibility <run root>/ml_eligibility.csv

--eligibility applies the Malayalam audit the way malayalam/analyse_ml_behaviour.py does:
SAME prompts need the entity kept, DIFFERENT prompts need the distractor kept too. It is
not needed for the clean 374-item run, which already excludes the removed items.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

SEED = 20260813
DRAWS = 2000
CONDITIONS = ["DEVDEV", "DEVLAT", "LATDEV", "LATLAT"]


# ---------------------------------------------------------------- metrics
def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney U as a probability, ties counted as half, as in margin_auc.py."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    vals = np.concatenate([pos, neg])
    ranks = pd.Series(vals).rank(method="average").to_numpy()
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def bal_acc(pred: np.ndarray, y: np.ndarray) -> float:
    return float((pred[y == 1].mean() + (1 - pred[y == 0]).mean()) / 2)


def rates(pred: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    return float(pred[y == 1].mean()), float(pred[y == 0].mean())


def best_offset(m: np.ndarray, y: np.ndarray, neg_floor: float | None = None) -> float:
    """Constant maximising balanced accuracy on (m, y); the grid of probe_versus_calibration."""
    best, best_c = -1.0, 0.0
    for c in np.linspace(-20, 20, 4001):
        p = (m + c > 0).astype(int)
        tn = float((1 - p[y == 0]).mean())
        if neg_floor is not None and tn < neg_floor:
            continue
        bal = (float(p[y == 1].mean()) + tn) / 2
        if bal > best:
            best, best_c = bal, float(c)
    return best_c


def threshold_at_fpr(m: np.ndarray, y: np.ndarray, target: float) -> float:
    """Threshold t (predict SAME when m > t) maximising TPR subject to FPR <= target."""
    neg, pos = m[y == 0], m[y == 1]
    best_t, best_tpr, best_fpr = float(np.max(m)), -1.0, 1.0
    for t in np.unique(np.concatenate([m, [np.min(m) - 1.0]])):
        fpr = float((neg > t).mean())
        if fpr > target + 1e-12:
            continue
        tpr = float((pos > t).mean())
        if tpr > best_tpr or (tpr == best_tpr and fpr < best_fpr):
            best_t, best_tpr, best_fpr = float(t), tpr, fpr
    return best_t


# ---------------------------------------------------------------- data
def load(run_dir: Path, eligibility: Path | None):
    corpus = pd.read_csv(run_dir / "data" / "corpus.csv", dtype={"fact_id": str})
    beh = pd.read_csv(run_dir / "tables" / "behavior.csv", dtype={"fact_id": str})
    split = dict(zip(corpus.fact_id, corpus.split))
    beh["split"] = beh.fact_id.map(split)
    if beh.split.isna().any():
        raise SystemExit("behavior.csv has fact_ids that corpus.csv does not")
    if eligibility is not None:
        el = pd.read_csv(eligibility, dtype={"fact_id": str})
        same_ok = set(el.loc[el.eligible_same == 1, "fact_id"])
        both_ok = set(el.loc[el.eligible_different == 1, "fact_id"])
        keep = (((beh.truth == 1) & beh.fact_id.isin(same_ok))
                | ((beh.truth == 0) & beh.fact_id.isin(both_ok)))
        print(f"eligibility: keeping {int(keep.sum())} of {len(beh)} prompts")
        beh = beh.loc[keep].copy()
    return corpus, beh


def entity_frame(beh: pd.DataFrame, ctx: str, cond: str, split: str) -> pd.DataFrame:
    """One margin per (entity, truth), entities restricted to those with both truths."""
    d = beh[(beh.context == ctx) & (beh.condition == cond) & (beh.split == split)]
    g = d.groupby(["fact_id", "truth"]).yes_minus_no_margin.mean().reset_index()
    both = g.groupby("fact_id").truth.nunique()
    g = g[g.fact_id.isin(both[both == 2].index)]
    return g.rename(columns={"yes_minus_no_margin": "margin"}).sort_values(
        ["fact_id", "truth"]).reset_index(drop=True)


def paired_boot(values_fn, ids: np.ndarray, seed: int) -> tuple[float, float]:
    """Entity-clustered percentile interval of values_fn(selected row indices)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(ids)
    idx = {u: np.flatnonzero(ids == u) for u in uniq}
    vals = []
    for _ in range(DRAWS):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        vals.append(values_fn(np.concatenate([idx[u] for u in pick])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def auc_gap(beh, ctx, native, reference, split, seed):
    """AUROC(reference) - AUROC(native) on shared entities, paired interval."""
    a = entity_frame(beh, ctx, native, split)
    b = entity_frame(beh, ctx, reference, split)
    shared = sorted(set(a.fact_id) & set(b.fact_id))
    a, b = a[a.fact_id.isin(shared)], b[b.fact_id.isin(shared)]
    pa = a[a.truth == 1].set_index("fact_id").margin.loc[shared].to_numpy()
    na = a[a.truth == 0].set_index("fact_id").margin.loc[shared].to_numpy()
    pb = b[b.truth == 1].set_index("fact_id").margin.loc[shared].to_numpy()
    nb = b[b.truth == 0].set_index("fact_id").margin.loc[shared].to_numpy()
    point = auc(pb, nb) - auc(pa, na)
    rng = np.random.default_rng(seed)
    n = len(shared)
    draws = []
    for _ in range(DRAWS):
        i = rng.integers(0, n, n)
        draws.append(auc(pb[i], nb[i]) - auc(pa[i], na[i]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi), n


# ---------------------------------------------------------------- probe
def probe_predictions(run_dir: Path, ctx: str, position: str, suffix: str,
                      test: pd.DataFrame):
    tables = run_dir / "tables"
    summ_path = tables / f"relation_probe_heldout_summary{suffix}.csv"
    pred_path = tables / f"relation_probe_heldout_predictions{suffix}.csv"
    if not (summ_path.exists() and pred_path.exists()):
        return None, None
    summ = pd.read_csv(summ_path)
    q = summ[(summ.source_context == ctx) & (summ.target_context == ctx)
             & (summ.position == position) & (summ.evaluation_split == "validation")]
    if q.empty:
        return None, None
    layer = int(q.loc[q.balanced_accuracy.idxmax(), "layer"])
    pr = pd.read_csv(pred_path, dtype={"fact_id": str})
    pr = pr[(pr.source_context == ctx) & (pr.target_context == ctx)
            & (pr.position == position) & (pr.evaluation_split == "test")
            & (pr.layer == layer)]
    pm = pr.groupby(["fact_id", "truth"]).probe_pred.mean().reset_index()
    merged = test.merge(pm, on=["fact_id", "truth"], how="left")
    if merged.probe_pred.isna().any():
        print(f"  probe at {position}: does not cover every test entity; skipped")
        return None, None
    return (merged.probe_pred.to_numpy() > 0.5).astype(int), layer


# ---------------------------------------------------------------- main
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--context", required=True)
    ap.add_argument("--native", default="DEVDEV",
                    help="DEVDEV holds the native script in every corpus, Malayalam too")
    ap.add_argument("--reference", default="LATLAT")
    ap.add_argument("--eligibility", type=Path, default=None)
    ap.add_argument("--neg-floor", type=float, default=None,
                    help="negative-pair accuracy floor for the offset_floor rule; "
                         "tab:calibration used 0.975 (Marathi) and 0.925 (Hindi)")
    ap.add_argument("--fpr-targets", type=float, nargs="+", default=[0.05, 0.10])
    ap.add_argument("--probe-positions", nargs="+", default=["E2", "Q"])
    ap.add_argument("--probe-suffix", default="",
                    help="e.g. _e2 for the Marathi run whose E2 probe is in a separate file")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    corpus, beh = load(args.run_dir, args.eligibility)
    ctx = args.context
    if ctx not in set(beh.context):
        raise SystemExit(f"context {ctx!r} not in behavior.csv; have {sorted(set(beh.context))}")
    rows = []
    label = f"{args.run_dir.name}, {ctx} prompts"
    print(f"=== {label} ===")

    # 1. prompt level, test
    print("  prompt-level accuracy, test split (tab:behaviour unit):")
    for cond in CONDITIONS:
        d = beh[(beh.context == ctx) & (beh.condition == cond) & (beh.split == "test")]
        if d.empty:
            continue
        pa = d[d.truth == 1].correct.mean()
        na = d[d.truth == 0].correct.mean()
        print(f"    {cond}: same {pa:.3f}  different {na:.3f}  (n prompts {len(d)})")
        rows.append(dict(section="prompt_accuracy", condition=cond, same=pa, different=na))

    # 2. entity-level AUROC
    print("  entity-level AUROC, test split (tab:calibration unit):")
    for cond in CONDITIONS:
        e = entity_frame(beh, ctx, cond, "test")
        if e.empty:
            continue
        a = auc(e[e.truth == 1].margin.to_numpy(), e[e.truth == 0].margin.to_numpy())
        print(f"    {cond}: {a:.3f}  ({e.fact_id.nunique()} entities)")
        rows.append(dict(section="auroc", condition=cond, value=a))
    gap, lo, hi, n = auc_gap(beh, ctx, args.native, args.reference, "test", SEED + 1)
    print(f"    {args.reference} minus {args.native}: {gap:+.3f} [{lo:+.3f}, {hi:+.3f}] "
          f"over {n} entities")
    rows.append(dict(section="auroc_gap", condition=f"{args.reference}-{args.native}",
                     value=gap, lo=lo, hi=hi, n=n))

    # 3. decision rules on the native condition
    va = entity_frame(beh, ctx, args.native, "validation")
    te = entity_frame(beh, ctx, args.native, "test")
    yv, yt = va.truth.to_numpy(int), te.truth.to_numpy(int)
    mv, mt = va.margin.to_numpy(), te.margin.to_numpy()
    ids = te.fact_id.to_numpy()
    preds, notes = {}, {}

    preds["raw"] = (mt > 0).astype(int)
    c = best_offset(mv, yv)
    preds["offset"] = (mt + c > 0).astype(int)
    notes["offset"] = f"c={c:+.2f}"
    if args.neg_floor is not None:
        cf = best_offset(mv, yv, args.neg_floor)
        preds["offset_floor"] = (mt + cf > 0).astype(int)
        notes["offset_floor"] = f"c={cf:+.2f}, floor {args.neg_floor}"

    lr = LogisticRegression().fit(mv.reshape(-1, 1), yv)
    preds["affine"] = (lr.predict_proba(mt.reshape(-1, 1))[:, 1] > 0.5).astype(int)
    notes["affine"] = "AUROC equals raw by construction"

    for target in args.fpr_targets:
        t = threshold_at_fpr(mv, yv, target)
        preds[f"fpr<={target:g}"] = (mt > t).astype(int)
        notes[f"fpr<={target:g}"] = f"threshold {t:+.2f} chosen on validation"

    for position in args.probe_positions:
        p, layer = probe_predictions(args.run_dir, ctx, position, args.probe_suffix, te)
        if p is not None:
            preds[f"probe_{position}"] = p
            notes[f"probe_{position}"] = f"layer {layer}"

    print(f"  {args.native} decision rules, entity level, test split "
          f"({len(np.unique(ids))} entities; tab:calvsprobe unit):")
    print(f"    {'rule':16}{'BA':>7}{'TPR':>7}{'FPR':>7}   note")
    for name, pred in preds.items():
        tpr, fpr = rates(pred, yt)
        ba = bal_acc(pred, yt)
        print(f"    {name:16}{ba:>7.3f}{tpr:>7.3f}{fpr:>7.3f}   {notes.get(name, '')}")
        rows.append(dict(section="rule", condition=args.native, rule=name, value=ba,
                         tpr=tpr, fpr=fpr, note=notes.get(name, "")))
    a_raw = auc(mt[yt == 1], mt[yt == 0])
    print(f"    entity AUROC of the margin: {a_raw:.3f}; every rule above except the probe "
          f"is a threshold on it, so none can change it")
    rows.append(dict(section="rule_auroc", rule="raw", value=a_raw))

    # 4. paired differences
    print("  paired differences in balanced accuracy, entity-clustered 95% intervals:")
    pairs = [("offset", "raw")]
    pairs += [(k, "offset") for k in preds if k.startswith("probe_")]
    for a_name, b_name in pairs:
        a_pred, b_pred = preds[a_name], preds[b_name]
        point = bal_acc(a_pred, yt) - bal_acc(b_pred, yt)
        lo, hi = paired_boot(lambda s: bal_acc(a_pred[s], yt[s]) - bal_acc(b_pred[s], yt[s]),
                             ids, SEED)
        verdict = "excludes 0" if lo > 0 or hi < 0 else "includes 0"
        print(f"    {a_name} minus {b_name}: {point:+.3f} [{lo:+.3f}, {hi:+.3f}]  {verdict}")
        rows.append(dict(section="ba_difference", rule=f"{a_name}-{b_name}", value=point,
                         lo=lo, hi=hi))

    # 5. per-template calibration, prompt level
    def prompts(split):
        d = beh[(beh.context == ctx) & (beh.condition == args.native) & (beh.split == split)]
        return d.reset_index(drop=True)
    pv, pt = prompts("validation"), prompts("test")
    mvp, yvp = pv.yes_minus_no_margin.to_numpy(), pv.truth.to_numpy(int)
    mtp, ytp = pt.yes_minus_no_margin.to_numpy(), pt.truth.to_numpy(int)
    c_all = best_offset(mvp, yvp)
    c_tpl = {int(p): best_offset(d.yes_minus_no_margin.to_numpy(), d.truth.to_numpy(int))
             for p, d in pv.groupby("paraphrase_id")}
    shift = pt.paraphrase_id.map(c_tpl).to_numpy()
    m_tpl = mtp + shift
    p_raw, p_all, p_tpl = (mtp > 0).astype(int), (mtp + c_all > 0).astype(int),         (m_tpl > 0).astype(int)
    print(f"  per-template calibration, prompt level, test split ({len(pt)} prompts; "
          f"constants chosen on validation prompts):")
    print(f"    {'rule':16}{'BA':>7}{'TPR':>7}{'FPR':>7}{'AUROC':>8}   note")
    for name, pred, score, note in (
            ("raw", p_raw, mtp, ""),
            ("one constant", p_all, mtp, f"c={c_all:+.2f}"),
            ("per template", p_tpl, m_tpl,
             ", ".join(f"p{k}={v:+.2f}" for k, v in sorted(c_tpl.items())))):
        tpr, fpr = rates(pred, ytp)
        a = auc(score[ytp == 1], score[ytp == 0])
        print(f"    {name:16}{bal_acc(pred, ytp):>7.3f}{tpr:>7.3f}{fpr:>7.3f}{a:>8.3f}   {note}")
        rows.append(dict(section="prompt_rule", rule=name, value=bal_acc(pred, ytp),
                         tpr=tpr, fpr=fpr, auroc=a, note=note))
    pids = pt.fact_id.to_numpy()
    point = bal_acc(p_tpl, ytp) - bal_acc(p_all, ytp)
    lo, hi = paired_boot(lambda s: bal_acc(p_tpl[s], ytp[s]) - bal_acc(p_all[s], ytp[s]),
                         pids, SEED + 5)
    print(f"    per template minus one constant, BA: {point:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    rows.append(dict(section="prompt_difference", rule="per_template-one_constant BA",
                     value=point, lo=lo, hi=hi))
    a_t, a_r = auc(m_tpl[ytp == 1], m_tpl[ytp == 0]), auc(mtp[ytp == 1], mtp[ytp == 0])
    lo, hi = paired_boot(lambda s: auc(m_tpl[s][ytp[s] == 1], m_tpl[s][ytp[s] == 0])
                         - auc(mtp[s][ytp[s] == 1], mtp[s][ytp[s] == 0]), pids, SEED + 6)
    print(f"    per template minus raw, pooled AUROC: {a_t - a_r:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    rows.append(dict(section="prompt_difference", rule="per_template-raw AUROC",
                     value=a_t - a_r, lo=lo, hi=hi))

    # A separate folder, so running the reproduction check on the frozen Marathi run adds
    # a file beside its results and never writes into tables/.
    out = args.out or (args.run_dir / "extension" /
                       f"calibration_extension_{ctx}_{args.native}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
