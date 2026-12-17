"""Split the script-dependent part of the answer margin into bias and evidence, by component.

Reads what pipeline/16_logit_attribution.py wrote and asks, for each attention and MLP
block, how its contribution to the yes-minus-no margin differs between the native-script
condition (Dev--Dev, or Mlym--Mlym) and Lat--Lat.

Entity first. An entity's six prompts per truth value (three paraphrases, two answer
keys) are averaged before anything else, the unit tab:calvsprobe and tab:calibration use.
Then, for entity e and component c in one condition,

    bias_c     = (pos_e,c + neg_e,c) / 2      the push shared by SAME and DIFFERENT pairs
    evidence_c =  pos_e,c - neg_e,c           how much more it pushes SAME pairs to SAME

averaged over entities. A constant offset changes only the first. The script shift of a
component is native minus Lat--Lat for each quantity, so a negative bias shift means the
component pushes the native-script condition towards DIFFERENT for every pair alike, and
a negative evidence shift means it separates the two pair types less well there. Both
shifts sum exactly over components to the shift of the whole margin.

Selection and confirmation are kept apart. Components are ranked on --select-split
(train by default) and the same ranked list is scored on --report-split (test by
default), so "the top five components carry 70 percent of the bias shift" is a held-out
statement rather than a description of the split that chose them.

Intervals resample entities with replacement, 2,000 draws, paired across the two
conditions because the same entities appear in both.

    python analysis/logit_attribution_summary.py --run-dir <results>/qwen_mr --context mr
    python analysis/logit_attribution_summary.py --run-dir <results>/qwen_ml --context ml

Writes <run-dir>/attribution/summary_<context>_<native>.csv (one row per component) and
a by-layer table beside it, and prints the concentration of each shift.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20260813
DRAWS = 2000


def load(run_dir: Path):
    adir = run_dir / "attribution"
    names = json.loads((adir / "components.json").read_text(encoding="utf-8"))["components"]
    contrib = np.load(adir / "contributions.npy", mmap_mode="r")
    meta = pd.read_csv(adir / "contributions_meta.csv", dtype={"fact_id": str})
    if len(meta) != contrib.shape[0]:
        raise SystemExit(f"meta has {len(meta)} rows, contributions {contrib.shape[0]}; "
                         f"stage 16 did not finish")
    return names, np.asarray(contrib, dtype=np.float32), meta


def entity_arrays(contrib, meta, context, condition, split):
    """pos, neg: [n_entities, n_components] entity means, on entities with both truths."""
    mask = ((meta.context == context) & (meta.condition == condition)
            & (meta.split == split)).to_numpy()
    if not mask.any():
        raise SystemExit(f"no rows for context={context} condition={condition} "
                         f"split={split}")
    sub = meta.loc[mask, ["fact_id", "truth"]].reset_index(drop=True)
    values = pd.DataFrame(contrib[mask])
    values["fact_id"], values["truth"] = sub.fact_id.values, sub.truth.values
    means = values.groupby(["fact_id", "truth"]).mean()
    pos = means.xs(1, level="truth")
    neg = means.xs(0, level="truth")
    shared = pos.index.intersection(neg.index)
    return shared, pos.loc[shared].to_numpy(), neg.loc[shared].to_numpy()


def shifts(contrib, meta, context, native, reference, split):
    """Per-entity bias and evidence shift arrays, native minus reference."""
    ids_n, pn, nn = entity_arrays(contrib, meta, context, native, split)
    ids_r, pr, nr = entity_arrays(contrib, meta, context, reference, split)
    shared = ids_n.intersection(ids_r)
    sel_n = ids_n.get_indexer(shared)
    sel_r = ids_r.get_indexer(shared)
    bias = (pn[sel_n] + nn[sel_n]) / 2 - (pr[sel_r] + nr[sel_r]) / 2
    evidence = (pn[sel_n] - nn[sel_n]) - (pr[sel_r] - nr[sel_r])
    level = {
        "bias_native": ((pn[sel_n] + nn[sel_n]) / 2).mean(0),
        "bias_reference": ((pr[sel_r] + nr[sel_r]) / 2).mean(0),
        "evidence_native": (pn[sel_n] - nn[sel_n]).mean(0),
        "evidence_reference": (pr[sel_r] - nr[sel_r]).mean(0),
    }
    return list(shared), bias, evidence, level


def bootstrap_ci(per_entity: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """2.5 and 97.5 percentiles of the entity-resampled mean, per column."""
    rng = np.random.default_rng(seed)
    n = per_entity.shape[0]
    draws = np.empty((DRAWS, per_entity.shape[1]), dtype=np.float64)
    for lo in range(0, DRAWS, 200):
        idx = rng.integers(0, n, size=(min(200, DRAWS - lo), n))
        draws[lo: lo + len(idx)] = per_entity[idx].mean(axis=1)
    return np.percentile(draws, 2.5, axis=0), np.percentile(draws, 97.5, axis=0)


def concentration(values: np.ndarray, order: np.ndarray, total: float) -> dict:
    """Share of the total shift carried by the top-k components of a fixed ranking."""
    out = {}
    if total == 0:
        return out
    running = np.cumsum(values[order])
    for k in (1, 3, 5, 10, 20):
        if k <= len(order):
            out[f"top{k}"] = float(running[k - 1] / total)
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--context", required=True, help="prompt language, e.g. mr, hi, ml, en")
    ap.add_argument("--native", default="DEVDEV",
                    help="the failing condition; DEVDEV holds the native script for every "
                         "corpus, Malayalam included")
    ap.add_argument("--reference", default="LATLAT")
    ap.add_argument("--select-split", default="train")
    ap.add_argument("--report-split", default="test")
    args = ap.parse_args()

    names, contrib, meta = load(args.run_dir)
    names = np.array(names)
    results = {}
    for role, split in (("select", args.select_split), ("report", args.report_split)):
        ids, bias, evidence, level = shifts(contrib, meta, args.context, args.native,
                                            args.reference, split)
        lo_b, hi_b = bootstrap_ci(bias, SEED + 1)
        lo_e, hi_e = bootstrap_ci(evidence, SEED + 2)
        total_b = bias.sum(axis=1)
        total_e = evidence.sum(axis=1)
        tb_lo, tb_hi = bootstrap_ci(total_b[:, None], SEED + 3)
        te_lo, te_hi = bootstrap_ci(total_e[:, None], SEED + 4)
        results[role] = dict(split=split, n=len(ids), bias=bias.mean(0), evidence=evidence.mean(0),
                             lo_b=lo_b, hi_b=hi_b, lo_e=lo_e, hi_e=hi_e, level=level,
                             total_b=(total_b.mean(), tb_lo[0], tb_hi[0]),
                             total_e=(total_e.mean(), te_lo[0], te_hi[0]))

    sel, rep = results["select"], results["report"]
    # Rank on the selection split by the size of the bias shift, in the direction of the
    # total, so the list names components that move the margin the way the gap goes.
    direction = np.sign(sel["total_b"][0]) or 1.0
    order = np.argsort(-(direction * sel["bias"]))

    rows = []
    for rank, c in enumerate(order, start=1):
        row = {"rank_on_select": rank, "component": names[c]}
        for role in ("select", "report"):
            r = results[role]
            row.update({
                f"{role}_bias_shift": r["bias"][c],
                f"{role}_bias_lo": r["lo_b"][c], f"{role}_bias_hi": r["hi_b"][c],
                f"{role}_evidence_shift": r["evidence"][c],
                f"{role}_evidence_lo": r["lo_e"][c], f"{role}_evidence_hi": r["hi_e"][c],
                f"{role}_bias_native": r["level"]["bias_native"][c],
                f"{role}_bias_reference": r["level"]["bias_reference"][c],
                f"{role}_evidence_native": r["level"]["evidence_native"][c],
                f"{role}_evidence_reference": r["level"]["evidence_reference"][c],
            })
        rows.append(row)
    table = pd.DataFrame(rows)
    out = args.run_dir / "attribution" / f"summary_{args.context}_{args.native}.csv"
    table.to_csv(out, index=False)

    # by layer: attention plus MLP of the same block
    layer_of = np.array([-1 if n == "embed" else int(n.split("_")[1]) for n in names])
    by_layer = []
    for layer in sorted(set(layer_of)):
        cols = layer_of == layer
        by_layer.append({"layer": "embed" if layer < 0 else layer,
                         **{f"{role}_bias_shift": results[role]["bias"][cols].sum()
                            for role in results},
                         **{f"{role}_evidence_shift": results[role]["evidence"][cols].sum()
                            for role in results}})
    pd.DataFrame(by_layer).to_csv(out.with_name(out.stem + "_by_layer.csv"), index=False)

    print(f"=== {args.run_dir.name}, {args.context} prompts, {args.native} minus "
          f"{args.reference} ===")
    for role in ("select", "report"):
        r = results[role]
        b, e = r["total_b"], r["total_e"]
        print(f"  {role} split ({r['split']}, {r['n']} entities): whole-margin bias shift "
              f"{b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}], evidence shift "
              f"{e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}]")
    share_sel = concentration(sel["bias"], order, sel["total_b"][0])
    share_rep = concentration(rep["bias"], order, rep["total_b"][0])
    print("  share of the bias shift carried by the top-k components ranked on "
          f"{sel['split']}:")
    for k in share_sel:
        print(f"    {k:>6}: {sel['split']} {share_sel[k]:.2f}   "
              f"{rep['split']} {share_rep.get(k, float('nan')):.2f}")
    print("  top ten on the selection split, with the held-out values:")
    print(table.head(10)[["component", "select_bias_shift", "report_bias_shift",
                          "report_bias_lo", "report_bias_hi", "report_evidence_shift"]]
          .to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
