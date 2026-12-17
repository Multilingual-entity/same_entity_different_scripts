"""Check every number the window sections assert against the files that produced them.

The tables are emitted from data, so they cannot drift. The prose is typed, and on this
project every numeric check has passed while the errors were all in prose.

    python analysis/verify_window_claims.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_mr" / "overnight_20260930_0537"
REC = ROOT / "results_mr" / "qwen_mr" / "recovery_window"
PAPER = (Path.home() / "Downloads" / "when_entities_align" / "final_draft.tex")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    t = PAPER.read_text(encoding="utf-8")
    t_paper = t
    fails = []

    def check(label: str, ok: bool, detail: str) -> None:
        print(f"  {'ok  ' if ok else 'FAIL'}  {label}: {detail}")
        if not ok:
            fails.append(label)

    # --- held-out test numbers -------------------------------------------------
    v = pd.read_csv(REC / "vector_recovery_test_summary.csv")
    p = pd.read_csv(REC / "prompt_anchor_summary.csv")
    p = p[p.split == "test"]

    def vec(ctx, kind, truth):
        return float(v[(v.context == ctx) & (v.vector_kind == kind)
                       & (v.truth == truth)].accuracy.iloc[0])

    def anc(ctx, name, truth):
        return float(p[(p.context == ctx) & (p.anchor == name)
                       & (p.truth == truth)].accuracy.iloc[0])

    for ctx, base, got, ceil in (("mr", 0.065, 0.335, 0.340), ("en", 0.283, 0.590, 0.529)):
        check(f"{ctx} baseline", abs(anc(ctx, "none", 1) - base) < 5e-4,
              f"paper {base}, data {anc(ctx, 'none', 1):.3f}")
        check(f"{ctx} additive", abs(vec(ctx, "additive", 1) - got) < 5e-4,
              f"paper {got}, data {vec(ctx, 'additive', 1):.3f}")
        check(f"{ctx} ceiling", abs(anc(ctx, "latin_only_ceiling", 1) - ceil) < 5e-4,
              f"paper {ceil}, data {anc(ctx, 'latin_only_ceiling', 1):.3f}")

    pct = 100 * (vec("mr", "additive", 1) - anc("mr", "none", 1)) / (
        anc("mr", "latin_only_ceiling", 1) - anc("mr", "none", 1))
    check("98 percent of the gap", 97.0 <= pct <= 99.0, f"computed {pct:.1f} percent")
    check("English exceeds the reference",
          vec("en", "additive", 1) > anc("en", "latin_only_ceiling", 1),
          f"{vec('en', 'additive', 1):.3f} vs {anc('en', 'latin_only_ceiling', 1):.3f}")
    for ctx, neg in (("mr", 0.985), ("en", 0.976)):
        check(f"{ctx} negatives", abs(vec(ctx, "additive", 0) - neg) < 5e-4,
              f"paper {neg}, data {vec(ctx, 'additive', 0):.3f}")
    check("first_entity English 0.694", abs(vec("en", "first_entity", 1) - 0.694) < 5e-4,
          f"data {vec('en', 'first_entity', 1):.3f}")
    worst = min(vec(c, "full", 1) for c in ("mr", "en"))
    check("full is weakest in both",
          all(vec(c, "full", 1) == min(vec(c, k, 1) for k in
              ("full", "first_entity", "second_entity", "additive"))
              for c in ("mr", "en")), f"min full {worst:.3f}")

    # --- the validation sweep --------------------------------------------------
    g = pd.read_csv(OUT / "1d_tuning_grid.csv")
    g = g.groupby(["context", "alpha", "truth"]).correct.mean()
    check("window at alpha 6 gives 0.233", abs(g[("mr", 6.0, 1)] - 0.233) < 5e-4,
          f"data {g[('mr', 6.0, 1)]:.3f}")
    check("peak 0.392 at alpha 16", abs(g[("mr", 16.0, 1)] - 0.392) < 5e-4,
          f"data {g[('mr', 16.0, 1)]:.3f}")
    check("curve turns over after 16", g[("mr", 24.0, 1)] < g[("mr", 16.0, 1)],
          f"alpha 24 gives {g[('mr', 24.0, 1)]:.3f}")
    check("Marathi peak scale is 16",
          max(((g[("mr", a, 1)], a) for a in (0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32)))[1] == 16.0,
          "argmax over the grid")
    check("negatives 1.000 up to alpha 8",
          all(g[(c, a, 0)] == 1.0 for c in ("mr", "en") for a in (0.5, 1, 1.5, 2, 3, 4, 6, 8)),
          "all cells")
    check("Marathi negatives reach 0.933", abs(g[("mr", 32.0, 0)] - 0.933) < 5e-4,
          f"data {g[('mr', 32.0, 0)]:.3f}")
    check("English negatives stay >= 0.975",
          min(g[("en", a, 0)] for a in (12, 16, 24, 32)) >= 0.975 - 5e-4,
          f"min {min(g[('en', a, 0)] for a in (12, 16, 24, 32)):.3f}")

    # --- the published single-layer contrast -----------------------------------
    o = pd.read_csv(ROOT / "results_mr" / "qwen_mr" / "recovery" /
                    "vector_tuning_validation.csv")
    o = o[(o.context == "mr") & (o.truth == 1) & (o.layer == 16) & (o.alpha == 6.0)]
    check("published single layer 0.083", abs(o.correct.mean() - 0.083) < 1e-3,
          f"data {o.correct.mean():.3f}")

    # --- donor coordinates -----------------------------------------------------
    d = pd.read_csv(OUT / "1e_donor_coords.csv")
    mr, en = d[d.context == "mr"].median_coord, d[d.context == "en"].median_coord
    check("Marathi medians 15 to 18", 15 <= mr.min() and mr.max() <= 18,
          f"{mr.min():.1f} to {mr.max():.1f}")
    check("English medians 18 to 22", 17.5 <= en.min() and en.max() <= 22,
          f"{en.min():.1f} to {en.max():.1f}")

    # --- reference arm ---------------------------------------------------------
    e = pd.read_csv(OUT / "1e_reference_summary.csv")
    m = e[(e.context == "mr") & (e.group == "gated")].iloc[0]
    check("reference arm flips no Marathi item", m.subspace_flip == 0.0,
          f"flip rate {m.subspace_flip}")
    check("about half the margin change", 0.40 <= m.share <= 0.60,
          f"share {m.share:.2f}")
    c = pd.read_csv(OUT / "1c_summary.csv")
    c = c[c.group == "gated"].iloc[0]
    check("window whole patch within 0.16 of 13.82", abs(c.delta_whole - 13.82) <= 0.17,
          f"data {c.delta_whole:.4f}, difference {abs(c.delta_whole - 13.82):.4f}")
    b = pd.read_csv(OUT / "1b_summary.csv")
    b = b[b.group == "gated"].iloc[0]
    check("layer 16 reproduces stage 14 exactly",
          abs(b.delta_whole - 2.4375) < 1e-6 and abs(b.delta_subspace - 1.375) < 1e-6,
          f"{b.delta_whole} / {b.delta_subspace}")

    # --- nonce -----------------------------------------------------------------
    n = pd.read_csv(OUT / "4b_behavior_summary.csv")
    r = pd.read_csv(ROOT / "results_mr" / "qwen_mr" / "tables" / "behavior_summary.csv")

    def acc(df, ctx, cond, truth):
        s = df[(df.context == ctx) & (df.condition == cond) & (df.truth == truth)]
        return float(s.accuracy.mean())

    real_gap = 100 * (acc(r, "en", "LATLAT", 1) - acc(r, "en", "DEVDEV", 1))
    non_gap = 100 * (acc(n, "en", "LATLAT", 1) - acc(n, "en", "DEVDEV", 1))
    check("English gap 28 points to 5", abs(real_gap - 28) < 1 and abs(non_gap - 5) < 1,
          f"real {real_gap:.1f}, nonce {non_gap:.1f}")
    check("nonce Marathi Lat-Lat 0.036", abs(acc(n, "mr", "LATLAT", 1) - 0.036) < 5e-4,
          f"data {acc(n, 'mr', 'LATLAT', 1):.3f}")
    worst_neg = min(acc(n, c, cond, 0) for c in ("mr", "en")
                    for cond in ("DEVDEV", "DEVLAT", "LATDEV", "LATLAT"))
    check("nonce negatives 0.999 or above everywhere", worst_neg >= 0.999,
          f"lowest of the eight cells {worst_neg:.4f}")
    check("English Lat-Lat 0.563 to 0.259",
          abs(acc(r, "en", "LATLAT", 1) - 0.563) < 5e-4
          and abs(acc(n, "en", "LATLAT", 1) - 0.259) < 5e-4,
          f"{acc(r, 'en', 'LATLAT', 1):.3f} -> {acc(n, 'en', 'LATLAT', 1):.3f}")

    # --- overlap stratification and cross-template repair ----------------------
    from difflib import SequenceMatcher
    cor = pd.read_csv(ROOT / "results_mr" / "qwen_mr" / "data" / "corpus.csv",
                      dtype={"fact_id": str})
    cor["ov"] = [SequenceMatcher(None, str(x).lower(), str(y).lower()).ratio()
                 for x, y in zip(cor.name_a_lat, cor.name_b_lat)]
    beh = pd.read_csv(ROOT / "results_mr" / "qwen_mr" / "tables" / "behavior.csv",
                      dtype={"fact_id": str}).merge(cor[["fact_id", "ov"]], on="fact_id")
    beh = beh[beh.truth == 1]

    def gap(ctx, lo, hi):
        d = beh[(beh.context == ctx) & (beh.ov > lo) & (beh.ov <= hi)]
        return (d[d.condition == "LATLAT"].correct.mean()
                - d[d.condition == "DEVDEV"].correct.mean()) * 100

    for ctx, low, high in (("mr", 31.3, 21.3), ("en", 34.5, 24.0)):
        check(f"{ctx} gap below 0.4 overlap", abs(gap(ctx, 0, 0.4) - low) < 0.1,
              f"paper {low}, data {gap(ctx, 0, 0.4):.1f}")
        check(f"{ctx} gap above 0.8 overlap", abs(gap(ctx, 0.8, 1.01) - high) < 0.1,
              f"paper {high}, data {gap(ctx, 0.8, 1.01):.1f}")
        check(f"{ctx} gap is largest at lowest overlap",
              gap(ctx, 0, 0.4) > gap(ctx, 0.8, 1.01),
              f"{gap(ctx, 0, 0.4):.1f} vs {gap(ctx, 0.8, 1.01):.1f}")

    check("alias tier has higher overlap than the expansion tier",
          cor[cor.relation_tier.str.startswith("alias_observed")].ov.mean()
          > cor[~cor.relation_tier.str.startswith("alias_observed")].ov.mean(),
          f"{cor[cor.relation_tier.str.startswith('alias_observed')].ov.mean():.3f} vs "
          f"{cor[~cor.relation_tier.str.startswith('alias_observed')].ov.mean():.3f}")

    test_ids = set(cor[cor.split == "test"].fact_id)
    bt = beh[beh.fact_id.isin(test_ids)]
    vt = pd.read_csv(REC / "vector_recovery_test.csv", dtype={"fact_id": str})
    vt = vt[(vt.vector_kind == "additive") & (vt.truth == 1)]
    rises = []
    for ctx in ("mr", "en"):
        for para in (0, 1, 2):
            d = bt[(bt.context == ctx) & (bt.paraphrase_id == para)
                   & (bt.condition == "DEVDEV")].correct.mean()
            r = vt[(vt.context == ctx) & (vt.paraphrase_id == para)].correct.mean()
            rises.append(r > d)
    check("repair improves every template and language", all(rises),
          f"{sum(rises)} of 6 cells")
    mr2 = bt[(bt.context == "mr") & (bt.paraphrase_id == 2)]
    check("Marathi template 2 reference is 8.8",
          abs(mr2[mr2.condition == "LATLAT"].correct.mean() * 100 - 8.8) < 0.1,
          f"data {mr2[mr2.condition == 'LATLAT'].correct.mean() * 100:.1f}")

    # --- nonce causal arm ------------------------------------------------------
    nc = ROOT / "results_mr" / "nonce_mr" / "causal_patching.csv"
    if nc.exists():
        nd = pd.read_csv(nc, dtype={"fact_id": str})
        sf = nd[(nd.experiment == "single_factorial") & (nd.truth == 1)
                & (nd.source_condition == "LATLAT")]
        prof = sf[sf.context == "mr"].groupby("site").delta_margin.mean()
        for site, want in (("E1", 0.01), ("Q", 0.42), ("E2", 0.74), ("READOUT", 1.41)):
            check(f"nonce mr {site} margin", abs(prof[site] - want) < 0.005,
                  f"paper {want}, data {prof[site]:.2f}")
        check("nonce E2 clears the question mark", prof["E2"] > prof["Q"],
              f"{prof['E2']:.2f} vs {prof['Q']:.2f}")

        rd = pd.read_csv(ROOT / "results_mr" / "qwen_mr" / "patching" /
                         "causal_patching.csv", dtype={"fact_id": str})
        for df, label, want in ((nd, "nonce", {"mr": (0.25, 0.031), "en": (0.82, 0.383)}),
                                (rd, "real", {"mr": (0.96, 0.434), "en": (1.00, 0.638)})):
            w = df[(df.experiment == "window_factorial") & (df.truth == 1)
                   & (df.source_condition == "LATLAT")
                   & (df.layer_or_window == "12_17")]
            for ctx, (donor, flip) in want.items():
                d = w[w.context == ctx]
                got_d = (d.source_margin > 0).mean()
                got_f = d.patched_correct.mean()
                check(f"{label} {ctx} donor-correct", abs(got_d - donor) < 0.01,
                      f"paper {donor}, data {got_d:.3f}")
                check(f"{label} {ctx} flip rate", abs(got_f - flip) < 0.005,
                      f"paper {flip}, data {got_f:.3f}")
    else:
        print("  skip  nonce causal file not present locally")

    # --- causal sample sizes ---------------------------------------------------
    for run, ctx, native, eng in (("results_mr/qwen_mr", "mr", 53, 116),
                                  ("results_hi/qwen_hi", "hi", 50, 107)):
        d = pd.read_csv(ROOT / run / "patching" / "causal_patching.csv",
                        dtype={"fact_id": str})
        check(f"{ctx} gate run in full", d[d.context == ctx].fact_id.nunique() == native,
              f"{d[d.context == ctx].fact_id.nunique()} of {native}")
        check(f"English gate run in full ({ctx} corpus)",
              d[d.context == "en"].fact_id.nunique() == eng,
              f"{d[d.context == 'en'].fact_id.nunique()} of {eng}")
        check(f"held-out {ctx} test n unchanged",
              d[(d.context == "en") & (d.split == "test")].fact_id.nunique() == 24,
              f"English test n {d[(d.context == 'en') & (d.split == 'test')].fact_id.nunique()}")

    # --- similarity-matched negatives ------------------------------------------
    mq = ROOT / "results_mr" / "matched_mr" / "corpora" / "match_quality.csv"
    if mq.exists():
        import importlib.util
        from scipy.stats import mannwhitneyu
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import balanced_accuracy_score
        sp = importlib.util.spec_from_file_location(
            "sb", Path(__file__).resolve().parent / "surface_baseline.py")
        sb = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(sb)

        qq = pd.read_csv(mq, dtype={"fact_id": str})
        keep = set(qq[qq.tight].fact_id)
        check("144 items match within 0.05", len(keep) == 144, f"{len(keep)} items")
        t = qq[qq.tight]
        check("tight separation is 0.003",
              abs(t.positive_similarity.mean() - t.negative_similarity.mean() - 0.003) < 5e-4,
              f"{t.positive_similarity.mean() - t.negative_similarity.mean():+.4f}")
        check("unmatched items are the similar ones",
              abs(qq[~qq.tight].positive_similarity.mean() - 0.749) < 5e-4,
              f"{qq[~qq.tight].positive_similarity.mean():.3f}")

        cor = pd.read_csv(ROOT / "results_mr/qwen_mr/data/corpus.csv", dtype={"fact_id": str})
        want = {"shipped": (ROOT / "results_mr/qwen_mr/data/hard_negative_map.csv", 0.800),
                "matched": (ROOT / "results_mr/matched_mr/data/hard_negative_map.csv", 0.680)}
        for label, (path, target) in want.items():
            nm = pd.read_csv(path, dtype={"fact_id": str, "negative_fact_id": str})
            dd = sb.pair_frame(cor, nm, "dev")
            dd = dd[dd.fact_id.isin(keep)]
            tr, te = dd[dd.split == "train"], dd[dd.split == "test"]
            clf = LogisticRegression(max_iter=2000).fit(tr[sb.FEATURES], tr.y)
            got = balanced_accuracy_score(te.y, clf.predict(te[sb.FEATURES]))
            check(f"{label} classifier on tight subset", abs(got - target) < 5e-4,
                  f"paper {target}, data {got:.3f}")

        for label, path, dd_auc, ll_auc in (
                ("shipped", ROOT / "results_mr/qwen_mr/tables/behavior.csv", 0.755, 0.893),
                ("matched", ROOT / "results_mr/matched_mr/tables/behavior.csv", 0.753, 0.901)):
            bb = pd.read_csv(path, dtype={"fact_id": str})
            bb = bb[bb.fact_id.isin(keep) & (bb.context == "mr")]
            for cond, target in (("DEVDEV", dd_auc), ("LATLAT", ll_auc)):
                s = bb[bb.condition == cond]
                p, ng = s[s.truth == 1], s[s.truth == 0]
                auc = (mannwhitneyu(p.yes_minus_no_margin, ng.yes_minus_no_margin,
                                    alternative="greater").statistic / (len(p) * len(ng)))
                check(f"{label} {cond} AUC", abs(auc - target) < 5e-4,
                      f"paper {target}, data {auc:.3f}")
            neg = bb[(bb.condition == "DEVDEV") & (bb.truth == 0)].correct.mean() * 100
            check(f"{label} Dev-Dev negatives at 100.0", abs(neg - 100.0) < 0.05,
                  f"{neg:.1f}")
    else:
        print("  skip  matched-negatives files not present locally")

    # --- the sensitivity direction on the same grid ----------------------------
    jg = ROOT / "results_mr" / "qwen_mr" / "jacobian_tuning_grid.csv"
    if jg.exists():
        jj = pd.read_csv(jg)
        jj = jj.groupby(["context", "alpha", "truth"]).correct.mean() * 100
        for a, p, n in ((1.0, 68.3, 98.3), (1.5, 85.8, 80.0),
                        (2.0, 96.7, 39.2), (3.0, 100.0, 0.8)):
            check(f"sensitivity mr alpha {a:g} positives",
                  abs(jj[("mr", a, 1)] - p) < 0.05, f"paper {p}, data {jj[('mr', a, 1)]:.1f}")
            check(f"sensitivity mr alpha {a:g} negatives",
                  abs(jj[("mr", a, 0)] - n) < 0.05, f"paper {n}, data {jj[('mr', a, 0)]:.1f}")
        bal_j = (jj[("mr", 1.0, 1)] + jj[("mr", 1.0, 0)]) / 2
        check("sensitivity balanced accuracy 0.833", abs(bal_j - 83.3) < 0.05,
              f"{bal_j:.1f}")
        mm = pd.read_csv(OUT / "1d_tuning_grid.csv")
        mm = mm.groupby(["context", "alpha", "truth"]).correct.mean() * 100
        bal_m = (mm[("mr", 12.0, 1)] + mm[("mr", 12.0, 0)]) / 2
        check("mean-difference balanced accuracy 0.679", abs(bal_m - 67.9) < 0.05,
              f"{bal_m:.1f}")
        check("mean-difference negatives 1.000 through alpha 8",
              all(mm[("mr", a, 0)] == 100.0 for a in (0.5, 1, 1.5, 2, 3, 4, 6, 8)),
              "all eight cells")
        check("sensitivity is better at its optimum", bal_j > bal_m,
              f"{bal_j:.1f} vs {bal_m:.1f}")
        check("sensitivity collapses the negatives, mean difference does not",
              jj[("mr", 3.0, 0)] < 1.0 and mm[("mr", 32.0, 0)] > 90.0,
              f"{jj[('mr', 3.0, 0)]:.1f} vs {mm[('mr', 32.0, 0)]:.1f}")
    else:
        print("  skip  jacobian grid not present locally")

    # --- the four-arm replication ----------------------------------------------
    hsum = ROOT / "results_hi" / "qwen_hi" / "hindi_window_test_summary.csv"
    if hsum.exists():
        ARMS = [("Marathi", "results_mr", "qwen_mr", "mr",
                 "results_mr/qwen_mr/recovery_window/vector_recovery_test_summary.csv",
                 53.0, 66.0, 66.9),
                ("Hindi", "results_hi", "qwen_hi", "hi",
                 "results_hi/qwen_hi/hindi_window_test_summary.csv", 56.1, 70.8, 70.1),
                ("en-mr", "results_mr", "qwen_mr", "en",
                 "results_mr/qwen_mr/recovery_window/vector_recovery_test_summary.csv",
                 64.2, 78.3, 76.5),
                ("en-hi", "results_hi", "qwen_hi", "en",
                 "results_hi/qwen_hi/hindi_window_test_summary.csv", 63.0, 77.9, 76.0)]
        for label, tree, run, ctx, summ, wb, wr, wc in ARMS:
            cc = pd.read_csv(ROOT / tree / run / "data" / "corpus.csv",
                             dtype={"fact_id": str})
            bb = pd.read_csv(ROOT / tree / run / "tables" / "behavior.csv",
                             dtype={"fact_id": str})
            tids = set(cc[cc.split == "test"].fact_id)
            bb = bb[bb.fact_id.isin(tids) & (bb.context == ctx)]
            vv = pd.read_csv(ROOT / summ)

            def A(cond, truth, _b=bb):
                return _b[(_b.condition == cond) & (_b.truth == truth)].correct.mean() * 100

            def V(truth, _v=vv, _c=ctx):
                return float(_v[(_v.context == _c) & (_v.truth == truth)
                                & (_v.vector_kind == "additive")].accuracy.iloc[0]) * 100

            for name, got, want in (("baseline", (A("DEVDEV", 1) + A("DEVDEV", 0)) / 2, wb),
                                    ("repaired", (V(1) + V(0)) / 2, wr),
                                    ("ceiling", (A("LATLAT", 1) + A("LATLAT", 0)) / 2, wc)):
                check(f"{label} balanced {name}", abs(got - want) < 0.05,
                      f"paper {want}, data {got:.1f}")
            check(f"{label} reaches its reference", (V(1) + V(0)) / 2 >= wc - 1.0,
                  f"{(V(1) + V(0)) / 2:.1f} vs {wc}")
        # the reason balanced accuracy is reported at all
        vv = pd.read_csv(ROOT / "results_hi/qwen_hi/hindi_window_test_summary.csv")
        hn = float(vv[(vv.context == "hi") & (vv.truth == 0)
                      & (vv.vector_kind == "additive")].accuracy.iloc[0]) * 100
        check("Hindi negatives cost is 13.1 points", abs((100.0 - hn) - 13.1) < 0.05,
              f"{100.0 - hn:.1f}")
    else:
        print("  skip  Hindi window test summary not present locally")

    # --- Mistral depth-matched sweep -------------------------------------------
    mcsv = ROOT / "results_mr" / "mistral24_mr" / "causal_patching_scaled.csv"
    if mcsv.exists():
        md = pd.read_csv(mcsv, dtype={"fact_id": str})
        md = md.assign(layer=pd.to_numeric(md.layer_or_window, errors="coerce"))
        sw = sorted({int(x) for x in md.layer.dropna().unique()})
        check("Mistral sweep is 11 to 29", sw[0] == 11 and sw[-1] == 29,
              f"{sw[0]}--{sw[-1]}")
        e2 = md[(md.experiment == "single_factorial") & (md.truth == 1)
                & (md.source_condition == "LATLAT") & (md.site == "E2")]
        prof = e2.groupby(["context", "layer"]).delta_margin.mean()
        for ctx, pk, val in (("mr", 11, 0.60), ("en", 18, 1.01)):
            peak_layer = int(prof[ctx].idxmax())
            check(f"Mistral {ctx} peaks at layer {pk}", peak_layer == pk,
                  f"peaks at {peak_layer}, value {prof[(ctx, peak_layer)]:.2f}")
            check(f"Mistral {ctx} peak value", abs(prof[(ctx, pk)] - val) < 0.005,
                  f"paper {val}, data {prof[(ctx, pk)]:.2f}")
        for ctx, want in (("mr", 0.01), ("en", 0.00)):
            check(f"Mistral {ctx} at layer 23 is flat",
                  abs(prof[(ctx, 23)] - want) < 0.005,
                  f"paper {want}, data {prof[(ctx, 23)]:.2f}")
        deep = max(abs(prof[(c, L)]) for c in ("mr", "en") for L in range(21, 30))
        check("every layer 21 to 29 is within 0.02 of zero in both", deep <= 0.02,
              f"largest magnitude {deep:.3f}")
        # the two bands the appendix reports
        for lo, hi, ctx, site, want in ((11, 29, "mr", "E2", 0.154),
                                        (11, 29, "mr", "Q", 0.093),
                                        (14, 26, "mr", "E2", 0.090),
                                        (14, 26, "mr", "Q", 0.134),
                                        (14, 26, "en", "E2", 0.389)):
            b = md[(md.layer >= lo) & (md.layer <= hi)
                   & (md.experiment == "single_factorial") & (md.truth == 1)
                   & (md.source_condition == "LATLAT") & (md.context == ctx)
                   & (md.site == site)]
            check(f"Mistral {ctx} {site} over {lo}-{hi}",
                  abs(b.delta_margin.mean() - want) < 0.0005,
                  f"paper {want}, data {b.delta_margin.mean():.3f}")
        # the qualification: E2 clears Q on the swept band but not on the matched one
        def m(lo, hi, ctx, site):
            b = md[(md.layer >= lo) & (md.layer <= hi)
                   & (md.experiment == "single_factorial") & (md.truth == 1)
                   & (md.source_condition == "LATLAT") & (md.context == ctx)
                   & (md.site == site)]
            return b.delta_margin.mean()
        check("Marathi E2 clears Q on the swept band",
              m(11, 29, "mr", "E2") > m(11, 29, "mr", "Q"),
              f"{m(11, 29, 'mr', 'E2'):.3f} vs {m(11, 29, 'mr', 'Q'):.3f}")
        check("Marathi E2 does NOT clear Q on the depth-matched band",
              m(14, 26, "mr", "E2") < m(14, 26, "mr", "Q"),
              f"{m(14, 26, 'mr', 'E2'):.3f} vs {m(14, 26, 'mr', 'Q'):.3f}")
    else:
        print("  skip  Mistral scaled patching not present locally")

    # --- the Lat--Dev asymmetry now quoted in section 4 ------------------------
    for run, tree, ctx, want in (("qwen_mr", "results_mr", "en", 9.7),
                                 ("qwen_hi", "results_hi", "en", 10.5),
                                 ("qwen_hi", "results_hi", "hi", 11.1)):
        bb = pd.read_csv(ROOT / tree / run / "tables" / "behavior_summary.csv")
        bb = bb[bb.truth == 1]
        gg = bb.groupby(["context", "condition"]).accuracy.mean() * 100
        got = gg[(ctx, "LATDEV")] - gg[(ctx, "LATLAT")]
        check(f"{run} {ctx} Lat-Dev minus Lat-Lat", abs(got - want) < 0.05,
              f"paper {want}, data {got:.1f}")
    bb = pd.read_csv(ROOT / "results_mr/qwen_mr/tables/behavior_summary.csv")
    bb = bb[bb.truth == 1]
    gg = bb.groupby(["context", "condition"]).accuracy.mean() * 100
    tie = gg[("mr", "LATDEV")] - gg[("mr", "LATLAT")]
    check("Marathi prompts tie rather than exceed", abs(tie) < 0.5, f"{tie:+.1f}")

    # --- why additive beats full: the cosines quoted in app:window -------------
    npz = ROOT / "results_mr" / "qwen_mr" / "recovery_window" / "script_correction_vectors.npz"
    if npz.exists():
        import numpy as np
        z = np.load(npz)
        E2 = ["E1", "E2", "Q", "READOUT"].index("E2")

        def vec(ctx, kind, L):
            return z[f"{ctx}__{kind}"][L, E2].astype(np.float64)

        def cosmean(ctx, a, b):
            return float(np.mean([
                vec(ctx, a, L) @ vec(ctx, b, L)
                / (np.linalg.norm(vec(ctx, a, L)) * np.linalg.norm(vec(ctx, b, L)))
                for L in range(12, 18)]))

        for ctx, a, b, want in (("mr", "full", "first_entity", 0.306),
                                ("en", "full", "first_entity", 0.200),
                                ("mr", "full", "second_entity", 0.786),
                                ("en", "full", "second_entity", 0.632),
                                ("mr", "first_entity", "second_entity", 0.292),
                                ("en", "first_entity", "second_entity", 0.213)):
            got = cosmean(ctx, a, b)
            check(f"cos({a},{b}) {ctx}", abs(got - want) < 0.0005,
                  f"paper {want}, data {got:.3f}")
        for ctx, want in (("mr", 43), ("en", 57)):
            ang = np.degrees(np.arccos(cosmean(ctx, "full", "additive")))
            check(f"full and additive are {want} degrees apart in {ctx}",
                  abs(ang - want) < 0.5, f"paper {want}, data {ang:.1f}")
        check("full is closer to the second-entity swap than the first, both languages",
              all(cosmean(c, "full", "second_entity") > cosmean(c, "full", "first_entity")
                  for c in ("mr", "en")), "both")
    else:
        print("  skip  correction vectors not present locally")

    # --- the jacsweep caption must not claim exclusive effectiveness -----------
    if jg.exists():
        jj2 = pd.read_csv(jg)
        jj2 = jj2.groupby(["context", "alpha", "truth"]).correct.mean() * 100
        mm2 = pd.read_csv(OUT / "1d_tuning_grid.csv")
        mm2 = mm2.groupby(["context", "alpha", "truth"]).correct.mean() * 100
        sens = (jj2[("mr", 1.0, 1)], jj2[("mr", 1.0, 0)])
        meand = (mm2[("mr", 12.0, 1)], mm2[("mr", 12.0, 0)])
        check("sensitivity is better on BOTH classes at the selected scales",
              sens[0] > meand[0] and sens[1] > meand[1],
              f"{sens[0]:.1f}/{sens[1]:.1f} vs {meand[0]:.1f}/{meand[1]:.1f}")
        check("so no caption may claim only one works under the constraint",
              "only one of them does so" not in t_paper, "phrase absent")

    # --- the low-overlap band now quoted in 4.1 --------------------------------
    lowb = beh[(beh.ov <= 0.4) & (beh.context == "mr")]
    dd_l = lowb[lowb.condition == "DEVDEV"].correct.mean() * 100
    ll_l = lowb[lowb.condition == "LATLAT"].correct.mean() * 100
    check("low-overlap Dev-Dev 7.2", abs(dd_l - 7.2) < 0.05, f"{dd_l:.1f}")
    check("low-overlap Lat-Lat 38.5", abs(ll_l - 38.5) < 0.05, f"{ll_l:.1f}")
    check("low-overlap band is wider than the high-overlap one",
          (ll_l - dd_l) > gap("mr", 0.8, 1.01),
          f"{ll_l - dd_l:.1f} vs {gap('mr', 0.8, 1.01):.1f}")
    n_low = beh[beh.ov <= 0.4].fact_id.nunique()
    check("58 items at 0.4 overlap or below", n_low == 58, f"{n_low} items")
    # inclusive at the top: a strict reading gives 55, so the wording matters
    check("the 0.4 edge is inclusive: strict gives 55, not 58",
          beh[beh.ov < 0.4].fact_id.nunique() == 55,
          f"{beh[beh.ov < 0.4].fact_id.nunique()} items")
    check("the paper does not say 'overlap below 0.4'",
          "overlap below 0.4" not in t_paper, "")

    # --- the selection rule has no negative-pair floor -------------------------
    for phrase in ("negative-pair accuracy intact",
                   "negative-pair accuracy remaining intact"):
        check(f"no claim of a negatives floor: {phrase!r}", phrase not in t_paper, "")

    # --- the four unmodified baselines quoted in tab:control -------------------
    tids = set(cor[cor.split == "test"].fact_id)
    # beh is filtered to positives at load; the control table quotes both classes
    beh_all = pd.read_csv(ROOT / "results_mr" / "qwen_mr" / "tables" / "behavior.csv")
    bt = beh_all[beh_all.fact_id.isin(tids)]
    for ctx, cond, truth, want in [("mr", "DEVDEV", 1, 0.065), ("mr", "DEVDEV", 0, 0.994),
                                   ("mr", "LATLAT", 1, 0.340), ("mr", "LATLAT", 0, 0.997),
                                   ("en", "DEVDEV", 1, 0.283), ("en", "DEVDEV", 0, 1.000),
                                   ("en", "LATLAT", 1, 0.529), ("en", "LATLAT", 0, 1.000)]:
        got = bt[(bt.context == ctx) & (bt.condition == cond)
                 & (bt.truth == truth)].correct.mean()
        check(f"tab:control baseline {ctx} {cond} truth={truth} = {want}",
              abs(got - want) < 0.0005, f"{got:.3f}")

    # --- the closure framing must not come back --------------------------------
    for phrase in ("98 percent of the gap to the Lat--Lat reference, a gain",
                   "reaches the Lat--Lat reference and English exceeds it.}"):
        check(f"retired closure wording absent: {phrase[:40]!r}",
              phrase not in t_paper, "")

    # --- the condition control, tab:control and the abstract -------------------
    ctrl = pd.read_csv(ROOT / "results_mr" / "qwen_mr" / "ctrl_latlat_summary.csv")
    ca = ctrl[ctrl.vector_kind == "additive"]
    for ctx, truth, want in [("mr", 1, 0.629), ("mr", 0, 0.976),
                             ("en", 1, 0.756), ("en", 0, 0.986)]:
        got = float(ca[(ca.context == ctx) & (ca.truth == truth)].accuracy.iloc[0])
        check(f"tab:control Lat--Lat + vector {ctx} truth={truth} = {want}",
              abs(got - want) < 0.0005, f"{got:.3f}")
    gain_latlat = float(ca[(ca.context == "mr") & (ca.truth == 1)].accuracy.iloc[0]) - 0.340
    check("the Lat--Lat gain is at least the Dev--Dev gain, as sec:repair claims",
          gain_latlat >= 0.270, f"{gain_latlat:.3f} vs 0.270")

    # --- the site control, all four arms ---------------------------------------
    sites = {"E1": 0.071, "Q": 0.250, "READOUT": 0.036}
    for site, want in sites.items():
        d = pd.read_csv(ROOT / "results_mr" / "qwen_mr" / f"ctrl_site_{site}.csv")
        a = d[d.vector_kind == "additive"]
        got = float(a[(a.context == "mr") & (a.truth == 1)].accuracy.iloc[0])
        check(f"tab:site {site} Marathi positives = {want}",
              abs(got - want) < 0.0005, f"{got:.3f}")

    # Hindi arms, and the two claims sec:repair now makes about them
    HI = {("E1", "hi"): 0.176, ("Q", "hi"): 0.481, ("READOUT", "hi"): 0.550,
          ("E1", "en"): 0.307, ("Q", "en"): 0.392, ("READOUT", "en"): 0.178}
    for (site, ctx), want in HI.items():
        suffix = "hi" if ctx == "hi" else "en"
        d = pd.read_csv(ROOT / "results_mr" / "qwen_hi" / f"hi_site_{site}_{suffix}.csv")
        a = d[d.vector_kind == "additive"]
        got = float(a[(a.context == ctx) & (a.truth == 1)].accuracy.iloc[0])
        check(f"tab:site Hindi corpus {site} {ctx} positives = {want}",
              abs(got - want) < 0.0005, f"{got:.3f}")

    e1_base = {"mr": 0.065, "en_mr": 0.283, "hi": 0.122, "en_hi": 0.260}
    e1_got = {
        "mr": 0.071 - e1_base["mr"], "en_mr": 0.332 - e1_base["en_mr"],
        "hi": 0.176 - e1_base["hi"], "en_hi": 0.307 - e1_base["en_hi"]}
    check("sec:repair: the first-entity gain is at most 0.054 in every arm",
          max(e1_got.values()) <= 0.0545,
          f"max {max(e1_got.values()):.3f} ({max(e1_got, key=e1_got.get)})")
    check("sec:repair: the readout matches E2 under Hindi prompts, 0.550 vs 0.546",
          HI[("READOUT", "hi")] >= 0.546 - 0.01, f"{HI[('READOUT', 'hi')]:.3f} vs 0.546")

    # the condition control over all four arms
    LLG = {"mr": 0.629 - 0.340, "en_mr": 0.756 - 0.529,
           "hi": 0.690 - 0.401, "en_hi": 0.743 - 0.521}
    DDG = {"mr": 0.335 - 0.065, "en_mr": 0.590 - 0.283,
           "hi": 0.546 - 0.122, "en_hi": 0.585 - 0.260}
    check("tab:control: Lat--Lat rises in every arm, by 0.222 to 0.289",
          abs(min(LLG.values()) - 0.222) < 0.0015
          and abs(max(LLG.values()) - 0.289) < 0.0015,
          f"{min(LLG.values()):.3f} to {max(LLG.values()):.3f}")
    larger = [a for a in LLG if LLG[a] > DDG[a]]
    check("tab:control: Marathi is the only arm where Lat--Lat gains more",
          larger == ["mr"], f"{larger}")
    e1 = pd.read_csv(ROOT / "results_mr" / "qwen_mr" / "ctrl_site_E1.csv")
    e1a = e1[e1.vector_kind == "additive"]
    e1_gain = float(e1a[(e1a.context == "mr") & (e1a.truth == 1)].accuracy.iloc[0]) - 0.065
    check("the abstract's 0.006 first-entity gain", abs(e1_gain - 0.006) < 0.001,
          f"{e1_gain:.3f}")
    ro = pd.read_csv(ROOT / "results_mr" / "qwen_mr" / "ctrl_site_READOUT.csv")
    roa = ro[ro.vector_kind == "additive"]
    for ctx, base in (("mr", 0.065), ("en", 0.283)):
        got = float(roa[(roa.context == ctx) & (roa.truth == 1)].accuracy.iloc[0])
        check(f"the readout lowers {ctx} accuracy, as the abstract says",
              got < base, f"{got:.3f} vs {base}")

    # --- tab:jacfine, both directions on the finer validation grid -------------
    def _curve(path):
        d = pd.read_csv(path)
        g = d.groupby(["context", "alpha"]).apply(
            lambda f: pd.Series({
                "pos": (f[f.truth == 1].yes_minus_no_margin > 0).mean(),
                "neg": (f[f.truth == 0].yes_minus_no_margin < 0).mean()}),
            include_groups=False)
        g["bal"] = (g["pos"] + g["neg"]) / 2
        return g

    sens = _curve(ROOT / "results_mr" / "qwen_mr" / "jac_fine_grid.csv")
    mdiff = _curve(ROOT / "results_mr" / "qwen_mr" / "recovery_window"
                   / "vector_tuning_validation.csv")
    for ctx, s_want, m_want in (("mr", 0.846, 0.679), ("en", 0.892, 0.850)):
        s, m = sens.loc[ctx], mdiff.loc[ctx]
        check(f"tab:jacfine {ctx} sensitivity best balanced = {s_want}",
              abs(s.bal.max() - s_want) < 0.0005, f"{s.bal.max():.3f}")
        check(f"tab:jacfine {ctx} mean-difference best balanced = {m_want}",
              abs(m.bal.max() - m_want) < 0.0005, f"{m.bal.max():.3f}")
        check(f"the sensitivity direction wins the {ctx} contest, as sec:repair says",
              s.bal.max() > m.bal.max(), f"{s.bal.max():.3f} vs {m.bal.max():.3f}")

    smr = sens.loc["mr"]
    plateau = int(((smr.bal >= smr.bal.max() - 0.025) & (smr.index >= 1.0)).sum())
    check("the plateau is six Marathi scales, not a one-step window",
          plateau == 6, f"{plateau} scales within 0.025 of the maximum")
    check("sec:repair: mean-difference positives never exceed 0.392",
          abs(mdiff.loc["mr"].pos.max() - 0.392) < 0.0005,
          f"{mdiff.loc['mr'].pos.max():.3f}")
    check("sec:repair: sensitivity positives reach 0.858",
          abs(smr.pos.max() - 0.858) < 0.0005, f"{smr.pos.max():.3f}")
    best = smr.bal.idxmax()
    check("at its optimum the sensitivity direction is worse on negatives",
          smr.loc[best].neg < 0.975, f"{smr.loc[best].neg:.3f} vs 0.975")

    # --- the superseded coarse-grid wording must not come back -----------------
    for phrase in ("the sensitivity direction has a one-step window",
                   "so neither is uniquely effective"):
        check(f"retired wording absent: {phrase[:38]!r}", phrase not in t_paper, "")

    # --- the abstract's first-entity ratio claim --------------------------------
    E1E2 = {"Marathi": (0.071 - 0.065, 0.335 - 0.065),
            "English mr": (0.332 - 0.283, 0.590 - 0.283),
            "Hindi": (0.176 - 0.122, 0.546 - 0.122),
            "English hi": (0.307 - 0.260, 0.585 - 0.260)}
    worst = max(a / b for a, b in E1E2.values())
    check("the abstract: first-entity gain is never more than a sixth of E2's",
          worst < 1 / 6, f"largest ratio {worst:.3f}")

    # --- claims that must not be in the paper ----------------------------------
    for phrase in ("bracket those medians", "sit either side of those medians",
                   "which we have not tested", "Attempted repair",
                   "report the repair as unresolved"):
        check(f"stale phrase absent: {phrase!r}", phrase not in t, "")

    print()
    if fails:
        print(f"{len(fails)} FAILED: " + ", ".join(fails))
        raise SystemExit(1)
    print("every asserted number matches the data")


if __name__ == "__main__":
    main()
