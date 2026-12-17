"""Primary tests (Holm) and Benjamini-Hochberg over the secondary tests.

Every effect below is copied from TECH_REPORT_2026-11-04.md with its 95% item-clustered
bootstrap interval. A p-value is recovered from each interval by the normal approximation
(SE = width / 3.92, two-sided). Intervals are slightly asymmetric, so these p-values are
approximate; a test whose decision sits near the cut should be rerun with bootstrap p-values.

Primary family: one test per main-text claim, named before the fresh test set is built. The
fresh test set is the confirmatory run; on the current data these are labelled primary only
to fix the family, not as a preregistration. Holm at 0.05.
Secondary family: everything else with an interval. BH at q = 0.05.

    python analysis/multiplicity.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

PRIMARY = [
    ("P1", "Sensitivity direction, Qwen mr: pAUROC (FPR <= 5%) gain over raw margin", 0.258, 0.161, 0.339),
    ("P2", "Sensitivity direction, Qwen mr: entity AUROC gain", 0.019, 0.006, 0.033),
    ("P3", "Specificity, Qwen mr prompts 15-17: correct minus wrong donor (41 true failures, test)", 2.11, 0.71, 3.66),
    ("P4", "Attention share, Qwen mr head 15 L18: SAME (63 test, either gate)", 0.65, 0.49, 0.83),
]

SECONDARY = [
    ("Specificity Qwen mr, mr prompts, all either-gate test items (63)", 1.15, 0.12, 2.27),
    ("Attention share Qwen mr head 15, true failures (41 test)", 0.79, 0.57, 1.01),
    ("Qwen en: recall over matched-FPR threshold (ties as errors)", 0.082, 0.035, 0.146),
    ("Qwen en: AUROC gain", 0.004, -0.007, 0.015),
    ("Lat-Lat control mr: AUROC gain", 0.003, -0.007, 0.014),
    ("Lat-Lat control en: AUROC gain", 0.002, -0.005, 0.008),
    ("Transfer ml, ml prompts: AUROC gain", 0.019, 0.005, 0.037),
    ("Transfer ml, ml prompts: recall over matched-FPR threshold", 0.140, -0.018, 0.189),
    ("Transfer ml, en prompts: AUROC gain", 0.001, -0.023, 0.022),
    ("Transfer ml, en prompts: recall over matched-FPR threshold", 0.035, -0.018, 0.101),
    ("Mean-diff transfer ml: AUROC gain", 0.007, -0.006, 0.021),
    ("Mean-diff transfer en: AUROC gain", 0.009, -0.019, 0.037),
    ("Specificity Qwen ml, ml prompts (test)", 0.89, 0.08, 1.65),
    ("Specificity Qwen ml, en prompts (test)", 1.21, 0.36, 2.16),
    ("Specificity Qwen mr, en prompts (63/51 test, either gate)", 0.94, 0.22, 1.69),
    ("Sensitivity direction, Qwen mr: recall over best threshold at matched FPR", 0.271, 0.200, 0.449),
    ("Donor intercept Qwen mr, mr prompts (either gate, 298)", 1.75, 0.80, 2.73),
    ("Donor intercept Qwen mr, en prompts (either gate, 271)", 1.17, 0.55, 1.78),
    ("Donor intercept Qwen ml, ml prompts", 0.59, -0.25, 1.46),
    ("Donor intercept Qwen ml, en prompts", 1.19, 0.62, 1.85),
    ("Donor intercept Mistral mr", 0.05, 0.02, 0.09),
    ("Donor intercept Mistral en", 0.28, 0.11, 0.46),
    ("Specificity Mistral mr (gated)", 0.04, 0.02, 0.07),
    ("Specificity Mistral en (gated)", 0.31, 0.21, 0.41),
    ("Attention share Qwen mr: DIFFERENT (test)", 0.13, 0.04, 0.21),
    ("Attention share Qwen ml, ml prompts: SAME (test)", 0.36, 0.20, 0.51),
    ("Attention share Mistral head 10 L21, en: SAME", 0.05, 0.03, 0.08),
    ("Probe minus strongest string, shipped mr", -0.017, -0.042, 0.008),
    ("Probe minus strongest string, matched mr", 0.017, -0.029, 0.058),
    ("Probe minus strongest string, matched en", 0.037, -0.012, 0.083),
    ("Probe minus strongest string, ml", -0.013, -0.039, 0.013),
    ("Probe minus offset, Qwen mr, mr prompts", 0.054, 0.017, 0.092),
    ("Probe minus offset, Qwen mr, en prompts", 0.050, 0.021, 0.079),
    ("String minus offset, Qwen mr, mr prompts", 0.062, 0.029, 0.100),
    ("String minus offset, Qwen mr, en prompts", 0.037, 0.004, 0.071),
    ("Probe minus string, Qwen mr, mr prompts", -0.008, -0.021, 0.000),
    ("Probe minus string, Qwen mr, en prompts", 0.012, -0.004, 0.029),
    ("Mistral sens mr: recall over matched-FPR threshold (ties as errors)", 0.292, 0.183, 0.336),
    ("Mistral sens mr: AUROC gain", 0.016, -0.001, 0.037),
    ("Mistral sens en: recall over matched-FPR threshold (ties as errors)", 0.014, -0.039, 0.040),
    ("Mistral sens en: AUROC gain", 0.003, -0.005, 0.012),
]


# exact bootstrap p-values (analysis/exact_pvalues.py, 2000 draws) replace the approximation
EXACT = {
    "Specificity Qwen ml, ml prompts (test)": 0.029,
    "String minus offset, Qwen mr, en prompts": 0.033,
    "Transfer ml, ml prompts: recall over matched-FPR threshold": 0.113,
    "Specificity Qwen mr, en prompts (63/51 test, either gate)": 0.018,
    "Specificity Qwen mr, mr prompts, all either-gate test items (63)": 0.028,
}


def p_from_ci(est, lo, hi):
    se = (hi - lo) / (2 * norm.ppf(0.975))
    return 2 * norm.sf(abs(est) / se)


def holm(p, alpha=0.05):
    order = np.argsort(p)
    keep, m = np.zeros(len(p), bool), len(p)
    for k, i in enumerate(order):
        if p[i] > alpha / (m - k):
            break
        keep[i] = True
    return keep


def bh(p, q=0.05):
    p = np.asarray(p)
    m, order = len(p), np.argsort(p)
    passed = p[order] <= q * np.arange(1, m + 1) / m
    keep = np.zeros(m, bool)
    if passed.any():
        keep[order[: np.max(np.nonzero(passed)) + 1]] = True
    adj = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1)
    return keep, out


def main() -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 80)
    P = pd.DataFrame(PRIMARY, columns=["id", "test", "est", "lo", "hi"])
    P["p"] = [p_from_ci(*r) for r in P[["est", "lo", "hi"]].to_numpy()]
    P.loc[P.id == "P1", "p"] = 0.0005   # exact bootstrap, at the 1/2001 floor
    P.loc[P.id == "P3", "p"] = 0.0024   # analysis/true_failure_subset.py, 20000 draws, protocol seed
    P["holm_0.05"] = holm(P.p.to_numpy())
    print("Primary family (Holm, alpha 0.05):")
    print(P.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    S = pd.DataFrame(SECONDARY, columns=["test", "est", "lo", "hi"])
    S["ci_excl_0"] = (S.lo > 0) | (S.hi < 0)
    S["p"] = [EXACT.get(t, p_from_ci(e, l, h)) for t, e, l, h in S[["test", "est", "lo", "hi"]].to_numpy()]
    S["bh_0.05"], S["q"] = bh(S.p.to_numpy())
    S = S.sort_values("p")
    print(f"\nSecondary family (BH, q 0.05), {len(S)} tests:")
    print(S.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    lost = S[S.ci_excl_0 & ~S["bh_0.05"]]
    print("\nInterval excludes 0 but does not survive BH:", "none" if lost.empty else "")
    if not lost.empty:
        print(lost[["test", "est", "lo", "hi", "q"]].to_string(index=False))


if __name__ == "__main__":
    main()
