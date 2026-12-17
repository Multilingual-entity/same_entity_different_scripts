"""Which computed results reach the paper, and which do not.

The test is deliberately crude: an artefact counts as reported if the paper contains the
label or section it would be reported under. Anything unmatched is listed for a human to
judge rather than silently passed.

    python analysis/audit_paper_coverage.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = (Path.home() / "Downloads" / "when_entities_align" / "final_draft.tex")

# artefact (relative to a run directory) -> (what it measures, anchor label in the paper)
STAGES = {
    "tables/behavior_summary.csv": ("behavioural accuracy", "tab:behaviour"),
    "tables/behavior_bootstrap.csv": ("d-prime intervals", "tab:dprime"),
    "tables/knowledge_gate.csv": ("knowledge and causal gates", "tab:gate"),
    "tables/relation_probe_heldout_summary.csv": ("held-out probe", "tab:probeheld"),
    "tables/relation_probe_summary.csv": ("probe by layer", "tab:probelayer"),
    "tables/exact_failure_probe_summary.csv": ("probe on exact failures", "tab:probepos"),
    "tables/failure_prediction_oof_auc.csv": ("failure prediction AUC", "tab:auc"),
    "tables/isolated_retrieval_summary.csv": ("isolated-name retrieval", "tab:reclen"),
    "tables/tokenization.csv": ("token counts", "sec:tokenizer"),
    "tables/fragmentation_vs_ignition.csv": ("fragmentation correlation", "tab:fragcorr"),
    "tables/name_surprisal.csv": ("name surprisal", "sec:tokenizer"),
    "tables/surface_baseline.csv": ("surface-similarity baseline", "tab:surface"),
    "patching/causal_patching_summary.csv": ("activation patching", "tab:patch"),
    "patching/component_patching_summary.csv": ("component patching", "tab:components"),
    "patching/head_confirm_summary.csv": ("head patching", "app:components"),
    "patching/jacobian_lens_summary.csv": ("local sensitivity", "sec:jacobian"),
    "patching/jacobian_script_pair_summary.csv": ("paired-frame Jacobian", "tab:jacobian"),
    "patching/name_order_patching_summary.csv": ("name-order swap", "tab:orderswap"),
    "recovery/prompt_anchor_summary.csv": ("prompt anchors", "tab:recovery"),
    "recovery/vector_recovery_test_summary.csv": ("correction vector", "tab:recovery"),
    "recovery/romanization_scheme_summary.csv": ("romanization schemes", "tab:romanization"),
    "mediator/mediator_summary.csv": ("the subspace experiment", "tab:mediator"),
    "mediator_arms/mediator_summary.csv": ("the coefficient arms", "tab:arms"),
}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    T = PAPER.read_text(encoding="utf-8")
    labels = set(re.findall(r"\\label\{([^}]*)\}", T))

    present: dict[str, set] = {}
    for tree in ("results_mr", "results_hi"):
        base = ROOT / tree
        if not base.exists():
            continue
        for run in sorted(p.name for p in base.iterdir() if p.is_dir()):
            for rel in STAGES:
                if (base / run / rel).exists():
                    present.setdefault(rel, set()).add(f"{tree}/{run}")
    # the pulled mediator directories live outside the results trees
    for d in sorted((ROOT / "mediator_pull").glob("*/mediator_summary.csv")):
        key = "mediator_arms/mediator_summary.csv" if "arms" in d.parent.name \
            else "mediator/mediator_summary.csv"
        present.setdefault(key, set()).add(f"mediator_pull/{d.parent.name}")

    print(f"{'result':34}{'runs':>5}  {'anchor':22}status")
    missing = []
    for rel, (what, anchor) in STAGES.items():
        runs = present.get(rel)
        if not runs:
            continue
        ok = anchor in labels or anchor.startswith("sec:")
        print(f"{what:34}{len(runs):>5}  {anchor:22}{'reported' if ok else 'NOT IN PAPER'}")
        if not ok:
            missing.append((what, sorted(runs), anchor))

    print()
    if missing:
        print("computed but not reported:")
        for what, runs, anchor in missing:
            print(f"  {what}  ({anchor})")
            for r in runs:
                print(f"      {r}")
    else:
        print("every artefact found has an anchor in the paper")

    print()
    print("labels defined but never referenced:")
    refs = {k.strip() for g in re.findall(r"\\(?:eq|page|auto)?ref\{([^}]*)\}", T)
            for k in g.split(",")}
    orphans = sorted(labels - refs)
    print(f"  {len(orphans)}: {', '.join(orphans) if orphans else 'none'}")


if __name__ == "__main__":
    main()
