"""Item 3: head 15's attention share in the mixed-script conditions, and P4 re-measured.

The paper (Section 4) finds that mixed pairs do better than Dev--Dev, and that with only
the second name in Devanagari (Lat--Dev) accuracy equals Lat--Lat. It says we did not
measure head 15 in mixed conditions. This stage does, on the same gated items as stage 22:

  observe  head 15's (and the control heads') share on E2 from the readout, in all four
           conditions DEVDEV, DEVLAT, LATDEV, LATLAT, both answers, with the baseline margin
  edit     in DEVDEV, DEVLAT and LATDEV, set the head's share on E2 to the item's own
           Lat--Lat value (in DEVDEV this is the P4 edit), on head 15 and on control heads
  reverse  in LATLAT, set the head's share on E2 to the item's own Dev--Dev value (the
           paper's reverse edit), on head 15 and on control heads

If head 15 reads the second name less because that name is in Devanagari, LATDEV should
look like DEVDEV in share; if it depends on both names, LATDEV should look like LATLAT.

--fp32 runs everything in float32. The kernel check (analysis/kernel_check.py) showed that
stage 22's bfloat16 eager path is far from float32 (Lat--Lat SAME: mean error 4.0 logits,
7 of 63 answer signs differ), while float32 eager matches float32 sdpa. Output then goes
to a separate _fp32 file, and the reproduction check compares the unedited margins with
kernel_check.csv's float32 column instead of with stage 22.

    python -X utf8 28_head15_mixed.py --run-dir results/qwen_mr_either --model qwen \
        --contexts mr en --gate either --max-facts-per-context 400 --fp32
"""
from __future__ import annotations

import argparse
import gc

import numpy as np
import pandas as pd

from pipeline_common import (
    MODEL_SPECS,
    PromptBuilder,
    add_common_args,
    check_contexts,
    cleanup_model,
    ensure_run_dirs,
    load_model_and_tokenizer,
    load_prepared_data,
    read_json,
    seed_everything,
    semantic_token_positions,
    write_json,
)
from tacl_attention import attention_mass, observed_mass
from tacl_common import add_selection_args, gated_items, name_token_spans, write_rows

CONDS = ["DEVDEV", "DEVLAT", "LATDEV", "LATLAT"]


def load_fp32(model, model_key):
    """Reload in float32 exactly as analysis/kernel_check.py does."""
    import torch
    from transformers import AutoModelForCausalLM

    del model
    gc.collect()
    torch.cuda.empty_cache()
    spec = MODEL_SPECS[model_key]
    model = AutoModelForCausalLM.from_pretrained(spec.model_id, revision=spec.revision,
                                                 torch_dtype=torch.float32, device_map="auto",
                                                 low_cpu_mem_usage=True).eval()
    return model, next(model.parameters()).device


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    add_selection_args(parser)
    parser.add_argument("--layer", type=int, default=18)
    parser.add_argument("--head", type=int, default=15)
    parser.add_argument("--control-heads", type=int, nargs="+", default=[11, 12])
    parser.add_argument("--query", default="READOUT", choices=["READOUT", "Q"])
    parser.add_argument("--fp32", action="store_true", help="run the model in float32")
    args = parser.parse_args()
    check_contexts(args.contexts)
    seed_everything(args.seed)
    paths = ensure_run_dirs(args.run_dir)
    tag = "_fp32" if args.fp32 else ""
    out_path = paths["patching"] / f"head{args.head}_mixed_L{args.layer}_{args.query}{tag}.csv"
    done_path = out_path.with_suffix(".done.json")
    if args.force:
        for p in (out_path, done_path):
            if p.exists():
                p.unlink()
    done = set(read_json(done_path).get("completed", [])) if done_path.exists() else set()

    corpus, negatives = load_prepared_data(args.run_dir)
    corpus["fact_id"] = corpus["fact_id"].astype(str)
    items = gated_items(args.run_dir, corpus, args)
    if items.empty:
        print("no gated items; nothing to do")
        return
    builder = PromptBuilder(corpus, negatives)
    model, tokenizer, device, _, _ = load_model_and_tokenizer(args.model, args.batch_size)
    if args.fp32:
        model, device = load_fp32(model, args.model)
    print(f"model dtype {getattr(model, 'dtype', '?')}; writing {out_path.name}")
    heads = [args.head] + [h for h in args.control_heads if h != args.head]
    # stage 22's margin_with: every margin goes through the same attention function
    from pipeline_common import fixed_yes_margin

    def run(prompt, requests):
        with attention_mass(model, requests):
            m = fixed_yes_margin(model, tokenizer, device, prompt)
        return m, observed_mass()

    first = not out_path.exists()
    from tqdm.auto import tqdm
    for item in tqdm(list(items.itertuples()), desc="Head mixed"):
        key = f"{item.context}:{item.fact_id}"
        if key in done:
            continue
        rows = []

        def row(truth, c, kind, h, base, m):
            return dict(fact_id=item.fact_id, context=item.context, split=item.split,
                        truth=truth, condition=c, kind=kind, heads=h,
                        **{f"share_h{x}": share[c][x] for x in heads},
                        baseline_margin=base, patched_margin=m, delta_margin=m - base)

        for truth in (1, 0):
            recs, q, span, share, base = {}, {}, {}, {}, {}
            for c in CONDS:
                r = builder.make(item.fact_id, item.context, c, truth, 0, "A")
                recs[c] = r
                q[c] = semantic_token_positions(tokenizer, r["prompt"], r["a_text"],
                                                r["b_text"])[args.query]
                span[c] = name_token_spans(tokenizer, r["prompt"], r["a_text"], r["b_text"])["E2"]
                base[c], seen = run(r["prompt"], [(args.layer, h, q[c], span[c], None) for h in heads])
                share[c] = {h: seen[(args.layer, h, q[c])] for h in heads}
                rows.append(row(truth, c, "observe", "", base[c], base[c]))
            edits = [(c, "LATLAT", "edit_to_latlat", "control_edit")
                     for c in ("DEVLAT", "LATDEV", "DEVDEV")]
            edits.append(("LATLAT", "DEVDEV", "reverse_to_devdev", "control_reverse"))
            for c, source, kind, control_kind in edits:
                for h in heads:
                    req = [(args.layer, h, q[c], span[c], share[source][h])]
                    m, _ = run(recs[c]["prompt"], req)
                    rows.append(row(truth, c, kind if h == args.head else control_kind,
                                    str(h), base[c], m))
        write_rows(out_path, rows, first)
        first = False
        done.add(key)
        write_json(done_path, {"completed": sorted(done)})
    cleanup_model(model)

    d = pd.read_csv(out_path, dtype={"fact_id": str, "heads": str})
    obs = d[d.kind == "observe"]
    print("mean head share on E2 from the readout, by condition (SAME = truth 1):")
    print(obs.groupby(["context", "truth", "condition"])[[c for c in d.columns
                                                          if c.startswith("share_h")]]
             .mean().round(3).to_string())
    print("\nmean margin change when the share is set to the other script's value:")
    print(d[d.kind != "observe"].groupby(["context", "truth", "condition", "heads"])
            .delta_margin.mean().round(3).unstack("heads").to_string())
    print("\nbaseline accuracy by condition:")
    obs = obs.assign(correct=((obs.baseline_margin > 0) == (obs.truth == 1)).astype(int))
    print(obs.groupby(["context", "truth", "condition"]).correct.mean().round(3).unstack().to_string())

    # P4 as the paper reports it: Marathi prompts, by split group, head 15 and controls
    print("\nP4 (Marathi prompts), mean margin change [95% bootstrap CI over items]:")
    mr = d[d.context == "mr"]
    for group, s in (("test", mr[mr.split == "test"]), ("non-test", mr[mr.split != "test"])):
        n = s.fact_id.nunique()
        for kind, cond in (("edit_to_latlat", "DEVDEV"), ("reverse_to_devdev", "LATLAT")):
            for truth, lab in ((1, "SAME"), (0, "DIFF")):
                x = s[(s.kind == kind) & (s.condition == cond) & (s.truth == truth)]
                ctl = s[(s.kind == kind.replace("edit_to_latlat", "control_edit")
                         .replace("reverse_to_devdev", "control_reverse"))
                        & (s.condition == cond) & (s.truth == truth)]
                lo, hi = boot_ci(x.delta_margin)
                right_before = ((x.baseline_margin > 0) == (truth == 1)).sum()
                right_after = ((x.patched_margin > 0) == (truth == 1)).sum()
                print(f"  {group:8s} ({n} items) {cond} {kind:17s} {lab}: "
                      f"{x.delta_margin.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]  "
                      f"controls {ctl.groupby('heads').delta_margin.mean().round(2).to_dict()}  "
                      f"correct {right_before} -> {right_after}")

    if args.fp32:
        # End-to-end check: the unedited float32 margins must match the kernel check's
        # float32 column (sdpa there, eager here; both float32, so near-equal).
        kc = paths["patching"] / "kernel_check.csv"
        if kc.exists():
            ref = pd.read_csv(kc, dtype={"fact_id": str})
            mine = d[(d.kind == "observe") & (d.context == "mr")
                     & d.condition.isin(["DEVDEV", "LATLAT"])]
            both = mine.merge(ref, on=["fact_id", "condition", "truth"])
            if len(both):
                diff = (both.baseline_margin - both.fp32_sdpa).abs()
                sign = ((both.baseline_margin > 0) == (both.fp32_sdpa > 0)).mean()
                print(f"\nreproduction of the kernel check's float32 margins ({len(both)} prompts): "
                      f"max |diff| {diff.max():.3f}, median {diff.median():.3f}, sign agreement "
                      f"{sign:.4f}. Expect under about 0.1 and 1.0000; if not, stop.")
        else:
            print(f"\n{kc} not found: reproduction check skipped")
    else:
        # End-to-end check: the DEVDEV edit is stage 22's P4 edit (head share set to the
        # item's Lat--Lat value through the same attention function), so it must reproduce
        # that file.
        s22 = paths["patching"] / f"attention_mass_L{args.layer}_{args.query}_DEVDEV.csv"
        if s22.exists():
            ref = pd.read_csv(s22, dtype={"fact_id": str})
            ref = ref[(ref.kind == "donor") & (ref.heads.astype(str) == str(args.head))]
            mine = d[(d.condition == "DEVDEV") & (d.kind == "edit_to_latlat")]
            both = mine.merge(ref, on=["fact_id", "context", "truth"], suffixes=("", "_ref"))
            if len(both):
                print(f"\nreproduction of stage 22 (head {args.head}, Dev--Dev, {len(both)} rows): "
                      f"max |baseline diff| "
                      f"{(both.baseline_margin - both.baseline_margin_ref).abs().max():.4f}, "
                      f"max |patched diff| "
                      f"{(both.patched_margin - both.patched_margin_ref).abs().max():.4f}. "
                      f"Expect 0; if not, stop and check the run folder.")
            else:
                print("\nno overlapping rows with stage 22: check --gate and --contexts")
        else:
            print(f"\n{s22} not found: reproduction check skipped")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
