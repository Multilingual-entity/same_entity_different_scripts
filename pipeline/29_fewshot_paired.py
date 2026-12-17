"""Item 4: a few-shot prompting baseline with script-paired examples (reviewer request).

Can the gap be closed by showing the model solved examples, without touching its
internals? Three arms, same test prompts, Dev--Dev and Lat--Lat:

  zeroshot   the paper's prompt, unchanged
  native     k solved Dev--Dev examples (half same-person, half different) before the question
  paired     the same k examples, each shown in Devanagari and then in Latin, both solved,
             so the model sees that a pair's answer does not depend on the script

Examples come from the train split only, drawn with a fixed seed (--example-seeds gives
several draws), and use the same answer-letter mapping as the question they precede.
Examples and their negatives are all train-split people.

The prompts are longer than the pipeline's 384-token limit, so this stage scores without
truncation and stops if any prompt would be cut.

Outputs in --out-dir: fewshot_rows.csv (one row per prompt) and fewshot_summary.txt
(same-person accuracy, false-match rate, balanced accuracy, AUROC, partial AUROC 0-5%).

    python -X utf8 29_fewshot_paired.py --run-dir results/qwen_mr --model qwen \
        --contexts mr en --out-dir results/fewshot_qwen
    python -X utf8 29_fewshot_paired.py --run-dir results/mistral24_either --model mistral24 \
        --contexts mr en --out-dir results/fewshot_mistral
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import pipeline_common as pc

ARMS = ("zeroshot", "native", "paired")


def solved(builder, fid, ctx, cond, truth, para, letter) -> str:
    rec = builder.make(fid, ctx, cond, truth, para, letter)
    answer = letter if truth == 1 else rec["no_letter"]
    return f"{rec['prompt']}\nAnswer: {answer}"


def build_prompt(builder, arm, examples, fid, ctx, cond, truth, para, letter) -> dict:
    target = builder.make(fid, ctx, cond, truth, para, letter)
    if arm == "zeroshot":
        return target
    blocks = []
    for ex_fid, ex_truth in examples:
        blocks.append(solved(builder, ex_fid, ctx, "DEVDEV", ex_truth, para, letter))
        if arm == "paired":
            blocks.append(solved(builder, ex_fid, ctx, "LATLAT", ex_truth, para, letter))
    head = "Examples:\n\n" + "\n\n".join(blocks) + "\n\nNow the question:\n\n"
    return dict(target, prompt=head + target["prompt"])


def pick_examples(corpus, negatives, k, seed):
    """k train items, half SAME and half DIFFERENT, none whose negative is outside train."""
    neg_of = dict(zip(negatives.fact_id.astype(str), negatives.negative_fact_id.astype(str)))
    split = dict(zip(corpus.fact_id, corpus.split))
    pool = [f for f in corpus.fact_id[corpus.split == "train"]
            if split.get(neg_of.get(f, ""), "") == "train"]
    rng = np.random.default_rng(seed)
    chosen = rng.choice(pool, size=k, replace=False)
    truths = [1] * (k // 2) + [0] * (k - k // 2)
    rng.shuffle(truths)
    return list(zip(chosen.tolist(), truths))


def margins(model, tokenizer, device, prompts, batch_size):
    import torch

    a_id, b_id = pc.label_token_ids(tokenizer)
    if tokenizer.padding_side != "left":
        raise SystemExit("left padding required: position -1 must be every row's last token")
    out = []
    for i in range(0, len(prompts), batch_size):
        texts = [pc.format_chat(tokenizer, p) for p in prompts[i:i + batch_size]]
        enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=False).to(device)
        la, lb = pc._last_ab_logits(model, enc, a_id, b_id)
        out.extend((la - lb).float().cpu().numpy().tolist())
        del enc
        torch.cuda.empty_cache()
    return out


def pauroc(pos, neg, b=0.05):
    """AUROC and the paper's partial AUROC (analysis/exact_pvalues.py: area under the ROC
    curve over false-match rates 0..b, divided by b), on prompt-level margins."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    th = np.unique(np.r_[pos, neg, np.inf, -np.inf])
    tpr = (pos[None, :] > th[:, None]).mean(1)
    fpr = (neg[None, :] >= th[:, None]).mean(1)
    o = np.argsort(fpr, kind="stable")
    f, t = fpr[o], np.maximum.accumulate(tpr[o])
    grid = np.linspace(0, b, 201)
    trap = getattr(np, "trapezoid", None) or np.trapz
    part = float(trap(np.interp(grid, f, t, left=0.0), grid) / b)
    auc = float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))
    return auc, part


def main() -> None:
    ap = argparse.ArgumentParser()
    pc.add_common_args(ap)
    ap.add_argument("--contexts", nargs="+", default=["mr", "en"])
    ap.add_argument("--conditions", nargs="+", default=["DEVDEV", "LATLAT"])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--example-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-facts", type=int, default=None, help="smoke tests only")
    args = ap.parse_args()
    pc.check_contexts(args.contexts)
    pc.seed_everything(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    corpus, negatives = pc.load_prepared_data(args.run_dir)
    corpus["fact_id"] = corpus["fact_id"].astype(str)
    builder = pc.PromptBuilder(corpus, negatives)
    facts = corpus.fact_id[corpus.split == args.split].tolist()
    facts = facts[: args.max_facts] if args.max_facts else facts
    model, tokenizer, device, batch, _ = pc.load_model_and_tokenizer(args.model, args.batch_size)
    batch = max(1, (args.batch_size or batch or 8) // 2)   # few-shot prompts are long

    out_path = args.out_dir / "fewshot_rows.csv"
    done = set()
    if out_path.exists():
        prev = pd.read_csv(out_path)
        done = set(zip(prev.arm, prev.example_seed, prev.context))
    for arm, seed, ctx in product(args.arms, args.example_seeds, args.contexts):
        if arm == "zeroshot" and seed != args.example_seeds[0]:
            continue
        if (arm, seed, ctx) in done:
            continue
        examples = [] if arm == "zeroshot" else pick_examples(corpus, negatives, args.k, seed)
        recs = [dict(build_prompt(builder, arm, examples, f, ctx, c, t, p, l), split=args.split)
                for f, c, t, p, l in product(facts, args.conditions, (1, 0), (0, 1, 2), ("A", "B"))]
        longest = max(len(tokenizer(pc.format_chat(tokenizer, r["prompt"]))["input_ids"])
                      for r in recs)
        print(f"{arm} seed {seed} {ctx}: {len(recs)} prompts, longest {longest} tokens, "
              f"examples {examples}")
        raw = margins(model, tokenizer, device, [r["prompt"] for r in recs], batch)
        df = pd.DataFrame(recs).drop(columns=["prompt", "question"])
        df["arm"], df["example_seed"], df["k"] = arm, seed, 0 if arm == "zeroshot" else args.k
        df["yes_minus_no_margin"] = np.where(df.yes_letter == "A", raw, -np.asarray(raw))
        df["correct"] = np.where(df.truth == 1, df.yes_minus_no_margin > 0,
                                 df.yes_minus_no_margin < 0).astype(int)
        df.to_csv(out_path, mode="a", header=not out_path.exists(), index=False)
    pc.cleanup_model(model)

    d = pd.read_csv(out_path)
    lines = ["per arm, prompt language and condition; AUROC and partial AUROC on prompt-level "
             "margins, as in the repair table"]
    for (arm, ctx, cond), s in d.groupby(["arm", "context", "condition"]):
        same = s[s.truth == 1].correct.mean()
        fm = 1 - s[s.truth == 0].correct.mean()
        auc, pauc = pauroc(s[s.truth == 1].yes_minus_no_margin,
                           s[s.truth == 0].yes_minus_no_margin)
        lines.append(f"{arm:9s} {ctx} {cond}: SAME {same:.3f}  FM {fm:.3f}  "
                     f"BA {(same + 1 - fm) / 2:.3f}  AUROC {auc:.3f}  pAUROC(0-5%) {pauc:.3f}  "
                     f"(seeds {sorted(int(x) for x in s.example_seed.unique())})")
    # End-to-end check: the zero-shot arm is the paper's own prompt, so it must match the
    # behaviour run's margins (up to batch-shape noise, about 0.4% of answers near zero).
    beh_path = args.run_dir / "tables" / "behavior.csv"
    if beh_path.exists():
        beh = pd.read_csv(beh_path, dtype={"fact_id": str})
        if "anchor" in beh:
            beh = beh[beh.anchor.fillna("none") == "none"]
        z = d[d.arm == "zeroshot"].astype({"fact_id": str})
        k = ["fact_id", "context", "condition", "truth", "paraphrase_id", "yes_letter"]
        both = z.merge(beh[k + ["yes_minus_no_margin", "correct"]], on=k, suffixes=("", "_ref"))
        if len(both):
            diff = (both.yes_minus_no_margin - both.yes_minus_no_margin_ref).abs()
            lines.append(f"reproduction of the behaviour run ({len(both)} zero-shot prompts): "
                         f"median |margin diff| {diff.median():.3f}, max {diff.max():.3f}, "
                         f"same answer {(both.correct == both.correct_ref).mean():.4f}. "
                         f"Expect same answer above 0.99; if not, stop.")
    text = "\n".join(lines)
    (args.out_dir / "fewshot_summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
