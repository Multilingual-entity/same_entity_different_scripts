"""Rank-1 LoRA: does a one-direction weight update close the script gap, and is its
direction the one the paper found?

A rank-1 LoRA (peft) on one layer's attention output projection (o_proj) is trained on
the Marathi run's TRAIN split to answer the same/different question correctly. Its update
is  delta W = (alpha/r) * B A,  B in R^{d x 1} writes one direction u = B into the residual
stream, A in R^{1 x d} reads one direction v = A from the concatenated head outputs.

  train     train split only, --train-contexts and --train-conditions, paraphrases
            --train-paraphrases, both answer letters; loss = logistic loss on the
            float32 A-minus-B margin at the last token
  select    after each epoch, balanced accuracy on the VALIDATION split (Marathi prompts,
            all four conditions, paraphrase 2); the best epoch's adapter is kept
  test      the kept adapter is scored once on the test split of the Marathi run and of
            each --transfer-run-dirs run (e.g. the new global set), all four conditions,
            all paraphrases and letters; the unadapted margins come from each run's
            tables/behavior.csv
  weights   u compared (cosine) with every direction in the frozen steering run's
            script_correction_vectors.npz at the same layer and the E2 position; v's
            norm per attention head (o_proj reads heads in order, 128 dims each)

Checks printed (stop if they fail):
  - before training, the adapter is zero (peft initialises B = 0), so margins with the
    adapter enabled must equal margins with it disabled exactly
  - the disabled-adapter margins must reproduce tables/behavior.csv (same answer > 0.99)

    python -X utf8 30_rank1_lora.py --run-dir results/qwen_mr --model qwen \
        --steer-run-dir results/qwen_mr_sens --layer 16 \
        --transfer-run-dirs results/global_qwen --out-name lora_r1_L16
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import pipeline_common as pc

CONDS = ["DEVDEV", "DEVLAT", "LATDEV", "LATLAT"]
KEY = ["fact_id", "context", "condition", "truth", "paraphrase_id", "yes_letter"]


def records(builder, facts, contexts, conditions, paraphrases):
    return [builder.make(f, c, k, t, p, l)
            for f, c, k, t, p, l in product(facts, contexts, conditions, (1, 0),
                                            paraphrases, ("A", "B"))]


def target(rec):
    """1 if the correct letter is A."""
    return float((rec["truth"] == 1) == (rec["yes_letter"] == "A"))


def margins(model, tokenizer, device, recs, batch):
    """A-minus-B margins, exactly as the behaviour run computes them (bf16 lm_head)."""
    import torch
    a_id, b_id = pc.label_token_ids(tokenizer)
    out = []
    for i in range(0, len(recs), batch):
        texts = [pc.format_chat(tokenizer, r["prompt"]) for r in recs[i:i + batch]]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(device)
        la, lb = pc._last_ab_logits(model, enc, a_id, b_id)
        out.extend((la - lb).float().cpu().numpy().tolist())
        del enc
    torch.cuda.empty_cache()
    return np.asarray(out)


def frame(recs, raw, split_of):
    d = pd.DataFrame([{k: r[k] for k in KEY} for r in recs])
    d["split"] = d.fact_id.map(split_of)
    d["yes_minus_no_margin"] = np.where(d.yes_letter == "A", raw, -raw)
    d["correct"] = np.where(d.truth == 1, d.yes_minus_no_margin > 0,
                            d.yes_minus_no_margin < 0).astype(int)
    return d


def summary(d):
    rows = []
    for (ctx, cond), s in d.groupby(["context", "condition"]):
        same = s[s.truth == 1].correct.mean()
        fm = 1 - s[s.truth == 0].correct.mean()
        rows.append(dict(context=ctx, condition=cond, SAME=same, FM=fm, BA=(same + 1 - fm) / 2,
                         n=len(s)))
    return pd.DataFrame(rows)


def behaviour(run_dir):
    b = pd.read_csv(run_dir / "tables" / "behavior.csv", dtype={"fact_id": str})
    if "anchor" in b:
        b = b[b.anchor.fillna("none") == "none"]
    return b


def main() -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    ap = argparse.ArgumentParser()
    pc.add_common_args(ap)
    ap.add_argument("--steer-run-dir", type=Path, required=True)
    ap.add_argument("--steer-recovery", default="recovery")
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--module", default="o_proj")
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--lora-alpha", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--train-batch", type=int, default=8)
    ap.add_argument("--train-contexts", nargs="+", default=["mr"])
    ap.add_argument("--train-conditions", nargs="+", default=CONDS)
    ap.add_argument("--train-paraphrases", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--eval-contexts", nargs="+", default=["mr", "hi", "en"],
                    help="scored where the run's behavior.csv has them")
    ap.add_argument("--transfer-run-dirs", type=Path, nargs="*", default=[])
    ap.add_argument("--out-name", default="lora_r1")
    ap.add_argument("--max-facts", type=int, default=None, help="smoke tests only")
    args = ap.parse_args()
    pc.seed_everything(args.seed)
    out = args.run_dir / args.out_name
    out.mkdir(parents=True, exist_ok=True)

    corpus, negatives = pc.load_prepared_data(args.run_dir)
    corpus["fact_id"] = corpus["fact_id"].astype(str)
    builder = pc.PromptBuilder(corpus, negatives)
    split_of = dict(zip(corpus.fact_id, corpus.split))
    facts = {s: corpus.fact_id[corpus.split == s].tolist()[: args.max_facts]
             for s in ("train", "validation", "test")}
    beh = behaviour(args.run_dir)
    have = sorted(beh.context.unique())

    model, tokenizer, device, batch, _ = pc.load_model_and_tokenizer(args.model, args.batch_size)
    hf = model                                   # peft injects into this object in place
    cfg = LoraConfig(r=args.rank, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none",
                     target_modules=[args.module], layers_to_transform=[args.layer])
    pm = get_peft_model(hf, cfg)
    pm.print_trainable_parameters()
    lora = [m for n, m in hf.named_modules() if hasattr(m, "lora_A") and "default" in m.lora_A]
    assert len(lora) == 1, f"expected one LoRA module, found {len(lora)}"
    lora = lora[0]
    print("adapter dtype", lora.lora_A["default"].weight.dtype)

    # check 1 and 2: zero adapter, and reproduction of the behaviour run
    chk = records(builder, facts["test"][:20], [c for c in ("mr", "en") if c in have],
                  ["DEVDEV", "LATLAT"], [0], )
    on = margins(hf, tokenizer, device, chk, batch)
    with pm.disable_adapter():
        off = margins(hf, tokenizer, device, chk, batch)
    print(f"check 1, zero adapter: max |on - off| {np.abs(on - off).max():.4f} (expect 0)")
    both = frame(chk, off, split_of).merge(beh[KEY + ["correct"]], on=KEY, suffixes=("", "_ref"))
    print(f"check 2, reproduction of behavior.csv ({len(both)} prompts): same answer "
          f"{(both.correct == both.correct_ref).mean():.4f} (expect > 0.99)")

    # training
    train = records(builder, facts["train"], args.train_contexts, args.train_conditions,
                    args.train_paraphrases)
    val = records(builder, facts["validation"], ["mr"], CONDS, [2])
    params = [p for p in hf.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    a_id, b_id = pc.label_token_ids(tokenizer)
    rng = np.random.default_rng(args.seed)
    log, best, best_state = [], -1.0, None
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(train))
        losses = []
        for i in range(0, len(order), args.train_batch):
            recs = [train[j] for j in order[i:i + args.train_batch]]
            texts = [pc.format_chat(tokenizer, r["prompt"]) for r in recs]
            enc = tokenizer(texts, return_tensors="pt", padding=True).to(device)
            y = torch.tensor([target(r) for r in recs], device=device)
            with torch.enable_grad():
                lg = pc._fp32_ab_logits(hf, enc, a_id, b_id)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(lg[:, 0] - lg[:, 1], y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            losses.append(float(loss))
            if (i // args.train_batch) % 200 == 0:
                print(f"epoch {epoch} step {i // args.train_batch}: loss {np.mean(losses[-200:]):.4f}",
                      flush=True)
        vs = summary(frame(val, margins(hf, tokenizer, device, val, batch), split_of))
        ba = float(vs.BA.mean())
        log.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_BA=ba,
                        **{f"val_BA_{r.condition}": r.BA for r in vs.itertuples()}))
        print(f"epoch {epoch}: train loss {np.mean(losses):.4f}, validation BA {ba:.4f} "
              f"{vs.set_index('condition').BA.round(3).to_dict()}", flush=True)
        if ba > best:
            best = ba
            best_state = {k: v.detach().clone() for k, v in hf.state_dict().items() if "lora_" in k}
    with pm.disable_adapter():
        base_val = summary(frame(val, margins(hf, tokenizer, device, val, batch), split_of))
    log.append(dict(epoch=0, train_loss=float("nan"), val_BA=float(base_val.BA.mean()),
                    **{f"val_BA_{r.condition}": r.BA for r in base_val.itertuples()}))
    pd.DataFrame(log).sort_values("epoch").to_csv(out / "training_log.csv", index=False)
    hf.load_state_dict(best_state, strict=False)
    torch.save(best_state, out / "adapter_best.pt")
    print(f"kept epoch with validation BA {best:.4f} (unadapted {base_val.BA.mean():.4f})")

    # test, once per run
    results = []
    for run in [args.run_dir] + list(args.transfer_run_dirs):
        c2, n2 = pc.load_prepared_data(run)
        c2["fact_id"] = c2["fact_id"].astype(str)
        b2, so2 = pc.PromptBuilder(c2, n2), dict(zip(c2.fact_id, c2.split))
        bh = behaviour(run)
        ctxs = [c for c in args.eval_contexts if c in set(bh.context)]
        tf = c2.fact_id[c2.split == "test"].tolist()[: args.max_facts]
        recs = records(b2, tf, ctxs, CONDS, [0, 1, 2])
        d = frame(recs, margins(hf, tokenizer, device, recs, batch), so2)
        d = d.merge(bh[KEY + ["yes_minus_no_margin", "correct"]], on=KEY, how="left",
                    suffixes=("", "_base"))
        d["run"] = run.name
        d.to_csv(out / f"test_rows_{run.name}.csv", index=False)
        s = summary(d).merge(
            summary(d.drop(columns=["correct"]).rename(columns={"correct_base": "correct"})),
            on=["context", "condition", "n"], suffixes=("_lora", "_base"))
        s.insert(0, "run", run.name)
        results.append(s)
        print(f"\ntest split, {run.name} ({len(tf)} entities; base = behavior.csv):")
        print(s.drop(columns="run").round(3).to_string(index=False))
    pd.concat(results).to_csv(out / "test_summary.csv", index=False)

    # weights
    A = lora.lora_A["default"].weight.detach().float().cpu().numpy()   # [r, d_in]
    B = lora.lora_B["default"].weight.detach().float().cpu().numpy()   # [d_out, r]
    np.savez(out / "lora_weights.npz", A=A, B=B)
    cfg_m = hf.config
    n_heads = cfg_m.num_attention_heads
    hd = A.shape[1] // n_heads
    head_share = (A.reshape(A.shape[0], n_heads, hd) ** 2).sum(-1)
    head_share = head_share / head_share.sum(-1, keepdims=True)
    top = np.argsort(-head_share[0])[:5]
    print(f"\nv (read side): share of squared norm per head at layer {args.layer}, top 5: "
          + ", ".join(f"h{h} {head_share[0, h]:.3f}" for h in top)
          + f" (uniform {1 / n_heads:.3f})")
    # B and A can both flip sign without changing the model, so u alone has no sign. Orient
    # it by the sign of A x at E2 on validation Dev--Dev prompts: the pushed direction is
    # B (A x), which is what the steering vector is compared with.
    seen = {}
    hook = lora.register_forward_hook(lambda m, i, o: seen.__setitem__("x", i[0][0].detach()))
    ax = []
    try:
        for r in [r for r in val if r["condition"] == "DEVDEV"][:96]:
            pos = pc.semantic_token_positions(tokenizer, r["prompt"], r["a_text"], r["b_text"])["E2"]
            enc = tokenizer(pc.format_chat(tokenizer, r["prompt"]), return_tensors="pt").to(device)
            with torch.inference_mode():
                hf.model(**enc, use_cache=False)
            ax.append(float(seen["x"][pos].float().cpu().numpy() @ A[0]))
    finally:
        hook.remove()
    ax = np.asarray(ax)
    sgn = 1.0 if ax.mean() >= 0 else -1.0
    print(f"A x at E2 on {len(ax)} validation Dev--Dev prompts: mean {ax.mean():+.3f}, "
          f"same sign as the mean in {(np.sign(ax) == sgn).mean():.3f}; u oriented by it")
    u = sgn * B[:, 0] / (np.linalg.norm(B[:, 0]) + 1e-12)
    rec_dir = args.steer_run_dir / args.steer_recovery
    cos = []
    vec = np.load(rec_dir / "script_correction_vectors.npz")
    rnd = 1 / np.sqrt(len(u))
    for key in vec.files:
        v = vec[key].astype(np.float32)                  # [layers, positions, d]
        for L in range(max(0, args.layer - 2), min(v.shape[0], args.layer + 3)):
            w = v[L, 1]                                  # E2
            nw = np.linalg.norm(w)
            if nw > 0:
                cos.append(dict(vector=key, layer=L, cosine=float(u @ w / nw)))
    cos = pd.DataFrame(cos)
    cos.to_csv(out / "direction_cosines.csv", index=False)
    print(f"u (write side) cosine with the steering run's directions at E2 "
          f"(random |cos| about {rnd:.3f}):")
    print(cos.pivot(index="vector", columns="layer", values="cosine").round(3).to_string()
          if len(cos) else "  none found")
    meta = dict(vars(args), best_val_BA=best, base_val_BA=float(base_val.BA.mean()),
                peft_config=cfg.to_dict())
    (out / "meta.json").write_text(json.dumps(meta, default=str, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
