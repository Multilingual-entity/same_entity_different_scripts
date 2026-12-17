"""Rank-1 activation adapter: one trained vector added to the hidden state, placed exactly
where the paper's steering vector goes. Does gradient descent find the same direction?

The steering vector (stage 07/17) is added to the block output at the second entity's
closing token (E2) in Dev--Dev prompts. Here one vector a (float32, starts at 0) is added
at the same place, block output of --layer at E2, and trained instead of derived:

  train     Marathi train split, Dev--Dev only, both answers (SAME and DIFFERENT, so a
            plain push towards "yes" is penalised), paraphrases 0 1, both letters;
            logistic loss on the float32 A-minus-B margin
  select    epoch with the best validation balanced accuracy (Dev--Dev, mr, paraphrase 2)
  test      once: Dev--Dev with the vector, and the Lat--Lat control (the same vector
            added in Lat--Lat; a general push towards SAME raises it too), on the Marathi
            run's test split and each --transfer-run-dirs run's; unadapted margins from
            tables/behavior.csv
  direction cosine of a with every steering direction at the same layer and E2 (signed:
            a has a sign, unlike a LoRA's B)

Checks: with a = 0 the margins must equal the unhooked margins exactly, and must reproduce
behavior.csv (same answer > 0.99).

    python -X utf8 31_rank1_adapter.py --run-dir results/qwen_mr --model qwen \
        --steer-run-dir results/qwen_mr_sens --layer 16 \
        --transfer-run-dirs results/global_qwen --out-name adapter_r1_L16
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

import pipeline_common as pc

_spec = importlib.util.spec_from_file_location(
    "lora30", Path(__file__).resolve().parent / "30_rank1_lora.py")
L30 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L30)
KEY, records, frame, summary, behaviour, target = (L30.KEY, L30.records, L30.frame,
                                                   L30.summary, L30.behaviour, L30.target)


class Adapter:
    """Adds vec at one token per row (E2) of one block's output while active."""

    def __init__(self, layer_module, vec):
        self.vec, self.pos = vec, None
        self.h = layer_module.register_forward_hook(self.hook)

    def hook(self, module, inputs, output):
        if self.pos is None:
            return output
        hs = output[0] if isinstance(output, tuple) else output
        mask = hs.new_zeros(hs.shape[0], hs.shape[1], 1)
        mask[list(range(hs.shape[0])), list(self.pos), 0] = 1
        hs = hs + mask * self.vec.to(hs.dtype)
        return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs


def encode(tokenizer, device, recs):
    """Left-padded batch and each row's E2 index in the padded batch."""
    texts = [pc.format_chat(tokenizer, r["prompt"]) for r in recs]
    enc = tokenizer(texts, return_tensors="pt", padding=True).to(device)
    width = enc["input_ids"].shape[1]
    lens = enc["attention_mask"].sum(1).tolist()
    pos = [width - int(n) + pc.semantic_token_positions(tokenizer, r["prompt"], r["a_text"],
                                                         r["b_text"])["E2"]
           for r, n in zip(recs, lens)]
    return enc, pos


def margins(model, tokenizer, device, recs, batch, ad, use):
    import torch
    a_id, b_id = pc.label_token_ids(tokenizer)
    out = []
    for i in range(0, len(recs), batch):
        enc, pos = encode(tokenizer, device, recs[i:i + batch])
        ad.pos = pos if use else None
        la, lb = pc._last_ab_logits(model, enc, a_id, b_id)
        out.extend((la - lb).float().cpu().numpy().tolist())
    ad.pos = None
    torch.cuda.empty_cache()
    return np.asarray(out)


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    pc.add_common_args(ap)
    ap.add_argument("--steer-run-dir", type=Path, required=True)
    ap.add_argument("--steer-recovery", default="recovery")
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--train-batch", type=int, default=8)
    ap.add_argument("--train-paraphrases", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--eval-contexts", nargs="+", default=["mr", "hi", "en"])
    ap.add_argument("--transfer-run-dirs", type=Path, nargs="*", default=[])
    ap.add_argument("--out-name", default="adapter_r1")
    ap.add_argument("--max-facts", type=int, default=None, help="smoke tests only")
    args = ap.parse_args()
    pc.seed_everything(args.seed)
    torch.manual_seed(args.seed)
    out = args.run_dir / args.out_name
    out.mkdir(parents=True, exist_ok=True)

    corpus, negatives = pc.load_prepared_data(args.run_dir)
    corpus["fact_id"] = corpus["fact_id"].astype(str)
    builder = pc.PromptBuilder(corpus, negatives)
    split_of = dict(zip(corpus.fact_id, corpus.split))
    facts = {s: corpus.fact_id[corpus.split == s].tolist()[: args.max_facts]
             for s in ("train", "validation", "test")}
    beh = behaviour(args.run_dir)
    have = set(beh.context)

    model, tokenizer, device, batch, _ = pc.load_model_and_tokenizer(args.model, args.batch_size)
    for p in model.parameters():
        p.requires_grad_(False)
    d = model.config.hidden_size
    vec = torch.zeros(d, device=device, dtype=torch.float32, requires_grad=True)
    ad = Adapter(pc.get_layers(model)[args.layer], vec)

    chk = records(builder, facts["test"][:20], [c for c in ("mr", "en") if c in have],
                  ["DEVDEV", "LATLAT"], [0])
    on = margins(model, tokenizer, device, chk, batch, ad, True)
    off = margins(model, tokenizer, device, chk, batch, ad, False)
    print(f"check 1, zero vector: max |on - off| {np.abs(on - off).max():.4f} (expect 0)")
    both = frame(chk, off, split_of).merge(beh[KEY + ["correct"]], on=KEY, suffixes=("", "_ref"))
    print(f"check 2, reproduction of behavior.csv ({len(both)} prompts): same answer "
          f"{(both.correct == both.correct_ref).mean():.4f} (expect > 0.99)")

    train = records(builder, facts["train"], ["mr"], ["DEVDEV"], args.train_paraphrases)
    val = records(builder, facts["validation"], ["mr"], ["DEVDEV"], [2])
    opt = torch.optim.Adam([vec], lr=args.lr)
    a_id, b_id = pc.label_token_ids(tokenizer)
    rng = np.random.default_rng(args.seed)
    base_val = summary(frame(val, margins(model, tokenizer, device, val, batch, ad, False),
                             split_of))
    log = [dict(epoch=0, train_loss=float("nan"), val_BA=float(base_val.BA.mean()), norm=0.0)]
    best, best_vec = float(base_val.BA.mean()), vec.detach().clone() * 0
    print(f"validation BA without the vector {best:.4f}")
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(train))
        losses = []
        for i in range(0, len(order), args.train_batch):
            recs = [train[j] for j in order[i:i + args.train_batch]]
            enc, pos = encode(tokenizer, device, recs)
            y = torch.tensor([target(r) for r in recs], device=device)
            ad.pos = pos
            with torch.enable_grad():
                lg = pc._fp32_ab_logits(model, enc, a_id, b_id)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(lg[:, 0] - lg[:, 1], y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            ad.pos = None
            losses.append(float(loss.detach()))
        vs = summary(frame(val, margins(model, tokenizer, device, val, batch, ad, True), split_of))
        ba = float(vs.BA.mean())
        nrm = float(vec.detach().norm())
        log.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_BA=ba, norm=nrm,
                        val_SAME=float(vs.SAME.mean()), val_FM=float(vs.FM.mean())))
        print(f"epoch {epoch}: train loss {np.mean(losses):.4f}, validation BA {ba:.4f} "
              f"(SAME {vs.SAME.mean():.3f}, FM {vs.FM.mean():.3f}), |a| {nrm:.2f}", flush=True)
        if ba > best:
            best, best_vec = ba, vec.detach().clone()
    pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
    with torch.no_grad():
        vec.copy_(best_vec)
    np.save(out / "adapter_vector.npy", best_vec.cpu().numpy())
    print(f"kept validation BA {best:.4f} (|a| {float(best_vec.norm()):.2f}); "
          f"without the vector {float(base_val.BA.mean()):.4f}")

    results = []
    for run in [args.run_dir] + list(args.transfer_run_dirs):
        c2, n2 = pc.load_prepared_data(run)
        c2["fact_id"] = c2["fact_id"].astype(str)
        b2, so2 = pc.PromptBuilder(c2, n2), dict(zip(c2.fact_id, c2.split))
        bh = behaviour(run)
        ctxs = [c for c in args.eval_contexts if c in set(bh.context)]
        tf = c2.fact_id[c2.split == "test"].tolist()[: args.max_facts]
        recs = records(b2, tf, ctxs, ["DEVDEV", "LATLAT"], [0, 1, 2])
        dd = frame(recs, margins(model, tokenizer, device, recs, batch, ad, True), so2)
        dd = dd.merge(bh[KEY + ["yes_minus_no_margin", "correct"]], on=KEY, how="left",
                      suffixes=("", "_base"))
        dd["run"] = run.name
        dd.to_csv(out / f"test_rows_{run.name}.csv", index=False)
        s = summary(dd).merge(
            summary(dd.drop(columns=["correct"]).rename(columns={"correct_base": "correct"})),
            on=["context", "condition", "n"], suffixes=("_adapter", "_base"))
        s.insert(0, "run", run.name)
        results.append(s)
        print(f"\ntest split, {run.name} ({len(tf)} entities; LATLAT = control):")
        print(s.drop(columns="run").round(3).to_string(index=False))
    pd.concat(results).to_csv(out / "test_summary.csv", index=False)

    a = best_vec.cpu().numpy()
    na = np.linalg.norm(a)
    cos = []
    vecs = np.load(args.steer_run_dir / args.steer_recovery / "script_correction_vectors.npz")
    for key in vecs.files:
        v = vecs[key].astype(np.float32)
        for L in range(max(0, args.layer - 2), min(v.shape[0], args.layer + 3)):
            w = v[L, 1]
            if na > 0 and np.linalg.norm(w) > 0:
                cos.append(dict(vector=key, layer=L, cosine=float(a @ w / na / np.linalg.norm(w))))
    cos = pd.DataFrame(cos)
    cos.to_csv(out / "direction_cosines.csv", index=False)
    print(f"\ncosine of a with the steering directions at E2 (signed; random about "
          f"{1 / np.sqrt(d):.3f}):")
    print(cos.pivot(index="vector", columns="layer", values="cosine").round(3).to_string()
          if len(cos) else "  none (a = 0 kept?)")
    (out / "meta.json").write_text(json.dumps(dict(vars(args), best_val_BA=best,
                                                   base_val_BA=float(base_val.BA.mean())),
                                              default=str, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
