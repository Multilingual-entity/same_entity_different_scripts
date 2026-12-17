"""Where does each model form its yes/no answer, and where do the scripts part? (decision lens)

From saved block-output states (stage 02), at the readout position and each layer, the state
is passed through the model's own final RMSNorm and the two answer-token unembedding rows, in
float32 on the CPU:

    lens(l) = (W_A - W_B) . norm(h_l)        A = yes, B = no (paraphrase 0, key A)

At the last layer this is the model's own margin (checked against the recorded margin). For
each run, prompt language and condition (Dev--Dev, Lat--Lat) it reports by relative depth:
  SAME and DIFFERENT mean lens margin
  separation: AUROC of SAME vs DIFFERENT lens margins (entity level)
  script gap: Lat--Lat minus Dev--Dev mean SAME lens margin
so the two models can be compared at matched depth: where SAME pairs turn towards "yes", and
whether native script lags.

Only the final norm weight and the unembedding matrix are read from the model's safetensors
(no GPU, no full model load).

    python analysis/decision_lens.py --results results --runs qwen_mr qwen3_mr --models qwen qwen3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
READOUT = 3
DEPTHS = (0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def auc(p, n) -> float:
    r = pd.Series(np.r_[p, n]).rank().to_numpy()
    return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def readout_weights(model_key: str):
    """(norm weight, eps, W_A - W_B, gemma_style) from the model's safetensors, float32."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "pipeline")]
    import pipeline_common as pc

    spec = pc.MODEL_SPECS[model_key]
    path = Path(snapshot_download(spec.model_id, revision=spec.revision,
                                  allow_patterns=["*.json", "*.safetensors"]))
    cfg = json.loads((path / "config.json").read_text())
    idx = path / "model.safetensors.index.json"
    where = json.loads(idx.read_text())["weight_map"] if idx.exists() else None

    def tensor(name):
        f = where[name] if where else "model.safetensors"
        with safe_open(str(path / f), framework="pt") as h:
            return h.get_tensor(name).float()

    head = "lm_head.weight" if (where is None or "lm_head.weight" in where) else "model.embed_tokens.weight"
    if cfg.get("tie_word_embeddings") and where is not None and "lm_head.weight" not in where:
        head = "model.embed_tokens.weight"
    tok = pc.load_tokenizer_only(model_key)
    a, b = pc.label_token_ids(tok)
    w = tensor(head)
    diff = (w[a] - w[b]).numpy()
    norm = tensor("model.norm.weight").numpy()
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    return norm, eps, diff, "gemma" in cfg.get("model_type", "")


def lens(h: np.ndarray, norm, eps, diff, gemma: bool) -> np.ndarray:
    """h: [..., d] float32 -> lens margins [...]."""
    w = (1.0 + norm) if gemma else norm
    hn = h / np.sqrt((h * h).mean(-1, keepdims=True) + eps) * w
    return hn @ diff


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--contexts", nargs="+", default=["mr", "en"])
    args = ap.parse_args()
    rows = []
    for run, key in zip(args.runs, args.models):
        meta = pd.read_csv(args.results / run / "states" / "pair_state_metadata.csv",
                           dtype={"fact_id": str})
        states = np.load(args.results / run / "states" / "pair_states.npy", mmap_mode="r")
        n_layers = states.shape[1]
        norm, eps, diff, gemma = readout_weights(key)
        sel = meta[meta.condition.isin(["DEVDEV", "LATLAT"]) & meta.context.isin(args.contexts)]
        idx = sel.state_row.to_numpy()
        order = np.argsort(idx)
        h = np.asarray(states[idx[order], :, READOUT], dtype=np.float32)
        lm = np.empty((len(idx), n_layers), dtype=np.float32)
        lm[order] = lens(h, norm, eps, diff, gemma)
        del h
        sel = sel.assign(**{f"L{l}": lm[:, l] for l in range(n_layers)})
        last = sel[f"L{n_layers - 1}"].to_numpy()
        r = np.corrcoef(last, sel.yes_minus_no_margin.to_numpy())[0, 1]
        err = np.abs(last - sel.yes_minus_no_margin.to_numpy()).mean()
        print(f"\n===== {run} ({key}), {n_layers} layers: last-layer lens vs recorded margin r={r:.4f}, "
              f"mean |diff| {err:.3f} =====")
        for ctx in args.contexts:
            print(f"  {ctx} prompts      depth: " + " ".join(f"{d:>6.2f}" for d in DEPTHS))
            stats = {}
            for cond in ("DEVDEV", "LATLAT"):
                g = sel[(sel.context == ctx) & (sel.condition == cond)]
                for d in DEPTHS:
                    l = round(d * (n_layers - 1))
                    p = g[g.truth == 1].groupby("fact_id")[f"L{l}"].mean()
                    n = g[g.truth == 0].groupby("fact_id")[f"L{l}"].mean()
                    stats[(cond, d)] = (p.mean(), n.mean(), auc(p.values, n.values))
                    rows.append(dict(run=run, model=key, context=ctx, condition=cond, depth=d, layer=l,
                                     same=p.mean(), different=n.mean(), auroc=auc(p.values, n.values)))
                print(f"    {cond} SAME      " + " ".join(f"{stats[(cond, d)][0]:>+6.2f}" for d in DEPTHS))
                print(f"    {cond} DIFFERENT " + " ".join(f"{stats[(cond, d)][1]:>+6.2f}" for d in DEPTHS))
                print(f"    {cond} AUROC     " + " ".join(f"{stats[(cond, d)][2]:>6.3f}" for d in DEPTHS))
            print("    script gap, SAME (Lat - Dev) " + " ".join(
                f"{stats[('LATLAT', d)][0] - stats[('DEVDEV', d)][0]:>+6.2f}" for d in DEPTHS))
    out = args.results / "decision_lens.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
