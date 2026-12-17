"""Where in the network is the yes/no decision pushed towards SAME or DIFFERENT?

Direct logit attribution of the answer margin at the readout position. The residual
stream at the last layer is the embedding plus everything each attention block and each
MLP block wrote into it. With the final norm's scale held at its actual value, the
yes-minus-no logit difference is a sum of one term per component:

    margin = sum_c  r * <write_c, gain * (W_U[yes] - W_U[no])>

where r is the final RMSNorm's 1/rms for this prompt and gain is the norm's weight. The
decomposition is exact up to bfloat16 rounding; every row records the reconstruction
error against the margin the model actually produced, and the run prints the worst one.

Why this experiment. A constant added to the margin recovers 87 percent of the Marathi
gap to the probe (tab:calvsprobe). A constant is a property of the whole model. This
stage asks which components the script-dependent part of the margin comes from, and
whether it is a shift common to SAME and DIFFERENT pairs (a criterion shift) or a change
in how differently they are treated (evidence). analysis/logit_attribution_summary.py
does that split; this stage only measures.

What is written, under <run-dir>/attribution/:

  contributions.npy          float32 [n_prompts, 1 + 2 * n_layers]; component order is
                             embed, attn_0, mlp_0, attn_1, mlp_1, ...
  contributions_meta.csv     one row per prompt: the prompt keys, split, the model's
                             actual semantic margin, the reconstructed margin and the
                             reconstruction error
  components.json            the component names, in column order
  progress.json              resume point

Signs follow the paper's convention: the margin is semantic yes minus no, so positive
means the model leans towards SAME whichever letter means yes in that prompt.

Notes on architecture. Qwen2 and Llama add the attention output to the residual stream
directly. Gemma-2 applies post_attention_layernorm to it first, and its
post_attention_layernorm is that sandwich norm, whereas in Qwen and Llama the module of
the same name is the pre-MLP norm. The two are told apart by whether the block also has a
pre_feedforward_layernorm. The MLP write is taken as the block's total change minus the
attention write, so the per-layer terms telescope exactly to the final residual. Gemma-2
also soft-caps its logits; the attribution is of the pre-cap margin, which is computed
from the final hidden state with the model's own norm module, and the capped margin the
model actually answers with is stored beside it.

    python 16_logit_attribution.py --run-dir results/qwen_mr --model qwen --contexts mr en
    python 16_logit_attribution.py --run-dir results/qwen_ml --model qwen --contexts ml en

Use the same --contexts the behavioural stage used. Stage 01's prompts are rebuilt with
the same builder, so every row joins behavior.csv on (fact_id, context, condition,
truth, paraphrase_id, yes_letter); --compare-behaviour checks that join.
"""

from __future__ import annotations

import argparse
import gc

import numpy as np
import pandas as pd

from pipeline_common import (
    CONDITIONS,
    MAX_LENGTH,
    add_common_args,
    build_prompt_frame,
    check_contexts,
    cleanup_model,
    ensure_run_dirs,
    format_chat,
    get_layers,
    label_token_ids,
    load_model_and_tokenizer,
    load_prepared_data,
    read_json,
    seed_everything,
    write_json,
)

KEYS = ["fact_id", "context", "condition", "truth", "paraphrase_id", "yes_letter"]


def component_names(n_layers: int) -> list[str]:
    names = ["embed"]
    for layer in range(n_layers):
        names += [f"attn_{layer}", f"mlp_{layer}"]
    return names


def final_norm_parts(model):
    """The final norm module, its effective gain vector and its epsilon."""
    import torch

    norm = model.model.norm
    weight = norm.weight.detach().float()
    # Gemma's RMSNorm multiplies by (1 + weight); Qwen2 and Llama multiply by weight.
    gain = weight + 1.0 if "gemma" in type(norm).__name__.lower() else weight
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
    return norm, gain.to(torch.float32), float(eps)


def softcap_of(model) -> float | None:
    cap = getattr(model.config, "final_logit_softcapping", None)
    return float(cap) if cap else None


def attribute_batch(model, tokenizer, device, prompts: list[str], yes_is_a: np.ndarray,
                    direction, eps: float, cap: float | None,
                    a_id: int, b_id: int):
    """Per-component semantic margin contributions at the last token, for one batch."""
    import torch

    layers = get_layers(model)
    n_layers = len(layers)
    sandwich = hasattr(layers[0], "pre_feedforward_layernorm")
    store = {"out": {}, "attn": {}}
    embed = {}
    handles = []

    def pre_hook(_module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        embed["h"] = hidden[:, -1].detach().float()

    def out_hook(layer):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            store["out"][layer] = hidden[:, -1].detach().float()
            if layer == n_layers - 1:
                store["last_raw"] = hidden[:, -1].detach()
        return hook

    def attn_hook(layer, block):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            last = hidden[:, -1]
            if sandwich:
                last = block.post_attention_layernorm(last)
            store["attn"][layer] = last.detach().float()
        return hook

    handles.append(layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True))
    for layer, block in enumerate(layers):
        handles.append(block.register_forward_hook(out_hook(layer)))
        handles.append(block.self_attn.register_forward_hook(attn_hook(layer, block)))

    texts = [format_chat(tokenizer, p) for p in prompts]
    encoded = tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                        max_length=MAX_LENGTH).to(device)
    try:
        with torch.inference_mode():
            logits = model(**encoded, use_cache=False).logits[:, -1, :].float()
    finally:
        for handle in handles:
            handle.remove()

    writes = [embed["h"]]
    previous = embed["h"]
    for layer in range(n_layers):
        attn = store["attn"][layer]
        delta = store["out"][layer] - previous
        writes += [attn, delta - attn]
        previous = store["out"][layer]
    final = previous                                            # pre-norm residual
    inv_rms = torch.rsqrt(final.pow(2).mean(dim=-1, keepdim=True) + eps)   # [B, 1]
    stacked = torch.stack(writes, dim=1)                        # [B, C, d]
    contributions = (stacked @ direction.to(stacked.device)) * inv_rms   # [B, C], A-minus-B
    sign = torch.as_tensor(np.where(yes_is_a, 1.0, -1.0), device=contributions.device,
                           dtype=torch.float32)[:, None]
    contributions = contributions * sign

    capped = (logits[:, a_id] - logits[:, b_id])
    # The pre-cap margin, computed independently of the attribution: the model's own
    # final norm module applied to the last block's output, then the two unembedding
    # rows. Inverting the soft-cap with atanh instead loses everything once the logits
    # approach the cap. For an uncapped model this equals the logit difference.
    with torch.inference_mode():
        normed = model.model.norm(store["last_raw"]).float()
        unembed = model.get_output_embeddings().weight
        pre = normed @ (unembed[a_id].float() - unembed[b_id].float()).to(normed.device)
    actual_pre = (pre * sign[:, 0]).cpu().numpy()
    actual_capped = (capped * sign[:, 0]).cpu().numpy()
    out = contributions.cpu().numpy().astype(np.float32)
    del encoded, logits, stacked, writes
    return out, actual_pre, actual_capped


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--contexts", nargs="+", default=["mr", "en"],
                        help="prompt languages; use the ones stage 01 used")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS),
                        choices=list(CONDITIONS))
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"],
                        choices=["train", "validation", "test"])
    parser.add_argument("--paraphrases", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max-facts", type=int, default=None,
                        help="first N facts of each split, for a smoke test")
    parser.add_argument("--compare-behaviour", action="store_true",
                        help="join tables/behavior.csv and report how closely the margins "
                             "measured here match the behavioural run")
    args = parser.parse_args()
    check_contexts(args.contexts)
    seed_everything(args.seed)

    paths = ensure_run_dirs(args.run_dir)
    out_dir = args.run_dir / "attribution"
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus, negatives = load_prepared_data(args.run_dir)
    corpus["fact_id"] = corpus["fact_id"].astype(str)
    keep = []
    for split in args.splits:
        ids = corpus.loc[corpus["split"] == split, "fact_id"].tolist()
        keep += ids[: args.max_facts] if args.max_facts else ids
    prompts = build_prompt_frame(
        corpus, negatives, contexts=tuple(args.contexts),
        conditions=tuple(args.conditions), truths=(1, 0),
        paraphrases=tuple(args.paraphrases), yes_letters=("A", "B"),
    )
    prompts = prompts.loc[prompts["fact_id"].isin(set(keep))].reset_index(drop=True)
    print(f"{len(prompts)} prompts over {prompts.fact_id.nunique()} facts, "
          f"splits {args.splits}, contexts {args.contexts}")

    model, tokenizer, device, batch_size, metadata = load_model_and_tokenizer(
        args.model, args.batch_size)
    n_layers = metadata["n_layers"]
    names = component_names(n_layers)
    a_id, b_id = label_token_ids(tokenizer)
    _, gain, eps = final_norm_parts(model)
    cap = softcap_of(model)
    unembed = model.get_output_embeddings().weight.detach()
    direction = ((unembed[a_id].float() - unembed[b_id].float()) * gain.to(unembed.device))
    direction = direction.to(device)
    if cap is not None:
        print(f"logit soft-cap {cap}: attributing the pre-cap margin")

    contrib_path = out_dir / "contributions.npy"
    progress_path = out_dir / "progress.json"
    meta_path = out_dir / "contributions_meta.csv"
    shape = (len(prompts), len(names))
    start = 0
    if args.force:
        for p in (contrib_path, progress_path, meta_path):
            if p.exists():
                p.unlink()
    if contrib_path.exists() and progress_path.exists():
        contrib = np.lib.format.open_memmap(contrib_path, mode="r+")
        if contrib.shape != shape:
            raise SystemExit(f"existing {contrib_path.name} has shape {contrib.shape}, "
                             f"this run needs {shape}; pass --force to start again")
        start = int(read_json(progress_path)["next_row"])
        print(f"resuming at row {start}")
    else:
        contrib = np.lib.format.open_memmap(contrib_path, mode="w+", dtype=np.float32,
                                            shape=shape)
        write_json(progress_path, {"next_row": 0, "shape": list(shape)})
    write_json(out_dir / "components.json", {"components": names, "model": metadata})

    actual_pre = np.full(len(prompts), np.nan, dtype=np.float32)
    actual_cap = np.full(len(prompts), np.nan, dtype=np.float32)
    partial = out_dir / "actual_margins.partial.npz"
    if start and partial.exists():
        with np.load(partial) as saved:
            actual_pre[:start] = saved["pre"][:start]
            actual_cap[:start] = saved["cap"][:start]

    from tqdm.auto import tqdm
    for lo in tqdm(range(start, len(prompts), batch_size), desc="Logit attribution"):
        chunk = prompts.iloc[lo: lo + batch_size]
        out, pre, capped = attribute_batch(
            model, tokenizer, device, chunk["prompt"].tolist(),
            chunk["yes_letter"].to_numpy() == "A", direction, eps, cap, a_id, b_id)
        contrib[lo: lo + len(chunk)] = out
        actual_pre[lo: lo + len(chunk)] = pre
        actual_cap[lo: lo + len(chunk)] = capped
        contrib.flush()
        np.savez(partial, pre=actual_pre, cap=actual_cap)
        write_json(progress_path, {"next_row": lo + len(chunk), "shape": list(shape)})
        gc.collect()

    contrib.flush()
    del contrib
    contrib = np.load(contrib_path, mmap_mode="r")
    total = np.asarray(contrib).sum(axis=1)
    meta = prompts[KEYS + ["split"]].copy()
    meta["margin_actual"] = actual_pre
    meta["margin_actual_capped"] = actual_cap
    meta["margin_reconstructed"] = total
    meta["reconstruction_error"] = total - actual_pre
    meta.to_csv(meta_path, index=False)
    err = np.abs(meta["reconstruction_error"].to_numpy())
    print(f"reconstruction error |sum of components - actual margin|: "
          f"median {np.median(err):.4f}, 99th pct {np.quantile(err, 0.99):.4f}, "
          f"max {err.max():.4f} (margin sd {np.std(actual_pre):.3f})")
    if np.quantile(err, 0.99) > 0.05 * float(np.std(actual_pre)):
        print("WARNING: the 99th-percentile reconstruction error exceeds 5 percent of the "
              "margin's standard deviation; check the norm and architecture handling "
              "before using these numbers")

    if args.compare_behaviour:
        beh_path = paths["tables"] / "behavior.csv"
        if not beh_path.exists():
            print(f"no {beh_path}; skipping the comparison")
        else:
            beh = pd.read_csv(beh_path, dtype={"fact_id": str})
            joined = meta.merge(beh[KEYS + ["yes_minus_no_margin"]], on=KEYS, how="left")
            missing = int(joined["yes_minus_no_margin"].isna().sum())
            diff = (joined["margin_actual_capped"] - joined["yes_minus_no_margin"]).abs()
            print(f"behaviour join: {missing} rows unmatched; |margin here - behavior.csv| "
                  f"median {diff.median():.4f}, max {diff.max():.4f}. Differences of up "
                  f"to about 1.5 are the batch-shape sensitivity reported in app:surface")
    cleanup_model(model)
    if partial.exists():
        partial.unlink()
    print(f"wrote {contrib_path} and {meta_path}")


if __name__ == "__main__":
    main()
