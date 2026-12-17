"""Does the E2 state at a given layer carry the person's identity? (plan experiment 5)

Patchscopes (Ghandeharioun et al., 2024): take a hidden state from one run and paste it
over a placeholder token in a different, neutral prompt, then let the model continue. If
the continuation names the person, the state carried the identity in a form the model can
read back.

Source states are the saved stage-02 pair states at E2 (or E1) for SAME pairs, in
Dev--Dev and Lat--Lat, plus the distractor's Lat--Lat state as a control for decoding
just any person. Each is pasted at the same layer over the placeholder "x" at the end of
an identity prompt ("A is A. B is B. ... x is"), and the model generates greedily. Scores,
each against the TARGET person and, separately, against the person the source state
belongs to (the distractor, for the distractor source):

  hit_strict    the full Latin name occurs in the generation
  hit_loose     a word of three or more letters from the Latin name, not a title
  hit_native    the full native-script name occurs (a Dev--Dev state may decode to it)

So the distractor source is both a control (how often it names the target) and a
positive check (how often it names its own person).

Expected if the entity-specific band of tab:speclayer carries identity: Lat--Lat hit rates
rise in or before layers 15--17, Dev--Dev rates are lower or later, and the distractor's
state rarely names the target person.

The identity prompt is plain text with no chat template, as in the original method; its
examples are fixed and any item whose names occur in it is skipped. The last layer is
excluded, because stage 02 stores it after the final norm.

    python 20_patchscope.py --run-dir results/qwen_mr --model qwen --contexts mr en \
        --splits test --layers 4-24
"""
from __future__ import annotations

import argparse
import re

import pandas as pd

from pipeline_common import (
    add_common_args,
    check_contexts,
    cleanup_model,
    ensure_run_dirs,
    get_layers,
    load_model_and_tokenizer,
    load_prepared_data,
    read_json,
    seed_everything,
    write_json,
)
from tacl_common import POSITIONS, load_states, parse_layers, write_rows

IDENTITY_PROMPT = ("Paris is Paris. Toyota is Toyota. Mount Everest is Mount Everest. "
                   "Amazon River is Amazon River. x is")
TITLES = {"shri", "smt", "dr", "sir", "the", "and", "von", "van", "der", "de", "la",
          "bin", "ibn", "mahatma", "pandit", "sant", "saint", "lord", "king", "queen",
          "prince", "princess", "sri", "swami", "maharaj", "ji", "nawab", "nawabzada"}


def name_words(name: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", name.lower()) if len(w) >= 3 and w not in TITLES}


def generate_with_patch(model, tokenizer, device, prompt: str, position: int, layer: int,
                        vector, max_new_tokens: int) -> str:
    """Greedy continuation with the block-`layer` output at `position` replaced.

    Each step reruns the whole sequence with the patch applied at the same position,
    which is what a key-value cache built from the patched prefill would give, without
    depending on any model's cache class (Gemma-2's differs).
    """
    import torch

    ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    block = get_layers(model)[layer]
    patch = None

    def hook(_module, _inputs, output):
        hidden = (output[0] if isinstance(output, tuple) else output).clone()
        hidden[:, position, :] = patch.to(hidden.device)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    handle = block.register_forward_hook(hook)
    new = []
    try:
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                if patch is None:
                    patch = torch.as_tensor(vector, device=ids.device,
                                            dtype=next(model.parameters()).dtype)
                logits = model(input_ids=ids, use_cache=False).logits[:, -1]
                nxt = logits.argmax(-1, keepdim=True)
                new.append(int(nxt))
                if tokenizer.eos_token_id is not None and int(nxt) == tokenizer.eos_token_id:
                    break
                ids = torch.cat([ids, nxt], dim=1)
    finally:
        handle.remove()
    return tokenizer.decode(new, skip_special_tokens=True)


def placeholder_position(tokenizer, prompt: str) -> int:
    enc = tokenizer(prompt, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    offsets = offsets.tolist() if hasattr(offsets, "tolist") else list(offsets)
    if offsets and isinstance(offsets[0][0], (list, tuple)):      # batched form
        offsets = offsets[0]
    char = prompt.rfind("x")
    hits = [i for i, (s, e) in enumerate(offsets) if s <= char < e]
    if not hits:
        raise SystemExit("placeholder 'x' not found in the tokenized identity prompt")
    return hits[-1]


def main() -> None:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--contexts", nargs="+", default=["mr", "en"])
    parser.add_argument("--splits", nargs="+", default=["test"],
                        choices=["train", "validation", "test"])
    parser.add_argument("--max-facts", type=int, default=None)
    parser.add_argument("--layers", default="4-24")
    parser.add_argument("--position", default="E2", choices=["E1", "E2"])
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--prompt", default=IDENTITY_PROMPT,
                        help="identity prompt ending in the placeholder x")
    args = parser.parse_args()
    check_contexts(args.contexts)
    seed_everything(args.seed)
    paths = ensure_run_dirs(args.run_dir)
    out_path = paths["patching"] / f"patchscope_{args.position}.csv"
    done_path = paths["patching"] / f"patchscope_{args.position}.done.json"
    if args.force:
        for p in (out_path, done_path):
            if p.exists():
                p.unlink()
    done = set(read_json(done_path).get("completed", [])) if done_path.exists() else set()

    corpus, negatives = load_prepared_data(args.run_dir)
    corpus["fact_id"] = corpus["fact_id"].astype(str)
    distractor = dict(zip(negatives["fact_id"].astype(str),
                          negatives["negative_fact_id"].astype(str)))
    facts = []
    for split in args.splits:
        ids = corpus.loc[corpus["split"] == split, "fact_id"].tolist()
        facts += ids[: args.max_facts] if args.max_facts else ids
    meta, states, index, _ = load_states(args.run_dir)
    model, tokenizer, device, _, mmeta = load_model_and_tokenizer(args.model, args.batch_size)
    layers = parse_layers(args.layers, mmeta["n_layers"] - 1)   # last layer is post-norm
    pos_idx = POSITIONS.index(args.position)
    slot = placeholder_position(tokenizer, args.prompt)
    prompt_words = name_words(args.prompt)
    by_id = corpus.set_index("fact_id")
    first = not out_path.exists()
    skipped = 0

    def scores(fact: str, text: str) -> dict:
        r = by_id.loc[fact]
        lat = [str(r["name_a_lat"]), str(r["name_b_lat"])]
        nat = [str(r["name_a_dev"]), str(r["name_b_dev"])]
        low = text.lower()
        words = set().union(*(name_words(n) for n in lat))
        return {"strict": int(any(n and n.lower() in low for n in lat)),
                "loose": int(bool(set(re.findall(r"[a-z]+", low)) & words)),
                "native": int(any(n and n in text for n in nat))}

    from tqdm.auto import tqdm
    for fid in tqdm(facts, desc="Patchscope"):
        row = by_id.loc[fid]
        names = [str(row["name_a_lat"]), str(row["name_b_lat"])]
        words = set().union(*(name_words(n) for n in names))
        if words & prompt_words:
            skipped += 1
            continue
        for ctx in args.contexts:
            key = f"{ctx}:{fid}"
            if key in done:
                continue
            sources = {"DEVDEV": index.get((fid, ctx, "DEVDEV", 1)),
                       "LATLAT": index.get((fid, ctx, "LATLAT", 1)),
                       "distractor_LATLAT": index.get((distractor.get(fid), ctx, "LATLAT", 1))}
            rows = []
            for layer in layers:
                for source, srow in sources.items():
                    if srow is None:
                        continue
                    vec = states[srow, layer, pos_idx]
                    text = generate_with_patch(model, tokenizer, device, args.prompt, slot,
                                               layer, vec, args.max_new_tokens)
                    owner = distractor[fid] if source == "distractor_LATLAT" else fid
                    tgt, own = scores(fid, text), scores(owner, text)
                    rows.append(dict(
                        fact_id=fid, context=ctx, split=row["split"], layer=layer,
                        source=source, source_fact_id=owner, generation=text.strip(),
                        hit_strict=tgt["strict"], hit_loose=tgt["loose"],
                        hit_native=tgt["native"], own_hit_strict=own["strict"],
                        own_hit_loose=own["loose"], own_hit_native=own["native"]))
            write_rows(out_path, rows, first)
            first = False
            done.add(key)
            write_json(done_path, {"completed": sorted(done)})
    if skipped:
        print(f"skipped {skipped} facts whose names occur in the identity prompt")
    cleanup_model(model)
    if out_path.exists():
        res = pd.read_csv(out_path)
        for col in ("hit_loose", "own_hit_loose"):
            print(f"{col} by source and layer:")
            print(res.groupby(["context", "source", "layer"])[col].mean()
                     .unstack("layer").round(2).to_string())
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
