"""Do a model's native-script name states sit close to its Latin-script ones? (cross-script alignment)

Qwen3-8B closes most of Qwen2.5-7B's script gap, mostly by placing the decision cutoff better,
and leaves a small separation gap. This asks whether its internal states also changed: for each
same-person item, is the Dev--Dev state at a name position closest to the Lat--Lat state of the
SAME person, among the Lat--Lat states of every item?

For each run, prompt language, position (E1, E2) and layer, on the SAME prompts (truth 1):
  X = Dev--Dev states, Y = Lat--Lat states, one row per item in the same order
  each centred on its own condition mean (removes the script-wide offset), then cosine
  rank of item i's own Lat--Lat state among all n candidates for X_i
  top-1   share of items whose own Lat--Lat state is the nearest
  MRR     mean reciprocal rank (1 = always nearest; chance about ln(n)/n)
Retrieval is rank based, so models of different width compare directly; layers are compared
at matched relative depth (layer / (n_layers - 1)). The difference between two runs is a paired
bootstrap over items of the per-item reciprocal rank at each model's best layer and at matched
depths.

    python analysis/state_alignment.py --results results --runs qwen_mr qwen3_mr mistral24_either
    python analysis/state_alignment.py --self-test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
POSITIONS = ["E1", "E2", "Q", "READOUT"]
SEED, DRAWS = 20260813, 2000
DEPTHS = (0.25, 0.4, 0.5, 0.6, 0.75, 1.0)


def reciprocal_ranks(x: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None) -> np.ndarray:
    """x, y: [n, d], row i of each is the same item. Reciprocal rank of y_i among all y for x_i,
    or, with groups, only among the y whose group equals y_i's (length-matched candidates)."""
    x = x - x.mean(0)
    y = y - y.mean(0)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-8
    s = x @ y.T
    own = np.diag(s)
    beats = s > own[:, None]
    if groups is not None:
        beats &= groups[None, :] == groups[:, None]
    rank = 1 + beats.sum(1)
    return 1.0 / rank


def chance_rr(groups: np.ndarray) -> np.ndarray:
    """Expected reciprocal rank of a random order within each item's candidate set."""
    sizes = pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy()
    return np.array([np.mean(1.0 / np.arange(1, k + 1)) for k in sizes])


def load(run_dir: Path):
    meta = pd.read_csv(run_dir / "states" / "pair_state_metadata.csv", dtype={"fact_id": str})
    states = np.load(run_dir / "states" / "pair_states.npy", mmap_mode="r")
    return meta, states


def rr_by_layer(meta, states, ctx: str, pos: str, lengths: pd.Series | None = None):
    """Per-item reciprocal ranks [layers, n] on SAME prompts, and the item order. With lengths
    (Lat--Lat token position of `pos`, by fact_id), candidates share the own item's position."""
    m = meta[(meta.context == ctx) & (meta.truth == 1)]
    dd = m[m.condition == "DEVDEV"].set_index("fact_id").state_row
    ll = m[m.condition == "LATLAT"].set_index("fact_id").state_row
    ids = sorted(dd.index.intersection(ll.index))
    p = POSITIONS.index(pos)
    xs = np.asarray(states[np.sort(dd.loc[ids].to_numpy())], dtype=np.float32)
    order_x = np.argsort(np.argsort(dd.loc[ids].to_numpy()))
    xs = xs[order_x][:, :, p]
    ys = np.asarray(states[np.sort(ll.loc[ids].to_numpy())], dtype=np.float32)
    order_y = np.argsort(np.argsort(ll.loc[ids].to_numpy()))
    ys = ys[order_y][:, :, p]
    groups = None if lengths is None else pd.factorize(lengths.loc[ids])[0]
    out = np.stack([reciprocal_ranks(xs[:, l], ys[:, l], groups) for l in range(xs.shape[1])])
    return out, ids, (None if groups is None else chance_rr(groups))


def latlat_positions(meta, model_key: str, ctx: str, pos: str) -> pd.Series:
    """Token index of `pos` in each Lat--Lat SAME prompt (needs the model's tokenizer, CPU)."""
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "pipeline")]   # server layout, then this repo's
    import pipeline_common as pc
    tok = pc.load_tokenizer_only(model_key)
    m = meta[(meta.context == ctx) & (meta.truth == 1) & (meta.condition == "LATLAT")]
    from tacl_common import name_token_spans
    out = {}
    for r in m.itertuples():
        sp = name_token_spans(tok, r.prompt, r.a_text, r.b_text)
        q = pc.semantic_token_positions(tok, r.prompt, r.a_text, r.b_text)[pos]
        # candidates must match on the position and on both names' token lengths, so neither
        # where the name sits nor how many tokens each name has can identify the person
        out[r.fact_id] = f"{q}|{len(sp['E1'])}|{len(sp['E2'])}"
    return pd.Series(out)


def boot_diff(a: np.ndarray, b: np.ndarray, key: str) -> tuple[float, float, float]:
    rng = np.random.default_rng(SEED + sum(map(ord, key)))
    d = a - b
    draws = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(DRAWS)]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)


def self_test() -> None:
    rng = np.random.default_rng(0)
    n, d = 200, 64
    person = rng.normal(size=(n, d))
    x = person + 0.3 * rng.normal(size=(n, d)) + 5.0          # big script offset
    y = person + 0.3 * rng.normal(size=(n, d)) - 5.0
    rr = reciprocal_ranks(x, y)
    assert rr.mean() > 0.95, rr.mean()
    rr0 = reciprocal_ranks(rng.normal(size=(n, d)), rng.normal(size=(n, d)))
    assert rr0.mean() < 0.1, rr0.mean()
    # row order: a permuted state file must give the same per-item result
    meta = pd.DataFrame(dict(fact_id=[f"f{i}" for i in range(n)] * 2,
                             context="mr", truth=1,
                             condition=["DEVDEV"] * n + ["LATLAT"] * n))
    perm = rng.permutation(2 * n)
    meta["state_row"] = perm
    st = np.zeros((2 * n, 1, 4, d), dtype=np.float32)
    st[perm[:n], 0, 1] = x
    st[perm[n:], 0, 1] = y
    rr2, ids, _ = rr_by_layer(meta, st, "mr", "E2")
    want = reciprocal_ranks(x, y)[np.argsort([f"f{i}" for i in range(n)])]
    assert np.allclose(rr2[0], want), "row ordering is wrong"
    g = np.arange(n) % 5
    rrg = reciprocal_ranks(rng.normal(size=(n, d)), rng.normal(size=(n, d)), g)
    assert abs(rrg.mean() - chance_rr(g).mean()) < 0.05, (rrg.mean(), chance_rr(g).mean())
    print("self-test passed: aligned MRR %.3f, random MRR %.3f, permuted rows ok, grouped chance ok"
          % (rr.mean(), rr0.mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path)
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--contexts", nargs="+", default=["mr", "en"])
    ap.add_argument("--positions", nargs="+", default=["E2", "E1"])
    ap.add_argument("--models", nargs="+", default=None,
                    help="model key per run (for the tokenizer); enables length-matched retrieval")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    rows, per_item = [], {}
    for k, run in enumerate(args.runs):
        meta, states = load(args.results / run)
        n_layers = states.shape[1]
        for ctx in args.contexts:
            for pos in args.positions:
                lengths = latlat_positions(meta, args.models[k], ctx, pos) if args.models else None
                rr, ids, chance = rr_by_layer(meta, states, ctx, pos, lengths)
                if chance is not None:
                    rr = rr - chance[None, :]       # above chance, within length-matched candidates
                per_item[(run, ctx, pos)] = (rr, ids)
                top1 = (rr + (0 if chance is None else chance[None, :]) == 1).mean(1)
                mrr = rr.mean(1)
                best = int(mrr.argmax())
                tag = "MRR above chance, length-matched" if chance is not None else "MRR"
                print(f"{run:18} {ctx} {pos} [{tag}]: {n_layers} layers, n={len(ids)}; best layer {best} "
                      f"(depth {best / (n_layers - 1):.2f}) MRR {mrr[best]:.3f} top-1 {top1[best]:.3f}; "
                      "MRR at depth " + " ".join(
                          f"{dp:.2f}:{mrr[round(dp * (n_layers - 1))]:.3f}" for dp in DEPTHS))
                for l in range(n_layers):
                    rows.append(dict(run=run, context=ctx, position=pos, layer=l,
                                     depth=l / (n_layers - 1), mrr=mrr[l], top1=top1[l], n=len(ids)))
    out = args.results / ("state_alignment_lenmatched.csv" if args.models else "state_alignment.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved: {out}")

    base = args.runs[0]
    print(f"\nPaired differences in MRR against {base} (items in common; bootstrap over items):")
    for run in args.runs[1:]:
        for ctx in args.contexts:
            for pos in args.positions:
                ra, ia = per_item[(run, ctx, pos)]
                rb, ib = per_item[(base, ctx, pos)]
                common = sorted(set(ia) & set(ib))
                ja = [ia.index(i) for i in common]
                jb = [ib.index(i) for i in common]
                la, lb = ra.shape[0], rb.shape[0]
                best_a, best_b = int(ra.mean(1).argmax()), int(rb.mean(1).argmax())
                v = boot_diff(ra[best_a, ja], rb[best_b, jb], f"{run}{ctx}{pos}best")
                print(f"  {run} minus {base}, {ctx} {pos}, each at its best layer "
                      f"({best_a} vs {best_b}): {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
                for dp in (0.5, 0.6, 0.75):
                    a, b = round(dp * (la - 1)), round(dp * (lb - 1))
                    v = boot_diff(ra[a, ja], rb[b, jb], f"{run}{ctx}{pos}{dp}")
                    print(f"      at depth {dp:.2f} (layers {a} vs {b}): {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")


if __name__ == "__main__":
    main()
