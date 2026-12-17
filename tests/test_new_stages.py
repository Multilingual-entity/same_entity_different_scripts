"""CPU tests for stages 18-21 on a tiny random Qwen2 and a character tokenizer.

Builds a complete run directory (corpus, behaviour with a gate that admits every item,
stage-02-style pair states), runs each stage through its main(), and checks properties
that must hold whatever the weights are:

  18  every donor is read from the right (fact, condition, answer); the own-state donor
      is a no-op up to float16 storage; along + across general reconstruct the correct
      donor's vector; the summary script runs and finds the noise floor
  19  patching ALL heads of a layer equals replacing that layer's attention output
      (stage 05's component patch); attention masses are probabilities
  20  pasting the placeholder's own state back reproduces the unpatched generation;
      hit scoring works
  21  source layer == target layer is a no-op up to float16 storage

    PIPELINE=<pipeline folder incl. 04, 05, 06 and the new stages> \
    ANALYSIS=<analysis folder> python tests/test_new_stages.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_e2e as base  # noqa: E402  (tiny model, char tokenizer, run helpers)

pc = base.pc
PIPELINE, ANALYSIS = base.PIPELINE, base.ANALYSIS


def sensitive_model():
    """A tiny Qwen2 with large random weights, so an E2 patch visibly moves the margin.

    The default initialisation leaves attention almost uniform and every block's write
    tiny, so patches at E2 barely reach the readout and a no-op check would pass for the
    wrong reason.
    """
    torch.manual_seed(0)
    common = dict(vocab_size=base.VOCAB, hidden_size=32, intermediate_size=64,
                  num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                  max_position_embeddings=512, initializer_range=0.3)
    if os.environ.get("TINY_MODEL", "qwen") == "gemma":
        from transformers import Gemma2Config, Gemma2ForCausalLM
        return Gemma2ForCausalLM(Gemma2Config(**common, head_dim=8, query_pre_attn_scalar=8,
                                              sliding_window=256)).eval()
    return base.Qwen2ForCausalLM(base.Qwen2Config(**common)).eval()


def staged_run(root: Path) -> Path:
    """Run dir with behaviour whose gate admits every item, and stage-02 pair states."""
    base.MODEL = sensitive_model()            # fake_loader reads this global at call time
    run = base.make_run(root)
    beh = base.behaviour_csv(run)
    # Force the accuracy gate open: SAME correct in Lat--Lat, wrong in Dev--Dev,
    # DIFFERENT correct everywhere. Margins stay the model's own.
    beh["correct"] = np.where(beh.truth == 0, 1,
                              np.where(beh.condition == "DEVDEV", 0,
                                       np.where(beh.condition == "LATLAT", 1, beh.correct)))
    beh.to_csv(run / "tables" / "behavior.csv", index=False)
    meta = beh[(beh.paraphrase_id == 0) & (beh.yes_letter == "A")][
        ["fact_id", "split", "context", "condition", "truth", "prompt", "a_text", "b_text",
         "correct", "yes_minus_no_margin"]].drop_duplicates(
        ["fact_id", "context", "condition", "truth"])
    meta = meta.sort_values(["context", "condition", "truth", "fact_id"]).reset_index(drop=True)
    meta.insert(0, "state_row", np.arange(len(meta)))
    (run / "states").mkdir(exist_ok=True)
    meta.to_csv(run / "states" / "pair_state_metadata.csv", index=False)
    states = np.stack([pc.capture_prompt_states(base.MODEL, base.TOK, "cpu", r)[0]
                       for r in meta.to_dict("records")])
    np.save(run / "states" / "pair_states.npy", states)
    return run


def test_18(run: Path):
    st = base.load_stage("18_donor_decomposition.py")
    base.run_main(st, ["--run-dir", str(run), "--contexts", "mr", "en", "--layers", "1-2",
                       "--directions"])
    d = pd.read_csv(run / "patching" / "donor_decomposition.csv", dtype={"fact_id": str})
    neg = pd.read_csv(run / "data" / "hard_negative_map.csv", dtype={"fact_id": str})
    distractor = dict(zip(neg.fact_id, neg.negative_fact_id.astype(str)))
    n_items = d.groupby("context").fact_id.nunique().sum()
    assert len(d) == n_items * 2 * 2 * 8, len(d)             # items x answers x layers x donors
    def persons(f, t):
        return {f} if t == 1 else {f, distractor[f]}

    first_rows = d.drop_duplicates(["fact_id", "truth", "donor"])
    for (fid_, truth_), g in first_rows.groupby(["fact_id", "truth"]):
        by = g.set_index("donor")
        others = {str(by.loc[n, "donor_fact_id"]) for n in
                  ("same_answer_LL", "opposite_answer_LL", "same_answer_DD")}
        assert len(others) == 1, f"the three other-pair donors use different facts: {others}"
        other = others.pop()
        assert not (persons(other, 0) | persons(other, 1)) & persons(fid_, truth_), \
            "an other-pair donor shares a person with the target"
        assert (other == distractor[fid_]) == bool(by.loc["same_answer_LL", "donor_is_distractor"])
        if truth_ == 1:      # this test map has no 2-cycles, so the distractor qualifies
            assert other == distractor[fid_]
        else:                # a DIFFERENT target's second person is the distractor
            assert other != distractor[fid_]
        exp = {"correct_LL": (fid_, truth_, "LATLAT"),
               "same_answer_LL": (other, truth_, "LATLAT"),
               "opposite_answer_LL": (other, 1 - truth_, "LATLAT"),
               "same_answer_DD": (other, truth_, "DEVDEV"),
               "own_anchor_opposite": (fid_, 1 - truth_, "LATLAT"),
               "own_state": (fid_, truth_, "DEVDEV")}
        for donor, want in exp.items():
            got = (str(by.loc[donor, "donor_fact_id"]), int(by.loc[donor, "donor_truth"]),
                   by.loc[donor, "donor_condition"])
            assert got == want, (donor, got, want)
    # the 2-cycle case, on a synthetic map: A<->B, and C->D->E->C
    dmap = {"A": "B", "B": "A", "C": "D", "D": "E", "E": "C"}
    pool = sorted(dmap)
    assert st.other_fact("A", 1, dmap, pool) == ("C", False)   # B's DIFFERENT pair names A
    assert st.other_fact("C", 1, dmap, pool) == ("D", True)    # D's pairs: D, E
    assert st.other_fact("C", 0, dmap, pool)[0] not in {"C", "D"}
    noise = d[d.donor == "own_state"].delta_margin.abs().max()
    # A tiny random model barely reads E2, so show the hook at E2 is live with a large
    # paste, then require the own-state paste to be far below that.
    corpus0, neg0 = pc.load_prepared_data(run)
    t = pc.PromptBuilder(corpus0, neg0).make(d.fact_id.iloc[0], "mr", "DEVDEV", 1, 0, "A")
    e2 = pc.semantic_token_positions(base.TOK, t["prompt"], t["a_text"], t["b_text"])["E2"]
    plain = pc.fixed_yes_margin(base.MODEL, base.TOK, "cpu", t["prompt"])
    big = pc.patch_margin(base.MODEL, base.TOK, "cpu", t["prompt"], [(1, e2, np.full(32, 30.0))])
    live = abs(big - plain)
    assert live > 0.01, f"the E2 hook does not reach the margin ({live})"
    assert noise < 0.01 * live, f"own-state donor is not a no-op ({noise} vs {live})"
    # along + across must reconstruct the correct donor's vector exactly
    meta, states, index, _ = st.load_states(run)
    corpus, _ = pc.load_prepared_data(run)
    corpus["fact_id"] = corpus.fact_id.astype(str)
    dirs = st.general_directions(meta, states, corpus, ["mr"], [2])
    fid = d.fact_id.iloc[0]
    x = st.e2_state(states, index[(fid, "mr", "DEVDEV", 1)], 2)
    c = st.e2_state(states, index[(fid, "mr", "LATLAT", 1)], 2)
    g = dirs[("mr", 2)]
    along = float((c - x) @ g) * g
    assert np.allclose((x + along) + (x + (c - x) - along) - x, c, atol=1e-5)
    assert abs(np.linalg.norm(g) - 1) < 1e-5
    out = subprocess.run([sys.executable, str(ANALYSIS / "donor_decomposition_summary.py"),
                          "--run-dir", str(run), "--band", "1-2", "--report-split", "test"],
                         capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0, out.stderr
    assert "noise floor" in out.stdout and "identity" in out.stdout
    print(f"  stage 18: donors map correctly; own-state no-op (max {noise:.1e}, against "
          f"{live:.2f} for a large paste at E2); along + across = correct; summary runs")


def test_19(run: Path):
    st = base.load_stage("19_handover_heads.py")
    # A model loaded with from_pretrained runs sdpa; check the stage's switch to eager
    # returns real attention maps from there and restores the setting.
    base.MODEL.config._attn_implementation = "sdpa"
    maps = st.attention_maps(base.MODEL, base.TOK, "cpu", "Do [a] and [b] match?", [1])
    assert base.MODEL.config._attn_implementation == "sdpa"
    assert maps[1].ndim == 3 and np.allclose(maps[1].sum(-1), 1.0, atol=1e-4)
    base.run_main(st, ["--run-dir", str(run), "--contexts", "mr", "en", "--layers", "2"])
    p = pd.read_csv(run / "patching" / "handover_head_patching.csv", dtype={"fact_id": str})
    a = pd.read_csv(run / "patching" / "handover_attention.csv", dtype={"fact_id": str})
    stage05 = base.load_stage("05_run_component_patching.py")
    corpus, neg = pc.load_prepared_data(run)
    builder = pc.PromptBuilder(corpus, neg)
    row = p[(p["head"] == "all") & (p.site == "READOUT")].iloc[0]
    tgt = builder.make(row.fact_id, row.context, "DEVDEV", 1, 0, "A")
    don = builder.make(row.fact_id, row.context, "LATLAT", 1, 0, "A")
    tpos = pc.semantic_token_positions(base.TOK, tgt["prompt"], tgt["a_text"], tgt["b_text"])
    dpos = pc.semantic_token_positions(base.TOK, don["prompt"], don["a_text"], don["b_text"])
    comp = stage05.capture_components(base.MODEL, base.TOK, "cpu", don["prompt"], dpos["READOUT"])
    via_component = stage05.component_patch_margin(
        base.MODEL, base.TOK, "cpu", tgt["prompt"], tpos["READOUT"], 2,
        comp["attention"][2], "attention")
    assert abs((via_component - row.baseline_margin) - row.delta_margin) < 2e-3, \
        (via_component - row.baseline_margin, row.delta_margin)
    heads = base.MODEL.config.num_attention_heads
    assert sorted(p.loc[p["head"] != "all", "head"].astype(int).unique()) == list(range(heads))
    assert a[["to_E1", "to_E2"]].ge(0).all().all() and (a.to_E1 + a.to_E2).le(1 + 1e-5).all()
    assert (a.to_E2 > 0).any()
    print("  stage 19: all-heads patch equals the attention-output patch; attention masses "
          "are valid")


def test_20(run: Path):
    st = base.load_stage("20_patchscope.py")
    prompt = st.IDENTITY_PROMPT
    slot = st.placeholder_position(base.TOK, prompt)
    assert prompt[slot] == "x", "placeholder position is not the x"   # char tokenizer
    # pasting the slot's own state back must leave the generation unchanged
    enc = base.TOK(prompt, return_tensors="pt")
    with torch.no_grad():
        hs = base.MODEL(**enc, output_hidden_states=True).hidden_states
    own = hs[2 + 1][0, slot].numpy()
    plain = st.generate_with_patch(base.MODEL, base.TOK, "cpu", prompt, slot, 2, own, 6)
    ids = enc["input_ids"]
    for _ in range(6):
        with torch.no_grad():
            nxt = base.MODEL(input_ids=ids).logits[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], 1)
    expected = base.TOK.decode(ids[0, enc["input_ids"].shape[1]:].tolist())
    assert plain == expected, (plain, expected)
    # Liveness: a large paste at the last prompt token must change the output. (At the
    # placeholder a tiny random model may ignore it, which would prove nothing.)
    last = enc["input_ids"].shape[1] - 1
    rng = np.random.default_rng(0)
    other = st.generate_with_patch(base.MODEL, base.TOK, "cpu", prompt, last, 2,
                                   rng.normal(0, 30, own.shape), 6)
    assert other != expected, "a large paste did not change the generation; hook not live"
    assert st.name_words("Mahatma Gandhi") == {"gandhi"}
    base.run_main(st, ["--run-dir", str(run), "--contexts", "mr", "--layers", "1-2",
                       "--max-new-tokens", "3"])
    r = pd.read_csv(run / "patching" / "patchscope_E2.csv")
    assert set(r.source) == {"DEVDEV", "LATLAT", "distractor_LATLAT"} and r.layer.isin([1, 2]).all()
    for col in ("hit_strict", "hit_loose", "hit_native", "own_hit_strict", "own_hit_loose",
                "own_hit_native"):
        assert r[col].isin([0, 1]).all(), col
    dis = r[r.source == "distractor_LATLAT"]
    assert (dis.source_fact_id.astype(str) != dis.fact_id.astype(str)).all()
    assert (r[r.source != "distractor_LATLAT"].source_fact_id.astype(str)
            == r[r.source != "distractor_LATLAT"].fact_id.astype(str)).all()
    print("  stage 20: own-state paste reproduces plain generation; runs end to end")


def test_21(run: Path):
    st = base.load_stage("21_late_to_early.py")
    base.run_main(st, ["--run-dir", str(run), "--contexts", "mr", "en",
                       "--target-layers", "0-1", "--source-layers", "1-2"])
    r = pd.read_csv(run / "patching" / "late_to_early_E2.csv")
    same = r[r.source_layer == r.target_layer]
    assert len(same) and same.delta_margin.abs().max() < 1e-2, same.delta_margin.abs().max()
    assert (r.source_layer >= r.target_layer).all()
    assert set(map(tuple, r[["source_layer", "target_layer"]].drop_duplicates().values)) == \
        {(1, 0), (2, 0), (2, 1), (0, 0), (1, 1)}
    base.run_main(st, ["--run-dir", str(run), "--contexts", "mr", "--target-layers", "0",
                       "--source-layers", "2", "--norm-match"])
    assert (run / "patching" / "late_to_early_E2_normmatch.csv").exists()
    print("  stage 21: same-layer paste is a no-op; layer pairs as requested; norm-match runs")


def test_19_sets(run: Path):
    """Joint head sets: the set of every head must equal the all-heads patch."""
    st = base.load_stage("19_handover_heads.py")
    heads = base.MODEL.config.num_attention_heads
    every = ",".join(map(str, range(heads)))
    base.run_main(st, ["--run-dir", str(run), "--contexts", "mr", "en", "--layers", "2",
                       "--head-sets", "0,1", every, "--only-sets"])
    sets = pd.read_csv(run / "patching" / "handover_head_sets.csv", dtype={"fact_id": str, "head": str})
    full = pd.read_csv(run / "patching" / "handover_head_patching.csv", dtype={"fact_id": str, "head": str})
    keys = ["fact_id", "context", "truth", "layer", "site"]
    j = sets[sets["head"] == every.replace(",", "+")].merge(
        full[full["head"] == "all"][keys + ["delta_margin"]], on=keys, suffixes=("", "_all"))
    assert len(j) and (j.delta_margin - j.delta_margin_all).abs().max() < 1e-5, \
        (j.delta_margin - j.delta_margin_all).abs().max()
    assert set(sets["head"]) == {"0+1", every.replace(",", "+")}
    print("  stage 19 head sets: the set of every head equals the all-heads patch")


def test_22(run: Path):
    import importlib
    att = importlib.import_module("tacl_attention")
    corpus, neg = pc.load_prepared_data(run)
    rec = pc.PromptBuilder(corpus, neg).make(str(corpus.fact_id.iloc[0]), "mr", "DEVDEV", 1, 0, "A")
    st22 = base.load_stage("22_attention_mass.py")
    spans = st22.name_token_spans(base.TOK, rec["prompt"], rec["a_text"], rec["b_text"])
    q = pc.semantic_token_positions(base.TOK, rec["prompt"], rec["a_text"], rec["b_text"])["READOUT"]
    # the reference is the eager kernel: under sdpa, transformers skips Gemma-2's
    # attention soft-cap, so the default kernel is not the computation being reproduced
    kernel = base.MODEL.config._attn_implementation
    base.MODEL.config._attn_implementation = "eager"
    plain = pc.fixed_yes_margin(base.MODEL, base.TOK, "cpu", rec["prompt"])
    base.MODEL.config._attn_implementation = kernel
    # 1. no request: identical to the model's eager attention
    with att.attention_mass(base.MODEL, [(2, 1, q, spans["E2"], None)]):
        same = pc.fixed_yes_margin(base.MODEL, base.TOK, "cpu", rec["prompt"])
    assert abs(same - plain) < 1e-5, (same, plain)
    before = att.observed_mass()[(2, 1, q)]
    # 2. a request sets the head's share on the span exactly, and moves the margin
    enc = base.TOK(pc.format_chat(base.TOK, rec["prompt"]), return_tensors="pt")
    with att.attention_mass(base.MODEL, [(2, 1, q, spans["E2"], 0.7)]):
        with torch.no_grad():
            out = base.MODEL(**enc, output_attentions=True)
        moved = pc.fixed_yes_margin(base.MODEL, base.TOK, "cpu", rec["prompt"])
    w = out.attentions[2][0]
    assert abs(float(w[1, q, spans["E2"]].sum()) - 0.7) < 1e-4
    assert abs(float(w[1, q].sum()) - 1.0) < 1e-4
    other = out.attentions[2][0, 0, q, spans["E2"]].sum()           # another head untouched
    base.MODEL.config._attn_implementation = "eager"
    with torch.no_grad():
        ref = base.MODEL(**enc, output_attentions=True).attentions[2][0, 0, q, spans["E2"]].sum()
    base.MODEL.config._attn_implementation = kernel
    assert abs(float(other) - float(ref)) < 1e-5
    assert base.MODEL.config._attn_implementation != att.NAME          # restored
    # 3. the stage end to end, both directions
    for apply_to in ("DEVDEV", "LATLAT"):
        base.run_main(st22, ["--run-dir", str(run), "--contexts", "mr", "--layer", "2",
                             "--heads", "1", "2", "--control-heads", "3",
                             "--fixed-masses", "0.2", "0.8", "--apply-to", apply_to])
        r = pd.read_csv(run / "patching" / f"attention_mass_L2_READOUT_{apply_to}.csv",
                        dtype={"heads": str})
        kinds = r.groupby("kind").heads.unique().apply(sorted).to_dict()
        assert kinds == {"donor": ["1", "1+2", "2"], "control": ["3"], "wrong_span": ["1", "2"],
                         "fixed": ["1", "2"]}, kinds
        assert r.default_kernel_margin.notna().all()
        n_items = r.fact_id.nunique()
        assert len(r) == n_items * 2 * (3 + 1 + 2 + 2 * 2), len(r)
    out = subprocess.run([sys.executable, str(ANALYSIS / "attention_mass_summary.py"),
                          "--run-dir", str(run)], capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0, out.stderr
    assert "dose-response" in out.stdout and "control head" in out.stdout
    print(f"  stage 22: no-request pass is exact; a request sets the span share to 0.7 "
          f"(was {before:.3f}) and moves the margin by {moved - plain:+.4f}; runs both directions")


def main() -> None:
    print(f"new stages on a tiny {os.environ.get('TINY_MODEL', 'qwen')}:")
    with tempfile.TemporaryDirectory() as tmp:
        run = staged_run(Path(tmp))
        test_18(run)
        test_19(run)
        test_19_sets(run)
        test_20(run)
        test_21(run)
        test_22(run)
    print("all passed")


if __name__ == "__main__":
    main()
