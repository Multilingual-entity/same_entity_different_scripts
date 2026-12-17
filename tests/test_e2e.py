"""End-to-end CPU smoke test of stages 16 and 17 and both analysis scripts.

A tiny random Qwen2 model and a character-level tokenizer stand in for the real model, so
every code path runs as it would on the server: prompt building, semantic positions from
offsets, hooks, the memmap and resume logic, the behaviour join, the summary statistics,
vector loading and the --verify-source check. Numbers are meaningless; what is tested is
that the files agree with each other.

    PIPELINE=<folder with pipeline_common.py, question_templates.json, 16_*, 17_*> \
    ANALYSIS=<folder with the two analysis scripts> python tests/test_e2e.py
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import BatchEncoding, Qwen2Config, Qwen2ForCausalLM

HERE = Path(__file__).resolve().parent
PIPELINE = Path(os.environ.get("PIPELINE", HERE.parent / "pipeline"))
ANALYSIS = Path(os.environ.get("ANALYSIS", HERE.parent / "analysis"))
sys.path.insert(0, str(PIPELINE))
import pipeline_common as pc  # noqa: E402

VOCAB = 64


def tok_id(ch: str) -> int:
    return 3 + (ord(ch) % (VOCAB - 3))


class CharTokenizer:
    """One token per character, with offsets, left padding and a trivial chat template."""
    pad_token_id = 0
    is_fast = True
    _chat_kwargs: dict = {}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_):
        return "<u>" + messages[0]["content"] + "<a>"

    eos_token_id = None

    def encode(self, text, add_special_tokens=False):
        return [tok_id(c) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        """Not an inverse of encode (ids are folded); a stable string for comparisons."""
        return "".join(chr(ord("a") + int(i) % 26) for i in ids)

    def __call__(self, texts, return_tensors="pt", padding=False, truncation=True,
                 max_length=384, return_offsets_mapping=False):
        single = isinstance(texts, str)
        texts = [texts] if single else texts
        ids = [[tok_id(c) for c in t][:max_length] for t in texts]
        width = max(map(len, ids))
        input_ids = torch.zeros(len(ids), width, dtype=torch.long)
        mask = torch.zeros(len(ids), width, dtype=torch.long)
        offsets = []
        for i, row in enumerate(ids):
            pad = width - len(row)
            input_ids[i, pad:] = torch.tensor(row)
            mask[i, pad:] = 1
            offsets.append([(0, 0)] * pad + [(j, j + 1) for j in range(len(row))])
        data = {"input_ids": input_ids, "attention_mask": mask}
        if return_offsets_mapping:
            data["offset_mapping"] = torch.tensor(offsets)
        return BatchEncoding(data)


def tiny_model():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=512)
    return Qwen2ForCausalLM(cfg).eval()


MODEL, TOK = tiny_model(), CharTokenizer()


def fake_loader(_key, batch_size=None):
    meta = {"model_key": "tiny", "n_layers": 4, "d_model": 32, "batch_size": batch_size or 5,
            "model_id": "tiny", "model_revision": None}
    return MODEL, TOK, torch.device("cpu"), batch_size or 5, meta


def load_stage(name: str):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), PIPELINE / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.load_model_and_tokenizer = fake_loader
    mod.cleanup_model = lambda *a, **k: None
    return mod


def make_run(root: Path) -> Path:
    run = root / "run"
    (run / "data").mkdir(parents=True)
    rows, splits = [], ["train"] * 4 + ["validation"] * 3 + ["test"] * 3
    for i, split in enumerate(splits):
        rows.append(dict(fact_id=f"Q{i}", split=split,
                         name_a_dev=f"नाव{i}अ", name_b_dev=f"दुसरे{i}",
                         name_a_lat=f"Name{i}a", name_b_lat=f"Other{i}",
                         qid=f"Q{i}", relation_tier="t", generated_lat=0, dev_lang="mr"))
    corpus = pd.DataFrame(rows)
    corpus.to_csv(run / "data" / "corpus.csv", index=False)
    neg = []
    for split, group in corpus.groupby("split"):
        ids = group.fact_id.tolist()
        neg += [dict(fact_id=a, negative_fact_id=ids[(k + 1) % len(ids)])
                for k, a in enumerate(ids)]
    pd.DataFrame(neg).to_csv(run / "data" / "hard_negative_map.csv", index=False)
    return run


def run_main(mod, argv):
    old = sys.argv
    sys.argv = ["x"] + argv
    try:
        mod.main()
    finally:
        sys.argv = old


def behaviour_csv(run: Path, contexts=("mr", "en")):
    """A behavior.csv scored by the tiny model, as stage 01 would write it."""
    corpus, neg = pc.load_prepared_data(run)
    frame = pc.build_prompt_frame(corpus, neg, contexts=contexts)
    scored = pc.score_prompt_frame(MODEL, TOK, torch.device("cpu"), frame, 7)
    (run / "tables").mkdir(exist_ok=True)
    scored.to_csv(run / "tables" / "behavior.csv", index=False)
    return scored


def test_stage16(run: Path):
    la = load_stage("16_logit_attribution.py")
    beh = behaviour_csv(run)
    # interrupt after the first batch, then resume: the resumed file must equal a clean run
    run_main(la, ["--run-dir", str(run), "--contexts", "mr", "en", "--batch-size", "5",
                  "--compare-behaviour"])
    first = np.load(run / "attribution" / "contributions.npy").copy()
    meta = pd.read_csv(run / "attribution" / "contributions_meta.csv", dtype={"fact_id": str})
    assert len(meta) == len(beh) == first.shape[0], (len(meta), len(beh), first.shape)
    assert np.abs(meta.reconstruction_error).max() < 1e-4
    keys = ["fact_id", "context", "condition", "truth", "paraphrase_id", "yes_letter"]
    j = meta.merge(beh.assign(fact_id=beh.fact_id.astype(str))[keys + ["yes_minus_no_margin"]],
                   on=keys)
    assert len(j) == len(meta)
    assert np.allclose(j.margin_actual, j.yes_minus_no_margin, atol=1e-4), \
        "stage 16 margins differ from the behavioural margins of the same prompts"
    # resume: pretend only 10 rows were done
    pc.write_json(run / "attribution" / "progress.json",
                  {"next_row": 10, "shape": list(first.shape)})
    np.savez(run / "attribution" / "actual_margins.partial.npz",
             pre=meta.margin_actual.to_numpy(np.float32),
             cap=meta.margin_actual_capped.to_numpy(np.float32))
    run_main(la, ["--run-dir", str(run), "--contexts", "mr", "en", "--batch-size", "5"])
    again = np.load(run / "attribution" / "contributions.npy")
    assert np.allclose(first, again, atol=1e-5), "resume changed the contributions"
    print("  stage 16: margins match behavior.csv, reconstruction exact, resume consistent")
    return meta, first


def test_summary(run: Path, meta: pd.DataFrame, contrib: np.ndarray):
    out = subprocess.run([sys.executable, str(ANALYSIS / "logit_attribution_summary.py"),
                          "--run-dir", str(run), "--context", "mr",
                          "--select-split", "train", "--report-split", "test"],
                         capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0, out.stderr
    table = pd.read_csv(run / "attribution" / "summary_mr_DEVDEV.csv")
    # the component shifts must sum to the whole-margin shift computed directly
    m = meta[(meta.context == "mr") & (meta.split == "test")]
    ent = m.groupby(["condition", "fact_id", "truth"]).margin_reconstructed.mean().unstack()
    bias = ((ent[0] + ent[1]) / 2).groupby(level="condition").mean()
    evid = (ent[1] - ent[0]).groupby(level="condition").mean()
    assert np.isclose(table.report_bias_shift.sum(), bias["DEVDEV"] - bias["LATLAT"], atol=1e-4)
    assert np.isclose(table.report_evidence_shift.sum(), evid["DEVDEV"] - evid["LATLAT"],
                      atol=1e-4)
    assert table.rank_on_select.is_monotonic_increasing
    print("  summary: component shifts sum to the whole-margin bias and evidence shifts")


def test_calibration(root: Path):
    """Synthetic behaviour: Dev--Dev is Lat--Lat shifted down by 3, nothing else."""
    run = root / "calrun"
    (run / "data").mkdir(parents=True)
    (run / "tables").mkdir()
    rng = np.random.default_rng(0)
    facts = [f"Q{i}" for i in range(300)]
    split = ["train"] * 100 + ["validation"] * 100 + ["test"] * 100
    pd.DataFrame({"fact_id": facts, "split": split}).to_csv(run / "data" / "corpus.csv",
                                                           index=False)
    rows = []
    for f in facts:
        signal = rng.normal(0, 1)
        for truth in (1, 0):
            base = (2.0 if truth else -2.0) + signal
            for p in range(3):
                for key in ("A", "B"):
                    noise = rng.normal(0, 1)
                    for cond, shift in (("LATLAT", 0.0), ("DEVDEV", -3.0 - (0.8 if p == 2 else 0)),
                                        ("LATDEV", -1.0), ("DEVLAT", -1.5)):
                        m = base + noise + shift
                        rows.append(dict(fact_id=f, context="xx", condition=cond, truth=truth,
                                         paraphrase_id=p, yes_letter=key,
                                         yes_minus_no_margin=m,
                                         correct=int((m > 0) == bool(truth))))
    pd.DataFrame(rows).to_csv(run / "tables" / "behavior.csv", index=False)
    out = subprocess.run([sys.executable, str(ANALYSIS / "calibration_extension.py"),
                          "--run-dir", str(run), "--context", "xx", "--neg-floor", "0.9"],
                         capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0, out.stderr
    res = pd.read_csv(run / "extension" / "calibration_extension_xx_DEVDEV.csv")
    rule = res[res.section == "rule"].set_index("rule")
    auc = res[res.section == "auroc"].set_index("condition").value
    assert rule.loc["offset", "value"] > rule.loc["raw", "value"] + 0.2, rule
    assert abs(auc["DEVDEV"] - auc["LATLAT"]) < 0.05, "a pure shift must leave AUROC unchanged"
    assert rule.loc["offset_floor", "fpr"] <= 0.15
    assert rule.loc["fpr<=0.05", "fpr"] <= 0.12
    # template 2 is shifted 0.8 further down, so per-template constants must reorder the
    # pooled prompts towards the truth
    pdiff = res[res.section == "prompt_difference"].set_index("rule").value
    assert pdiff["per_template-raw AUROC"] > 0, pdiff
    off = rule.loc["offset", "note"]
    assert "c=+3" in off or "c=+2" in off or "c=+4" in off, off
    print("  calibration: a pure shift is recovered by the offset and leaves AUROC unchanged")
    print("    " + "\n    ".join(out.stdout.strip().splitlines()[-12:]))


def test_stage17(root: Path):
    src = make_run(root / "src")
    tgt = make_run(root / "tgt")
    tv = load_stage("17_transfer_vector.py")
    rec = src / "recovery_window"
    rec.mkdir()
    rng = np.random.default_rng(1)
    vec = rng.normal(0, 1, size=(4, 4, 32)).astype(np.float16)
    np.savez_compressed(rec / "script_correction_vectors.npz",
                        mr__additive=vec, en__additive=(vec * 0.5).astype(np.float16))
    pd.DataFrame([dict(context="mr", layer=3, alpha=2.0), dict(context="en", layer=2, alpha=1.0)]
                 ).to_csv(rec / "vector_hyperparameters_selected.csv", index=False)
    pd.DataFrame([dict(context="mr", layer_window=2), dict(context="en", layer_window=2)]
                 ).to_csv(rec / "vector_tuning_validation.csv", index=False)
    # The source's own test file, produced the way stage 07 produces it. A random model
    # all but ignores a change at the second entity, so the vector goes in at the readout,
    # where a wrong band visibly changes the margin; the code path is the same.
    corpus, neg = pc.load_prepared_data(src)
    corpus["fact_id"] = corpus.fact_id.astype(str)
    split_of = dict(zip(corpus.fact_id, corpus.split))
    facts = corpus[corpus.split == "test"].fact_id.tolist()
    ref = tv.score(MODEL, TOK, torch.device("cpu"), pc.PromptBuilder(corpus, neg), facts, "mr",
                   "DEVDEV", vec.astype(np.float32), [2, 3], 2.0, "READOUT", split_of, (0, 1, 2))
    ref["vector_kind"] = "additive"
    ref.to_csv(rec / "vector_recovery_test.csv", index=False)
    behaviour_csv(tgt)
    run_main(tv, ["--run-dir", str(tgt), "--source-run-dir", str(src), "--source-context", "mr",
                  "--contexts", "mr", "en", "--verify-source", "2", "--apply-site", "READOUT"])
    out = pd.read_csv(tgt / "recovery_transfer" / "vector_transfer_DEVDEV_test.csv")
    summ = pd.read_csv(tgt / "recovery_transfer" / "vector_transfer_DEVDEV_test_summary.csv")
    assert set(out.source_context) == {"mr", "en"}
    assert set(out[out.context == "mr"].band) == {"2-3"} and set(out[out.context == "en"].band) == {"1-2"}
    assert len(summ) == 4 and summ.n_facts.eq(3).all()
    # per prompt, since a random model's margins cancel across the two answer keys
    beh = pd.read_csv(tgt / "tables" / "behavior.csv")
    beh = beh[beh.condition == "DEVDEV"]
    keys = ["fact_id", "context", "truth", "paraphrase_id", "yes_letter"]
    j = out.merge(beh[keys + ["yes_minus_no_margin"]], on=keys, suffixes=("", "_u"))
    moved = (j.yes_minus_no_margin - j.yes_minus_no_margin_u).abs().median()
    assert len(j) == len(out) and moved > 0.05,         f"the vector did not move the margins ({moved}); test is not sensitive"
    # a wrong window must be caught by --verify-source
    try:
        run_main(tv, ["--run-dir", str(tgt), "--source-run-dir", str(src), "--source-context",
                      "mr", "--contexts", "mr", "--verify-source", "2", "--layer-window", "1",
                      "--apply-site", "READOUT", "--force"])
        raise AssertionError("verify-source accepted the wrong layer window")
    except SystemExit as e:
        assert "does not reproduce" in str(e)
    print("  stage 17: bands and scales read from the source run; verify-source catches a "
          "wrong window")


def main() -> None:
    print("end-to-end smoke test:")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        run = make_run(root)
        meta, contrib = test_stage16(run)
        test_summary(run, meta, contrib)
        test_calibration(root)
        test_stage17(root)
    print("all passed")


if __name__ == "__main__":
    main()
