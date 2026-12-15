"""End-to-end CPU smoke test on SYNTHETIC data with a tiny random Qwen2 (mechanics only, no metrics
from here are meaningful): build -> schemas -> SFT encoding -> LoRA training + resume -> inference
(free-form / constrained / beam) -> evaluation -> resumable predictions -> test-set guard."""

import json
import os

import pytest

from src.dataset import SplitLockedError, build_example, encode_sft, load_split, truncate_paragraphs
from src.preprocessing import build
from src.schema_builder import build_registry
from src.utils import REPO_ROOT, load_config, read_jsonl
from tests.conftest import make_tiny_qwen2
from tests.fixtures.synthetic_mave import write_full


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("sce")
    write_full(root / "raw", 90)
    build({"seed": 42, "paths": {"raw_dir": str(root / "raw"), "processed_dir": str(root / "processed"),
                                 "schema_dir": str(root / "schemas"), "manifest_dir": str(root / "manifests")},
           "splits": {"train": 40, "validation": 10, "test": 10},
           "dedup": {"near_dup": {"num_perm": 128, "shingle": 3, "threshold": 0.85}}, "schema": {"max_items_cap": 4}})
    reg = build_registry(read_jsonl(root / "processed" / "train.jsonl"))
    (root / "schemas").mkdir(exist_ok=True)
    (root / "schemas" / "registry.json").write_text(json.dumps(reg))
    return root


def cfg_for(root, extra=None):
    cfg = load_config(REPO_ROOT / "configs" / "qlora.yaml")
    cfg["data"].update(processed_dir=str(root / "processed"), schema_dir=str(root / "schemas"))
    cfg["results_dir"] = str(root / "results")
    cfg["generation"].update(max_new_tokens=24, batch_size=3)
    cfg["training"].update(max_steps=2, per_device_train_batch_size=2, gradient_accumulation_steps=1,
                           eval_steps=1, save_steps=1, early_stopping_patience=None, eval_subset=4,
                           logging_steps=1, train_subset=8)
    cfg["lora"].update(r=4, lora_alpha=8)
    cfg["output_dir"] = str(root / "ckpt")
    for k, v in (extra or {}).items():
        cfg[k] = v
    return cfg


def test_test_split_guard(data_root, monkeypatch):
    monkeypatch.delenv("SCE_FINAL_EVAL", raising=False)
    with pytest.raises(SplitLockedError):
        load_split("test", str(data_root / "processed"))
    monkeypatch.setenv("SCE_FINAL_EVAL", "1")
    assert len(load_split("test", str(data_root / "processed"), purpose="unit-test")) == 10
    log = (data_root / "manifests" / "test_access_log.jsonl").read_text().strip().splitlines()
    assert json.loads(log[-1])["purpose"] == "unit-test"


def test_truncation_flags_lost_evidence(data_root, qwen_tokenizer):
    rec = next(read_jsonl(data_root / "processed" / "train.jsonl"))
    reg = json.loads((data_root / "schemas" / "registry.json").read_text())
    full = build_example(rec, reg, qwen_tokenizer, 768, "v1")
    assert not full.evidence_lost
    rec2 = json.loads(json.dumps(rec))
    for k in rec2["evidence"]:  # move all evidence to the (soon truncated) description only
        rec2["evidence"][k] = [e for e in rec2["evidence"][k] if e["pid"] == 1]
    rec2["paragraphs"][0]["text"] = "x " * 400
    tiny = build_example(rec2, reg, qwen_tokenizer, 30, "v1")
    assert tiny.evidence_lost == sorted(rec2["positives"])
    kept, chars = truncate_paragraphs(rec2["paragraphs"], qwen_tokenizer, 30)
    assert 1 not in chars


def test_sft_masks_prompt_tokens(data_root, qwen_tokenizer):
    rec = next(read_jsonl(data_root / "processed" / "train.jsonl"))
    reg = json.loads((data_root / "schemas" / "registry.json").read_text())
    ex = build_example(rec, reg, qwen_tokenizer, 768, "v1")
    enc = encode_sft(qwen_tokenizer, ex)
    supervised = [t for t in enc["labels"] if t != -100]
    assert qwen_tokenizer.decode(supervised) == json.dumps(ex.target, ensure_ascii=False) + "<|im_end|>"
    n_prompt = enc["labels"].index(supervised[0])
    assert qwen_tokenizer.decode(enc["input_ids"][:n_prompt]).endswith("<|im_start|>assistant\n")


@pytest.mark.slow
def test_train_resume_and_inference(data_root, tmp_path, qwen_tokenizer):
    from src.inference import run_and_evaluate
    from src.train import train

    model_dir = tmp_path / "tiny"
    make_tiny_qwen2().save_pretrained(model_dir)
    cfg = cfg_for(data_root)
    s1 = train(cfg, tiny_model=str(model_dir))
    assert s1["global_step"] == 2 and (data_root / "ckpt" / "adapter_best" / "adapter_config.json").exists()
    assert s1["train_stats"]["kept"] > 0 and s1["final_val_loss"] > 0
    cfg["training"]["max_steps"] = 3
    s2 = train(cfg, tiny_model=str(model_dir))
    assert s2["resumed_from"] and s2["resumed_from"].endswith("checkpoint-2") and s2["global_step"] == 3

    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(model_dir), s2["adapter_dir"]).eval()
    prov = {"model_id": "tiny", "vocab_size": 151936}
    for mode, w in [("freeform", 1), ("constrained", 1), ("constrained_beam", 2)]:
        m = run_and_evaluate(model, qwen_tokenizer, prov, cfg, "validation", mode, f"smoke_{mode}", limit=4, beam_width=w)
        assert m["n_examples"] == 4 and 0 <= m["field_accuracy"] <= 1
        preds = list(read_jsonl(data_root / "results" / "predictions" / f"smoke_{mode}__validation.jsonl"))
        assert len(preds) == 4
        if mode != "freeform":  # every completed constrained output is schema-valid
            ev = {r["id"]: r for r in read_jsonl(data_root / "results" / "predictions" / f"smoke_{mode}__validation.eval.jsonl")}
            assert all(ev[p["id"]]["schema_valid"] for p in preds if p["finished"])
    # resume: nothing regenerated
    m2 = run_and_evaluate(model, qwen_tokenizer, prov, cfg, "validation", "freeform", "smoke_freeform", limit=4)
    assert m2["n_examples"] == 4
