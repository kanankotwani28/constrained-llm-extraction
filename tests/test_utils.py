import json

from src.utils import ResumableJsonlWriter, deep_merge, load_config, sha256_json, read_jsonl


def test_sha256_json_key_order_invariant():
    assert sha256_json({"a": 1, "b": [1, 2]}) == sha256_json({"b": [1, 2], "a": 1})


def test_deep_merge():
    assert deep_merge({"a": {"x": 1, "y": 2}}, {"a": {"y": 3}}) == {"a": {"x": 1, "y": 3}}


def test_config_inheritance(tmp_path):
    (tmp_path / "base.yaml").write_text("a: {x: 1, y: 2}\nb: 1\n")
    (tmp_path / "child.yaml").write_text("inherit: base.yaml\na: {y: 5}\n")
    assert load_config(tmp_path / "child.yaml") == {"a": {"x": 1, "y": 5}, "b": 1}


def test_config_multi_inheritance(tmp_path):
    (tmp_path / "a.yaml").write_text("x: 1\ny: {p: 1}\n")
    (tmp_path / "b.yaml").write_text("y: {q: 2}\n")
    (tmp_path / "c.yaml").write_text("inherit: [a.yaml, b.yaml]\nx: 3\n")
    assert load_config(tmp_path / "c.yaml") == {"x": 3, "y": {"p": 1, "q": 2}}


def test_repo_configs_load():
    from src.utils import REPO_ROOT
    for name in ["data", "baseline", "qlora", "ablation", "decoding", "final"]:
        assert load_config(REPO_ROOT / "configs" / f"{name}.yaml")
    q = load_config(REPO_ROOT / "configs" / "qlora.yaml")
    assert q["model"]["name"] == "Qwen/Qwen2.5-1.5B-Instruct"   # inherited from baseline
    assert q["training"]["per_device_train_batch_size"] * q["training"]["gradient_accumulation_steps"] == 32
    assert q["decoding"]["constrained"]["any_whitespace"] is False      # inherited via baseline -> decoding
    d = load_config(REPO_ROOT / "configs" / "data.yaml")
    assert d["text"]["max_input_tokens"] == q["data"]["max_input_tokens"]  # the two budgets must agree


def test_resumable_writer_recovers_partial_line(tmp_path):
    p = tmp_path / "preds.jsonl"
    with ResumableJsonlWriter(p) as w:
        w.write({"id": "a", "y": 1})
        w.write({"id": "b", "y": 2})
    with p.open("a", encoding="utf-8") as f:
        f.write('{"id": "c", "y"')          # simulated crash mid-write
    w = ResumableJsonlWriter(p)
    assert "a" in w and "b" in w and "c" not in w
    w.write({"id": "c", "y": 3})
    w.close()
    assert [r["id"] for r in read_jsonl(p)] == ["a", "b", "c"]


def test_resumable_writer_rejects_duplicates(tmp_path):
    import pytest
    with ResumableJsonlWriter(tmp_path / "p.jsonl") as w:
        w.write({"id": 1})
        with pytest.raises(KeyError):
            w.write({"id": 1})
