"""Plot/report code runs on result files of the real format (SYNTHETIC values, written to a temp dir)."""

import json

import numpy as np
import pytest

from src import plots
from src.evaluation import evaluate_predictions
from src.schema_builder import example_schema
from src.utils import write_jsonl

REG = {"max_items_cap": 2, "global": {}, "categories": {"Shoes": {"Color": {"max_items": 2}}}}


def _fake_run(tmp, tag, good_frac):
    exs = [{"id": str(i), "category": "Shoes", "keys": ["Color"], "schema": example_schema(REG, "Shoes", ["Color"]),
            "gold_positive": {"Color": ["red"]}, "gold_negative": []} for i in range(40)]
    preds = [{"id": str(i), "raw_output": '{"Color": ["red"]}' if i < 40 * good_frac else '{"Color": ["blue"]}',
              "latency_s": 0.1, "n_generated_tokens": 8} for i in range(40)]
    res, m = evaluate_predictions(exs, preds)
    m.update(run=tag, split="validation")
    (tmp / "metrics" / f"{tag}.json").write_text(json.dumps(m))
    write_jsonl(tmp / "predictions" / f"{tag}.eval.jsonl", res)


@pytest.fixture
def fake_results(tmp_path, monkeypatch):
    for d in ["metrics", "predictions", "plots", "error_analysis"]:
        (tmp_path / d).mkdir()
    monkeypatch.setattr(plots, "M", tmp_path / "metrics")
    monkeypatch.setattr(plots, "P", tmp_path / "predictions")
    monkeypatch.setattr(plots, "OUT", tmp_path / "plots")
    monkeypatch.setattr(plots, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(plots, "EA", tmp_path / "error_analysis")
    for tag, g in [("base_freeform__validation", .5), ("base_constrained__validation", .6), ("ft_freeform__validation", .8),
                   ("ft_attn_freeform__validation", .7), ("ft_constrained__validation", .75)]:
        _fake_run(tmp_path, tag, g)
    stage1 = [{"rank": r, "alpha": a, "alpha_over_rank": a / r, "modules": mod, "trainable_params": r * 1e6,
               "val_field_accuracy": 0.7 + r / 1000} for r, a, mod in
              [(8, 16, "attn_gate_up"), (16, 32, "attn_gate_up"), (32, 64, "attn_gate_up"), (16, 32, "attn"), (16, 32, "attn_mlp_all")]]
    (tmp_path / "metrics" / "ablation_stage1.json").write_text(json.dumps(stage1))
    (tmp_path / "metrics" / "ablation_stage2.json").write_text(json.dumps(stage1[1:2] + stage1[3:4]))
    (tmp_path / "metrics" / "x_beam_sweep__validation.json").write_text(json.dumps(
        [{"beam_width": w, "field_accuracy": .7, "field_accuracy_ci95": [.65, .75], "latency_mean_s": .1 * w} for w in (1, 2, 4)]))
    (tmp_path / "error_analysis" / "x_summary.json").write_text(json.dumps({"n_analysed": 5, "taxonomy": {"premature_commitment": 3, "tokenization": 2}}))
    (tmp_path / "error_analysis" / "x_token_probs.json").write_text(json.dumps(
        {"all_steps": [{"raw": .9, "masked": .95, "legal_mass": .9}] * 10, "divergence_steps": [{"raw": .2, "masked": .6, "legal_mass": .3}] * 3}))
    np.save(tmp_path / "metrics" / "decoder_parity_base_absdiff_sample_eager.npy", np.zeros(1000))   # bit-identical case
    np.save(tmp_path / "metrics" / "decoder_parity_base_absdiff_sample_sdpa.npy", np.abs(np.random.default_rng(0).normal(0, 1e-6, 1000)))
    (tmp_path / "metrics" / "decoder_parity_base.json").write_text(json.dumps({"overall_max_abs": 3e-6}))
    log = tmp_path / "checkpoints" / "run" / "train_log.jsonl"
    log.parent.mkdir(parents=True)
    write_jsonl(log, [{"step": s, "loss": 1 / s} for s in range(1, 6)] + [{"step": 5, "eval_loss": .3}])
    return tmp_path


def test_all_plots_render(fake_results):
    idx = plots.main()
    missing = [k for k, v in idx.items() if v.startswith("pending")]
    assert not missing, missing
    assert len(list((fake_results / "plots").glob("*.png"))) == len(plots.ALL)


def test_plots_skip_when_no_results(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "M", tmp_path)
    monkeypatch.setattr(plots, "P", tmp_path)
    monkeypatch.setattr(plots, "OUT", tmp_path / "plots")
    monkeypatch.setattr(plots, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(plots, "EA", tmp_path)
    assert all(v.startswith("pending") for v in plots.main().values())
