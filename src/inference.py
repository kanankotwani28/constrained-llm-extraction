"""Shared, resumable inference + evaluation runner used by every experiment.

Outputs (run = <run_name>__<split>):
  results/predictions/<run>.jsonl         raw generations (appended per example; resumable)
  results/predictions/<run>.eval.jsonl    per-example scoring (parsed output, schema errors, fields)
  results/metrics/<run>.json              aggregate metrics + CIs + full provenance
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import torch

from src.constrained_decoder import GrammarCache, run
from src.dataset import build_example, encode_prompt, load_registry, load_split
from src.evaluation import evaluate_predictions
from src.utils import REPO_ROOT, ResumableJsonlWriter, get_logger, read_jsonl, sha256_file, write_jsonl

log = get_logger("inference")
MODES = ("freeform", "constrained", "constrained_beam")


def hardware_info() -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, vram_gb=round(p.total_memory / 2**30, 2), cuda=torch.version.cuda)
    return info


def library_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for name in ["torch", "transformers", "peft", "xgrammar", "bitsandbytes", "accelerate", "jsonschema"]:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def build_examples(split: str, cfg: dict, tokenizer, limit: int | None = None, purpose: str = "") -> list[dict]:
    reg = load_registry(cfg["data"]["schema_dir"])
    recs = load_split(split, cfg["data"]["processed_dir"], purpose=purpose, limit=limit)
    return [build_example(r, reg, tokenizer, cfg["data"]["max_input_tokens"], cfg["prompt"]["version"]).to_json()
            for r in recs]


def run_and_evaluate(model, tokenizer, provenance: dict, cfg: dict, split: str, mode: str, run_name: str,
                     limit: int | None = None, beam_width: int = 1, purpose: str = "") -> dict:
    if mode not in MODES:
        raise ValueError(mode)
    gen = cfg["generation"]
    examples = build_examples(split, cfg, tokenizer, limit, purpose or run_name)
    tag = f"{run_name}__{split}"
    results_dir = REPO_ROOT / cfg.get("results_dir", "results")
    pred_path = results_dir / "predictions" / f"{tag}.jsonl"
    grammar = None
    if mode != "freeform":
        grammar = GrammarCache(tokenizer, provenance["vocab_size"],
                               any_whitespace=cfg["decoding"]["constrained"]["any_whitespace"],
                               strict_mode=cfg["decoding"]["constrained"]["strict_mode"])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    batch_size = gen["batch_size"] if mode != "constrained_beam" else max(1, gen["batch_size"] // beam_width)
    with ResumableJsonlWriter(pred_path) as writer:
        n_before = len(writer.done)
        for i, row in enumerate(run(model, tokenizer, examples, mode, gen["max_new_tokens"], batch_size,
                                    lambda e: encode_prompt(tokenizer, e["messages"]), grammar,
                                    skip=writer.__contains__, beam_width=beam_width,
                                    length_penalty=cfg["decoding"]["beam"]["length_penalty"])):
            writer.write(row)
            if (i + 1) % 200 == 0:
                log.info("%s: %d/%d generated", tag, n_before + i + 1, len(examples))
    wall = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None

    preds = list(read_jsonl(pred_path))
    results, metrics = evaluate_predictions(examples, preds)
    write_jsonl(results_dir / "predictions" / f"{tag}.eval.jsonl", results)
    metrics.update({
        "run": tag, "split": split, "mode": mode, "beam_width": beam_width,
        "decoding": {"greedy": mode != "constrained_beam", "do_sample": False,
                     "max_new_tokens": gen["max_new_tokens"], "batch_size": batch_size,
                     "length_penalty": cfg["decoding"]["beam"]["length_penalty"] if mode == "constrained_beam" else None,
                     "stop_tokens": ["<|im_end|>", "<|endoftext|>"],
                     "grammar": None if mode == "freeform" else dict(cfg["decoding"]["constrained"])},
        "prompt_version": cfg["prompt"]["version"],
        "provenance": provenance, "libraries": library_versions(), "hardware": hardware_info(),
        "data_sha256": sha256_file(REPO_ROOT / cfg["data"]["processed_dir"] / f"{split}.jsonl"),
        "this_session_wall_s": wall, "this_session_peak_gpu_gb": peak,
        "grammar_cache": {"hits": grammar.hits, "misses": grammar.misses} if grammar else None,
        "evidence_truncated_examples": sum(bool(e["evidence_lost"]) for e in examples),
    })
    if peak is not None:
        metrics["peak_gpu_memory_gb"] = peak
    out = results_dir / "metrics" / f"{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    log.info("%s: validity=%.4f field_acc=%.4f", tag, metrics["schema_validity"], metrics["field_accuracy"])
    return metrics
