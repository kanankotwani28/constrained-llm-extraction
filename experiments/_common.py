"""Shared helpers for experiment entry points."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import paired_bootstrap  # noqa: E402
from src.utils import read_jsonl  # noqa: E402


def eval_rows(tag: str) -> list[dict]:
    return list(read_jsonl(ROOT / "results" / "predictions" / f"{tag}.eval.jsonl"))


def compare(tag_a: str, tag_b: str, out_name: str) -> dict:
    a, b = eval_rows(tag_a), eval_rows(tag_b)
    res = {"a": tag_a, "b": tag_b,
           "field_accuracy": paired_bootstrap(a, b, "field_accuracy"),
           "schema_validity": paired_bootstrap(a, b, "schema_validity")}
    (ROOT / "results" / "metrics" / f"{out_name}.json").write_text(json.dumps(res, indent=2))
    return res
