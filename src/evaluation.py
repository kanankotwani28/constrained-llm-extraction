"""Standalone evaluation. Identical rules for every experiment; definitions in docs/EVALUATION.md.

Scoring unit: a *field* = one requested (product, attribute) pair. Gold is either
  positive: a set of valid surface forms (all MAVE evidence values), or
  negative: the attribute is confirmed absent (gold = null).
Unannotated attributes are never requested, hence never scored.

Field correctness (primary = normalised, "precise"):
  positive -> prediction is a non-empty list of strings and EVERY predicted value matches a gold value
  negative -> prediction is null
  any key missing / wrong type / output unparseable -> incorrect
Variants: `strict` (exact string match instead of normalised) and `any` (at least one predicted value
matches). Validity metrics always use the full denominator (every example, including failed or truncated
generations).
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
from jsonschema import Draft202012Validator

from src.normalize import normalize_value, strict_value

_FENCE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


# ------------------------------------------------------------------------------------------ parsing
def parse_output(text: str, mode: str = "strict") -> tuple[Any, str | None]:
    """Return (object, error). strict: the whole output must be one JSON value (surrounding whitespace
    allowed). lenient: additionally strip ONE surrounding markdown code fence. No other repair."""
    candidate = text
    if mode == "lenient":
        m = _FENCE.match(text)
        if m:
            candidate = m.group(1)
    elif mode != "strict":
        raise ValueError(mode)
    try:
        return json.loads(candidate), None
    except json.JSONDecodeError as e:
        return None, f"JSONDecodeError: {e.msg} at pos {e.pos}"


def schema_errors(obj: Any, schema: dict) -> list[str]:
    return [f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
            for e in Draft202012Validator(schema).iter_errors(obj)]


# ------------------------------------------------------------------------------------------ fields
@dataclass(frozen=True)
class FieldResult:
    example_id: str
    category: str
    key: str
    gold_type: str          # "positive" | "negative"
    pred_type: str          # "values" | "null" | "missing" | "invalid_type" | "unparsed"
    correct: bool           # primary (normalised, all predicted values valid)
    correct_strict: bool
    correct_any: bool
    n_pred_values: int


def _match(pred: list[str], gold: Iterable[str], norm) -> tuple[bool, bool]:
    g = {norm(v) for v in gold}
    hits = [norm(v) in g for v in pred]
    return bool(hits) and all(hits), any(hits)


def score_fields(example: dict, parsed: Any) -> list[FieldResult]:
    """example needs: id, category, keys, gold_positive {key: [values]}, gold_negative [keys]."""
    out = []
    for key in example["keys"]:
        is_pos = key in example["gold_positive"]
        gold_type = "positive" if is_pos else "negative"
        if not isinstance(parsed, dict):
            pred_type, pred = "unparsed", None
        elif key not in parsed:
            pred_type, pred = "missing", None
        else:
            v = parsed[key]
            if v is None:
                pred_type, pred = "null", None
            elif isinstance(v, list) and v and all(isinstance(x, str) for x in v):
                pred_type, pred = "values", v
            else:
                pred_type, pred = "invalid_type", None
        if is_pos:
            if pred_type == "values":
                ok, ok_any = _match(pred, example["gold_positive"][key], normalize_value)
                ok_strict, _ = _match(pred, example["gold_positive"][key], strict_value)
            else:
                ok = ok_any = ok_strict = False
        else:
            ok = ok_any = ok_strict = pred_type == "null"
        out.append(FieldResult(example["id"], example["category"], key, gold_type, pred_type,
                               ok, ok_strict, ok_any, len(pred) if pred else 0))
    return out


# ------------------------------------------------------------------------------------------ per example
def evaluate_example(example: dict, raw_output: str, finished: bool = True) -> dict:
    """Score one generation. `finished=False` marks truncation (max_new_tokens hit before EOS)."""
    parsed_strict, err_strict = parse_output(raw_output, "strict")
    parsed_lenient, _ = parse_output(raw_output, "lenient")
    errors = schema_errors(parsed_strict, example["schema"]) if err_strict is None else [err_strict]
    lenient_valid = parsed_lenient is not None and not schema_errors(parsed_lenient, example["schema"])
    fields = score_fields(example, parsed_strict if err_strict is None else None)
    return {
        "id": example["id"],
        "category": example["category"],
        "finished": finished,
        "parse_valid": err_strict is None,
        "schema_valid": err_strict is None and not errors,
        "parse_valid_lenient": parsed_lenient is not None,
        "schema_valid_lenient": lenient_valid,
        "schema_errors": errors,
        "parsed": parsed_strict,
        "fields": [f.__dict__ for f in fields],
    }


# ------------------------------------------------------------------------------------------ aggregate
def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def field_counts(fields: list[dict]) -> tuple[int, int, int]:
    """MAVE-style micro counts. TP: positive field, correct values. FP: values predicted where gold is
    null, or wrong values on a positive field. FN: positive field not correctly extracted."""
    tp = fp = fn = 0
    for f in fields:
        predicted = f["pred_type"] == "values"
        if f["gold_type"] == "positive":
            if f["correct"]:
                tp += 1
            else:
                fn += 1
                fp += predicted
        else:
            fp += predicted
    return tp, fp, fn


def aggregate(results: list[dict], latencies: list[float] | None = None,
              generated_tokens: list[int] | None = None, peak_memory_gb: float | None = None) -> dict:
    n = len(results)
    fields = [f for r in results for f in r["fields"]]
    nf = len(fields)
    pos = [f for f in fields if f["gold_type"] == "positive"]
    neg = [f for f in fields if f["gold_type"] == "negative"]
    tp, fp, fn = field_counts(fields)
    p, r, f1 = _prf(tp, fp, fn)

    by_attr: dict[str, list[dict]] = defaultdict(list)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for f in fields:
        by_attr[f["key"]].append(f)
        by_cat[f["category"]].append(f)
    attr_f1 = {k: _prf(*field_counts(v))[2] for k, v in by_attr.items() if any(x["gold_type"] == "positive" for x in v)}

    m = {
        "n_examples": n,
        "n_fields": nf,
        "n_positive_fields": len(pos),
        "n_negative_fields": len(neg),
        "parse_validity": sum(r["parse_valid"] for r in results) / n,
        "schema_validity": sum(r["schema_valid"] for r in results) / n,
        "schema_valid_count": sum(r["schema_valid"] for r in results),
        "parse_validity_lenient": sum(r["parse_valid_lenient"] for r in results) / n,
        "schema_validity_lenient": sum(r["schema_valid_lenient"] for r in results) / n,
        "truncated_rate": sum(not r["finished"] for r in results) / n,
        "field_accuracy": sum(f["correct"] for f in fields) / nf,
        "field_accuracy_strict": sum(f["correct_strict"] for f in fields) / nf,
        "field_accuracy_any": sum(f["correct_any"] for f in fields) / nf,
        "positive_field_accuracy": sum(f["correct"] for f in pos) / len(pos) if pos else None,
        "negative_field_accuracy": sum(f["correct"] for f in neg) / len(neg) if neg else None,
        "micro_precision": p, "micro_recall": r, "micro_f1": f1,
        "macro_f1": float(np.mean(list(attr_f1.values()))) if attr_f1 else 0.0,
        "product_exact_match": sum(all(f["correct"] for f in r["fields"]) for r in results) / n,
        "hallucinated_attribute_rate": sum(f["pred_type"] == "values" for f in neg) / len(neg) if neg else None,
        "missing_attribute_rate": sum(f["pred_type"] in ("null", "missing") for f in pos) / len(pos) if pos else None,
        "per_category_accuracy": {k: {"n": len(v), "acc": sum(x["correct"] for x in v) / len(v)}
                                  for k, v in sorted(by_cat.items())},
        "per_attribute_accuracy": {k: {"n": len(v), "acc": sum(x["correct"] for x in v) / len(v),
                                       "f1": attr_f1.get(k)} for k, v in sorted(by_attr.items())},
    }
    if latencies:
        lat = np.asarray(latencies)
        m["latency_s"] = {"mean": float(lat.mean()), "p50": float(np.percentile(lat, 50)),
                          "p90": float(np.percentile(lat, 90)), "p99": float(np.percentile(lat, 99))}
        if generated_tokens:
            m["tokens_per_second"] = float(sum(generated_tokens) / lat.sum())
            m["mean_generated_tokens"] = float(np.mean(generated_tokens))
    if peak_memory_gb is not None:
        m["peak_gpu_memory_gb"] = peak_memory_gb
    return m


# ------------------------------------------------------------------------------------------ statistics
def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _example_field_arrays(results: list[dict], key: str = "correct") -> tuple[np.ndarray, np.ndarray]:
    correct = np.array([sum(f[key] for f in r["fields"]) for r in results], dtype=float)
    total = np.array([len(r["fields"]) for r in results], dtype=float)
    return correct, total


def bootstrap_ci(results: list[dict], metric: str = "field_accuracy", n_boot: int = 2000,
                 seed: int = 42, alpha: float = 0.05) -> tuple[float, float]:
    """Product-level (cluster) bootstrap: resample examples, recompute the ratio metric."""
    rng = np.random.default_rng(seed)
    if metric == "field_accuracy":
        c, t = _example_field_arrays(results)
    elif metric == "schema_validity":
        c = np.array([r["schema_valid"] for r in results], float)
        t = np.ones_like(c)
    else:
        raise ValueError(metric)
    idx = rng.integers(0, len(c), size=(n_boot, len(c)))
    stats = c[idx].sum(1) / t[idx].sum(1)
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def paired_bootstrap(results_a: list[dict], results_b: list[dict], metric: str = "field_accuracy",
                     n_boot: int = 10000, seed: int = 42) -> dict:
    """Paired product-level bootstrap of (B - A). Both runs must cover the same example ids."""
    a = {r["id"]: r for r in results_a}
    b = {r["id"]: r for r in results_b}
    if set(a) != set(b):
        raise ValueError("paired comparison requires identical example sets")
    ids = sorted(a)
    if metric == "field_accuracy":
        ca, ta = _example_field_arrays([a[i] for i in ids])
        cb, tb = _example_field_arrays([b[i] for i in ids])
    elif metric == "schema_validity":
        ca = np.array([a[i]["schema_valid"] for i in ids], float)
        cb = np.array([b[i]["schema_valid"] for i in ids], float)
        ta = tb = np.ones_like(ca)
    else:
        raise ValueError(metric)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    diffs = cb[idx].sum(1) / tb[idx].sum(1) - ca[idx].sum(1) / ta[idx].sum(1)
    observed = cb.sum() / tb.sum() - ca.sum() / ta.sum()
    return {"metric": metric, "delta": float(observed),
            "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
            "p_value_two_sided": float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))),
            "n": len(ids)}


def evaluate_predictions(examples: list[dict], predictions: list[dict]) -> tuple[list[dict], dict]:
    """examples: Example dicts; predictions: rows from the prediction JSONL (id, raw_output, finished,
    latency_s, n_generated_tokens). Every example must have a prediction (denominator integrity)."""
    pred = {p["id"]: p for p in predictions}
    missing = [e["id"] for e in examples if e["id"] not in pred]
    if missing:
        raise ValueError(f"{len(missing)} examples have no prediction (e.g. {missing[:3]}); "
                         "the denominator must include every example")
    results = [evaluate_example(e, pred[e["id"]]["raw_output"], pred[e["id"]].get("finished", True))
               for e in examples]
    lat = [pred[e["id"]]["latency_s"] for e in examples if "latency_s" in pred[e["id"]]]
    toks = [pred[e["id"]]["n_generated_tokens"] for e in examples if "n_generated_tokens" in pred[e["id"]]]
    metrics = aggregate(results, lat or None, toks or None)
    k = metrics["schema_valid_count"]
    metrics["schema_validity_ci95"] = wilson_ci(k, len(results))
    metrics["field_accuracy_ci95"] = bootstrap_ci(results, "field_accuracy")
    return results, metrics
