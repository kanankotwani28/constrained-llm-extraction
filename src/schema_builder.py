"""Category-specific JSON schemas, built from the TRAINING split only.

Task framing (attribute-query extraction, as in the MAVE paper): for each product the model is asked
for a given set of attribute names (the annotated ones: positives and confirmed negatives). Which
attributes are *asked* is part of the input; their *values* are never used to build schemas.

Per attribute:  {"anyOf": [{"type": "array", "items": {"type": "string"}, "minItems": 1,
                            "maxItems": K}, {"type": "null"}]}
  - null           -> attribute confirmed absent from the text
  - array          -> one or more extracted surface forms (multivalued)
  - K              -> p99 of distinct values per product for that (category, attribute) in train,
                      clamped to [1, max_items_cap]; falls back to the attribute's global K, then cap
Object: properties in sorted key order, all requested keys required, additionalProperties false.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from src.utils import REPO_ROOT, get_logger, load_config, read_jsonl

log = get_logger("schema_builder")


def _p99(values: list[int]) -> int:
    s = sorted(values)
    return s[min(len(s) - 1, math.ceil(0.99 * len(s)) - 1)]


def build_registry(train_records, max_items_cap: int = 4, enum_max_cardinality: int | None = None) -> dict:
    counts: dict[tuple[str, str], list[int]] = defaultdict(list)
    neg_support: dict[tuple[str, str], int] = defaultdict(int)
    values: dict[tuple[str, str], set[str]] = defaultdict(set)
    global_counts: dict[str, list[int]] = defaultdict(list)
    for rec in train_records:
        for key, vals in rec["positives"].items():
            counts[(rec["category"], key)].append(len(vals))
            global_counts[key].append(len(vals))
            values[(rec["category"], key)].update(vals)
        for key in rec["negatives"]:
            neg_support[(rec["category"], key)] += 1

    clamp = lambda k: max(1, min(max_items_cap, k))  # noqa: E731
    reg: dict = {"max_items_cap": max_items_cap, "categories": {}, "global": {}}
    for key, ks in sorted(global_counts.items()):
        reg["global"][key] = {"max_items": clamp(_p99(ks)), "support": len(ks)}
    for (cat, key) in sorted(set(counts) | set(neg_support)):
        ks = counts.get((cat, key), [])
        entry = {"positive_support": len(ks), "negative_support": neg_support.get((cat, key), 0),
                 "max_items": clamp(_p99(ks)) if ks else reg["global"].get(key, {}).get("max_items", max_items_cap)}
        vals = values.get((cat, key), set())
        if enum_max_cardinality and 0 < len(vals) <= enum_max_cardinality:
            entry["enum"] = sorted(vals)
        reg["categories"].setdefault(cat, {})[key] = entry
    return reg


def attribute_schema(reg: dict, category: str, key: str) -> dict:
    entry = reg["categories"].get(category, {}).get(key)
    if entry is None:
        entry = {"max_items": reg["global"].get(key, {}).get("max_items", reg["max_items_cap"])}
    items: dict = {"type": "string"}
    if "enum" in entry:
        items = {"type": "string", "enum": entry["enum"]}
    return {"anyOf": [{"type": "array", "items": items, "minItems": 1, "maxItems": entry["max_items"]},
                      {"type": "null"}]}


def example_schema(reg: dict, category: str, keys: list[str]) -> dict:
    keys = sorted(keys)
    return {"type": "object",
            "properties": {k: attribute_schema(reg, category, k) for k in keys},
            "required": keys,
            "additionalProperties": False}


def schema_key(category: str, keys: list[str]) -> str:
    """Cache key for grammar compilation (schemas are fully determined by category + key set)."""
    return category + "\x1f" + "\x1f".join(sorted(keys))


def category_schema(reg: dict, category: str) -> dict:
    """Full category schema (all known attributes, none required) for docs and the demo."""
    keys = sorted(reg["categories"].get(category, {}))
    s = example_schema(reg, category, keys)
    s["required"] = []
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()
    cfg = load_config(REPO_ROOT / args.config)
    proc = REPO_ROOT / cfg["paths"]["processed_dir"]
    out = REPO_ROOT / cfg["paths"]["schema_dir"]
    out.mkdir(parents=True, exist_ok=True)
    reg = build_registry(read_jsonl(proc / "train.jsonl"), cfg["schema"]["max_items_cap"],
                         cfg["schema"].get("enum_max_cardinality"))
    (out / "registry.json").write_text(json.dumps(reg, indent=1, ensure_ascii=False), encoding="utf-8")
    cats = {c: category_schema(reg, c) for c in reg["categories"]}
    (out / "category_schemas.json").write_text(json.dumps(cats, indent=1, ensure_ascii=False), encoding="utf-8")
    log.info("registry: %d categories, %d attributes", len(reg["categories"]), len(reg["global"]))


if __name__ == "__main__":
    main()
