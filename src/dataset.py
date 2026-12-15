"""Split loading (with a test-set guard), prompt/target construction, truncation audit, SFT tokenisation."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from src.prompts import build_messages, render_paragraphs, serialize_target
from src.schema_builder import example_schema
from src.utils import REPO_ROOT, read_jsonl, sha256_file

TEST_ENV_FLAG = "SCE_FINAL_EVAL"


class SplitLockedError(RuntimeError):
    pass


def load_split(split: str, processed_dir: str | Path = "data/processed", *, purpose: str = "",
               limit: int | None = None) -> list[dict]:
    """Load a processed split. The test split requires SCE_FINAL_EVAL=1 and every access is logged
    to data/manifests/test_access_log.jsonl, so test usage is auditable."""
    path = REPO_ROOT / processed_dir / f"{split}.jsonl"
    manifest_dir = path.parent.parent / "manifests"   # data/processed -> data/manifests
    if split == "test":
        if os.environ.get(TEST_ENV_FLAG) != "1":
            raise SplitLockedError(
                "test split is locked; set SCE_FINAL_EVAL=1 only for frozen final evaluation runs")
        log_path = manifest_dir / "test_access_log.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "purpose": purpose,
                                "data_sha256": sha256_file(path)}) + "\n")
    rows = list(read_jsonl(path))
    manifest = manifest_dir / f"split_{split}.json"
    if manifest.exists():
        m = json.loads(manifest.read_text(encoding="utf-8"))
        if m["data_sha256"] != sha256_file(path):
            raise RuntimeError(f"{path} does not match its immutable manifest")
    return rows[:limit] if limit else rows


def truncate_paragraphs(paragraphs: list[dict], tokenizer, budget: int) -> tuple[list[dict], dict[int, int]]:
    """Keep paragraphs in order within a token budget; the last one may be cut at a token boundary.

    Returns (kept paragraphs, {pid: number of characters kept}).
    """
    kept, chars_kept, used = [], {}, 0
    for pid, p in enumerate(paragraphs):
        line = render_paragraphs([p]) + "\n"
        n = len(tokenizer.encode(line, add_special_tokens=False))
        if used + n <= budget:
            kept.append(p)
            chars_kept[pid] = len(p["text"])
            used += n
            continue
        room = budget - used - 4  # label + separator tokens
        if room > 8:
            enc = tokenizer(p["text"], add_special_tokens=False, return_offsets_mapping=True)
            cut = enc["offset_mapping"][room - 1][1] if len(enc["input_ids"]) >= room else len(p["text"])
            kept.append({**p, "text": p["text"][:cut]})
            chars_kept[pid] = cut
        break
    return kept, chars_kept


@dataclass
class Example:
    id: str
    category: str
    keys: list[str]
    schema: dict
    messages: list[dict]
    target: dict
    gold_positive: dict[str, list[str]]
    gold_negative: list[str]
    evidence_lost: list[str] = field(default_factory=list)  # positive keys whose evidence was truncated away

    def to_json(self) -> dict[str, Any]:
        return self.__dict__.copy()


def build_example(rec: dict, registry: dict, tokenizer, max_input_tokens: int, prompt_version: str) -> Example:
    keys = sorted(set(rec["positives"]) | set(rec["negatives"]))
    schema = example_schema(registry, rec["category"], keys)
    kept, chars_kept = truncate_paragraphs(rec["paragraphs"], tokenizer, max_input_tokens)
    target, lost = {}, []
    for k in keys:
        if k in rec["positives"]:
            survived = [e["value"] for e in rec["evidence"][k]
                        if e["pid"] in chars_kept and e["end"] <= chars_kept[e["pid"]]]
            if not survived:
                lost.append(k)
            vals = [v for v in rec["positives"][k] if v in survived] or rec["positives"][k]
            target[k] = vals[: schema["properties"][k]["anyOf"][0]["maxItems"]]
        else:
            target[k] = None
    messages = build_messages(rec["category"], keys, schema, render_paragraphs(kept), prompt_version)
    return Example(rec["id"], rec["category"], keys, schema, messages, target,
                   {k: rec["positives"][k] for k in keys if k in rec["positives"]},
                   [k for k in keys if k not in rec["positives"]], lost)


def encode_prompt(tokenizer, messages: list[dict]) -> list[int]:
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                         return_dict=True)["input_ids"]


def encode_sft(tokenizer, ex: Example) -> dict[str, list[int]]:
    """Prompt tokens are masked (-100); the loss covers the JSON target and the closing <|im_end|>.

    The target is tokenised on its own after the generation prompt, which is exactly the token
    sequence the model must produce at inference time (and the one XGrammar validates).
    """
    prompt = encode_prompt(tokenizer, ex.messages)
    target = tokenizer.encode(serialize_target(ex.target), add_special_tokens=False)
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    ids = prompt + target + [eos]
    labels = [-100] * len(prompt) + target + [eos]
    return {"input_ids": ids, "labels": labels}


class SFTCollator:
    def __init__(self, pad_token_id: int, pad_to_multiple_of: int | None = 8):
        self.pad = pad_token_id
        self.multiple = pad_to_multiple_of

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        n = max(len(b["input_ids"]) for b in batch)
        if self.multiple:
            n = -(-n // self.multiple) * self.multiple
        ids = torch.full((len(batch), n), self.pad, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            labels[i, :L] = torch.tensor(b["labels"])
            mask[i, :L] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def load_registry(schema_dir: str | Path = "data/schemas") -> dict:
    return json.loads((REPO_ROOT / schema_dir / "registry.json").read_text(encoding="utf-8"))
