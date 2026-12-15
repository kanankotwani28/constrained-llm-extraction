"""SYNTHETIC MAVE-format products for pipeline tests ONLY (never used for any reported number).

Mimics the *full* MAVE format produced by MAVE's cleaner (paragraphs + span evidences) and the
label-only release format, including duplicates, near-duplicates, negatives and pos/neg overlap.
"""

import json
import random
from pathlib import Path

CATS = {
    "Shoes": {"Color": ["Navy Blue", "Black", "Red"], "Material": ["Leather", "Canvas", "Suede"]},
    "Curtains & Drapes": {"Color": ["Ivory", "Grey"], "Attachment Method": ["Rod Pocket", "Grommet"]},
    "Notebooks & Notepads": {"Type": ["Notebook", "Journal"], "Binding": ["Spiral", "Hardcover"]},
}
NOUN = {"Shoes": "sneaker", "Curtains & Drapes": "curtain panel", "Notebooks & Notepads": "notebook"}


def make_products(n: int, seed: int = 0) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    pos, neg = [], []
    for i in range(n):
        cat = rng.choice(sorted(CATS))
        attrs = CATS[cat]
        keys = sorted(attrs)
        k_pos = keys[0]
        v = rng.choice(attrs[k_pos])
        brand = f"Brand{rng.randint(0, 9999)}"
        title = f"{brand} {v} {NOUN[cat]} model {i} size {rng.randint(1, 99)}"
        desc = f"This {NOUN[cat]} comes in {v.lower()} and is built to last. Item {i}."
        paragraphs = [{"text": title, "source": "title"}, {"text": desc, "source": "description"},
                      {"text": brand, "source": "brand"}]
        ev = [{"value": v, "pid": 0, "begin": title.index(v), "end": title.index(v) + len(v)},
              {"value": v.lower(), "pid": 1, "begin": desc.index(v.lower()), "end": desc.index(v.lower()) + len(v)}]
        pid = f"B{i:09d}"
        pos.append({"id": pid, "category": cat, "paragraphs": paragraphs,
                    "attributes": [{"key": k_pos, "evidences": ev}]})
        if i % 3 == 0:  # confirmed-absent second attribute
            neg.append({"id": pid, "category": cat, "paragraphs": paragraphs,
                        "attributes": [{"key": keys[1], "evidences": []}]})
    # exact duplicate text with a different id, and a near duplicate title
    dup = json.loads(json.dumps(pos[0])); dup["id"] = "BDUPLICATE0"; pos.append(dup)
    near = json.loads(json.dumps(pos[1])); near["id"] = "BNEARDUP001"
    near["paragraphs"][1]["text"] += " Extra words."; pos.append(near)
    # negative-only product
    neg.append({"id": "BNEGONLY001", "category": "Shoes",
                "paragraphs": [{"text": "Plain Shoe Co sneaker", "source": "title"}],
                "attributes": [{"key": "Material", "evidences": []}]})
    return pos, neg


def write_full(raw_dir: Path, n: int, seed: int = 0) -> None:
    pos, neg = make_products(n, seed)
    rep = raw_dir / "reproduce"
    rep.mkdir(parents=True, exist_ok=True)
    for name, rows in [("mave_positives.jsonl", pos), ("mave_negatives.jsonl", neg)]:
        with (rep / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


def write_labels_and_meta(raw_dir: Path, n: int, seed: int = 0) -> None:
    """Label-only files (as released) + a fake All_Amazon_Meta.json for the candidate/filter steps."""
    pos, neg = make_products(n, seed)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [("mave_positives_labels.jsonl", pos), ("mave_negatives_labels.jsonl", neg)]:
        with (raw_dir / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({k: r[k] for k in ("id", "category", "attributes")}) + "\n")
    with (raw_dir / "All_Amazon_Meta.json").open("w", encoding="utf-8") as f:
        for r in pos:
            f.write(json.dumps({"asin": r["id"], "title": r["paragraphs"][0]["text"]}) + "\n")
        f.write(str({"asin": "BPYLITERAL1", "title": "python literal line"}) + "\n")
