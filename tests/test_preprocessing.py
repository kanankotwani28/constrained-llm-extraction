import json

import pytest

from src.preprocessing import (build, exact_dedupe, filter_meta, grouped_split, hash_fraction,
                               merge_full_records, near_duplicate_clusters, select_candidates)
from src.schema_builder import build_registry, example_schema
from src.utils import read_jsonl
from tests.fixtures.synthetic_mave import make_products, write_full, write_labels_and_meta


def test_hash_sampling_deterministic_and_uniformish():
    a = [hash_fraction(f"B{i}", 42) for i in range(5000)]
    assert a == [hash_fraction(f"B{i}", 42) for i in range(5000)]
    assert 0.45 < sum(x < 0.5 for x in a) / 5000 < 0.55
    assert hash_fraction("B1", 42) != hash_fraction("B1", 43)


def test_merge_positive_negative_and_evidence_validation():
    pos, neg = make_products(30)
    pos[2]["attributes"][0]["evidences"][1]["begin"] += 1  # corrupt one offset
    recs, stats = merge_full_records(pos, neg)
    by = {r["id"]: r for r in recs}
    assert stats["evidence_offset_mismatch"] == 1
    r0 = by["B000000000"]
    assert r0["negatives"] and set(r0["negatives"]).isdisjoint(r0["positives"])
    # values deduplicated by normalised form, first surface form (title) kept
    assert len(r0["positives"][next(iter(r0["positives"]))]) == 1
    assert by["BNEGONLY001"]["positives"] == {} and by["BNEGONLY001"]["negatives"] == ["Material"]


def test_pos_neg_conflict_positive_wins():
    pos, neg = make_products(3)
    neg.append({**pos[1], "attributes": [{"key": pos[1]["attributes"][0]["key"], "evidences": []}]})
    _, stats = merge_full_records(pos, neg)
    assert stats["pos_neg_conflict_positive_wins"] == 1


def test_exact_and_near_duplicates():
    pos, neg = make_products(40)
    recs, _ = merge_full_records(pos, neg)
    kept, dropped = exact_dedupe(recs)
    assert dropped == 1 and "BDUPLICATE0" not in {r["id"] for r in kept}
    clusters = near_duplicate_clusters(kept, threshold=0.85, num_perm=128, shingle=3, seed=42)
    cid = {r["id"]: c for r, c in zip(kept, clusters)}
    assert cid["BNEARDUP001"] == cid["B000000001"]


def test_grouped_split_exact_sizes_no_cluster_crossing():
    pos, neg = make_products(80)
    recs, _ = merge_full_records(pos, neg)
    recs, _ = exact_dedupe(recs)
    clusters = near_duplicate_clusters(recs, 0.85, 128, 3, 42)
    sp = grouped_split(recs, clusters, {"train": 50, "validation": 10, "test": 15}, seed=42)
    assert [len(sp[k]) for k in ("train", "validation", "test")] == [50, 10, 15]
    cl = {r["id"]: c for r, c in zip(recs, clusters)}
    owners = {}
    for k in ("train", "validation", "test"):
        for r in sp[k]:
            assert owners.setdefault(cl[r["id"]], k) == k
    sp2 = grouped_split(recs, clusters, {"train": 50, "validation": 10, "test": 15}, seed=42)
    assert [r["id"] for r in sp2["test"]] == [r["id"] for r in sp["test"]]
    with pytest.raises(RuntimeError):
        grouped_split(recs, clusters, {"train": 500, "validation": 10, "test": 15}, seed=42)


def _cfg(tmp_path):
    return {"seed": 42,
            "paths": {"raw_dir": str(tmp_path / "raw"), "processed_dir": str(tmp_path / "processed"),
                      "schema_dir": str(tmp_path / "schemas"), "manifest_dir": str(tmp_path / "manifests")},
            "splits": {"train": 40, "validation": 10, "test": 10},
            "dedup": {"near_dup": {"num_perm": 128, "shingle": 3, "threshold": 0.85}},
            "schema": {"max_items_cap": 4}}


def test_build_end_to_end_and_manifest_immutability(tmp_path):
    write_full(tmp_path / "raw", 90)
    cfg = _cfg(tmp_path)
    summary = build(cfg)
    assert summary["splits"]["test"] == 10 and summary["stats"]["exact_duplicates_dropped"] == 1
    man = json.loads((tmp_path / "manifests" / "split_test.json").read_text())
    assert man["n"] == 10 and len(man["ids"]) == 10
    ids = [set(r["id"] for r in read_jsonl(tmp_path / "processed" / f"{s}.jsonl")) for s in ("train", "validation", "test")]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    build(cfg)  # identical rebuild is allowed
    cfg["seed"] = 7
    with pytest.raises(RuntimeError, match="immutable"):
        build(cfg)


def test_candidates_and_meta_filter(tmp_path):
    raw = tmp_path / "raw"
    write_labels_and_meta(raw, 50)
    counts = select_candidates(raw / "mave_positives_labels.jsonl", raw / "mave_negatives_labels.jsonl",
                               raw / "candidates", rate=0.5, seed=42)
    ids = set((raw / "candidates" / "candidate_ids.txt").read_text().split())
    assert counts["unique_ids"] == len(ids) and 0 < len(ids) < 55
    kept = filter_meta(raw / "All_Amazon_Meta.json", ids | {"BPYLITERAL1"}, raw / "candidates" / "meta.json")
    rows = list(read_jsonl(raw / "candidates" / "meta.json"))
    assert kept == len(rows) and {"BPYLITERAL1"} <= {r["asin"] for r in rows}


def test_schema_from_train_only_and_shape():
    pos, neg = make_products(60)
    recs, _ = merge_full_records(pos, neg)
    reg = build_registry(recs, max_items_cap=4)
    s = example_schema(reg, "Shoes", ["Material", "Color"])
    assert list(s["properties"]) == ["Color", "Material"] and s["required"] == ["Color", "Material"]
    assert s["additionalProperties"] is False
    arr, null = s["properties"]["Color"]["anyOf"]
    assert arr["type"] == "array" and arr["minItems"] == 1 and 1 <= arr["maxItems"] <= 4 and null == {"type": "null"}
    assert "maxLength" not in arr["items"] and "pattern" not in arr["items"]
    # unseen category/attribute falls back to a generic nullable array schema
    assert example_schema(reg, "Unseen", ["Foo"])["properties"]["Foo"]["anyOf"][0]["maxItems"] == 4
