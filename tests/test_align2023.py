"""Re-alignment of MAVE labels to Amazon Reviews 2023 text (hand-made 2023-format rows; synthetic)."""

from src.align2023 import (align, build_negative_vocab, category_on_path, clean_paragraphs, locate,
                           realign_positive)
from src.preprocessing import merge_full_records

META = {"parent_asin": "B000000001", "main_category": "AMAZON FASHION",
        "title": "Acme Women's Trail Running Shoe, Navy Blue",
        "features": ["Breathable mesh upper", "  ", "<b>Rubber</b> outsole<script>var x=1;</script>"],
        "description": ["Great for YouTube fitness videos."], "price": 49.5, "store": "Acme",
        "categories": ["Clothing, Shoes & Jewelry", "Women", "Shoes", "Athletic"]}


def pos_row(attrs, id_="B000000001", cat="Shoes"):
    return {"id": id_, "category": cat, "attributes": [
        {"key": k, "evidences": [{"value": v, "pid": 0, "begin": 0, "end": len(v)} for v in vs]} for k, vs in attrs.items()]}


def test_clean_paragraphs_mirrors_mave_sources_and_cleaning():
    paras = clean_paragraphs(META)
    assert [p["source"] for p in paras] == ["title", "description", "feature", "feature", "price", "brand"]
    assert paras[3]["text"] == "Rubber outsole"          # tags stripped, <script> content dropped
    assert paras[4]["text"] == "$49.50"
    assert clean_paragraphs({**META, "title": None}) is None   # no title -> dropped like MAVE
    css = " ".join(f".c{i}{{margin:{i}px}}" for i in range(30))
    assert all(p["text"] != css for p in clean_paragraphs({**META, "description": [css]}))


def test_locate_word_boundaries_and_case_fallback():
    paras = clean_paragraphs(META)
    hits = locate(paras, "navy blue")                      # case-insensitive fallback -> surface form
    assert [h["value"] for h in hits] == ["Navy Blue"]
    assert locate(paras, "tube") == []                     # not inside "YouTube"
    assert locate(paras, "Mesh")[0]["value"] == "mesh"
    for h in locate(paras, "Acme"):
        assert paras[h["pid"]]["text"][h["begin"]:h["end"]] == h["value"]
    q = [{"text": 'Panel is 12" wide', "source": "title"}]
    assert locate(q, '12"')[0]["value"] == '12"'


def test_positive_realignment_and_reused_asin_drop():
    from collections import Counter
    paras = clean_paragraphs(META)
    st = Counter()
    row = realign_positive(pos_row({"Color": ["Navy Blue", "Teal"], "Material": ["Mesh"]}), paras, st)
    assert {a["key"]: sorted({e["value"] for e in a["evidences"]}) for a in row["attributes"]} == \
        {"Color": ["Navy Blue"], "Material": ["mesh"]}
    assert st["values_total"] == 3 and st["values_located"] == 2
    # id reused for a different product: labelled value absent -> whole product dropped
    assert realign_positive(pos_row({"Size": ["4/4"]}), paras, st) is None
    assert st["positive_attr_unlocated"] == 1


def test_negative_filter_drops_attributes_present_in_new_text():
    vocab = build_negative_vocab([pos_row({"Color": ["Navy Blue", "Red"], "Closure": ["Zipper"]}, id_="X")])
    neg = pos_row({"Color": [], "Closure": []})
    pos, negs, st = align([], [neg], {"B000000001": META}, vocab)
    assert [a["key"] for a in negs[0]["attributes"]] == ["Closure"]    # "navy blue" now in the text
    assert st["negative_attr_possibly_present_dropped"] == 1


def test_aligned_output_feeds_existing_merge_with_valid_offsets():
    metas = {"B000000001": META}
    pos = [pos_row({"Color": ["Navy Blue"], "Brand": ["Acme"]})]
    neg = [pos_row({"Closure": []})]
    p, n, st = align(pos, neg, metas, vocab={}, require_category_match=True)
    assert st["positives_kept"] == 1 and st["negatives_kept"] == 1
    records, mst = merge_full_records(p, n)
    assert mst["evidence_offset_mismatch"] == 0
    assert records[0]["positives"] == {"Brand": ["Acme"], "Color": ["Navy Blue"]}
    assert records[0]["negatives"] == ["Closure"]


def test_missing_ids_and_category_match():
    assert category_on_path("Shoes", META)
    assert not category_on_path("Guitars", META)
    p, n, st = align([pos_row({"Color": ["Navy Blue"]}, cat="Guitars")], [], {"B000000001": META}, {},
                     require_category_match=True)
    assert p == [] and st["positives_category_mismatch_dropped"] == 1
    p, n, st = align([pos_row({"Color": ["x"]}, id_="NOPE")], [], {}, {})
    assert st["positives_id_not_in_2023"] == 1
