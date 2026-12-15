import json

import pytest

from src.evaluation import (aggregate, bootstrap_ci, evaluate_example, evaluate_predictions,
                            paired_bootstrap, parse_output, schema_errors, wilson_ci)
from src.schema_builder import example_schema

REG = {"max_items_cap": 4, "global": {}, "categories": {"Shoes": {"Color": {"max_items": 2},
                                                                   "Material": {"max_items": 2}}}}


def ex(eid="p1", pos=None, neg=None):
    pos = {"Color": ["Navy Blue", "blue"]} if pos is None else pos
    neg = ["Material"] if neg is None else neg
    keys = sorted(set(pos) | set(neg))
    return {"id": eid, "category": "Shoes", "keys": keys, "schema": example_schema(REG, "Shoes", keys),
            "gold_positive": pos, "gold_negative": neg}


# ---------------------------------------------------------------- parsing / validity
def test_strict_parse_rejects_fence_lenient_accepts():
    out = '```json\n{"Color": ["Navy Blue"], "Material": null}\n```'
    assert parse_output(out, "strict")[0] is None
    assert parse_output(out, "lenient")[0] == {"Color": ["Navy Blue"], "Material": None}
    r = evaluate_example(ex(), out)
    assert not r["schema_valid"] and r["schema_valid_lenient"]


def test_malformed_json():
    r = evaluate_example(ex(), '{"Color": ["Navy Blue"], "Material": nul')
    assert not r["parse_valid"] and not r["schema_valid"]
    assert all(f["pred_type"] == "unparsed" and not f["correct"] for f in r["fields"])


def test_trailing_text_is_invalid_no_silent_repair():
    r = evaluate_example(ex(), '{"Color": ["Navy Blue"], "Material": null}\nHope this helps!')
    assert not r["parse_valid"]


def test_incorrect_field_type():
    r = evaluate_example(ex(), '{"Color": "Navy Blue", "Material": null}')
    assert r["parse_valid"] and not r["schema_valid"]
    color = next(f for f in r["fields"] if f["key"] == "Color")
    assert color["pred_type"] == "invalid_type" and not color["correct"]


def test_missing_required_field():
    r = evaluate_example(ex(), '{"Color": ["Navy Blue"]}')
    assert not r["schema_valid"] and any("Material" in e for e in r["schema_errors"])
    mat = next(f for f in r["fields"] if f["key"] == "Material")
    assert mat["pred_type"] == "missing" and not mat["correct"]


def test_additional_field_invalid_but_scored_fields_unaffected():
    r = evaluate_example(ex(), '{"Color": ["Navy Blue"], "Material": null, "Size": ["9"]}')
    assert not r["schema_valid"]
    assert all(f["correct"] for f in r["fields"])


def test_too_many_items_violates_schema():
    r = evaluate_example(ex(), '{"Color": ["Navy Blue", "blue", "navy"], "Material": null}')
    assert not r["schema_valid"]


def test_empty_array_invalid():
    assert schema_errors({"Color": [], "Material": None}, ex()["schema"])


def test_escaping_and_unicode():
    e = ex(pos={"Color": ['12" Navy \\ Blue', "Crème"]}, neg=[])
    out = json.dumps({"Color": ['12" Navy \\ Blue', "Crème"]}, ensure_ascii=False)
    r = evaluate_example(e, out)
    assert r["schema_valid"] and r["fields"][0]["correct"] and r["fields"][0]["correct_strict"]
    r2 = evaluate_example(e, json.dumps({"Color": ["CRÈME"]}))  # \u escapes, other case
    assert r2["fields"][0]["correct"] and not r2["fields"][0]["correct_strict"]


def test_nullable_negative():
    r = evaluate_example(ex(), '{"Color": ["Navy Blue"], "Material": null}')
    assert r["schema_valid"] and all(f["correct"] for f in r["fields"])
    r = evaluate_example(ex(), '{"Color": ["Navy Blue"], "Material": ["Leather"]}')
    mat = next(f for f in r["fields"] if f["key"] == "Material")
    assert not mat["correct"] and mat["pred_type"] == "values"


def test_incomplete_generation_counts_invalid():
    r = evaluate_example(ex(), '{"Color": ["Navy', finished=False)
    assert not r["schema_valid"] and not r["finished"]


# ---------------------------------------------------------------- field correctness
def test_multiple_valid_values_and_precision_rule():
    e = ex()
    ok = evaluate_example(e, '{"Color": ["blue"], "Material": null}')["fields"][0]
    assert ok["correct"]
    mixed = evaluate_example(e, '{"Color": ["blue", "red"], "Material": null}')["fields"][0]
    assert not mixed["correct"] and mixed["correct_any"]


def test_normalised_vs_strict():
    f = evaluate_example(ex(), '{"Color": ["navy  blue."], "Material": null}')["fields"][0]
    assert f["correct"] and not f["correct_strict"]


def test_positive_predicted_null_is_missing():
    m = aggregate([evaluate_example(ex(), '{"Color": null, "Material": null}')])
    assert m["missing_attribute_rate"] == 1.0 and m["field_accuracy"] == 0.5


# ---------------------------------------------------------------- aggregation
def _results():
    a = evaluate_example(ex("a"), '{"Color": ["blue"], "Material": null}')            # 2/2
    b = evaluate_example(ex("b"), '{"Color": ["red"], "Material": ["Leather"]}')      # 0/2, FP x2
    c = evaluate_example(ex("c"), 'not json')                                          # 0/2
    return [a, b, c]


def test_aggregate_counts_full_denominator():
    m = aggregate(_results())
    assert m["n_examples"] == 3 and m["n_fields"] == 6
    assert m["schema_validity"] == pytest.approx(2 / 3)
    assert m["field_accuracy"] == pytest.approx(2 / 6)
    # TP=1 (a.Color); FP: b.Color wrong values + b.Material hallucinated = 2; FN: b.Color, c.Color = 2
    assert m["micro_precision"] == pytest.approx(1 / 3)
    assert m["micro_recall"] == pytest.approx(1 / 3)
    assert m["hallucinated_attribute_rate"] == pytest.approx(1 / 3)
    assert m["product_exact_match"] == pytest.approx(1 / 3)


def test_evaluate_predictions_requires_every_example():
    with pytest.raises(ValueError):
        evaluate_predictions([ex("a"), ex("b")], [{"id": "a", "raw_output": "{}"}])


def test_82_percent_of_5000():
    """Denominator sanity check from the spec: 4100 valid / 5000 = 82%."""
    good = '{"Color": ["blue"], "Material": null}'
    exs = [ex(str(i)) for i in range(5000)]
    preds = [{"id": str(i), "raw_output": good if i < 4100 else "oops"} for i in range(5000)]
    _, m = evaluate_predictions(exs, preds)
    assert m["schema_valid_count"] == 4100 and m["schema_validity"] == 0.82


def test_ci_and_paired_bootstrap():
    lo, hi = wilson_ci(82, 100)
    assert lo < 0.82 < hi
    res = _results()
    lo, hi = bootstrap_ci(res, n_boot=200)
    assert 0 <= lo <= hi <= 1
    better = [evaluate_example(ex(i), '{"Color": ["blue"], "Material": null}') for i in "abc"]
    pb = paired_bootstrap(res, better, n_boot=500)
    assert pb["delta"] == pytest.approx(1 - 2 / 6)
    assert pb["ci95"][0] >= 0 and pb["ci95"][1] > 0  # 3 examples: resampling only "a" gives delta 0
