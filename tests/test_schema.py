"""Generated schemas must be usable by BOTH the independent validator (jsonschema) and XGrammar, and
the two must agree on what is valid."""

import json

import pytest
from jsonschema import Draft202012Validator

from src.prompts import serialize_target
from src.schema_builder import build_registry, example_schema
from tests.fixtures.synthetic_mave import make_products

xgr = pytest.importorskip("xgrammar")


@pytest.fixture(scope="module")
def registry():
    from src.preprocessing import merge_full_records
    recs, _ = merge_full_records(*make_products(60))
    return build_registry(recs, max_items_cap=3)


def test_schemas_are_valid_draft_2020_12(registry):
    for cat, attrs in registry["categories"].items():
        Draft202012Validator.check_schema(example_schema(registry, cat, list(attrs)))


CASES = [({"Color": ["Navy Blue"], "Material": None}, True),
         ({"Color": ['12" wide', "a\\b"], "Material": None}, True),      # escapes
         ({"Color": ["Crème brûlée"], "Material": None}, True),           # unicode
         ({"Color": [], "Material": None}, False),                        # minItems
         ({"Color": ["a", "b", "c", "d"], "Material": None}, False),      # maxItems
         ({"Color": "Navy", "Material": None}, False),                    # wrong type
         ({"Color": None}, False),                                         # missing required
         ({"Color": None, "Material": None, "Size": None}, False)]        # additional key


@pytest.mark.parametrize("obj,valid", CASES)
def test_validator_and_grammar_agree(qwen_tokenizer, obj, valid):
    reg = {"max_items_cap": 3, "global": {}, "categories": {"Shoes": {"Color": {"max_items": 3}, "Material": {"max_items": 3}}}}
    schema = example_schema(reg, "Shoes", ["Color", "Material"])
    info = xgr.TokenizerInfo.from_huggingface(qwen_tokenizer, vocab_size=151936)
    g = xgr.GrammarCompiler(info).compile_json_schema(json.dumps(schema), any_whitespace=False)
    m = xgr.GrammarMatcher(g)
    text = json.dumps(obj, ensure_ascii=False)
    grammar_ok = m.accept_string(text) and m.is_completed()
    validator_ok = not list(Draft202012Validator(schema).iter_errors(obj))
    assert validator_ok == valid
    assert grammar_ok == valid


def test_sft_target_serialisation_is_grammar_canonical(qwen_tokenizer):
    reg = {"max_items_cap": 3, "global": {}, "categories": {}}
    schema = example_schema(reg, "X", ["b", "a"])
    target_text = serialize_target({"b": None, "a": ["x"]})
    assert target_text == '{"a": ["x"], "b": null}'
    info = xgr.TokenizerInfo.from_huggingface(qwen_tokenizer, vocab_size=151936)
    m = xgr.GrammarMatcher(xgr.GrammarCompiler(info).compile_json_schema(json.dumps(schema), any_whitespace=False))
    assert all(m.accept_token(t) for t in qwen_tokenizer.encode(target_text, add_special_tokens=False))


def test_string_length_keywords_break_escapes(qwen_tokenizer):
    """Pins the xgrammar 0.2.9 behaviour that made us drop maxLength/pattern from schemas: with a
    length bound, legal JSON escapes are rejected. If this starts failing, the upstream bug is fixed."""
    info = xgr.TokenizerInfo.from_huggingface(qwen_tokenizer, vocab_size=151936)
    s = {"type": "object", "properties": {"A": {"type": "string", "maxLength": 40}}, "required": ["A"],
         "additionalProperties": False}
    g = xgr.GrammarCompiler(info).compile_json_schema(json.dumps(s), any_whitespace=False)
    assert not xgr.GrammarMatcher(g).accept_string(json.dumps({"A": '12" wide'}))
