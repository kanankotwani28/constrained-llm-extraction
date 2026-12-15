import json

import pytest

from src.constrained_decoder import GrammarCache, generate_batch
from src.error_analysis import analyse_case, first_divergence, json_context
from src.schema_builder import example_schema
from tests.toy_models import TrieLM

VOCAB = 151936
REG = {"max_items_cap": 4, "global": {}, "categories": {"Shoes": {"Color": {"max_items": 2},
                                                                   "Material": {"max_items": 2}}}}


def test_json_context():
    assert json_context('{"Color": ["Na') == {"region": "value", "key": "Color", "in_string": True, "partial": "Na"}
    assert json_context('{"Color": ["Navy"], "Mat')["region"] == "key"
    assert json_context('{"Color": ["Navy"], ')["key"] == "Color" and not json_context('{"Color": [')["in_string"]


def test_first_divergence():
    assert first_divergence([1, 2, 3], [1, 2, 4]) == 2
    assert first_divergence([1, 2], [1, 2]) is None
    assert first_divergence([1, 2], [1, 2, 3]) == 2


def test_premature_commitment_detected_and_counterfactual_recovers(qwen_tokenizer):
    tok = qwen_tokenizer
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    enc = lambda s: tuple(tok.encode(s, add_special_tokens=False) + [eos])  # noqa: E731
    # Free-form prefers a bare string (schema-illegal). Under the grammar '["' is forced; then the
    # locally likely 'Light' (0.23 vs 0.22) leads to wrong values; the correct legal answer scores higher.
    seqs = {enc('{"Color": "Navy", "Material": null}'): 0.55,
            enc('{"Color": ["Light Blue"], "Material": null}'): 0.12,
            enc('{"Color": ["Light Gray"], "Material": null}'): 0.11,
            enc('{"Color": ["Navy"], "Material": null}'): 0.22}
    model = TrieLM(seqs, VOCAB)
    gc = GrammarCache(tok, VOCAB)
    schema = example_schema(REG, "Shoes", ["Color", "Material"])
    ex = {"id": "p1", "category": "Shoes", "keys": ["Color", "Material"], "schema": schema,
          "gold_positive": {"Color": ["Navy"]}, "gold_negative": ["Material"]}
    prompt = [0, 0]
    ff = generate_batch(model, tok, [prompt], None, None, 40)[0]
    cg = generate_batch(model, tok, [prompt], [schema], gc, 40)[0]
    assert ff["raw_output"] == '{"Color": "Navy", "Material": null}'
    assert cg["raw_output"].startswith('{"Color": ["Light')
    res = analyse_case(model, tok, gc, ex, prompt, ff, cg, "Color", "Navy shoe", 40)
    assert res["reproduced"] and res["canonical_answer_legal"]
    assert res["search_error"] is True
    assert res["logprob_canonical_correct"] == pytest.approx(__import__("math").log(0.22), abs=1e-3)
    assert res["forced_prefix"]["field_correct"] is True
    assert res["at_divergence"]["json_context"]["key"] == "Color"
    assert res["category"] == "premature_commitment"
