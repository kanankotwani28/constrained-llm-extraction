"""Constrained beam search: recovery from a wrong greedy commitment, grammar invariants, scoring."""

import json

import pytest
import torch

from src.beam_search import beam_search_batch, sequence_logprob
from src.constrained_decoder import GrammarCache, generate_batch
from tests.toy_models import TrieLM

VOCAB = 151936


def tok_seq(tok, text):
    return tuple(tok.encode(text, add_special_tokens=False) + [tok.convert_tokens_to_ids("<|im_end|>")])


@pytest.fixture
def trap(qwen_tokenizer, color_schema):
    """Greedy sees 'Light' (0.6) > 'Navy' (0.4) after '["', but each 'Light X' path has only 0.2."""
    tok = qwen_tokenizer
    seqs = {tok_seq(tok, '{"Color": ["Light Blue"], "Material": null}'): 0.2,
            tok_seq(tok, '{"Color": ["Light Gray"], "Material": null}'): 0.2,
            tok_seq(tok, '{"Color": ["Light Pink"], "Material": null}'): 0.2,
            tok_seq(tok, '{"Color": ["Navy"], "Material": null}'): 0.4}
    prefixes = {s[:len(tok.encode('{"Color": ["', add_special_tokens=False))] for s in seqs}
    assert len(prefixes) == 1, "test assumes a shared tokenised prefix"
    return TrieLM(seqs, VOCAB), GrammarCache(tok, VOCAB)


def test_beam_recovers_from_greedy_commitment(qwen_tokenizer, color_schema, trap):
    tok = qwen_tokenizer
    model, gc = trap
    prompt = [[0, 0, 0]]
    greedy = generate_batch(model, tok, prompt, [color_schema], gc, 40)[0]
    assert '"Light ' in greedy["raw_output"]
    beam = beam_search_batch(model, tok, prompt, [color_schema], gc, beam_width=4, max_new_tokens=40,
                             length_penalty=0.0, return_all=True)[0]
    assert beam["raw_output"] == '{"Color": ["Navy"], "Material": null}'
    assert beam["finished"]
    assert beam["beam_score"] == pytest.approx(torch.log(torch.tensor(0.4)).item(), abs=1e-4)


def test_width_one_equals_constrained_greedy(qwen_tokenizer, color_schema, trap):
    tok = qwen_tokenizer
    model, gc = trap
    greedy = generate_batch(model, tok, [[0]], [color_schema], gc, 40)[0]
    beam1 = beam_search_batch(model, tok, [[0]], [color_schema], gc, 1, 40)[0]
    assert beam1["token_ids"] == greedy["token_ids"]


def test_beam_invariants_on_random_model(qwen_tokenizer, tiny_qwen2, color_schema):
    """Real KV cache reordering + grammar forking on a random 2-layer Qwen2; batched examples."""
    tok, model = qwen_tokenizer, tiny_qwen2
    gc = GrammarCache(tok, model.config.vocab_size)
    ps = [tok.encode(t, add_special_tokens=False) for t in ["red shoe", "a longer second prompt here"]]
    outs = beam_search_batch(model, tok, ps, [color_schema] * 2, gc, beam_width=3, max_new_tokens=40,
                             return_all=True)
    from src.evaluation import schema_errors
    for p, o in zip(ps, outs):
        for h in o["hypotheses"]:
            assert not schema_errors(json.loads(h["text"]), color_schema)
        if o["finished"]:
            # reported score == exact log-prob of the sequence under the model (cache reorder correctness)
            exact = sequence_logprob(model, p, o["token_ids"])
            assert o["beam_score"] == pytest.approx(exact, abs=1e-3)


def test_deterministic(qwen_tokenizer, tiny_qwen2, color_schema):
    tok, model = qwen_tokenizer, tiny_qwen2
    gc = GrammarCache(tok, model.config.vocab_size)
    p = [tok.encode("blue denim", add_special_tokens=False)]
    a = beam_search_batch(model, tok, p, [color_schema], gc, 4, 30)[0]
    b = beam_search_batch(model, tok, p, [color_schema], gc, 4, 30)[0]
    assert a["token_ids"] == b["token_ids"]
