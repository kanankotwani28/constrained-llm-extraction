"""Greedy engine: free-form equivalence with HF generate, constrained validity, masking, tracing."""

import json

import pytest
import torch

from src.constrained_decoder import GrammarCache, Tracer, generate_batch
from src.evaluation import evaluate_example

xgr = pytest.importorskip("xgrammar")


def prompts(tok, texts):
    return [tok.apply_chat_template([{"role": "user", "content": t}], add_generation_prompt=True,
                                    tokenize=True, return_dict=True)["input_ids"] for t in texts]


def test_freeform_matches_hf_generate_with_left_padding(qwen_tokenizer, tiny_qwen2):
    tok, model = qwen_tokenizer, tiny_qwen2
    ps = prompts(tok, ["short", "a much longer prompt with several more words in it"])
    ours = generate_batch(model, tok, ps, None, None, max_new_tokens=12)
    for p, o in zip(ps, ours):  # unbatched HF reference (no padding at all)
        ref = model.generate(torch.tensor([p]), attention_mask=torch.ones(1, len(p), dtype=torch.long),
                             max_new_tokens=12, do_sample=False, num_beams=1,
                             eos_token_id=[151645, 151643], pad_token_id=151643)
        ref_new = ref[0, len(p):].tolist()
        assert o["token_ids"][: len(ref_new)] == ref_new


def test_constrained_outputs_always_schema_valid(qwen_tokenizer, tiny_qwen2, color_schema):
    tok, model = qwen_tokenizer, tiny_qwen2
    gc = GrammarCache(tok, model.config.vocab_size)
    ps = prompts(tok, ["red leather shoe", "blue", "x"])
    outs = generate_batch(model, tok, ps, [color_schema] * 3, gc, max_new_tokens=200)
    ex = {"id": "x", "category": "c", "keys": ["Color", "Material"], "schema": color_schema,
          "gold_positive": {}, "gold_negative": ["Color", "Material"]}
    for o in outs:
        if o["finished"]:
            assert o["grammar_terminated"]
            assert evaluate_example(ex, o["raw_output"])["schema_valid"], o["raw_output"]
        else:  # random weights may loop inside a string; still a legal prefix
            assert not o["grammar_terminated"]
    assert gc.misses == 1 and gc.hits == 2  # compilation cached across rows


def test_independent_grammar_states_with_forced_prefix(qwen_tokenizer, tiny_qwen2, color_schema):
    tok, model = qwen_tokenizer, tiny_qwen2
    gc = GrammarCache(tok, model.config.vocab_size)
    forced_text = '{"Color": null, "Material": null}'
    forced = tok.encode(forced_text, add_special_tokens=False)
    ps = prompts(tok, ["one", "two"])
    outs = generate_batch(model, tok, ps, [color_schema] * 2, gc, max_new_tokens=60,
                          forced_prefixes=[forced, []])
    assert outs[0]["raw_output"] == forced_text and outs[0]["finished"]  # only EOS legal afterwards
    assert outs[1]["token_ids"][: len(forced)] != forced or outs[1]["raw_output"] == forced_text


def test_illegal_forced_token_raises(qwen_tokenizer, tiny_qwen2, color_schema):
    tok, model = qwen_tokenizer, tiny_qwen2
    gc = GrammarCache(tok, model.config.vocab_size)
    with pytest.raises(ValueError):
        generate_batch(model, tok, prompts(tok, ["x"]), [color_schema], gc, 5,
                       forced_prefixes=[tok.encode("hello", add_special_tokens=False)])


def test_masking_sets_illegal_to_neg_inf_before_selection(qwen_tokenizer, color_schema):
    tok = qwen_tokenizer
    gc = GrammarCache(tok, 151936)
    m = gc.matcher(color_schema)
    bm = xgr.allocate_token_bitmask(1, 151936)
    m.fill_next_token_bitmask(bm)
    logits = torch.randn(1, 151936)
    logits[0, tok.encode("hello", add_special_tokens=False)[0]] = 1e6  # model "wants" an illegal token
    xgr.apply_token_bitmask_inplace(logits, bm)
    legal = torch.isfinite(logits[0])
    assert torch.isneginf(logits[0][~legal]).all()
    chosen = int(logits.argmax())
    assert tok.decode([chosen]).startswith("{")
    assert not legal[151665:].any()  # padded vocab rows never legal


def test_tracer_records_mask_effects(qwen_tokenizer, tiny_qwen2, color_schema):
    tok, model = qwen_tokenizer, tiny_qwen2
    gc = GrammarCache(tok, model.config.vocab_size)
    tr = Tracer(tok, top_k=5)
    generate_batch(model, tok, prompts(tok, ["x"]), [color_schema], gc, 6, tracer=tr)
    steps = tr.traces[0]
    assert len(steps) == 6
    s0 = steps[0]
    assert s0.n_legal < 151936 and 0 <= s0.legal_mass <= 1
    assert all(t[0] for t in s0.top_legal)
    assert abs(sum(1 for _ in s0.top_raw) - 5) == 0
