"""Pins the XGrammar behaviours the decoders rely on (needs the Qwen tokenizer: network on first run)."""

import json

import pytest

xgr = pytest.importorskip("xgrammar")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
VOCAB = 151936  # config.vocab_size (logit width), > len(tokenizer)
SCHEMA = {"type": "object",
          "properties": {"Color": {"anyOf": [{"type": "array", "items": {"type": "string"}, "minItems": 1},
                                             {"type": "null"}]}},
          "required": ["Color"], "additionalProperties": False}


@pytest.fixture(scope="module")
def setup():
    try:
        tok = transformers.AutoTokenizer.from_pretrained(MODEL_ID)
    except OSError as e:  # offline
        pytest.skip(f"tokenizer unavailable: {e}")
    info = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=VOCAB)
    compiled = xgr.GrammarCompiler(info).compile_json_schema(json.dumps(SCHEMA), any_whitespace=False)
    return tok, compiled


def accepts(tok, compiled, text):
    m = xgr.GrammarMatcher(compiled)
    return all(m.accept_token(t) for t in tok.encode(text, add_special_tokens=False)), m


def test_json_dumps_default_separators_accepted(setup):
    tok, compiled = setup
    ok, _ = accepts(tok, compiled, json.dumps({"Color": ["Red", "Blue"]}))
    assert ok


def test_compact_separators_rejected(setup):
    tok, compiled = setup
    ok, _ = accepts(tok, compiled, json.dumps({"Color": ["Red"]}, separators=(",", ":")))
    assert not ok


def test_null_and_extra_key(setup):
    tok, compiled = setup
    assert accepts(tok, compiled, '{"Color": null}')[0]
    assert not accepts(tok, compiled, '{"Color": null, "Size"')[0]


def test_only_eos_after_complete_object_and_padding_masked(setup):
    tok, compiled = setup
    ok, m = accepts(tok, compiled, '{"Color": null}')
    bm = xgr.allocate_token_bitmask(1, VOCAB)
    m.fill_next_token_bitmask(bm)
    logits = torch.zeros(1, VOCAB)
    xgr.apply_token_bitmask_inplace(logits, bm)
    legal = torch.isfinite(logits[0]).nonzero().flatten().tolist()
    assert legal == [tok.convert_tokens_to_ids("<|im_end|>")]
    assert m.accept_token(legal[0]) and m.is_terminated()


def test_fork_is_independent(setup):
    tok, compiled = setup
    m = xgr.GrammarMatcher(compiled)
    ids = tok.encode('{"Color": null}', add_special_tokens=False)
    m.accept_token(ids[0])
    f = m.fork()
    for t in ids[1:]:
        assert m.accept_token(t)
    # the fork is still positioned after the first token and can take the same continuation
    for t in ids[1:]:
        assert f.accept_token(t)
