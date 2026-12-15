"""Shared fixtures. Tiny random Qwen2 models use the REAL Qwen vocabulary size (151936) so that the
real tokenizer and XGrammar bitmasks line up exactly with the logits, as on the full model."""

import json

import pytest
import torch

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
VOCAB = 151936


@pytest.fixture(scope="session")
def qwen_tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(MODEL_ID)
    except OSError as e:
        pytest.skip(f"tokenizer unavailable offline: {e}")
    tok.padding_side = "left"
    return tok


def make_tiny_qwen2(seed: int = 0, vocab: int = VOCAB, layers: int = 2, dtype=torch.float32):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=64, intermediate_size=176, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      rope_theta=10000.0, tie_word_embeddings=True, rms_norm_eps=1e-6,
                      pad_token_id=151643, bos_token_id=151643, eos_token_id=151645)
    cfg._attn_implementation = "eager"
    model = Qwen2ForCausalLM(cfg).to(dtype).eval()
    # random q/k/v biases (default init is zero) so bias handling is actually exercised
    with torch.no_grad():
        for layer in model.model.layers:
            for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
                proj.bias.normal_(0, 0.1)
            for norm in (layer.input_layernorm, layer.post_attention_layernorm):
                norm.weight.normal_(1.0, 0.1)
    return model


@pytest.fixture(scope="session")
def tiny_qwen2():
    return make_tiny_qwen2()


COLOR_SCHEMA = {"type": "object",
                "properties": {"Color": {"anyOf": [{"type": "array", "items": {"type": "string"},
                                                    "minItems": 1, "maxItems": 2}, {"type": "null"}]},
                               "Material": {"anyOf": [{"type": "array", "items": {"type": "string"},
                                                       "minItems": 1, "maxItems": 2}, {"type": "null"}]}},
                "required": ["Color", "Material"], "additionalProperties": False}


@pytest.fixture
def color_schema():
    return json.loads(json.dumps(COLOR_SCHEMA))
