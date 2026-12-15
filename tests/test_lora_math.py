"""LoRA parameter accounting: closed form vs. real PEFT-wrapped models."""

import pytest

from src.lora_math import (
    ALL_MODULES, ATTENTION_MODULES, QWEN25_15B, Qwen2Dims,
    base_param_count, lora_param_count, trainable_fraction,
)


def test_closed_form_qwen25_15b():
    # Hand derivation (docs/FEASIBILITY.md): per layer, rank 1
    #   q 1536+1536, k 1536+256, v 1536+256, o 1536+1536          -> 9,728
    #   gate 1536+8960, up 1536+8960, down 8960+1536              -> 31,488
    assert lora_param_count(QWEN25_15B, 1, ATTENTION_MODULES) == 28 * 9728
    assert lora_param_count(QWEN25_15B, 1, ALL_MODULES) == 28 * 41216
    assert lora_param_count(QWEN25_15B, 16, ALL_MODULES) == 18_464_768
    assert base_param_count(QWEN25_15B) == 1_543_714_304


def test_all_modules_r16_is_not_point9_percent():
    pct = 100 * trainable_fraction(QWEN25_15B, lora_param_count(QWEN25_15B, 16, ALL_MODULES))
    assert 1.17 < pct < 1.19


def test_unknown_module_rejected():
    with pytest.raises(ValueError):
        lora_param_count(QWEN25_15B, 8, ["c_attn"])


TINY = dict(hidden_size=64, intermediate_size=176, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, vocab_size=512, tie_word_embeddings=True)


def _peft_counts(cfg_kwargs, rank, modules, device=None):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    cfg = transformers.Qwen2Config(**cfg_kwargs)
    ctx = torch.device(device) if device else torch.device("cpu")
    with ctx:
        model = transformers.Qwen2ForCausalLM(cfg)
    base = sum(p.numel() for p in model.parameters())
    lcfg = peft.LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=list(modules), task_type="CAUSAL_LM")
    pm = peft.get_peft_model(model, lcfg)
    trainable, total = pm.get_nb_trainable_parameters()
    return base, trainable, total


@pytest.mark.parametrize("rank", [8, 16])
@pytest.mark.parametrize("modules", [ATTENTION_MODULES, ALL_MODULES, ATTENTION_MODULES + ("gate_proj", "up_proj")])
def test_matches_peft_tiny(rank, modules):
    dims = Qwen2Dims.from_config(TINY)
    base, trainable, total = _peft_counts(TINY, rank, modules)
    assert base == base_param_count(dims)
    assert trainable == lora_param_count(dims, rank, modules)
    assert total == base + trainable


@pytest.mark.slow
@pytest.mark.parametrize("rank", [8, 16, 32])
def test_matches_peft_full_size_meta(rank):
    """Full Qwen2.5-1.5B architecture on the meta device (no weights, no RAM)."""
    cfg = dict(hidden_size=1536, intermediate_size=8960, num_hidden_layers=28, num_attention_heads=12,
               num_key_value_heads=2, vocab_size=151936, tie_word_embeddings=True)
    base, trainable, _ = _peft_counts(cfg, rank, ALL_MODULES, device="meta")
    assert base == base_param_count(QWEN25_15B)
    assert trainable == lora_param_count(QWEN25_15B, rank, ALL_MODULES)
