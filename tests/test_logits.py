"""Logit parity vs the official HF implementation (FP32, eval mode, identical inputs/positions/masks)."""

import pytest
import torch

from decoder import load_from_hf_model
from tests.conftest import make_tiny_qwen2

TOL = 1e-4


@pytest.mark.parametrize("seq_len", [1, 7, 64, 200])
@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_full_sequence_parity(seq_len, attn):
    hf = make_tiny_qwen2(seed=5, layers=3)
    hf.config._attn_implementation = attn
    ours = load_from_hf_model(hf)
    ids = torch.randint(0, 151000, (2, seq_len))
    with torch.no_grad():
        diff = (hf(input_ids=ids).logits - ours(ids)).abs()
    assert diff.max() < TOL


def test_padded_batch_parity_on_real_tokens():
    hf = make_tiny_qwen2(seed=6)
    ours = load_from_hf_model(hf)
    ids = torch.randint(0, 151000, (2, 10))
    mask = torch.ones(2, 10, dtype=torch.long)
    mask[1, :4] = 0
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    with torch.no_grad():
        ref = hf(input_ids=ids, attention_mask=mask, position_ids=pos).logits
        mine = ours(ids, attention_mask=mask, position_ids=pos)
    assert (ref - mine)[mask.bool()].abs().max() < TOL


def test_incremental_generation_agrees_with_hf_generate():
    hf = make_tiny_qwen2(seed=7)
    ours = load_from_hf_model(hf)
    ids = torch.randint(0, 151000, (1, 6))
    ref = hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=20, do_sample=False,
                      eos_token_id=None, pad_token_id=0)[0, 6:].tolist()
    assert ours.generate_greedy(ids, 20) == ref


def test_merged_lora_parity():
    """Fine-tuned path: random non-zero LoRA weights merged into the base, then compared."""
    from peft import LoraConfig, get_peft_model

    hf = make_tiny_qwen2(seed=8)
    pm = get_peft_model(hf, LoraConfig(r=4, lora_alpha=8, init_lora_weights=False,
                                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                       "gate_proj", "up_proj", "down_proj"]))
    ids = torch.randint(0, 151000, (1, 16))
    with torch.no_grad():
        adapter_logits = pm(input_ids=ids).logits
    merged = pm.merge_and_unload()
    ours = load_from_hf_model(merged)
    with torch.no_grad():
        mine = ours(ids)
    assert (adapter_logits - mine).abs().max() < TOL
    base = make_tiny_qwen2(seed=8)
    with torch.no_grad():
        assert (base(input_ids=ids).logits - mine).abs().max() > 1e-3  # the adapter really changed it
