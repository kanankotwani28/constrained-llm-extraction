import torch

from decoder import load_from_hf_model
from decoder.kv_cache import KVCache
from tests.conftest import make_tiny_qwen2


def test_cached_equals_uncached():
    hf = make_tiny_qwen2(seed=3)
    m = load_from_hf_model(hf)
    ids = torch.randint(0, 151000, (2, 12))
    with torch.no_grad():
        full = m(ids)
        cache = m.new_cache()
        parts = [m(ids[:, :5], cache=cache)]
        for t in range(5, 12):
            parts.append(m(ids[:, t:t + 1], cache=cache))
    assert len(cache) == 12
    assert (torch.cat(parts, 1) - full).abs().max() < 1e-5


def test_cache_with_left_padding_matches_unpadded():
    hf = make_tiny_qwen2(seed=4)
    m = load_from_hf_model(hf)
    a = torch.randint(0, 151000, (1, 7))
    padded = torch.cat([torch.full((1, 3), 151643), a], 1)
    mask = torch.cat([torch.zeros(1, 3, dtype=torch.long), torch.ones(1, 7, dtype=torch.long)], 1)
    with torch.no_grad():
        ref = m(a)[:, -1]
        cache = m.new_cache()
        out = m(padded, attention_mask=mask, cache=cache)[:, -1]
        nxt = torch.tensor([[42]])
        step = m(nxt, attention_mask=torch.cat([mask, torch.ones(1, 1, dtype=torch.long)], 1), cache=cache)[:, -1]
        ref_step = m(torch.cat([a, nxt], 1))[:, -1]
    assert (ref - out).abs().max() < 1e-5 and (ref_step - step).abs().max() < 1e-5


def test_reorder():
    c = KVCache(1)
    k = torch.arange(3.0).view(3, 1, 1, 1)
    c.update(0, k, k)
    c.reorder(torch.tensor([2, 2, 0]))
    assert c.keys[0].flatten().tolist() == [2.0, 2.0, 0.0]
