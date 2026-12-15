import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding, apply_rotary_pos_emb

from decoder.rope import RotaryEmbedding, apply_rope, rotate_half
from tests.conftest import make_tiny_qwen2


def test_rotate_half():
    x = torch.arange(4.0)
    assert torch.equal(rotate_half(x), torch.tensor([-2.0, -3.0, 0.0, 1.0]))


def test_rope_is_rotation_preserves_norm_and_relative_position():
    rope = RotaryEmbedding(16, 10000.0)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)
    def dot(pq, pk):
        cq, sq = rope(torch.tensor([[pq]]), torch.float64)
        ck, sk = rope(torch.tensor([[pk]]), torch.float64)
        return (apply_rope(q.double(), cq, sq) * apply_rope(k.double(), ck, sk)).sum()
    c, s = rope(torch.tensor([[7]]), torch.float64)
    assert torch.allclose(apply_rope(q.double(), c, s).norm(), q.double().norm())
    assert torch.allclose(dot(3, 1), dot(12, 10))  # depends only on the offset


def test_rope_matches_reference():
    hf = make_tiny_qwen2()
    ref = Qwen2RotaryEmbedding(hf.config)
    ours = RotaryEmbedding(hf.config.hidden_size // hf.config.num_attention_heads,
                           hf.config.rope_parameters["rope_theta"])
    pos = torch.tensor([[0, 1, 5, 100, 4095], [3, 3, 7, 8, 9]])
    x = torch.randn(2, 5, 16)
    rc, rs = ref(x, pos)
    oc, os_ = ours(pos, torch.float32)
    assert torch.equal(rc, oc) and torch.equal(rs, os_)
    q, k = torch.randn(2, 4, 5, 16), torch.randn(2, 2, 5, 16)
    rq, rk = apply_rotary_pos_emb(q, k, rc, rs)
    assert torch.equal(rq, apply_rope(q, oc, os_)) and torch.equal(rk, apply_rope(k, oc, os_))
