import torch

from decoder import load_from_hf_model
from decoder.model import build_mask
from tests.conftest import make_tiny_qwen2


def test_mask_causal_and_padding():
    m = build_mask(torch.tensor([[0, 1, 1]]), 3, torch.float32)[0, 0]
    allowed = m == 0
    assert allowed.tolist() == [[False, False, False], [False, True, False], [False, True, True]]
    inc = build_mask(torch.tensor([[1, 1, 1, 1]]), 1, torch.float32)[0, 0]
    assert (inc == 0).all()  # a single new query sees the whole past


def test_layer_outputs_match_reference():
    hf = make_tiny_qwen2(seed=1)
    ours = load_from_hf_model(hf, share=True)
    ids = torch.randint(0, 151000, (2, 9))
    with torch.no_grad():
        ref = hf(input_ids=ids, output_hidden_states=True)
        logits, hidden = ours(ids, return_hidden=True)
    for i, (h_ref, h_ours) in enumerate(zip(ref.hidden_states[:-1], hidden[:-1])):
        assert (h_ref - h_ours).abs().max() < 1e-5, f"layer {i}"
    assert (ref.logits - logits).abs().max() < 1e-5


def test_attention_module_alone():
    hf = make_tiny_qwen2(seed=2)
    ours = load_from_hf_model(hf, share=True)
    x = torch.randn(1, 6, 64)
    pos = torch.arange(6)[None]
    cos, sin = hf.model.rotary_emb(x, pos)
    mask4 = build_mask(torch.ones(1, 6, dtype=torch.long), 6, torch.float32)
    with torch.no_grad():
        ref, _ = hf.model.layers[0].self_attn(x, (cos, sin), mask4)
        oc, os_ = ours.rope(pos, torch.float32)
        mine = ours.blocks[0].attn(x, oc, os_, mask4)
    assert (ref - mine).abs().max() < 1e-6


def test_weights_are_shared_not_copied():
    hf = make_tiny_qwen2()
    ours = load_from_hf_model(hf, share=True)
    assert ours.blocks[0].attn.q_proj.weight.data_ptr() == hf.model.layers[0].self_attn.q_proj.weight.data_ptr()
    assert ours.lm_head is None  # tied
