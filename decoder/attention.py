"""Grouped-query causal self-attention with RoPE and KV cache.

    Q = x Wq + bq,  K = x Wk + bk,  V = x Wv + bv            (Qwen2 has q/k/v biases)
    Q, K <- RoPE(Q), RoPE(K)
    K, V <- concat(cache, K/V)                                 (incremental decoding)
    K, V repeated n_heads / n_kv_heads times                   (GQA: 12 query heads share 2 KV heads)
    A = softmax(Q K^T / sqrt(d) + M) V,  M = 0 (allowed) / min-float (masked), softmax in fp32
    out = concat_heads(A) Wo
"""

from __future__ import annotations

import torch
from torch import nn

from decoder.config import DecoderConfig
from decoder.kv_cache import KVCache
from decoder.rope import apply_rope


class GQAttention(nn.Module):
    def __init__(self, cfg: DecoderConfig, layer: int):
        super().__init__()
        self.layer, self.h, self.kv, self.d = layer, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.h * self.d, bias=cfg.qkv_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.kv * self.d, bias=cfg.qkv_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.kv * self.d, bias=cfg.qkv_bias)
        self.o_proj = nn.Linear(self.h * self.d, cfg.hidden_size, bias=False)
        self.scale = self.d ** -0.5

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor,
                cache: KVCache | None = None) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.h, self.d).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.kv, self.d).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.kv, self.d).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            k, v = cache.update(self.layer, k, v)
        rep = self.h // self.kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q, k.transpose(2, 3)) * self.scale + mask
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(probs, v).transpose(1, 2).reshape(B, T, self.h * self.d)
        return self.o_proj(out)
