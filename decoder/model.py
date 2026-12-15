"""Qwen2 decoder-only transformer, from scratch.

    h_0 = Embed(tokens)
    h'  = h + Attn(RMSNorm(h))            (pre-norm residual blocks, x num_layers)
    h   = h' + MLP(RMSNorm(h')),  MLP(x) = W_down( SiLU(W_gate x) * W_up x )      (SwiGLU)
    logits = RMSNorm(h_L) W_E^T            (lm_head tied to the embedding for Qwen2.5-1.5B)
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from decoder.attention import GQAttention
from decoder.config import DecoderConfig
from decoder.kv_cache import KVCache
from decoder.rope import RotaryEmbedding


class RMSNorm(nn.Module):
    """y = w * x / sqrt(mean(x^2) + eps), statistics in fp32."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(dtype)


class SwiGLU(nn.Module):
    def __init__(self, cfg: DecoderConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderBlock(nn.Module):
    def __init__(self, cfg: DecoderConfig, layer: int):
        super().__init__()
        self.input_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attn = GQAttention(cfg, layer)
        self.post_attn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin, mask, cache=None):
        x = x + self.attn(self.input_norm(x), cos, sin, mask, cache)
        return x + self.mlp(self.post_attn_norm(x))


def build_mask(attention_mask: torch.Tensor, q_len: int, dtype: torch.dtype) -> torch.Tensor:
    """Additive mask [B, 1, q_len, kv_len]: key j visible to query i iff j <= past + i and key j is
    not padding. attention_mask [B, kv_len] covers past + current tokens (1 = real token)."""
    B, kv_len = attention_mask.shape
    past = kv_len - q_len
    qi = torch.arange(q_len, device=attention_mask.device)[:, None] + past
    kj = torch.arange(kv_len, device=attention_mask.device)[None, :]
    allowed = (kj <= qi)[None, None] & attention_mask[:, None, None, :].bool()
    zero = torch.zeros((), dtype=dtype, device=attention_mask.device)
    return torch.where(allowed, zero, torch.finfo(dtype).min)


class QwenDecoder(nn.Module):
    def __init__(self, cfg: DecoderConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.blocks = nn.ModuleList(DecoderBlock(cfg, i) for i in range(cfg.num_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)
        self.lm_head = None if cfg.tie_word_embeddings else nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def new_cache(self) -> KVCache:
        return KVCache(self.cfg.num_layers)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None,
                position_ids: torch.Tensor | None = None, cache: KVCache | None = None,
                return_hidden: bool = False):
        B, T = input_ids.shape
        past = len(cache) if cache is not None else 0
        if attention_mask is None:
            attention_mask = torch.ones((B, past + T), dtype=torch.long, device=input_ids.device)
        if position_ids is None:  # count real tokens so left padding gets correct positions
            position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)[:, -T:]
        x = self.embed(input_ids)
        cos, sin = self.rope(position_ids, x.dtype)
        mask = build_mask(attention_mask, T, x.dtype)
        hidden = [x]
        for block in self.blocks:
            x = block(x, cos, sin, mask, cache)
            hidden.append(x)
        x = self.norm(x)
        weight = self.embed.weight if self.lm_head is None else self.lm_head.weight
        logits = x @ weight.T
        return (logits, hidden) if return_hidden else logits

    @torch.no_grad()
    def generate_greedy(self, input_ids: torch.Tensor, max_new_tokens: int, stop_ids: set[int] = frozenset()):
        """Incremental greedy decoding with the KV cache (single sequence)."""
        cache = self.new_cache()
        logits = self(input_ids, cache=cache)[:, -1]
        out = []
        for _ in range(max_new_tokens):
            t = int(logits.argmax(-1))
            out.append(t)
            if t in stop_ids:
                break
            logits = self(torch.tensor([[t]], device=input_ids.device), cache=cache)[:, -1]
        return out
