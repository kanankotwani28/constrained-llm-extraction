"""Architecture hyper-parameters, read from a Hugging Face config.json (dict) without HF classes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DecoderConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    qkv_bias: bool = True  # Qwen2: biases on q/k/v, none on o_proj and the MLP

    @classmethod
    def from_dict(cls, c: dict) -> "DecoderConfig":
        if c.get("rope_scaling") or (c.get("rope_parameters") or {}).get("rope_type", "default") != "default":
            raise NotImplementedError("only default (unscaled) RoPE is implemented")
        theta = c.get("rope_theta") or c["rope_parameters"]["rope_theta"]
        if c.get("use_sliding_window"):
            raise NotImplementedError("sliding-window attention is not used by Qwen2.5-1.5B")
        return cls(vocab_size=c["vocab_size"], hidden_size=c["hidden_size"],
                   intermediate_size=c["intermediate_size"], num_layers=c["num_hidden_layers"],
                   num_heads=c["num_attention_heads"], num_kv_heads=c["num_key_value_heads"],
                   head_dim=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
                   rms_norm_eps=c["rms_norm_eps"], rope_theta=float(theta),
                   tie_word_embeddings=c.get("tie_word_embeddings", False))

    @classmethod
    def from_json(cls, path: str | Path) -> "DecoderConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
