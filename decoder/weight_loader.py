"""Map Hugging Face Qwen2 checkpoint tensors onto QwenDecoder parameters.

    model.embed_tokens.weight                       -> embed.weight
    model.layers.{i}.self_attn.{q,k,v,o}_proj.*      -> blocks.{i}.attn.{q,k,v,o}_proj.*
    model.layers.{i}.mlp.{gate,up,down}_proj.weight  -> blocks.{i}.mlp.*
    model.layers.{i}.input_layernorm.weight          -> blocks.{i}.input_norm.weight
    model.layers.{i}.post_attention_layernorm.weight -> blocks.{i}.post_attn_norm.weight
    model.norm.weight                                -> norm.weight
    lm_head.weight                                   -> tied to embed (checked) or lm_head.weight
share=True assigns the source tensors directly (no copy): the custom model and the reference share
storage, so FP32 parity on the 1.5B model needs ~6 GB, not ~12 GB.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch
from torch import nn

from decoder.config import DecoderConfig
from decoder.model import QwenDecoder

_RULES = [
    (r"^model\.embed_tokens\.weight$", "embed.weight"),
    (r"^model\.layers\.(\d+)\.self_attn\.([qkvo])_proj\.(weight|bias)$", r"blocks.\1.attn.\2_proj.\3"),
    (r"^model\.layers\.(\d+)\.mlp\.(gate|up|down)_proj\.weight$", r"blocks.\1.mlp.\2_proj.weight"),
    (r"^model\.layers\.(\d+)\.input_layernorm\.weight$", r"blocks.\1.input_norm.weight"),
    (r"^model\.layers\.(\d+)\.post_attention_layernorm\.weight$", r"blocks.\1.post_attn_norm.weight"),
    (r"^model\.norm\.weight$", "norm.weight"),
    (r"^lm_head\.weight$", "lm_head.weight"),
]


def map_name(name: str) -> str | None:
    for pat, repl in _RULES:
        if re.match(pat, name):
            return re.sub(pat, repl, name)
    return None


def _assign(model: nn.Module, name: str, tensor: torch.Tensor, share: bool) -> None:
    *path, leaf = name.split(".")
    mod = model
    for p in path:
        mod = getattr(mod, p)
    old = getattr(mod, leaf)
    if old.shape != tensor.shape:
        raise ValueError(f"{name}: shape {tuple(tensor.shape)} != expected {tuple(old.shape)}")
    if share:
        setattr(mod, leaf, nn.Parameter(tensor, requires_grad=False))
    else:
        with torch.no_grad():
            old.copy_(tensor)


def load_state_dict(model: QwenDecoder, state: dict[str, torch.Tensor], share: bool = True) -> QwenDecoder:
    expected = {n for n, _ in model.named_parameters()}
    loaded = set()
    for name, t in state.items():
        target = map_name(name)
        if target is None:
            continue  # e.g. rotary inv_freq buffers
        if target == "lm_head.weight" and model.lm_head is None:
            emb = state.get("model.embed_tokens.weight")
            if emb is not None and not (t is emb or torch.equal(t, emb)):
                raise ValueError("config says tied embeddings but lm_head differs from embed_tokens")
            continue
        _assign(model, target, t, share)
        loaded.add(target)
    missing = expected - loaded
    if missing:
        raise KeyError(f"missing weights: {sorted(missing)[:5]} ... ({len(missing)})")
    return model.eval()


def load_from_hf_model(hf_model, share: bool = True) -> QwenDecoder:
    """From an instantiated HF model (e.g. after PeftModel.merge_and_unload())."""
    cfg = DecoderConfig.from_dict(hf_model.config.to_dict())
    with torch.device("meta"):
        model = QwenDecoder(cfg)
    model.rope = type(model.rope)(cfg.head_dim, cfg.rope_theta)  # real (non-meta) buffer
    state = dict(hf_model.state_dict(keep_vars=False))
    if share:
        return load_state_dict(model, state, share=True).to(next(hf_model.parameters()).device)
    model = model.to_empty(device="cpu")
    model.rope = type(model.rope)(cfg.head_dim, cfg.rope_theta)
    return load_state_dict(model, state, share=False)


def load_from_safetensors(model_dir: str | Path, dtype: torch.dtype = torch.float32) -> QwenDecoder:
    """Directly from checkpoint files (no transformers import at all)."""
    from safetensors.torch import load_file

    model_dir = Path(model_dir)
    cfg = DecoderConfig.from_json(model_dir / "config.json")
    state = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        state.update({k: v.to(dtype) for k, v in load_file(str(f)).items()})
    with torch.device("meta"):
        model = QwenDecoder(cfg)
    model.rope = type(model.rope)(cfg.head_dim, cfg.rope_theta)
    return load_state_dict(model, state, share=True)
